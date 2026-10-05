"""Filesystem backends for the workspace.

The tools in tools.py never touch the disk directly; they go through one of these
backends, so the same tool code (and the same sandbox rules) works on the local
machine and on a remote host over SSH (see remote.py for SftpFS).
"""

from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePath


@dataclass
class Entry:
    name: str
    is_dir: bool
    size: int
    is_link: bool = False


@dataclass
class RunResult:
    returncode: int | None
    out: str
    err: str
    reason: str = ""  # "interrupted by user" / "timed out after Ns" / ""


class LocalFS:
    """The machine llmcmd runs on."""

    kind = "local"
    label = ""  # shown in the UI for remote backends, e.g. "deedee@192.168.1.50"

    # -- paths
    def path(self, s: str) -> PurePath:
        return Path(os.path.expanduser(s or "."))

    def realpath(self, p: PurePath) -> PurePath:
        return Path(p).resolve()

    def os_name(self) -> str:
        return f"{platform.system()} {platform.machine()}"

    # -- queries
    def exists(self, p: PurePath) -> bool:
        return Path(p).exists()

    def is_dir(self, p: PurePath) -> bool:
        return Path(p).is_dir()

    def is_file(self, p: PurePath) -> bool:
        return Path(p).is_file()

    def stat(self, p: PurePath) -> tuple[bool, int, float]:
        st = Path(p).stat()
        return Path(p).is_dir(), st.st_size, st.st_mtime

    def scandir(self, p: PurePath) -> list[Entry]:
        out = []
        with os.scandir(p) as it:
            for e in it:
                try:
                    is_dir = e.is_dir()
                    size = 0 if is_dir else e.stat().st_size
                except OSError:
                    is_dir, size = False, 0
                out.append(Entry(e.name, is_dir, size, e.is_symlink()))
        return out

    # -- content
    def read_bytes(self, p: PurePath) -> bytes:
        return Path(p).read_bytes()

    def write_text(self, p: PurePath, content: str, append: bool = False) -> None:
        with open(p, "a" if append else "w", encoding="utf-8") as fh:
            fh.write(content)

    # -- changes
    def makedirs(self, p: PurePath) -> None:
        Path(p).mkdir(parents=True, exist_ok=True)

    def move(self, src: PurePath, dst: PurePath) -> None:
        shutil.move(str(src), str(dst))

    def unlink(self, p: PurePath) -> None:
        Path(p).unlink()

    def rmdir(self, p: PurePath) -> None:
        Path(p).rmdir()

    def rmtree(self, p: PurePath) -> None:
        shutil.rmtree(p)

    # -- search fast path (remote backends may run grep on the host); None = not available
    def fast_search(self, base: PurePath, query: str, glob: str, ignore_case: bool,
                    ignores: set[str]) -> list[tuple[str, int, str]] | None:
        return None

    # -- shell
    def run(self, command: str, cwd: PurePath, cancel: threading.Event | None, timeout: int) -> RunResult:
        proc = subprocess.Popen(
            command, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, errors="replace", start_new_session=True,
        )
        out_parts: list[str] = []
        err_parts: list[str] = []
        readers = [
            threading.Thread(target=lambda: out_parts.append(proc.stdout.read()), daemon=True),
            threading.Thread(target=lambda: err_parts.append(proc.stderr.read()), daemon=True),
        ]
        for t in readers:
            t.start()
        started = time.monotonic()
        reason = ""
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                reason = "interrupted by user"
            elif timeout and time.monotonic() - started > timeout:
                reason = f"timed out after {timeout}s"
            if reason:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(3)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                break
            time.sleep(0.1)
        proc.wait()
        for t in readers:
            t.join()
        return RunResult(proc.returncode, "".join(out_parts), "".join(err_parts), reason)

    def close(self) -> None:
        pass
