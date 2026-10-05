"""Remote workspace over SSH: an SFTP-backed filesystem plus remote command execution.

SftpFS implements the same interface as fs.LocalFS, so every tool (and the sandbox
check in Workspace.resolve) works unchanged on a remote POSIX host.

Needs the optional dependency paramiko:  pip install 'llmcmd[ssh]'
"""

from __future__ import annotations

import base64
import functools
import hashlib
import os
import posixpath
import re
import shlex
import socket
import stat
import threading
import time
from pathlib import Path, PurePath, PurePosixPath
from typing import Callable

from .config import SSHHost
from .fs import Entry, RunResult

KNOWN_HOSTS = Path.home() / ".llmcmd" / "known_hosts"
_PID_MARK = "__LLMCMD_PID__:"


class RemoteError(Exception):
    """Could not connect to / log in on the remote host."""


def _paramiko():
    try:
        import paramiko
        return paramiko
    except ImportError:
        raise RemoteError("Working on remote hosts needs the 'paramiko' package. Install it with:\n"
                          "  pip install 'llmcmd[ssh]'      (or: pip install paramiko)") from None


def fingerprint(key) -> str:
    """OpenSSH-style SHA256 fingerprint of a host key."""
    digest = hashlib.sha256(key.asbytes()).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def _guard(method):
    """Turn SSH-level failures into OSError so tools report them like any I/O error,
    reconnecting first if the connection has dropped."""
    @functools.wraps(method)
    def wrapper(self, *a, **kw):
        paramiko = _paramiko()
        try:
            self._ensure()
            return method(self, *a, **kw)
        except (paramiko.SSHException, EOFError, ConnectionError, socket.timeout) as e:
            # ordinary file errors from SFTP (no such file, permission denied…) are plain
            # OSErrors and pass through untouched; only connection-level failures land here
            raise OSError(f"SSH connection to {self.label} failed: {e or type(e).__name__}") from None
    return wrapper


class SftpFS:
    kind = "ssh"

    def __init__(self, cfg: SSHHost, client, reconnect: Callable[[], object]) -> None:
        self.cfg = cfg
        self.label = cfg.label
        self._client = client
        self._reconnect = reconnect
        self._sftp = client.open_sftp()
        self.home = self._sftp.normalize(".")
        self._os = ""

    # ------------------------------------------------------------------ connection
    def _ensure(self) -> None:
        t = self._client.get_transport()
        if t is None or not t.is_active():
            self._client = self._reconnect()
            self._sftp = self._client.open_sftp()

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ paths
    def path(self, s: str) -> PurePath:
        s = s or "."
        if s == "~":
            s = self.home
        elif s.startswith("~/"):
            s = posixpath.join(self.home, s[2:])
        return PurePosixPath(s)

    @_guard
    def realpath(self, p: PurePath) -> PurePath:
        """Absolute path with symlinks resolved on the host. Parts that don't exist
        yet (a file about to be created) are kept as written."""
        cur = posixpath.normpath(str(p))
        if not posixpath.isabs(cur):
            cur = posixpath.normpath(posixpath.join(self.home, cur))
        tail: list[str] = []
        while True:
            try:
                real = self._sftp.normalize(cur)
                break
            except IOError:
                parent = posixpath.dirname(cur)
                if parent == cur:
                    real = cur
                    break
                tail.insert(0, posixpath.basename(cur))
                cur = parent
        return PurePosixPath(posixpath.join(real, *tail))

    def os_name(self) -> str:
        if not self._os:
            try:
                res = self.run("uname -sm", PurePosixPath(self.home), None, 15)
                self._os = res.out.strip() if res.returncode == 0 and res.out.strip() else "POSIX host"
            except OSError:
                self._os = "POSIX host"
        return self._os

    # ------------------------------------------------------------------ queries
    def _stat(self, p: PurePath):
        try:
            return self._sftp.stat(str(p))
        except IOError:
            return None

    @_guard
    def exists(self, p: PurePath) -> bool:
        return self._stat(p) is not None

    @_guard
    def is_dir(self, p: PurePath) -> bool:
        st = self._stat(p)
        return bool(st and stat.S_ISDIR(st.st_mode or 0))

    @_guard
    def is_file(self, p: PurePath) -> bool:
        st = self._stat(p)
        return bool(st and stat.S_ISREG(st.st_mode or 0))

    @_guard
    def stat(self, p: PurePath) -> tuple[bool, int, float]:
        st = self._sftp.stat(str(p))
        return stat.S_ISDIR(st.st_mode or 0), st.st_size or 0, float(st.st_mtime or 0)

    @_guard
    def scandir(self, p: PurePath) -> list[Entry]:
        out = []
        for a in self._sftp.listdir_attr(str(p)):
            mode = a.st_mode or 0
            link = stat.S_ISLNK(mode)
            is_dir = stat.S_ISDIR(mode)
            size = a.st_size or 0
            if link:  # one extra round trip, only for symlinks: describe what they point to
                st = self._stat(p / a.filename)
                is_dir = bool(st and stat.S_ISDIR(st.st_mode or 0))
                size = (st.st_size or 0) if st else 0
            out.append(Entry(a.filename, is_dir, 0 if is_dir else size, link))
        return out

    # ------------------------------------------------------------------ content
    @_guard
    def read_bytes(self, p: PurePath) -> bytes:
        with self._sftp.open(str(p), "rb") as f:
            f.prefetch()
            return f.read()

    @_guard
    def write_text(self, p: PurePath, content: str, append: bool = False) -> None:
        with self._sftp.open(str(p), "ab" if append else "wb") as f:
            f.set_pipelined(True)
            f.write(content.encode("utf-8"))

    # ------------------------------------------------------------------ changes
    @_guard
    def makedirs(self, p: PurePath) -> None:
        missing = []
        cur = p
        while self._stat(cur) is None:
            missing.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
        for d in reversed(missing):
            self._sftp.mkdir(str(d))

    @_guard
    def move(self, src: PurePath, dst: PurePath) -> None:
        st = self._stat(dst)
        if st and stat.S_ISDIR(st.st_mode or 0):  # like `mv file dir/`
            dst = dst / src.name
        try:
            self._sftp.posix_rename(str(src), str(dst))
        except IOError:
            self._sftp.rename(str(src), str(dst))

    @_guard
    def unlink(self, p: PurePath) -> None:
        self._sftp.remove(str(p))

    @_guard
    def rmdir(self, p: PurePath) -> None:
        self._sftp.rmdir(str(p))

    @_guard
    def rmtree(self, p: PurePath) -> None:
        for a in self._sftp.listdir_attr(str(p)):
            child = p / a.filename
            mode = a.st_mode or 0
            if stat.S_ISDIR(mode) and not stat.S_ISLNK(mode):
                self.rmtree.__wrapped__(self, child)
            else:
                self._sftp.remove(str(child))
        self._sftp.rmdir(str(p))

    # ------------------------------------------------------------------ search fast path
    def fast_search(self, base: PurePath, query: str, glob: str, ignore_case: bool,
                    ignores: set[str]) -> list[tuple[str, int, str]] | None:
        """Fixed-string search with one `grep` on the host. Returns (relative path, line
        number, text) rows, or None when grep can't do it (the caller then falls back
        to reading files over SFTP)."""
        if not query or "\n" in query:
            return None
        is_file = self.is_file(base)
        args = ["grep", "-nIHF"]
        if ignore_case:
            args.append("-i")
        if is_file:
            cwd, target = base.parent, base.name
        else:
            cwd, target = base, "."
            args.append("-r")
            if glob and glob != "*":
                args.append(f"--include={glob}")
            args += [f"--exclude-dir={d}" for d in sorted(ignores)]
        args += ["-e", query, "--", target]
        try:
            res = self.run(" ".join(shlex.quote(a) for a in args), cwd, None, 120)
        except OSError:
            return None
        if res.returncode == 1:
            return []      # grep: no matches
        if res.returncode != 0:
            return None    # grep missing, or an option it doesn't support
        rows = []
        for line in res.out.splitlines():
            m = re.match(r"^(?:\./)?(.*?):(\d+):(.*)$", line)
            if m:
                rows.append((m.group(1), int(m.group(2)), m.group(3)))
        return rows

    # ------------------------------------------------------------------ shell
    @_guard
    def run(self, command: str, cwd: PurePath, cancel: threading.Event | None, timeout: int) -> RunResult:
        """Run `command` with sh on the host, in `cwd`. Cancel/timeout kill its whole
        process group on the host, so nothing keeps running there."""
        script = f'echo "{_PID_MARK}$$" >&2\ncd -- {shlex.quote(str(cwd))} || exit 97\n{command}'
        chan = self._client.get_transport().open_session()
        chan.exec_command("sh -c " + shlex.quote(script))
        out, err = bytearray(), bytearray()

        def pump(recv, buf):
            try:
                while True:
                    data = recv(65536)
                    if not data:
                        break
                    buf.extend(data)
            except Exception:
                pass

        readers = [threading.Thread(target=pump, args=(chan.recv, out), daemon=True),
                   threading.Thread(target=pump, args=(chan.recv_stderr, err), daemon=True)]
        for t in readers:
            t.start()
        started = time.monotonic()
        reason = ""
        while not chan.exit_status_ready():
            if cancel is not None and cancel.is_set():
                reason = "interrupted by user"
            elif timeout and time.monotonic() - started > timeout:
                reason = f"timed out after {timeout}s"
            if reason:
                self._kill_remote(bytes(err))
                deadline = time.monotonic() + 3
                while not chan.exit_status_ready() and time.monotonic() < deadline:
                    time.sleep(0.05)
                break
            time.sleep(0.05)
        for t in readers:
            t.join(3)
        rc = chan.recv_exit_status() if chan.exit_status_ready() else None
        chan.close()
        err_text = err.decode(errors="replace")
        err_text = re.sub(rf"^{re.escape(_PID_MARK)}\d+\r?\n?", "", err_text, count=1)
        if rc == 97 and not out:
            err_text = err_text or f"cannot enter folder {cwd}"
        return RunResult(rc, out.decode(errors="replace"), err_text, reason)

    def _kill_remote(self, stderr_so_far: bytes) -> None:
        m = re.search(rf"{re.escape(_PID_MARK)}(\d+)".encode(), stderr_so_far)
        if not m:
            return
        pid = int(m.group(1))
        # Kill the command's whole process group (the shell and everything it started).
        # Without `ps`, fall back to the shell plus its direct children; the children are
        # looked up first, because they lose their parent the moment the shell dies.
        kill = (f"P={pid}; G=$(ps -o pgid= -p $P 2>/dev/null | tr -d ' '); "
                f"C=$(pgrep -P $P 2>/dev/null | tr '\\n' ' '); "
                f"if [ -n \"$G\" ] && kill -TERM -$G 2>/dev/null; then "
                # anything that ignores TERM gets KILL two seconds later, without making us wait
                f"( sleep 2; kill -KILL -$G 2>/dev/null ) </dev/null >/dev/null 2>&1 & "
                f"else kill -TERM $P $C 2>/dev/null; fi; true")
        try:
            chan = self._client.get_transport().open_session()
            chan.exec_command("sh -c " + shlex.quote(kill))
            deadline = time.monotonic() + 3
            while not chan.exit_status_ready() and time.monotonic() < deadline:
                time.sleep(0.05)
            chan.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------- connecting
def connect(cfg: SSHHost,
            confirm_host: Callable[[SSHHost, str, str], bool] | None = None,
            ask_password: Callable[[SSHHost], str | None] | None = None) -> SftpFS:
    """Log in to the host and return its filesystem.

    confirm_host(cfg, key_type, fingerprint) -> bool is asked when the host's key is
    not known yet. ask_password(cfg) -> str is used when no password/key is configured
    and key-based login didn't work.
    """
    paramiko = _paramiko()
    target = f"{cfg.label}"

    class HostKeyRejected(Exception):
        pass

    class AskPolicy(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            fp = fingerprint(key)
            if cfg.trust_new_host or (confirm_host and confirm_host(cfg, key.get_name(), fp)):
                client.get_host_keys().add(hostname, key.get_name(), key)
                try:
                    KNOWN_HOSTS.parent.mkdir(parents=True, exist_ok=True)
                    client.save_host_keys(str(KNOWN_HOSTS))
                except OSError:
                    pass
                return
            raise HostKeyRejected(fp)

    state = {"password": cfg.password}

    def open_client():
        c = paramiko.SSHClient()
        try:
            c.load_system_host_keys()
        except (OSError, paramiko.SSHException):
            pass
        if KNOWN_HOSTS.exists():
            try:
                c.load_host_keys(str(KNOWN_HOSTS))
            except (OSError, paramiko.SSHException):
                pass
        c.set_missing_host_key_policy(AskPolicy())
        kw = dict(hostname=cfg.host, port=cfg.port, username=cfg.username,
                  timeout=15, banner_timeout=20, auth_timeout=30)
        if cfg.key_file:
            kw.update(key_filename=os.path.expanduser(cfg.key_file), passphrase=cfg.passphrase,
                      look_for_keys=False, allow_agent=False)
        elif state["password"] is not None:
            kw.update(password=state["password"], look_for_keys=False, allow_agent=False)
        try:
            c.connect(**kw)
        except Exception:
            c.close()
            raise
        t = c.get_transport()
        if t is not None:
            t.set_keepalive(30)
        return c

    def checked():
        try:
            return open_client()
        except HostKeyRejected as e:
            raise RemoteError(
                f"Host key of {cfg.host} is not trusted (fingerprint {e}).\n"
                f"Connect once with `ssh -p {cfg.port} {cfg.username}@{cfg.host}` to accept it, "
                f"or set trust_new_host = true in [hosts.{cfg.name}].") from None
        except paramiko.BadHostKeyException as e:
            raise RemoteError(
                f"WARNING: the host key of {cfg.host} has CHANGED since the last connection.\n"
                f"This can mean the machine was reinstalled, or that someone is intercepting the "
                f"connection. Not connecting. ({e})") from None

    def login_failed(e: Exception) -> bool:
        # with no password, no key file and no usable agent/default keys, paramiko reports
        # "No authentication methods available" instead of an authentication failure
        return isinstance(e, paramiko.AuthenticationException) or \
            "no authentication methods" in str(e).lower()

    try:
        try:
            client = checked()
        except paramiko.SSHException as e:
            if login_failed(e) and state["password"] is None and not cfg.key_file and ask_password:
                pw = ask_password(cfg)
                if not pw:
                    raise RemoteError(f"Login to {target} cancelled.") from None
                state["password"] = pw
                client = checked()
            else:
                raise
    except RemoteError:
        raise
    except paramiko.SSHException as e:
        if login_failed(e):
            if cfg.key_file:
                how = "the SSH key was not accepted"
            elif state["password"] is not None:
                how = "wrong username or password?"
            else:
                how = "no password or key_file is set, and no SSH key was accepted"
            raise RemoteError(f"Login to {target} failed: {how} (check [hosts.{cfg.name}])") from None
        raise RemoteError(f"SSH error while connecting to {target}: {e}") from None
    except (socket.timeout, TimeoutError):
        raise RemoteError(f"Cannot reach {cfg.host} port {cfg.port}: connection timed out.") from None
    except OSError as e:
        raise RemoteError(f"Cannot reach {cfg.host} port {cfg.port}: {e.strerror or e}") from None

    try:
        return SftpFS(cfg, client, reconnect=checked)
    except Exception as e:
        client.close()
        raise RemoteError(f"Logged in to {target}, but its file service (SFTP) is not available: {e}") from None
