"""Filesystem and shell tools exposed to the model.

Every path is resolved relative to the workspace root and must stay inside it.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Directories never descended into when scanning/searching.
DEFAULT_IGNORES = {
    ".git", "build", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".idea", ".vscode", ".llmcmd", "dist",
}



class ToolError(Exception):
    pass


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., str]
    kind: str  # "read" (no permission), "write" or "exec" (needs permission)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


@dataclass
class Workspace:
    root: Path
    ignores: set[str] = field(default_factory=lambda: set(DEFAULT_IGNORES))
    command_timeout: int = 0  # seconds; 0 = no timeout
    cancel: "threading.Event | None" = None  # set by the agent when the user interrupts

    def __post_init__(self) -> None:
        self.root = self.root.resolve()

    # ------------------------------------------------------------------ helpers
    def resolve(self, path: str | None) -> Path:
        p = Path(os.path.expanduser(path or "."))
        if not p.is_absolute():
            p = self.root / p
        p = p.resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"Path '{path}' is outside the workspace root {self.root}")
        return p

    def rel(self, p: Path) -> str:
        r = p.relative_to(self.root).as_posix()
        return r or "."

    def _walk(self, base: Path):
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in self.ignores)
            yield Path(dirpath), dirnames, sorted(filenames)

    # ------------------------------------------------------------------ read tools
    def list_dir(self, path: str = ".", recursive: bool = False, max_depth: int = 0) -> str:
        base = self.resolve(path)
        if not base.is_dir():
            raise ToolError(f"Not a directory: {path}")
        lines: list[str] = []
        if not recursive:
            for e in sorted(base.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                if e.name == ".llmcmd":
                    continue
                if e.is_dir():
                    tag = "  (ignored)" if e.name in self.ignores else ""
                    lines.append(f"{e.name}/{tag}")
                else:
                    lines.append(f"{e.name}  ({e.stat().st_size} B)")
        else:
            for dirpath, dirnames, filenames in self._walk(base):
                depth = len(dirpath.relative_to(base).parts)
                if max_depth and depth >= max_depth:
                    dirnames[:] = []
                indent = "  " * depth
                if dirpath != base:
                    lines.append(f"{'  ' * (depth - 1)}{dirpath.name}/")
                for f in filenames:
                    lines.append(f"{indent}{f}")
        return "\n".join(lines) or "(empty directory)"

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"Not a file: {path}")
        raw = p.read_bytes()
        if b"\x00" in raw[:8000]:
            return f"[binary file, {p.stat().st_size} bytes]"
        lines = raw.decode(errors="replace").splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), int(end_line)) if end_line else len(lines)
        body = "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(start, end + 1))
        return f"{self.rel(p)} (lines {start}-{end} of {len(lines)})\n{body}"

    def find_files(self, pattern: str, path: str = ".") -> str:
        base = self.resolve(path)
        hits = []
        for dirpath, dirnames, filenames in self._walk(base):
            for name in dirnames + filenames:
                full = dirpath / name
                relp = full.relative_to(base).as_posix()
                if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(relp, pattern):
                    hits.append(self.rel(full) + ("/" if full.is_dir() else ""))
        return "\n".join(hits) or "No matches."

    def search_text(self, query: str, path: str = ".", glob: str = "*",
                    regex: bool = False, ignore_case: bool = True) -> str:
        base = self.resolve(path)
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(query if regex else re.escape(query), flags)
        except re.error as e:
            raise ToolError(f"Bad regex: {e}")
        files = [base] if base.is_file() else (
            dp / f for dp, _, fs in self._walk(base) for f in fs if fnmatch.fnmatch(f, glob)
        )
        out: list[str] = []
        for f in files:
            try:
                data = f.read_bytes()
                if b"\x00" in data[:8000]:
                    continue
                for n, line in enumerate(data.decode(errors="replace").splitlines(), 1):
                    if rx.search(line):
                        out.append(f"{self.rel(f)}:{n}: {line.strip()}")
            except OSError:
                continue
        return "\n".join(out) or "No matches."

    def file_info(self, path: str) -> str:
        p = self.resolve(path)
        if not p.exists():
            raise ToolError(f"Does not exist: {path}")
        st = p.stat()
        kind = "directory" if p.is_dir() else "file"
        return f"{self.rel(p)}: {kind}, {st.st_size} bytes, modified {int(st.st_mtime)}"

    # ------------------------------------------------------------------ write tools
    def write_file(self, path: str, content: str, append: bool = False) -> str:
        p = self.resolve(path)
        if p.is_dir():
            raise ToolError(f"{path} is a directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        existed = p.exists()
        with open(p, "a" if append else "w", encoding="utf-8") as fh:
            fh.write(content)
        verb = "Appended to" if append else ("Overwrote" if existed else "Created")
        return f"{verb} {self.rel(p)} ({len(content.encode())} bytes)"

    def edit_file(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"Not a file: {path}")
        text = p.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count == 0:
            raise ToolError("old_text not found in file; read the file and copy the exact text")
        if count > 1 and not replace_all:
            raise ToolError(f"old_text occurs {count} times; give more context or set replace_all")
        text = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        p.write_text(text, encoding="utf-8")
        return f"Edited {self.rel(p)} ({count if replace_all else 1} replacement(s))"

    def make_dir(self, path: str) -> str:
        p = self.resolve(path)
        p.mkdir(parents=True, exist_ok=True)
        return f"Directory ready: {self.rel(p)}/"

    def move_path(self, source: str, destination: str) -> str:
        s, d = self.resolve(source), self.resolve(destination)
        if not s.exists():
            raise ToolError(f"Does not exist: {source}")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(s), str(d))
        return f"Moved {self.rel(s)} -> {self.rel(d)}"

    def delete_path(self, path: str, recursive: bool = False) -> str:
        p = self.resolve(path)
        if p == self.root:
            raise ToolError("Refusing to delete the workspace root")
        if not p.exists():
            raise ToolError(f"Does not exist: {path}")
        if p.is_dir():
            if recursive:
                shutil.rmtree(p)
            else:
                p.rmdir()  # only empty dirs
        else:
            p.unlink()
        return f"Deleted {self.rel(p)}"

    # ------------------------------------------------------------------ exec tool
    def run_command(self, command: str, cwd: str = ".") -> str:
        """Run a shell command. No time limit by default; Esc (cancel) kills it."""
        wd = self.resolve(cwd)
        proc = subprocess.Popen(
            command, shell=True, cwd=wd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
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
            if self.cancel is not None and self.cancel.is_set():
                reason = "interrupted by user"
            elif self.command_timeout and time.monotonic() - started > self.command_timeout:
                reason = f"timed out after {self.command_timeout}s"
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
        out = "".join(out_parts)
        err = "".join(err_parts)
        if err:
            out += ("\n[stderr]\n" if out else "[stderr]\n") + err
        head = f"[exit code {proc.returncode}]" + (f" [{reason}]" if reason else "")
        return f"{head}\n{out}".rstrip()

def command_program(command: str) -> str:
    """The program name of a shell command, used as its permission key."""
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split()
    # skip leading VAR=value assignments
    for part in parts:
        if "=" in part and not part.startswith(("=", "/", ".")) and part.split("=")[0].isidentifier():
            continue
        return os.path.basename(part)
    return command.strip()


def build_tools(ws: Workspace) -> dict[str, Tool]:
    S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}

    def d(desc: str, base: dict) -> dict:
        return {**base, "description": desc}

    tools = [
        Tool("list_dir", "List a directory. Use recursive=true for a full tree (build/.git etc. are skipped); max_depth limits depth (0 = unlimited).",
             _obj({"path": d("Directory path relative to workspace root", S),
                   "recursive": B, "max_depth": I}, []), ws.list_dir, "read"),
        Tool("read_file", "Read a text file with line numbers. Optionally a line range.",
             _obj({"path": S, "start_line": I, "end_line": I}, ["path"]), ws.read_file, "read"),
        Tool("find_files", "Find files/dirs by glob pattern, e.g. '*.py' or 'src/**/test_*'.",
             _obj({"pattern": S, "path": S}, ["pattern"]), ws.find_files, "read"),
        Tool("search_text", "Search file contents (like grep). Returns path:line: text.",
             _obj({"query": S, "path": S, "glob": d("Filename filter, e.g. '*.c'", S),
                   "regex": B, "ignore_case": B}, ["query"]), ws.search_text, "read"),
        Tool("file_info", "Get size/type/mtime of a path.",
             _obj({"path": S}, ["path"]), ws.file_info, "read"),
        Tool("write_file", "Create or overwrite a file with the given full content (parent dirs are created).",
             _obj({"path": S, "content": S, "append": B}, ["path", "content"]), ws.write_file, "write"),
        Tool("edit_file", "Replace an exact snippet of text in an existing file. Read the file first.",
             _obj({"path": S, "old_text": S, "new_text": S, "replace_all": B},
                  ["path", "old_text", "new_text"]), ws.edit_file, "write"),
        Tool("make_dir", "Create a directory (and parents).",
             _obj({"path": S}, ["path"]), ws.make_dir, "write"),
        Tool("move_path", "Move or rename a file or directory.",
             _obj({"source": S, "destination": S}, ["source", "destination"]), ws.move_path, "write"),
        Tool("delete_path", "Delete a file, or a directory (recursive=true for non-empty).",
             _obj({"path": S, "recursive": B}, ["path"]), ws.delete_path, "write"),
        Tool("run_command", "Run a shell command in the workspace and return exit code + output.",
             _obj({"command": S, "cwd": d("Working dir relative to root", S)}, ["command"]),
             ws.run_command, "exec"),
    ]
    return {t.name: t for t in tools}


def call_tool(tool: Tool, args: dict[str, Any]) -> str:
    allowed = set(tool.parameters.get("properties", {}))
    clean = {k: v for k, v in args.items() if k in allowed and v is not None}
    missing = [r for r in tool.parameters.get("required", []) if r not in clean]
    if missing:
        raise ToolError(f"Missing required argument(s): {', '.join(missing)}")
    # coerce common type slips from small models
    for k, v in list(clean.items()):
        t = tool.parameters["properties"][k].get("type")
        if t == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
            clean[k] = int(v)
        elif t == "boolean" and isinstance(v, str):
            clean[k] = v.strip().lower() in ("true", "1", "yes")
    return tool.func(**clean)
