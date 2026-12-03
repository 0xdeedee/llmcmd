"""Filesystem and shell tools exposed to the model.

Every path is resolved relative to the workspace root and must stay inside it.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import threading
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any, Callable

from .fs import LocalFS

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
    kind: str  # "read" (no permission), "write", "exec" or "mcp" (needs permission)
    raw_args: bool = False         # func takes the arguments dict as it is (MCP tools)
    mcp: tuple[str, str] | None = None   # (server, tool name on the server) for MCP tools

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
    """The folder the model may work in. `fs` decides where that folder lives: on this
    machine (LocalFS, the default) or on a remote host over SSH (remote.SftpFS)."""

    root: PurePath
    ignores: set[str] = field(default_factory=lambda: set(DEFAULT_IGNORES))
    command_timeout: int = 0  # seconds; 0 = no timeout
    cancel: "threading.Event | None" = None  # set by the agent when the user interrupts
    fs: Any = field(default_factory=LocalFS)

    def __post_init__(self) -> None:
        self.root = self.fs.realpath(self.fs.path(str(self.root)))

    # ------------------------------------------------------------------ helpers
    @property
    def is_remote(self) -> bool:
        return self.fs.kind != "local"

    def display(self, limit: int = 40) -> str:
        """Short name of the workspace for titles: ~/devel/x, or user@host:/path."""
        if self.is_remote:  # always keep the host visible; shorten the path instead
            head, path = f"{self.fs.label}:", str(self.root)
            room = max(8, limit - len(head))
            return head + (path if len(path) <= room else "…" + path[-(room - 1):])
        else:
            try:
                s = "~/" + Path(self.root).relative_to(Path.home()).as_posix()
            except ValueError:
                s = str(self.root)
        return s if len(s) <= limit else "…" + s[-(limit - 1):]

    def state_dir(self) -> Path:
        """Local folder for llmcmd's own per-workspace state (permissions)."""
        if self.is_remote:
            safe = re.sub(r"[^A-Za-z0-9_.@-]+", "_", f"{self.fs.label}{self.root}").strip("_")
            return Path.home() / ".llmcmd" / "remotes" / safe
        return Path(self.root) / ".llmcmd"

    def resolve(self, path: str | None) -> PurePath:
        p = self.fs.path(path or ".")
        if not p.is_absolute():
            p = self.root / p
        p = self.fs.realpath(p)
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"Path '{path}' is outside the workspace root {self.root}")
        return p

    def rel(self, p: PurePath) -> str:
        r = p.relative_to(self.root).as_posix()
        return r or "."

    def _walk(self, base: PurePath):
        """Top-down walk like os.walk: yields (dir, dirnames, filenames), sorted, skipping
        ignored folders. Callers may prune `dirnames` in place. Symlinked folders are
        listed but not followed."""
        try:
            entries = self.fs.scandir(base)
        except OSError:
            return
        dirnames = sorted(e.name for e in entries if e.is_dir and e.name not in self.ignores)
        links = {e.name for e in entries if e.is_dir and e.is_link}
        filenames = sorted(e.name for e in entries if not e.is_dir)
        yield base, dirnames, filenames
        for name in dirnames:
            if name not in links:
                yield from self._walk(base / name)

    # ------------------------------------------------------------------ read tools
    def list_dir(self, path: str = ".", recursive: bool = False, max_depth: int = 0) -> str:
        base = self.resolve(path)
        if not self.fs.is_dir(base):
            raise ToolError(f"Not a directory: {path}")
        lines: list[str] = []
        if not recursive:
            for e in sorted(self.fs.scandir(base), key=lambda x: (not x.is_dir, x.name.lower())):
                if e.name == ".llmcmd":
                    continue
                if e.is_dir:
                    tag = "  (ignored)" if e.name in self.ignores else ""
                    lines.append(f"{e.name}/{tag}")
                else:
                    lines.append(f"{e.name}  ({e.size} B)")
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
        if not self.fs.is_file(p):
            raise ToolError(f"Not a file: {path}")
        raw = self.fs.read_bytes(p)
        if b"\x00" in raw[:8000]:
            return f"[binary file, {len(raw)} bytes]"
        lines = raw.decode(errors="replace").splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), int(end_line)) if end_line else len(lines)
        body = "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(start, end + 1))
        return f"{self.rel(p)} (lines {start}-{end} of {len(lines)})\n{body}"

    def find_files(self, pattern: str, path: str = ".") -> str:
        base = self.resolve(path)
        hits = []
        for dirpath, dirnames, filenames in self._walk(base):
            for name, is_dir in [(d, True) for d in dirnames] + [(f, False) for f in filenames]:
                full = dirpath / name
                relp = full.relative_to(base).as_posix()
                if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(relp, pattern):
                    hits.append(self.rel(full) + ("/" if is_dir else ""))
        return "\n".join(hits) or "No matches."

    def search_text(self, query: str, path: str = ".", glob: str = "*",
                    regex: bool = False, ignore_case: bool = True) -> str:
        base = self.resolve(path)
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(query if regex else re.escape(query), flags)
        except re.error as e:
            raise ToolError(f"Bad regex: {e}")
        is_file = self.fs.is_file(base)
        if not regex:
            # remote hosts: one `grep` on the host instead of fetching every file
            fast = self.fs.fast_search(base, query, glob, ignore_case, self.ignores)
            if fast is not None:
                rows = [(self.rel(base) if is_file else self.rel(base / relp), n, text)
                        for relp, n, text in fast]
                return "\n".join(f"{f}:{n}: {t.strip()}" for f, n, t in sorted(rows)) or "No matches."
        files = [base] if is_file else (
            dp / f for dp, _, fs in self._walk(base) for f in fs if fnmatch.fnmatch(f, glob)
        )
        out: list[str] = []
        for f in files:
            try:
                data = self.fs.read_bytes(f)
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
        if not self.fs.exists(p):
            raise ToolError(f"Does not exist: {path}")
        is_dir, size, mtime = self.fs.stat(p)
        kind = "directory" if is_dir else "file"
        return f"{self.rel(p)}: {kind}, {size} bytes, modified {int(mtime)}"

    # ------------------------------------------------------------------ write tools
    def write_file(self, path: str, content: str, append: bool = False) -> str:
        p = self.resolve(path)
        if self.fs.is_dir(p):
            raise ToolError(f"{path} is a directory")
        self.fs.makedirs(p.parent)
        existed = self.fs.exists(p)
        self.fs.write_text(p, content, append=append)
        verb = "Appended to" if append else ("Overwrote" if existed else "Created")
        return f"{verb} {self.rel(p)} ({len(content.encode())} bytes)"

    def edit_file(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        p = self.resolve(path)
        if not self.fs.is_file(p):
            raise ToolError(f"Not a file: {path}")
        try:
            text = self.fs.read_bytes(p).decode("utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"{path} is not a UTF-8 text file")
        count = text.count(old_text)
        if count == 0:
            raise ToolError("old_text not found in file; read the file and copy the exact text")
        if count > 1 and not replace_all:
            raise ToolError(f"old_text occurs {count} times; give more context or set replace_all")
        text = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        self.fs.write_text(p, text)
        return f"Edited {self.rel(p)} ({count if replace_all else 1} replacement(s))"

    def make_dir(self, path: str) -> str:
        p = self.resolve(path)
        self.fs.makedirs(p)
        return f"Directory ready: {self.rel(p)}/"

    def move_path(self, source: str, destination: str) -> str:
        s, d = self.resolve(source), self.resolve(destination)
        if not self.fs.exists(s):
            raise ToolError(f"Does not exist: {source}")
        if s == self.root:
            raise ToolError("Refusing to move the workspace root")
        self.fs.makedirs(d.parent)
        self.fs.move(s, d)
        return f"Moved {self.rel(s)} -> {self.rel(d)}"

    def delete_path(self, path: str, recursive: bool = False) -> str:
        p = self.resolve(path)
        if p == self.root:
            raise ToolError("Refusing to delete the workspace root")
        if not self.fs.exists(p):
            raise ToolError(f"Does not exist: {path}")
        if self.fs.is_dir(p):
            if recursive:
                self.fs.rmtree(p)
            else:
                self.fs.rmdir(p)  # only empty dirs
        else:
            self.fs.unlink(p)
        return f"Deleted {self.rel(p)}"

    # ------------------------------------------------------------------ exec tool
    def run_command(self, command: str, cwd: str = ".") -> str:
        """Run a shell command. No time limit by default; Esc (cancel) kills it."""
        wd = self.resolve(cwd)
        res = self.fs.run(command, wd, self.cancel, self.command_timeout)
        out = res.out
        if res.err:
            out += ("\n[stderr]\n" if out else "[stderr]\n") + res.err
        head = f"[exit code {res.returncode}]" + (f" [{res.reason}]" if res.reason else "")
        return f"{head}\n{out}".rstrip()


def command_program(command: str) -> str:
    """The program name of a shell command's first part (see command_programs for all of them)."""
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


# Programs that run code given on their own command line, or with other privileges: approving
# them once would approve anything, so they're asked about every time.
_SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh"}
_INLINE = {"python": ("-c",), "python3": ("-c",), "python2": ("-c",), "node": ("-e", "--eval", "-p"),
           "perl": ("-e", "-E"), "ruby": ("-e",), "php": ("-r",), "osascript": ("-e",)}
_ALWAYS_ASK = {"sudo", "su", "doas", "eval", "pkexec"}
_WRAPPERS = {"env", "time", "nohup", "nice", "command", "builtin", "exec", "xargs", "timeout", "stdbuf"}
# Shell keywords: the first group is followed by a command (`then rm x`), the second starts or
# ends a construct and runs nothing itself (`for f in *`, `fi`).
_KEYWORDS_BEFORE_COMMAND = {"if", "then", "else", "elif", "do", "while", "until"}
_KEYWORDS_NO_COMMAND = {"for", "select", "case", "esac", "fi", "done", "function"}


def command_programs(command: str) -> list[tuple[str, str]]:
    """Every program a shell command runs, in order, as (permission name, reason to always ask).

    The command is split at ;, &&, ||, |, & and line ends, so `git status && rm -rf build`
    yields both git and rm; shell keywords (`if … then rm x`) are looked through. The reason
    is "" for ordinary programs (asked once, then remembered) and a short text for ones that
    are asked about every time: shells and interpreters running inline code (`bash -c`,
    `python -c` …), sudo-like programs, command and process substitution, here-documents."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, why: str = "") -> None:
        key = name + (" (inline code)" if why == "inline code" else "")
        if key not in seen:
            seen.add(key)
            out.append((key, why))

    if "$(" in command or "`" in command or "<(" in command or ">(" in command:
        add("command substitution", "runs a command hidden inside $(…), <(…) or backticks")
    if "<<" in command:
        # the text after it is input (often code for a shell or interpreter), not commands:
        # ask every time, and read program names only up to the end of that line
        add("here-document", "runs or feeds text written inside the command")
        command = command[:command.index("<<")] + command[command.index("<<"):].split("\n", 1)[0]
    command = command.replace("\\\n", " ")       # a backslash at a line end joins the lines
    lex = shlex.shlex(command, posix=True, punctuation_chars="();<>|&\n")
    lex.whitespace = " \t\r"              # a line end separates commands, like ;
    lex.commenters = ""                    # (shlex would swallow the line end after a # comment)
    lex.whitespace_split = True
    try:
        tokens = list(lex)
    except ValueError:                     # unbalanced quotes: fall back to plain words
        tokens = command.split()
    segment: list[str] = []
    piped = False                           # this segment reads the previous one's output
    for tok in tokens + [";"]:
        if tok and (set(tok) <= set(";&|()\n") or (set(tok) <= set("<>()") and "(" in tok)):
            for n, w in enumerate(segment):
                if w.startswith("#"):       # a comment runs to the end of the line
                    del segment[n:]
                    break
            words = [w for w in segment if w not in ("!", "{", "}")]
            segment = []
            from_pipe, piped = piped, tok == "|"
            # skip VAR=value assignments and wrappers like env/time/nohup/xargs (and their flags)
            i = 0
            while i < len(words):
                w = words[i]
                if "=" in w and not w.startswith(("=", "/", ".", "-")) and w.split("=")[0].isidentifier():
                    i += 1
                elif w in _KEYWORDS_BEFORE_COMMAND:
                    i += 1
                elif w in _KEYWORDS_NO_COMMAND:
                    i = len(words)
                elif os.path.basename(w) in _WRAPPERS:
                    i += 1
                    while i < len(words) and words[i].startswith("-"):
                        i += 1
                    if os.path.basename(words[i - 1]) == "timeout" and i < len(words):
                        i += 1                    # timeout's duration
                else:
                    break
            if i >= len(words):
                continue
            prog = os.path.basename(words[i])
            rest = words[i + 1:]
            if prog in _ALWAYS_ASK:
                add(prog, f"{prog} can run anything")
                # what it runs counts too (sudo rm …)
                inner = [w for w in rest if not w.startswith("-")]
                if inner and prog != "eval":
                    add(os.path.basename(inner[0]))
            elif prog in _SHELLS and any(r == "-c" or (r.startswith("-") and not r.startswith("--") and "c" in r)
                                         for r in rest):
                add(prog, "inline code")
            elif prog in _INLINE and any(r in _INLINE[prog] for r in rest):
                add(prog, "inline code")
            elif from_pipe and (prog in _SHELLS or prog in _INLINE) \
                    and not any(not r.startswith("-") for r in rest):
                add(prog, "inline code")           # `curl … | sh`: runs whatever comes down the pipe
            else:
                add(prog)
        else:
            segment.append(tok)
    return out or [(command.strip(), "")]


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
    if tool.raw_args:                     # the server checks its own arguments
        return tool.func(args)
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
