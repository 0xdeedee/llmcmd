"""MCP (Model Context Protocol) client: llmcmd's model uses the tools of MCP servers.

A server's tools become ordinary llmcmd tools named <server>__<tool>, e.g. kicad__add_symbol.
Tools a server marks read-only run straight away; the others ask for approval like write_file
does (or not, for servers and tools you trust in the config).

Servers are configured in the `mcpServers` format of Claude Desktop, Claude Code, Cursor and
Cline, so an existing file works as it is:

    ~/.llmcmd/mcp.json                     always read, if it exists
    --mcp-config PATH                      more files; "claude-desktop" and "cursor" name theirs

    {"mcpServers": {
        "kicad": {"command": "uvx", "args": ["kicad-mcp"], "env": {"KICAD_DIR": "..."}},
        "web":   {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${TOKEN}"}},
        "big":   {"command": "big-server", "disabled": true}
    }}

Extra keys llmcmd understands for a server: disabled (don't start it), autostart (false: start it
only with /mcp on NAME), trust (no approval for any of its tools), autoApprove (tools needing no
approval), tools / excludeTools (which tools the model sees), timeout (seconds per tool call,
default 300), startupTimeout (seconds, default 60), cwd.

Transports: stdio (a local program) and streamable HTTP (a URL). Only standard library.
"""

from __future__ import annotations

import http.client
import itertools
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .tools import Tool, ToolError

PROTOCOL_VERSION = "2025-06-18"
USER_CONFIG = Path.home() / ".llmcmd" / "mcp.json"
LOG_DIR = Path.home() / ".llmcmd" / "mcp-logs"
MAX_RESULT = 30000            # characters of a tool result the model gets
MAX_DESCRIPTION = 1200        # characters of a tool description (they all cost context)
CALL_TIMEOUT = 300.0
START_TIMEOUT = 60.0

KNOWN_CONFIGS = {
    "claude-desktop": [Path.home() / "Library/Application Support/Claude/claude_desktop_config.json",
                       Path.home() / ".config/Claude/claude_desktop_config.json"],
    "cursor": [Path.home() / ".cursor/mcp.json"],
}


class McpError(ToolError):
    pass


# ---------------------------------------------------------------------------- config
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    """${VAR} and ${VAR:-default} in strings, as Claude Code does."""
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def config_path(spec: str) -> Path:
    if spec in KNOWN_CONFIGS:
        for p in KNOWN_CONFIGS[spec]:
            if p.exists():
                return p
        return KNOWN_CONFIGS[spec][0]
    return Path(spec).expanduser()


def load_config(paths: list[str] | None = None, user: bool = True) -> tuple[dict[str, dict], list[str]]:
    """The servers from ~/.llmcmd/mcp.json and the given files (later ones win).
    Returns (servers, problems); a broken file is reported, not fatal."""
    servers: dict[str, dict] = {}
    problems: list[str] = []
    files = ([USER_CONFIG] if user and USER_CONFIG.exists() else []) + [config_path(p) for p in paths or []]
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except OSError as e:
            problems.append(f"{f}: {e.strerror or e}")
            continue
        except ValueError as e:
            problems.append(f"{f}: not valid JSON ({e})")
            continue
        block = data.get("mcpServers", data.get("servers")) if isinstance(data, dict) else None
        if not isinstance(block, dict):
            problems.append(f"{f}: no \"mcpServers\" in it")
            continue
        for name, cfg in block.items():
            if not isinstance(cfg, dict):
                problems.append(f"{f}: server {name!r} is not an object")
            elif not (cfg.get("command") or cfg.get("url")):
                problems.append(f"{f}: server {name!r} has neither \"command\" nor \"url\"")
            else:
                servers[name] = dict(_expand(cfg), _file=str(f))
    return servers, problems


# ---------------------------------------------------------------------------- transports
class _Pending:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.reply: dict | None = None


class StdioTransport:
    """A local server program speaking JSON-RPC, one message per line, on stdin/stdout."""

    kind = "stdio"

    def __init__(self, name: str, cfg: dict, on_message: Callable[[dict], None]) -> None:
        self.name, self.cfg, self.on_message = name, cfg, on_message
        self.proc: subprocess.Popen | None = None
        self._write = threading.Lock()
        self.log = LOG_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.log"

    def start(self) -> None:
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (self.cfg.get("env") or {}).items()})
        cmd = [str(self.cfg["command"])] + [str(a) for a in self.cfg.get("args") or []]
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(self.log, "ab")
        log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n".encode())
        log.flush()
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                         env=env, cwd=self.cfg.get("cwd") or None, start_new_session=True)
        except OSError as e:
            raise McpError(f"can't start {cmd[0]!r}: {e.strerror or e}") from None
        finally:
            log.close()
        threading.Thread(target=self._read, daemon=True, name=f"mcp-{self.name}").start()

    def _read(self) -> None:
        assert self.proc and self.proc.stdout
        for raw in self.proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue                     # servers sometimes print stray text; skip it
            for m in msg if isinstance(msg, list) else [msg]:
                if isinstance(m, dict):
                    self.on_message(m)
        self.on_message({"_closed": True})

    def send(self, msg: dict) -> None:
        if not self.alive:
            raise McpError("the server is not running")
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode()
        try:
            with self._write:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise McpError(f"the server stopped ({e})") from None

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self) -> None:
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()


class HttpTransport:
    """Streamable HTTP: each message is a POST; the reply is JSON or a short event stream."""

    kind = "http"

    def __init__(self, name: str, cfg: dict, on_message: Callable[[dict], None]) -> None:
        self.name, self.cfg, self.on_message = name, cfg, on_message
        self.url = urllib.parse.urlsplit(str(cfg["url"]))
        self.headers = {str(k): str(v) for k, v in (cfg.get("headers") or {}).items()}
        self.session: str | None = None
        self.open = False
        self.timeout = float(cfg.get("timeout") or CALL_TIMEOUT)

    def start(self) -> None:
        if self.url.scheme not in ("http", "https") or not self.url.hostname:
            raise McpError(f"not an http(s) URL: {self.cfg['url']}")
        self.open = True

    def _conn(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        return cls(self.url.hostname, self.url.port, timeout=self.timeout)

    def _path(self) -> str:
        return (self.url.path or "/") + (f"?{self.url.query}" if self.url.query else "")

    def send(self, msg: dict) -> None:
        """POST one message; whatever comes back (replies, server requests) goes to on_message.
        Runs in a thread per request, so a slow tool call doesn't block the others."""
        if not self.open:
            raise McpError("the server connection is closed")
        threading.Thread(target=self._post, args=(msg,), daemon=True).start()

    def _post(self, msg: dict) -> None:
        body = json.dumps(msg, ensure_ascii=False).encode()
        headers = dict(self.headers, **{"Content-Type": "application/json",
                                        "Accept": "application/json, text/event-stream",
                                        "MCP-Protocol-Version": PROTOCOL_VERSION})
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        conn = self._conn()
        try:
            conn.request("POST", self._path(), body=body, headers=headers)
            resp = conn.getresponse()
            sid = resp.getheader("Mcp-Session-Id")
            if sid:
                self.session = sid
            if resp.status in (202, 204) or "id" not in msg or "method" not in msg:
                resp.read()
                return
            if resp.status >= 400:
                text = resp.read().decode(errors="replace")[:300]
                self._fail(msg, f"HTTP {resp.status}: {text or resp.reason}")
                return
            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                data: list[str] = []
                for raw in resp:
                    line = raw.decode(errors="replace").rstrip("\r\n")
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        answered = self._deliver("\n".join(data))
                        data = []
                        if msg.get("id") in answered:
                            break
                if data:
                    self._deliver("\n".join(data))
            else:
                self._deliver(resp.read().decode(errors="replace"))
        except (OSError, http.client.HTTPException) as e:
            self._fail(msg, f"connection failed: {e}")
        finally:
            conn.close()

    def _deliver(self, text: str) -> set:
        """Hands the messages on; returns the ids of the requests they answer."""
        try:
            obj = json.loads(text)
        except ValueError:
            return set()
        answered = set()
        for m in obj if isinstance(obj, list) else [obj]:
            if isinstance(m, dict):
                if "id" in m and ("result" in m or "error" in m):
                    answered.add(m["id"])
                self.on_message(m)
        return answered

    def _fail(self, msg: dict, why: str) -> None:
        self.on_message({"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32000, "message": why}})

    @property
    def alive(self) -> bool:
        return self.open

    def close(self) -> None:
        if self.open and self.session:
            try:
                conn = self._conn()
                conn.request("DELETE", self._path(), headers=dict(self.headers, **{"Mcp-Session-Id": self.session}))
                conn.getresponse().read()
                conn.close()
            except (OSError, http.client.HTTPException):
                pass
        self.open = False


# ---------------------------------------------------------------------------- one server
class McpServer:
    def __init__(self, name: str, cfg: dict, root: str | None = None) -> None:
        self.name = name
        self.cfg = cfg
        self.root = root                  # advertised as the client's root (local workspaces)
        self.state = "off"                # off · starting · ready · failed
        self.error = ""
        self.tools: list[dict] = []
        self.info: dict = {}
        self.instructions = ""
        self.tools_changed = False
        self._ids = itertools.count(1)
        self._pending: dict[Any, _Pending] = {}
        self._lock = threading.Lock()
        self.transport: StdioTransport | HttpTransport | None = None

    @property
    def enabled(self) -> bool:
        return not self.cfg.get("disabled") and self.cfg.get("enabled", True) is not False

    @property
    def autostart(self) -> bool:
        return self.enabled and self.cfg.get("autostart", True) is not False

    @property
    def where(self) -> str:
        if self.cfg.get("url"):
            return str(self.cfg["url"])
        return " ".join([str(self.cfg.get("command"))] + [str(a) for a in self.cfg.get("args") or []])

    # ------------------------------------------------------------------ messages
    def _on_message(self, msg: dict) -> None:
        if msg.get("_closed"):
            if self.state == "ready":
                self.state, self.error = "failed", "the server program exited"
            with self._lock:
                waiting = list(self._pending.values())
            for p in waiting:
                p.reply = {"error": {"code": -32000, "message": "the server program exited"}}
                p.event.set()
            return
        if "method" in msg:
            if "id" in msg:
                self._answer_server(msg)
            elif msg["method"] == "notifications/tools/list_changed":
                self.tools_changed = True
            return
        with self._lock:
            p = self._pending.get(msg.get("id"))
        if p is not None:
            p.reply = msg
            p.event.set()

    def _answer_server(self, msg: dict) -> None:
        """Requests the server sends us: ping and roots are answered, the rest declined."""
        method = msg["method"]
        if method == "ping":
            out = {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
        elif method == "roots/list" and self.root:
            out = {"jsonrpc": "2.0", "id": msg["id"], "result": {"roots": [
                {"uri": Path(self.root).as_uri(), "name": Path(self.root).name}]}}
        else:
            out = {"jsonrpc": "2.0", "id": msg["id"],
                   "error": {"code": -32601, "message": f"llmcmd doesn't support {method}"}}
        try:
            self.transport.send(out)
        except McpError:
            pass

    def request(self, method: str, params: dict | None = None, timeout: float = CALL_TIMEOUT,
                cancel: threading.Event | None = None) -> dict:
        if self.transport is None or not self.transport.alive:
            raise McpError(f"MCP server {self.name} is not running")
        rid = next(self._ids)
        p = _Pending()
        with self._lock:
            self._pending[rid] = p
        try:
            self.transport.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            deadline = time.monotonic() + timeout
            while not p.event.wait(0.2):
                if cancel is not None and cancel.is_set():
                    self.notify("notifications/cancelled", {"requestId": rid, "reason": "interrupted by the user"})
                    raise McpError("Interrupted by user")
                if time.monotonic() > deadline:
                    self.notify("notifications/cancelled", {"requestId": rid, "reason": "timed out"})
                    raise McpError(f"{self.name} didn't answer {method} within {timeout:.0f}s")
        finally:
            with self._lock:
                self._pending.pop(rid, None)
        reply = p.reply or {}
        if "error" in reply:
            err = reply["error"] or {}
            raise McpError(f"{self.name}: {err.get('message', err)}")
        return reply.get("result") or {}

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method}
        if params:
            msg["params"] = params
        try:
            if self.transport is not None:
                self.transport.send(msg)
        except McpError:
            pass

    # ------------------------------------------------------------------ life
    def start(self) -> None:
        self.stop()
        self.state, self.error = "starting", ""
        cls = HttpTransport if self.cfg.get("url") else StdioTransport
        self.transport = cls(self.name, self.cfg, self._on_message)
        timeout = float(self.cfg.get("startupTimeout") or START_TIMEOUT)
        try:
            self.transport.start()
            res = self.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"roots": {"listChanged": False}} if self.root else {},
                "clientInfo": {"name": "llmcmd", "version": __version__},
            }, timeout=timeout)
            self.info = res.get("serverInfo") or {}
            self.instructions = str(res.get("instructions") or "")
            self.notify("notifications/initialized")
            self.refresh_tools(timeout)
            self.state = "ready"
        except McpError as e:
            self.state, self.error = "failed", str(e).removeprefix(f"{self.name}: ")
            if isinstance(self.transport, StdioTransport):
                tail = _log_tail(self.transport.log)
                if tail:
                    self.error += f" (log: {tail})"
            self.stop(keep_state=True)

    def refresh_tools(self, timeout: float = START_TIMEOUT) -> None:
        tools: list[dict] = []
        cursor = None
        for _ in range(50):
            res = self.request("tools/list", {"cursor": cursor} if cursor else {}, timeout=timeout)
            tools += [t for t in res.get("tools") or [] if isinstance(t, dict) and t.get("name")]
            cursor = res.get("nextCursor")
            if not cursor:
                break
        only = self.cfg.get("tools")
        skip = set(self.cfg.get("excludeTools") or [])
        self.tools = [t for t in tools if (not only or t["name"] in only) and t["name"] not in skip]
        self.tools_changed = False

    def stop(self, keep_state: bool = False) -> None:
        if self.transport is not None:
            self.transport.close()
        self.transport = None
        if not keep_state:
            self.state = "off"
            self.tools = []

    def call(self, tool: str, args: dict, cancel: threading.Event | None = None) -> str:
        if self.state != "ready":
            raise McpError(f"MCP server {self.name} is {self.state}" + (f": {self.error}" if self.error else ""))
        res = self.request("tools/call", {"name": tool, "arguments": args},
                           timeout=float(self.cfg.get("timeout") or CALL_TIMEOUT), cancel=cancel)
        return result_text(res)

    def read_only(self, tool: dict) -> bool:
        """No approval needed: the server says the tool only reads, or the config trusts it."""
        if self.cfg.get("trust") is True or tool["name"] in (self.cfg.get("autoApprove") or []):
            return True
        return bool((tool.get("annotations") or {}).get("readOnlyHint"))


def _log_tail(path: Path) -> str:
    try:
        lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    lines = [ln for ln in lines if not ln.startswith("====")]
    return " | ".join(lines[-3:])[-300:]


def result_text(res: dict) -> str:
    """A tools/call result as text for the model."""
    parts: list[str] = []
    for c in res.get("content") or []:
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t == "text":
            parts.append(str(c.get("text", "")))
        elif t in ("image", "audio"):
            size = len(c.get("data") or "") * 3 // 4
            parts.append(f"[{t} {c.get('mimeType', '')}, {size} bytes, not shown]")
        elif t == "resource":
            r = c.get("resource") or {}
            parts.append(str(r.get("text")) if r.get("text") is not None else f"[resource {r.get('uri', '')}]")
        elif t == "resource_link":
            parts.append(f"[resource {c.get('uri', '')}{' ' + c['name'] if c.get('name') else ''}]")
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False, indent=1))
    text = "\n".join(parts).strip() or "(no output)"
    if len(text) > MAX_RESULT:
        text = text[:MAX_RESULT] + f"\n[… {len(text) - MAX_RESULT} more characters cut]"
    if res.get("isError"):
        text = "Error: " + text
    return text


# ---------------------------------------------------------------------------- all servers
def _tool_name(server: str, tool: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}__{tool}")[:64]
    name, n = base, 2
    while name in taken:
        name = f"{base[:60]}_{n}"
        n += 1
    return name


def _schema(tool: dict) -> dict:
    s = tool.get("inputSchema")
    s = dict(s) if isinstance(s, dict) else {}
    s.setdefault("type", "object")
    s.setdefault("properties", {})
    s.pop("$schema", None)
    return s


class McpManager:
    """The configured servers, and their tools as llmcmd tools."""

    def __init__(self, configs: dict[str, dict], root: str | None = None) -> None:
        self.servers = {name: McpServer(name, cfg, root) for name, cfg in configs.items()}
        self.cancel: threading.Event | None = None      # the agent's, to interrupt calls

    def __bool__(self) -> bool:
        return bool(self.servers)

    def start(self, names: list[str] | None = None) -> None:
        """Start servers in parallel (by default the ones that start by themselves)."""
        todo = [self.servers[n] for n in names] if names else [s for s in self.servers.values() if s.autostart]
        threads = [threading.Thread(target=s.start, daemon=True) for s in todo]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def stop(self, name: str) -> None:
        self.servers[name].stop()

    def close(self) -> None:
        for s in self.servers.values():
            s.stop()

    @property
    def changed(self) -> bool:
        return any(s.tools_changed for s in self.servers.values() if s.state == "ready")

    def refresh(self) -> None:
        for s in self.servers.values():
            if s.state == "ready" and s.tools_changed:
                try:
                    s.refresh_tools()
                except McpError as e:
                    s.error = str(e)

    def tools(self, taken: set[str] = frozenset()) -> list[Tool]:
        out: list[Tool] = []
        names = set(taken)
        for s in self.servers.values():
            if s.state != "ready":
                continue
            for t in s.tools:
                name = _tool_name(s.name, t["name"], names)
                names.add(name)
                desc = (t.get("description") or t.get("title") or t["name"]).strip()
                if len(desc) > MAX_DESCRIPTION:
                    desc = desc[:MAX_DESCRIPTION] + " …"
                out.append(Tool(name, f"[MCP {s.name}] {desc}", _schema(t), self._caller(s, t["name"]),
                                "read" if s.read_only(t) else "mcp", raw_args=True, mcp=(s.name, t["name"])))
        return out

    def _caller(self, server: McpServer, tool: str) -> Callable[[dict], str]:
        def call(args: dict) -> str:
            return server.call(tool, args, cancel=self.cancel)
        return call

    def status_lines(self) -> list[str]:
        if not self.servers:
            return ["No MCP servers configured. Put them in ~/.llmcmd/mcp.json, or use "
                    "--mcp-config claude-desktop to use Claude Desktop's."]
        lines = []
        for s in self.servers.values():
            if s.state == "ready":
                ro = sum(s.read_only(t) for t in s.tools)
                what = f"ready, {len(s.tools)} tools ({ro} without approval)"
            elif s.state == "failed":
                what = f"failed: {s.error}"
            elif not s.enabled:
                what = "disabled in the config"
            else:
                what = s.state + ("" if s.autostart else " (start with /mcp on " + s.name + ")")
            lines.append(f"{s.name}: {what}  [{s.where}]")
        return lines

    def schema_chars(self) -> int:
        return sum(len(json.dumps(t.schema())) for t in self.tools())


def command(manager: McpManager | None, arg: str, on_change: Callable[[], None]) -> str:
    """/mcp, /mcp on|off|restart NAME: shared by the plain and the full-screen interface."""
    if manager is None:
        return "MCP is switched off (--no-mcp)."
    words = arg.split()
    if not words:
        return "\n".join(manager.status_lines() + ["", "/mcp on NAME · /mcp off NAME · /mcp restart NAME"])
    if len(words) != 2 or words[0] not in ("on", "off", "restart"):
        return "Use: /mcp, /mcp on NAME, /mcp off NAME, /mcp restart NAME"
    verb, name = words
    if name not in manager.servers:
        return f"No MCP server {name!r}. Known: {', '.join(manager.servers) or 'none'}"
    s = manager.servers[name]
    if verb == "off":
        s.stop()
        on_change()
        return f"{name}: off. Its tools are gone until /mcp on {name}."
    s.start()
    on_change()
    return "\n".join(ln for ln in manager.status_lines() if ln.startswith(name + ":"))
