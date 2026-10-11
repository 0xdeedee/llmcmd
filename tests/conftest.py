"""Shared fixtures: a tiny in-process fake Ollama server, and a scratch workspace."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import pytest

MODELS = [
    {"name": "qwen3:32b", "size": 20_200_000_000,
     "details": {"parameter_size": "32.8B", "quantization_level": "Q4_K_M"}},
    {"name": "gpt-oss:20b", "size": 13_800_000_000,
     "details": {"parameter_size": "20.9B", "quantization_level": "MXFP4"}},
]


class FakeOllama:
    """Scripted stand-in for Ollama's /api/tags and streaming /api/chat.

    `script(request, n)` returns the assistant message dict for the n-th chat call.
    Every request body is kept in `requests` for assertions.
    """

    def __init__(self, script: Callable[[dict, int], dict]) -> None:
        self.script = script
        self.requests: list[dict] = []
        self.auth_headers: list[str | None] = []
        self.require_auth: str | None = None   # e.g. "Basic dXNlcjpwdw==" to demand a login
        self.loaded: list[str] = []            # models "in memory" (GET /api/ps)
        self.load_requests: list[dict] = []    # POST /api/generate bodies (model preloads)
        self.unload_requests: list[str] = []   # models unloaded (keep_alive 0)
        self.modelfile_ctx: dict[str, int] = {}  # model -> `PARAMETER num_ctx` (POST /api/show)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # silence
                pass

            def _send(self, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                got = self.headers.get("Authorization")
                outer.auth_headers.append(got)
                if outer.require_auth and got != outer.require_auth:
                    body = b"<html>401 Authorization Required</html>"
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", 'Basic realm="ollama"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return False
                return True

            def do_GET(self):
                if not self._authorized():
                    return
                if self.path == "/api/ps":
                    self._send(json.dumps({"models": [{"name": m} for m in outer.loaded]}).encode())
                elif self.path == "/api/version":
                    self._send(b'{"version": "0.0-test"}')
                else:
                    self._send(json.dumps({"models": MODELS}).encode())

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self._authorized():
                    return
                if self.path == "/api/show":
                    n = outer.modelfile_ctx.get(req["model"])
                    params = f"temperature 0.7\nnum_ctx {n}" if n else "temperature 0.7"
                    self._send(json.dumps({"parameters": params, "model_info": {}}).encode())
                    return
                if self.path == "/api/generate" and req.get("keep_alive") == 0:   # unload
                    outer.unload_requests.append(req["model"])
                    outer.loaded = [m for m in outer.loaded if m != req["model"]]
                    self._send(json.dumps({"model": req["model"], "done": True, "done_reason": "unload"}).encode())
                    return
                if self.path == "/api/generate":     # empty prompt = load the model
                    outer.load_requests.append(req)
                    outer.loaded.append(req["model"])
                    self._send(json.dumps({"model": req["model"], "done": True}).encode())
                    return
                n = len(outer.requests)
                outer.requests.append(req)
                msg = outer.script(req, n)
                if "_error" in msg:  # simulate an HTTP error from the server
                    status, text = msg["_error"]
                    body = json.dumps({"error": text}).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                chunks = []
                text = msg.get("content", "")
                for i in range(0, len(text), 7):  # stream text in small pieces
                    chunks.append({"message": {"role": "assistant", "content": text[i:i + 7]}, "done": False})
                done = {"message": {"role": "assistant", "content": "",
                                    "tool_calls": msg.get("tool_calls", [])},
                        "done": True, "eval_count": 10, "eval_duration": 1e9}
                done.update(msg.get("_stats", {}))   # e.g. prompt_eval_count, load_duration
                chunks.append(done)
                self._send("".join(json.dumps(c) + "\n" for c in chunks).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def call(name: str, **args) -> dict:
    """Shorthand for one native tool call."""
    return {"function": {"name": name, "arguments": args}}


@pytest.fixture
def fake_ollama():
    servers: list[FakeOllama] = []

    def start(script: Callable[[dict, int], dict]) -> FakeOllama:
        s = FakeOllama(script)
        servers.append(s)
        return s

    yield start
    for s in servers:
        s.close()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A small project folder with some files and noise directories."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.c").write_text("int main(void) {\n    // TODO: blink\n    return 0;\n}\n")
    (tmp_path / "README.md").write_text("# demo\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("TODO inside git\n")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "out.txt").write_text("TODO inside build\n")
    return tmp_path


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Keep config/history/known-hosts writes out of the real home directory."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    import llmcmd.cli as cli
    import llmcmd.config as config
    import llmcmd.remote as remote
    monkeypatch.setattr(cli, "CONFIG_FILE", home / ".llmcmd" / "config.json")
    monkeypatch.setattr(config, "DEFAULT_PATH", home / ".llmcmd" / "hosts.toml")
    monkeypatch.setattr(remote, "KNOWN_HOSTS", home / ".llmcmd" / "known_hosts")
    return home
