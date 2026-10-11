"""Starting the local Ollama server, preloading the model, and the verbose default."""

import os
import signal
import socket
import stat
import sys
import textwrap

import pytest

from llmcmd import cli, ollama_server
from llmcmd.ollama_client import OllamaClient, OllamaError


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def fake_ollama_binary(tmp_path, monkeypatch):
    """An `ollama` executable on PATH whose `serve` starts a tiny server on $OLLAMA_HOST."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "ollama"
    pidfile = tmp_path / "serve.pid"
    exe.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import os, sys, time
        from http.server import BaseHTTPRequestHandler, HTTPServer
        if sys.argv[1:] != ["serve"]:
            sys.exit(2)
        if os.environ.get("FAKE_OLLAMA_CRASH"):
            print("Error: listen tcp: address already in use", flush=True)
            sys.exit(1)
        open({str(pidfile)!r}, "w").write(str(os.getpid()))
        host, port = os.environ["OLLAMA_HOST"].rsplit(":", 1)
        time.sleep(0.5)  # a real server takes a moment to come up
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                body = b'{{"version": "fake"}}'
                self.send_response(200); self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                body = b'{{"done": true}}'
                self.send_response(200); self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
        print("Listening on", host, port, flush=True)
        HTTPServer((host, int(port)), H).serve_forever()
        """))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setattr(ollama_server, "LOG_FILE", tmp_path / "ollama.log")
    monkeypatch.setattr(ollama_server, "_owned", None)
    yield pidfile
    if pidfile.exists():
        try:
            os.kill(int(pidfile.read_text()), signal.SIGTERM)
        except ProcessLookupError:
            pass


def test_starts_ollama_when_nothing_is_listening(fake_ollama_binary):
    client = OllamaClient(f"http://127.0.0.1:{free_port()}")
    assert not client.is_up()
    said = []
    assert ollama_server.ensure_running(client, say=said.append) is True
    assert client.is_up()
    assert "starting it" in said[0] and "ready" in said[-1]
    assert "Listening on 127.0.0.1" in ollama_server.LOG_FILE.read_text()
    # already running: nothing to do
    assert ollama_server.ensure_running(client, say=said.append) is False


def test_reports_when_ollama_cannot_start(fake_ollama_binary, monkeypatch):
    monkeypatch.setenv("FAKE_OLLAMA_CRASH", "1")
    with pytest.raises(OllamaError, match="(?s)exited.*address already in use"):
        ollama_server.ensure_running(OllamaClient(f"http://127.0.0.1:{free_port()}"), say=lambda s: None)


def test_missing_ollama_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(ollama_server, "_MAC_APP_BINARIES", [])
    with pytest.raises(OllamaError, match="`ollama` command was not found"):
        ollama_server.ensure_running(OllamaClient(f"http://127.0.0.1:{free_port()}"), say=lambda s: None)


def test_never_starts_anything_for_a_remote_server(fake_ollama_binary):
    client = OllamaClient("http://192.0.2.1:11434")     # TEST-NET address, nothing there
    client.is_up = lambda timeout=2.0: False             # don't wait for a real timeout
    assert ollama_server.ensure_running(client, say=lambda s: None) is False
    assert not fake_ollama_binary.exists()               # `ollama serve` was not run


def test_preload_loads_the_model_once_with_the_context_size(fake_ollama, capsys):
    server = fake_ollama(lambda req, n: {"content": "hi"})
    client = OllamaClient(server.url)
    cli.preload_model(client, "qwen3:32b", 32768)
    assert server.load_requests == [{"model": "qwen3:32b", "prompt": "", "stream": False,
                                     "options": {"num_ctx": 32768}}]
    assert "Loading qwen3:32b" in capsys.readouterr().out
    cli.preload_model(client, "qwen3:32b", 32768)       # already in memory: skipped
    assert len(server.load_requests) == 1


@pytest.mark.parametrize("argv, config, shows_speed", [
    ([], None, True),                       # verbose is on by default
    (["--no-verbose"], None, False),
    ([], {"verbose": False}, False),        # the remembered /verbose choice
    (["-v"], {"verbose": False}, True),
])
def test_verbose_default(fake_ollama, capsys, argv, config, shows_speed):
    server = fake_ollama(lambda req, n: {"content": "hello"})
    if config is not None:
        cli._save_config(**config)
    cli.main(["--host", server.url, "-m", "qwen3:32b", "--once", *argv, "hi"])
    assert ("tok/s" in capsys.readouterr().out) is shows_speed


def test_restart_restarts_a_server_llmcmd_started(fake_ollama_binary):
    import time
    client = OllamaClient(f"http://127.0.0.1:{free_port()}")
    ollama_server.ensure_running(client, say=lambda s: None)
    first = fake_ollama_binary.read_text()
    said = []
    ollama_server.restart(client, "qwen3:32b", 32768, say=said.append)
    for _ in range(40):
        if fake_ollama_binary.read_text() != first:
            break
        time.sleep(0.1)
    assert fake_ollama_binary.read_text() != first and client.is_up()      # a new server process
    assert "Restarting the Ollama server" in said[0] and "ready again" in said[-1]


def test_restart_starts_ollama_again_when_it_died(fake_ollama_binary):
    import time
    client = OllamaClient(f"http://127.0.0.1:{free_port()}")
    ollama_server.ensure_running(client, say=lambda s: None)
    ollama_server._owned = None                          # as if someone else had started it …
    os.kill(int(fake_ollama_binary.read_text()), signal.SIGKILL)   # … and then it crashed
    for _ in range(40):
        if not client.is_up(timeout=0.3):
            break
        time.sleep(0.1)
    said = []
    ollama_server.restart(client, "qwen3:32b", None, say=said.append)
    assert client.is_up() and any("starting it" in s for s in said)


def test_restart_of_a_remote_server_only_reports(monkeypatch):
    client = OllamaClient("http://10.255.255.1:11434")
    monkeypatch.setattr(client, "is_up", lambda timeout=2.0: False)
    with pytest.raises(OllamaError, match="can't restart it from here"):
        ollama_server.restart(client, "m", None, say=lambda s: None)


def test_crash_messages_are_recognised():
    yes = ['Ollama returned HTTP 500: Post "http://127.0.0.1:53160/v1/completions": EOF',
           "llama runner process has terminated: signal: killed",
           "Connection to Ollama failed: [Errno 104] Connection reset by peer",
           "Cannot reach Ollama at http://localhost:11434 ([Errno 61] Connection refused)"]
    no = ['model "nope" not found, try pulling it first', "registry.ollama.ai/x does not support tools",
          "The server at http://x refused the login (HTTP 401)"]
    assert all(ollama_server.is_crash(Exception(m)) for m in yes)
    assert not any(ollama_server.is_crash(Exception(m)) for m in no)


def test_started_ollama_uses_less_memory_for_the_context(fake_ollama_binary, monkeypatch, tmp_path):
    import subprocess as sp
    seen = {}
    real = sp.Popen

    def spy(cmd, **kw):
        seen.update(kw["env"])
        return real(cmd, **kw)

    monkeypatch.setattr(ollama_server.subprocess, "Popen", spy)
    monkeypatch.delenv("OLLAMA_FLASH_ATTENTION", raising=False)
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q4_0")             # your own setting wins
    said = []
    ollama_server.ensure_running(OllamaClient(f"http://127.0.0.1:{free_port()}"), say=said.append)
    assert seen["OLLAMA_FLASH_ATTENTION"] == "1" and seen["OLLAMA_KV_CACHE_TYPE"] == "q4_0"
    assert "OLLAMA_FLASH_ATTENTION=1" in said[0] and "KV_CACHE" not in said[0]
