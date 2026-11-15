"""Run a vLLM server for llmcmd: start `vllm serve` when nothing answers on this machine,
restart it after a crash, for another model, or for a larger context.

Unlike Ollama, a vLLM server serves the one model it was started with, with a context size fixed
at startup (--max-model-len), and it takes minutes to start. So it keeps running when llmcmd
exits, and the next llmcmd uses it straight away: what it was started with is kept in
~/.llmcmd/vllm.json, which also lets that next llmcmd restart it. `llmcmd --stop-server` ends it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .ollama_client import OllamaError
from .ollama_server import is_local

STATE_FILE = Path.home() / ".llmcmd" / "vllm.json"
LOG_FILE = Path.home() / ".llmcmd" / "vllm.log"
START_WAIT = 1800.0          # a first start may download tens of GB and compile kernels

# Which tool-call parser (and reasoning parser) vLLM needs for a model, by its name. The first
# match wins; anything given with --vllm-args (e.g. --tool-call-parser) replaces the guess.
PARSERS: list[tuple[tuple[str, ...], str, str | None]] = [
    (("qwen3-coder", "qwen3_coder"), "qwen3_coder", None),
    (("qwq",), "hermes", "deepseek_r1"),
    (("qwen3",), "hermes", "qwen3"),
    (("qwen",), "hermes", None),
    (("gpt-oss",), "openai", "openai_gptoss"),
    (("llama-4", "llama4"), "llama4_pythonic", None),
    (("llama-3", "llama3"), "llama3_json", None),
    (("magistral",), "mistral", "mistral"),
    (("mistral", "mixtral", "devstral", "ministral", "codestral"), "mistral", None),
    (("deepseek-r1",), "deepseek_v3", "deepseek_r1"),
    (("deepseek-v3", "deepseek_v3"), "deepseek_v3", None),
    (("glm-4.5", "glm-4.6", "glm-4.7", "glm4"), "glm45", "glm45"),
    (("kimi-k2",), "kimi_k2", None),
    (("granite",), "granite", None),
    (("phi-4",), "phi4_mini_json", None),
    (("hermes",), "hermes", None),
]

# How a dead or broken vLLM shows up in a failed request
_CRASH_SIGNS = (
    "enginedeaderror", "engine core", "enginecore", "engine is dead", "background loop has errored",
    "cannot reach vllm", "connection to vllm failed", "connection refused", "connection reset",
    "remote end closed connection", "server disconnected", "broken pipe", ": eof", "out of memory",
)


def is_crash(err: Exception) -> bool:
    msg = str(err).lower()
    return any(s in msg for s in _CRASH_SIGNS)


def guess_parsers(model: str) -> tuple[str, str | None]:
    name = model.lower()
    for keys, tool, reasoning in PARSERS:
        if any(k in name for k in keys):
            return tool, reasoning
    return "hermes", None


def find_vllm() -> list[str] | None:
    """The command that runs vLLM: $LLMCMD_VLLM (e.g. the vllm in its own venv), `vllm` on the
    PATH, or the vllm package of the Python running llmcmd."""
    exe = os.environ.get("LLMCMD_VLLM", "").strip()
    if exe:
        return shlex.split(exe)
    exe = shutil.which("vllm")
    if exe:
        return [exe]
    if importlib.util.find_spec("vllm") is not None:
        return [sys.executable, "-m", "vllm.entrypoints.cli.main"]
    return None


def _has(args: list[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in args)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        cmd = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "command="], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return True
    return "vllm" in cmd


class VllmServer:
    """The vLLM server behind one client. owns() says whether llmcmd may stop and start it."""

    def __init__(self, client, extra_args: list[str] | None = None, api_key: str | None = None,
                 say: Callable[[str], None] = print, wait: float = START_WAIT) -> None:
        self.client = client
        client.server = self
        self.extra_args = list(extra_args or [])
        self.api_key = api_key
        self.say = say
        self.wait = wait
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None
        self.model: str | None = None
        self.max_len: int | None = None
        self.cmd: list[str] = []
        self._adopt()

    # ------------------------------------------------------------------ state
    def _where(self) -> str:
        return self.client.host

    def _adopt(self) -> None:
        """Take over a server that an earlier llmcmd started at this address."""
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if st.get("url") == self._where() and isinstance(st.get("pid"), int) and _pid_alive(st["pid"]):
            self.pid, self.model, self.max_len = st["pid"], st.get("model"), st.get("max_len")
            self.cmd = st.get("cmd") or []

    def _save(self) -> None:
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(json.dumps({"url": self._where(), "pid": self.pid, "model": self.model,
                                              "max_len": self.max_len, "cmd": self.cmd}, indent=2) + "\n")
        except OSError:
            pass

    def owns(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        return self.pid is not None and _pid_alive(self.pid)

    # ------------------------------------------------------------------ start / stop
    def command(self, model: str, max_len: int | None) -> list[str]:
        base = find_vllm()
        if not base:
            raise OllamaError("vLLM is not running, and the `vllm` command was not found.\n"
                              "Install it (pip install vllm, best in its own venv) and put `vllm` on "
                              "the PATH, or point LLMCMD_VLLM at it, or start `vllm serve` yourself.")
        import urllib.parse
        u = urllib.parse.urlsplit(self.client.host)
        host = u.hostname or "127.0.0.1"
        cmd = base + ["serve", model, "--host", "127.0.0.1" if host == "localhost" else host,
                      "--port", str(u.port or 8000)]
        extra = self.extra_args
        if max_len and not _has(extra, "--max-model-len"):
            cmd += ["--max-model-len", str(max_len)]
        tool, reasoning = guess_parsers(model)
        if not _has(extra, "--tool-call-parser"):
            cmd += ["--tool-call-parser", tool]
        if not _has(extra, "--enable-auto-tool-choice"):
            cmd += ["--enable-auto-tool-choice"]
        if reasoning and not _has(extra, "--reasoning-parser"):
            cmd += ["--reasoning-parser", reasoning]
        if self.api_key and not _has(extra, "--api-key"):
            cmd += ["--api-key", self.api_key]
        return cmd + extra

    def start(self, model: str, max_len: int | None = None) -> None:
        cmd = self.command(model, max_len)
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        shown = " ".join(shlex.quote(c) for c in cmd)
        if self.api_key:
            shown = shown.replace(shlex.quote(self.api_key), "***")
        self.say(f"Starting vLLM: {shown}\n(log: {LOG_FILE}; the first start can take many minutes)")
        with open(LOG_FILE, "ab") as log:
            log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {shown}\n".encode())
            log.flush()
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                         start_new_session=True)
        self.pid, self.model, self.max_len, self.cmd = self.proc.pid, model, max_len, cmd
        self._save()
        self.client._models_cache = None
        t0 = time.monotonic()
        last = ""
        try:
            while time.monotonic() - t0 < self.wait:
                if self.client.is_up(timeout=1.0):
                    self.say(f"vLLM is ready ({time.monotonic() - t0:.0f}s), serving {model}.")
                    return
                if self.proc.poll() is not None:
                    break
                line = _last_log_line()
                if line and line != last and int(time.monotonic() - t0) % 10 == 0:
                    last = line
                    self.say(f"  … {line[:150]}")
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.stop()
            raise
        exited = self.proc.poll() is not None
        if not exited:
            self.stop()
        tail = "\n".join(_log_tail(8))
        raise OllamaError(f"Started vLLM, but it didn't come up"
                          f"{' (it exited)' if exited else f' within {self.wait:.0f}s'}.\n"
                          f"Last lines of {LOG_FILE}:\n{tail}")

    def stop(self) -> None:
        """End the server and everything it started (its engine processes are in its group)."""
        pid = self.pid
        if pid is None:
            return
        for sig, wait in ((signal.SIGTERM, 30.0), (signal.SIGKILL, 10.0)):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                try:
                    os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
            t0 = time.monotonic()
            while time.monotonic() - t0 < wait:
                if self.proc is not None:
                    if self.proc.poll() is not None:
                        break
                elif not _pid_alive(pid):
                    break
                time.sleep(0.25)
            else:
                continue
            break
        self.proc, self.pid = None, None
        try:
            STATE_FILE.unlink()
        except OSError:
            pass
        for _ in range(40):                       # the port and the GPU memory take a moment
            if not self.client.is_up(timeout=0.5):
                break
            time.sleep(0.25)

    # ------------------------------------------------------------------ what callers use
    def ensure(self, model: str | None, max_len: int | None, allow_start: bool = True) -> bool:
        """Make sure a vLLM server answers. Starts one on this machine when nothing does.
        Returns True if it was started here."""
        if self.client.is_up():
            if model and self.owns():
                self.serve(model, max_len)
            return False
        if not (allow_start and is_local(self.client.host)):
            return False
        if self.pid is not None and not self.owns():
            self.pid = None                       # a leftover from a server that is gone
        if not model:
            raise OllamaError("No vLLM server is running, and starting one needs the model to serve: "
                              "pass it with -m, e.g. -m Qwen/Qwen3-32B.")
        self.start(model, max_len)
        return True

    def serve(self, model: str, max_len: int | None) -> None:
        """Start the server llmcmd runs again when it should serve another model or a larger
        context (a smaller one simply fits in what it has)."""
        if not self.owns():
            return
        current = self.max_len
        if current is None:
            try:
                current = self.client.model_ctx(self.model or model)
            except Exception:
                current = None
        if model == self.model and not (max_len and current and max_len > current):
            return
        why = f"to serve {model}" if model != self.model else f"for a context of {max_len} tokens"
        self.say(f"Restarting vLLM {why} …")
        self.stop()
        self.start(model, max_len)

    def restart(self) -> None:
        model, max_len = self.model, self.max_len
        self.say("Stopping vLLM …")
        self.stop()
        if model:
            self.start(model, max_len)


def _log_tail(n: int) -> list[str]:
    try:
        with open(LOG_FILE, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16384))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return []
    return [ln for ln in lines if ln.strip()][-n:]


def _last_log_line() -> str:
    tail = _log_tail(1)
    return tail[0].strip() if tail else ""


def restart(client, model: str, num_ctx: int | None, say: Callable[[str], None] = print,
            allow_start: bool = True) -> None:
    """Get vLLM working again after a failed request (the agent's crash recovery)."""
    srv = getattr(client, "server", None) or VllmServer(client)
    srv.say = say
    if allow_start and srv.owns():
        srv.restart()
        return
    if client.is_up(timeout=3.0):
        say("vLLM still answers; repeating the request.")
        return
    if not (allow_start and is_local(client.host)):
        raise OllamaError(f"vLLM at {client.host} is not answering, and llmcmd can't restart it from here.")
    srv.pid = None
    srv.start(srv.model or model, srv.max_len)


def stop_saved(say: Callable[[str], None] = print) -> bool:
    """`llmcmd --stop-server`: end the vLLM server an llmcmd started, wherever it listens."""
    try:
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        say("No vLLM server started by llmcmd is known.")
        return False
    from .openai_client import OpenAIClient
    srv = VllmServer(OpenAIClient(st.get("url") or "http://localhost:8000"))
    if not srv.owns():
        say("The vLLM server llmcmd started is not running any more.")
        try:
            STATE_FILE.unlink()
        except OSError:
            pass
        return False
    say(f"Stopping vLLM (pid {srv.pid}, serving {srv.model}) …")
    srv.stop()
    say("Stopped.")
    return True
