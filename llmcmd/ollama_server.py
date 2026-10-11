"""Start the local Ollama server when it isn't running yet."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Callable

from .ollama_client import OllamaClient, OllamaError

LOG_FILE = Path.home() / ".llmcmd" / "ollama.log"
_LOCAL = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}
_MAC_APP_BINARIES = ["/Applications/Ollama.app/Contents/Resources/ollama",
                     str(Path.home() / "Applications/Ollama.app/Contents/Resources/ollama")]


# used when llmcmd starts `ollama serve`, unless already set in the environment
MEMORY_SETTINGS = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}

# set when this llmcmd started `ollama serve` itself, so it may also restart it
_owned: subprocess.Popen | None = None

# How a crash of Ollama's model runner (or of Ollama itself) shows up. The runner is a separate
# process that Ollama talks to over a local port; when it dies (often out of memory with a big
# context), requests fail with e.g. 'Post "http://127.0.0.1:53160/v1/completions": EOF'.
_CRASH_SIGNS = (
    ": eof", "unexpected eof", "llama runner process has terminated", "runner process has terminated",
    "model runner has unexpectedly stopped", "runner has unexpectedly stopped", "an error was encountered while running",
    "connection refused", "connection reset", "broken pipe", "cannot reach ollama", "connection to ollama failed",
    "remote end closed connection", "server disconnected",
)


def is_crash(err: Exception) -> bool:
    """Whether an error looks like Ollama or its model runner died, rather than a bad request."""
    msg = str(err).lower()
    return any(s in msg for s in _CRASH_SIGNS)


def restart(client: OllamaClient, model: str, num_ctx: int | None, say: Callable[[str], None] = print,
            allow_start: bool = True) -> None:
    """Get Ollama working again after a crash, then load the model again.

    - Ollama doesn't answer: start it (on this machine only).
    - It answers and llmcmd started it: restart the whole server.
    - It answers otherwise (the Ollama app, a system service, a remote server): unload the model,
      which ends the crashed runner; the next request starts a fresh one."""
    global _owned
    local = is_local(client.host)
    if not client.is_up(timeout=3.0):
        if not (local and allow_start):
            raise OllamaError(f"Ollama at {client.host} is not answering, and llmcmd can't restart it from here.")
        ensure_running(client, say=say)
    elif local and allow_start and _owned is not None and _owned.poll() is None:
        say("Restarting the Ollama server that llmcmd started …")
        _owned.terminate()
        try:
            _owned.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _owned.kill()
            _owned.wait(timeout=5)
        _owned = None
        for _ in range(40):                       # wait for the port to be free
            if not client.is_up(timeout=0.5):
                break
            time.sleep(0.25)
        ensure_running(client, say=say)
    else:
        say(f"Unloading {model} to restart its runner …")
        try:
            client.unload_model(model)
        except OllamaError:
            pass                                  # the runner is gone already; that's fine
    say(f"Loading {model} again …")
    t0 = time.monotonic()
    client.load_model(model, num_ctx)
    say(f"{model} is ready again ({time.monotonic() - t0:.1f}s).")


def is_local(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "") in _LOCAL


def find_ollama() -> str | None:
    exe = shutil.which("ollama")
    if exe:
        return exe
    if sys.platform == "darwin":
        return next((p for p in _MAC_APP_BINARIES if os.access(p, os.X_OK)), None)
    return None


def ensure_running(client: OllamaClient, say: Callable[[str], None] = print, wait: float = 45.0) -> bool:
    """Make sure Ollama answers at client.host. Starts `ollama serve` in the background
    when the address is on this machine and nothing is listening. Returns True if it
    was started here. The server keeps running after llmcmd exits, so other llmcmd
    windows (and other apps) can share it."""
    global _owned
    if client.is_up():
        return False
    if not is_local(client.host):
        return False  # a remote server: nothing we can start; the caller reports it
    exe = find_ollama()
    if not exe:
        raise OllamaError("Ollama is not running, and the `ollama` command was not found.\n"
                          "Install it from https://ollama.com/download (or start it yourself).")
    u = urllib.parse.urlsplit(client.host)
    env = dict(os.environ)
    env["OLLAMA_HOST"] = f"{u.hostname or '127.0.0.1'}:{u.port or 11434}"
    # Less memory for the context window: flash attention, and the context cache in 8 bits instead
    # of 16 (half the size, hardly any quality loss; Ollama only uses it with flash attention).
    # Settings you made yourself win.
    tuned = [k for k, v in MEMORY_SETTINGS.items() if k not in env]
    for k in tuned:
        env[k] = MEMORY_SETTINGS[k]
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    say(f"Ollama is not running; starting it ({exe} serve"
        + (", " + " ".join(f"{k}={env[k]}" for k in tuned) if tuned else "") + ") …")
    t0 = time.monotonic()
    with open(LOG_FILE, "ab") as log:
        proc = subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                env=env, start_new_session=True)
    _owned = proc
    while time.monotonic() - t0 < wait:
        if client.is_up(timeout=1.0):
            say(f"Ollama is ready ({time.monotonic() - t0:.1f}s). Its log: {LOG_FILE}")
            return True
        if proc.poll() is not None:
            break
        time.sleep(0.25)
    tail = ""
    try:
        tail = "\n".join(LOG_FILE.read_text(errors="replace").splitlines()[-5:])
    except OSError:
        pass
    raise OllamaError(f"Started `ollama serve`, but it didn't come up"
                      f"{' (it exited)' if proc.poll() is not None else f' within {wait:.0f}s'}.\n"
                      f"Last lines of {LOG_FILE}:\n{tail}")
