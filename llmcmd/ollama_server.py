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
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    say(f"Ollama is not running; starting it ({exe} serve) …")
    t0 = time.monotonic()
    with open(LOG_FILE, "ab") as log:
        proc = subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                env=env, start_new_session=True)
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
