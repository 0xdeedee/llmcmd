"""ANSI styling helpers and the console output sink used by the plain (non-framed) mode."""

import os
import sys
import threading
import time

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

ENABLED = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str):
    def f(s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if ENABLED else s
    return f


bold = _c("1")
dim = _c("2")
red = _c("31")
green = _c("32")
warn = _c("33")
blue = _c("34")
cyan = _c("36")


def short(s: str, n: int = 300) -> str:
    s = s.replace("\r", "")
    return s if len(s) <= n else s[:n] + f"… (+{len(s) - n} chars)"


class Sink:
    """Where the agent sends what it wants to show. Implemented by the console and the TUI."""

    def thinking_start(self) -> None: ...
    def thinking_stop(self) -> None: ...
    def reply_start(self, model: str) -> None: ...
    def reply_token(self, text: str) -> None: ...
    def reply_end(self) -> None: ...
    def tool_call(self, name: str, args: str) -> None: ...
    def tool_ok(self, summary: str, full: str | None) -> None: ...
    def tool_fail(self, message: str) -> None: ...
    def notice(self, message: str, style: str = "dim") -> None: ...


class ConsoleSink(Sink):
    """Plain-terminal output; shows a spinner while waiting for the model's first token."""

    def __init__(self) -> None:
        self._spin: threading.Thread | None = None
        self._stop = threading.Event()

    def thinking_start(self) -> None:
        if not ENABLED or self._spin:
            return
        self._stop.clear()

        def run() -> None:
            t0, i = time.monotonic(), 0
            while not self._stop.wait(0.08):
                sys.stdout.write(f"\r{cyan(SPINNER[i % len(SPINNER)])} {dim(f'thinking… {int(time.monotonic() - t0)}s')}")
                sys.stdout.flush()
                i += 1
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()

        self._spin = threading.Thread(target=run, daemon=True)
        self._spin.start()

    def thinking_stop(self) -> None:
        if self._spin:
            self._stop.set()
            self._spin.join()
            self._spin = None

    def reply_start(self, model: str) -> None:
        sys.stdout.write("\n")

    def reply_token(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def reply_end(self) -> None:
        sys.stdout.write("\n")
        sys.stdout.flush()

    def tool_call(self, name: str, args: str) -> None:
        print(cyan(f"\n▸ {name}") + dim(f"({args})"))

    def tool_ok(self, summary: str, full: str | None) -> None:
        print(green("  ✓ ") + dim(summary))
        if full:
            print(dim(full))

    def tool_fail(self, message: str) -> None:
        print(red(f"  ✗ {message}"))

    def notice(self, message: str, style: str = "dim") -> None:
        print({"warn": warn, "error": red}.get(style, dim)("\n" + message))
