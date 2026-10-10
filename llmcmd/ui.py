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
    def tasks_updated(self, tasks: list[dict]) -> None: ...
    def stats_updated(self, stats: dict) -> None: ...


def _k(n: float | int | None) -> str:
    if n is None:
        return "–"
    return f"{n / 1000:.1f}k" if n >= 1000 else f"{n:.0f}"


def stats_lines(stats: dict) -> list[str]:
    """The five lines of the verbose statistics box."""
    tps = f"{stats['tps']:.1f} tok/s" if stats.get("tps") else "–"
    ptps = f"  (read {stats['prompt_tps']:.0f}/s)" if stats.get("prompt_tps") else ""
    used, cap = stats.get("ctx_used") or 0, stats.get("ctx_max")
    ctx = f"~{_k(used)} / {_k(cap)}  {min(999, round(100 * used / cap))}%" if cap else f"~{_k(used)}"
    last = f"{stats['last_secs']:.1f}s" if stats.get("last_secs") is not None else "–"
    if stats.get("first_token_secs") is not None:
        last += f" · first token {stats['first_token_secs']:.1f}s"
    return [
        f"speed   {tps}{ptps}",
        f"context {ctx}",
        f"tokens  in {_k(stats.get('tokens_in', 0))} · out {_k(stats.get('tokens_out', 0))}",
        f"rounds  {stats.get('rounds', 0)} · tools {stats.get('tool_calls', 0)}",
        f"last    {last}",
    ]


def task_lines(tasks: list[dict]) -> list[str]:
    marks = {"done": "✓", "in_progress": "▸", "pending": "·"}
    return [f"{marks[t['status']]} {t['title']}" for t in tasks]


def task_summary(tasks: list[dict]) -> str:
    """'task 3 of 7 completed · now: Write tests' (empty string when there is no plan)."""
    if not tasks:
        return ""
    done = sum(t["status"] == "done" for t in tasks)
    current = next((t["title"] for t in tasks if t["status"] == "in_progress"), None)
    s = f"task {done} of {len(tasks)} completed"
    return s + (f" · now: {current}" if current and done < len(tasks) else "")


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

    def stats_updated(self, stats: dict) -> None:
        pass  # plain mode prints speed after each reply in verbose mode (see Agent.ask)

    def tasks_updated(self, tasks: list[dict]) -> None:
        if tasks:
            print(cyan("\n▣ " + task_summary(tasks)))
            for line in task_lines(tasks):
                print(dim("   " + line))


def plan_notice(saved: dict | None) -> str | None:
    """Startup line about an unfinished plan on disk, or None."""
    if not saved or all(x.get("status") == "done" for x in saved.get("tasks") or []):
        return None
    done = sum(x.get("status") == "done" for x in saved["tasks"])
    req = " ".join((saved.get("request") or "").split())
    return (f"Unfinished plan from {saved.get('updated', 'an earlier session')} ({done} of "
            f"{len(saved['tasks'])} steps done): {short(req, 90)}\nType /resume to continue it, or /plan to see it.")


def plan_view(saved: dict | None, path) -> str:
    """What /plan shows."""
    if not saved:
        return (f"No plan saved yet. Larger requests get one automatically; it's kept in {path}.")
    done = sum(x.get("status") == "done" for x in saved["tasks"])
    state = "finished" if done == len(saved["tasks"]) else saved.get("status", "in progress")
    lines = [f"Plan ({state}, {done} of {len(saved['tasks'])} done, updated {saved.get('updated', '?')}):",
             "  " + short(" ".join((saved.get("request") or "").split()), 200)]
    lines += ["  " + l for l in task_lines(saved["tasks"])]
    n = len(saved.get("changed_files") or [])
    lines.append(f"Files changed: {n}. Saved in {path}"
                 + ("" if state == "finished" else " · /resume continues it"))
    return "\n".join(lines)


PLAN_ICONS = {"done": "✓", "in_progress": "▸", "pending": "·"}


def plan_box_rows(tasks: list[dict], max_rows: int = 12) -> list[tuple[str, str]]:
    """Rows for the plan box as (status, text); status "more" marks a "… N more" line.

    Long plans keep the running step in view: a couple of finished steps before it, then
    as many pending ones as fit."""
    rows = [(t.get("status", "pending"), t.get("title", "")) for t in tasks]
    if len(rows) <= max_rows:
        return rows
    n = len(rows)
    cur = next((i for i, (s, _) in enumerate(rows) if s == "in_progress"),
               next((i for i, (s, _) in enumerate(rows) if s != "done"), n - 1))
    start = max(0, cur - 2)
    while True:
        end = start + max_rows - (1 if start else 0)   # a "… N earlier" line takes one row
        if end < n:
            end -= 1                                    # and a "… N more" line another
            break
        end, earlier = n, max(0, n - (max_rows - 1))   # reached the end: use spare rows above
        if earlier >= start:
            break
        start = earlier
    out = [("more", f"… {start} earlier step{'s' if start != 1 else ''}")] if start else []
    out += rows[start:end]
    if end < n:
        out.append(("more", f"… {n - end} more"))
    return out
