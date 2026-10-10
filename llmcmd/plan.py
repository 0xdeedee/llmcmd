"""The current plan, kept on disk so progress survives a restart.

Two files in the workspace's state folder (<project>/.llmcmd/, or ~/.llmcmd/remotes/<host>/
for a remote workspace):

- plan.md    the plan for people: the request, a checklist, and the files changed so far
- plan.json  the same, for llmcmd: read back at startup and by /resume
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

MARKS = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}


class PlanStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.md = self.folder / "plan.md"
        self.json = self.folder / "plan.json"

    def load(self) -> dict | None:
        try:
            data = json.loads(self.json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list) or not data["tasks"]:
            return None
        return data

    def save(self, plan: dict) -> None:
        """Write both files. Never raises: a full disk mustn't stop the work itself."""
        plan = dict(plan, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            _atomic_write(self.json, json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
            _atomic_write(self.md, render_markdown(plan))
        except OSError:
            pass


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def progress(tasks: list[dict]) -> tuple[int, int]:
    return sum(t.get("status") == "done" for t in tasks), len(tasks)


def is_finished(plan: dict) -> bool:
    done, total = progress(plan.get("tasks") or [])
    return total > 0 and done == total


def render_markdown(plan: dict) -> str:
    tasks = plan.get("tasks") or []
    done, total = progress(tasks)
    status = "finished" if done == total and total else plan.get("status", "in progress")
    lines = [
        "# llmcmd plan",
        "",
        f"- **Status:** {status} · {done} of {total} steps done",
        f"- **Started:** {plan.get('started', '?')} · **Updated:** {plan.get('updated', '?')}",
        f"- **Model:** {plan.get('model', '?')}",
        "",
        "## Request",
        "",
        plan.get("request", "").strip(),
        "",
        "## Steps",
        "",
    ]
    lines += [f"- {MARKS.get(t.get('status'), '[ ]')} {t.get('title', '')}"
              + (f" ({t['progress']}%{', ' + t['note'] if t.get('note') else ''})" if "progress" in t else "")
              for t in tasks]
    files = plan.get("changed_files") or []
    lines += ["", f"## Files changed ({len(files)})", ""]
    lines += [f"- {f}" for f in files] or ["- none yet"]
    lines += ["", "_Written by llmcmd. `/resume` continues an unfinished plan after a restart._", ""]
    return "\n".join(lines)


def resume_prompt(plan: dict) -> str:
    """The message /resume sends: everything the model needs to pick the work up again."""
    tasks = plan.get("tasks") or []
    steps = "\n".join(f"{MARKS.get(t.get('status'), '[ ]')} {t.get('title', '')}" for t in tasks)
    files = plan.get("changed_files") or []
    listing = ", ".join(files[-200:]) if files else "none"
    return (
        "Continue an unfinished task from an earlier llmcmd session. You don't remember that session; "
        "this is what was saved.\n\n"
        f"Original request:\n{plan.get('request', '').strip()}\n\n"
        f"Plan ([x] done, [>] was in progress, [ ] not started):\n{steps}\n\n"
        f"Files changed so far: {listing}\n\n"
        "First check the current state of the files for the step that was in progress (it may be "
        "half done), then carry on with the remaining steps. Keep the plan current with update_tasks, "
        "always sending the complete list with the finished steps still marked done. "
        "Don't redo finished steps."
    )
