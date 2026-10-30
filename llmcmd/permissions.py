"""First-use permission prompts, remembered per project in .llmcmd/permissions.json.

Keys: the tool name for file-changing tools (e.g. "write_file"), and
"run_command:<program>" for shell commands (e.g. "run_command:git"), so each new
program is confirmed the first time it is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from . import ui

# asker(key, summary) -> (choice, reason); choice is "y" (allow+remember), "o" (once), "n" (no),
# or "r" (refused without asking anyone; reason is the whole message for the model)
Asker = Callable[[str, str], "tuple[str, str]"]


def console_asker(key: str, summary: str) -> tuple[str, str]:
    print(ui.warn(f"\n⚠  First use of {ui.bold(key)}"))
    print(ui.dim(summary))
    while True:
        try:
            ans = input(ui.warn("Allow? [y] yes, remember  [o] once only  [n] no  > ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return "n", "User cancelled."
        if ans in ("y", "yes", ""):
            return "y", ""
        if ans in ("o", "once"):
            return "o", ""
        if ans in ("n", "no"):
            try:
                why = input(ui.dim("Reason for the model (optional): ")).strip()
            except (EOFError, KeyboardInterrupt):
                why = ""
            return "n", why


class Permissions:
    def __init__(self, state_dir: Path, auto_approve: bool = False, asker: Asker = console_asker,
                 use_saved: bool = True) -> None:
        """`state_dir` is where approvals are stored: <project>/.llmcmd for local
        workspaces (Workspace.state_dir()), ~/.llmcmd/remotes/<host> for remote ones.
        use_saved=False ignores earlier approvals (voice mode: everything goes to the asker)."""
        self.use_saved = use_saved
        self.file = Path(state_dir) / "permissions.json"
        self.auto_approve = auto_approve
        self.asker = asker
        self.approved: set[str] = set()
        self._load()

    def _load(self) -> None:
        try:
            self.approved = set(json.loads(self.file.read_text()).get("approved", []))
        except (FileNotFoundError, ValueError):
            self.approved = set()

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps({"approved": sorted(self.approved)}, indent=2) + "\n")

    def reset(self) -> None:
        self.approved.clear()
        if self.file.exists():
            self.file.unlink()

    def check(self, key: str, summary: str, remember: bool = True) -> tuple[bool, str]:
        """Return (allowed, note). Asks only if key was never approved. With remember=False
        it asks every time and a "yes" counts for this call only."""
        if self.auto_approve:
            return True, ""
        self._load()  # another llmcmd instance in this folder may have approved it meanwhile
        if remember and self.use_saved and key in self.approved:
            return True, ""
        choice, reason = self.asker(key, summary)
        if choice == "y" and remember:
            self.approved.add(key)
            self._save()
            return True, ""
        if choice == "y":
            return True, ""
        if choice == "o":
            return True, ""
        if choice == "r":                  # refused by a rule, not by the user (voice mode)
            return False, reason
        return False, "User denied permission." + (f" Reason: {reason}" if reason else "")
