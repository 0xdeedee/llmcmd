"""Voice mode: llmcmd answering through Siri (or any other voice front end).

`llmcmd --voice "question"` prints only the final answer, as short plain text that reads well
aloud; with `--json` it prints one JSON object for an app to use (the Siri app in mac/ does).
Nobody can approve actions by voice, so file changes and commands are refused unless allowed with
--voice-actions. The conversation of a workspace is kept for a few minutes, so a follow-up
question ("and the other file?") continues it.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import plan as planfile
from . import ui

SESSION_FILE = "voice-session.json"
SESSION_MINUTES = 15          # a question after a longer pause starts a new conversation
SPEAK_MAX = 600               # characters read aloud; the full answer is in "answer"
ACTIONS = ("none", "saved", "all")

VOICE_PROMPT = """
VOICE MODE: the user is talking to you through Siri, and your final reply is read aloud.
- Answer in one to four short spoken sentences (under 80 words) unless asked for detail.
- Plain text only: no Markdown, no code blocks, no tables, no lists, no emoji. Never paste
  file contents or long output; say what matters in words. Name files plainly ("the main dot c file").
- Use tools to look things up before answering, as usual.
- {actions}
"""

_ACTION_RULES = {
    "none": "You may only read and search. Changing files and running commands is refused in voice "
            "mode: don't try. Say in one sentence what you would do, and that it can be done in the "
            "llmcmd window.",
    "saved": "You may change files and run commands the user has already approved in llmcmd; anything "
             "else is refused automatically (nobody can approve it by voice). If something is refused, "
             "say what you would have done.",
    "all": "You may change files and run commands; everything is approved automatically.",
}


def voice_prompt(actions: str) -> str:
    return VOICE_PROMPT.format(actions=_ACTION_RULES[actions])


def deny_asker(key: str, summary: str) -> tuple[str, str]:
    return "r", ("Refused: this is voice mode, and nobody can approve changes or commands by voice. "
                 "Don't retry; tell the user in one sentence what you would do.")


class VoiceSink(ui.Sink):
    """Collects what happened instead of printing it."""

    def __init__(self) -> None:
        self.reply = ""
        self.tools: list[str] = []
        self.denied = 0
        self.notices: list[str] = []
        self.tasks: list[dict] = []
        self.stats: dict = {}

    def reply_start(self, model: str) -> None:
        self.reply = ""

    def reply_token(self, text: str) -> None:
        self.reply += text

    def tool_call(self, name: str, args: str) -> None:
        self.tools.append(name)

    def tool_fail(self, message: str) -> None:
        if message == "denied":
            self.denied += 1

    def notice(self, message: str, style: str = "dim") -> None:
        if style in ("warn", "error"):
            self.notices.append(message.strip())

    def tasks_updated(self, tasks: list[dict]) -> None:
        self.tasks = [dict(t) for t in tasks]

    def stats_updated(self, stats: dict) -> None:
        self.stats = dict(stats)


# ---------------------------------------------------------------------------- speakable text
_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```.*?(```|$)", re.S)


def speakable(text: str, limit: int = SPEAK_MAX) -> str:
    """The answer as something to read aloud: no Markdown, no code, not too long."""
    t = _THINK.sub("", text or "")
    t = _FENCE.sub(" (code not read out) ", t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", t)            # links and images: their text
    t = re.sub(r"(\*\*|__|\*|_)(\S.*?\S|\S)\1", r"\2", t)          # bold, italics
    lines = []
    for ln in t.splitlines():
        ln = re.sub(r"^\s{0,3}#{1,6}\s*", "", ln)                  # headings
        ln = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", ln)          # list marks
        ln = re.sub(r"^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*$", "", ln)    # table rules
        ln = ln.replace("|", ", ").strip()
        if ln:
            lines.append(ln if ln[-1] in ".!?:;," else ln + ".")
    t = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if len(t) > limit:
        cut = t[:limit]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        t = (cut[:end + 1] if end > limit // 3 else cut.rsplit(" ", 1)[0] + " …") + \
            " The full answer is in the llmcmd app."
    return t


# ---------------------------------------------------------------------------- conversation
def session_path(state_dir: Path) -> Path:
    return Path(state_dir) / SESSION_FILE


def load_session(agent, minutes: float = SESSION_MINUTES) -> bool:
    """Continue the workspace's last voice conversation if it was recent. True if it did."""
    p = session_path(agent.ws.state_dir())
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or time.time() - float(data.get("saved", 0)) > minutes * 60:
        return False
    msgs = [m for m in data.get("messages") or [] if isinstance(m, dict) and m.get("role")]
    if not msgs:
        return False
    agent.messages = [agent.messages[0]] + [m for m in msgs if m["role"] != "system"]
    return True


def save_session(agent) -> None:
    p = session_path(agent.ws.state_dir())
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"saved": time.time(), "model": agent.model,
                                   "messages": agent.messages[1:]}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
    except (OSError, TypeError, ValueError):
        pass


def forget_session(state_dir: Path) -> None:
    try:
        session_path(state_dir).unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------- plan status
def plan_summary(plan: dict | None) -> dict | None:
    if not plan:
        return None
    tasks = plan.get("tasks") or []
    done, total = planfile.progress(tasks)
    current = next((t for t in tasks if t.get("status") == "in_progress"), None)
    nxt = next((t["title"] for t in tasks if t.get("status") == "pending"), None)
    return {"request": (plan.get("request") or "").strip(), "done": done, "total": total,
            "finished": planfile.is_finished(plan), "status": plan.get("status", ""),
            "current": current["title"] if current else None,
            "current_percent": current.get("progress") if current else None,
            "next": nxt, "updated": plan.get("updated"), "changed_files": plan.get("changed_files") or []}


def plan_status_text(plan: dict | None) -> str:
    s = plan_summary(plan)
    if not s:
        return "There is no plan in this project."
    req = speakable(s["request"], 120).rstrip(".")
    if s["finished"]:
        return f"The plan for “{req}” is finished: all {s['total']} steps are done."
    out = f"The plan for “{req}” has {s['done']} of {s['total']} steps done."
    if s["current"]:
        pct = f", about {s['current_percent']} percent along" if s["current_percent"] is not None else ""
        out += f" The step {'in progress' if s['status'] == 'in progress' else 'it stopped at'} is: " \
               f"{s['current']}{pct}."
    elif s["next"]:
        out += f" Next is: {s['next']}."
    if s["status"] in ("stopped", "interrupted"):
        out += " It isn't running now; say continue my plan to carry on."
    return out


# ---------------------------------------------------------------------------- running
def run(agent, prompt: str | None, *, resume: bool, keep: bool, as_json: bool, out) -> int:
    """Answer one voice request. Writes the result to `out`; returns the exit code."""
    sink: VoiceSink = agent.sink
    t0 = time.monotonic()
    continued = keep and not resume and load_session(agent)
    error = None
    try:
        if resume:
            if not agent.saved_plan():
                answer = "There is no plan to continue in this project."
            else:
                answer = agent.resume() or sink.reply
        else:
            answer = agent.ask(prompt or "")
    except KeyboardInterrupt:
        answer, error = sink.reply, "Stopped."
    except Exception as e:                       # report it to the app instead of a traceback
        answer, error = sink.reply, ui.short(str(e), 400)
    save_session(agent)
    answer = (answer or sink.reply or "").strip()
    if not answer and not error:
        answer = "Done." if sink.tools else "I have no answer."
    spoken = speakable(answer) if answer else ""
    if error:
        spoken = (spoken + " " if spoken else "") + "Something went wrong: " + speakable(error, 200)
    plan = agent.plan or agent.saved_plan()
    if as_json:
        out.write(json.dumps({
            "ok": error is None, "error": error, "answer": answer, "spoken": spoken,
            "continued": continued, "model": agent.model, "tools": len(sink.tools), "denied": sink.denied,
            "changed_files": list(agent._changed), "plan": plan_summary(plan),
            "seconds": round(time.monotonic() - t0, 1), "notices": sink.notices[-5:],
        }, ensure_ascii=False) + "\n")
    else:
        out.write(spoken + "\n")
    out.flush()
    return 0 if error is None else 1
