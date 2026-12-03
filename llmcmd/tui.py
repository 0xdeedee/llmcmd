"""Full-screen framed terminal UI (Textual).

Layout: a rounded border around the whole window, the conversation scrolling inside,
and a fixed input line at the bottom. Permission prompts and the model picker are
pop-up dialogs. The agent runs in a worker thread and reports through TuiSink.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.message import Message
from textual.widgets import Button, Input, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from . import REPO_URL, __version__, mcp, ui
from .agent import CONTEXT_MODES, THINK_LEVELS, Agent, parse_ctx
from .ollama_client import OllamaClient, OllamaError

HELP = """\
/model            pick a model from the list
/model <name>     switch model directly
/models           list installed models
/tools            list tools the model can use
/perms            show remembered permissions
/reset-perms      forget remembered permissions
/select           toggle select mode (same as F2)
/copy             copy the last reply to the clipboard
/copy all         copy the whole conversation
/tasks            show the model's task list (progress is on the bottom line)
/plan             show the plan saved on disk (.llmcmd/plan.md)
/planbox          show or hide the plan box on the right (remembered)
/resume           continue an unfinished plan from an earlier session
/clear            start a new conversation (context reset)
/verbose          toggle full tool output and token speed
/ctx [size]       context size, e.g. /ctx 256k (remembered); /ctx default follows the model
/think [level]    how hard the model thinks: off, low, medium, high, max (remembered)
/context [mode]   old context: compact (default), drop, or step (forget each finished plan step)
/mcp [on|off|restart NAME]  MCP servers and their tools (see ~/.llmcmd/mcp.json)
/exit             quit (or Ctrl-D)
The conversation is kept only while llmcmd runs: quitting or /clear resets the model's context.
Mouse-drag marks text anywhere in the chat; Ctrl-C copies the marked text (paste with Cmd-V).
F2 toggles select mode: the terminal's own mouse marking and Cmd-C work (PgUp/PgDn scroll).
Keys: Enter send · \\ then Enter new line · Esc (or Ctrl-C with nothing selected) interrupt · ↑/↓ input history · PgUp/PgDn scroll"""


LOGO = [
    "╻  ╻  ┏┳┓┏━╸┏┳┓╺┳┓",
    "┃  ┃  ┃┃┃┃  ┃┃┃ ┃┃",
    "┗━╸┗━╸╹ ╹┗━╸╹ ╹╺┻┛",
]
LOGO_COLORS = ["#7aa2f7", "#9d7cd8", "#bb9af7"]


def _welcome(version: str, root: str) -> Text:
    info = [
        Text.assemble(("  local AI coding agent", "bold"), ("  v" + version, "dim")),
        Text.assemble(("  root ", "dim"), (root, "")),
        Text.assemble(("  /help", "bold"), (" commands · ", "dim"), ("Esc", "bold"), (" interrupt · ", "dim"),
                      ("Ctrl-D", "bold"), (" quit", "dim")),
    ]
    t = Text()
    for i, (row, color) in enumerate(zip(LOGO, LOGO_COLORS)):
        t.append(row, style=f"bold {color}")
        t.append_text(info[i])
        if i < len(LOGO) - 1:
            t.append("\n")
    repo = REPO_URL.removeprefix("https://")
    t.append("\n" + " " * len(LOGO[0]))
    t.append_text(Text.assemble(("  ★ ", "bold #e0af68"), (repo, f"underline #7aa2f7 link {REPO_URL}"),
                                ("  star it if you like it · by 0xDEEDEE", "dim")))
    return t


# ---------------------------------------------------------------------------- dialogs
class ModelScreen(ModalScreen[str | None]):
    """Numbered list of installed models; Enter picks, Esc cancels."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, models: list[dict], default: str | None, host: str) -> None:
        super().__init__()
        self.models = models
        self.default = default
        self.host = host

    def compose(self) -> ComposeResult:
        w = max(len(m["name"]) for m in self.models)
        opts = []
        for i, m in enumerate(self.models, 1):
            size = f"{m['size'] / 1e9:.1f} GB" if m["size"] else ""
            label = Text.assemble(
                (f"{i:>2}) ", "dim"), (f"{m['name']:<{w}}  ", "bold"),
                (f"{m['params']:>8}  {m['quant']:<8} {size:>9}", "dim"),
                ("  (last used)" if m["name"] == self.default else "", "green"),
            )
            opts.append(Option(label, id=m["name"]))
        with Vertical(id="dialog") as d:
            d.border_title = "Choose a model"
            d.border_subtitle = f"{self.host} · ↑↓ or number · Enter · Esc"
            yield OptionList(*opts, id="models")

    def on_mount(self) -> None:
        ol = self.query_one(OptionList)
        names = [m["name"] for m in self.models]
        ol.highlighted = names.index(self.default) if self.default in names else 0
        ol.focus()

    def on_key(self, event) -> None:
        if event.character and event.character.isdigit():
            idx = int(event.character) - 1
            if 0 <= idx < len(self.models):
                event.stop()
                self.dismiss(self.models[idx]["name"])

    @on(OptionList.OptionSelected)
    def _picked(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class PermissionScreen(ModalScreen[tuple[str, str]]):
    """Yes (remember) / Once / No, with an optional reason passed back to the model."""

    BINDINGS = [
        Binding("y", "choose('y')", "Yes"),
        Binding("o", "choose('o')", "Once"),
        Binding("n", "choose('n')", "No"),
        Binding("escape", "choose('n')", "No"),
    ]

    def __init__(self, key: str, summary: str) -> None:
        super().__init__()
        self.key = key
        self.summary = summary

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="perm") as d:
            d.border_title = f"⚠ First use of {self.key}"
            d.border_subtitle = "y yes, remember · o once · n no"
            yield Static(Text(self.summary.strip("\n")), id="summary")
            yield Input(placeholder="reason if you deny (optional, sent to the model)", id="reason")
            with Horizontal(id="buttons"):
                yield Button("Yes, remember (y)", id="y", variant="success")
                yield Button("Once (o)", id="o", variant="primary")
                yield Button("No (n)", id="n", variant="error")

    def on_mount(self) -> None:
        self.query_one("#y", Button).focus()

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        self.action_choose(event.button.id)

    @on(Input.Submitted, "#reason")
    def _reason_entered(self) -> None:
        self.action_choose("n")

    def action_choose(self, choice: str) -> None:
        reason = self.query_one("#reason", Input).value.strip() if choice == "n" else ""
        self.dismiss((choice, reason))


# ---------------------------------------------------------------------------- input with history
class ChatLog(VerticalScroll):
    """The chat. Tells the app when its height changes, so the plan box can match it."""

    def on_resize(self, event: events.Resize) -> None:
        fit = getattr(self.app, "_fit_side", None)
        if fit and self.app.query("#side"):
            fit()


class PromptArea(TextArea):
    """Growing, word-wrapping input box.

    Enter sends · a trailing backslash + Enter inserts a new line ·
    ↑/↓ move through wrapped lines, and recall history once the cursor can't move further.
    """

    class Submitted(Message):
        def __init__(self, area: "PromptArea", value: str) -> None:
            super().__init__()
            self.area = area
            self.value = value

    def __init__(self, history_file: Path, **kw) -> None:
        super().__init__(soft_wrap=True, show_line_numbers=False, highlight_cursor_line=False,
                         tab_behavior="focus", compact=True, **kw)
        self._hist_file = history_file
        try:
            self._hist = [h.replace("\x1f", "\n") for h in history_file.read_text().splitlines()[-500:]]
        except OSError:
            self._hist = []
        self._hist_pos = len(self._hist)

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.text = text
        self.move_cursor(self.document.end)

    def remember(self, text: str) -> None:
        if text and (not self._hist or self._hist[-1] != text):
            self._hist.append(text)
            try:
                with open(self._hist_file, "a") as fh:
                    fh.write(text.replace("\n", "\x1f") + "\n")  # keep multi-line entries on one line
            except OSError:
                pass
        self._hist_pos = len(self._hist)

    def _recall(self, step: int) -> None:
        if not self._hist:
            return
        self._hist_pos = max(0, min(len(self._hist), self._hist_pos + step))
        self.value = self._hist[self._hist_pos] if self._hist_pos < len(self._hist) else ""

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            row, col = self.cursor_location
            if col > 0 and self.document.get_line(row)[:col].endswith("\\"):
                self.replace("\n", (row, col - 1), (row, col))  # "\" + Enter -> new line
            else:
                self.post_message(self.Submitted(self, self.text))
            return
        await super()._on_key(event)

    def _wheel_in_select_mode(self, direction: int) -> bool:
        app = self.app
        if getattr(app, "select_mode", False) and not self.text:
            app.query_one("#log").scroll_relative(y=3 * direction, animate=False)
            return True
        return False

    def action_cursor_up(self, select: bool = False) -> None:
        if self._wheel_in_select_mode(-1):
            return
        before = self.cursor_location
        super().action_cursor_up(select)
        if not select and self.cursor_location == before:
            self._recall(-1)

    def action_cursor_down(self, select: bool = False) -> None:
        if self._wheel_in_select_mode(1):
            return
        before = self.cursor_location
        super().action_cursor_down(select)
        if not select and self.cursor_location == before:
            self._recall(1)


# ---------------------------------------------------------------------------- sink
class TuiSink(ui.Sink):
    """Agent output → widgets. Called from the worker thread."""

    has_stats_panel = True   # speed etc. go to the statistics box, not into the chat

    def __init__(self, app: "LlmcmdApp") -> None:
        self.app = app

    def stats_updated(self, stats: dict) -> None:
        self._ui(self.app.update_stats, stats)

    def _ui(self, fn, *a):
        self.app.call_from_thread(fn, *a)

    def thinking_start(self) -> None:
        self._ui(self.app.spin_label, "thinking")

    def thinking_stop(self) -> None:
        self._ui(self.app.spin_label, "working")

    def reply_start(self, model: str) -> None:
        self._ui(self.app.spin_label, "writing")
        self._ui(self.app.reply_start, model)

    def reply_token(self, text: str) -> None:
        self._ui(self.app.reply_token, text)

    def reply_end(self) -> None:
        self._ui(self.app.reply_end)

    def tasks_updated(self, tasks: list[dict]) -> None:
        self._ui(self.app.set_tasks, tasks)

    def tool_call(self, name: str, args: str) -> None:
        self._ui(self.app.spin_label, f"running {name}")
        self._ui(self.app.add_line, Text.assemble(("▸ ", "cyan"), (name, "bold cyan"), (f"({args})", "dim")), "tool")

    def tool_ok(self, summary: str, full: str | None) -> None:
        self._ui(self.app.add_line, Text.assemble(("  ✓ ", "green"), (summary, "dim")), "tool")
        if full:
            self._ui(self.app.add_line, Text(full, style="dim"), "toolfull")

    def tool_fail(self, message: str) -> None:
        self._ui(self.app.add_line, Text(f"  ✗ {message}", style="red"), "tool")

    def notice(self, message: str, style: str = "dim") -> None:
        st = {"warn": "yellow", "error": "red"}.get(style, "dim")
        self._ui(self.app.add_line, Text(message.strip(), style=st), "notice")


# ---------------------------------------------------------------------------- app
class LlmcmdApp(App):
    TITLE = "llmcmd"
    PLAN_HISTORY = 5                              # earlier plans kept in the plan box, under the current one
    CSS = """
    Screen { background: $background; }
    #frame {
        height: 1fr;
        layers: base over;
        border: round $accent;
        border-title-color: $accent;
        border-title-style: bold;
        border-subtitle-color: $text-muted;
        padding: 0 1;
    }
    #log { height: 1fr; scrollbar-size-vertical: 1; }
    #side { layer: over; dock: right; width: 40; height: 7; margin-right: 1; display: none; }
    #side.on { display: block; }
    #stats, #planbox {
        width: 40; border: round $accent 60%; border-title-color: $accent; border-title-align: right;
        background: $surface; color: $text; padding: 0 1; display: none;
    }
    #stats { height: 7; }
    #planbox { height: 1fr; border-subtitle-color: $text-muted; border-subtitle-align: right; }
    #planscroll { height: 1fr; scrollbar-size-vertical: 1; overflow-x: hidden; }
    #plantext { width: 1fr; height: auto; }
    #planbar { height: 2; margin-top: 1; }
    #stats.on, #planbox.on { display: block; }
    #log.side-room { padding-right: 41; }   /* the tall plan box gets its own column */
    #log > Static { width: 1fr; }
    .user { margin-top: 1; text-style: bold; }
    .reply-head { margin-top: 1; color: $accent; }
    .reply { padding-left: 2; }
    Markdown.reply { margin: 0; padding: 0 0 0 2; background: transparent; }
    Markdown.reply MarkdownHeader { margin: 1 0 0 0; }
    Markdown.reply > *:first-child { margin-top: 0; }
    .tool { padding-left: 1; }
    .toolfull { padding-left: 4; }
    .notice { margin-top: 1; }
    .banner { margin: 1 0 0 0; }
    #spinner { height: 1; color: $accent; display: none; }
    #spinner.on { display: block; }
    #inputbar { height: auto; border-top: solid $accent 50%; }
    #prompt-sign { width: 3; height: 1; color: $accent; text-style: bold; }
    #prompt { border: none; height: auto; min-height: 1; max-height: 10; padding: 0 0;
              background: $background; }
    #prompt:focus { border: none; background: $background; }

    ModalScreen { align: center middle; background: $background 60%; }
    #dialog {
        width: 80%; max-width: 110; height: auto; max-height: 80%;
        border: round $accent; background: $surface; padding: 1 2;
        border-subtitle-color: $text-muted;
    }
    #dialog.perm { border: round $warning; border-title-color: $warning; }
    #models { height: auto; max-height: 20; border: none; }
    #summary { margin-bottom: 1; }
    #reason { margin-bottom: 1; }
    #buttons { height: auto; align-horizontal: right; }
    #buttons Button { margin-left: 1; }
    """

    BINDINGS = [
        Binding("ctrl+c", "copy_or_interrupt", "Copy / interrupt", priority=True),
        Binding("escape", "interrupt", "Interrupt"),
        Binding("ctrl+d", "quit_app", "Quit", priority=True),
        Binding("f2", "toggle_select_mode", "Select mode", priority=True),
        Binding("pageup", "scroll(-1)", show=False),
        Binding("pagedown", "scroll(1)", show=False),
    ]

    def __init__(self, agent: Agent, client: OllamaClient, first_prompt: str | None,
                 load_config, save_config, select_mode: bool = False) -> None:
        super().__init__()
        self.select_mode = False          # True = mouse released to the terminal (native selection)
        self._start_in_select = select_mode
        self._hinted = ""                 # last marked text the "Ctrl-C copies" hint was shown for
        self.transcript: list[str] = []   # plain-text copy of the chat, for /copy
        self.last_reply = ""
        self.agent = agent
        self.client = client
        self.first_prompt = first_prompt
        self.load_config = load_config
        self.save_config = save_config
        self.busy = False
        self._reply: Static | None = None
        self._reply_text = ""
        self._pending_perm = None
        self._shown_plan_size = 0
        self._preloading = False
        self._last_stats: dict = {}
        self._plan_view: tuple[list[dict], str] = ([], "")   # (steps, request) of the last plan
        self._plan_key = None                     # which plan that is (its start time)
        self._plan_history: list[tuple[list[dict], str]] = []   # earlier plans, newest first
        self.show_plan_box = bool(load_config().get("plan_box", True))
        self._plan_follow: tuple | None = None    # which running step the plan box last scrolled to
        self._spin_label = "thinking"
        self._spin_i = 0
        self._spin_t0 = 0.0
        agent.sink = TuiSink(self)
        if getattr(client, "server", None) is not None:
            client.server.say = agent.sink.notice    # vLLM restarts report into the chat, not stdout
        agent.perms.asker = self._ask_permission

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with Vertical(id="frame"):
            yield ChatLog(id="log")
            with Vertical(id="side"):
                yield Static(id="stats")
                with Vertical(id="planbox"):
                    with VerticalScroll(id="planscroll"):
                        yield Static(id="plantext")
                    yield Static(id="planbar")
            yield Static(id="spinner")
            with Horizontal(id="inputbar"):
                yield Static("$> ", id="prompt-sign")
                yield PromptArea(Path.home() / ".llmcmd_history", id="prompt",
                                  placeholder="Ask something, or /help")

    def on_mount(self) -> None:
        self.theme = "tokyo-night" if "tokyo-night" in self.available_themes else self.theme
        self._spin_timer = self.set_interval(0.08, self._spin_tick, pause=True)
        saved = self.agent.saved_plan()        # the last plan, from an earlier session
        if saved:
            self._plan_view = (saved["tasks"], saved.get("request", ""))
            self._plan_key = saved.get("id") or saved.get("started")
        self.update_stats(dict(self.agent.stats))
        self.update_plan_box()
        if self._start_in_select:
            self.call_after_refresh(self.action_toggle_select_mode)
        self._set_status()
        self.add_line(_welcome(__version__, self.agent.ws.display(60)), "banner")
        if self.agent.model:
            self._become_ready()
        else:
            self.query_one("#prompt", PromptArea).disabled = True
            self.pick_model(startup=True)

    def _become_ready(self) -> None:
        inp = self.query_one("#prompt", PromptArea)
        inp.disabled = False
        inp.focus()
        self._set_status()
        self.preload()
        if self.agent.instructions_file and not getattr(self, "_instr_shown", False):
            self._instr_shown = True
            self.add_line(Text(f"Project instructions: {self.agent.instructions_file} "
                               f"({self.agent.instructions_lines} lines)", style="dim"), "notice")
        if not getattr(self, "_plan_checked", False):
            self._plan_checked = True
            note = ui.plan_notice(self.agent.saved_plan())
            if note and not self.first_prompt:
                self.add_line(Text(note, style="yellow"), "notice")
        if self.first_prompt:
            text, self.first_prompt = self.first_prompt, None
            self.submit(text)

    def _set_status(self, status: str | None = None) -> None:
        frame = self.query_one("#frame")
        model = self.agent.model or "no model"
        frame.border_title = f" llmcmd ── {model} ── {self.agent.ws.display()} "
        tasks = ui.task_summary(self.agent.tasks)
        if tasks:
            room = max(20, self.size.width - len(status or "ready") - 30)
            tasks = (tasks if len(tasks) <= room else tasks[:room - 1] + "…") + " · "
        if self.select_mode:
            frame.border_subtitle = (f" {status or 'ready'} · {tasks}SELECT MODE: drag to mark, Cmd-C copies"
                                     f" · F2 back ")
        elif tasks:
            frame.border_subtitle = f" {status or 'ready'} · {tasks}/tasks · Esc interrupts "
        else:
            frame.border_subtitle = f" {status or 'ready'} · F2 select mode · /help · Esc interrupts · Ctrl-D quits "

    def _layout_side(self) -> None:
        """Show the right-hand column when the stats box or the plan box is on."""
        stats = self.query_one("#stats").has_class("on")
        plan = self.query_one("#planbox").has_class("on")
        self.query_one("#side").set_class(stats or plan, "on")
        self.query_one("#log").set_class(plan, "side-room")
        self._fit_side()

    def _fit_side(self) -> None:
        """With the plan box on, the right-hand column runs the full height of the chat area,
        so the plan box gets all the room there is (it follows a growing input box too)."""
        side = self.query_one("#side")
        if self.query_one("#planbox").has_class("on"):
            h = self.query_one("#log").size.height
            if h and side.styles.height != h:
                side.styles.height = h
        else:
            side.styles.height = 7

    def update_plan_box(self, width: int | None = None) -> None:
        """The plan box under the statistics box: the last plan, with done, running and pending steps."""
        box = self.query_one("#planbox", Vertical)
        scroll = self.query_one("#planscroll", VerticalScroll)
        tasks, request = self._plan_view
        wide = (width or self.size.width) >= 90   # on narrow terminals the chat needs the room
        box.set_class(bool(tasks) and self.show_plan_box and wide, "on")
        self._layout_side()
        if not box.has_class("on"):
            return
        done = sum(t["status"] == "done" for t in tasks)
        box.border_title = " plan ✓ " if done == len(tasks) else f" plan {done}/{len(tasks)} "
        width = 35                               # leaves a column for the scrollbar
        t = Text()
        self._render_plan(t, tasks, request, width, current=True)
        for old_tasks, old_request in self._plan_history:
            done_old = sum(x["status"] == "done" for x in old_tasks)
            label = f" earlier plan {done_old}/{len(old_tasks)} "
            t.append("\n" + "─" * 2 + label + "─" * max(0, width - 2 - len(label)) + "\n", style="dim")
            self._render_plan(t, old_tasks, old_request, width, current=False)
        self.query_one("#plantext", Static).update(t)
        self._update_step_bar()
        # follow the work: when another step starts, scroll it into view (a couple of done steps above it)
        cur = next((i for i, x in enumerate(tasks) if x["status"] == "in_progress"),
                   next((i for i, x in enumerate(tasks) if x["status"] != "done"), len(tasks) - 1))
        key = (len(tasks), cur, request)
        if key != self._plan_follow:
            self._plan_follow = key
            line = cur + (1 if request else 0)
            self.call_after_refresh(scroll.scroll_to, y=max(0, line - 2), animate=False)
        self.call_after_refresh(self._plan_subtitle)

    @staticmethod
    def _render_plan(t: Text, tasks: list[dict], request: str, width: int, current: bool) -> None:
        """One plan in the plan box: its request, then its steps. Earlier plans are dimmed."""
        if request:
            r = " ".join(request.split())
            t.append(r if len(r) <= width else r[: width - 1] + "…", style="italic dim")
            t.append("\n")
        styles = ({"done": "green dim", "in_progress": "bold yellow", "pending": ""} if current
                  else {"done": "dim", "in_progress": "dim", "pending": "dim"})
        for i, task in enumerate(tasks):
            line = ui.PLAN_ICONS.get(task["status"], "·") + " " + task["title"]
            if len(line) > width:
                line = line[: width - 1] + "…"
            t.append(line, style=styles.get(task["status"], ""))
            if i < len(tasks) - 1:
                t.append("\n")

    def _update_step_bar(self) -> None:
        """Progress of the running step. Without an estimate from the model, a block slides along
        while it's working (driven by the spinner)."""
        tasks = self._plan_view[0]
        if not tasks or not self.query_one("#planbox").has_class("on"):
            return
        self.query_one("#planbar", Static).update(
            ui.step_bar(tasks, 36, phase=self._spin_i if self.busy else None))

    def _plan_subtitle(self) -> None:
        box, scroll = self.query_one("#planbox"), self.query_one("#planscroll", VerticalScroll)
        box.border_subtitle = (" wheel scrolls · /planbox hides " if scroll.max_scroll_y > 0
                               else " /planbox hides ")

    def update_stats(self, stats: dict) -> None:
        """The statistics box (top-right corner), visible in verbose mode."""
        self._last_stats = stats
        box = self.query_one("#stats", Static)
        box.set_class(self.agent.verbose, "on")
        self._layout_side()
        if not self.agent.verbose:
            return
        box.border_title = (f" {self.agent.model or 'stats'}"
                            + (f" · think {self.agent.think}" if self.agent.think else "") + " ")
        if not stats.get("rounds"):
            lines = ["speed   –", f"context ~{ui._k(stats.get('ctx_used') or self.agent._tokens())}"
                     + (f" / {ui._k(stats['ctx_max'])}" if stats.get("ctx_max") else ""),
                     "tokens  –", "rounds  0 · tools 0", "last    waiting for a reply"]
        else:
            lines = ui.stats_lines(stats)
        t = Text()
        for i, line in enumerate(lines):
            label, _, value = line.partition(" ")
            t.append(f"{label:<8}", style="dim")
            t.append(value.strip())
            if i < len(lines) - 1:
                t.append("\n")
        box.update(t)

    def set_tasks(self, tasks: list[dict]) -> None:
        if tasks:   # an empty list just means "no plan for this request"; keep showing the last one
            plan = self.agent.plan or {}
            key = plan.get("id") or plan.get("started")
            if key != self._plan_key and self._plan_view[0]:
                # a new plan: the one shown so far moves down, under a separator
                self._plan_history.insert(0, self._plan_view)
                del self._plan_history[self.PLAN_HISTORY:]
            self._plan_key = key
            self._plan_view = ([dict(t) for t in tasks], plan.get("request") or self.agent._request)
            self.update_plan_box()
        new_plan = len(tasks) != self._shown_plan_size
        self._shown_plan_size = len(tasks)
        in_box = self.query_one("#planbox").has_class("on")
        if tasks and new_plan and not in_box:   # no plan box: show the plan once in the chat instead
            self.add_line(Text("▣ Plan\n" + "\n".join("  " + l for l in ui.task_lines(tasks)), style="cyan"),
                          "notice")
        self._set_status()

    # ------------------------------------------------------------------ model preload
    @work(thread=True, exclusive=True, group="preload")
    def preload(self, force: bool = False) -> None:
        """Load the selected model into memory right away (with llmcmd's context size),
        so the first question doesn't wait for it. You can type meanwhile. force: load it again
        even if it's in memory (after a context size change)."""
        model = self.agent.model
        if not model:
            return
        try:
            if not force and model in self.client.loaded_models():
                return
        except Exception:
            return
        self.call_from_thread(self._preload_started, model)
        t0 = time.monotonic()
        try:
            self.client.load_model(model, self.agent.num_ctx)
            note, style = f"{model} loaded ({time.monotonic() - t0:.1f}s)", "dim"
        except OllamaError as e:
            note, style = f"Could not preload {model}: {e}", "yellow"
        except Exception as e:  # never let a preload problem disturb the session
            note, style = f"Could not preload {model}: {e!r}", "yellow"
        self.call_from_thread(self._preload_done, note, style)

    def _preload_started(self, model: str) -> None:
        self._preloading = True
        if not self.busy:
            self.spin_start()
            self.spin_label(f"loading {model}")

    def _preload_done(self, note: str, style: str) -> None:
        self._preloading = False
        self.add_line(Text(note, style=style), "notice")
        if not self.busy:
            self.spin_stop()

    # ------------------------------------------------------------------ spinner
    def spin_start(self) -> None:
        self._spin_t0 = time.monotonic()
        self._spin_label = "thinking"
        self.query_one("#spinner").add_class("on")
        self._spin_tick()
        self._spin_timer.resume()

    def spin_stop(self) -> None:
        self._spin_timer.pause()
        self.query_one("#spinner", Static).remove_class("on")
        self._set_status()
        self._update_step_bar()                   # stop the "working" animation

    def spin_label(self, label: str) -> None:
        self._spin_label = label

    def _spin_tick(self) -> None:
        frame = ui.SPINNER[self._spin_i % len(ui.SPINNER)]
        self._spin_i += 1
        secs = int(time.monotonic() - self._spin_t0)
        label = f"{self._spin_label}… {secs}s"
        self.query_one("#spinner", Static).update(
            Text.assemble((frame + " ", "bold"), (label, ""), ("   Esc to interrupt", "dim")))
        self._set_status(f"{frame} {label}")
        cur = next((t for t in self._plan_view[0] if t.get("status") == "in_progress"), None)
        if cur is not None and cur.get("progress") is None:
            self._update_step_bar()           # animate the "working" bar

    # ------------------------------------------------------------------ log helpers
    def _chat(self) -> VerticalScroll:
        return self.query_one("#log", VerticalScroll)

    def _at_bottom(self) -> bool:
        log = self._chat()
        return log.scroll_y >= log.max_scroll_y - 2

    def _mount(self, widget: Static) -> None:
        stick = self._at_bottom()
        self._chat().mount(widget)
        if stick:
            self._chat().scroll_end(animate=False)

    def add_line(self, content, cls: str = "") -> None:
        self._mount(Static(content, classes=cls))
        if cls != "banner":
            self.transcript.append(content.plain if isinstance(content, Text) else str(content))

    def reply_start(self, model: str) -> None:
        self._mount(Static(Text(f"◆ {model}"), classes="reply-head"))
        self._reply_text = ""
        self._reply = Static("", classes="reply")
        self._mount(self._reply)

    def reply_token(self, text: str) -> None:
        if self._reply is None:
            self.reply_start(self.agent.model)
        stick = self._at_bottom()
        self._reply_text += text
        self._reply.update(Text(self._reply_text))
        if stick:
            self._chat().scroll_end(animate=False)

    def reply_end(self) -> None:
        if self._reply_text.strip():
            self.last_reply = self._reply_text.strip()
            self.transcript.append(f"◆ {self.agent.model}\n{self.last_reply}")
        if self._reply is not None and self._reply_text.strip():
            # final render with Textual's Markdown widget (selectable, unlike rich Markdown)
            stick = self._at_bottom()
            md = Markdown(self._reply_text, classes="reply")
            self._chat().mount(md, after=self._reply)
            self._reply.remove()
            if stick:
                self.call_after_refresh(self._chat().scroll_end, animate=False)
        self._reply = None

    # ------------------------------------------------------------------ permission dialog (worker thread)
    def _ask_permission(self, key: str, summary: str) -> tuple[str, str]:
        done = threading.Event()
        result: dict = {}

        def callback(r):
            result.setdefault("r", r or ("n", ""))
            done.set()

        self._pending_perm = (done, result)
        self.call_from_thread(self.spin_label, "waiting for your answer")
        self.call_from_thread(self.push_screen, PermissionScreen(key, summary), callback)
        done.wait()
        self._pending_perm = None
        if self.agent.cancel.is_set():
            return "n", "User quit."
        self.call_from_thread(self.spin_label, "working")
        return result["r"]

    # ------------------------------------------------------------------ model picker
    @work(exclusive=False, group="picker")
    async def pick_model(self, startup: bool = False) -> None:
        try:
            models = self.client.model_details()
        except OllamaError as e:
            self.add_line(Text(str(e), style="red"), "notice")
            if startup:
                self.add_line(Text(f"Start {self.client.label}, then press Ctrl-D and run llmcmd again.",
                                   style="yellow"), "notice")
            return
        if not models:
            self.add_line(Text(self.client.no_models_hint, style="red"), "notice")
            return
        default = self.agent.model or self.load_config().get("last_model")
        choice = await self.push_screen_wait(ModelScreen(models, default, self.client.host))
        if choice:
            self.agent.model = choice
            self.update_stats(self._last_stats)
            self.save_config(last_model=choice)
            self.add_line(Text(f"Model: {choice} · context {self.agent.num_ctx} ({self.agent.ctx_source})",
                               style="dim"), "notice")
        elif startup:
            self.exit()
            return
        self._become_ready()

    # ------------------------------------------------------------------ input
    @on(PromptArea.Submitted)
    def _submitted(self, event: PromptArea.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        inp = self.query_one("#prompt", PromptArea)
        if self.busy:
            self.notify("Still working. Press Esc to interrupt.", severity="warning")
            return
        inp.remember(text)
        inp.value = ""
        self.submit(text)

    def submit(self, text: str) -> None:
        if text.startswith("/"):
            self.command(text)
            return
        self._chat().scroll_end(animate=False)
        self.add_line(Text.assemble(("$> ", "bold blue"), (text, "bold")), "user")
        self.run_agent(text)

    @work(thread=True, exclusive=True, group="mcp")
    def mcp_command(self, arg: str) -> None:
        if arg.split()[:1] in (["on"], ["restart"]):
            self.call_from_thread(self.add_line, Text(f"Starting MCP server {arg.split()[-1]} …", style="dim"), "notice")
        text = mcp.command(self.agent.mcp, arg, self.agent.sync_mcp)
        self.call_from_thread(self.add_line, Text(text, style="dim"), "notice")

    @work(thread=True, exclusive=True, group="agent")
    def run_agent(self, text: str, resume: bool = False) -> None:
        self.busy = True
        self.call_from_thread(self.spin_start)
        try:
            self.agent.resume() if resume else self.agent.ask(text)
        except OllamaError as e:
            self.agent.sink.notice(str(e), "error")
            if self.agent.messages and self.agent.messages[-1]["role"] == "user":
                self.agent.messages.pop()
        except Exception as e:  # keep the UI alive on unexpected errors
            self.agent.sink.notice(f"Error: {e!r}", "error")
        finally:
            self.busy = False
            self.call_from_thread(self.spin_stop)

    # ------------------------------------------------------------------ slash commands
    def command(self, text: str) -> None:
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        a = self.agent
        say = lambda s, style="dim": self.add_line(Text(s, style=style), "notice")
        if cmd in ("/exit", "/quit", "/q"):
            self.action_quit_app()
        elif cmd == "/help":
            say(HELP, "")
        elif cmd == "/clear":
            a.reset()
            self._shown_plan_size = 0
            self._set_status()
            self._chat().remove_children()
            self.transcript.clear()
            self.last_reply = ""
            say("Conversation cleared." + (f" Project instructions reloaded from {a.instructions_file}."
                                           if a.instructions_file else ""))
        elif cmd == "/model" and not arg:
            self.pick_model()
        elif cmd == "/model":
            try:
                names = self.client.list_models()
            except OllamaError as e:
                say(str(e), "red")
                return
            m = next((n for n in names if arg in (n, n.removesuffix(":latest"))), None)
            if not m:
                pref = [n for n in names if n.startswith(arg)]
                m = pref[0] if len(pref) == 1 else None
            if m:
                a.model = m
                self.update_stats(self._last_stats)
                self.save_config(last_model=m)
                self._set_status()
                self.preload()
                say(f"Model: {m} · context {a.num_ctx} ({a.ctx_source})")
            else:
                say(f"Not found. Installed: {', '.join(names)}", "red")
        elif cmd == "/models":
            try:
                say("\n".join(("* " if n == a.model else "  ") + n for n in self.client.list_models()), "")
            except OllamaError as e:
                say(str(e), "red")
        elif cmd == "/tools":
            tags = {"read": "", "write": " [asks first time]", "exec": " [asks per program]"}
            say("\n".join(f"{t.name}{tags[t.kind]} — {t.description}" for t in a.tools.values()), "")
        elif cmd == "/perms":
            say("\n".join(sorted(a.perms.approved)) or "No remembered permissions.")
        elif cmd == "/reset-perms":
            a.perms.reset()
            say("Permissions reset.")
        elif cmd == "/tasks":
            if a.tasks:
                say(ui.task_summary(a.tasks) + "\n" + "\n".join(ui.task_lines(a.tasks)), "")
            else:
                say("No task list yet. The model creates one for requests with several steps.")
        elif cmd == "/plan":
            say(ui.plan_view(a.saved_plan(), a.plans.md), "")
        elif cmd == "/planbox":
            self.show_plan_box = not self.show_plan_box
            self.save_config(plan_box=self.show_plan_box)
            self.update_plan_box()
            if not self.show_plan_box:
                say("Plan box hidden (remembered). /planbox shows it again.")
            elif not self._plan_view[0]:
                say("Plan box on. It appears as soon as there's a plan.")
            elif self.size.width < 90:
                say("Plan box on, but the window is too narrow for it (needs 90 columns).")
            else:
                say("Plan box on.")
        elif cmd == "/resume":
            saved = a.saved_plan()
            if not ui.plan_notice(saved):
                say("Nothing to resume: there's no unfinished plan." if not saved
                    else "The saved plan is already finished.")
            elif self.busy:
                self.notify("Still working. Press Esc to interrupt.", severity="warning")
            else:
                self.add_line(Text.assemble(("$> ", "bold blue"), ("/resume ", "bold"),
                                            (ui.short(" ".join(saved["request"].split()), 120), "dim")), "user")
                self.run_agent("", resume=True)
        elif cmd == "/select":
            self.action_toggle_select_mode()
        elif cmd == "/copy":
            if arg == "all":
                text = "\n\n".join(self.transcript)
            else:
                text = self.last_reply
            if not text:
                say("Nothing to copy yet.")
            else:
                self._copy(text)
                n = text.count("\n") + 1
                say(f"Copied {'the whole conversation' if arg == 'all' else 'the last reply'} "
                    f"({n} line{'s' if n != 1 else ''}) to the clipboard.")
        elif cmd == "/mcp":
            if arg and self.busy:
                say("Wait until the model has finished (or press Esc), then switch MCP servers.", "yellow")
            else:
                self.mcp_command(arg)
        elif cmd == "/ctx":
            if arg == "default" or (arg and parse_ctx(arg)):
                a.set_ctx(None if arg == "default" else parse_ctx(arg))
                self.save_config(ctx=a.fixed_ctx)
                self.update_stats(dict(a.stats))
                say(f"context: {a.num_ctx} tokens ({ui._k(a.num_ctx)}, {a.ctx_source}), remembered; "
                    f"loading {a.model} with it")
                if not self.busy:
                    self.preload(force=True)
            elif arg:
                say(f"Not a size: {arg}. Examples: /ctx 256k, /ctx 65536, /ctx default", "red")
            else:
                say(f"context: {a.num_ctx} tokens ({ui._k(a.num_ctx)}, {a.ctx_source}). "
                    f"Set with /ctx 256k, or /ctx default to follow the model")
        elif cmd == "/think":
            if arg in THINK_LEVELS or arg == "default":
                a.think = None if arg == "default" else arg
                self.save_config(think=a.think)
                self.update_stats(self._last_stats)
                say(f"thinking: {a.think or 'model default'} (remembered for next time)")
            elif arg:
                say(f"Unknown level {arg}. Use: {', '.join(THINK_LEVELS)} or default", "red")
            else:
                say(f"thinking: {a.think or 'model default'}. "
                    f"Set with /think {'|'.join(THINK_LEVELS)} or /think default")
        elif cmd == "/context":
            if arg in CONTEXT_MODES:
                a.context_mode = arg
                self.save_config(context_mode=arg)
                say(f"context mode: {arg}: {CONTEXT_MODES[arg]} (remembered for next time)")
            elif arg:
                say(f"Unknown mode {arg}. Use: /context compact, /context drop or /context step", "red")
            else:
                say(f"context mode: {a.context_mode}: {CONTEXT_MODES[a.context_mode]}\n"
                    "Switch with /context compact, /context drop or /context step")
        elif cmd == "/verbose":
            a.verbose = not a.verbose
            self.save_config(verbose=a.verbose)
            self.update_stats(self._last_stats)
            say(f"verbose={'on' if a.verbose else 'off'}"
                + (": statistics in the top-right corner, full tool output in the chat" if a.verbose else ""))
        else:
            say(f"Unknown command {cmd}. Type /help.", "red")

    # ------------------------------------------------------------------ actions
    def _copy(self, text: str) -> None:
        """Copy to the system clipboard. OSC 52 via Textual, plus pbcopy on macOS
        (Terminal.app ignores OSC 52)."""
        self.copy_to_clipboard(text)
        if sys.platform == "darwin":
            try:
                # force UTF-8 so pbcopy doesn't mangle ▸ ✓ and other non-ASCII characters
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=2, check=False,
                               env={**os.environ, "LC_CTYPE": "UTF-8", "LANG": "en_US.UTF-8"})
            except (OSError, subprocess.SubprocessError):
                pass

    def on_resize(self, event: events.Resize) -> None:
        if self.query("#planbox"):            # resize events can come before the layout exists
            self.update_plan_box(event.size.width)   # hide or show it as the window gets narrow or wide

    # The highlight is drawn by llmcmd, not by the terminal, so the terminal's own Copy can't
    # see it. Marking only marks: nothing goes to the clipboard until you press Ctrl-C (or /copy).
    # That matters over SSH, where copying lands on the clipboard of the machine you sit at.
    def on_mouse_up(self, event: events.MouseUp) -> None:
        if not self.select_mode:
            self.set_timer(0.05, self._selection_hint)

    def _selection_hint(self) -> None:
        text = self.screen.get_selected_text() or ""
        if text.strip() and text != self._hinted:
            self._hinted = text
            lines = text.count("\n") + 1
            self.notify(f"Marked {lines} line{'s' if lines != 1 else ''}. Ctrl-C copies.", timeout=2)

    def action_copy_or_interrupt(self) -> None:
        focused = self.focused
        text = ""
        if isinstance(focused, TextArea) and focused.selected_text:
            text = focused.selected_text
        else:
            text = self.screen.get_selected_text() or ""
        if text:
            self._copy(text)
            self.screen.clear_selection()
            self._hinted = ""
            lines = text.count("\n") + 1
            self.notify(f"Copied {lines} line{'s' if lines != 1 else ''}.", timeout=1.5)
            return
        self.action_interrupt()

    def action_interrupt(self) -> None:
        if self.busy:
            self.agent.cancel.set()
            self.agent.client.abort()
            self.spin_label("interrupting")
        else:
            inp = self.query_one("#prompt", PromptArea)
            if inp.value:
                inp.value = ""
            else:
                self.notify("Ctrl-D or /exit quits.", timeout=2)

    def action_toggle_select_mode(self) -> None:
        """Release / re-capture the mouse so the terminal's own selection works."""
        driver = getattr(self, "_driver", None)
        if driver is None or not hasattr(driver, "_disable_mouse_support"):
            self.notify("This terminal driver can't switch mouse capture.", severity="warning")
            return
        self.select_mode = not self.select_mode
        if self.select_mode:
            driver._disable_mouse_support()
            self.screen.clear_selection()
            self.notify("Select mode: drag with the mouse to mark text, Cmd-C to copy. F2 to go back.",
                        timeout=4)
        else:
            driver._enable_mouse_support()
            self.notify("Mouse back in llmcmd.", timeout=2)
        self._set_status()

    def action_quit_app(self) -> None:
        self.agent.cancel.set()
        self.agent.client.abort()
        pending = self._pending_perm
        if pending:  # unblock the worker waiting on a permission dialog
            pending[1].setdefault("r", ("n", "User quit."))
            pending[0].set()
        self.exit()

    def action_scroll(self, direction: int) -> None:
        log = self._chat()
        (log.scroll_page_down if direction > 0 else log.scroll_page_up)(animate=False)


def run_tui(agent: Agent, client: OllamaClient, first_prompt: str | None, load_config, save_config,
            select_mode: bool = False) -> None:
    LlmcmdApp(agent, client, first_prompt, load_config, save_config, select_mode=select_mode).run()
