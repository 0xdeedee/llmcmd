"""The agent loop: send conversation to Ollama, execute requested tools, repeat."""

from __future__ import annotations

import json
import os
import re
import itertools
import threading
import time
from datetime import date

from . import ollama_server, vllm_server
from . import plan as planfile
from . import ui
from .ollama_client import OllamaClient, OllamaError
from .permissions import Permissions
from .tools import Tool, ToolError, Workspace, _obj, build_tools, call_tool, command_programs

SYSTEM_PROMPT = """You are llmcmd, a coding and file-system assistant running in the user's terminal.
You work inside the workspace root: {root}
OS: {os}. Today: {today}.

You can call tools to inspect and change files and to run shell commands.
Guidelines:
- Explore before changing things: use list_dir, find_files, search_text and read_file.
- All paths are relative to the workspace root; you cannot touch anything outside it.
- To modify an existing file prefer edit_file with an exact snippet; use write_file for new files or full rewrites.
- Use run_command for builds, tests, git, etc. Keep commands non-interactive.
- If a tool returns an error or permission is denied, adapt; do not repeat the same call blindly.
- Large tasks are fine: work through them file by file until everything is done; do not stop early to ask.
- To keep within your context window, llmcmd may replace older tool outputs with a short stub.
  If you need that content again, just call the tool again.
- For any request that takes several steps, FIRST call update_tasks with a short plan
  (3-10 concrete steps), then keep it current: mark a step "in_progress" when you start it
  and "done" when it's finished, and add steps you discover. The user sees the progress.
  If the last step needs the user (e.g. "Ask the user to confirm"), end your turn with the
  question; the user's reply marks that step done.
  While a step takes many tool calls, call step_progress now and then with how far along
  that step is (a percent estimate, e.g. after 3 of 12 files: 25).
- When done, reply with a short summary of what you did. Be concise.

Top level of the workspace:
{listing}
"""


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {}
        except ValueError:
            return {}
    return {}


# Special tokens some chat templates leak into the text (Llama 3/4, Qwen, etc.)
_LEAKED = re.compile(r"<\|[a-z_]+\|>|</?tool_call>|</?function[^>]*>")
_DECODER = json.JSONDecoder()


def _as_call(obj, tools: dict[str, Tool]) -> dict | None:
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = fn.get("name")
    if name not in tools:
        return None
    args = _parse_args(fn.get("arguments", fn.get("parameters", {})))
    if args.get("path") == "":
        args["path"] = "."
    return {"function": {"name": name, "arguments": args}}


def _tool_calls_from_text(text: str, tools: dict[str, Tool]) -> list[dict]:
    """Fallback for models that print tool calls as JSON text instead of native tool calls.

    Scans the whole reply for JSON objects/arrays (inside code fences, after leaked
    template tokens such as 'assistant' or <|python_start|>, repeated, etc.) and
    returns every one that names a known tool, de-duplicated.
    """
    s = _LEAKED.sub(" ", text)
    calls: list[dict] = []
    seen: set[str] = set()
    i = 0
    while i < len(s):
        if s[i] not in "{[":
            i += 1
            continue
        try:
            obj, end = _DECODER.raw_decode(s, i)
        except ValueError:
            i += 1
            continue
        items = obj if isinstance(obj, list) else [obj]
        for it in items:
            c = _as_call(it, tools)
            if c:
                key = json.dumps(c, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    calls.append(c)
        i = end
    return calls


_ROLE_PREFIX = re.compile(r"^\s*(?:assistant|ipython)\b\s*", re.I)


def _looks_like_json_call(text: str) -> bool | None:
    """True/False once decidable from the start of the reply, None while still ambiguous."""
    s = _ROLE_PREFIX.sub("", _LEAKED.sub("", text)).lstrip()
    if not s:
        return None
    if s[0] in "{[`<":
        return True
    if "assistant".startswith(s.lower()) or "ipython".startswith(s.lower()):
        return None  # could still be a leaked role word
    return False


TEXT_TOOLS_PROMPT = """
# How to call tools

To use a tool, reply with ONLY one JSON object and nothing else, in exactly this form:
{{"name": "<tool name>", "arguments": {{<argument name>: <value>, ...}}}}

Rules:
- One tool call per reply. No text before or after the JSON, no code fences.
- You will get the result in the next message, starting with "Tool result". Then continue with the next step.
- When the whole task is finished, answer in plain text without any JSON.

Available tools (arguments marked * are required):
{tools}
"""

# Signs that the server couldn't handle native tool calling for this model: Ollama's
# "does not support tools", or llama.cpp rejecting the model's output against its
# strict tool-call grammar ("...does not match the expected peg-native format").
_TOOL_FORMAT_ERRORS = (
    "does not support tools", "peg-native", "expected peg", "does not match the expected",
    "failed to parse tool", "error parsing tool", "tool call parse", "invalid tool call",
    "enable-auto-tool-choice", "tool choice requires", "tool-call-parser",   # vLLM without tool calling
)

# the prompt didn't fit the server's fixed context (vLLM, OpenAI-compatible servers)
_TOO_LONG = ("maximum context length", "maximum model length", "is longer than the maximum",
             "exceeds the maximum", "context length exceeded", "too many tokens")


def is_tool_format_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(s in msg for s in _TOOL_FORMAT_ERRORS)


def resolve_ctx(client: OllamaClient, model: str) -> tuple[int, str]:
    """Context size for a model when the user gave none to llmcmd:
    the model's own num_ctx (Modelfile PARAMETER), else OLLAMA_CONTEXT_LENGTH, else 16384."""
    try:
        n = client.model_ctx(model)
    except Exception:
        n = None
    if n:
        return n, ("the server's max-model-len" if client.backend != "ollama" else "the model's num_ctx")
    env = os.environ.get("OLLAMA_CONTEXT_LENGTH", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env), "OLLAMA_CONTEXT_LENGTH"
    return DEFAULT_CTX, "llmcmd's default"


# plan steps that wait for the user rather than for work: closed by the user's next reply
_CONFIRM_STEP = re.compile(
    r"\b(confirm\w*|approv\w*|sign[- ]?off|(?:ask|check with|wait for|get)\b.{0,20}\b(?:user|feedback|ok|okay|go[- ]ahead)"
    r"|user\b.{0,20}\b(?:review|feedback|ok|okay|accept\w*)|review by the user|feedback from the user)", re.I)


def _norm_path(p) -> str:
    if not isinstance(p, str) or not p.strip():
        return ""
    p = p.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/") or "."


def _percent(v) -> int | None:
    try:
        return max(0, min(100, int(round(float(v)))))
    except (TypeError, ValueError):
        return None


def parse_ctx(text: str) -> int | None:
    """'262144', '256k', '256K' or '128 k' -> tokens (k = 1024). None if it isn't a size."""
    t = text.strip().lower().replace(" ", "")
    try:
        n = int(float(t[:-1]) * 1024) if t.endswith("k") else int(t)
    except ValueError:
        return None
    return n if n >= 2048 else None


def _norm_title(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def _merge_plan(old: list[dict], new: list[dict]) -> tuple[list[dict], list[str]]:
    """Apply a model's task list to the current, unfinished plan without losing steps.

    Steps are matched by title (small rewordings are fine). A finished step stays finished and
    keeps its place even when the model leaves it out (as models tend to after a restart).
    Unfinished steps that were left out are kept too, and returned so the model can be told.
    New steps go in after the step that comes before them in the model's list."""
    import difflib
    result = [dict(t) for t in old]
    matched: set[int] = set()
    pos = -1                                  # where the model's list currently is in `result`
    for t in new:
        n = _norm_title(t["title"])
        free = {i: _norm_title(r["title"]) for i, r in enumerate(result) if i not in matched}
        i = next((k for k, v in free.items() if v == n), None)
        if i is None:
            close = difflib.get_close_matches(n, list(free.values()), n=1, cutoff=0.85)
            i = next((k for k, v in free.items() if close and v == close[0]), None)
        if i is None:                         # a new step
            result.insert(pos + 1, dict(t))
            matched = {k + 1 if k > pos else k for k in matched}
            pos += 1
            matched.add(pos)
            continue
        matched.add(i)
        if result[i]["status"] != "done":     # a finished step is never un-finished
            result[i]["status"] = t["status"]
            if "progress" in t:
                result[i]["progress"] = t["progress"]
        pos = max(pos, i)
    kept = [r["title"] for i, r in enumerate(result) if i not in matched and r["status"] != "done"]
    return result, kept


def _wire(m: dict) -> dict:
    """A message as sent to Ollama: without llmcmd's own bookkeeping keys."""
    return {k: v for k, v in m.items() if not k.startswith("_")} if any(k.startswith("_") for k in m) else m


class Cancelled(KeyboardInterrupt):
    """Raised inside the streaming callback when the user interrupts."""


DEFAULT_CTX = 16384
# project instructions, like CLAUDE.md for Claude Code: the first of these in the project root
INSTRUCTION_FILES = ("LLMCMD.md", "AGENTS.md", "CLAUDE.md")
MAX_INSTRUCTIONS = 12000          # characters; longer files are cut, with a note to the model

# how hard the model thinks before answering (Ollama's `think`); None = the model's own default
THINK_LEVELS = ("off", "low", "medium", "high", "max")
MAX_CRASH_RECOVERIES = 3   # restarts of Ollama in a row (without a good reply between) before giving up
MIN_CRASH_CTX = 8192       # after a crash the context shrinks to 75%, but never below this
BOOKKEEPING_TOOLS = {"update_tasks", "step_progress"}
MCP_MARK = "\n\nMCP servers:"
DROPPED = "(dropped: no longer needed)"   # an unneeded result in a round that still has needed ones   # shown in the plan box, not as tool lines
DEFAULT_PLAN_MIN = 200   # requests this long (or with 3+ lines) get a plan saved to disk; 0 = off

PLAN_HINT = ("\n\n[llmcmd: this is a larger request. Before anything else, call update_tasks with a "
             "plan of 3-10 concrete steps, then keep it current as you work. The plan is saved to "
             "disk so the work can be resumed later.]")
PLAN_NUDGE = ("[llmcmd: you haven't made a plan yet. Call update_tasks now with the steps for this "
              "request (mark what's already done), then continue.]")

# what happens to older parts of the conversation when the context window fills up
CONTEXT_MODES = {
    "compact": "old tool outputs become short stubs, and old rounds are replaced by a progress note",
    "drop": "the oldest messages are deleted outright (no stubs, no progress note)",
    "step": "each plan step's tool calls and outputs are deleted as soon as the step is done "
            "(if one step alone fills the context, the oldest messages are deleted)",
}


class Agent:
    prompt_extra = ""                  # appended to the system prompt (voice mode's rules)

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, name: str) -> None:
        """Switch model, and work out the context size that goes with it."""
        self._model = name
        if self.fixed_ctx:
            self.num_ctx, self.ctx_source = self.fixed_ctx, "--ctx"
        elif name:
            self.num_ctx, self.ctx_source = resolve_ctx(self.client, name)
        if name and self.num_ctx:
            # a server with a context fixed at startup (vLLM) can't give more than that
            try:
                limit = self.client.ctx_limit(name)
            except Exception:
                limit = None
            if limit and self.num_ctx > limit:
                self.num_ctx, self.ctx_source = limit, f"the server's limit (asked for {self.num_ctx})"
        self.stats["ctx_max"] = self.num_ctx

    @property
    def options(self) -> dict | None:
        return {"num_ctx": self.num_ctx} if self.num_ctx else None

    def __init__(self, client: OllamaClient, model: str, ws: Workspace, perms: Permissions,
                 num_ctx: int | None = None, max_steps: int = 0, verbose: bool = False,
                 sink: "ui.Sink | None" = None, prompt_extra: str = "") -> None:
        self.client = client
        self.prompt_extra = prompt_extra
        self.fixed_ctx = num_ctx       # --ctx / LLMCMD_CTX / server ctx; None = follow the model
        self.num_ctx = num_ctx
        self.ctx_source = "--ctx" if num_ctx else ""
        self.ws = ws
        self.perms = perms
        self.tools = build_tools(ws)
        self.tasks: list[dict] = []   # the model's plan: [{"title", "status": pending|in_progress|done}]
        self.tools["update_tasks"] = Tool(
            "update_tasks",
            "Create or update your task list for the current request (shown to the user as progress). "
            "Always send the COMPLETE list, finished steps included (steps are never removed until the "
            "plan is finished). status is one of: pending, in_progress, done.",
            _obj({"tasks": {"type": "array", "description": "All tasks, in order",
                            "items": {"type": "object",
                                      "properties": {"title": {"type": "string"},
                                                     "status": {"type": "string",
                                                                "enum": ["pending", "in_progress", "done"]},
                                                     "progress": {"type": "integer",
                                                                  "description": "optional, for the in_progress "
                                                                                 "step: percent done (0-100)"}},
                                      "required": ["title", "status"]}}}, ["tasks"]),
            self._update_tasks, "read")
        self.tools["step_progress"] = Tool(
            "step_progress",
            "Report how far along the step that is in_progress is, as a percent estimate (0-100). "
            "Call it now and then during a long step, e.g. after each file of a batch.",
            _obj({"percent": {"type": "integer", "description": "0-100"},
                  "note": {"type": "string", "description": "optional, e.g. '3 of 12 files'"}}, ["percent"]),
            self._step_progress, "read")
        # running statistics for this session (shown in verbose mode)
        self.stats: dict = {"rounds": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0,
                            "tps": None, "prompt_tps": None, "last_secs": None, "first_token_secs": None,
                            "load_secs": None, "ctx_used": 0, "ctx_max": num_ctx}
        self.model = model             # also works out the context size (see the setter)
        self.max_steps = max_steps  # 0 = unlimited
        self.context_mode = "compact"
        self.plan_min = DEFAULT_PLAN_MIN
        self.think: str | None = None   # one of THINK_LEVELS, or None for the model's default
        self._think_fallback: dict[str, bool | None] = {}   # model -> what it accepts instead
        self.auto_recover = True       # restart Ollama and repeat the request when its runner crashes
        self.allow_start = True        # may start/restart `ollama serve` (off with --no-start)
        self.recover_delay = 2.0       # seconds to wait before restarting, times the attempt number
        self.plans = planfile.PlanStore(ws.state_dir())
        self.plan: dict | None = None   # the plan of the current request, as saved to disk  # when the context fills up: "compact" (stubs + progress note) or "drop"
        self.verbose = verbose
        self.sink = sink or ui.ConsoleSink()
        self.cancel = threading.Event()
        ws.cancel = self.cancel  # Esc also kills a running shell command
        self.mcp = None                # mcp.McpManager: the tools of MCP servers
        self._mcp_tokens = 0
        # Models that need "text tool mode": tools described in the prompt, calls parsed from
        # the reply, instead of the server's native tool calling. Filled automatically when
        # the server rejects native tool calls; `on_text_tools` lets the UI persist it.
        self.text_tool_models: set[str] = set()
        self.force_text_tools = False
        self.on_text_tools = None  # callable(model) or None
        self.reset()

    def reset(self) -> None:
        self.tasks = []
        try:
            listing = self.ws.list_dir(".")
        except Exception:
            listing = "(unavailable)"
        self._compacted = set()
        self._changed: dict[str, None] = {}   # files changed so far (ordered set)
        self._dropped_rounds = 0
        self._note: dict | None = None
        self._plan_note: dict | None = None
        self._request = ""
        self.plan = None
        self._turn_finished = False
        prompt = SYSTEM_PROMPT.format(
            root=self.ws.root if not self.ws.is_remote else f"{self.ws.root} (on remote host {self.ws.fs.label})",
            os=self.ws.fs.os_name(),
            today=date.today().isoformat(), listing=listing)
        self.instructions_file, text = self._load_instructions()
        if text:
            prompt += (f"\nProject instructions from {self.instructions_file}, written by the user. "
                       f"Follow them; they take precedence over the general rules above:\n"
                       f"<project_instructions>\n{text}\n</project_instructions>\n")
        prompt += self.prompt_extra
        self.messages: list[dict] = [{"role": "system", "content": prompt + self._mcp_prompt()}]

    # ------------------------------------------------------------------ MCP servers
    def attach_mcp(self, manager) -> None:
        """Use the tools of these MCP servers (mcp.McpManager) from now on."""
        self.mcp = manager
        manager.cancel = self.cancel        # Esc interrupts a running MCP call too
        self.sync_mcp()

    def sync_mcp(self) -> None:
        """Bring the tool list and the system prompt in line with the servers that run now."""
        for name in [n for n, t in self.tools.items() if t.mcp]:
            del self.tools[name]
        added = self.mcp.tools(set(self.tools)) if self.mcp else []
        for t in added:
            self.tools[t.name] = t
        self._mcp_tokens = int(sum(len(json.dumps(t.schema())) for t in added) / self.CHARS_PER_TOKEN)
        if self.messages:
            head = self.messages[0]["content"]
            cut = head.find(MCP_MARK)
            self.messages[0]["content"] = (head[:cut] if cut >= 0 else head) + self._mcp_prompt()

    def _mcp_prompt(self) -> str:
        if not self.mcp:
            return ""
        ready = [s for s in self.mcp.servers.values() if s.state == "ready" and s.tools]
        if not ready:
            return ""
        out = [MCP_MARK, "Tools named <server>__<tool> belong to these MCP servers (programs connected to "
                         "llmcmd); use them for what they are made for:"]
        for s in ready:
            line = f"- {s.name}: {len(s.tools)} tools"
            if s.instructions:
                line += "\n  " + ui.short(" ".join(s.instructions.split()), 600)
            out.append(line)
        return "\n".join(out) + "\n"

    def _load_instructions(self) -> tuple[str | None, str]:
        """The project's instruction file (LLMCMD.md, AGENTS.md or CLAUDE.md in the root), if any."""
        for name in INSTRUCTION_FILES:
            try:
                p = self.ws.root / name
                if not self.ws.fs.is_file(p):
                    continue
                text = self.ws.fs.read_bytes(p).decode("utf-8", "replace").strip()
            except Exception:
                continue
            if not text:
                continue
            if len(text) > MAX_INSTRUCTIONS:
                text = (text[:MAX_INSTRUCTIONS] + f"\n[… cut: {name} is {len(text)} characters; "
                        f"read the rest with read_file if needed]")
            self.instructions_lines = text.count("\n") + 1
            return name, text
        self.instructions_lines = 0
        return None, ""

    # ------------------------------------------------------------------ permission text
    def _describe(self, tool: Tool, args: dict) -> tuple[str, str]:
        if tool.mcp:
            server, name = tool.mcp
            detail = ui.short(json.dumps(args, ensure_ascii=False), 400)
            return f"mcp:{server}:{name}", f"  MCP {server}: {name} {detail}"
        if tool.kind == "exec":
            cmd = str(args.get("command", ""))
            return "run_command", f"  $ {cmd}  (cwd: {args.get('cwd', '.')})"
        if tool.name == "write_file":
            content = str(args.get("content", ""))
            preview = "\n".join("    " + l for l in content.splitlines()[:8])
            more = "\n    …" if content.count("\n") > 8 else ""
            return tool.name, f"  {'append to' if args.get('append') else 'write'} {args.get('path')} ({len(content)} chars)\n{preview}{more}"
        if tool.name == "edit_file":
            return tool.name, (f"  edit {args.get('path')}\n"
                               f"  - {ui.short(str(args.get('old_text', '')), 200)}\n"
                               f"  + {ui.short(str(args.get('new_text', '')), 200)}")
        detail = ", ".join(f"{k}={v!r}" for k, v in args.items())
        return tool.name, f"  {tool.name}({detail})"

    # ------------------------------------------------------------------ execute one call
    def _execute(self, name: str, args: dict) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'. Available: {', '.join(self.tools)}"

        arg_str = ", ".join(
            f"{k}=<{len(v)} chars>" if k in ("content", "old_text", "new_text") and isinstance(v, str)
            else f"{k}={ui.short(repr(v), 60)}"
            for k, v in args.items())
        if name in BOOKKEEPING_TOOLS:
            # bookkeeping, not work: the progress display replaces the usual tool lines
            try:
                return call_tool(tool, args)
            except ToolError as e:
                return f"Error: {e}"
        out = self.sink
        out.tool_call(name, arg_str)

        if tool.kind == "exec":
            # every program in the command needs approval, not just the first one
            _, summary = self._describe(tool, args)
            for prog, why in command_programs(str(args.get("command", ""))):
                text = summary + (f"\n  (asked every time: {why})" if why else "")
                ok, note = self.perms.check(f"run_command:{prog}", text, remember=not why)
                if not ok:
                    out.tool_fail("denied")
                    return note
        elif tool.kind != "read":
            key, summary = self._describe(tool, args)
            ok, note = self.perms.check(key, summary)
            if not ok:
                out.tool_fail("denied")
                return note
        try:
            result = call_tool(tool, args)
            if tool.kind == "write":
                for k in ("path", "destination"):
                    if args.get(k):
                        self._changed[str(args[k])] = None
                        if self.plan is not None and str(args[k]) not in self.plan["changed_files"]:
                            self.plan["changed_files"].append(str(args[k]))
                            self._save_plan()
            first = result.splitlines()[0] if result else ""
            n = result.count("\n")
            out.tool_ok(ui.short(first, 120) + (f"  (+{n} lines)" if n else ""),
                        ui.short(result, 2000) if self.verbose else None)
            return result
        except ToolError as e:
            out.tool_fail(str(e))
            return f"Error: {e}"
        except TypeError as e:
            out.tool_fail(f"bad arguments: {e}")
            return f"Error: bad arguments: {e}"
        except OSError as e:
            out.tool_fail(str(e))
            return f"Error: {e}"

    # ------------------------------------------------------------------ text tool mode
    @property
    def text_tools(self) -> bool:
        return self.force_text_tools or self.model in self.text_tool_models

    def _tools_as_text(self) -> str:
        lines = []
        for t in self.tools.values():
            props = t.parameters.get("properties", {})
            req = set(t.parameters.get("required", []))
            args = ", ".join(f"{k}{'*' if k in req else ''}: {v.get('type', 'string')}" for k, v in props.items())
            lines.append(f"- {t.name}({args}) - {t.description}")
        return "\n".join(lines)

    def _text_mode_messages(self) -> list[dict]:
        """The conversation re-written for a model without native tool calling: tool
        definitions go into the system prompt, the assistant's calls become JSON text,
        and tool results become user messages."""
        out: list[dict] = []
        for i, m in enumerate(self.messages):
            role = m["role"]
            if i == 0:
                out.append({"role": "system",
                            "content": m["content"] + TEXT_TOOLS_PROMPT.format(tools=self._tools_as_text())})
            elif role == "assistant" and m.get("tool_calls"):
                calls = "\n".join(
                    json.dumps({"name": tc["function"]["name"],
                                "arguments": _parse_args(tc["function"].get("arguments"))}, ensure_ascii=False)
                    for tc in m["tool_calls"])
                text = (m.get("content") or "").strip()
                out.append({"role": "assistant", "content": (text + "\n" if text else "") + calls})
            elif role == "tool":
                text = f"Tool result ({m.get('tool_name', 'tool')}):\n{m.get('content', '')}"
                if out and out[-1]["role"] == "user" and out[-1].get("_tool"):
                    out[-1]["content"] += "\n\n" + text      # several results of one round
                else:
                    out.append({"role": "user", "content": text, "_tool": True})
            else:
                out.append({"role": role, "content": m.get("content", "")})
        for m in out:
            m.pop("_tool", None)
        return out

    # ------------------------------------------------------------------ context management
    # Ollama silently drops the *oldest* tokens (including the system prompt and the
    # task) when a conversation outgrows num_ctx. To let long tasks run, we shrink old
    # tool outputs ourselves before that happens, keeping the task and recent work intact.
    CHARS_PER_TOKEN = 3.2
    KEEP_RECENT = 6  # newest messages that are never compacted

    def _msg_chars(self, m: dict) -> int:
        n = len(m.get("content") or "")
        if m.get("tool_calls"):
            n += len(json.dumps(m["tool_calls"]))
        return n

    def _tokens(self) -> int:
        schema = 2500 + self._mcp_tokens  # tool definitions + template overhead, roughly
        return schema + int(sum(self._msg_chars(m) for m in self.messages) / self.CHARS_PER_TOKEN)

    def _fit_context(self) -> None:
        if not self.num_ctx:
            return
        high, target = int(self.num_ctx * 0.80), int(self.num_ctx * 0.55)
        if self._tokens() <= high:
            return
        # first drop what isn't needed any more; only if that's not enough, shrink the rest
        before = self._tokens()
        dropped = self._prune_unneeded()
        if dropped:
            self.sink.notice(f"[context: dropped {dropped} unneeded item(s): old copies of files, repeated "
                             f"commands, failed calls, plan updates, ~{before} → ~{self._tokens()} of "
                             f"{self.num_ctx} tokens]", "dim")
            if self._tokens() <= high:
                return
        if self.context_mode in ("drop", "step"):
            self._drop_oldest(high, target)
            return
        before = self._tokens()
        old = self.messages[1:-self.KEEP_RECENT] if len(self.messages) > self.KEEP_RECENT + 1 else []
        shrunk = 0
        # 1) oldest first: replace old tool outputs and big written file contents with stubs
        for m in old:
            if self._tokens() <= target:
                break
            if id(m) in self._compacted:
                continue
            if m["role"] == "tool" and len(m.get("content") or "") > 400:
                first = (m["content"].splitlines() or [""])[0][:160]
                m["content"] = (f"[older output of {m.get('tool_name', 'tool')} removed to save context; "
                                f"call the tool again if you need it. It began: {first}]")
                self._compacted.add(id(m))
                shrunk += 1
            elif m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    args = (tc.get("function") or {}).get("arguments")
                    if isinstance(args, dict):
                        for k in ("content", "old_text", "new_text"):
                            if isinstance(args.get(k), str) and len(args[k]) > 400:
                                args[k] = f"[{len(args[k])} chars, removed to save context]"
                                shrunk += 1
                self._compacted.add(id(m))
        # 2) still too big (e.g. one huge recent file): cut the largest tool outputs in the middle
        guard = 0
        while self._tokens() > high and guard < 50:
            guard += 1
            tools = [m for m in self.messages if m["role"] == "tool"]
            if not tools:
                break
            big = max(tools, key=lambda m: len(m.get("content") or ""))
            c = big.get("content") or ""
            if len(c) < 2000:
                break
            excess = int((self._tokens() - target) * self.CHARS_PER_TOKEN)
            keep = max(1000, len(c) - excess)
            head, tail = c[: keep * 2 // 3], c[-(keep // 3):]
            omitted = len(c) - len(head) - len(tail)
            big["content"] = (f"{head}\n... [{omitted} chars omitted to fit the context window; "
                              f"use read_file with start_line/end_line to see this part] ...\n{tail}")
            shrunk += 1
        # 3) still too big (hundreds of rounds): drop the oldest whole rounds (assistant
        #    message + its tool results) and keep a progress note of what was changed
        dropped = 0
        while self._tokens() > high:
            last_ok = len(self.messages) - self.KEEP_RECENT
            idx = next((i for i in range(1, last_ok) if self.messages[i]["role"] == "assistant"), None)
            if idx is None:
                break
            j = idx + 1
            while j < len(self.messages) and self.messages[j]["role"] == "tool":
                j += 1
            del self.messages[idx:j]
            dropped += 1
        if dropped:
            self._dropped_rounds += dropped
            self._update_note()
            shrunk += dropped
        if shrunk:
            self.sink.notice(f"[context: shrank {shrunk} old item(s), ~{before} → ~{self._tokens()} of "
                             f"{self.num_ctx} tokens]", "dim")

    _DONT_KEEP = ("Error:", "Error ", "Skipped:", "Interrupted by user")
    _REPEATABLE = {"list_dir", "find_files", "search_text", "file_info", "run_command", "read_file"}

    def _prune_unneeded(self) -> int:
        """Drop what the model doesn't need any more, oldest rounds first, newest messages untouched:
        a file's contents once it was read again or changed, results of a call that was repeated with
        the same arguments, failed/interrupted calls, plan bookkeeping, and the contents of finished
        writes (the file is on disk). A round where nothing is left goes completely; otherwise only the
        unneeded results are replaced by one line. Returns how many items were dropped."""
        msgs = self.messages
        recent_start = max(1, len(msgs) - self.KEEP_RECENT)
        rounds, i = [], 1
        while i < len(msgs):                      # (index of the call message, its result indexes)
            m = msgs[i]
            if m["role"] == "assistant" and m.get("tool_calls"):
                j, res = i + 1, []
                while j < len(msgs) and msgs[j]["role"] == "tool" and len(res) < len(m["tool_calls"]):
                    res.append(j)
                    j += 1
                rounds.append((i, res))
                i = j
            else:
                i += 1
        later_sig: set = set()                    # calls made later (name + arguments)
        later_full_read: set = set()              # files read in full later
        later_changed: set = set()                # files written, edited, moved or deleted later
        gone: set = set()                         # message indexes to delete
        trimmed = 0
        for i, res in reversed(rounds):
            calls = msgs[i]["tool_calls"]
            old = i < recent_start and all(r < recent_start for r in res)
            unneeded = []
            for c, tc in enumerate(calls):
                fn = tc.get("function") or {}
                name, args = fn.get("name", ""), _parse_args(fn.get("arguments"))
                result = (msgs[res[c]].get("content") or "") if c < len(res) else ""
                sig = (name, json.dumps(args, sort_keys=True, default=str))
                path = _norm_path(args.get("path"))
                u = False
                if old:
                    u = (name in BOOKKEEPING_TOOLS
                         or result.startswith(self._DONT_KEEP)
                         or (name in self._REPEATABLE and sig in later_sig)
                         or (name == "read_file" and path and (path in later_full_read or path in later_changed)))
                    if not u and name in ("write_file", "edit_file"):   # the file is on disk: drop the text
                        for k in ("content", "old_text", "new_text"):
                            if isinstance(args.get(k), str) and len(args[k]) > 400 \
                                    and isinstance(fn.get("arguments"), dict):
                                fn["arguments"][k] = f"<{len(args[k])} chars, in the file now>"
                                trimmed += 1
                unneeded.append(u)
            for tc in calls:                      # this round counts as "later" for older rounds
                fn = tc.get("function") or {}
                name, args = fn.get("name", ""), _parse_args(fn.get("arguments"))
                later_sig.add((name, json.dumps(args, sort_keys=True, default=str)))
                path = _norm_path(args.get("path"))
                if name == "read_file" and path and not args.get("start_line") and not args.get("end_line"):
                    later_full_read.add(path)
                if name in ("write_file", "edit_file", "delete_path") and path:
                    later_changed.add(path)
                if name == "move_path":
                    later_changed.update(p for p in (_norm_path(args.get("source")),
                                                     _norm_path(args.get("destination"))) if p)
            if not any(unneeded):
                continue
            if all(unneeded) and len(res) == len(calls):
                gone.add(i)
                gone.update(res)
            else:
                for c, u in enumerate(unneeded):
                    if u and c < len(res) and msgs[res[c]].get("content") != DROPPED:
                        msgs[res[c]]["content"] = DROPPED
                        trimmed += 1
        if gone:
            self.messages = [m for k, m in enumerate(msgs) if k not in gone]
            if self.tasks:
                self._refresh_plan_note("Unneeded messages were dropped.")
        return trimmed + sum(1 for k in gone if msgs[k]["role"] == "tool")

    def _drop_oldest(self, high: int, target: int) -> None:
        """"drop" mode: delete the oldest messages outright, with no stubs or progress note.
        Kept: the system prompt, the current request, and the newest messages. A tool call
        and its results go together, so no result is left without its call."""
        before = self._tokens()
        current = next((m for m in reversed(self.messages) if m["role"] == "user"), None)
        recent = {id(m) for m in self.messages[-self.KEEP_RECENT:]}
        deleted = 0
        while self._tokens() > target:
            i = next((k for k in range(1, len(self.messages))
                      if self.messages[k] is not current and id(self.messages[k]) not in recent), None)
            if i is None:
                break
            j = i + 1
            if self.messages[i]["role"] == "assistant":
                while j < len(self.messages) and self.messages[j]["role"] == "tool" \
                        and id(self.messages[j]) not in recent:
                    j += 1
            del self.messages[i:j]
            deleted += j - i
        # never leave tool results at the front without the call they answer
        while len(self.messages) > 1 and self.messages[1]["role"] == "tool" and self.messages[1] is not current:
            del self.messages[1]
            deleted += 1
        # one huge recent output can still be too big: cut its middle so Ollama doesn't truncate the start
        cut = 0
        while self._tokens() > high and cut < 50:
            tools = [m for m in self.messages if m["role"] == "tool" and len(m.get("content") or "") >= 2000]
            if not tools:
                break
            big = max(tools, key=lambda m: len(m["content"]))
            c = big["content"]
            keep = max(1000, len(c) - int((self._tokens() - target) * self.CHARS_PER_TOKEN))
            head, tail = c[: keep * 2 // 3], c[-(keep // 3):]
            big["content"] = (f"{head}\n... [{len(c) - len(head) - len(tail)} chars omitted to fit the context "
                              f"window; use read_file with start_line/end_line to see this part] ...\n{tail}")
            cut += 1
        if deleted and self.tasks:
            self._refresh_plan_note("Older messages were deleted to fit the context window.")
        if deleted or cut:
            what = f"deleted {deleted} oldest message(s)" + (f", trimmed {cut} large output(s)" if cut else "")
            self.sink.notice(f"[context: {what}, ~{before} → ~{self._tokens()} of {self.num_ctx} tokens]", "dim")

    def _adopt_untagged(self, step: str) -> None:
        """Rounds of this request from before any step was running (looking around, making the
        plan, a reminder to make one) belong to the first step, and go when it's done."""
        req = getattr(self, "_request_msg", None)
        if req is None or req not in self.messages:
            return
        for m in self.messages[self.messages.index(req) + 1:]:
            if "_step" in m:
                continue
            if m["role"] == "tool" or (m["role"] == "assistant" and m.get("tool_calls")) \
                    or (m["role"] == "user" and m.get("content") == PLAN_NUDGE):
                m["_step"] = step

    def _refresh_plan_note(self, why: str) -> None:
        """The plan is current state, not old history: keep it in view after deleting messages."""
        text = (f"[llmcmd] {why} Your current plan: "
                + "; ".join(f"{planfile.MARKS[t['status']]} {t['title']}" for t in self.tasks)
                + ". Continue with the next unfinished step; don't redo finished ones.")
        if self._plan_note is None or self._plan_note not in self.messages:
            self._plan_note = {"role": "system", "content": text}
            self.messages.insert(1, self._plan_note)
        else:
            self._plan_note["content"] = text

    def _forget_finished_steps(self) -> None:
        """"step" mode: delete the tool rounds of plan steps that are done. Called at the start of a
        round, when every earlier round is complete, so a call and its results always go together.
        Plain text replies (the conversation with the user) are kept."""
        done = {t["title"] for t in self.tasks if t["status"] == "done"}
        if not done:
            return
        before = self._tokens()
        gone = [m for m in self.messages if m.get("_step") in done
                and not (m["role"] == "assistant" and not m.get("tool_calls"))]
        if not gone:
            return
        ids = {id(m) for m in gone}
        steps = list(dict.fromkeys(m["_step"] for m in gone))
        self.messages = [m for m in self.messages if id(m) not in ids]
        self._refresh_plan_note("Messages of finished steps were deleted.")
        names = ", ".join(f'"{ui.short(s, 40)}"' for s in steps[:3]) + (f" +{len(steps) - 3}" if len(steps) > 3 else "")
        self.sink.notice(f"[context: step {names} done, removed {len(gone)} message(s), "
                         f"~{before} → ~{self._tokens()} of {self.num_ctx} tokens]", "dim")

    def _update_note(self) -> None:
        files = list(self._changed)
        listing = ", ".join(files)
        if len(listing) > 3000:  # keep the note itself small; newest files matter most
            listing = f"{len(files) - 150} earlier files, then: " + ", ".join(files[-150:])
        text = (f"[llmcmd progress note] {self._dropped_rounds} earlier tool rounds were removed from this "
                f"conversation to fit the context window. Files changed so far ({len(files)}): "
                f"{listing or 'none'}. Continue the task from where you are; don't redo finished work.")
        if self.tasks:
            marks = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}
            text += " Your task list: " + "; ".join(f"{marks[t['status']]} {t['title']}" for t in self.tasks)
        if self._note is None or self._note not in self.messages:
            self._note = {"role": "system", "content": text}
            self.messages.insert(1, self._note)
        else:
            self._note["content"] = text

    # ------------------------------------------------------------------ task list
    _STATUS = {"done": "done", "completed": "done", "complete": "done", "finished": "done", "x": "done",
               "in_progress": "in_progress", "in progress": "in_progress", "active": "in_progress",
               "doing": "in_progress", "current": "in_progress", "started": "in_progress"}

    def _update_tasks(self, tasks) -> str:
        if isinstance(tasks, str):  # some models send the list as a JSON string
            try:
                tasks = json.loads(tasks)
            except ValueError:
                raise ToolError("tasks must be a list of {title, status} objects")
        if not isinstance(tasks, list):
            raise ToolError("tasks must be a list of {title, status} objects")
        clean = []
        for t in tasks:
            if isinstance(t, str):
                t = {"title": t}
            if not isinstance(t, dict) or not str(t.get("title", "")).strip():
                continue
            status = self._STATUS.get(str(t.get("status", "pending")).strip().lower(), "pending")
            item = {"title": str(t["title"]).strip(), "status": status}
            pct = _percent(t.get("progress"))
            if pct is not None and status == "in_progress":
                item["progress"] = pct
            clean.append(item)
        if not clean:
            raise ToolError("the task list is empty; send at least one {title, status}")
        kept: list[str] = []
        if self.tasks and not all(t["status"] == "done" for t in self.tasks):
            clean, kept = _merge_plan(self.tasks, clean)   # an unfinished plan never shrinks
        for t in clean:
            if t["status"] != "in_progress":
                t.pop("progress", None)        # progress belongs to the running step only
                t.pop("note", None)
        self.tasks = clean
        if self.plan is None:
            self._start_plan()                # before the UI hears about it, so it knows which plan this is
        self.sink.tasks_updated(list(clean))
        self._save_plan()
        done, total, current = self.task_progress()
        note = ""
        if kept:
            note = (" Steps you left out are kept in the plan until they're done: "
                    + "; ".join(kept[:10]) + (" …" if len(kept) > 10 else "")
                    + ". Always send the complete list, finished steps included; mark a step done "
                      "when it's finished or no longer needed.")
        return (f"Task list saved: {done} of {total} done."
                + (f" Current: {current}." if current else "") + note)

    def _step_progress(self, percent, note: str = "") -> str:
        pct = _percent(percent)
        if pct is None:
            raise ToolError("percent must be a number from 0 to 100")
        cur = next((t for t in self.tasks if t["status"] == "in_progress"), None)
        if cur is None:
            raise ToolError("no step is in progress; mark one in_progress with update_tasks first")
        cur["progress"] = pct
        if note:
            cur["note"] = str(note)[:60]
        self.sink.tasks_updated(list(self.tasks))
        self._save_plan()
        return f"Progress of '{cur['title']}': {pct}%."

    def set_ctx(self, n: int | None) -> None:
        """Change the context size now (None: follow the model again). The conversation is shrunk
        to fit before the next request if needed; Ollama reloads the model with the new size."""
        self.fixed_ctx = n
        self.model = self.model          # the setter works out num_ctx and its source again
        if n:
            self.ctx_source = "/ctx"

    def think_value(self) -> bool | str | None:
        """What to send as Ollama's `think` for the current model."""
        if self.think is None:
            return None
        if self.model in self._think_fallback:
            return self._think_fallback[self.model]
        return False if self.think == "off" else self.think

    def _think_rejected(self, err: Exception) -> bool:
        """The server refused the think setting: fall back to plain on/off, then to none.
        Returns True when the request should simply be sent again."""
        msg = str(err).lower()
        if "think" not in msg or not any(s in msg for s in ("not support", "invalid", "unsupported")):
            return False
        current = self.think_value()
        if isinstance(current, str):
            self._think_fallback[self.model] = True
            self.sink.notice(f"[{self.model} doesn't take the thinking level '{current}'; "
                             f"using thinking on/off instead]", "warn")
            return True
        if current is not None:
            self._think_fallback[self.model] = None
            self.sink.notice(f"[{self.model} can't think before answering; asking without it]", "warn")
            return True
        return False

    @property
    def server(self):
        """The module that starts and restarts this client's server."""
        return vllm_server if self.client.backend == "vllm" else ollama_server

    def _recover(self, err: Exception, attempt: int) -> None:
        """The server (or Ollama's model runner) crashed: restart it, load the model again, and
        let the caller repeat the request that failed."""
        label = self.client.label
        self.sink.notice(f"[{label} crashed: {ui.short(str(err), 160)}]\n"
                         f"[restarting {label} and repeating the last request, attempt {attempt} of "
                         f"{MAX_CRASH_RECOVERIES}]", "warn")
        time.sleep(min(self.recover_delay * attempt, 3 * self.recover_delay))   # let a dying process go
        # Crashes mid-task are nearly always memory: the model plus its context didn't fit. A smaller
        # context needs less; the conversation is shrunk to fit it before the request is repeated.
        # (a vLLM server reserves its memory at startup, so there a smaller context changes nothing)
        if self.client.backend == "ollama" and self.num_ctx and self.num_ctx > MIN_CRASH_CTX:
            old = self.num_ctx
            self.num_ctx = max(MIN_CRASH_CTX, int(old * 0.75) // 1024 * 1024)
            if self.fixed_ctx:
                self.fixed_ctx = self.num_ctx
            self.ctx_source = "reduced after a crash"
            self.stats["ctx_max"] = self.num_ctx
            self.sink.notice(f"[context reduced from {old} to {self.num_ctx} tokens for this session, "
                             f"so the model needs less memory]", "warn")
        try:
            self.server.restart(self.client, self.model, self.num_ctx,
                                  say=lambda s: self.sink.notice(s, "dim"), allow_start=self.allow_start)
        except OllamaError as e:
            self.sink.notice(f"Restart failed: {e}", "warn")   # the repeat will fail again and count

    def _too_long(self, err: Exception, tries: int) -> bool:
        """The server said the conversation is longer than its context. llmcmd's token count is an
        estimate (characters / 3.2), so it can come out low: aim 10% lower and let the caller
        shrink the conversation and ask again (a few times at most)."""
        msg = str(err).lower()
        if tries >= 4 or not self.num_ctx or not any(s in msg for s in _TOO_LONG):
            return False
        old = self.num_ctx
        self.num_ctx = max(2048, int(old * 0.9))
        self.stats["ctx_max"] = self.num_ctx
        self.ctx_source = "reduced: the server counted more tokens than llmcmd's estimate"
        self.sink.notice(f"[the conversation didn't fit the server's context; aiming for "
                         f"{self.num_ctx} instead of {old} tokens and asking again]", "warn")
        return True

    # ------------------------------------------------------------------ plan on disk
    def _start_plan(self) -> None:
        self.plan = {"id": os.urandom(6).hex(), "request": self._request, "model": self.model, "status": "in progress",
                     "started": time.strftime("%Y-%m-%d %H:%M:%S"), "tasks": [], "changed_files": []}

    def _save_plan(self, status: str | None = None) -> None:
        if self.plan is None:
            return
        self.plan["tasks"] = [dict(t) for t in self.tasks]
        self.plan["model"] = self.model
        if status:
            self.plan["status"] = status
        self.plans.save(self.plan)

    def saved_plan(self) -> dict | None:
        """The plan on disk, if any."""
        return self.plans.load()

    def resume(self) -> str:
        """Pick up the saved plan in this (new) session: restore it and ask the model to go on."""
        saved = self.plans.load()
        if not saved:
            return ""
        self.tasks = [dict(t) for t in saved["tasks"]]
        self.plan = dict(saved, changed_files=list(saved.get("changed_files") or []))
        self.sink.tasks_updated(list(self.tasks))     # the same plan as on disk: no separator
        return self.ask(planfile.resume_prompt(saved), _resuming=True)

    def _close_confirmations(self) -> list[str]:
        """The user replied after the model finished its turn. If all that's left of the plan is
        waiting for the user (confirm, approve, review, feedback …), the reply settles it, whatever it
        says: mark those steps done. Returns their titles."""
        finished, self._turn_finished = self._turn_finished, False
        open_steps = [t for t in self.tasks if t["status"] != "done"]
        if not finished or not open_steps or not all(_CONFIRM_STEP.search(t["title"]) for t in open_steps):
            return []
        for t in open_steps:
            t["status"] = "done"
            t.pop("progress", None)
            t.pop("note", None)
        self.sink.tasks_updated(list(self.tasks))
        self._save_plan("finished")
        return [t["title"] for t in open_steps]

    def task_progress(self) -> tuple[int, int, str | None]:
        """(done, total, title of the task in progress) for status displays."""
        done = sum(t["status"] == "done" for t in self.tasks)
        current = next((t["title"] for t in self.tasks if t["status"] == "in_progress"), None)
        return done, len(self.tasks), current

    # ------------------------------------------------------------------ statistics
    def _record_stats(self, ollama: dict, st: dict) -> None:
        s = self.stats
        now = time.monotonic()
        s["rounds"] += 1
        s["tokens_out"] += ollama.get("eval_count") or 0
        s["tokens_in"] += ollama.get("prompt_eval_count") or 0
        if ollama.get("eval_count") and ollama.get("eval_duration"):
            s["tps"] = ollama["eval_count"] / (ollama["eval_duration"] / 1e9)
        if ollama.get("prompt_eval_count") and ollama.get("prompt_eval_duration"):
            s["prompt_tps"] = ollama["prompt_eval_count"] / (ollama["prompt_eval_duration"] / 1e9)
        load = ollama.get("load_duration")
        s["load_secs"] = load / 1e9 if load else None
        s["last_secs"] = now - st.get("t0", now)
        s["first_token_secs"] = (st["first"] - st["t0"]) if "first" in st and "t0" in st else None
        s["ctx_used"] = self._tokens()
        s["ctx_max"] = self.num_ctx
        self.sink.stats_updated(dict(s))

    # ------------------------------------------------------------------ main loop
    def ask(self, text: str, _resuming: bool = False) -> str:
        out = self.sink
        self.cancel.clear()
        closed = [] if _resuming else self._close_confirmations()
        if self.tasks and all(t["status"] == "done" for t in self.tasks):
            self.tasks = []               # a finished plan doesn't carry over to the next request
            out.tasks_updated([])
            if self._plan_note in self.messages:
                self.messages.remove(self._plan_note)
        if not _resuming:
            self._request = text
            if not self.tasks:
                self.plan = None          # a new request starts a new plan file
        big = bool(self.plan_min) and not _resuming and (len(text) >= self.plan_min or text.count("\n") >= 2)
        if big and self.tasks:                # a new larger request gets a plan of its own
            self.tasks, self.plan = [], None
            out.tasks_updated([])
            if self._plan_note in self.messages:
                self.messages.remove(self._plan_note)
        note = ""
        if closed:
            note = ("\n\n[llmcmd: this reply answers the plan step "
                    + ", ".join(f'"{c}"' for c in closed) + ", which is now marked done.]")
        self._request_msg = {"role": "user", "content": text + note + (PLAN_HINT if big else "")}
        self.messages.append(self._request_msg)
        try:
            return self._loop(big)
        finally:
            if self.plan is not None:
                self._save_plan("finished" if planfile.is_finished({"tasks": self.tasks})
                                else "interrupted" if self.cancel.is_set() else "stopped")

    def _loop(self, want_plan: bool) -> str:
        out = self.sink
        final = ""
        nudged = False
        crashes = 0
        overflows = 0
        steps = itertools.count() if not self.max_steps else range(self.max_steps)
        for _ in steps:
            if self.context_mode == "step":
                self._forget_finished_steps()
            if self.mcp and self.mcp.changed:       # a server's tool list changed
                self.mcp.refresh()
                self.sync_mcp()
            self._fit_context()
            # Stream text out, but hold it back while it looks like the model is
            # writing a tool call as JSON text, so the raw JSON isn't shown.
            st = {"buf": "", "mode": None}  # mode: None (undecided), "print", "hold"

            def on_token(tok: str) -> None:
                if self.cancel.is_set():
                    raise Cancelled()
                if not st["buf"]:
                    out.thinking_stop()  # first token arrived
                    st["first"] = time.monotonic()
                st["buf"] += tok
                if st["mode"] is None:
                    looks = _looks_like_json_call(st["buf"])
                    if looks is None:
                        return
                    st["mode"] = "hold" if looks else "print"
                    if st["mode"] == "print":
                        out.reply_start(self.model)
                        out.reply_token(st["buf"].lstrip())
                    return
                if st["mode"] == "print":
                    out.reply_token(tok)

            out.thinking_start()
            st["t0"] = time.monotonic()
            try:
                if self.text_tools:
                    reply = self.client.chat(self.model, self._text_mode_messages(), tools=None,
                                             options=self.options, on_token=on_token,
                                             think=self.think_value())
                else:
                    reply = self.client.chat(self.model, [_wire(m) for m in self.messages],
                                             tools=[t.schema() for t in self.tools.values()],
                                             options=self.options, on_token=on_token,
                                             think=self.think_value())
            except OllamaError as e:
                if self._think_rejected(e):
                    if st["mode"] == "print":
                        out.reply_end()
                    continue                  # asked again with a think setting the model accepts
                if self._too_long(e, overflows):
                    if st["mode"] == "print":
                        out.reply_end()
                    overflows += 1
                    continue                  # shrunk below the server's limit; ask again
                if self.auto_recover and self.server.is_crash(e) and not self.cancel.is_set():
                    if st["mode"] == "print":
                        out.reply_end()
                    crashes += 1
                    if crashes > MAX_CRASH_RECOVERIES:
                        raise OllamaError(
                            f"{e}\n{self.client.label} crashed {MAX_CRASH_RECOVERIES + 1} times in a row, so llmcmd stopped. "
                            f"With a context of {self.num_ctx} tokens the model may be running out of memory: "
                            f"try a smaller --ctx, then /resume to continue the plan.") from None
                    self._recover(e, crashes)
                    continue                  # repeat the same request; the plan carries on from here
                if self.text_tools or not is_tool_format_error(e):
                    raise
                # The server couldn't do native tool calling with this model. Switch this
                # model to text tool mode and retry the same step.
                if st["mode"] == "print":
                    out.reply_end()
                self.text_tool_models.add(self.model)
                if self.on_text_tools:
                    self.on_text_tools(self.model)
                out.notice(f"[{self.model} can't use the server's native tool calling "
                           f"({ui.short(str(e), 110)}). Switching to text tool mode and retrying.]", "warn")
                continue
            except KeyboardInterrupt:
                if st["mode"] == "print":
                    out.reply_end()
                out.notice("[interrupted]", "warn")
                self.messages.append({"role": "assistant", "content": st["buf"] + " [interrupted by user]"})
                return final
            finally:
                out.thinking_stop()
            stats = reply.pop("_stats", {})
            crashes = 0                       # a good reply: the next crash starts counting again
            calls = reply.get("tool_calls") or []
            # Tool calls written as text: accepted when the reply starts like JSON, or
            # anywhere in the reply for models running in text tool mode.
            if not calls and reply.get("content") and (st["mode"] != "print" or self.text_tools):
                calls = _tool_calls_from_text(reply["content"], self.tools)
                if calls:
                    if self.verbose:
                        out.notice("[tool call parsed from text]", "dim")
                    reply = {"role": "assistant", "content": "", "tool_calls": calls}
                elif st["mode"] != "print" and st["buf"].strip():
                    out.reply_start(self.model)  # held text that wasn't a call
                    out.reply_token(st["buf"].strip())
                    st["mode"] = "print"
            if st["mode"] == "print":
                out.reply_end()

            self._record_stats(stats, st)
            if self.verbose and not getattr(out, "has_stats_panel", False) \
                    and stats.get("eval_count") and stats.get("eval_duration"):
                tps = stats["eval_count"] / (stats["eval_duration"] / 1e9)
                out.notice(f"[{stats['eval_count']} tokens, {tps:.1f} tok/s]", "dim")

            step = next((t["title"] for t in self.tasks if t["status"] == "in_progress"), None)
            if step and calls:
                reply["_step"] = step          # this round belongs to the step being worked on
                self._adopt_untagged(step)
            self.messages.append(reply)
            final = reply.get("content", "") or final
            if not calls:
                self._turn_finished = True    # the model ended its turn (e.g. asking for confirmation)
                return final
            # a larger request should start with a plan; remind the model once if it skipped it
            plan_now = any((tc.get("function") or {}).get("name") == "update_tasks" for tc in calls)
            remind = want_plan and not nudged and not self.tasks and not plan_now

            for tc in calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                args = _parse_args(fn.get("arguments"))
                if self.cancel.is_set():
                    result = "Skipped: interrupted by user."
                else:
                    try:
                        result = self._execute(name, args)
                    except KeyboardInterrupt:
                        result = "Interrupted by user."
                        out.notice("[interrupted]", "warn")
                self.messages.append({"role": "tool", "tool_name": name, "content": result,
                                      **({"_step": step} if step else {})})
                if name not in BOOKKEEPING_TOOLS:
                    self.stats["tool_calls"] += 1
            if remind and not self.tasks:
                self.messages.append({"role": "user", "content": PLAN_NUDGE})
                nudged = True
            self.stats["ctx_used"] = self._tokens()
            out.stats_updated(dict(self.stats))
            if self.cancel.is_set():
                out.notice("[interrupted]", "warn")
                return final

        out.notice(f"[stopped after --max-steps {self.max_steps} rounds; say 'continue' to keep going]", "warn")
        return final
