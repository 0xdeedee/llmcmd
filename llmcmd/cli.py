"""Command-line entry point: one-shot or interactive REPL."""

from __future__ import annotations

import argparse
import atexit
import time
import json
import atexit
import os
import re
import shlex
import sys
from pathlib import Path

from . import REPO_URL, __version__, ui
from . import config as hostcfg
from . import mcp, voice
from .voice import ACTIONS as VOICE_ACTIONS
from .agent import CONTEXT_MODES, THINK_LEVELS, Agent, parse_ctx
from .ollama_client import OllamaClient, OllamaError
from .permissions import Permissions
from .tools import Workspace

HELP = """Commands:
  /help               show this help
  /model              pick a model from the list
  /model <name>       switch model directly
  /models             list models available in Ollama
  /tools              list tools the model can use
  /perms              show remembered permissions
  /reset-perms        forget all remembered permissions
  /tasks              show the model's task list and progress
  /plan               show the plan saved on disk (.llmcmd/plan.md)
  /resume             continue an unfinished plan from an earlier session
  /clear              start a new conversation (context reset)
  /verbose            toggle showing full tool output and speed
  /ctx [size]         context size, e.g. /ctx 256k (remembered); /ctx default follows the model
  /think [level]      how hard the model thinks: off, low, medium, high, max (remembered)
  /mcp [on|off|restart NAME]  MCP servers and their tools (configured in ~/.llmcmd/mcp.json)
  /context [mode]     what to do with old context: compact (default), drop, or step
                      (delete each plan step's messages when it's done)
  /exit               quit (or Ctrl-D)
Multi-line input: end a line with \\ to continue on the next line.
The conversation is kept only while llmcmd runs: quitting or /clear resets the model's context."""


def _setup_readline() -> None:
    try:
        import readline
    except ImportError:
        return
    hist = Path.home() / ".llmcmd_history"
    try:
        readline.read_history_file(hist)
    except OSError:
        pass
    readline.set_history_length(2000)
    import atexit
    atexit.register(lambda: _save_hist(readline, hist))


def _save_hist(readline, hist: Path) -> None:
    try:
        readline.write_history_file(hist)
    except OSError:
        pass


def _read_input() -> str:
    lines = []
    prompt = ui.bold(ui.blue("$> "))
    while True:
        line = input(prompt if not lines else ui.dim(" … "))
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        return "\n".join(lines)


CONFIG_FILE = Path.home() / ".llmcmd" / "config.json"


def _load_config() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save_config(**updates) -> None:
    cfg = _load_config()
    cfg.update(updates)
    try:
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2) + "\n")
    except OSError:
        pass


def _match(want: str, available: list[str]) -> str | None:
    for a in available:
        if want == a or want == a.removesuffix(":latest"):
            return a
    prefix = [a for a in available if a.startswith(want)]
    return prefix[0] if len(prefix) == 1 else None


def _fmt_size(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n else ""


def choose_model(client: OllamaClient, current: str | None = None) -> str | None:
    """Show installed models as a numbered list and let the user pick one.

    Returns the chosen name, or None if the user cancels (Ctrl-D / Ctrl-C).
    """
    models = client.model_details()
    if not models:
        print(ui.red(client.no_models_hint))
        return None
    names = [m["name"] for m in models]
    last = current or _load_config().get("last_model")
    default = _match(last, names) if last else None
    default_idx = names.index(default) + 1 if default else 1
    w = max(len(n) for n in names)

    print(ui.bold(f"\nModels in {client.label} ({client.host}):"))
    for i, m in enumerate(models, 1):
        mark = ui.green("*") if i == default_idx else " "
        info = ui.dim(f"{m['params']:>8}  {m['quant']:<8} {_fmt_size(m['size']):>9}")
        tag = ui.dim("  (last used)" if m["name"] == default and not current else
                     "  (current)" if m["name"] == default else "")
        print(f" {mark} {i:>2}) {m['name']:<{w}}  {info}{tag}")
    while True:
        try:
            ans = input(ui.bold(f"Choose model [{default_idx}]: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not ans:
            choice = names[default_idx - 1]
        elif ans.isdigit() and 1 <= int(ans) <= len(names):
            choice = names[int(ans) - 1]
        else:
            choice = _match(ans, names)
            if not choice:
                print(ui.red(f"Enter a number 1-{len(names)} or a model name."))
                continue
        _save_config(last_model=choice)
        return choice


def pick_model(client: OllamaClient, requested: str | None, interactive: bool) -> str:
    try:
        available = client.list_models()
    except OllamaError as e:
        sys.exit(ui.red(str(e)))
    if not available:
        sys.exit(ui.red(client.no_models_hint))
    if requested:
        m = _match(requested, available)
        if not m:
            sys.exit(ui.red(f"Model '{requested}' not found. Available: {', '.join(available)}"))
        return m
    if interactive:
        m = choose_model(client)
        if not m:
            sys.exit(0)
        return m
    last = _load_config().get("last_model")
    return _match(last, available) if last and _match(last, available) else available[0]


def repl(agent: Agent, client: OllamaClient, first: str | None = None) -> None:
    _setup_readline()
    print(ui.bold(f"\nllmcmd {__version__}") + ui.dim(f"  model={agent.model}  root={agent.ws.display(80)}"))
    print(ui.dim("★ ") + ui.blue(REPO_URL.removeprefix("https://")) + ui.dim("  star it if you like it"))
    print(ui.dim("Chat away. /help for commands, Ctrl-C interrupts, Ctrl-D or /exit quits.\n"))
    if agent.instructions_file:
        print(ui.dim(f"Project instructions: {agent.instructions_file} ({agent.instructions_lines} lines)\n"))
    note = ui.plan_notice(agent.saved_plan())
    if note and not first:
        print(ui.warn(note) + "\n")
    while True:
        if first:
            text, first = first, None
            print(ui.bold(ui.blue("$> ")) + text)
        else:
            try:
                text = _read_input().strip()
            except EOFError:
                print()
                return
            except KeyboardInterrupt:
                print()
                continue
        if not text:
            continue
        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            arg = arg.strip()
            if cmd in ("/exit", "/quit", "/q"):
                return
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/clear":
                agent.reset()
                print(ui.dim("Conversation cleared." + (f" Project instructions reloaded from "
                                                        f"{agent.instructions_file}." if agent.instructions_file else "")))
            elif cmd == "/models":
                try:
                    for m in client.list_models():
                        print(("* " if m in (agent.model, agent.model + ":latest") else "  ") + m)
                except OllamaError as e:
                    print(ui.red(str(e)))
            elif cmd == "/model":
                if not arg:
                    try:
                        m = choose_model(client, current=agent.model)
                    except OllamaError as e:
                        print(ui.red(str(e)))
                        continue
                    if m:
                        agent.model = m
                        print(ui.dim(f"Model set to {m}, context {agent.num_ctx} ({agent.ctx_source})."))
                else:
                    try:
                        avail = client.list_models()
                    except OllamaError as e:
                        print(ui.red(str(e)))
                        continue
                    m = _match(arg, avail)
                    if m:
                        agent.model = m
                        _save_config(last_model=m)
                        print(ui.dim(f"Model set to {m}, context {agent.num_ctx} ({agent.ctx_source})."))
                    else:
                        print(ui.red(f"Not found. Available: {', '.join(avail)}"))
            elif cmd == "/tools":
                for t in agent.tools.values():
                    tag = {"read": "", "write": " [asks first time]", "exec": " [asks per program]"}[t.kind]
                    print(f"  {ui.cyan(t.name)}{ui.dim(tag)}  {t.description}")
            elif cmd == "/perms":
                ap = sorted(agent.perms.approved)
                print("\n".join("  " + a for a in ap) if ap else ui.dim("No remembered permissions."))
            elif cmd == "/reset-perms":
                agent.perms.reset()
                print(ui.dim("Permissions reset."))
            elif cmd == "/tasks":
                if agent.tasks:
                    print(ui.cyan(ui.task_summary(agent.tasks)))
                    print("\n".join("  " + l for l in ui.task_lines(agent.tasks)))
                else:
                    print(ui.dim("No task list yet. The model creates one for requests with several steps."))
            elif cmd == "/mcp":
                if arg.split()[:1] in (["on"], ["restart"]):
                    print(ui.dim(f"Starting MCP server {arg.split()[-1]} …"))
                print(mcp.command(agent.mcp, arg, agent.sync_mcp))
            elif cmd == "/ctx":
                if arg == "default":
                    agent.set_ctx(None)
                    _save_config(ctx=None)
                    print(ui.dim(f"context: {agent.num_ctx} tokens ({agent.ctx_source}), remembered"))
                elif arg and parse_ctx(arg):
                    agent.set_ctx(parse_ctx(arg))
                    _save_config(ctx=agent.num_ctx)
                    print(ui.dim(f"context: {agent.num_ctx} tokens ({ui._k(agent.num_ctx)}), remembered; "
                                 f"Ollama reloads the model with it on the next request"))
                elif arg:
                    print(ui.red(f"Not a size: {arg}. Examples: /ctx 256k, /ctx 65536, /ctx default"))
                else:
                    print(ui.dim(f"context: {agent.num_ctx} tokens ({ui._k(agent.num_ctx)}, {agent.ctx_source}). "
                                 f"Set with /ctx 256k, or /ctx default to follow the model"))
            elif cmd == "/think":
                if arg in THINK_LEVELS or arg == "default":
                    agent.think = None if arg == "default" else arg
                    _save_config(think=agent.think)
                    print(ui.dim(f"thinking: {agent.think or 'model default'} (remembered for next time)"))
                elif arg:
                    print(ui.red(f"Unknown level {arg}. Use: {', '.join(THINK_LEVELS)} or default"))
                else:
                    print(ui.dim(f"thinking: {agent.think or 'model default'}. "
                                 f"Set with /think {'|'.join(THINK_LEVELS)} or /think default"))
            elif cmd == "/context":
                if arg in CONTEXT_MODES:
                    agent.context_mode = arg
                    _save_config(context_mode=arg)
                    print(ui.dim(f"context mode: {arg}: {CONTEXT_MODES[arg]} (remembered for next time)"))
                elif arg:
                    print(ui.red(f"Unknown mode {arg}. Use: /context compact, /context drop or /context step"))
                else:
                    print(ui.dim(f"context mode: {agent.context_mode}: {CONTEXT_MODES[agent.context_mode]}\n"
                                 "Switch with /context compact, /context drop or /context step"))
            elif cmd == "/plan":
                print(ui.plan_view(agent.saved_plan(), agent.plans.md))
            elif cmd == "/resume":
                saved = agent.saved_plan()
                if not ui.plan_notice(saved):
                    print(ui.dim("Nothing to resume: there's no unfinished plan." if not saved
                                 else "The saved plan is already finished."))
                    continue
                try:
                    agent.resume()
                except OllamaError as e:
                    print(ui.red(f"\n{e}"))
                    if agent.messages and agent.messages[-1]["role"] == "user":
                        agent.messages.pop()
                except KeyboardInterrupt:
                    agent.cancel.set()
                    print(ui.warn("\n[interrupted]"))
            elif cmd == "/verbose":
                agent.verbose = not agent.verbose
                _save_config(verbose=agent.verbose)
                print(ui.dim(f"verbose={'on' if agent.verbose else 'off'} (remembered for next time)"))
            else:
                print(ui.red(f"Unknown command {cmd}. Type /help."))
            continue
        try:
            agent.ask(text)
        except OllamaError as e:
            print(ui.red(f"\n{e}"))
            # drop the failed user turn so the conversation stays valid
            if agent.messages and agent.messages[-1]["role"] == "user":
                agent.messages.pop()
        print()


def preload_model(client: OllamaClient, model: str, num_ctx: int | None) -> None:
    """Plain mode: load the chosen model before the first question (Ctrl-C skips)."""
    if not model or model in client.loaded_models():
        return
    t0 = time.monotonic()
    print(ui.dim(f"Loading {model} …"), end="", flush=True)
    try:
        client.load_model(model, num_ctx)
        print(ui.dim(f" ready ({time.monotonic() - t0:.1f}s)"))
    except KeyboardInterrupt:
        print(ui.dim(" skipped"))
    except OllamaError as e:
        print(ui.warn(f" could not preload: {e}"))


def _confirm_host(cfg, key_type: str, fp: str) -> bool:
    """Asked the first time llmcmd connects to a host (like ssh's own question)."""
    if not sys.stdin.isatty():
        return False
    print(ui.warn(f"\nFirst connection to {cfg.host} (port {cfg.port})."))
    print(f"  Its {key_type} key fingerprint is  {ui.bold(fp)}")
    print(ui.dim("  If you can, compare it with the one shown on that machine "
                 "(ssh-keygen -lf /etc/ssh/ssh_host_*_key.pub)."))
    try:
        ans = input(ui.warn("Trust this host and remember it? [y/N] ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return ans in ("y", "yes")


def _ask_password(cfg) -> str | None:
    if not sys.stdin.isatty():
        return None
    import getpass
    try:
        return getpass.getpass(f"Password for {cfg.label}: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _print_hosts(hosts) -> None:
    print(ui.bold(f"Hosts file: {hosts.path}") + ("" if hosts.path.exists() else ui.dim("  (does not exist; --init-config creates it)")))
    print(ui.bold("\nMachines to work on  (llmcmd --remote NAME)"))
    for h in hosts.hosts.values():
        how = "key" if h.key_file else ("password" if h.password is not None else "agent/default keys, else asks")
        print(f"  {ui.cyan(h.name):<24} {h.label}  root={h.root or '~'}  login: {how}")
    if not hosts.hosts:
        print(ui.dim("  none"))
    print(ui.bold("\nOllama servers  (llmcmd --server NAME)"))
    for s in hosts.servers.values():
        login = f"login as {s.username}" if s.username else "no login"
        print(f"  {ui.cyan(s.name):<24} {s.type:<7} {s.url}  {login}" + (f"  model={s.model}" if s.model else ""))
    if not hosts.servers:
        print(ui.dim("  none"))
    if hosts.defaults:
        print(ui.bold("\nDefaults: ") + ", ".join(f"{k}={v}" for k, v in hosts.defaults.items()))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="llmcmd",
        description="Terminal AI assistant backed by a local Ollama model, with file and shell tools.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  llmcmd                                  pick a model, then chat about the current folder
  llmcmd "explain how this project is structured"
  llmcmd -r ~/devel/myproject -m qwen3:32b
  llmcmd --once -y "list all TODOs by file" > todos.txt
  llmcmd --ctx 65536                      bigger context for large jobs
  llmcmd --remote buildbox                work on another machine over SSH
  llmcmd --server gpubox                  use the Ollama running on another machine
  llmcmd --voice "what changed today"     short spoken answer (Siri); --json for apps

in the chat:  /help commands · Esc interrupt · F2 select mode · Ctrl-D quit
note:         the conversation is not saved; each new run starts with an empty context
              (--voice keeps it for 15 minutes, for follow-up questions)
guide:        https://github.com/0xDEEDEE/llmcmd/blob/main/docs/USAGE.md
home:         https://github.com/0xDEEDEE/llmcmd  (a ⭐ helps others find it)""")
    p.add_argument("prompt", nargs="*", help="first message; the chat continues afterwards (use --once to exit)")
    p.add_argument("-m", "--model", default=os.environ.get("LLMCMD_MODEL"),
                   help="model; skips the startup model picker (env LLMCMD_MODEL). With --backend vllm "
                        "and no server running: the model vLLM is started with, e.g. Qwen/Qwen3-32B")
    p.add_argument("--host", default=None,
                   help="server URL (default: env OLLAMA_HOST or http://localhost:11434 for Ollama; "
                        "env VLLM_HOST or http://localhost:8000 for vLLM)")
    p.add_argument("--backend", choices=("ollama", "vllm"), default=None,
                   help="what runs the model: Ollama (default), or vLLM / any OpenAI-compatible server "
                        "(SGLang, llama-server, LM Studio …) (env LLMCMD_BACKEND)")
    p.add_argument("--api-key", default=None,
                   help="API key for a vLLM server started with --api-key (env VLLM_API_KEY)")
    p.add_argument("--vllm-args", default=None, metavar="ARGS",
                   help="extra arguments when llmcmd starts `vllm serve`, e.g. \"--tensor-parallel-size 2 "
                        "--gpu-memory-utilization 0.85\" (env LLMCMD_VLLM_ARGS). A --tool-call-parser "
                        "here replaces the one llmcmd picks for the model")
    p.add_argument("--stop-server", action="store_true",
                   help="stop the vLLM server that llmcmd started (it keeps running between sessions), then exit")
    p.add_argument("-r", "--root", default=None,
                   help="workspace root folder (default: current dir; with --remote: a folder on that host)")
    g = p.add_argument_group("remote hosts (see the hosts file, ~/.llmcmd/hosts.toml)")
    g.add_argument("--remote", metavar="NAME",
                   help="work on the machine [hosts.NAME] over SSH: files and commands run there")
    g.add_argument("--server", metavar="NAME",
                   help="use the server [servers.NAME] (Ollama or vLLM: type, ip, port, optional login/api_key)")
    g.add_argument("--config", metavar="FILE", help="hosts file to use instead of ~/.llmcmd/hosts.toml")
    g.add_argument("--init-config", action="store_true",
                   help="create a commented hosts file to fill in, then exit")
    g.add_argument("--list-hosts", action="store_true", help="list the entries in the hosts file, then exit")
    p.add_argument("-1", "--once", action="store_true", help="answer the prompt and exit instead of staying in chat")
    p.add_argument("--plain", action="store_true", help="plain scrolling chat instead of the full-screen framed UI")
    p.add_argument("--no-mouse", action="store_true",
                   help="start in select mode: the terminal keeps the mouse, so its own marking/copy works (F2 toggles)")
    p.add_argument("--text-tools", action="store_true",
                   help="describe tools in the prompt instead of using the server's native tool calling "
                        "(llmcmd switches to this by itself when a model needs it)")
    p.add_argument("-y", "--yes", action="store_true", help="auto-approve every action (no prompts)")
    p.add_argument("--ctx", type=int, default=None,
                   help="context window: passed to Ollama as num_ctx (env LLMCMD_CTX). Default: the "
                        "model's own num_ctx from its Modelfile, else OLLAMA_CONTEXT_LENGTH, else 16384. "
                        "With vLLM: at most the server's max-model-len (and the --max-model-len "
                        "llmcmd starts vLLM with)")
    p.add_argument("--max-steps", type=int, default=0, help="max tool rounds per request (default 0 = unlimited)")
    p.add_argument("--timeout", type=int, default=0, help="shell command timeout in seconds (default 0 = none; Esc stops it)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="statistics box and full tool output (on by default; /verbose switches and remembers it)")
    p.add_argument("--no-verbose", action="store_true", help="turn verbose mode off for this run")
    p.add_argument("--think", choices=THINK_LEVELS, default=None,
                   help="how hard the model thinks before answering (Ollama's think): off, low, medium, "
                        "high, max. Default: the model's own (env LLMCMD_THINK; /think switches and "
                        "remembers it)")
    p.add_argument("--no-recover", action="store_true",
                   help="when Ollama or its model runner crashes mid-task, stop instead of restarting it, "
                        "loading the model again and repeating the request")
    p.add_argument("--plan-min", type=int, default=None, metavar="CHARS",
                   help="requests at least this long (or with 3+ lines) start with a plan that is saved to "
                        ".llmcmd/plan.md and kept up to date; 0 turns this off (env LLMCMD_PLAN_MIN, default 200)")
    p.add_argument("--context-mode", choices=sorted(CONTEXT_MODES), default=None,
                   help="what happens to old context: 'compact' shrinks old outputs and keeps a progress "
                        "note when the window fills up (default); 'drop' deletes the oldest messages; "
                        "'step' deletes each plan step's tool calls and outputs as soon as the step is done "
                        "(env LLMCMD_CONTEXT_MODE; /context switches and remembers it)")
    p.add_argument("--mcp-config", action="append", default=[], metavar="FILE",
                   help="MCP servers from this file too (mcpServers JSON, like Claude Desktop's); "
                        "\"claude-desktop\" and \"cursor\" name theirs. ~/.llmcmd/mcp.json is always read. "
                        "Repeatable")
    p.add_argument("--no-mcp", action="store_true", help="don't start any MCP servers")
    p.add_argument("--no-start", action="store_true",
                   help="don't start Ollama / vLLM automatically when it isn't running")
    v = p.add_argument_group("voice (Siri; see mac/ for the Siri app)")
    v.add_argument("--voice", action="store_true",
                   help="answer once, as a short plain-text answer for reading aloud. Nothing else is "
                        "printed; a recent conversation in this folder is continued")
    v.add_argument("--json", action="store_true",
                   help="with --voice / --plan-status: print one JSON object (answer, spoken text, plan, "
                        "changed files) for an app")
    v.add_argument("--voice-actions", choices=VOICE_ACTIONS, default=None,
                   help="what a voice request may do besides reading: none (default), saved (only what "
                        "you approved in llmcmd before), all (everything, like -y) (env LLMCMD_VOICE_ACTIONS)")
    v.add_argument("--new", action="store_true", help="with --voice: start a new conversation")
    v.add_argument("--resume", action="store_true",
                   help="with --voice or --once: continue this folder's unfinished plan, then exit")
    v.add_argument("--plan-status", action="store_true",
                   help="say where this folder's plan stands (no model needed), then exit")
    p.add_argument("--version", action="version", version=f"llmcmd {__version__}")
    args = p.parse_args(argv)
    if not (args.voice or args.plan_status):
        _run(args)
        return
    # Voice and plan status: stdout carries only the answer; everything else goes to stderr,
    # and errors come back in the same form as answers.
    out, sys.stdout = sys.stdout, sys.stderr
    try:
        _run(args, out)
    except SystemExit as e:
        if e.code in (None, 0):
            raise
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e.code)).strip()
        if args.json:
            out.write(json.dumps({"ok": False, "error": msg, "answer": "", "spoken":
                                  "llmcmd couldn't answer: " + voice.speakable(msg, 200)}) + "\n")
        else:
            out.write("llmcmd couldn't answer: " + voice.speakable(msg, 200) + "\n")
        out.flush()
        raise SystemExit(1) from None
    finally:
        sys.stdout = out


def start_mcp(agent: Agent, args, ws) -> None:
    """Start the configured MCP servers and give their tools to the agent."""
    if args.no_mcp:
        return
    configs, problems = mcp.load_config(args.mcp_config)
    for p in problems:
        print(ui.warn(f"MCP config: {p}"))
    if not configs:
        return
    manager = mcp.McpManager(configs, root=None if ws.is_remote else str(ws.root))
    starting = [s.name for s in manager.servers.values() if s.autostart]
    if starting:
        print(ui.dim(f"Starting MCP servers: {', '.join(starting)} …"))
    manager.start()
    atexit.register(manager.close)
    agent.attach_mcp(manager)
    for line in manager.status_lines():
        print(ui.dim("  MCP " + line) if ": ready" in line else ui.warn("  MCP " + line))
    n = sum(1 for t in agent.tools.values() if t.mcp)
    if n > 40:
        print(ui.warn(f"  {n} MCP tools take about {agent._mcp_tokens} tokens of context in every request, "
                      f"and many tools confuse smaller models. /mcp off NAME switches off what you don't need."))


def _run(args, out=None) -> None:

    # ---- hosts file: remote machines to work on, remote Ollama servers
    if args.init_config:
        try:
            path = hostcfg.init(args.config)
        except hostcfg.ConfigError as e:
            sys.exit(ui.red(str(e)))
        print(f"Created {path} (readable only by you).\n"
              f"Edit it, then run:  llmcmd --remote <name>   and/or   llmcmd --server <name>")
        return
    need_cfg = bool(args.remote or args.server or args.config or args.list_hosts)
    try:
        hosts = hostcfg.load(args.config, must_exist=need_cfg)
        for w in hosts.warnings:
            print(ui.warn("Note: " + w))
        if args.list_hosts:
            _print_hosts(hosts)
            return
        remote_name = args.remote or hosts.defaults.get("remote")
        server_name = args.server or (None if args.host else hosts.defaults.get("server"))
        remote_cfg = hosts.host(remote_name) if remote_name else None
        server_cfg = hosts.server(server_name) if server_name else None
    except hostcfg.ConfigError as e:
        sys.exit(ui.red(str(e)))

    if args.stop_server:
        from .vllm_server import stop_saved
        sys.exit(0 if stop_saved() else 1)

    # ---- where the model runs
    if args.backend and server_cfg and not args.server and server_cfg.type != args.backend:
        server_cfg = None                  # a [defaults] server of the other kind doesn't apply
    backend = args.backend or os.environ.get("LLMCMD_BACKEND", "").strip().lower() or None
    if backend not in (None, "ollama", "vllm"):
        sys.exit(ui.red(f"Unknown backend {backend!r} (LLMCMD_BACKEND). Use: ollama, vllm"))
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    if server_cfg and not args.host:
        if server_cfg.warning:
            print(ui.warn("Note: " + server_cfg.warning))
        backend = backend or server_cfg.type
        url, auth = server_cfg.url, server_cfg.auth
        api_key = args.api_key or server_cfg.api_key or api_key
        args.model = args.model or server_cfg.model
        args.ctx = args.ctx or server_cfg.ctx
    else:
        backend = backend or "ollama"
        url, auth = args.host, None
    if backend == "vllm":
        from .openai_client import OpenAIClient
        client = OpenAIClient(url or os.environ.get("VLLM_HOST", "http://localhost:8000"), auth=auth,
                              api_key=api_key)
    else:
        client = OllamaClient(url or os.environ.get("OLLAMA_HOST", "http://localhost:11434"), auth=auth)
    args.ctx = args.ctx or (int(os.environ["LLMCMD_CTX"]) if os.environ.get("LLMCMD_CTX", "").isdigit() else None)
    args.ctx = args.ctx or _load_config().get("ctx") or None      # remembered with /ctx

    # ---- start the local server if nothing is listening yet
    if args.plan_status:
        pass                               # reads a file; no model needed
    elif backend == "vllm":
        from .vllm_server import VllmServer
        vargs = args.vllm_args if args.vllm_args is not None else os.environ.get("LLMCMD_VLLM_ARGS", "")
        server = VllmServer(client, extra_args=shlex.split(vargs or ""), api_key=api_key,
                            say=lambda s: print(ui.dim(s)))
        try:
            server.ensure(args.model, args.ctx, allow_start=not args.no_start)
        except OllamaError as e:
            sys.exit(ui.red(str(e)))
        except KeyboardInterrupt:
            sys.exit(ui.warn("\nStopped starting vLLM."))
    elif not args.no_start:
        from .ollama_server import ensure_running
        try:
            ensure_running(client, say=lambda s: print(ui.dim(s)))
        except OllamaError as e:
            sys.exit(ui.red(str(e)))

    # ---- verbose: on by default, the last /verbose choice is remembered
    if args.verbose:
        verbose = True
    elif args.no_verbose:
        verbose = False
    else:
        verbose = bool(_load_config().get("verbose", True))
    context_mode = (args.context_mode or os.environ.get("LLMCMD_CONTEXT_MODE", "").strip().lower()
                    or _load_config().get("context_mode") or "compact")
    if context_mode not in CONTEXT_MODES:
        sys.exit(ui.red(f"Unknown context mode {context_mode!r}. Use: {', '.join(sorted(CONTEXT_MODES))}"))

    # ---- where the files are
    fs = None
    if remote_cfg:
        from . import remote as remote_mod
        print(ui.dim(f"Connecting to {remote_cfg.label} …"))
        try:
            fs = remote_mod.connect(remote_cfg, confirm_host=_confirm_host, ask_password=_ask_password)
            root = args.root or remote_cfg.root or fs.home
            if not fs.is_dir(fs.realpath(fs.path(root))):
                sys.exit(ui.red(f"Folder does not exist on {remote_cfg.label}: {root}"))
        except remote_mod.RemoteError as e:
            sys.exit(ui.red(str(e)))
        except OSError as e:
            sys.exit(ui.red(f"{remote_cfg.label}: {e}"))
        atexit.register(fs.close)
    else:
        root = Path(args.root or ".").expanduser()
        if not root.is_dir():
            sys.exit(ui.red(f"Root folder does not exist: {root}"))

    if args.plan_status:
        from .plan import PlanStore
        state = (Workspace(root, fs=fs) if fs else Workspace(root)).state_dir()
        plan = PlanStore(state).load()
        if args.json:
            out.write(json.dumps({"ok": True, "spoken": voice.plan_status_text(plan),
                                  "plan": voice.plan_summary(plan)}, ensure_ascii=False) + "\n")
        else:
            out.write(voice.plan_status_text(plan) + "\n")
        return

    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.once and not args.voice \
        and not args.resume
    use_tui = interactive and not args.plain
    if use_tui:
        try:
            from .tui import run_tui
        except ImportError:
            print(ui.warn("Textual is not installed, so using plain mode. "
                          "Run `pip install textual` (or `pip install -e .` again) for the framed UI."))
            use_tui = False

    if use_tui:
        # the TUI shows its own model picker; only validate an explicitly requested model here
        model = pick_model(client, args.model, False) if args.model else ""
    else:
        model = pick_model(client, args.model, interactive)
    ws = Workspace(root, command_timeout=args.timeout, fs=fs) if fs else Workspace(root, command_timeout=args.timeout)
    if args.voice:
        actions = "all" if args.yes else (args.voice_actions or
                                          os.environ.get("LLMCMD_VOICE_ACTIONS", "").strip().lower() or "none")
        if actions not in VOICE_ACTIONS:
            sys.exit(ui.red(f"Unknown --voice-actions {actions!r}. Use: {', '.join(VOICE_ACTIONS)}"))
        perms = Permissions(ws.state_dir(), auto_approve=actions == "all", asker=voice.deny_asker,
                            use_saved=actions == "saved")
    else:
        perms = Permissions(ws.state_dir(), auto_approve=args.yes)
    agent = Agent(client, model, ws, perms, num_ctx=args.ctx, max_steps=args.max_steps,
                  verbose=verbose, **({"sink": voice.VoiceSink(), "prompt_extra": voice.voice_prompt(actions)}
                                      if args.voice else {}))
    if args.voice and args.new:
        voice.forget_session(ws.state_dir())
    agent.context_mode = context_mode
    agent.allow_start = not args.no_start
    think = args.think or os.environ.get("LLMCMD_THINK", "").strip().lower() or _load_config().get("think")
    if think and think not in THINK_LEVELS:
        sys.exit(ui.red(f"Unknown think level {think!r}. Use: {', '.join(THINK_LEVELS)}"))
    agent.think = think or None
    agent.auto_recover = not args.no_recover
    start_mcp(agent, args, ws)
    if args.plan_min is not None:
        agent.plan_min = max(0, args.plan_min)
    elif os.environ.get("LLMCMD_PLAN_MIN", "").strip().isdigit():
        agent.plan_min = int(os.environ["LLMCMD_PLAN_MIN"])
    if interactive and not use_tui:
        print(ui.dim(f"Context: {agent.num_ctx} tokens ({agent.ctx_source})"))
        preload_model(client, model, agent.num_ctx)

    # models known to need text tool mode (remembered from earlier sessions)
    agent.text_tool_models = set(_load_config().get("text_tool_models", []))
    agent.force_text_tools = args.text_tools
    agent.on_text_tools = lambda m: _save_config(text_tool_models=sorted(agent.text_tool_models))

    first = " ".join(args.prompt).strip() or None
    if args.voice:
        if not first and not args.resume:
            sys.exit(ui.red("Nothing to answer: give the question, or --resume."))
        code = voice.run(agent, first, resume=args.resume, keep=not args.new, as_json=args.json, out=out)
        if code:
            raise SystemExit(code)
        return
    if args.resume:
        if not agent.saved_plan():
            sys.exit(ui.red("There is no plan to continue in this folder."))
        try:
            agent.resume()
        except OllamaError as e:
            sys.exit(ui.red(str(e)))
        print()
        return
    if use_tui:
        run_tui(agent, client, first, _load_config, _save_config, select_mode=args.no_mouse)
    elif interactive:
        repl(agent, client, first)
    elif first:
        try:
            agent.ask(first)
        except OllamaError as e:
            sys.exit(ui.red(str(e)))
        print()
    else:
        sys.exit(ui.red("No prompt given and stdin is not a terminal."))


if __name__ == "__main__":
    main()
