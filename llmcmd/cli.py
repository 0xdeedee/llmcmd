"""Command-line entry point: one-shot or interactive REPL."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import REPO_URL, __version__, ui
from .agent import Agent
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
  /clear              start a new conversation (context reset)
  /verbose            toggle showing full tool output and speed
  /exit               quit (or Ctrl-D)
Multi-line input: end a line with \\ to continue on the next line.
The conversation is kept only while llmcmd runs: quitting or /clear resets the model's context."""


def _setup_readline(root: Path) -> None:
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
        print(ui.red("Ollama has no models. Pull one first, e.g. `ollama pull qwen3`."))
        return None
    names = [m["name"] for m in models]
    last = current or _load_config().get("last_model")
    default = _match(last, names) if last else None
    default_idx = names.index(default) + 1 if default else 1
    w = max(len(n) for n in names)

    print(ui.bold(f"\nModels in Ollama ({client.host}):"))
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
        sys.exit(ui.red("Ollama has no models. Pull one first, e.g. `ollama pull qwen3`."))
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
    _setup_readline(agent.ws.root)
    print(ui.bold(f"\nllmcmd {__version__}") + ui.dim(f"  model={agent.model}  root={agent.ws.root}"))
    print(ui.dim("★ ") + ui.blue(REPO_URL.removeprefix("https://")) + ui.dim("  star it if you like it"))
    print(ui.dim("Chat away. /help for commands, Ctrl-C interrupts, Ctrl-D or /exit quits.\n"))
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
                print(ui.dim("Conversation cleared."))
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
                        print(ui.dim(f"Model set to {m}."))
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
                        print(ui.dim(f"Model set to {m}."))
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
            elif cmd == "/verbose":
                agent.verbose = not agent.verbose
                print(ui.dim(f"verbose={'on' if agent.verbose else 'off'}"))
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

in the chat:  /help commands · Esc interrupt · F2 select mode · Ctrl-D quit
note:         the conversation is not saved; each new run starts with an empty context
guide:        https://github.com/0xDEEDEE/llmcmd/blob/main/docs/USAGE.md
home:         https://github.com/0xDEEDEE/llmcmd  (a ⭐ helps others find it)""")
    p.add_argument("prompt", nargs="*", help="first message; the chat continues afterwards (use --once to exit)")
    p.add_argument("-m", "--model", default=os.environ.get("LLMCMD_MODEL"),
                   help="Ollama model; skips the startup model picker (env LLMCMD_MODEL)")
    p.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                   help="Ollama URL (env OLLAMA_HOST, default http://localhost:11434)")
    p.add_argument("-r", "--root", default=".", help="workspace root folder (default: current dir)")
    p.add_argument("-1", "--once", action="store_true", help="answer the prompt and exit instead of staying in chat")
    p.add_argument("--plain", action="store_true", help="plain scrolling chat instead of the full-screen framed UI")
    p.add_argument("--no-mouse", action="store_true",
                   help="start in select mode: the terminal keeps the mouse, so its own marking/copy works (F2 toggles)")
    p.add_argument("--text-tools", action="store_true",
                   help="describe tools in the prompt instead of using the server's native tool calling "
                        "(llmcmd switches to this by itself when a model needs it)")
    p.add_argument("-y", "--yes", action="store_true", help="auto-approve every action (no prompts)")
    p.add_argument("--ctx", type=int, default=int(os.environ.get("LLMCMD_CTX", "16384")),
                   help="context window passed to Ollama as num_ctx (default 16384)")
    p.add_argument("--max-steps", type=int, default=0, help="max tool rounds per request (default 0 = unlimited)")
    p.add_argument("--timeout", type=int, default=0, help="shell command timeout in seconds (default 0 = none; Esc stops it)")
    p.add_argument("-v", "--verbose", action="store_true", help="show full tool output and token speed")
    p.add_argument("--version", action="version", version=f"llmcmd {__version__}")
    args = p.parse_args(argv)

    root = Path(args.root).expanduser()
    if not root.is_dir():
        sys.exit(ui.red(f"Root folder does not exist: {root}"))

    client = OllamaClient(args.host)
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.once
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
    ws = Workspace(root, command_timeout=args.timeout)
    perms = Permissions(ws.root, auto_approve=args.yes)
    agent = Agent(client, model, ws, perms, num_ctx=args.ctx, max_steps=args.max_steps,
                  verbose=args.verbose)

    # models known to need text tool mode (remembered from earlier sessions)
    agent.text_tool_models = set(_load_config().get("text_tool_models", []))
    agent.force_text_tools = args.text_tools
    agent.on_text_tools = lambda m: _save_config(text_tool_models=sorted(agent.text_tool_models))

    first = " ".join(args.prompt).strip() or None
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
