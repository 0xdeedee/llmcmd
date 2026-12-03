# Changelog

All notable changes to llmcmd are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added (MCP)
- **MCP servers** (KiCad and anything else with an MCP server): their tools become tools for the model, named `<server>__<tool>`. Servers come from `~/.llmcmd/mcp.json` and `--mcp-config FILE`, in the `mcpServers` format of Claude Desktop, Claude Code, Cursor and Cline (`--mcp-config claude-desktop` / `cursor` use those apps' files). Local (stdio) and remote (streamable HTTP) servers; `${VAR}` in values; per server `disabled`, `autostart`, `tools` / `excludeTools`, `timeout`, `startupTimeout`, `cwd`.
- Read-only tools (`readOnlyHint`) run without asking; the others ask like `write_file`, with their arguments shown ("always" is remembered per project). `trust` and `autoApprove` skip approval for a server or some of its tools. By voice, nothing that needs approval runs.
- `/mcp` lists the servers (ready, tool count, or why one failed, with its log's last lines); `/mcp on|off|restart NAME` for this session. `--no-mcp`. A warning when more than 40 MCP tools are on, since every tool costs context and confuses smaller models.
- Esc interrupts a running MCP call; a server's changed tool list is picked up before the next request; the server's own instructions go into the system prompt; logs in `~/.llmcmd/mcp-logs/`.

### Added (Siri and voice)
- **llmcmd for Siri** (`mac/`): a macOS menu bar app that gives Siri, Shortcuts and Spotlight the actions “Ask llmcmd” (about a named project; follow-ups continue the conversation), “llmcmd plan status”, “Continue the plan in llmcmd”, “Stop llmcmd” and “New llmcmd conversation”. Answers that take longer than Siri waits arrive as a notification. Settings: project folders (the names Siri understands, a default), llmcmd's path, what voice requests may do, extra options. Built and installed with `mac/build.sh`.
- **Voice mode** (`--voice`): answers once and prints only a short plain-text answer for reading aloud (the model is told so; Markdown and code are stripped; long answers are cut at a sentence). Changes and commands are refused, since nobody can approve them by voice; `--voice-actions saved` allows what was approved before, `all` everything. The folder's voice conversation is kept for 15 minutes for follow-ups (`--new` starts over). Errors come back as answers.
- `--json`: one JSON object with the answer, the spoken text, plan progress, changed files and errors.
- `--plan-status`: where the folder's plan stands, without a model. `--resume` continues the plan from the command line (with `--voice` or `--once`).

### Added (vLLM)
- **vLLM backend** (`--backend vllm`, `LLMCMD_BACKEND`, or `type = "vllm"` for a `[servers.…]` entry): llmcmd talks to vLLM's OpenAI-compatible API (`/v1/models`, streaming `/v1/chat/completions` with native tool calling). It also works with SGLang, llama-server, LM Studio and other OpenAI-compatible servers. API keys come from `--api-key`, `VLLM_API_KEY`, or `api_key` / `api_key_env` in the hosts file.
- **llmcmd starts vLLM itself** when nothing answers locally: `vllm serve <model>` with `--max-model-len` from `--ctx`, the tool-call and reasoning parsers that fit the model, and anything from `--vllm-args`. It waits up to 30 minutes, showing progress from `~/.llmcmd/vllm.log`, and shows the log's last lines if the start fails. The server keeps running after llmcmd exits, and the next llmcmd takes it over. `--stop-server` ends it. `LLMCMD_VLLM` points at a vLLM in its own venv.
- On vLLM, the context comes from the server's `max_model_len`, and `--ctx` / `/ctx` can't go above it, unless llmcmd runs the server: then a larger `/ctx`, or picking another model, restarts it. `/think` is sent as `enable_thinking` (and `reasoning_effort` for levels). Crash recovery restarts a vLLM that llmcmd runs.
- When a server says the conversation is longer than its context, llmcmd aims 10% lower, shrinks the conversation and asks again (up to 4 times), on any backend.

### Changed (copying)
- **Marking text no longer copies it automatically.** Releasing the mouse only shows "Marked N lines. Ctrl-C copies."; Ctrl-C (or `/copy`) puts it on the clipboard. Copy-on-select was confusing over SSH, where it filled the clipboard of the machine you sit at.

### Security
- **Every program in a shell command needs approval**, not just the first: `git status && rm -rf build` asks about `rm` even after `git` was approved (it was waved through before). Commands are split at `;`, `&&`, `||`, `|`, `&`. Inline code (`bash -c`, `python -c`, `curl … | sh`), `sudo`/`su`/`doas`/`eval` and command substitution are asked about every time and never remembered. Also fixes `make;` being stored with its semicolon.
- Commands are also split at line ends, and shell keywords are looked through: a second line, or `if … then rm x`, `for … do rm x`, no longer hides a program from the approval prompt. Process substitution (`<(…)`) and here-documents (`<<EOF`) are asked about every time.
- The README no longer claims shell commands are confined to the project folder; only the file tools are.

### Added
- **`/ctx` command**: set the context size from inside llmcmd (`/ctx 256k`, `/ctx 65536`, `/ctx default`). The model is reloaded with the new size right away, and the choice is remembered; `--ctx` and `LLMCMD_CTX` still take priority.
- **Thinking level** (`--think off|low|medium|high|max`, `LLMCMD_THINK`, `/think`, remembered): sent to Ollama as `think`. Models that refuse a level fall back to on/off, then to none. The level shows in the statistics box's title.
- **Project instructions**: `LLMCMD.md`, `AGENTS.md` or `CLAUDE.md` in the project root goes into the model's instructions (up to 12,000 characters); shown at startup, reloaded by `/clear`.
- **Ollama starts automatically**: when nothing answers on a local Ollama address, llmcmd runs `ollama serve` in the background, waits until it's ready, and logs its output to `~/.llmcmd/ollama.log`. If it fails, the error shows the log's last lines. It finds `ollama` on PATH or inside the Ollama app on macOS. A remote server is never started. `--no-start` turns this off.
- **The selected model is loaded right away**, with llmcmd's context size, at startup and after `/model`. The spinner shows `loading <model>` meanwhile, so the first question doesn't wait for it.
- `--no-verbose` turns verbose mode off for one run
- **Saved plans you can resume**: a request of 200+ characters (or 3+ lines) starts with a plan, and the model is reminded once if it skips it. The plan is saved to `.llmcmd/plan.md` (and `plan.json`), with the request, the steps' progress and the files changed, and is rewritten after every step. After a restart, llmcmd offers to continue an unfinished plan: `/resume` hands the model everything saved, and `/plan` shows it. `--plan-min` / `LLMCMD_PLAN_MIN` sets the size (`0` = off).
- **Plan box**: the last plan sits in a box on the right, under the statistics box, with the request, finished (`✓`), running (`▸`) and pending (`·`) steps. The box fills the full height of the chat area, has a progress bar at the bottom for the running step (the model reports a percent estimate with the new `step_progress` tool; until then a block slides along while it works), scrolls with the mouse wheel when the plan is longer, and follows the running step. It shows the saved plan at startup, makes room in the chat, hides on windows narrower than 90 columns, and `/planbox` toggles it (remembered).
- The statistics box counts tokens in binary thousands (`K` = 1024), so context sizes read as models list them: 131072 tokens is `128K` (it was `131.1k`).
- **Confirmation steps close on your reply**: when the model ends its turn and only "confirm / approve / review / feedback from the user" steps are left, the user's next message marks them done (green ✓) and finishes the plan, whatever the answer. The model is told which step the reply answered.
- Plans get a unique id, so two plans started within the same second are no longer taken for one.
- **Earlier plans stay in the plan box**: a new plan goes on top, and earlier ones stay below it, dimmed, under an `── earlier plan N/M ──` separator (up to 5).
- The UI now learns about a new plan only after the agent has registered it, so the first update of a plan, and `/resume`, no longer count as a different plan.
- **Unneeded context goes first**: before any shrinking, llmcmd drops old copies of files that were read again or changed, results of commands and searches that were repeated, failed calls, plan bookkeeping, and the text of finished writes. Unique results stay untouched; the compact, drop or step shrink only runs when that isn't enough.
- **Less memory for the context**: when llmcmd starts `ollama serve`, it sets `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (half the context memory) unless you set them yourself.
- **Smaller context after a crash**: each crash recovery lowers the context to 75% (never below 8K) for the rest of the session and shrinks the conversation to fit before repeating the request, so a job that ran out of memory keeps going.
- **Recovery from Ollama crashes**: when Ollama or its model runner dies mid-request (`HTTP 500 … /v1/completions": EOF`, "llama runner process has terminated", connection reset), llmcmd restarts it, loads the model again and repeats the request, so the plan carries on. It restarts the whole server if llmcmd started it, starts it if it's down, and otherwise unloads the model to end the crashed runner. It gives up after 3 restarts in a row, keeping the plan for `/resume`. `--no-recover` turns it off.
- `is_up()` no longer lets a "connection reset" from a dying server escape as an error.
- **Plans never shrink until finished**: task-list updates are merged into the current plan by step title (small rewordings match). Finished steps stay finished and stay in the plan when the model leaves them out, for example after `/resume`. Left-out unfinished steps are kept, and the model is told. A new larger request starts a fresh plan.
- **Step mode for the context** (`/context step`, `--context-mode step`): every tool round is tagged with the plan step that was running, and is deleted as soon as the model marks that step done. Answers to the user and the request stay, and a short note shows the current plan. A single step that fills the context falls back to drop mode.
- **Drop mode for a full context** (`/context drop`, `--context-mode drop` or `LLMCMD_CONTEXT_MODE=drop`): old messages are deleted outright instead of being replaced by stubs and a progress note. The system prompt, the current request and the newest steps stay, and tool calls are removed together with their results. `/context compact` switches back; the choice is remembered.

### Changed
- **Verbose mode is on by default**: statistics box and full tool output. `/verbose` switches it and the choice is remembered in `~/.llmcmd/config.json`.
- **The context size follows the model** when you don't set one: llmcmd uses the model's own `num_ctx` (a `PARAMETER num_ctx` in its Modelfile), then `OLLAMA_CONTEXT_LENGTH`, then 16384. `--ctx`, `LLMCMD_CTX` and a server's `ctx` still take priority. The value and where it came from are shown when you pick or switch models.

## [0.2.0] - 2026-10-05

### Added
- **Remote workspaces over SSH** (`--remote NAME`): every file and shell tool runs on another machine, with the same sandbox, permission prompts and output as locally. It needs only an SSH server with SFTP and a POSIX shell on the host. Install with `pip install 'llmcmd[ssh]'`.
  - Login by password, password from an environment variable, SSH key, or agent/default keys with a password prompt as last resort
  - Host keys are verified: first-time fingerprint question, remembered in `~/.llmcmd/known_hosts`, and a changed key is refused before any password is sent
  - Esc and `--timeout` kill the remote command's whole process group; dropped connections reconnect automatically
  - Plain-text searches run as one `grep` on the host; regex searches keep Python's regex semantics
- **Remote Ollama servers** (`--server NAME`): ip and port from the hosts file, with optional username/password (HTTP Basic, for servers behind a reverse proxy), `https`, and per-server `model` and `ctx`
- **Task progress on the bottom line**: for multi-step requests, the model keeps a plan with the new `update_tasks` tool. The frame's bottom line shows `task 3 of 7 completed · now: …`, the plan appears once in the chat, `/tasks` shows the full list, and plain mode prints the progress
- **Statistics box in verbose mode** (`-v` or `/verbose`): five lines in the top-right corner, updated after every reply: generation and prompt speed, context-window use, tokens in/out, rounds and tool calls, last reply time and time to first token
- **Hosts file** `~/.llmcmd/hosts.toml` with `[hosts.*]`, `[servers.*]` and `[defaults]`:
  - `--init-config` writes a commented template, and `--list-hosts` shows the entries without passwords
  - `--config FILE` reads another file
  - the file is kept at mode 600, and mistakes get clear error messages
  - `hosts.example.toml` ships as an example

### Changed
- The tools now go through a filesystem backend (`fs.py`), so local and remote workspaces share one implementation
- Permissions for remote workspaces are stored on the local machine in `~/.llmcmd/remotes/`

## [0.1.0] - 2026-09-29

First public release.

### Added
- **Agent loop** on Ollama's native tool calling, streaming replies as they're generated
- **Eleven tools:** list, read, find, search, file info, write, edit, make folder, move, delete and run shell commands, all confined to the project folder
- **Full-screen framed interface** (Textual):
  - scrolling chat with Markdown replies
  - an input box that grows as you type
  - a spinner with live status and elapsed time
  - pop-up model picker and permission dialogs
- **Plain scrolling mode** (`--plain`) and one-shot mode (`--once`) for scripts and pipes
- **First-use permissions**, remembered per project; shell commands are approved per program
- **Instant interrupt with Esc**, which cuts the Ollama request and kills a running shell command
- **No step, size or time limits**, with automatic context-window management for long jobs:
  - old outputs become stubs
  - huge outputs are trimmed
  - old rounds are replaced by a progress note
- **Recovery of tool calls that models write as JSON text**, for Llama-style models
- **Text tool mode**: an automatic fallback when the server can't do native tool calling for a model (Ollama's "does not support tools", or llama.cpp's "peg-native format" HTTP 500), remembered per model
- **Mouse selection** of any chat line, copied automatically on mouse release (uses `pbcopy` on macOS); Ctrl-C copies too
- **Select mode** (F2, `/select` or `--no-mouse`), which hands the mouse back to the terminal for native marking and Cmd-C
- **`/copy`** for the last reply and **`/copy all`** for the whole conversation
- **A step-by-step user guide** (`docs/USAGE.md`) and usage examples in `llmcmd --help`
- **Input history** that persists across sessions, and the last-used model preselected at startup

[0.2.0]: https://github.com/0xDEEDEE/llmcmd/releases/tag/v0.2.0
[0.1.0]: https://github.com/0xDEEDEE/llmcmd/releases/tag/v0.1.0
