<div align="center">

```
╻  ╻  ┏┳┓┏━╸┏┳┓╺┳┓
┃  ┃  ┃┃┃┃  ┃┃┃ ┃┃
┗━╸┗━╸╹ ╹┗━╸╹ ╹╺┻┛
```

**Your own AI coding agent in the terminal, running 100% locally on [Ollama](https://ollama.com).**

[![CI](https://github.com/0xDEEDEE/llmcmd/actions/workflows/ci.yml/badge.svg)](https://github.com/0xDEEDEE/llmcmd/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/llmcmd?color=7aa2f7)](https://pypi.org/project/llmcmd/)
[![Python](https://img.shields.io/pypi/pyversions/llmcmd?color=9d7cd8)](https://pypi.org/project/llmcmd/)
[![License: MIT](https://img.shields.io/badge/license-MIT-bb9af7)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/0xDEEDEE/llmcmd?style=flat&color=e0af68)](https://github.com/0xDEEDEE/llmcmd/stargazers)

<img src="https://raw.githubusercontent.com/0xDEEDEE/llmcmd/main/assets/demo.svg" alt="llmcmd writing and running a unit test in a C project" width="820">

</div>

llmcmd is the AI-plugin-for-VS-Code experience, without the editor and without the cloud. You chat with a model running on your own machine, and it works on your project for you. It explores the code, reads and searches files, writes and edits them, and runs your builds, tests and git commands, one tool after another, until the job is done.

- 🔒 **Fully local.** Your code, prompts and commands stay on machines you control. No API keys, no accounts, no telemetry.
- 🌐 **Works on remote hosts too.** Point it at another machine over SSH and the agent works there; or use an Ollama server elsewhere on your network. One small config file holds the addresses and logins.
- 🛠️ **Real agent, real tools.** Eleven built-in tools for files, search and shell, driven by Ollama's native tool calling.
- ♾️ **Built for big jobs.** There's no step limit, and automatic context management lets a model work through hundreds of files without losing track of the task.
- 🖥️ **A beautiful terminal UI.**
  - full-screen frame with Markdown replies and a live spinner
  - an input box that grows with your text
  - copyable text everywhere
  - a `--plain` mode for classic terminals and scripts
- 🛡️ **Safe by default.** The file tools are confined to the project folder, every program in a shell command needs your OK the first time, and Esc stops everything instantly, even a running shell command.
- 🪶 **Small.** About 3,000 lines of Python. Textual is the only required dependency; SSH support adds paramiko.

<p align="center">
  ⭐ <b>If llmcmd saves you time, <a href="https://github.com/0xDEEDEE/llmcmd">give it a star on GitHub</a></b>. It's the easiest way to help other local-LLM fans find it.
</p>

<p align="center">
  📖 <b>New here? Start with the <a href="docs/USAGE.md">step-by-step guide</a></b>. It goes from installing Ollama to your first session, with everyday workflows and tips.
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/0xDEEDEE/llmcmd/main/assets/permission.svg" alt="first-use permission dialog" width="680">
</p>

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [The interface](#the-interface)
- [Command-line options](#command-line-options)
- [Chat commands](#chat-commands)
- [What the model can do](#what-the-model-can-do)
- [Project instructions](#project-instructions)
- [Permissions and safety](#permissions-and-safety)
- [Big tasks and the context window](#big-tasks-and-the-context-window)
- [Choosing a model](#choosing-a-model)
- [Using vLLM](#using-vllm)
- [MCP servers (KiCad and others)](#mcp-servers-kicad-and-others)
- [Siri and voice](#siri-and-voice)
- [Remote hosts](#remote-hosts)
- [Running several instances](#running-several-instances)
- [Files llmcmd creates](#files-llmcmd-creates)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Extending llmcmd](#extending-llmcmd)
- [Support the project](#support-the-project)
- [Contributing](#contributing)
- [License](#license)

---

## Requirements

- **Python 3.10 or newer**
- **Ollama**, running locally or on another machine you can reach, with at least one model pulled
- **Textual**, which is installed automatically. It draws the full-screen interface. Without it, llmcmd falls back to a plain scrolling chat.
- **paramiko**, only if you want to work on remote machines over SSH. Install it with the `ssh` extra, shown below.

## Installation

With [pipx](https://pipx.pypa.io) (recommended for command-line tools):

```bash
pipx install llmcmd
```

Or with pip:

```bash
pip install llmcmd
```

To work on remote machines over SSH, add the `ssh` extra:

```bash
pipx install 'llmcmd[ssh]'     # or: pip install 'llmcmd[ssh]'
```

Or the latest version from GitHub:

```bash
pipx install git+https://github.com/0xDEEDEE/llmcmd.git
```

From a local checkout, for hacking on it:

```bash
git clone https://github.com/0xDEEDEE/llmcmd.git && cd llmcmd
pip install -e ".[dev]"        # editable install, plus test tools
```

Then make sure Ollama has a model:

```bash
ollama pull qwen3:32b   # or any other model that supports tool calling
```

You don't need to start Ollama yourself. If nothing answers on the local Ollama address, llmcmd runs `ollama serve` in the background and waits for it (its output goes to `~/.llmcmd/ollama.log`). The server keeps running after llmcmd exits, so other instances and the next start use it too. `--no-start` turns this off.

## Quick start

```bash
cd ~/devel/myproject           # the folder you want the model to work on
llmcmd                         # pick a model, then chat
```

At startup llmcmd shows the models installed in Ollama, with their size and quantization. Pick one with the arrow keys and Enter, by typing its number, or by typing part of its name. Press Enter to reuse the model from last time.

The model you pick is loaded into memory straight away, with llmcmd's context size, so your first question doesn't wait for it. The spinner shows `loading <model>` until it's ready. Verbose mode is on from the start: the statistics box sits in the top-right corner.

Then just ask for what you want:

```
$> give me a short description of every project in this folder
$> add a unit test for parse_header() in src/protocol.c and run the tests
$> rename all *.jpeg files under assets/ to *.jpg
$> the build fails, read the error and fix it
```

> [!IMPORTANT]
> **The conversation is not saved.** llmcmd keeps the chat context only while it's running. When you quit (Ctrl-D, `/exit` or closing the terminal) and start llmcmd again, the model starts from zero. It doesn't remember earlier questions, answers or what it did. `/clear` does the same reset inside a running session. Your **files** are of course kept, so the model can always read the results of earlier work again. Only your typed input history (↑/↓), the last model, your permission approvals and the **plan of a larger request** (see [Task progress](#the-interface)) carry over between runs.

For a guided walkthrough of your first session, how to write good requests, and ready-made workflows, see **[docs/USAGE.md](docs/USAGE.md)**.

More ways to start:

```bash
llmcmd "scan this folder"             # send a first message right away, then keep chatting
llmcmd -m qwen3:32b                   # skip the model list
llmcmd -r ~/devel/other-project       # work on another folder
llmcmd --remote buildbox              # work on another machine over SSH (see Remote hosts)
llmcmd --server gpubox                # use the Ollama on another machine
llmcmd --once "count lines per file"  # answer once and exit (good for scripts)
llmcmd --plain                        # plain scrolling chat, no frame
```

## The interface

llmcmd runs full-screen inside a rounded frame:

- **The top edge** shows the model and the project folder.
- **The chat area** scrolls with the conversation:
  - your messages start with `$>`
  - the model's actions show as `▸ tool(...)`, followed by `✓ result` or `✗ error`
  - replies start with `◆ model` and are rendered as Markdown
- **The spinner** above the input shows what's happening, with a seconds counter: *thinking*, *writing*, *running list_dir*, or *waiting for your answer*.
- **The input box** at the bottom starts with `$>`. It wraps long text and grows upward, up to 10 lines, so everything you type stays visible.
- **The bottom edge** shows the status and the main keys. During multi-step jobs it also shows progress through the model's plan, for example **`task 3 of 7 completed · now: Run make test`**.

**Task progress.** For a request with several steps, the model first writes a short plan (3–10 steps). The plan appears in the **plan box** on the right, under the statistics box:

```
╭────────────────────────── plan 2/8 ─╮
│ Split src/main.c into modules (led,…│
│ ✓ Read src/main.c and list its parts│
│ ✓ Create src/led.c and src/led.h    │
│ ▸ Create src/uart.c and src/uart.h  │
│ · Move the clock setup into src/clo…│
│ · Add unit tests for each module    │
│ · Update the Makefile               │
│ · Run make test and fix failures    │
│ · Update the README                 │
│                                     │
│ step 3/8 · 2 of 5 files             │
│ █████████████░░░░░░░░░░░░░░░░░  40% │
╰──────────────────── /planbox hides ─╯
```

It shows the request, finished steps (`✓`, green), the running step (`▸`, highlighted) and pending steps (`·`). The box's title counts the whole plan (`plan 2/8`). The bar along the bottom edge shows **the running step**: its number, the model's note (such as `2 of 5 files`) and how far along it is. The model reports that with the `step_progress` tool, as a percent estimate, during long steps. Until it does, a block slides along the bar while it works. The estimate is also written to `plan.md`. The box always uses the full height of the chat area, down to the input line, and adjusts when the input box grows. Plans longer than that get a scrollbar: scroll with the mouse wheel over the box, and whenever the next step starts, the box scrolls to keep it in view. The box keeps showing the last plan after the work is done, and at startup it shows the plan saved from the previous session. When a new plan starts, it goes on top. The earlier ones stay below it, dimmed, each under a separator such as `── earlier plan 4/4 ───`. The box keeps up to 5 of them, and the title and the bar always belong to the newest plan. The chat leaves room for it, and it hides itself when the window is narrower than 90 columns. `/planbox` hides or shows it (remembered). Without the box, the plan appears once in the chat instead, marked `▣ Plan`. As the model works, it marks each step in progress (`▸`) and done (`✓`), and the bottom line counts along. Type `/tasks` to see the whole list at any time. Plain mode prints the progress line whenever it changes. Small models sometimes skip the plan; then the bottom line simply shows no task count.

**Plans are saved to disk and can be resumed.** For a request of 200 characters or more, or one with three or more lines, llmcmd asks the model to start with a plan, and reminds it once if it skips it. The plan is written to `.llmcmd/plan.md` in the project folder, and rewritten after every step and every changed file:

```markdown
# llmcmd plan

- **Status:** in progress · 2 of 5 steps done
- **Started:** 2026-10-10 21:30:12 · **Updated:** 2026-10-10 21:42:57

## Request
Split src/main.c into modules, add a unit test for each, …

## Steps
- [x] Read src/main.c and list its parts
- [x] Create src/led.c and src/led.h
- [>] Create src/uart.c and src/uart.h
- [ ] Add tests
- [ ] Update the README

## Files changed (3)
- src/led.c
- …
```

If llmcmd is closed, interrupted or crashes before the plan is finished, the next start in that folder says **"Unfinished plan … Type /resume to continue it"**. `/resume` gives the model the original request, the plan and the list of changed files. It checks the step that was in progress and carries on from there. **A plan never shrinks until it's finished:** if the model sends only the remaining steps (as models often do after a restart), the finished ones stay in the plan, marked done, and a finished step can't be marked unfinished again. Unfinished steps the model leaves out are kept too, and the model is told. New steps it adds are inserted where it put them. Only a new larger request starts a fresh plan.

**Steps that wait for you.** Plans often end with a step such as "Ask the user to confirm the changes" or "Get user approval". When the model finishes its turn and only steps like that are left, your next message settles them, whatever you answer: they're marked done (a green `✓`) and the plan is finished. The model is told that your reply answered that step, so it doesn't ask again. Steps that still need work are never closed this way. `/plan` shows the saved plan. A new larger request replaces the file. Set the size limit with `--plan-min CHARS` or `LLMCMD_PLAN_MIN`; `0` turns automatic plans off. In drop mode (`/context drop`), the current plan is kept in view of the model when old messages are deleted.

**Statistics (verbose mode).** Verbose mode is on by default (`/verbose` switches it and remembers your choice; `--no-verbose` turns it off for one run). In verbose mode a small box appears in the top-right corner, titled with the model's name. It floats over the chat and updates after every reply:

```
╭──────────────────────── qwen3:32b ─╮
│ speed   38.6 tok/s  (read 512/s)   │   generation speed (prompt reading speed)
│ context ~3.6K / 32K  11%           │   how full the context window is (estimate)
│ tokens  in 13.5K · out 960         │   prompt tokens processed / generated, this session
│ rounds  4 · tools 4                │   model replies and tool calls, this session
│ last    6.2s · first token 0.8s    │   last reply's total time and time to first token
╰────────────────────────────────────╯
```

Token counts use binary thousands, as context sizes are usually given: `K` is 1024 tokens, so a 131072-token context shows as `128K`.

The context line helps you choose `--ctx`: when it often approaches 100%, llmcmd has to shrink older parts of the conversation, and a larger context gives better results. `/verbose` hides the box, and llmcmd remembers that for the next start.

Permission questions and the model picker open as pop-up dialogs.

### Keys

| Key | Action |
|---|---|
| **Enter** | Send the message |
| **`\` then Enter** | Start a new line in the input instead of sending |
| **↑ / ↓** | Move through wrapped lines. At the top or bottom line, step through previous inputs, including ones from earlier sessions. |
| **Esc** | Interrupt the model right away, even while Ollama is still loading the model. Also stops a running shell command. |
| **Mouse drag** | Mark text anywhere in the chat. Marking alone doesn't copy anything; press **Ctrl-C** to copy it, then paste with Cmd-V. |
| **Ctrl-C** | Copy the marked text and clear the highlight. With nothing marked, it works like Esc. |
| **F2** (Fn+F2 on Mac keyboards) or `/select` | **Select mode**: hands the mouse back to your terminal, so its own drag-marking and **Cmd-C** work as usual. Wheel, ↑/↓ and PgUp/PgDn scroll the chat. Press F2 again to return. |
| **PgUp / PgDn**, mouse wheel | Scroll the chat |
| **Ctrl-D** | Quit |

Copying goes through `pbcopy` on macOS, so it works in Terminal.app as well as iTerm2.

**Three ways to copy text:**
1. Drag inside llmcmd. The marked text is copied as soon as you release the mouse, and a "Copied N lines" message confirms it. Just paste with Cmd-V.
2. Press F2 for select mode, then mark with the mouse as usual and press Cmd-C. Start with `--no-mouse` to always begin in this mode.
3. `/copy` copies the last reply, and `/copy all` copies the whole conversation. No mouse needed.

### Plain mode

`--plain` gives you a classic scrolling chat without the frame. It's handy for terminals that don't handle full-screen apps well, or if you prefer normal terminal scrollback. It has the same features and commands, and a spinner while the model thinks. When input or output is piped (`llmcmd "…" > out.txt`), llmcmd answers the prompt once and exits, like `--once`.

## Command-line options

| Option | Env variable | Default | Meaning |
|---|---|---|---|
| `prompt …` | | — | First message to send. The chat continues afterwards. |
| `-m`, `--model NAME` | `LLMCMD_MODEL` | ask at startup | Ollama model to use. Setting it skips the model list. |
| `-r`, `--root DIR` | | current folder | Project folder the model works in |
| `--host URL` | `OLLAMA_HOST` / `VLLM_HOST` | `http://localhost:11434` (vLLM: `:8000`) | Where the server is running |
| `--backend NAME` | `LLMCMD_BACKEND` | `ollama` | `ollama`, or `vllm` for vLLM and other OpenAI-compatible servers. See [Using vLLM](#using-vllm). |
| `--api-key KEY` | `VLLM_API_KEY` | none | API key of a vLLM server started with `--api-key` |
| `--vllm-args ARGS` | `LLMCMD_VLLM_ARGS` | none | Extra arguments when llmcmd starts `vllm serve`, e.g. `"--tensor-parallel-size 2"` |
| `--stop-server` | | | Stop the vLLM server llmcmd started, then exit |
| `--voice` | | off | Answer once, printing only a short plain-text answer to read aloud. See [Siri and voice](#siri-and-voice). |
| `--json` | | off | With `--voice` / `--plan-status`: one JSON object for apps |
| `--voice-actions WHAT` | `LLMCMD_VOICE_ACTIONS` | `none` | What a voice request may do besides reading: `none`, `saved` (what you approved before), `all` |
| `--new` | | | With `--voice`: start a new conversation instead of continuing the recent one |
| `--resume` | | | With `--voice` or `--once`: continue the folder's unfinished plan, then exit |
| `--plan-status` | | | Say where the folder's plan stands (no model needed), then exit |
| `-1`, `--once` | | off | Answer the prompt and exit |
| `--remote NAME` | | none | Work on the machine `[hosts.NAME]` from the hosts file, over SSH |
| `--server NAME` | | none | Use the server `[servers.NAME]` (Ollama or vLLM) from the hosts file |
| `--config FILE` | | `~/.llmcmd/hosts.toml` | Hosts file to read |
| `--init-config` | | | Create a commented hosts file to fill in, then exit |
| `--list-hosts` | | | List the entries of the hosts file, then exit |
| `--plain` | | off | Plain scrolling chat instead of the framed UI |
| `--no-mouse` | | off | Start in select mode, so the terminal keeps the mouse (F2 toggles) |
| `-y`, `--yes` | | off | Approve every action without asking |
| `--text-tools` | | auto | Describe the tools in the prompt instead of using the server's native tool calling. llmcmd switches to this by itself when a model needs it. |
| `--ctx N` | `LLMCMD_CTX` | the model's | Context window size in tokens, sent to Ollama as `num_ctx`. Without it, llmcmd uses the size set with `/ctx` (remembered), then the model's own `num_ctx` (a `PARAMETER num_ctx` in its Modelfile), then `OLLAMA_CONTEXT_LENGTH`, then 16384 |
| `--max-steps N` | | `0` (unlimited) | Maximum tool rounds per request |
| `--timeout SEC` | | `0` (none) | Time limit for each shell command |
| `-v`, `--verbose` | | on | Show full tool output, plus a statistics box in the top-right corner (plain mode: tokens/s after each reply). On unless you switched it off with `/verbose`. |
| `--no-verbose` | | | Turn verbose mode off for this run |
| `--mcp-config FILE` | | `~/.llmcmd/mcp.json` | More MCP servers from this file (`mcpServers` JSON); `claude-desktop` and `cursor` name their config files. Repeatable |
| `--no-mcp` | | off | Don't start any MCP servers |
| `--no-start` | | off | Don't start `ollama serve` / `vllm serve` when nothing answers locally (or restart it after a crash) |
| `--no-recover` | | off | When Ollama's model runner crashes mid-task, stop instead of restarting Ollama and repeating the request |
| `--plan-min CHARS` | `LLMCMD_PLAN_MIN` | `200` | Requests at least this long (or with 3+ lines) start with a plan saved to `.llmcmd/plan.md`. `0` turns it off. |
| `--think LEVEL` | `LLMCMD_THINK` | model's default | How hard the model thinks before answering: `off`, `low`, `medium`, `high` or `max`, sent to Ollama as `think`. Models that don't take levels fall back to on/off, and models that can't think at all to none. |
| `--context-mode MODE` | `LLMCMD_CONTEXT_MODE` | `compact` | What happens to old context: `compact` (stubs and a progress note when it fills up), `drop` (oldest deleted outright), or `step` (each plan step's messages deleted when the step is done). See [Big tasks](#big-tasks-and-the-context-window). |
| `--version`, `-h` | | | Show the version or the help |

Examples:

```bash
llmcmd -r ~/devel/yoyo -m qwen3:32b --ctx 65536            # big project, big context
llmcmd --once -y "summarize what changed in git today" > today.txt
LLMCMD_MODEL=gpt-oss:20b llmcmd                            # default model via env
```

## Chat commands

Type these in the input box:

| Command | What it does |
|---|---|
| `/help` | Show commands and keys |
| `/model` | Open the model list and switch. The conversation continues with the new model. |
| `/model <name>` | Switch directly. A unique part of the name is enough (`/model qwen`). |
| `/models` | List installed models |
| `/tools` | List the tools the model can use |
| `/perms` | Show the permissions you've approved for this project |
| `/reset-perms` | Forget those approvals |
| `/clear` | Start a fresh conversation (the model forgets the current one) |
| `/copy` | Copy the last reply to the clipboard |
| `/copy all` | Copy the whole conversation |
| `/select` | Toggle select mode (same as F2) |
| `/tasks` | Show the model's task list for the current request (progress is also on the bottom line) |
| `/plan` | Show the plan saved in `.llmcmd/plan.md` |
| `/planbox` | Hide or show the plan box on the right. The choice is remembered. |
| `/resume` | Continue an unfinished plan from an earlier session |
| `/verbose` | Toggle verbose mode: full tool output and the statistics box. The choice is remembered. |
| `/ctx`, `/ctx 256k`, `/ctx default` | Show or set the context size (`256k` = 262144 tokens, or a plain number). The model is reloaded with it right away, and the size is remembered for next time. `/ctx default` follows the model's own `num_ctx` again. |
| `/think`, `/think high`, `/think default` | Show or set how hard the model thinks (`off`, `low`, `medium`, `high`, `max`). Remembered; shown in the statistics box's title. |
| `/mcp`, `/mcp on NAME`, `/mcp off NAME`, `/mcp restart NAME` | The MCP servers and their state; switch one on or off for this session. See [MCP servers](#mcp-servers-kicad-and-others). |
| `/context`, `/context compact`, `/context drop`, `/context step` | Show or switch what happens to old context. The choice is remembered. |
| `/exit` | Quit (same as Ctrl-D) |

## What the model can do

| Tool | Purpose | Asks permission? |
|---|---|---|
| `list_dir` | List a folder, optionally as a full recursive tree | no |
| `read_file` | Read a file with line numbers, whole or by line range | no |
| `find_files` | Find files and folders by pattern (`*.c`, `src/**/test_*`) | no |
| `search_text` | Search file contents, like grep, with plain text or a regex | no |
| `file_info` | Size, type and modification time of a path | no |
| `write_file` | Create or overwrite a file, or append to it | first time |
| `edit_file` | Replace an exact snippet in a file | first time |
| `make_dir` | Create folders | first time |
| `move_path` | Move or rename | first time |
| `delete_path` | Delete a file or folder | first time |
| `run_command` | Run a shell command in the project | first time **for each program** |
| `update_tasks` | Keep the plan for the current request; drives the "task x of y completed" progress | no |

Files are read and searched in full, with no size or result caps. Shell commands have no time limit by default, and Esc stops them.

Some models write their tool calls as JSON text instead of using Ollama's tool-calling feature. llmcmd recognizes that and runs the tool anyway, and hides the raw JSON.

**Text tool mode.** Some models can't use the server's native tool calling at all:
- Ollama says the model "does not support tools".
- The llama.cpp engine rejects the model's output with `HTTP 500 … does not match the expected peg-native format`. This happens with some community builds and quantizations.

When that happens, llmcmd switches that model to *text tool mode* and retries the step. In this mode the tools are described in the prompt, the model answers with a small JSON object, and llmcmd runs it. The switch is remembered per model in `~/.llmcmd/config.json`, so later sessions start in the right mode. Use `--text-tools` to force it.

## Project instructions

Put an **`LLMCMD.md`** (or `AGENTS.md`, or `CLAUDE.md`) in the project root, and llmcmd adds it to the model's instructions in every session. The first of those three that exists is used. Write in it what the model should always know about the project:

```markdown
# Notes for llmcmd
- Python 3.12, run the tests with `pytest -q` before saying something is done.
- Never touch `output/` or `inputs/`; they are generated / customer data.
- Risk levels follow ISO/SAE 21434: impact 0–4 (SFOP), feasibility 0–4, risk 1–5.
```

The chat shows `Project instructions: LLMCMD.md (N lines)` at startup. Files longer than 12,000 characters are cut, and the model is told it can read the rest. After editing the file, `/clear` reloads it.

## Permissions and safety

Tools that only look around never ask. Tools that change something ask **the first time** they're used in a project:

- **File tools** ask once per tool: once for `write_file`, once for `delete_path`, and so on.
- **Shell commands** ask once per program: once for `git`, once for `make`, once for `rm`, and so on. **Every program in a command counts**, not just the first: after approving `git`, the command `git status && rm -rf build` still asks about `rm`. Commands are split at `;`, `&&`, `||`, `|` and `&`.
- **Some commands are asked about every time** and never remembered, because one approval would allow anything:
  - inline code: `bash -c …`, `sh -c …`, `python -c …`, `node -e …`, `perl -e …`, and a shell or interpreter reading from a pipe (`curl … | sh`)
  - `sudo`, `su`, `doas`, `eval`
  - command substitution: `$(…)` or backticks

At the prompt you can answer:

- **y**: allow, and remember it for this project
- **o**: allow this one time only
- **n**: deny. You can type a reason, and the model sees it so it can adjust its approach.

Approvals are stored in `<project>/.llmcmd/permissions.json`. Use `/perms` to see them and `/reset-perms` to clear them. Use `-y` to skip all prompts, for example for unattended runs.

Built-in rules:

- **The file tools can't leave the project folder.** Paths outside it, including `../` tricks, symlinks and absolute paths, are rejected.
- **Shell commands are not sandboxed.** A command runs with your user's rights and starts in the project folder, but it could `cd` elsewhere or read files outside it. That's why every program needs your approval. Think before approving programs that can reach anywhere, such as `cat`, `cp` or `curl`, and don't use `-y` on projects you don't trust.
- **Scans skip noise folders:** `.git`, `build`, `dist`, `node_modules`, `__pycache__`, `.venv`, `venv`, `.mypy_cache`, `.pytest_cache`, `.idea`, `.vscode` and `.llmcmd`.
- **`edit_file` refuses ambiguous edits.** If the text to replace appears more than once, it asks the model for more context instead of guessing.
- **The workspace root itself can't be deleted.**


## Big tasks and the context window

llmcmd is built for long jobs, such as "go through all 300 source files and add license headers". It has **no step limit**. The model keeps calling tools until it says it's finished, and you can stop it any time with Esc.

The one real limit is the model's **context window** (`--ctx`). By default it's the model's own `num_ctx` from its Modelfile, or 16k tokens if the model doesn't set one. When a conversation outgrows it, Ollama silently throws away the *oldest* part, which includes llmcmd's instructions and your original task. The model then forgets what it was doing. To prevent that, llmcmd first **drops what isn't needed any more**, oldest first, never the newest messages:

- a file's earlier contents once it has been read again, written, edited, moved or deleted
- results of a command, listing or search that was run again later with the same arguments (the old `make test` output, say)
- failed or interrupted calls (permission denials stay, because they say what you want)
- plan bookkeeping (`update_tasks`, `step_progress`)
- the text inside finished write and edit calls, since the file is on disk

The chat shows `[context: dropped N unneeded item(s) …]`. Only when that isn't enough does it shrink the rest, in three stages:

1. **Stubs:** old tool outputs and old file contents that were written are replaced with short placeholders. The model can simply read the file again if it needs it.
2. **Trimming:** a single huge output is cut in the middle, with a note telling the model to read that part by line range.
3. **Progress note:** the oldest finished rounds are removed. A progress note replaces them, listing every file changed so far, so the model doesn't redo work.

Your task and the most recent steps are always kept. A dim `[context: …]` line in the chat shows when this happens.

**Delete instead of compact.** If you'd rather have old data simply deleted, with no stubs or progress note, switch to drop mode with `/context drop` (remembered for next time), `--context-mode drop`, or `LLMCMD_CONTEXT_MODE=drop`. When the context fills up, the oldest messages are then removed outright, including earlier questions and answers, until it's back to about 55% full. llmcmd's instructions, your current request and the newest steps stay. A tool call and its results are always removed together. The model keeps no record of what was deleted, so on long jobs it may redo work it no longer remembers. `/context compact` switches back, and `/context` shows the current mode.

**Forget each step when it's done.** `/context step` (or `--context-mode step`) ties the context to the plan. Every tool call and its output is tagged with the plan step that was running, and as soon as the model marks that step done, all of it is deleted. That covers the files it read, the command output and the edits. The model keeps your request, its answers to you, and a one-line note of the current plan (`[x]` done, `[>]` running, `[ ]` to do). The chat shows `[context: step "…" done, removed N message(s), …]`. Rounds from before the first step started, such as looking around and making the plan, count as part of the first step. Long jobs stay small without old steps crowding the context. The catch: what the model learned in a finished step is gone too, so later steps re-read what they need. If a single step alone fills the context, the oldest messages are deleted as in drop mode.

**Tip:** a bigger context means less shrinking and better results on large jobs. Use `--ctx 32768` or `--ctx 65536` if the model and your RAM allow it. The context memory comes on top of the model's own size. To make a size permanent for one model, give it a Modelfile with `PARAMETER num_ctx 32768` (`ollama create mymodel -f Modelfile`): llmcmd picks it up and shows it when you choose the model, as `context 32768 (the model's num_ctx)`.

> Ollama's own context settings (`OLLAMA_CONTEXT_LENGTH`, the slider in the Ollama app) only apply to requests that don't name a context size. llmcmd always names one, so set it with `--ctx`, `LLMCMD_CTX` or the model's Modelfile. llmcmd does read `OLLAMA_CONTEXT_LENGTH` from its own environment as a fallback.

## Choosing a model

Use a model that supports **tool calling** in Ollama. Good choices:

| Model | Notes |
|---|---|
| `qwen3` (e.g. `qwen3:32b`) | Reliable tool calling and good at code. A solid default. |
| `gpt-oss` (e.g. `gpt-oss:20b`) | Fast, and calls tools cleanly |
| `qwen2.5-coder` | Code-focused |
| `mistral-small3.x` | Good all-rounder |
| `llama4` (e.g. `llama4:scout`) | Strong, but very large, and sometimes writes tool calls as text (which llmcmd handles) |

Small models (under ~7B) often struggle with multi-step tool use.

## Using vLLM

[vLLM](https://docs.vllm.ai) is a server for running models fast on NVIDIA (and AMD) GPUs. llmcmd talks to it through its OpenAI-compatible API, so the same `--backend vllm` also works with SGLang, llama.cpp's `llama-server`, LM Studio and other OpenAI-compatible servers.

**Connect to a running server:**

```bash
llmcmd --backend vllm --host http://gpu-box:8000            # the model list comes from the server
llmcmd --backend vllm --host http://gpu-box:8000 --api-key "$KEY"
```

The server needs tool calling switched on (`--enable-auto-tool-choice --tool-call-parser …`). Without it, llmcmd switches the model to text tool mode by itself and carries on.

**Let llmcmd run it.** When nothing answers on a local address, llmcmd starts `vllm serve` for the model you name, and waits until it's ready (a first start can take many minutes while it downloads the model and prepares the GPU):

```bash
llmcmd --backend vllm -m Qwen/Qwen3-32B --ctx 128k
llmcmd --backend vllm -m openai/gpt-oss-120b --vllm-args "--tensor-parallel-size 2"
```

- It picks the tool-call parser (and reasoning parser) that fits the model: Qwen, Qwen3-Coder, gpt-oss, Llama 3/4, Mistral/Devstral, DeepSeek, GLM, Kimi, Granite. A `--tool-call-parser` in `--vllm-args` replaces the guess; any other vLLM option goes there too.
- `--ctx` becomes `--max-model-len`. Without it, vLLM uses the model's full context, which needs more GPU memory.
- vLLM is found as `vllm` on the PATH, or through `LLMCMD_VLLM` (for example `LLMCMD_VLLM=/opt/vllm/.venv/bin/vllm`, when vLLM lives in its own venv).
- Its output goes to `~/.llmcmd/vllm.log`.
- The server **keeps running when llmcmd exits**, so the next start is instant. The next llmcmd takes it over, so it can still restart it. `llmcmd --stop-server` ends it and frees the GPU.

**What's different from Ollama:**

| | Ollama | vLLM |
|---|---|---|
| Context size | chosen per request (`num_ctx`) | fixed when the server starts (`--max-model-len`); llmcmd stays within it. If llmcmd runs the server, `/ctx` with a larger size restarts it |
| Models | everything you pulled | what the server was started with. If llmcmd runs it, picking another model restarts it |
| `/think` | Ollama's `think` | `enable_thinking` for Qwen3, DeepSeek, GLM …; `reasoning_effort` for gpt-oss |
| After a crash | restart Ollama, reload the model, repeat | restart vLLM if llmcmd runs it, then repeat |

If the server says a conversation is longer than its context (llmcmd only estimates token counts), llmcmd aims 10% lower, shrinks the conversation and asks again.

A vLLM server in the hosts file:

```toml
[servers.gpu]
type    = "vllm"
ip      = "192.168.1.70"
port    = 8000
api_key_env = "VLLM_API_KEY"
model   = "Qwen/Qwen3-32B"
```

## MCP servers (KiCad and others)

llmcmd can use the tools of [MCP](https://modelcontextprotocol.io) servers: KiCad, databases, issue trackers, anything that has an MCP server. Each server's tools become tools for your model, named `<server>__<tool>`, e.g. `kicad__add_symbol`, and the model uses them like its own.

**Setting up.** Put the servers in `~/.llmcmd/mcp.json`, in the same `mcpServers` format Claude Desktop, Claude Code, Cursor and Cline use. `command` and `args` are what the server's own instructions say to run (use full paths: `~` isn't expanded):

```json
{
  "mcpServers": {
    "kicad": {
      "command": "/Users/you/mcp-kicad/.venv/bin/python",
      "args": ["/Users/you/mcp-kicad/main.py"],
      "env": {"KICAD_SEARCH_PATHS": "/Users/you/devel"}
    },
    "tracker": {
      "url": "https://example.com/mcp",
      "headers": {"Authorization": "Bearer ${TRACKER_TOKEN}"}
    }
  }
}
```

If you already have them in Claude Desktop, don't copy anything: `llmcmd --mcp-config claude-desktop` uses that file (and `--mcp-config cursor` uses Cursor's).

At startup llmcmd starts the servers and lists them:

```
Starting MCP servers: kicad …
  MCP kicad: ready, 31 tools (12 without approval)  [/Users/you/mcp-kicad/.venv/bin/python …]
```

**Approvals.** Tools the server marks as read-only (`readOnlyHint`) run straight away. Every other tool asks first, showing its arguments, like `write_file` does; "always" is remembered per project. By voice, nothing that needs approval runs. To skip approval for a server you trust, or for some of its tools:

```json
"kicad": {"command": "…", "args": ["…"], "trust": true}
"kicad": {"command": "…", "args": ["…"], "autoApprove": ["run_erc", "export_netlist"]}
```

**More settings for a server** (all optional):

| Key | |
|---|---|
| `disabled` | `true`: not started at all |
| `autostart` | `false`: not started until `/mcp on NAME` |
| `tools` / `excludeTools` | which of its tools the model sees |
| `timeout` | seconds a tool call may take (default 300) |
| `startupTimeout` | seconds to start (default 60) |
| `cwd` | folder to start a local server in |

`${VAR}` and `${VAR:-default}` in values are taken from the environment.

**Smaller models and many tools.** Every tool's description is sent with every request: 30 tools can take a few thousand tokens of context, and a model like a 27B Qwen picks the wrong tool more often when it has many to choose from. Give it only the servers a task needs: `/mcp off NAME` switches one off for the session, `autostart: false` keeps one off until you need it, and `tools` keeps just the tools you use. llmcmd warns when more than 40 MCP tools are on.

**Good to know**

- Esc interrupts a running MCP call, as it does a shell command.
- A server's log goes to `~/.llmcmd/mcp-logs/<name>.log`. If it fails to start, `/mcp` shows why, with the log's last lines.
- Local servers (a `command`) and remote ones (a `url`, streamable HTTP) both work. The server is told the project folder as its root, so tools that work on "the current project" find it.
- With a remote workspace (`user@host:/path`), the MCP servers still run on this machine.
- Images a tool returns are not shown to the model; it gets a note that there was one.

## Siri and voice

llmcmd can answer by voice. The Siri app in [`mac/`](mac/README.md) adds “Ask llmcmd”, “llmcmd plan status”, “Continue the plan in llmcmd” and “Stop llmcmd” to Siri, Shortcuts and Spotlight on macOS. Siri only handles the voice; your own model answers.

Underneath is **voice mode**, which any voice front end or script can use:

```bash
llmcmd --voice -r ~/devel/yoyo "why does the build fail?"
llmcmd --voice --json -r ~/devel/yoyo "and how do I fix it?"   # one JSON line for apps
llmcmd --plan-status -r ~/devel/yoyo                          # instant, no model needed
llmcmd --voice --resume -r ~/devel/yoyo                       # carry on with the plan
```

- **Only the answer is printed.** The model is told it is being read aloud: a few short sentences, no Markdown or code. llmcmd also strips what slips through and cuts long answers at a sentence.
- **Nobody can approve actions by voice.** By default a voice request may only read and search; changes and commands are refused and the model says what it would have done. `--voice-actions saved` allows what you approved before in the llmcmd window for that folder; `all` (or `-y`) allows everything.
- **Follow-up questions work.** The voice conversation of a folder is kept for 15 minutes in `.llmcmd/voice-session.json`; `--new` starts over.
- **Errors come back as answers** (“llmcmd couldn't answer: Cannot reach Ollama …”), so Siri says what went wrong; messages such as starting Ollama go to stderr.
- With `--json` the line holds `ok`, `error`, `answer` (full text), `spoken` (for reading aloud), `plan` (request, steps done/total, current and next step), `changed_files`, `model` and `seconds`.

## Remote hosts

llmcmd doesn't have to do everything on one machine. Two things can each be local or remote, in any combination:

| | Where it can be | Option |
|---|---|---|
| **The files and commands** the model works on | this machine (default), or **another machine over SSH** | `--remote NAME` |
| **The Ollama server** that runs the model | this machine (default), or **another machine on the network** | `--server NAME` |

Typical setups:

```bash
llmcmd --remote buildbox                  # model on your laptop, work happens on the build machine
llmcmd --server gpubox                    # work on your laptop, model runs on the GPU machine
llmcmd --remote pi --server gpubox        # fix code on a Raspberry Pi using the big machine's model
```

### The hosts file

Both kinds of machine are described in one file, `~/.llmcmd/hosts.toml`. Create a commented template with:

```bash
llmcmd --init-config          # writes ~/.llmcmd/hosts.toml, readable only by you
llmcmd --list-hosts           # shows what is defined (never prints passwords)
```

```toml
# Machines to WORK ON, over SSH
[hosts.buildbox]
ip       = "192.168.1.50"
port     = 22                       # default 22
username = "myuser"
password = "..."
root     = "/home/myuser/project"   # folder the model may work in (default: home folder)

# OLLAMA SERVERS, where the model runs
[servers.gpubox]
ip       = "192.168.1.60"
port     = 11434                    # default 11434
username = "myuser"                 # only if the server sits behind a login (see below)
password = "..."
# https = true
# model = "qwen3:32b"               # skip the model list on this server
# ctx   = 32768

# optional: use these when --remote / --server are not given
# [defaults]
# server = "gpubox"
```

A complete example is in [`hosts.example.toml`](hosts.example.toml). Use `--config FILE` to read a different file.

### Working on a remote machine (`--remote`)

With `--remote NAME`, every tool runs **on that machine**: the model lists, reads, searches, writes and edits files there, and `run_command` executes there. Nothing needs to be installed on the remote side except an SSH server (with SFTP, which is on by default) and a POSIX shell. Linux, macOS, BSD and Raspberry Pi OS all work.

- **Same safety rules.** The model is confined to the `root` folder of that host, symlinks included. Permission prompts work as usual; approvals for a remote host are stored on *your* machine in `~/.llmcmd/remotes/`.
- **`-r DIR`** overrides the `root` from the file for one run: `llmcmd --remote buildbox -r /srv/other`.
- **Esc** stops a running remote command and kills its child processes on the host.
- **Dropped connections** are re-established automatically on the next action.
- The title bar shows where you are: `llmcmd ── qwen3:32b ── myuser@192.168.1.50:/home/myuser/project`.

**Logging in.** `password` in the file is the simplest way. Safer alternatives, per host:

```toml
password_env = "BUILDBOX_PASSWORD"    # take the password from an environment variable
key_file     = "~/.ssh/id_ed25519"    # use an SSH key (add passphrase = "..." if it has one)
```

With none of these, llmcmd tries your SSH agent and default keys, then asks for the password (hidden input) each time.

**Host keys.** The first time you connect, llmcmd shows the machine's key fingerprint and asks whether to trust it, like `ssh` does. Accepted keys are remembered in `~/.llmcmd/known_hosts`, and hosts already in `~/.ssh/known_hosts` are trusted. If a known host's key ever *changes*, llmcmd refuses to connect and does not send your password. `trust_new_host = true` skips the first-time question, for scripts.

### Using a remote Ollama server (`--server`)

`--server NAME` gets the model list and all answers from `http://ip:port` of that entry. On that machine, Ollama must listen on the network, not only on localhost. Start it with the line below; with the Mac app, run `launchctl setenv OLLAMA_HOST 0.0.0.0:11434` and restart the app.

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

**About username and password.** Ollama itself has no login: anyone who can reach the port can use it. `username` and `password` are for servers placed behind a reverse proxy (nginx, Caddy, …) that asks for HTTP Basic authentication. That's the usual way to protect an Ollama server. llmcmd then logs in on every request. Set `https = true` when the proxy offers TLS; otherwise the password crosses the network unencrypted, and llmcmd warns you about it. On a trusted home network without a proxy, leave both out.

### Keeping the hosts file safe

The file can contain passwords in plain text, so:

- llmcmd creates it with mode `600` (only you can read it), and tightens it automatically if it finds it readable by others.
- Prefer `key_file` or `password_env` over `password` where you can.
- Never commit it to a repository.

## Running several instances

You can run llmcmd in several terminals at the same time against the same Ollama:

- **Replies take turns.** By default Ollama answers one request per model at a time. To run them in parallel, run the command below and restart Ollama. Each parallel slot needs extra memory for its own context.
  ```bash
  launchctl setenv OLLAMA_NUM_PARALLEL 2
  ```
- **Use the same model and the same `--ctx` in every terminal.** Then Ollama keeps a single copy of the model loaded. Different models or context sizes make Ollama reload models back and forth, which is slow.
- **Point each instance at a different project folder.** Two agents editing the same files don't know about each other.

## Files llmcmd creates

| File | What's in it |
|---|---|
| `~/.llmcmd/config.json` | Last model you picked, verbose on/off, plan box on/off, context mode, and which models need text tool mode |
| `~/.llmcmd/ollama.log` | Output of the `ollama serve` that llmcmd started, if it started one |
| `~/.llmcmd/mcp.json` | Your MCP servers (see [MCP servers](#mcp-servers-kicad-and-others)) |
| `~/.llmcmd/mcp-logs/` | What each MCP server printed (its stderr) |
| `<project>/.llmcmd/voice-session.json` | The last voice conversation of that folder, for follow-up questions (used for 15 minutes) |
| `~/.llmcmd/vllm.log`, `vllm.json` | Output of the `vllm serve` that llmcmd started, and what it was started with (so the next llmcmd can take it over) |
| `~/.llmcmd_history` | Your previous inputs, for ↑/↓ recall. Shared by all projects. |
| `<project>/.llmcmd/permissions.json` | Permissions you approved for that project |
| `<project>/.llmcmd/plan.md`, `plan.json` | The plan of the latest larger request and its progress, for `/resume` (remote workspaces: in `~/.llmcmd/remotes/<host>/`) |
| `~/.llmcmd/hosts.toml` | Remote machines and Ollama servers, including their logins. You create it; llmcmd keeps it at mode 600. |
| `~/.llmcmd/known_hosts` | Keys of remote machines you chose to trust |
| `~/.llmcmd/remotes/<host>/permissions.json` | Permissions you approved for a remote workspace (kept on your machine) |

**The conversation itself is never saved.** The model's context lives only in memory while llmcmd runs. Every new start of the application (and every `/clear`) begins with an empty context. Only the plan file is kept, so unfinished work can be resumed. The exception is voice mode, which keeps the last voice conversation for 15 minutes so follow-up questions work.

## Troubleshooting

**"Cannot reach Ollama at http://localhost:11434"**
Ollama isn't running and llmcmd couldn't start it. For a local address, llmcmd starts `ollama serve` by itself; check that `ollama` is installed and on your PATH (on macOS the Ollama app's binary is found too). If llmcmd says Ollama "didn't come up", the last lines of `~/.llmcmd/ollama.log` are shown with the reason, often a port already in use. llmcmd never starts a server on another machine: there, start Ollama yourself with `OLLAMA_HOST=0.0.0.0`, and use `--host http://that-machine:11434` or `--server NAME`.

**"Ollama returned HTTP 500: Post "http://127.0.0.1:…/v1/completions": EOF"** (or "llama runner process has terminated")
Ollama's model runner crashed in the middle of a request, most often because the model and its context didn't fit in memory. llmcmd recovers by itself:

1. It restarts Ollama. If llmcmd started the server, it restarts the whole server; if Ollama isn't answering at all, it starts it. If Ollama runs as the app or a service, llmcmd unloads the model, which ends the crashed runner.
2. It loads the model again with a **smaller context**: 75% of the previous size, never below 8K, for the rest of the session. A smaller context needs less memory. The conversation is shrunk to fit the new size first.
3. It repeats the request that failed, so the plan carries on where it was.

After 3 restarts in a row without a good reply, it stops and keeps the plan. Then lower the context further (`--ctx 32768`, say) and type `/resume`.

**Why it tends to happen when the context is nearly full.** The memory for the context grows as the conversation grows. It peaks around 80% full, which is just when llmcmd shrinks the conversation, and shrinking makes Ollama re-read the whole remaining prompt at once. A 32B model with a 128K context needs roughly 20 GB for the model plus 30+ GB for the context, more than a 64 GB Mac lets the GPU use by default. What helps, most effective first:

- **Halve the context memory.** When llmcmd starts Ollama itself, it sets `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`: the context cache in 8 bits instead of 16, with hardly any quality loss. Your own values win. If you run the Ollama app instead, set them once and restart the app:
  ```bash
  launchctl setenv OLLAMA_FLASH_ATTENTION 1
  launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0      # or q4_0: a quarter of the memory, slightly lower quality
  ```
  For `ollama serve` or a Linux service, set them as environment variables.
- **Use a context that fits**: `--ctx 65536` is often enough, and the statistics box shows how much of it you actually use.
- **On a Mac, let the GPU use more memory** (macOS keeps about a quarter of it back by default). For example, on a 64 GB Mac: `sudo sysctl iogpu.wired_limit_mb=57344`. This lasts until the next reboot; leave enough for macOS itself. `--no-recover` turns the automatic restart off. llmcmd never restarts an Ollama on another machine; it only unloads the model there.

**"Ollama has no models"**
Pull one: `ollama pull qwen3:32b`.

**The first answer takes very long**
Ollama is loading the model into memory, which can take a minute for large models. The spinner keeps counting. Later answers are faster.

**The model loops, forgets the task or gives up halfway**
Raise the context: `--ctx 32768` or more. If that doesn't help, try another model. See [Choosing a model](#choosing-a-model).

**"Ollama returned HTTP 500 … does not match the expected peg-native format"** or **"… does not support tools"**
The model can't use the server's native tool calling. llmcmd detects this, switches the model to text tool mode and retries by itself; you'll see a yellow note in the chat. If a model still struggles, try an official build (for example `ollama pull qwen3:32b`) instead of a community quantization.

**"Login to user@host failed"** / **"Cannot reach host"** (with `--remote`)
Check the entry with `llmcmd --list-hosts`, and try the same login by hand: `ssh -p PORT user@host`. If plain `ssh` works with a key but llmcmd fails, set `key_file` in the entry.

**"The host key … has CHANGED"**
The machine at that address is not the one you trusted before. If you reinstalled it yourself, remove its line from `~/.llmcmd/known_hosts` (or `~/.ssh/known_hosts`) and connect again. If not, don't connect.

**"The server … refused the login (HTTP 401)"** (with `--server`)
The reverse proxy in front of Ollama wants a username and password, or the ones in `[servers.NAME]` are wrong.

**"Path … is outside the workspace root"**
The model can only work inside the folder llmcmd was started in. To let it work on a parent folder, start it there: `llmcmd -r ~/devel`.

**The model prints JSON instead of doing anything**
The model doesn't support tool calling well. Switch to one from the list above.

**I marked text, but the terminal's Copy menu (or Cmd-C) is greyed out**
That's expected. The highlight is drawn by llmcmd, not by the terminal, so the terminal doesn't know anything is selected. Press **Ctrl-C** instead: llmcmd copies the marked text, and you paste it with Cmd-V. Marking never copies by itself, so when you work on a remote machine over SSH, nothing lands on your own clipboard unless you ask for it.

**I want my terminal's own marking instead**
Full-screen apps capture the mouse, so your terminal's own marking is blocked by default. You can:
- press **F2** (or type `/select`) to switch to select mode, where marking and Cmd-C work as usual, then press F2 again to get the mouse back
- start with `llmcmd --no-mouse` to always begin in select mode
- use `/copy` or `/copy all`, which need no mouse at all
- hold **Option** (iTerm2) or **Fn** (Terminal.app) while dragging, as a one-off
- use `--plain`, which never captures the mouse

**Changes to the code don't show up**
Install from your checkout with `pip install -e .`, so the command points at that folder.

## Project layout

```
llmcmd/
├── pyproject.toml          package metadata, `llmcmd` command entry point
├── README.md · CHANGELOG.md · CONTRIBUTING.md · LICENSE
├── docs/USAGE.md           step-by-step guide for new users
├── assets/                 screenshots used in this README
├── hosts.example.toml      example hosts file (remote machines and Ollama servers)
├── mac/                    llmcmd for Siri: a macOS menu bar app (Xcode project, App Intents)
├── tests/                  pytest suite (fake Ollama and in-process SSH server; no GPU or second machine needed)
└── llmcmd/
    ├── __main__.py         `python -m llmcmd`
    ├── cli.py              options, model picker, plain-mode chat, slash commands
    ├── tui.py              full-screen framed UI (Textual): chat, input, spinner, dialogs
    ├── agent.py            the loop: send chat → run tool calls → repeat; context management
    ├── ollama_client.py    streaming client for Ollama's /api/chat, with instant abort
    ├── ollama_server.py    starts and restarts a local `ollama serve`
    ├── openai_client.py    the same for vLLM and other OpenAI-compatible servers (/v1/chat/completions)
    ├── vllm_server.py      starts, restarts and stops a local `vllm serve`
    ├── voice.py            voice mode: spoken answers, JSON, voice conversations, plan status
    ├── mcp.py              MCP client: servers over stdio and HTTP, their tools as llmcmd tools
    ├── tools.py            file and shell tools, confined to the project folder
    ├── fs.py               filesystem backends: the tools' view of "the disk" (local)
    ├── remote.py           the SSH backend: SFTP files, remote commands, host keys, reconnect
    ├── config.py           the hosts file: remote machines and Ollama servers
    ├── permissions.py      first-use permission prompts, saved per project
    └── ui.py               terminal colors, spinner, and the output interface both UIs share
```

How the parts fit together: `cli.py` starts either the framed UI (`tui.py`) or the plain chat. Both drive the same `Agent`. The agent sends the conversation and the tool definitions to Ollama. When the model asks for a tool, the agent checks permissions, runs the tool from `tools.py`, adds the result to the conversation, and asks the model again. The tools never touch the disk directly: they go through a filesystem backend from `fs.py` (local) or `remote.py` (SSH), which is why the same tools and the same sandbox work on a remote host. The loop continues until the model replies without asking for a tool.

## Extending llmcmd

**Add a tool.** Write a method on `Workspace` in `tools.py` that returns a string, then register it in `build_tools()`:

```python
Tool("count_lines", "Count lines in a file.",
     _obj({"path": S}, ["path"]), ws.count_lines, "read"),
```

The last argument decides permissions:
- `"read"` never asks.
- `"write"` asks the first time.
- `"exec"` asks the first time for each program.

**Change the model's instructions.** Edit `SYSTEM_PROMPT` in `agent.py`.

## Support the project

llmcmd is free and open source, built in spare time by [0xDEEDEE](https://github.com/0xDEEDEE). If you find it useful:

- ⭐ **[Star the repo](https://github.com/0xDEEDEE/llmcmd)**. It really helps people discover it.
- 🗣️ **Tell others.** Share it with your team, or post about it in local-LLM communities.
- 🐛 **[Report bugs and ideas](https://github.com/0xDEEDEE/llmcmd/issues).** Tell us which model and task worked well, or didn't.
- 🔧 **Send a pull request.** New tools, UI polish and model-specific fixes are all welcome.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup. The tests run without Ollama: `pip install -e ".[dev]" && pytest`.

## License

[MIT](LICENSE) © 0xDEEDEE. Free to use, modify and share.
