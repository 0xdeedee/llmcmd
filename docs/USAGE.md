# Using llmcmd: a step-by-step guide

This guide takes you from nothing installed to having a local AI agent work on your code. It then covers the everyday workflows. For the full list of options and commands, see the [README](../README.md).

- [1. Set up Ollama and a model](#1-set-up-ollama-and-a-model)
- [2. Install llmcmd](#2-install-llmcmd)
- [3. Your first session](#3-your-first-session)
- [4. How to ask for things](#4-how-to-ask-for-things)
- [5. Everyday workflows](#5-everyday-workflows)
- [6. Staying in control](#6-staying-in-control)
- [7. Copying text out of llmcmd](#7-copying-text-out-of-llmcmd)
- [8. Big jobs](#8-big-jobs)
- [9. Scripting with llmcmd](#9-scripting-with-llmcmd)
- [10. Working on remote hosts](#10-working-on-remote-hosts)
- [11. Cheat sheet](#11-cheat-sheet)

---

## 1. Set up Ollama and a model

llmcmd doesn't contain a model. It talks to [Ollama](https://ollama.com), which runs models on your machine.

**Install Ollama**
- **macOS:** download the app from [ollama.com/download](https://ollama.com/download), or run `brew install ollama`.
- **Linux:** run `curl -fsSL https://ollama.com/install.sh | sh`.

**Start it — or let llmcmd do it.** When no Ollama is running on this machine, llmcmd starts `ollama serve` in the background by itself (log: `~/.llmcmd/ollama.log`). You can still open the Ollama app or run `ollama serve` yourself; `--no-start` stops llmcmd from doing it.

**Download a model that supports tool calling:**

```bash
ollama pull qwen3:32b      # ~20 GB, good all-round choice for 32 GB+ of RAM
# or, for smaller machines:
ollama pull qwen3:8b       # ~5 GB
ollama pull gpt-oss:20b    # ~14 GB, fast
```

**Check that it's there:**

```bash
ollama list
```

> **How big a model can I run?** As a rough rule, a model needs its file size in RAM or unified memory, plus a few GB for the context window. On a 16 GB Mac, stay around 8B. With 32 GB, 14–32B models work well. With 64 GB or more, 32B models with a large context are comfortable.

## 2. Install llmcmd

```bash
pipx install llmcmd        # recommended; or: pip install llmcmd
```

Check it:

```bash
llmcmd --version
```

## 3. Your first session

Go to a project folder. Any folder with code or files in it works:

```bash
cd ~/devel/myproject
llmcmd
```

**① Pick a model.** A list of your installed models appears. Press Enter to take the highlighted one, type its number, or use the arrow keys. Next time, llmcmd highlights the model you used last.

**② Ask something harmless first**, to see how it works:

```
$> what is this project and how is it organized?
```

Watch what happens:

```
▸ list_dir(path='.', recursive=True)      ← the model decided to look around
  ✓ README.md  (+24 lines)                ← the tool ran; here's the first line of the result
▸ read_file(path='README.md')
  ✓ README.md (lines 1-40 of 40)
◆ qwen3:32b                                ← the model's answer starts here
  This is a firmware project for …
```

The spinner above the input shows what's going on: *thinking*, *writing*, or *running read_file*, with a seconds counter. Right after you pick a model, llmcmd loads it into memory (the spinner says `loading …`, which can take a minute for big models), so your first question doesn't have to wait for it. In the top-right corner, the statistics box shows speed, context use and tokens. Type `/verbose` to hide it; llmcmd remembers that.

For jobs with several steps, the model first writes a short **plan**, shown in the **plan box** on the right: `✓` done, `▸` running, `·` pending. The bar at the bottom shows how far along the running step is. Long plans scroll with the mouse wheel. The **bottom line of the frame** then counts along, for example `task 2 of 6 completed · now: Write tests/test_led.c`. Type `/tasks` to see the whole list.

**③ Ask for a change:**

```
$> add a short "Building" section to the README that explains how to run make
```

This time a dialog pops up: **⚠ First use of edit_file**, showing what the model wants to change. Press:

- **y** to allow it and not ask again for this project
- **o** to allow it just this once
- **n** to refuse. You can type a reason first, like "don't touch the README, create BUILDING.md instead", and the model sees it and adjusts.

**④ Keep going.** It's a conversation, so follow-ups like "make it shorter" or "now do the same for the tests folder" work, because the model remembers everything from *this session*.

**⑤ Quit** with **Ctrl-D** or `/exit`.

> ⚠️ **The context is not kept after you quit.** llmcmd holds the conversation only in memory while it runs. Start it again and the model begins from zero, with no memory of earlier questions, answers or steps. The same happens inside a session when you type `/clear`.
>
> What *does* carry over:
> - your files, including everything the model changed
> - your typed input history (↑/↓)
> - the last model you picked
> - your permission approvals
> - the plan of a larger request, with its progress (`.llmcmd/plan.md`), so `/resume` can continue unfinished work
>
> So when you come back to unfinished work, give the model a short recap: *"Yesterday we added tests for protocol.c. Now add the same for crc.c."* It can re-read the files to catch up.

## 4. How to ask for things

The model only knows what it reads and what you tell it. Good requests are specific about **what**, **where**, and **what counts as done**.

| Instead of… | Try… |
|---|---|
| "fix the bug" | "the build fails with `undefined reference to led_init`. Find the cause and fix it, then run `make` to confirm" |
| "add tests" | "add unit tests for `parse_header()` in `src/protocol.c` covering empty input and a truncated header, then run `make test`" |
| "clean up the code" | "in `src/`, rename `tmp`, `tmp2` and `x` variables to descriptive names. Don't change behavior" |
| "document this" | "write a `docs/API.md` describing every public function in `include/*.h`, with one example each" |

More tips:
- **Name files and folders** when you know them. It saves the model a search.
- **Put standing rules in `LLMCMD.md`** in the project root (how to build and test, folders not to touch). llmcmd reads it at every start, so you don't repeat it in each request.
- **Say how to verify.** "…and run the tests" makes the model check its own work.
- **One goal per request** gives the most reliable results. Big jobs are fine too; see [Big jobs](#8-big-jobs).
- **Multi-line requests:** end a line with `\` and press Enter to continue on the next line. The input box grows as you type.
- **Start fresh with `/clear`** when you switch to an unrelated task. Old context can confuse the model. Quitting and restarting llmcmd has the same effect, because the context is never saved.
- **Interrupted something?** Press Esc, then say what you want instead, or type `continue`.

## 5. Everyday workflows

**Understand a new codebase**
```
$> give me a tour of this repository: main components, entry points, and how data flows between them
$> where is the UART configured, and what baud rate does it use?
```

**Find and fix a bug**
```
$> running `make test` fails in test_ringbuffer. Find out why and fix it, then rerun the tests
```

**Add a feature with tests**
```
$> add a --verbose flag to src/cli.py that prints each processed file; add a test for it and run pytest
```

**Change many files at once**
```
$> add the MIT license header from LICENSE to the top of every .c and .h file under src/ that doesn't have one yet
```

**Build and fix errors in a loop**
```
$> run `cmake --build build` and fix any compiler warnings in our code (ignore third_party/). Repeat until it builds cleanly
```

**Git helpers**
```
$> look at `git diff` and write a good commit message for it (don't commit)
$> summarize what changed in the last 10 commits
```

**Housekeeping**
```
$> find files larger than 5 MB in this repo and list them with sizes
$> convert every tab-indented .py file in scripts/ to 4 spaces
```

## 6. Staying in control

- **The file tools stay in the project folder.** They can't read or write outside the folder you started llmcmd in, or the one given with `-r`. Shell commands start there too, but aren't sandboxed, which is why each program needs your approval.
- **Changes need your OK the first time.** Reading and searching never ask. Writing, editing, moving and deleting ask once per kind of action. Shell commands ask once per program: `git` is asked about once, `make` once, `rm` once. See what you've approved with `/perms`, and reset it with `/reset-perms`.
  > Every program in a command counts: after approving `git`, `git status && rm -rf build` still asks about `rm`. Inline code (`bash -c`, `python -c`, `curl … | sh`), `sudo` and `$(…)` are asked about every time.
- **Esc stops everything, instantly**: the model's answer, the loop, and any running shell command.
- **Use git as your safety net.** Commit before asking for a big change, then review the result with `git diff`. If you don't like it, `git checkout .` undoes the edits to existing files, and `git clean -n` lists new files the model created (`git clean -f` removes them).
- **`-y` skips all permission prompts.** It's handy for trusted, scripted jobs. Use it with care in interactive sessions.

## 7. Copying text out of llmcmd

The full-screen mode captures the mouse, so there are three ways to copy:

1. **Inside llmcmd:** drag across the text, then press **Ctrl-C**. A "Copied N lines" message confirms it; paste with **Cmd-V**. Marking alone copies nothing, which keeps your clipboard untouched when you work on a remote machine over SSH. The terminal's own Copy menu item and Cmd-C stay greyed out, because the highlight belongs to llmcmd, not the terminal.
2. **With your terminal's own selection:** press **F2** (Fn+F2 on most Mac keyboards) or type `/select`. The status bar shows **SELECT MODE**. Now mark text as usual and press **Cmd-C**. Press F2 again to return. To always start this way, run `llmcmd --no-mouse`.
3. **No mouse:** `/copy` copies the last answer, and `/copy all` copies the whole conversation.

`llmcmd --plain` runs as a normal scrolling chat, where the terminal works exactly as usual.

## 8. Big jobs

llmcmd has no step limit, so you can hand it jobs like "go through all 400 files and …". A few things make these go well:

- **Give it a bigger context window.** The context window (`--ctx`) is how much conversation the model can see at once. By default llmcmd uses the model's own `num_ctx` (from its Modelfile), or 16k tokens if it doesn't set one; the chat shows which when you pick the model. For big jobs use `llmcmd --ctx 32768` or `--ctx 65536`, if your RAM allows.
- **Let it manage its memory.** When the context fills up, llmcmd shrinks older parts of the conversation, and a dim `[context: …]` line shows when it happens. It keeps your task, the latest steps, and a note of every file already changed. You don't need to do anything. If you'd rather have old messages simply deleted (no stubs, no note), type `/context drop`. With `/context step`, everything belonging to a plan step is deleted as soon as that step is done. `/context compact` switches back.
- **Pick a capable model.** Larger models (32B and up) stay on track much better over long jobs than small ones.
- **Describe the whole job up front**, including how to know it's done: "…then run the tests and make sure they all pass".
- **Leave it running.** You can watch the spinner or come back later. Esc stops it any time, and `continue` resumes.
- **The plan is saved.** For larger requests, llmcmd has the model start with a plan and keeps it in `.llmcmd/plan.md`, updated after every step. If you quit or something crashes, start llmcmd in the same folder and type `/resume`: the model gets the original request, the plan and the list of changed files, and carries on. `/plan` shows it.

## 9. Scripting with llmcmd

With `--once` (or when output is piped), llmcmd answers a single request and exits:

```bash
# save a report
llmcmd --once "list every TODO and FIXME with file and line" > todos.txt

# unattended, with a fixed model and no permission prompts
llmcmd --once -y -m qwen3:32b -r ~/devel/myproject "update the copyright year in all headers to 2026"

# set defaults with environment variables
export LLMCMD_MODEL=qwen3:32b
export LLMCMD_CTX=32768
llmcmd --once "summarize this project in 5 bullet points"
```

## 10. Working on remote hosts

llmcmd can work on **another machine over SSH**, and it can use an **Ollama server on another machine**. Both are set up in one file.

**① Create the hosts file**

```bash
pipx install 'llmcmd[ssh]'     # once: adds SSH support
llmcmd --init-config           # creates ~/.llmcmd/hosts.toml with commented examples
```

**② Fill it in.** Open `~/.llmcmd/hosts.toml` in an editor:

```toml
# A machine to work on (files and commands run there)
[hosts.buildbox]
ip       = "192.168.1.50"
port     = 22
username = "myuser"
password = "..."
root     = "/home/myuser/project"

# A machine that runs the model
[servers.gpubox]
ip   = "192.168.1.60"
port = 11434
# username = "myuser"     # only if a login is set up in front of Ollama
# password = "..."
```

Check it with `llmcmd --list-hosts`. Passwords are never printed.

**③ Use it**

```bash
llmcmd --remote buildbox                # work on buildbox, model on this machine
llmcmd --server gpubox                  # work here, model on gpubox
llmcmd --remote buildbox --server gpubox
```

The first time you connect to a machine, llmcmd shows its key fingerprint and asks **"Trust this host and remember it?"**. Answer `y` if it's your machine. After that, everything works as described in the rest of this guide. The title bar shows `myuser@192.168.1.50:/home/myuser/project`, so you always know where the model is working.

**What's the same on a remote host**
- The eleven tools.
- The permission prompts.
- The folder sandbox.
- Esc to stop.

**What's different**
- Commands run on that machine, with that machine's tools and files. "Run the tests" runs them *there*.
- The remote machine needs nothing installed besides its SSH server.
- A dropped connection is re-established automatically on the next step.

> 🔐 **Passwords.** The hosts file holds passwords in plain text, so llmcmd keeps it private (mode 600). Where you can, use a key or an environment variable instead:
> ```toml
> key_file     = "~/.ssh/id_ed25519"
> password_env = "BUILDBOX_PASSWORD"
> ```
> If you leave all three out, llmcmd asks for the password when it starts.

> ℹ️ **Ollama has no login of its own.** `username` and `password` in a `[servers.…]` entry are for an Ollama placed behind a reverse proxy that asks for one. On the server machine, Ollama must listen on the network: start it with `OLLAMA_HOST=0.0.0.0:11434 ollama serve`.

More detail, including host keys, `--config` and defaults, is in the README under [Remote hosts](../README.md#remote-hosts).

**Using vLLM instead of Ollama**

On a machine with a big NVIDIA GPU, [vLLM](https://docs.vllm.ai) is usually faster than Ollama. Install it (best in its own venv), then:

```bash
llmcmd --backend vllm -m Qwen/Qwen3-32B --ctx 128k     # starts `vllm serve` if none is running
llmcmd --backend vllm --host http://gpu-box:8000       # or use one that is already running
llmcmd --stop-server                                   # vLLM keeps running between sessions; this ends it
```

If `vllm` isn't on your PATH, point llmcmd at it: `export LLMCMD_VLLM=/opt/vllm/.venv/bin/vllm`. A vLLM server in the hosts file gets `type = "vllm"`. See [Using vLLM](../README.md#using-vllm) for the details.

**Using KiCad and other MCP servers**

If a program has an MCP server (KiCad, a database, your issue tracker), llmcmd's model can use it. Put the servers in `~/.llmcmd/mcp.json` (the same format as Claude Desktop's), or reuse Claude Desktop's: `llmcmd --mcp-config claude-desktop`. Then just ask: "add a 10k pull-up on the reset line and run ERC". Tools that change things ask first. `/mcp` shows the servers; `/mcp off NAME` switches one off, which helps smaller models choose the right tool. Details: [MCP servers](../README.md#mcp-servers-kicad-and-others).

**Asking by voice (Siri)**

On a Mac, the Siri app in [`mac/`](../mac/README.md) lets you say “Hey Siri, ask llmcmd about yoyo” and hear your own model's answer. Build it once with `mac/build.sh` (needs Xcode), then add your project folders in its menu bar window. By voice, llmcmd only reads and searches unless you allow more. Without the app, `llmcmd --voice "question"` prints just the short answer, for your own scripts and shortcuts.

## 11. Cheat sheet

**Keys**

| Key | Action |
|---|---|
| Enter | Send |
| `\` + Enter | New line in the input |
| ↑ / ↓ | Earlier inputs (also from past sessions) |
| Esc | Stop the model, or a running command |
| Mouse drag | Mark text (Ctrl-C copies it) |
| Ctrl-C | Copy the marked text, or stop if nothing is marked |
| F2 | Select mode: your terminal's own marking and Cmd-C |
| PgUp / PgDn, wheel | Scroll |
| Ctrl-D | Quit |

**Commands**

| Command | Action |
|---|---|
| `/help` | Show help |
| `/model`, `/model <name>` | Switch model (list, or directly) |
| `/models` | List installed models |
| `/copy`, `/copy all` | Copy the last answer, or everything |
| `/select` | Toggle select mode |
| `/tasks` | Show the model's plan and progress |
| `/planbox` | Hide or show the plan box (remembered) |
| `/plan`, `/resume` | Show the plan saved on disk, or continue an unfinished one after a restart |
| `/clear` | New conversation (context reset; restarting llmcmd does the same) |
| `/tools` | What the model can do |
| `/perms`, `/reset-perms` | Show or forget approvals |
| `/verbose` | Statistics box (speed, context use, tokens) and full tool output: on by default, toggle is remembered |
| `/ctx 256k` | Set the context size from inside llmcmd (remembered; `/ctx default` follows the model) |
| `/mcp` | Show the MCP servers; `/mcp off kicad` / `/mcp on kicad` switches one off or on |
| `/think max` | Let the model think as hard as it can (`off`, `low`, `medium`, `high`, `max`, or `default`) |
| `/context drop` | Delete old messages when the context fills up, instead of compacting them (`/context compact` switches back) |
| `/context step` | Delete each plan step's tool calls and outputs as soon as the step is done |
| `/exit` | Quit |

**Useful options**

| Option | Meaning |
|---|---|
| `-m MODEL` | Use this model, without asking |
| `-r DIR` | Work on another folder |
| `--ctx N` | Context size (bigger is better for big jobs) |
| `--remote NAME` | Work on a machine from the hosts file, over SSH |
| `--server NAME` | Use an Ollama server from the hosts file |
| `--once` | Answer and exit |
| `-y` | Don't ask for permissions |
| `--no-mouse` | Start in select mode |
| `--plain` | Classic scrolling chat |
| `--no-verbose` | Verbose mode off for this run (it's on by default) |
| `--no-start` | Don't start `ollama serve` automatically |
| `--think max` | How hard the model thinks before answering |
| `--context-mode drop` | Delete old messages instead of compacting them |

---

Stuck? See [Troubleshooting](../README.md#troubleshooting) in the README, or [open an issue](https://github.com/0xDEEDEE/llmcmd/issues).
