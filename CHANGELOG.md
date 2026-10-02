# Changelog

All notable changes to llmcmd are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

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

[0.1.0]: https://github.com/0xDEEDEE/llmcmd/releases/tag/v0.1.0
