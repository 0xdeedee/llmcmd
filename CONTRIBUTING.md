# Contributing to llmcmd

Thanks for your interest! Bug reports, ideas and pull requests are all welcome.

## Reporting a bug

Open an issue and include:

- what you typed, what you expected, and what happened
- the output of `llmcmd --version`, `python3 --version` and `ollama --version`
- the model you used, since tool-calling behavior differs a lot between models
- a run with `-v` if the problem involves tool calls

## Development setup

```bash
git clone https://github.com/0xDEEDEE/llmcmd.git
cd llmcmd
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests don't need Ollama or a second machine. They start a small fake Ollama server and an SSH server in-process.

## Guidelines

- **Keep dependencies minimal.** The core (agent, tools, Ollama client) uses only the standard library. Textual is the only required runtime dependency; paramiko is optional and only imported for `--remote`.
- **Every new tool must stay inside the workspace.** Resolve paths with `Workspace.resolve()` and give the tool the right kind: `read`, `write` or `exec`.
- **Both UIs share the agent through the `Sink` interface** in `ui.py`. If the agent needs to show something new, add a method there and implement it in `ConsoleSink` (plain mode) and `TuiSink` (framed mode).
- **Add or update tests** in `tests/` for behavior changes.
- **Update `CHANGELOG.md`** under an "Unreleased" heading.

## Releasing (maintainers)

1. Bump `__version__` in `llmcmd/__init__.py` and add a section to `CHANGELOG.md`.
2. Run `pytest`, then `python -m build`, then `twine check dist/*`.
3. Tag the release (`git tag v0.x.y && git push --tags`) and upload it (`twine upload dist/*`).
