"""End-to-end tests of the framed UI, driven headlessly through Textual's pilot."""

from conftest import call

from llmcmd import cli
from llmcmd.agent import Agent
from llmcmd.ollama_client import OllamaClient
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace
from llmcmd.tui import LlmcmdApp, PromptArea


def make_app(url, root, model="", auto_approve=False):
    client = OllamaClient(url)
    ws = Workspace(root)
    agent = Agent(client, model, ws, Permissions(ws.state_dir(), auto_approve=auto_approve), num_ctx=16384)
    return LlmcmdApp(agent, client, None, cli._load_config, cli._save_config), agent


async def type_text(pilot, text):
    pilot.app.query_one("#prompt", PromptArea).insert(text)
    await pilot.pause()


async def wait_idle(pilot, app, timeout=10.0):
    import asyncio
    for _ in range(int(timeout / 0.05)):
        await pilot.pause(0.05)
        if not app.busy:
            return
    raise AssertionError("agent did not finish")


async def test_pick_model_ask_and_approve(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("write_file", path="notes.md", content="# notes\n")]}
        return {"content": "## Done\n\nWrote **notes.md**."}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace)
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause(0.3)
        await pilot.press("2")                      # model picker: pick #2 by number
        await pilot.pause(0.2)
        assert agent.model == "qwen3:32b"           # list is sorted: gpt-oss, qwen3
        await type_text(pilot, "write notes")
        await pilot.press("enter")
        for _ in range(60):                         # wait for the permission dialog
            await pilot.pause(0.05)
            if app.screen.__class__.__name__ == "PermissionScreen":
                break
        await pilot.press("y")
        await wait_idle(pilot, app)
        assert (workspace / "notes.md").read_text() == "# notes\n"
        assert "write_file" in agent.perms.approved
        await pilot.press("ctrl+d")


async def test_every_chat_line_is_selectable(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("list_dir", path=".")]}
        return {"content": "## Projects\n\n- **src**: C code\n\nThat's all."}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b", auto_approve=True)
    copied = []
    app.copy_to_clipboard = copied.append
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause(0.2)
        await type_text(pilot, "scan")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        await pilot.pause(0.3)
        log = app.query_one("#log")
        await pilot.mouse_down(log, offset=(0, 0))
        await pilot.hover(log, offset=(95, 25))
        await pilot.mouse_up(log, offset=(95, 25))
        await pilot.pause(0.2)
        selected = app.screen.get_selected_text() or ""
        for part in ["$> scan", "▸ list_dir", "✓ .git/", "◆ qwen3:32b", "Projects", "C code", "That's all."]:
            assert part in selected, part
        # copy-on-select: releasing the mouse already put it on the clipboard
        assert copied == [selected]
        await pilot.press("ctrl+c")                 # Ctrl-C also copies, instead of interrupting
        assert copied[-1] == selected and not app.busy
        # a plain click (no selection) copies nothing more
        n = len(copied)
        await pilot.click(log, offset=(2, 20))
        await pilot.pause(0.2)
        assert len(copied) == n
        await pilot.press("ctrl+d")


async def test_input_grows_and_backslash_makes_newline(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause(0.2)
        box = app.query_one("#prompt", PromptArea)
        await type_text(pilot, "word " * 40)
        assert box.size.height > 1                  # wrapped onto several lines
        box.value = ""
        await type_text(pilot, "one\\")
        await pilot.press("enter")
        await type_text(pilot, "two")
        assert box.text == "one\ntwo"
        await pilot.press("ctrl+d")


async def test_select_mode_releases_mouse_and_copy_command(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "Line one of the reply.\n\nLine two."})
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    copied = []
    app.copy_to_clipboard = copied.append
    calls = []
    async with app.run_test(size=(100, 30)) as pilot:
        # the headless test driver has no real terminal; record the mouse switches instead
        app._driver._disable_mouse_support = lambda: calls.append("off")
        app._driver._enable_mouse_support = lambda: calls.append("on")
        await pilot.pause(0.2)
        await pilot.press("f2")
        assert app.select_mode and calls == ["off"]
        assert "SELECT MODE" in app.query_one("#frame").border_subtitle
        await pilot.press("f2")
        assert not app.select_mode and calls == ["off", "on"]

        await type_text(pilot, "hello")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        await type_text(pilot, "/copy")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert copied[-1] == "Line one of the reply.\n\nLine two."
        await type_text(pilot, "/copy all")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert "$> hello" in copied[-1] and "Line two." in copied[-1]
        await pilot.press("ctrl+d")
