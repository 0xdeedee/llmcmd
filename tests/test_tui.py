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
        # marking only marks: nothing reaches the clipboard on its own (over SSH that would be
        # the clipboard of the machine you sit at), just a hint
        assert copied == []
        await pilot.pause(0.2)
        assert any("Ctrl-C copies" in str(n.message) for n in app._notifications)
        await pilot.press("ctrl+c")                 # Ctrl-C copies, instead of interrupting
        assert copied == [selected] and not app.busy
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


async def test_bottom_line_shows_task_progress(fake_ollama, workspace):
    def plan(*st):
        return [{"title": t, "status": s} for t, s in zip(["Scan the code", "Write notes", "Run tests"], st)]

    def script(req, n):
        steps = [
            {"tool_calls": [call("update_tasks", tasks=plan("done", "in_progress", "pending"))]},
            {"tool_calls": [call("update_tasks", tasks=plan("done", "done", "done"))]},
            {"content": "Finished."},
        ]
        return steps[n]

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    app.show_plan_box = False                       # without the plan box, the plan goes into the chat
    seen = []
    orig = app.set_tasks

    def spy(tasks):
        orig(tasks)
        seen.append(app.query_one("#frame").border_subtitle)
    app.set_tasks = spy
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.2)
        await type_text(pilot, "do the job")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        assert "task 1 of 3 completed · now: Write notes" in seen[0]
        assert "task 3 of 3 completed" in seen[-1]
        bottom = app.query_one("#frame").border_subtitle
        assert "task 3 of 3 completed" in bottom and "ready" in bottom
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "▣ Plan" in chat and "Write notes" in chat and "update_tasks" not in chat
        await type_text(pilot, "/tasks")
        await pilot.press("enter")
        await pilot.pause(0.1)
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "✓ Run tests" in chat
        await pilot.press("ctrl+d")


async def test_verbose_shows_statistics_box_top_right(fake_ollama, workspace):
    real = {"eval_count": 420, "eval_duration": 10e9, "prompt_eval_count": 3000,
            "prompt_eval_duration": 6e9, "load_duration": 2e9}

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("list_dir", path=".")], "_stats": real}
        return {"content": "Done.", "_stats": real}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause(0.2)
        box = app.query_one("#stats")
        assert not box.display                         # hidden unless verbose
        await type_text(pilot, "/verbose")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert box.display and "waiting for a reply" in str(box.render())
        await type_text(pilot, "go")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        await pilot.pause(0.1)
        text = str(box.render())
        assert "42.0 tok/s" in text and "read 500/s" in text           # 420/10s, 3000/6s
        assert "in 5.9K · out 840" in text and "rounds  2 · tools 1" in text   # 6000 / 1024
        assert "/ 16K" in text and "first token" in text                        # 16384 / 1024
        assert len(text.splitlines()) == 5
        frame, log = app.query_one("#frame"), app.query_one("#log")
        # top-right corner, floating over the chat without taking space from it
        assert frame.region.right - 4 <= box.region.right < frame.region.right and box.region.y == frame.region.y + 1
        assert log.region.width > box.region.width * 2 and log.region.y == box.region.y
        assert "tok/s" not in "\n".join(str(w.render()) for w in app.query("#log Static"))  # not duplicated in chat
        await type_text(pilot, "/verbose")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert not box.display
        await pilot.press("ctrl+d")


async def test_selected_model_is_loaded_right_away(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    app, agent = make_app(server.url, workspace)               # no model yet: the picker opens
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.3)
        await pilot.press("2")                                  # pick qwen3:32b
        for _ in range(60):
            await pilot.pause(0.05)
            if server.load_requests and not app._preloading:
                break
        assert server.load_requests[0]["model"] == "qwen3:32b"
        assert server.load_requests[0]["options"] == {"num_ctx": 16384}
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "qwen3:32b loaded" in chat
        await type_text(pilot, "/model gpt-oss")                # switching loads the new one too
        await pilot.press("enter")
        for _ in range(60):
            await pilot.pause(0.05)
            if len(server.load_requests) == 2 and not app._preloading:
                break
        assert server.load_requests[1]["model"] == "gpt-oss:20b"
        await pilot.press("ctrl+d")


async def test_context_command_switches_and_remembers(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.2)
        assert agent.context_mode == "compact"
        await type_text(pilot, "/context drop")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert agent.context_mode == "drop"
        assert cli._load_config()["context_mode"] == "drop"
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "deleted outright" in chat
        await type_text(pilot, "/context bogus")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert agent.context_mode == "drop"
        await pilot.press("ctrl+d")


async def test_unfinished_plan_is_offered_and_resumed(fake_ollama, workspace):
    from llmcmd.plan import PlanStore
    PlanStore(workspace / ".llmcmd").save({
        "request": "Port the firmware to the new board", "model": "qwen3:32b", "status": "stopped",
        "started": "2026-10-10 20:00:00", "changed_files": ["src/board.h"],
        "tasks": [{"title": "Update pin map", "status": "done"},
                  {"title": "Fix clock setup", "status": "in_progress"}]})

    def script(req, n):
        if n == 0:
            assert "Port the firmware" in req["messages"][-1]["content"]
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "Update pin map", "status": "done"},
                                                                {"title": "Fix clock setup", "status": "done"}])]}
        return {"content": "Resumed and finished."}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause(0.3)
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "Unfinished plan" in chat and "1 of 2 steps done" in chat
        await type_text(pilot, "/resume")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        assert agent.saved_plan()["status"] == "finished"
        assert "task 2 of 2 completed" in app.query_one("#frame").border_subtitle
        assert "earlier plan" not in str(app.query_one("#plantext").render())   # resumed: the same plan
        await type_text(pilot, "/plan")
        await pilot.press("enter")
        await pilot.pause(0.1)
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "Plan (finished, 2 of 2 done" in chat
        await pilot.press("ctrl+d")


async def test_plan_box_shows_last_plan_under_the_stats(fake_ollama, workspace):
    steps = ["Read src/main.c", "Create led module", "Create uart module", "Add tests", "Update README"]

    def plan(*st):
        return [{"title": t, "status": s} for t, s in zip(steps, st)]

    seen = {}

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "in_progress", "pending",
                                                                    "pending", "pending"))]}
        if n == 1:
            seen["mid"] = str(app.query_one("#plantext").render())
            return {"tool_calls": [call("update_tasks", tasks=plan(*["done"] * 5))]}
        return {"content": "Done."}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    agent.verbose = True
    async with app.run_test(size=(130, 34)) as pilot:
        await pilot.pause(0.2)
        box, stats, log = app.query_one("#planbox"), app.query_one("#stats"), app.query_one("#log")
        assert not box.display                                   # no plan yet
        await type_text(pilot, "Split src/main.c into modules with tests and docs")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        await pilot.pause(0.1)
        mid = seen["mid"]
        assert "Split src/main.c" in mid
        assert "✓ Read src/main.c" in mid and "▸ Create led module" in mid and "· Update README" in mid
        assert box.display and str(box.border_title).strip() == "plan ✓"
        bar = str(app.query_one("#planbar").render())
        assert bar.startswith("all steps done") and bar.endswith("100%") and "░" not in bar
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "▣ Plan" not in chat                              # the box shows it; no copy in the chat
        # directly under the statistics box, same right edge, down to the bottom of the chat
        assert box.region.y == stats.region.bottom and box.region.right == stats.region.right
        assert box.region.bottom == log.region.bottom
        assert log.region.width - log.content_region.width >= box.region.width   # chat keeps clear of it
        # the last plan stays after a later request without one
        await type_text(pilot, "thanks")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        assert box.display and "Update README" in str(app.query_one("#plantext").render())
        await type_text(pilot, "/planbox")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert not box.display and cli._load_config()["plan_box"] is False
        assert log.region.width == log.content_region.width + 1 or log.content_region.width > 100
        await pilot.press("ctrl+d")


async def test_plan_box_shows_saved_plan_at_startup_and_hides_when_narrow(fake_ollama, workspace):
    from llmcmd.plan import PlanStore
    PlanStore(workspace / ".llmcmd").save({
        "request": "Port the firmware", "status": "stopped", "started": "x", "changed_files": [],
        "tasks": [{"title": f"Step {i}", "status": "done" if i < 9 else "in_progress" if i == 9 else "pending"}
                  for i in range(40)]})
    server = fake_ollama(lambda req, n: {"content": "ok"})
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.2)
        box = app.query_one("#planbox")
        text = str(app.query_one("#plantext").render())
        assert box.display and str(box.border_title).strip() == "plan 9/40"
        assert "▸ Step 9" in text and "· Step 39" in text and "✓ Step 0" in text   # every step, no trimming
        log, scroll = app.query_one("#log"), app.query_one("#planscroll")
        # full height: from the top of the chat area down to its bottom
        assert box.region.y == log.region.y and box.region.bottom == log.region.bottom
        assert "wheel scrolls" in str(box.border_subtitle)
        # the bar is about the running step (10 of 40), not the whole plan; no estimate yet, idle
        head, bar = str(app.query_one("#planbar").render()).splitlines()
        assert head == "step 10/40" and "█" not in bar and bar.endswith("–")
        # scrolled so the running step is in view, with a couple of done steps above it
        line = 9 + 1                                               # the request line comes first
        assert scroll.max_scroll_y > 0 and scroll.scroll_y > 0
        assert scroll.scroll_y <= line - 2 < line < scroll.scroll_y + scroll.size.height
        before = scroll.scroll_y
        from textual import events
        for _ in range(3):                                         # three clicks of the mouse wheel
            await pilot._post_mouse_events([events.MouseScrollUp], scroll, offset=(5, 5))
        await pilot.pause(0.3)
        assert scroll.scroll_y < before                            # the mouse wheel scrolls it
        # a growing input box makes the chat shorter, and the plan box follows
        tall = log.region.height
        await type_text(pilot, "word " * 60)
        await pilot.pause(0.3)
        assert box.region.bottom == log.region.bottom and log.region.height < tall
        app.query_one("#prompt").value = ""
        await pilot.pause(0.3)
        assert box.region.bottom == log.region.bottom
        await pilot.resize_terminal(80, 34)
        await pilot.pause(0.2)
        assert not box.display
        await pilot.press("ctrl+d")


async def test_step_bar_shows_progress_of_the_running_step(fake_ollama, workspace):
    seen = {}

    def plan(*st):
        return [{"title": t, "status": s} for t, s in zip(["Scan", "Convert files", "Test"], st)]

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "in_progress", "pending"))]}
        if n == 1:
            seen["working"] = str(app.query_one("#planbar").render())
            return {"tool_calls": [call("step_progress", percent=40, note="2 of 5 files")]}
        if n == 2:
            seen["forty"] = str(app.query_one("#planbar").render())
            seen["chat"] = "\n".join(str(w.render()) for w in app.query("#log Static"))
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "done", "in_progress"))]}
        if n == 3:
            seen["next"] = str(app.query_one("#planbar").render())
        return {"content": "ok"}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(130, 34)) as pilot:
        await pilot.pause(0.2)
        await type_text(pilot, "convert the files")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        head, bar = seen["working"].splitlines()
        assert head == "step 2/3" and bar.endswith("…") and "█" in bar      # working, no estimate: sliding block
        head, bar = seen["forty"].splitlines()
        assert head == "step 2/3 · 2 of 5 files" and bar.endswith("  40%")
        assert bar.count("█") == round((36 - len("  40%")) * 0.4)
        assert "step_progress" not in seen["chat"]                          # bookkeeping, not a tool line
        head, bar = seen["next"].splitlines()
        assert head == "step 3/3" and "40%" not in bar                      # a new step starts from nothing
        assert "(40%" not in (workspace / ".llmcmd" / "plan.md").read_text()  # only while it was running
        await pilot.press("ctrl+d")


async def test_new_plan_goes_on_top_of_the_older_one_with_a_separator(fake_ollama, workspace):
    from llmcmd.plan import PlanStore
    PlanStore(workspace / ".llmcmd").save({
        "request": "Old job", "status": "finished", "started": "2026-10-10 20:00:00", "changed_files": [],
        "tasks": [{"title": "Old step A", "status": "done"}, {"title": "Old step B", "status": "done"}]})

    def plan(title, *st):
        return [{"title": f"{title} {i}", "status": s} for i, s in enumerate(st, 1)]

    def script(req, n):
        steps = [
            {"tool_calls": [call("update_tasks", tasks=plan("New", "in_progress", "pending"))]},
            {"tool_calls": [call("update_tasks", tasks=plan("New", "done", "in_progress"))]},   # same plan
            {"content": "ok"},
            {"tool_calls": [call("update_tasks", tasks=plan("Third", "in_progress"))]},
            {"content": "ok"},
        ]
        return steps[n]

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(130, 40)) as pilot:
        await pilot.pause(0.2)
        text = lambda: str(app.query_one("#plantext").render())
        assert "earlier plan" not in text() and "Old step A" in text()
        await type_text(pilot, "New job " + "with several parts " * 12)
        await pilot.press("enter")
        await wait_idle(pilot, app)
        lines = text().splitlines()
        sep = next(i for i, l in enumerate(lines) if "earlier plan" in l)
        assert lines[0].startswith("New job") and "✓ New 1" in lines[1] and "▸ New 2" in lines[2]
        assert lines[sep].startswith("── earlier plan 2/2 ") and lines[sep].endswith("─")
        assert lines[sep + 1] == "Old job" and "✓ Old step A" in lines[sep + 2]
        assert text().count("earlier plan") == 1                   # one plan, updated twice: one separator
        assert str(app.query_one("#planbox").border_title).strip() == "plan 1/2"   # title: the new plan
        await type_text(pilot, "Third job " + "with several parts " * 12)
        await pilot.press("enter")
        await wait_idle(pilot, app)
        lines = text().splitlines()
        firsts = [lines[i + 1] for i, l in enumerate(lines) if "earlier plan" in l]
        assert lines[0].startswith("Third job") and firsts[0].startswith("New job") and firsts[1] == "Old job"
        await pilot.press("ctrl+d")


async def test_confirmation_step_turns_green_when_the_user_answers(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "Do the work", "status": "done"},
                                                               {"title": "Get user approval", "status": "pending"}])]}
        if n == 1:
            return {"content": "Done. Do you approve?"}
        return {"content": "Thanks!"}

    server = fake_ollama(script)
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(130, 34)) as pilot:
        await pilot.pause(0.2)
        await type_text(pilot, "do it")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        assert "· Get user approval" in str(app.query_one("#plantext").render())
        await type_text(pilot, "yes")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        text = app.query_one("#plantext").render()
        assert "✓ Get user approval" in str(text)
        assert any(s.style and "green" in str(s.style) for s in text.spans
                   if str(text)[s.start:s.end] == "✓ Get user approval")
        assert str(app.query_one("#planbox").border_title).strip() == "plan ✓"
        await pilot.press("ctrl+d")


async def test_think_command_sets_and_remembers_the_level(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    agent.verbose = True
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.2)
        await type_text(pilot, "/think max")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert agent.think == "max" and cli._load_config()["think"] == "max"
        assert "think max" in str(app.query_one("#stats").border_title)
        await type_text(pilot, "hello")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        assert server.requests[-1]["think"] == "max"
        await type_text(pilot, "/think default")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert agent.think is None and cli._load_config()["think"] is None
        await pilot.press("ctrl+d")


async def test_startup_shows_the_project_instructions_file(fake_ollama, workspace):
    (workspace / "LLMCMD.md").write_text("Use 4-space indents.\n")
    server = fake_ollama(lambda req, n: {"content": "ok"})
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause(0.3)
        chat = "\n".join(str(w.render()) for w in app.query("#log Static"))
        assert "Project instructions: LLMCMD.md (1 lines)" in chat
        await pilot.press("ctrl+d")


async def test_ctx_command_changes_and_remembers_the_context_size(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    server.loaded = ["qwen3:32b"]                        # already in memory with the old size
    app, agent = make_app(server.url, workspace, model="qwen3:32b")
    agent.verbose = True
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.3)
        await type_text(pilot, "/ctx 256k")
        await pilot.press("enter")
        for _ in range(60):
            await pilot.pause(0.05)
            if server.load_requests and not app._preloading:
                break
        assert agent.num_ctx == 262144 and agent.ctx_source == "/ctx"
        assert cli._load_config()["ctx"] == 262144
        assert server.load_requests[-1]["options"] == {"num_ctx": 262144}   # reloaded with the new size
        assert "/ 256K" in str(app.query_one("#stats").render())
        await type_text(pilot, "hi")
        await pilot.press("enter")
        await wait_idle(pilot, app)
        assert server.requests[-1]["options"] == {"num_ctx": 262144}
        await type_text(pilot, "/ctx nonsense")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert agent.num_ctx == 262144
        await type_text(pilot, "/ctx default")
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert agent.fixed_ctx is None and agent.num_ctx == 16384 and cli._load_config()["ctx"] is None
        await pilot.press("ctrl+d")
