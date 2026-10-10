"""Larger requests get a plan that is saved to disk, kept current, and can be resumed later."""

import json

from conftest import call
from test_agent import make_agent

from llmcmd import ui
from llmcmd.agent import PLAN_HINT, PLAN_NUDGE

BIG = "Refactor the project: " + "split main.c into modules, add tests for each, update the README. " * 3


def plan(*st):
    return [{"title": t, "status": s} for t, s in zip(["Split main.c", "Add tests", "Update README"], st)]


def test_big_request_plan_is_saved_and_kept_current(fake_ollama, workspace):
    seen = []

    def script(req, n):
        if n == 0:
            assert req["messages"][-1]["content"].endswith(PLAN_HINT)
            return {"tool_calls": [call("update_tasks", tasks=plan("in_progress", "pending", "pending"))]}
        if n == 1:
            seen.append(json.loads((workspace / ".llmcmd" / "plan.json").read_text()))
            return {"tool_calls": [call("write_file", path="src/led.c", content="// led\n"),
                                   call("update_tasks", tasks=plan("done", "in_progress", "pending"))]}
        if n == 2:
            seen.append(json.loads((workspace / ".llmcmd" / "plan.json").read_text()))
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "done", "done"))]}
        return {"content": "All done."}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    assert [t["status"] for t in seen[0]["tasks"]] == ["in_progress", "pending", "pending"]
    assert seen[1]["changed_files"] == ["src/led.c"] and seen[1]["tasks"][0]["status"] == "done"
    final = agent.saved_plan()
    assert final["request"] == BIG and final["status"] == "finished"
    md = (workspace / ".llmcmd" / "plan.md").read_text()
    assert "- [x] Update README" in md and "src/led.c" in md and "finished · 3 of 3" in md
    assert ui.plan_notice(final) is None                     # nothing to resume


def test_model_is_reminded_once_if_it_skips_the_plan(fake_ollama, workspace):
    def script(req, n):
        if n < 3:
            return {"tool_calls": [call("list_dir", path=".")]}
        return {"content": "done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    nudges = [m for m in server.requests[-1]["messages"] if m["content"] == PLAN_NUDGE]
    assert len(nudges) == 1


def test_small_request_or_plan_min_zero_gets_no_plan(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    agent, sink = make_agent(server.url, workspace)
    agent.ask("what's in src?")
    agent.plan_min = 0
    agent.ask(BIG)
    assert not any(PLAN_HINT in (m.get("content") or "") for r in server.requests for m in r["messages"])
    assert agent.saved_plan() is None and not (workspace / ".llmcmd" / "plan.md").exists()


def test_unfinished_plan_is_resumed_in_a_new_session(fake_ollama, workspace):
    def first(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "in_progress", "pending")),
                                   call("write_file", path="src/led.c", content="// led\n")]}
        return {"content": "stopping here"}

    server = fake_ollama(first)
    agent, _ = make_agent(server.url, workspace)
    agent.ask(BIG)
    saved = agent.saved_plan()
    assert saved["status"] == "stopped"
    note = ui.plan_notice(saved)
    assert "1 of 3 steps done" in note and "/resume" in note

    # a brand-new session (restart): no memory, only the files on disk
    def second(req, n):
        if n == 0:
            text = req["messages"][-1]["content"]
            assert "Refactor the project" in text and "[x] Split main.c" in text
            assert "[>] Add tests" in text and "src/led.c" in text
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "done", "done"))]}
        return {"content": "finished"}

    server2 = fake_ollama(second)
    agent2, sink2 = make_agent(server2.url, workspace)
    assert agent2.resume() == "finished"
    after = agent2.saved_plan()
    assert after["status"] == "finished" and after["request"] == BIG
    assert after["changed_files"] == ["src/led.c"]          # carried over from the first session
    assert "Nothing" not in ui.plan_view(after, agent2.plans.md)
