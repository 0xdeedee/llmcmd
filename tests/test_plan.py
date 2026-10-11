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


def steps12(done):
    return [{"title": f"Convert driver {i}", "status": "done" if i <= done else "pending"} for i in range(1, 13)]


def test_resumed_plan_keeps_finished_steps_when_the_model_sends_only_the_rest(fake_ollama, workspace):
    from llmcmd.plan import PlanStore
    PlanStore(workspace / ".llmcmd").save({"request": "Convert all 12 drivers", "status": "interrupted",
                                           "started": "x", "changed_files": [], "tasks": steps12(4)})
    results = []

    def script(req, n):
        if n > 0:
            results.append(req["messages"][-1]["content"])
        if n == 0:   # after a restart the model only lists what's left
            rest = [{"title": f"Convert driver {i}", "status": "in_progress" if i == 5 else "pending"}
                    for i in range(5, 13)]
            return {"tool_calls": [call("update_tasks", tasks=rest)]}
        return {"content": "working on it"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.resume()
    assert len(agent.tasks) == 12
    assert [t["status"] for t in agent.tasks[:5]] == ["done"] * 4 + ["in_progress"]
    saved = agent.saved_plan()
    assert len(saved["tasks"]) == 12 and sum(t["status"] == "done" for t in saved["tasks"]) == 4
    assert "- [x] Convert driver 1" in (workspace / ".llmcmd" / "plan.md").read_text()
    assert "kept" not in results[0]                      # only finished steps were left out: nothing to nag


def test_merge_never_unfinishes_keeps_left_out_steps_and_inserts_new_ones():
    from llmcmd.agent import _merge_plan
    old = [{"title": "Read the code", "status": "done"},
           {"title": "Write the parser", "status": "in_progress"},
           {"title": "Add tests", "status": "pending"},
           {"title": "Update the README", "status": "pending"}]
    new = [{"title": "Read the code", "status": "pending"},          # can't un-finish
           {"title": "Write the parser.", "status": "done"},        # small rewording still matches
           {"title": "Fix the build", "status": "in_progress"},      # new step, goes after the parser
           {"title": "Update README", "status": "pending"}]         # reworded; "Add tests" left out
    merged, kept = _merge_plan(old, new)
    assert [(t["title"], t["status"]) for t in merged] == [
        ("Read the code", "done"), ("Write the parser", "done"), ("Fix the build", "in_progress"),
        ("Add tests", "pending"), ("Update the README", "pending")]
    assert kept == ["Add tests"]


def test_left_out_unfinished_step_is_kept_and_the_model_is_told(fake_ollama, workspace):
    told = []

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "A", "status": "in_progress"},
                                                               {"title": "B", "status": "pending"}])]}
        if n == 1:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "A", "status": "done"}])]}
        told.append(req["messages"][-1]["content"])
        return {"content": "ok"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    assert [t["title"] for t in agent.tasks] == ["A", "B"] and agent.tasks[1]["status"] == "pending"
    assert "kept in the plan" in told[0] and "B" in told[0]


def test_a_new_larger_request_starts_a_fresh_plan(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=steps12(4))]}
        if n == 2:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "Other job", "status": "in_progress"}])]}
        return {"content": "ok"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    assert len(agent.tasks) == 12
    agent.ask("Something completely different: " + "rewrite the docs in the docs folder. " * 6)
    assert [t["title"] for t in agent.tasks] == ["Other job"]
    assert agent.saved_plan()["request"].startswith("Something completely different")


def test_step_progress_needs_a_running_step_and_survives_list_updates(fake_ollama, workspace):
    results = []

    def script(req, n):
        if n == 1:
            results.extend(m["content"] for m in req["messages"] if m["role"] == "tool")
        if n == 0:
            return {"tool_calls": [call("step_progress", percent=50)]}            # no plan yet
        if n == 1:
            return {"tool_calls": [call("update_tasks", tasks=plan("in_progress", "pending", "pending")),
                                   call("step_progress", percent=30, note="1 of 3")]}
        if n == 2:   # a list update that doesn't mention progress keeps the estimate
            return {"tool_calls": [call("update_tasks", tasks=plan("in_progress", "pending", "pending"))]}
        return {"content": "ok"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    assert results[0].startswith("Error: no step is in progress")
    assert agent.tasks[0]["progress"] == 30 and agent.tasks[0]["note"] == "1 of 3"
    assert "- [>] Split main.c (30%, 1 of 3)" in (workspace / ".llmcmd" / "plan.md").read_text()


def confirm_plan(*st):
    return [{"title": t, "status": s} for t, s in
            zip(["Write the parser", "Add tests", "Ask the user to confirm the changes"], st)]


def test_users_reply_closes_the_confirmation_step(fake_ollama, workspace):
    seen = []

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=confirm_plan("done", "done", "in_progress"))]}
        if n == 1:
            return {"content": "Parser and tests are done. Shall I keep these changes?"}
        seen.append(req["messages"][-1]["content"])
        return {"content": "Great, keeping them."}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    assert agent.tasks[2]["status"] == "in_progress"          # waiting for the user
    assert agent.saved_plan()["status"] != "finished"
    agent.ask("no, but fine")                                   # any answer settles it
    saved = agent.saved_plan()
    assert saved["status"] == "finished" and all(t["status"] == "done" for t in saved["tasks"])
    assert '"Ask the user to confirm the changes", which is now marked done' in seen[0]
    assert "- [x] Ask the user to confirm the changes" in (workspace / ".llmcmd" / "plan.md").read_text()


def test_reply_does_not_close_steps_that_still_need_work(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=confirm_plan("done", "in_progress", "pending"))]}
        return {"content": "Stopping here for now."}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask(BIG)
    agent.ask("ok")
    assert [t["status"] for t in agent.tasks] == ["done", "in_progress", "pending"]
    assert not any("now marked done" in (m.get("content") or "") for m in server.requests[-1]["messages"])
