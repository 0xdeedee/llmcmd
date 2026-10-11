import threading

from conftest import call

from llmcmd import ui
from llmcmd.agent import Agent
from llmcmd.ollama_client import OllamaClient
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace


class RecordingSink(ui.Sink):
    def __init__(self):
        self.events = []
        self.text = ""

    def reply_token(self, text):
        self.text += text

    def tool_call(self, name, args):
        self.events.append(("call", name))

    def tool_ok(self, summary, full):
        self.events.append(("ok", summary))

    def tool_fail(self, message):
        self.events.append(("fail", message))

    def notice(self, message, style="dim"):
        self.events.append(("notice", message))


def make_agent(url, root, **kw):
    ws = Workspace(root)
    sink = RecordingSink()
    agent = Agent(OllamaClient(url), "qwen3:32b", ws, Permissions(ws.state_dir(), auto_approve=True), sink=sink, **kw)
    return agent, sink


def test_tool_loop_runs_until_model_answers(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("search_text", query="TODO")]}
        if n == 1:
            # the tool result must have been sent back to the model
            assert req["messages"][-1]["role"] == "tool"
            assert "src/main.c:2" in req["messages"][-1]["content"]
            return {"tool_calls": [call("write_file", path="TODO.md", content="- blink\n")]}
        return {"content": "Found 1 TODO and wrote TODO.md."}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=16384)
    final = agent.ask("collect the TODOs")
    assert final == "Found 1 TODO and wrote TODO.md."
    assert (workspace / "TODO.md").read_text() == "- blink\n"
    assert [e for e in sink.events if e[0] == "call"] == [("call", "search_text"), ("call", "write_file")]
    assert server.requests[0]["options"] == {"num_ctx": 16384}
    assert {t["function"]["name"] for t in server.requests[0]["tools"]} >= {"read_file", "run_command"}


def test_text_tool_calls_are_executed_and_hidden(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"content": '{"name": "list_dir", "parameters": {"path": "."}}'}
        return {"content": "There is a src folder."}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask("what's here?")
    assert ("call", "list_dir") in sink.events
    assert "{" not in sink.text  # raw JSON was never shown
    assert sink.text == "There is a src folder."


def test_no_step_limit_and_context_stays_bounded(fake_ollama, workspace):
    """200 rounds of reading big files must finish, keep the task, and fit num_ctx."""
    (workspace / "data").mkdir()
    for i in range(10):
        (workspace / "data" / f"f{i}.txt").write_text(f"file {i} " + "x" * 70 + "\n" * 1 + ("line\n" * 250))
    rounds = 200
    num_ctx = 8192

    def script(req, n):
        if n < rounds:
            return {"tool_calls": [call("read_file", path=f"data/f{n % 10}.txt"),
                                   call("write_file", path=f"out/r{n}.txt", content="summary\n" * 60)]}
        return {"content": "all done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=num_ctx)
    assert agent.ask("process every file") == "all done"
    assert len(list((workspace / "out").iterdir())) == rounds
    budget_chars = num_ctx * Agent.CHARS_PER_TOKEN
    for req in server.requests:
        users = [m for m in req["messages"] if m["role"] == "user"]
        assert users and users[0]["content"] == "process every file"   # task never dropped
        size = sum(len(m.get("content") or "") + len(str(m.get("tool_calls", ""))) for m in req["messages"])
        assert size < budget_chars
    assert any("progress note" in m["content"] for m in server.requests[-1]["messages"] if m["role"] == "system")


def test_cancel_stops_the_loop(fake_ollama, workspace):
    agent = None

    def script(req, n):
        agent.cancel.set()  # user presses Esc while the model is answering
        return {"tool_calls": [call("write_file", path="should_not_exist.txt", content="x")]}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.ask("do things")
    assert not (workspace / "should_not_exist.txt").exists()
    assert any("interrupted" in e[1] for e in sink.events if e[0] == "notice")


def test_abort_cuts_a_hanging_request(workspace):
    import socket
    import time

    # a server that accepts the connection and then never answers
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    client = OllamaClient(f"http://127.0.0.1:{srv.getsockname()[1]}")
    threading.Timer(0.3, client.abort).start()
    t0 = time.monotonic()
    try:
        client.chat("m", [{"role": "user", "content": "hi"}])
        raise AssertionError("should have been aborted")
    except KeyboardInterrupt:
        pass
    assert time.monotonic() - t0 < 5
    srv.close()


def test_falls_back_to_text_tools_when_server_rejects_native_calls(fake_ollama, workspace):
    """llama.cpp returns HTTP 500 'peg-native format' for some models when `tools` is sent."""
    def script(req, n):
        if "tools" in req:
            return {"_error": (500, "llama-server chat error: map[code:500 message:The model produced output "
                                    "that does not match the expected peg-native format type:server_error]")}
        # text tool mode: tools are described in the system prompt, results come back as user messages
        assert "How to call tools" in req["messages"][0]["content"]
        assert "search_text(" in req["messages"][0]["content"]
        last = req["messages"][-1]
        if last["content"] == "find the TODOs":
            return {"content": 'Let me look.\n{"name": "search_text", "arguments": {"query": "TODO"}}'}
        if last["content"].startswith("Tool result (search_text)"):
            assert "src/main.c:2" in last["content"]
            assert req["messages"][-2]["role"] == "assistant" and '"search_text"' in req["messages"][-2]["content"]
            return {"content": '{"name": "write_file", "arguments": {"path": "TODO.md", "content": "- blink\\n"}}'}
        return {"content": "Wrote TODO.md with 1 item."}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    remembered = []
    agent.on_text_tools = remembered.append
    assert agent.ask("find the TODOs") == "Wrote TODO.md with 1 item."
    assert (workspace / "TODO.md").read_text() == "- blink\n"
    assert remembered == ["qwen3:32b"] and agent.text_tools
    assert any("text tool mode" in e[1] for e in sink.events if e[0] == "notice")
    assert "tools" in server.requests[0] and all("tools" not in r for r in server.requests[1:])
    # roles sent in text mode are only system/user/assistant
    assert {m["role"] for r in server.requests[1:] for m in r["messages"]} <= {"system", "user", "assistant"}


def test_other_server_errors_are_not_swallowed(fake_ollama, workspace):
    import pytest
    from llmcmd.ollama_client import OllamaError
    server = fake_ollama(lambda req, n: {"_error": (500, "out of memory")})
    agent, sink = make_agent(server.url, workspace)
    with pytest.raises(OllamaError, match="out of memory"):
        agent.ask("hi")
    assert not agent.text_tools


def test_task_list_tracks_progress(fake_ollama, workspace):
    plan = lambda *st: [{"title": t, "status": s} for t, s in zip(["Find TODOs", "Write TODO.md", "Check it"], st)]  # noqa: E731

    def script(req, n):
        steps = [
            {"tool_calls": [call("update_tasks", tasks=plan("in_progress", "pending", "pending")),
                            call("search_text", query="TODO")]},
            {"tool_calls": [call("update_tasks", tasks=plan("done", "in_progress", "pending")),
                            call("write_file", path="TODO.md", content="- blink\n")]},
            # models sometimes send the list as a JSON string and use their own status words
            {"tool_calls": [call("update_tasks", tasks=json.dumps(plan("completed", "Completed", "doing")))]},
            {"tool_calls": [call("update_tasks", tasks=plan("done", "done", "done"))]},
            {"content": "All done."},
        ]
        return steps[n]

    import json
    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    seen = []
    sink.tasks_updated = lambda tasks: seen.append((agent.task_progress(), [t["status"] for t in tasks]))
    assert agent.ask("collect the TODOs") == "All done."
    assert [s[0] for s in seen] == [(0, 3, "Find TODOs"), (1, 3, "Write TODO.md"),
                                    (2, 3, "Check it"), (3, 3, None)]
    # the bookkeeping call is not shown as a tool line; real work still is
    assert ("call", "update_tasks") not in sink.events and ("call", "search_text") in sink.events
    # the model gets a short confirmation back
    tool_msgs = [m for m in server.requests[1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == "Task list saved: 0 of 3 done. Current: Find TODOs."
    # the prompt asks for a plan on multi-step work
    assert "update_tasks" in server.requests[0]["messages"][0]["content"]
    # a finished plan is cleared when the next request starts
    server.script = lambda req, n: {"content": "hi"}
    agent.ask("thanks")
    assert agent.tasks == [] and seen[-1] == ((0, 0, None), [])


def test_bad_task_lists_are_reported_to_the_model(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks="not json")]}
        if n == 1:
            assert "must be a list" in req["messages"][-1]["content"]
            return {"tool_calls": [call("update_tasks", tasks=[])]}
        assert "empty" in req["messages"][-1]["content"]
        return {"content": "ok"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    assert agent.ask("x") == "ok" and agent.tasks == []


def test_drop_mode_deletes_old_messages_without_notes(fake_ollama, workspace):
    (workspace / "data").mkdir()
    for i in range(10):
        (workspace / "data" / f"f{i}.txt").write_text(f"line {i}\n" * 300)
    rounds, num_ctx = 120, 8192

    def script(req, n):
        if n == 0:
            return {"content": "answer to the first question " * 20}
        if n <= rounds:
            return {"tool_calls": [call("read_file", path=f"data/f{n % 10}.txt")]}
        return {"content": "all done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=num_ctx)
    agent.ask("first, unrelated question")       # an earlier request that should be forgotten
    agent.context_mode = "drop"
    assert agent.ask("process every file") == "all done"
    budget_chars = num_ctx * Agent.CHARS_PER_TOKEN
    for req in server.requests[1:]:
        msgs = req["messages"]
        assert msgs[0]["role"] == "system"
        assert [m for m in msgs if m["role"] == "user"][-1]["content"] == "process every file"
        assert sum(len(m.get("content") or "") for m in msgs) < budget_chars
        # no stubs or progress notes: what is left is untouched, what is gone is gone
        assert not any("removed to save context" in (m.get("content") or "") for m in msgs)
        assert not any("progress note" in (m.get("content") or "") for m in msgs[1:])
        # every tool result still follows the call it answers
        for i, m in enumerate(msgs):
            if m["role"] == "tool":
                assert msgs[i - 1]["role"] in ("assistant", "tool")
    last = server.requests[-1]["messages"]
    assert not any(m["content"] == "first, unrelated question" for m in last if m["role"] == "user")
    assert len(last) < 2 * rounds
    assert any("deleted" in e[1] and "oldest message" in e[1] for e in sink.events if e[0] == "notice")


def test_step_mode_forgets_a_step_when_it_is_done(fake_ollama, workspace):
    def plan(*st):
        return [{"title": t, "status": s} for t, s in zip(["Read the code", "Write notes", "Check"], st)]

    def script(req, n):
        msgs = req["messages"]
        assert not any(k.startswith("_") for m in msgs for k in m)        # bookkeeping never sent
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=plan("in_progress", "pending", "pending"))]}
        if n in (1, 2):
            return {"tool_calls": [call("read_file", path="src/main.c")]}  # work of step 1
        if n == 3:
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "in_progress", "pending"))]}
        if n == 4:
            # step 1 is done: its reads are gone, the plan says what's finished
            assert not any(m["role"] == "tool" and m.get("tool_name") == "read_file" for m in msgs)
            assert msgs[1]["role"] == "system" and "[x] Read the code" in msgs[1]["content"]
            assert "[>] Write notes" in msgs[1]["content"]
            assert any(m["role"] == "user" and m["content"].startswith("summarize") for m in msgs)
            return {"tool_calls": [call("write_file", path="notes.md", content="notes\n")]}
        if n == 5:
            return {"tool_calls": [call("update_tasks", tasks=plan("done", "done", "done"))]}
        if n == 6:
            assert not any(m["role"] == "tool" for m in msgs)               # all steps done: all gone
            return {"content": "Summary: main.c is tiny."}
        # the next request still sees the earlier answer to the user, but no stale plan note
        assert any(m["role"] == "assistant" and m.get("content") == "Summary: main.c is tiny." for m in msgs)
        assert not any("current plan" in (m.get("content") or "") for m in msgs)
        return {"content": "ok"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=32768)
    agent.context_mode = "step"
    agent.ask("summarize the code and write notes")
    agent.ask("thanks")
    notes = [e[1] for e in sink.events if e[0] == "notice" and "done, removed" in e[1]]
    assert notes and '"Read the code"' in notes[0]
    assert (workspace / "notes.md").exists()


def test_step_mode_falls_back_to_dropping_old_messages(fake_ollama, workspace):
    (workspace / "data").mkdir()
    for i in range(10):
        (workspace / "data" / f"f{i}.txt").write_text(f"line {i}\n" * 300)
    num_ctx = 8192

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "Read everything", "status": "in_progress"}])]}
        if n < 80:
            return {"tool_calls": [call("read_file", path=f"data/f{n % 10}.txt")]}
        return {"content": "done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=num_ctx)
    agent.context_mode = "step"
    assert agent.ask("read every file") == "done"
    for req in server.requests:
        assert sum(len(m.get("content") or "") for m in req["messages"]) < num_ctx * Agent.CHARS_PER_TOKEN
    assert any("deleted" in e[1] and "oldest message" in e[1] for e in sink.events if e[0] == "notice")


CRASH = (500, 'Post "http://127.0.0.1:53160/v1/completions": EOF')


def test_crash_restarts_ollama_and_repeats_the_request(fake_ollama, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "Step one", "status": "done"},
                                                               {"title": "Step two", "status": "in_progress"}])]}
        if n == 1:
            return {"_error": CRASH}             # the runner dies in the middle of the plan
        if n == 2:
            # the very same conversation is sent again, nothing lost, with a smaller context
            assert req["messages"] == server.requests[1]["messages"]
            assert req["options"] == {"num_ctx": 24576} and server.requests[1]["options"] == {"num_ctx": 32768}
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "Step one", "status": "done"},
                                                               {"title": "Step two", "status": "done"}])]}
        return {"content": "all done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=32768)
    agent.recover_delay = 0
    assert agent.ask("do two steps") == "all done"
    assert server.unload_requests == ["qwen3:32b"]                       # crashed runner ended …
    assert server.load_requests[-1] == {"model": "qwen3:32b", "prompt": "", "stream": False,
                                        "options": {"num_ctx": 24576}}  # … loaded again, 75% context
    assert agent.num_ctx == 24576 and agent.stats["ctx_max"] == 24576
    notices = " ".join(e[1] for e in sink.events if e[0] == "notice")
    assert "Ollama crashed" in notices and "attempt 1 of 3" in notices and "ready again" in notices
    assert "context reduced from 32768 to 24576 tokens" in notices
    assert all(t["status"] == "done" for t in agent.tasks)


def test_gives_up_after_repeated_crashes_and_keeps_the_plan(fake_ollama, workspace):
    import pytest
    from llmcmd.ollama_client import OllamaError

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("update_tasks", tasks=[{"title": "A", "status": "in_progress"}])]}
        return {"_error": CRASH}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=131072)
    agent.recover_delay = 0
    with pytest.raises(OllamaError, match="(?s)crashed 4 times in a row.*55296 tokens.*/resume"):
        agent.ask("x" * 300)                 # 131072 → 98304 → 73728 → 55296
    assert len(server.requests) == 1 + 4 and len(server.unload_requests) == 3
    assert agent.saved_plan()["tasks"] == [{"title": "A", "status": "in_progress"}]


def test_other_server_errors_are_not_treated_as_crashes(fake_ollama, workspace):
    import pytest
    from llmcmd.ollama_client import OllamaError
    server = fake_ollama(lambda req, n: {"_error": (404, 'model "nope" not found, try pulling it first')})
    agent, sink = make_agent(server.url, workspace)
    agent.recover_delay = 0
    with pytest.raises(OllamaError, match="not found"):
        agent.ask("hi")
    assert server.unload_requests == [] and len(server.requests) == 1


def test_context_shrinks_to_fit_after_a_crash_but_not_below_8k(fake_ollama, workspace):
    (workspace / "big.txt").write_text("data line\n" * 3000)       # ~30k chars ≈ 9k tokens

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("read_file", path="big.txt")]}
        if n in (1, 2, 3):
            return {"_error": CRASH}
        return {"content": "done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=16384)
    agent.recover_delay = 0
    assert agent.ask("read it") == "done"
    sizes = [r["options"]["num_ctx"] for r in server.requests]
    assert sizes == [16384, 16384, 12288, 9216, 8192]          # 75% each time, floor 8K
    last = server.requests[-1]["messages"]
    chars = sum(len(m.get("content") or "") for m in last)
    assert chars < 8192 * 0.8 * agent.CHARS_PER_TOKEN           # shrunk to fit before the repeat


def _round(name, result, **args):
    return [{"role": "assistant", "content": "", "tool_calls": [call(name, **args)]},
            {"role": "tool", "tool_name": name, "content": result}]


def test_prune_drops_only_what_is_no_longer_needed(fake_ollama, workspace):
    from llmcmd.agent import DROPPED
    server = fake_ollama(lambda req, n: {"content": "ok"})
    agent, sink = make_agent(server.url, workspace, num_ctx=32768)
    A1, A2, B = "old a\n" * 100, "new a\n" * 100, "b stays\n" * 100
    agent.messages += [{"role": "user", "content": "do the job"}]
    agent.messages += _round("read_file", A1, path="src/a.c")                 # superseded by the edit below
    agent.messages += _round("read_file", B, path="src/b.c")                  # unique: stays
    agent.messages += _round("run_command", "exit 1\nFAIL", command="make test")   # repeated later
    agent.messages += _round("read_file", "Error: no such file", path="nope.c")    # failed
    agent.messages += _round("update_tasks", "Task list saved: 0 of 1 done.",
                             tasks=[{"title": "x", "status": "in_progress"}])        # bookkeeping
    agent.messages += _round("write_file", "Wrote src/c.c", path="src/c.c", content="int c;\n" * 200)
    agent.messages += _round("edit_file", "Edited src/a.c", path="./src/a.c", old_text="old", new_text="new")
    agent.messages += _round("run_command", "exit 0\nOK", command="make test")
    agent.messages += [{"role": "assistant", "content": "Working on it."}]       # text to the user stays
    agent.messages += _round("list_dir", "src/", path=".")                     # the newest 6 messages
    agent.messages += _round("read_file", A2, path="src/a.c")                  # are never touched
    agent.messages += _round("file_info", "file 1 KB", path="README.md")
    dropped = agent._prune_unneeded()
    text = "\n".join(str(m.get("content")) + str(m.get("tool_calls", "")) for m in agent.messages)
    assert A1 not in text and "FAIL" not in text and "no such file" not in text   # gone completely
    assert "Task list saved" not in text
    assert B in text and A2 in text and "exit 0\nOK" in text and "Working on it." in text
    assert "<1400 chars, in the file now>" in text and "Edited src/a.c" in text
    assert DROPPED not in text                     # whole rounds went; no placeholders were needed
    assert dropped == 5
    assert agent._prune_unneeded() == 0            # nothing more to drop, nothing counted twice
    # every remaining result still follows its call
    for i, m in enumerate(agent.messages):
        if m["role"] == "tool":
            assert agent.messages[i - 1]["role"] in ("assistant", "tool")


def test_pruning_comes_before_shrinking(fake_ollama, workspace):
    (workspace / "a.txt").write_text("alpha line\n" * 300)                    # ~3.3k chars
    (workspace / "b.txt").write_text("beta line\n" * 150)

    def script(req, n):
        steps = ([call("read_file", path="a.txt"), call("read_file", path="b.txt")]
                 + [call("read_file", path="a.txt")] * 7       # the model keeps re-reading the same file
                 + [call("list_dir", path="."), call("file_info", path="a.txt"), call("file_info", path="b.txt")])
        if n < len(steps):
            return {"tool_calls": [steps[n]]}
        return {"content": "done"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace, num_ctx=12288)
    assert agent.ask("read things") == "done"
    notes = [e[1] for e in sink.events if e[0] == "notice" and "[context:" in e[1]]
    assert notes and all("dropped" in s and "unneeded" in s for s in notes)  # no stubs, no progress note
    last = server.requests[-1]["messages"]
    body = "\n".join(m.get("content") or "" for m in last)
    assert body.count("alpha line") <= 3 * 300 and body.count("beta line") == 150   # b.txt kept whole
    assert "removed to save context" not in body and "progress note" not in body


def test_think_level_is_sent_to_ollama(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    agent, sink = make_agent(server.url, workspace)
    agent.ask("a")                                   # default: nothing sent, the model decides
    agent.think = "max"
    agent.ask("b")
    agent.think = "off"
    agent.ask("c")
    assert "think" not in server.requests[0]
    assert server.requests[1]["think"] == "max" and server.requests[2]["think"] is False


def test_think_falls_back_when_the_model_refuses_it(fake_ollama, workspace):
    def script(req, n):
        if req.get("think") == "high":
            return {"_error": (400, 'think value "high" is not supported for this model')}
        if req.get("think") is True:
            return {"_error": (400, '"tinyllama" does not support thinking')}
        return {"content": "answered"}

    server = fake_ollama(script)
    agent, sink = make_agent(server.url, workspace)
    agent.think = "high"
    assert agent.ask("hi") == "answered"
    assert [r.get("think") for r in server.requests] == ["high", True, None]
    assert agent.ask("again") == "answered" and "think" not in server.requests[-1]   # remembered per model
    notices = " ".join(e[1] for e in sink.events if e[0] == "notice")
    assert "doesn't take the thinking level 'high'" in notices and "can't think" in notices


def test_project_instructions_go_into_the_system_prompt(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    (workspace / "AGENTS.md").write_text("Never touch the output/ folder.\nRun tests with: make test\n")
    (workspace / "CLAUDE.md").write_text("lower priority, not used")
    agent, sink = make_agent(server.url, workspace)
    assert agent.instructions_file == "AGENTS.md" and agent.instructions_lines == 2
    agent.ask("hi")
    system = server.requests[0]["messages"][0]["content"]
    assert "<project_instructions>\nNever touch the output/ folder." in system and "lower priority" not in system
    (workspace / "LLMCMD.md").write_text("x" * 13000)          # LLMCMD.md wins; long files are cut
    agent.reset()
    assert agent.instructions_file == "LLMCMD.md"
    assert "[… cut: LLMCMD.md is 13000 characters" in agent.messages[0]["content"]


def test_no_instructions_file_no_section(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    agent, sink = make_agent(server.url, workspace)
    assert agent.instructions_file is None and "project_instructions" not in agent.messages[0]["content"]
