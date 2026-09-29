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
    agent = Agent(OllamaClient(url), "qwen3:32b", ws, Permissions(ws.root, auto_approve=True), sink=sink, **kw)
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
