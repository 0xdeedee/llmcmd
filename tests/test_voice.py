"""Voice mode (--voice, --json, --plan-status, --resume): what Siri gets back."""

from __future__ import annotations

import json
import socket
import time

import pytest

from conftest import call

from llmcmd import cli, voice
from llmcmd.plan import PlanStore


def run(capsys, *argv) -> tuple[int, str]:
    code = 0
    try:
        cli.main(list(argv))
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    return code, capsys.readouterr().out


def base(server, workspace):
    return ["--host", server.url, "--no-start", "-m", "qwen3:32b", "-r", str(workspace), "--plan-min", "0"]


# ---------------------------------------------------------------------------- speakable text
def test_speakable_removes_markdown_and_code():
    text = ("## Result\n\nThe **build** failed in `src/main.c`:\n\n```c\nint x = ;\n```\n"
            "- missing value\n- see [the docs](http://x)\n| a | b |\n|---|---|\n| 1 | 2 |")
    s = voice.speakable(text)
    for bad in ("#", "**", "`", "```", "](", "|---"):
        assert bad not in s
    assert "The build failed in src/main.c:" in s and "(code not read out)" in s
    assert "missing value." in s and "see the docs." in s


def test_speakable_cuts_long_answers_at_a_sentence():
    s = voice.speakable("This is a sentence. " * 100, limit=200)
    assert len(s) < 260 and s.endswith("The full answer is in the llmcmd app.")
    assert "sentence. The full" in s


# ---------------------------------------------------------------------------- answering
def test_voice_prints_only_the_spoken_answer(fake_ollama, workspace, capsys):
    def script(req, n):
        if n == 0:
            assert "VOICE MODE" in req["messages"][0]["content"]
            assert "only read and search" in req["messages"][0]["content"]
            return {"tool_calls": [call("search_text", query="TODO")]}
        return {"content": "There is **one** TODO, in `main.c`."}

    server = fake_ollama(script)
    code, out = run(capsys, *base(server, workspace), "--voice", "any todos?")
    assert code == 0
    assert out == "There is one TODO, in main.c.\n"


def test_voice_json(fake_ollama, workspace, capsys):
    server = fake_ollama(lambda req, n: {"content": "All good."})
    code, out = run(capsys, *base(server, workspace), "--voice", "--json", "status?")
    data = json.loads(out)
    assert code == 0 and data["ok"] and data["answer"] == "All good." and data["spoken"] == "All good."
    assert data["model"] == "qwen3:32b" and data["plan"] is None and data["continued"] is False


def test_changes_are_refused_by_voice_even_if_approved_before(fake_ollama, workspace, capsys):
    (workspace / ".llmcmd").mkdir(exist_ok=True)
    (workspace / ".llmcmd" / "permissions.json").write_text(json.dumps({"approved": ["write_file"]}))

    def script(req, n):
        if req["messages"][-1]["role"] == "user":
            return {"tool_calls": [call("write_file", path="x.txt", content="hi")]}
        return {"content": "ok: " + req["messages"][-1]["content"][:40]}

    server = fake_ollama(script)
    code, out = run(capsys, *base(server, workspace), "--voice", "--json", "--new", "write x")
    data = json.loads(out)
    assert data["denied"] == 1 and not (workspace / "x.txt").exists()
    assert "Refused: this is voice mode" in data["answer"]

    # "saved": what was approved in llmcmd before is allowed
    code, out = run(capsys, *base(server, workspace), "--voice", "--json", "--new",
                    "--voice-actions", "saved", "write x")
    data = json.loads(out)
    assert data["denied"] == 0 and (workspace / "x.txt").read_text() == "hi"
    assert data["changed_files"] == ["x.txt"]

    # …but nothing that wasn't approved: nobody can say yes by voice
    (workspace / "x.txt").unlink()
    (workspace / ".llmcmd" / "permissions.json").write_text(json.dumps({"approved": []}))
    code, out = run(capsys, *base(server, workspace), "--voice", "--json", "--new",
                    "--voice-actions", "saved", "write x")
    assert json.loads(out)["denied"] == 1 and not (workspace / "x.txt").exists()


def test_follow_up_continues_a_recent_conversation(fake_ollama, workspace, capsys):
    seen = []

    def script(req, n):
        seen.append([m["content"] for m in req["messages"] if m["role"] == "user"])
        return {"content": f"answer {n}"}

    server = fake_ollama(script)
    run(capsys, *base(server, workspace), "--voice", "what is in src?")
    _, out = run(capsys, *base(server, workspace), "--voice", "--json", "and the readme?")
    assert seen[1] == ["what is in src?", "and the readme?"] and json.loads(out)["continued"] is True

    run(capsys, *base(server, workspace), "--voice", "--new", "fresh start")
    assert seen[2] == ["fresh start"]

    # after a long pause it starts over
    p = workspace / ".llmcmd" / voice.SESSION_FILE
    data = json.loads(p.read_text())
    data["saved"] = time.time() - 3600
    p.write_text(json.dumps(data))
    run(capsys, *base(server, workspace), "--voice", "later")
    assert seen[3] == ["later"]


def test_server_down_comes_back_as_an_answer(workspace, capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code, out = run(capsys, "--host", f"http://127.0.0.1:{port}", "--no-start", "-r", str(workspace),
                    "--voice", "--json", "hi")
    data = json.loads(out)
    assert code == 1 and data["ok"] is False and "Cannot reach Ollama" in data["error"]
    assert data["spoken"].startswith("llmcmd couldn't answer:") and "\x1b" not in out
    code, out = run(capsys, "--host", f"http://127.0.0.1:{port}", "--no-start", "-r", str(workspace),
                    "--voice", "hi")
    assert code == 1 and out.startswith("llmcmd couldn't answer:")


# ---------------------------------------------------------------------------- plans
def _plan(workspace, status="stopped"):
    PlanStore(workspace / ".llmcmd").save({
        "id": "abc", "request": "Port the **driver** to Zephyr", "status": status, "started": "x",
        "tasks": [{"title": "Read the old driver", "status": "done"},
                  {"title": "Write the new driver", "status": "in_progress", "progress": 40},
                  {"title": "Build and test", "status": "pending"}],
        "changed_files": ["drv.c"]})


def test_plan_status_needs_no_server(workspace, capsys):
    code, out = run(capsys, "--host", "http://127.0.0.1:9", "-r", str(workspace), "--plan-status")
    assert out == "There is no plan in this project.\n"
    _plan(workspace)
    code, out = run(capsys, "--host", "http://127.0.0.1:9", "-r", str(workspace), "--plan-status")
    assert code == 0
    assert "“Port the driver to Zephyr” has 1 of 3 steps done" in out
    assert "Write the new driver, about 40 percent along" in out and "continue my plan" in out
    code, out = run(capsys, "-r", str(workspace), "--plan-status", "--json")
    data = json.loads(out)
    assert data["plan"]["done"] == 1 and data["plan"]["total"] == 3 and data["plan"]["current"] == "Write the new driver"
    assert data["plan"]["next"] == "Build and test" and data["plan"]["changed_files"] == ["drv.c"]


def test_voice_resume_continues_the_plan(fake_ollama, workspace, capsys):
    server = fake_ollama(lambda req, n: {"content": "nothing to resume"})
    code, out = run(capsys, *base(server, workspace), "--voice", "--resume")
    assert out == "There is no plan to continue in this project.\n"

    _plan(workspace)

    def script(req, n):
        if n == 1:
            assert "Continue an unfinished task" in req["messages"][-1]["content"]
            return {"tool_calls": [call("update_tasks", tasks=[
                {"title": "Read the old driver", "status": "done"},
                {"title": "Write the new driver", "status": "done"},
                {"title": "Build and test", "status": "done"}])]}
        return {"content": "The driver is ported and the tests pass."}

    server = fake_ollama(script)
    server.requests.append({})            # numbering: the first real request is n == 1
    code, out = run(capsys, *base(server, workspace), "--voice", "--json", "--resume")
    data = json.loads(out)
    assert data["ok"] and data["spoken"] == "The driver is ported and the tests pass."
    assert data["plan"]["finished"] and data["plan"]["done"] == 3


def test_once_resume(fake_ollama, workspace, capsys):
    _plan(workspace)
    server = fake_ollama(lambda req, n: {"content": "carried on"})
    code, out = run(capsys, *base(server, workspace), "--once", "--resume")
    assert code == 0 and "carried on" in out
    assert "Continue an unfinished task" in server.requests[0]["messages"][-1]["content"]


def test_voice_needs_a_question(fake_ollama, workspace, capsys):
    server = fake_ollama(lambda req, n: {"content": "x"})
    code, out = run(capsys, *base(server, workspace), "--voice")
    assert code == 1 and "Nothing to answer" in out


@pytest.mark.parametrize("actions,expected", [("none", "only read and search"), ("saved", "already approved"),
                                              ("all", "approved automatically")])
def test_voice_prompt_follows_the_actions(actions, expected):
    assert expected in voice.voice_prompt(actions)
