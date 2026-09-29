from llmcmd.agent import _looks_like_json_call, _tool_calls_from_text
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace, build_tools


def tools(tmp_path):
    return build_tools(Workspace(tmp_path))


def test_parses_llama_style_text_tool_calls(tmp_path):
    # real output seen from llama4:scout: two JSON blobs and a leaked role token
    text = ('{"type": "function", "name": "list_dir", "parameters": {"path": "", "recursive": "false"}}'
            'assistant\n\n[{"name": "list_dir","parameters": {"path": ".","recursive": "false"}}]')
    calls = _tool_calls_from_text(text, tools(tmp_path))
    assert calls == [{"function": {"name": "list_dir", "arguments": {"path": ".", "recursive": "false"}}}]


def test_parses_fenced_and_tagged_calls(tmp_path):
    fenced = '```json\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```'
    tagged = '<|python_start|>{"name": "read_file", "parameters": {"path": "b.txt"}}<|python_end|>'
    assert _tool_calls_from_text(fenced, tools(tmp_path))[0]["function"]["arguments"] == {"path": "a.txt"}
    assert _tool_calls_from_text(tagged, tools(tmp_path))[0]["function"]["arguments"] == {"path": "b.txt"}


def test_unknown_tools_are_ignored(tmp_path):
    assert _tool_calls_from_text('{"name": "rm_everything", "arguments": {}}', tools(tmp_path)) == []


def test_json_detection_decides_early():
    assert _looks_like_json_call("  {") is True
    assert _looks_like_json_call("assistant\n\n[") is True
    assert _looks_like_json_call("ass") is None          # might still be a leaked role word
    assert _looks_like_json_call("Here is") is False


def test_permissions_remembered_per_key(tmp_path):
    answers = iter([("y", ""), ("o", ""), ("n", "not now")])
    asked = []

    def asker(key, summary):
        asked.append(key)
        return next(answers)

    p = Permissions(tmp_path, asker=asker)
    assert p.check("write_file", "…") == (True, "")            # y → remembered
    assert p.check("write_file", "…") == (True, "")            # not asked again
    assert p.check("run_command:make", "…") == (True, "")      # o → allowed once
    ok, note = p.check("run_command:make", "…")                # asked again, denied
    assert not ok and "not now" in note
    assert asked == ["write_file", "run_command:make", "run_command:make"]
    # persisted for the next session
    assert Permissions(tmp_path, asker=asker).approved == {"write_file"}


def test_auto_approve_never_asks(tmp_path):
    p = Permissions(tmp_path, auto_approve=True, asker=lambda k, s: (_ for _ in ()).throw(AssertionError))
    assert p.check("delete_path", "…") == (True, "")
