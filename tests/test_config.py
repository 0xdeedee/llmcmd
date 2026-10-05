import os
import stat

import pytest

from llmcmd import config
from llmcmd.config import ConfigError


def write(tmp_path, text, mode=0o600):
    p = tmp_path / "hosts.toml"
    p.write_text(text)
    p.chmod(mode)
    return p


FULL = '''
[hosts.buildbox]
ip = "192.168.1.50"
port = 2222
username = "dee"
password = "pw1"
root = "/srv/project"

[hosts.pi]
host = "raspberrypi.local"
user = "pi"
key_file = "~/.ssh/id_ed25519"

[servers.gpubox]
ip = "192.168.1.60"
username = "dee"
password = "pw2"
https = true
model = "qwen3:32b"
ctx = 32768

[servers.plain]
ip = "10.0.0.5"
port = 8080

[defaults]
server = "gpubox"
'''


def test_loads_hosts_and_servers(tmp_path):
    cfg = config.load(write(tmp_path, FULL))
    b = cfg.host("buildbox")
    assert (b.host, b.port, b.username, b.password, b.root) == ("192.168.1.50", 2222, "dee", "pw1", "/srv/project")
    assert b.label == "dee@192.168.1.50:2222"
    pi = cfg.host("pi")                                  # host/user are accepted as aliases
    assert (pi.host, pi.port, pi.username, pi.password, pi.label) == ("raspberrypi.local", 22, "pi", None, "pi@raspberrypi.local")
    g = cfg.server("gpubox")
    assert g.url == "https://192.168.1.60:11434" and g.auth == ("dee", "pw2")
    assert (g.model, g.ctx) == ("qwen3:32b", 32768)
    assert cfg.server("plain").url == "http://10.0.0.5:8080" and cfg.server("plain").auth is None
    assert cfg.defaults == {"server": "gpubox"} and cfg.warnings == []


def test_file_readable_by_others_is_locked_down(tmp_path):
    p = write(tmp_path, FULL, mode=0o644)
    cfg = config.load(p)
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert any("changed it to 600" in w for w in cfg.warnings)


def test_password_from_environment(tmp_path, monkeypatch):
    text = '[hosts.a]\nip = "h"\nusername = "u"\npassword_env = "MY_PW"\n'
    with pytest.raises(ConfigError, match="MY_PW.*not set"):
        config.load(write(tmp_path, text))
    monkeypatch.setenv("MY_PW", "from-env")
    assert config.load(write(tmp_path, text)).host("a").password == "from-env"


def test_plain_http_password_warns(tmp_path):
    text = ('[servers.s]\nip = "10.0.0.5"\nusername = "u"\npassword = "p"\n'
            '[servers.tls]\nip = "10.0.0.5"\nusername = "u"\npassword = "p"\nhttps = true\n'
            '[servers.open]\nip = "10.0.0.5"\n')
    cfg = config.load(write(tmp_path, text))
    assert "plain http" in cfg.server("s").warning       # shown only when that server is used
    assert cfg.server("tls").warning is None and cfg.server("open").warning is None
    assert cfg.warnings == []


@pytest.mark.parametrize("text, message", [
    ('[hosts.a]\nusername = "u"\n', "'ip' is missing"),
    ('[hosts.a]\nip = "h"\n', "'username' is missing"),
    ('[hosts.a]\nip = "h"\nusername = "u"\npasword = "x"\n', "unknown setting.*pasword"),
    ('[hosts.a]\nip = "h"\nusername = "u"\nport = "22"\n', "'port' must be a number"),
    ('[servers.s]\nip = "h"\npassword = "p"\n', "'username' is missing"),
    ('[machines.a]\nip = "h"\n', "unknown section.*machines"),
    ('[hosts.a\nip = "h"\n', "syntax error"),
])
def test_mistakes_get_clear_errors(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        config.load(write(tmp_path, text))


def test_unknown_names_list_what_exists(tmp_path):
    cfg = config.load(write(tmp_path, FULL))
    with pytest.raises(ConfigError, match="Defined hosts: buildbox, pi"):
        cfg.host("nope")
    with pytest.raises(ConfigError, match="Defined servers: gpubox, plain"):
        cfg.server("nope")


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="--init-config"):
        config.load(tmp_path / "none.toml")
    assert config.load(tmp_path / "none.toml", must_exist=False).hosts == {}


def test_init_writes_private_template_that_parses(tmp_path):
    p = config.init(tmp_path / "sub" / "hosts.toml")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    cfg = config.load(p)
    assert set(cfg.hosts) == {"example"} and set(cfg.servers) == {"example"}
    with pytest.raises(ConfigError, match="already exists"):
        config.init(p)


def test_example_file_in_repo_matches_template():
    here = os.path.dirname(os.path.dirname(__file__))
    with open(os.path.join(here, "hosts.example.toml"), encoding="utf-8") as fh:
        assert fh.read() == config.TEMPLATE
