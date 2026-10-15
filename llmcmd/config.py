"""The hosts file: remote machines llmcmd can work on, and remote Ollama servers.

Default location: ~/.llmcmd/hosts.toml (override with --config). Because it can
hold passwords, llmcmd keeps the file readable by its owner only (mode 600).
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PATH = Path.home() / ".llmcmd" / "hosts.toml"


class ConfigError(Exception):
    pass


TEMPLATE = '''\
# llmcmd hosts file
#
# Location: ~/.llmcmd/hosts.toml   (or pass another file with --config)
# This file can contain passwords, so keep it private: llmcmd sets it to mode 600.
#
# Use an entry with:   llmcmd --remote <name>     work on that machine over SSH
#                      llmcmd --server <name>     use the Ollama on that machine
# Both can be combined, and without them llmcmd works locally as usual.


# ---------------------------------------------------------------------------
# Machines to WORK ON (files and commands run there, over SSH)
# ---------------------------------------------------------------------------

[hosts.example]
ip       = "192.168.1.50"        # IP address or host name
port     = 22                    # SSH port (default 22)
username = "myuser"
password = "change-me"
root     = "/home/myuser/project"   # folder the model may work in (default: home folder)

# Instead of `password` you can use one of these (safer):
# password_env = "BUILDBOX_PASSWORD"     # read the password from an environment variable
# key_file     = "~/.ssh/id_ed25519"     # log in with an SSH key
# passphrase   = "..."                   # passphrase of that key, if it has one
# With none of them, llmcmd tries your SSH agent and default keys, then asks for a password.

# trust_new_host = true    # accept this host's key on first connect without asking


# ---------------------------------------------------------------------------
# OLLAMA SERVERS (where the model runs)
# ---------------------------------------------------------------------------

[servers.example]
ip       = "192.168.1.60"        # IP address or host name
port     = 11434                 # Ollama port (default 11434)
# Ollama itself has no login. Set username/password only if the server sits behind
# a reverse proxy (nginx, Caddy, ...) that asks for HTTP Basic authentication.
username = "myuser"
password = "change-me"
# password_env = "OLLAMA_PASSWORD"   # read the password from an environment variable
# https = true                       # use https:// (recommended whenever a password is sent)
# model = "qwen3:32b"                # model to use on this server (skips the model list)
# ctx   = 32768                      # context size to request on this server

# A vLLM server (or another OpenAI-compatible one: SGLang, llama-server, LM Studio …)
# [servers.gpu]
# type    = "vllm"                   # "ollama" (default) or "vllm"
# ip      = "192.168.1.70"
# port    = 8000                     # vLLM's default port (default 8000 for type "vllm")
# api_key = "token-abc123"           # what `vllm serve --api-key` was given, if anything
# api_key_env = "VLLM_API_KEY"       # or read the key from an environment variable
# model   = "Qwen/Qwen3-32B"


# ---------------------------------------------------------------------------
# Optional defaults, used when --remote / --server are not given
# ---------------------------------------------------------------------------

# [defaults]
# server = "example"
# remote = "example"
'''

_HOST_KEYS = {"ip", "host", "port", "username", "user", "password", "password_env",
              "key_file", "passphrase", "root", "trust_new_host"}
_SERVER_KEYS = {"type", "api_key", "api_key_env",
                "ip", "host", "port", "username", "user", "password", "password_env",
                "https", "model", "ctx"}
_DEFAULT_KEYS = {"server", "remote"}


@dataclass
class SSHHost:
    name: str
    host: str
    port: int = 22
    username: str = ""
    password: str | None = None
    key_file: str | None = None
    passphrase: str | None = None
    root: str | None = None
    trust_new_host: bool = False

    @property
    def label(self) -> str:
        port = f":{self.port}" if self.port != 22 else ""
        return f"{self.username}@{self.host}{port}" if self.username else f"{self.host}{port}"


@dataclass
class OllamaServer:
    name: str
    host: str
    port: int = 11434
    username: str | None = None
    password: str | None = None
    https: bool = False
    model: str | None = None
    ctx: int | None = None
    warning: str | None = None   # shown when this server is actually used
    type: str = "ollama"         # "ollama" or "vllm" (any OpenAI-compatible server)
    api_key: str | None = None

    @property
    def url(self) -> str:
        return f"{'https' if self.https else 'http'}://{self.host}:{self.port}"

    @property
    def auth(self) -> tuple[str, str] | None:
        return (self.username, self.password or "") if self.username else None


@dataclass
class HostsConfig:
    path: Path
    hosts: dict[str, SSHHost] = field(default_factory=dict)
    servers: dict[str, OllamaServer] = field(default_factory=dict)
    defaults: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def host(self, name: str) -> SSHHost:
        if name not in self.hosts:
            known = ", ".join(sorted(self.hosts)) or "none"
            raise ConfigError(f"No [hosts.{name}] entry in {self.path}. Defined hosts: {known}.")
        return self.hosts[name]

    def server(self, name: str) -> OllamaServer:
        if name not in self.servers:
            known = ", ".join(sorted(self.servers)) or "none"
            raise ConfigError(f"No [servers.{name}] entry in {self.path}. Defined servers: {known}.")
        return self.servers[name]


def _toml_loads(text: str) -> dict:
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError:
            raise ConfigError("Reading the hosts file needs the 'tomli' package on Python 3.10: "
                              "pip install tomli") from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"syntax error: {e}") from None


def _secure(path: Path, warnings: list[str]) -> None:
    """Passwords live here: make sure only the owner can read the file."""
    if os.name != "posix":
        return
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            path.chmod(0o600)
            warnings.append(f"{path} was readable by other users (mode {mode:o}); changed it to 600.")
    except OSError:
        pass


def _common(kind: str, name: str, raw: dict, allowed: set[str], path: Path) -> tuple[str, str | None, str | None]:
    where = f"[{kind}.{name}] in {path}"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a table of settings.")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown setting(s) {', '.join(unknown)}. "
                          f"Allowed: {', '.join(sorted(allowed))}.")
    host = raw.get("ip") or raw.get("host")
    if not host or not isinstance(host, str):
        raise ConfigError(f"{where}: 'ip' is missing (IP address or host name).")
    port = raw.get("port")
    if port is not None and (not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536):
        raise ConfigError(f"{where}: 'port' must be a number between 1 and 65535.")
    username = raw.get("username") or raw.get("user")
    password = raw.get("password")
    env = raw.get("password_env")
    if env:
        if env not in os.environ:
            raise ConfigError(f"{where}: password_env = \"{env}\", but that environment variable is not set.")
        password = os.environ[env]
    if password is not None and not isinstance(password, str):
        raise ConfigError(f"{where}: 'password' must be text in quotes.")
    return host, username, password


def load(path: Path | str | None = None, must_exist: bool = True) -> HostsConfig:
    path = Path(path).expanduser() if path else DEFAULT_PATH
    cfg = HostsConfig(path=path)
    if not path.exists():
        if must_exist:
            raise ConfigError(f"Hosts file not found: {path}\nCreate one with:  llmcmd --init-config")
        return cfg
    _secure(path, cfg.warnings)
    try:
        data = _toml_loads(path.read_text(encoding="utf-8"))
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None

    extra = sorted(set(data) - {"hosts", "servers", "defaults"})
    if extra:
        raise ConfigError(f"{path}: unknown section(s) {', '.join(extra)}. "
                          f"Use [hosts.<name>], [servers.<name>] and [defaults].")

    for name, raw in (data.get("hosts") or {}).items():
        host, username, password = _common("hosts", name, raw, _HOST_KEYS, path)
        cfg.hosts[name] = SSHHost(
            name=name, host=host, port=raw.get("port", 22), username=username or "",
            password=password, key_file=raw.get("key_file"), passphrase=raw.get("passphrase"),
            root=raw.get("root"), trust_new_host=bool(raw.get("trust_new_host", False)))
        if not username:
            raise ConfigError(f"[hosts.{name}] in {path}: 'username' is missing.")

    for name, raw in (data.get("servers") or {}).items():
        host, username, password = _common("servers", name, raw, _SERVER_KEYS, path)
        kind = str(raw.get("type", "ollama")).strip().lower()
        if kind in ("openai", "sglang", "llama.cpp", "lmstudio"):
            kind = "vllm"                       # all spoken to the same way
        if kind not in ("ollama", "vllm"):
            raise ConfigError(f"[servers.{name}] in {path}: type = \"{kind}\"; use \"ollama\" or \"vllm\".")
        api_key = raw.get("api_key")
        if raw.get("api_key_env"):
            api_key = os.environ.get(raw["api_key_env"])
            if api_key is None:
                raise ConfigError(f"[servers.{name}] in {path}: api_key_env = \"{raw['api_key_env']}\", "
                                  f"but that environment variable is not set.")
        srv = OllamaServer(
            name=name, host=host, port=raw.get("port", 8000 if kind == "vllm" else 11434),
            username=username, password=password, https=bool(raw.get("https", False)),
            model=raw.get("model"), ctx=raw.get("ctx"), type=kind, api_key=api_key)
        if password and not username:
            raise ConfigError(f"[servers.{name}] in {path}: 'password' is set but 'username' is missing.")
        if srv.auth and not srv.https and host not in ("localhost", "127.0.0.1", "::1"):
            srv.warning = (f"[servers.{name}] sends its password over plain http. Anyone on the "
                           f"network can read it; set https = true if the server supports it.")
        cfg.servers[name] = srv

    defaults = data.get("defaults") or {}
    bad = sorted(set(defaults) - _DEFAULT_KEYS)
    if bad:
        raise ConfigError(f"[defaults] in {path}: unknown setting(s) {', '.join(bad)}. Allowed: remote, server.")
    cfg.defaults = {k: str(v) for k, v in defaults.items()}
    return cfg


def init(path: Path | str | None = None) -> Path:
    """Write the commented template. Never overwrites an existing file."""
    path = Path(path).expanduser() if path else DEFAULT_PATH
    if path.exists():
        raise ConfigError(f"{path} already exists; not overwriting it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(TEMPLATE)
    return path
