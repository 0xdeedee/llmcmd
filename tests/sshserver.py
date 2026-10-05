"""A small in-process SSH server (password login, SFTP, command execution) for tests.

It serves the real local filesystem and runs commands with the local shell, so the
remote workspace can be tested end to end without a second machine.
"""

from __future__ import annotations

import os
import socket
import subprocess
import threading

import paramiko
from paramiko import SFTPAttributes, SFTPHandle, SFTPServer, SFTPServerInterface
from paramiko.sftp import SFTP_OK


class _Handle(SFTPHandle):
    def stat(self):
        try:
            return SFTPAttributes.from_stat(os.fstat(self.readfile.fileno()))
        except OSError as e:
            return SFTPServer.convert_errno(e.errno)


class _Sftp(SFTPServerInterface):
    def _err(self, e):
        return SFTPServer.convert_errno(e.errno)

    def list_folder(self, path):
        try:
            out = []
            for name in os.listdir(path):
                attr = SFTPAttributes.from_stat(os.lstat(os.path.join(path, name)))
                attr.filename = name
                out.append(attr)
            return out
        except OSError as e:
            return self._err(e)

    def stat(self, path):
        try:
            return SFTPAttributes.from_stat(os.stat(path))
        except OSError as e:
            return self._err(e)

    def lstat(self, path):
        try:
            return SFTPAttributes.from_stat(os.lstat(path))
        except OSError as e:
            return self._err(e)

    def open(self, path, flags, attr):
        try:
            binary = getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags | binary, 0o644)
        except OSError as e:
            return self._err(e)
        if flags & os.O_WRONLY:
            mode = "ab" if flags & os.O_APPEND else "wb"
        elif flags & os.O_RDWR:
            mode = "a+b" if flags & os.O_APPEND else "r+b"
        else:
            mode = "rb"
        try:
            f = os.fdopen(fd, mode)
        except OSError as e:
            return self._err(e)
        h = _Handle(flags)
        h.filename = path
        h.readfile = f
        h.writefile = f
        return h

    def remove(self, path):
        try:
            os.remove(path)
        except OSError as e:
            return self._err(e)
        return SFTP_OK

    def rename(self, oldpath, newpath):
        if os.path.exists(newpath):
            return paramiko.sftp.SFTP_FAILURE
        try:
            os.rename(oldpath, newpath)
        except OSError as e:
            return self._err(e)
        return SFTP_OK

    def posix_rename(self, oldpath, newpath):
        try:
            os.rename(oldpath, newpath)
        except OSError as e:
            return self._err(e)
        return SFTP_OK

    def mkdir(self, path, attr):
        try:
            os.mkdir(path)
        except OSError as e:
            return self._err(e)
        return SFTP_OK

    def rmdir(self, path):
        try:
            os.rmdir(path)
        except OSError as e:
            return self._err(e)
        return SFTP_OK

    def canonicalize(self, path):
        # like OpenSSH: relative paths are relative to the login folder
        if not os.path.isabs(path):
            path = os.path.join(self.server_home, path)
        real = os.path.realpath(path)
        return real

    server_home = "/"


class _Server(paramiko.ServerInterface):
    def __init__(self, owner: "SSHTestServer") -> None:
        self.owner = owner

    def get_allowed_auths(self, username):
        return "password"

    def check_auth_password(self, username, password):
        self.owner.login_attempts.append((username, password))
        if (username, password) == (self.owner.username, self.owner.password):
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        return paramiko.OPEN_SUCCEEDED if kind == "session" else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def check_channel_exec_request(self, channel, command):
        cmd = command.decode() if isinstance(command, bytes) else command
        self.owner.commands.append(cmd)
        threading.Thread(target=self._run, args=(channel, cmd), daemon=True).start()
        return True

    def _run(self, channel, cmd):
        proc = subprocess.Popen(cmd, shell=True, cwd=self.owner.home, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)

        def pump(src, send):
            try:
                for chunk in iter(lambda: src.read1(65536), b""):
                    send(chunk)
            except Exception:
                pass

        ts = [threading.Thread(target=pump, args=(proc.stdout, channel.sendall), daemon=True),
              threading.Thread(target=pump, args=(proc.stderr, channel.sendall_stderr), daemon=True)]
        for t in ts:
            t.start()
        rc = proc.wait()
        for t in ts:
            t.join(2)
        try:
            channel.send_exit_status(rc if rc >= 0 else 128 - rc)
            channel.shutdown_write()
            channel.close()
        except Exception:
            pass


class SSHTestServer:
    """with SSHTestServer(home) as srv: connect to 127.0.0.1:srv.port as srv.username/srv.password"""

    def __init__(self, home: str, username: str = "tester", password: str = "s3cret", port: int = 0) -> None:
        self.home = str(home)
        self.username, self.password = username, password
        self.login_attempts: list[tuple[str, str]] = []
        self.commands: list[str] = []
        self.host_key = paramiko.ECDSAKey.generate()
        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", port))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]
        self._transports: list[paramiko.Transport] = []
        self._stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._stop:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            t = paramiko.Transport(conn)
            t.add_server_key(self.host_key)
            sftp_cls = type("Sftp", (_Sftp,), {"server_home": self.home})
            t.set_subsystem_handler("sftp", SFTPServer, sftp_cls)
            try:
                t.start_server(server=_Server(self))
            except Exception:
                continue
            self._transports.append(t)

    def drop_connections(self):
        """Simulate a network drop: close every open connection (the server keeps listening)."""
        for t in self._transports:
            t.close()
        self._transports.clear()

    def close(self):
        self._stop = True
        self.drop_connections()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)   # wakes the accept() thread so the port is freed
        except OSError:
            pass
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
