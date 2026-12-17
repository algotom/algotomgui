"""
SSH connection to a Slurm cluster (paramiko). The server's host key is
checked against ~/.ssh/known_hosts as ssh does: a new host is confirmed by
the user and saved; a changed key is refused (it can then be removed as
'ssh-keygen -R host' does). Then keys first, then keyboard-interactive
authentication (password, Duo).
"""

import base64
import hashlib
import os
import shlex
import socket
import threading
import time

from algotomgui.lib.job_core import (SQUEUE_FORMAT, parse_jobs,
                                         parse_nodes, parse_sacct,
                                         parse_submitted)

KNOWN_HOSTS = os.path.join("~", ".ssh", "known_hosts")


def paramiko_module():
    try:
        import paramiko
    except ImportError:
        raise ValueError("Slurm jobs need the 'paramiko' package (SSH): "
                         "install it, e.g. pip install paramiko.")
    return paramiko


class HostKeyError(ValueError):
    """The server's host key is refused (reason: 'changed' or 'rejected'):
    nothing was sent to it."""

    def __init__(self, message, reason="rejected", host="", path=""):
        super().__init__(message)
        self.reason = reason
        self.host = host
        self.path = path


def fingerprint(key):
    """SHA256 fingerprint of a host key, as shown by ssh."""
    digest = hashlib.sha256(key.asbytes()).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def known_host_keys(path, host):
    """[(line number, key)] of the known_hosts entries of a host: plain or
    hashed names, as ssh-keygen -R. Lines with markers (@revoked...) or
    that can't be read are skipped (paramiko's HostKeys refuses the whole
    file for one of them)."""
    paramiko_module()
    from paramiko.hostkeys import HostKeyEntry, HostKeys
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            lines = file.read().splitlines()
    except FileNotFoundError:
        return out
    for number, line in enumerate(lines, 1):
        text = line.strip()
        if not text or text.startswith(("#", "@")):
            continue
        try:
            entry = HostKeyEntry.from_line(text, number)
        except Exception:
            continue
        if entry is None or entry.key is None:
            continue
        for name in entry.hostnames:
            if name == host or (name.startswith("|1|") and
                                HostKeys.hash_host(host, name) == name):
                out.append((number, entry.key))
                break
    return out


def add_known_host(path, host, key):
    """Append a host key to known_hosts (created private if new)."""
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a+", encoding="utf-8") as file:
        file.seek(0)
        text = file.read()
        if text and not text.endswith("\n"):
            file.write("\n")
        file.write(f"{host} {key.get_name()} {key.get_base64()}\n")
    if new and os.name == "posix":
        os.chmod(path, 0o600)


def remove_known_host(path, host):
    """Remove a host's keys from known_hosts, as 'ssh-keygen -R host': the
    lines naming it; the previous file is kept as known_hosts.old. Returns
    the number of lines removed."""
    numbers = {number for number, _key in known_host_keys(path, host)}
    if not numbers:
        return 0
    with open(path, "rb") as file:
        data = file.read()
    kept = b"".join(line for number, line in enumerate(
        data.splitlines(keepends=True), 1) if number not in numbers)
    mode = os.stat(path).st_mode & 0o777
    for name, content in ((path + ".old", data), (path + ".tmp", kept)):
        with open(name, "wb") as file:
            file.write(content)
        if os.name == "posix":
            os.chmod(name, mode)
    os.replace(path + ".tmp", path)
    return len(numbers)


def check_host_key(path, host, key, confirm_func=None):
    """Verify a server's host key before logging in: a known key passes; a
    different one raises HostKeyError('changed'); for a new host,
    confirm_func(host, key type, fingerprint) -> True saves it, else
    HostKeyError('rejected')."""
    entries = known_host_keys(path, host)
    if any(known.asbytes() == key.asbytes() for _n, known in entries):
        return
    if entries:
        number, known = entries[0]
        raise HostKeyError(
            f"WARNING: the host key of {host} has changed!\n"
            f"Someone could be eavesdropping on the connection (man-in-the-"
            f"middle attack), or the key was just changed (e.g. the machine "
            f"was updated or reinstalled). Not connected: nothing was "
            f"sent.\n\n"
            f"Key sent by {host}: {key.get_name()} {fingerprint(key)}\n"
            f"Known key ({path}, line {number}): {known.get_name()} "
            f"{fingerprint(known)}\n\n"
            f"Check the new key with your system administrator; if it is "
            f"correct, remove the old one (ssh-keygen -R {host}) and connect "
            f"again.", "changed", host, path)
    if confirm_func is None or not confirm_func(host, key.get_name(),
                                                fingerprint(key)):
        raise HostKeyError(f"The host key of {host} was not accepted: not "
                           f"connected.", "rejected", host, path)
    add_known_host(path, host, key)


class SlurmConnection:
    """prompt_func(title, instructions, [(prompt, echo)]) returns the
    answers, or None to cancel. confirm_func(host, key type, fingerprint)
    returns True to trust a host not in known_hosts yet."""

    def __init__(self, host, user, prompt_func=None, confirm_func=None,
                 known_hosts=None):
        self.host = host
        self.user = user
        self.prompt_func = prompt_func
        self.confirm_func = confirm_func
        self.known_hosts = os.path.expanduser(known_hosts or KNOWN_HOSTS)
        self.transport = None
        self.lock = threading.Lock()

    @property
    def connected(self):
        return self.transport is not None and self.transport.is_active()

    def connect(self, timeout=30.0):
        """Open the connection (blocking: run it in a worker thread)."""
        paramiko = paramiko_module()
        sock = socket.create_connection((self.host, 22), timeout=timeout)
        transport = paramiko.Transport(sock)
        try:
            # The key types known for this host first, so that the server
            # sends a key that can be checked (paramiko prefers ed25519,
            # ssh's known_hosts often has ecdsa)
            known = [key.get_name() for _n, key in known_host_keys(
                self.known_hosts, self.host)]
            if "ssh-rsa" in known:
                known += ["rsa-sha2-512", "rsa-sha2-256"]
            options = transport.get_security_options()
            types = list(options.key_types)
            preferred = [t for t in types if t in known]
            if preferred:
                options.key_types = preferred + [t for t in types
                                                 if t not in preferred]
            transport.start_client(timeout=timeout)
            # Before any password or key is sent
            check_host_key(self.known_hosts, self.host,
                           transport.get_remote_server_key(),
                           self.confirm_func)
            self.authenticate(paramiko, transport)
            if not transport.is_authenticated():
                raise ValueError("Authentication failed.")
        except Exception:
            transport.close()
            raise
        # A dead connection is noticed (instead of waiting on it for hours)
        transport.set_keepalive(30)
        self.transport = transport

    def authenticate(self, paramiko, transport):
        keys = []
        try:
            keys += list(paramiko.Agent().get_keys())
        except Exception:
            pass
        folder = os.path.expanduser("~/.ssh")
        for name, cls in (("id_ed25519", "Ed25519Key"), ("id_ecdsa",
                                                         "ECDSAKey"),
                          ("id_rsa", "RSAKey")):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and hasattr(paramiko, cls):
                try:
                    keys.append(getattr(paramiko, cls).from_private_key_file(
                        path))
                except Exception:
                    continue
        for key in keys:
            try:
                transport.auth_publickey(self.user, key)
            except paramiko.BadAuthenticationType:
                break
            except paramiko.AuthenticationException:
                continue
            if transport.is_authenticated():
                return
            # Accepted, but a second factor is needed
            break
        if transport.is_authenticated():
            return
        transport.auth_interactive(self.user, self.answer_prompts)

    def answer_prompts(self, title, instructions, prompts):
        if not prompts:
            return []
        if self.prompt_func is None:
            raise ValueError("The server asks for a password or code.")
        answers = self.prompt_func(title, instructions, list(prompts))
        if answers is None:
            raise ValueError("Connection cancelled.")
        return answers

    def run(self, command, timeout=60.0):
        """(stdout, stderr, exit code) of a command on the cluster."""
        if not self.connected:
            raise ValueError("Not connected to the cluster.")
        with self.lock:
            # A dead connection fails here instead of waiting for an hour
            channel = self.transport.open_session(timeout=timeout)
            try:
                channel.settimeout(timeout)
                channel.exec_command(command)
                out, err = b"", b""
                end = time.monotonic() + timeout
                while not channel.exit_status_ready():
                    if channel.recv_ready():
                        out += channel.recv(65536)
                    if channel.recv_stderr_ready():
                        err += channel.recv_stderr(65536)
                    if time.monotonic() > end:
                        raise TimeoutError(f"No answer in {timeout:g} s: "
                                           f"{command}")
                    time.sleep(0.02)
                while channel.recv_ready():
                    out += channel.recv(65536)
                while channel.recv_stderr_ready():
                    err += channel.recv_stderr(65536)
                code = channel.recv_exit_status()
            finally:
                channel.close()
        return (out.decode("utf-8", errors="replace"),
                err.decode("utf-8", errors="replace"), code)

    def close(self):
        if self.transport is not None:
            self.transport.close()
        self.transport = None


class SlurmClient:
    """Slurm commands of the Workflow manager over a connection (any object with
    run(command) -> (stdout, stderr, code), e.g. SlurmConnection)."""

    def __init__(self, connection):
        self.connection = connection

    def check(self, command, timeout=60.0):
        out, err, code = self.connection.run(command, timeout)
        if code != 0:
            raise ValueError((err or out).strip() or
                             f"'{command}' failed (exit code {code})")
        return out

    def folder_exists(self, folder):
        _out, _err, code = self.connection.run(
            f"test -d {shlex.quote(folder)}")
        return code == 0

    def submit(self, sbatch_path):
        """Submit a batch script (on a shared file system): its job ID."""
        out = self.check(f"sbatch {shlex.quote(sbatch_path)}")
        job_id = parse_submitted(out)
        if not job_id:
            raise ValueError(f"Unexpected answer of sbatch: {out.strip()}")
        return job_id

    def states(self, job_ids):
        if not job_ids:
            return {}
        out = self.check(f"sacct -X -n -P -j {','.join(job_ids)} "
                         f"--format=JobIDRaw,State,Elapsed,NodeList,"
                         f"ExitCode")
        return parse_sacct(out)

    def cancel(self, job_ids):
        if job_ids:
            self.check(f"scancel {' '.join(job_ids)}")

    def cluster_state(self):
        """{"nodes": the nodes and their use (scontrol), "jobs": the jobs
        of all the users (squeue), running first}."""
        nodes = parse_nodes(self.check("scontrol show node -o"))
        jobs = parse_jobs(self.check(f"squeue -h -o '{SQUEUE_FORMAT}'"))
        return {"nodes": nodes, "jobs": jobs}
