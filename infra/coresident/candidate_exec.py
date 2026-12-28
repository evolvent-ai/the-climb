#!/usr/bin/env python3
"""Run agent-controlled code in small, unprivileged mount+net namespaces."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence


_CANDIDATE_UID = 65534
_CANDIDATE_GID = 65534
_CREDENTIAL_ENV_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY", "ACCESS_KEY")
_CREDENTIAL_ENV_NAMES = {"SSH_AUTH_SOCK", "AWS_PROFILE", "GOOGLE_APPLICATION_CREDENTIALS"}

# Runs after setpriv has changed credentials, which clears PDEATHSIG. The
# expected parent is the still-root netns shim, not a candidate-supplied PID.
_OWNER_LIFETIME_GUARD = """import ctypes, os, signal, sys
try:
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError("cannot bind parent lifetime")
    if os.getppid() != int(sys.argv[1]):
        raise OSError("parent exited before lifetime binding")
    os.execvp(sys.argv[2], sys.argv[2:])
except Exception:
    os.write(2, b"candidate_exec: parent lifetime guard failed\\n")
    os._exit(125)
"""

# clone(2) flags for the netns shim below (image python is 3.11; os.unshare is 3.12+).
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000
_FULL_ID_MAP = b"0 0 4294967295"
# An assertion on the GRADER-SIDE call, not a boundary against the candidate:
# ro_binds is chosen by grader code, never by the agent. These paths are
# grader-private or runtime-control zones per the spec's path contract, so
# binding one into the candidate jail is a caller bug — and a silent one,
# since a leaked held-out tree scores normally while being memorizable.
# Refuse instead of mounting (fail loud, never open).
#
# Checked in BOTH directions (_ro_bind_overlaps_denied): an ANCESTOR carries its
# descendants in, so `/run` delivers the 0666 loop-test socket just as surely as
# naming /run/task, and `/var` delivers the snapshot store. A one-directional
# prefix test would leave the list asserting nothing about the paths callers are
# most likely to reach for.
_RO_BIND_DENIED_PREFIXES = (
    "/opt/task_grader", "/opt/task_infra", "/hidden", "/run/task",
    # The submit-time source snapshots (TASK_SNAPSHOT_DIR): the candidate's own
    # earlier sources, which a re-run must not be able to consult.
    "/var/lib/task",
    "/var/log", "/logs", "/proc", "/sys", "/root",
)

# ioctl(2) and rtnetlink constants for the shim's lo bring-up (never RTM_NEWADDR: #68).
_SIOCGIFFLAGS = 0x8913
_SIOCSIFFLAGS = 0x8914
_IFF_UP = 0x1
_RTM_NEWLINK = 16
_NLMSG_ERROR = 2
_NLM_F_REQUEST = 0x1
_NLM_F_ACK = 0x4


def _chown_tree(root: str) -> None:
    """Hand the whole tree to the candidate uid. Symlinks are re-owned, never followed."""
    for dirpath, _dirnames, filenames in os.walk(root):
        os.chown(dirpath, _CANDIDATE_UID, _CANDIDATE_GID)
        for name in filenames:
            os.lchown(os.path.join(dirpath, name), _CANDIDATE_UID, _CANDIDATE_GID)


def _candidate_env(env: dict[str, str]) -> dict[str, str]:
    """Drop credential-bearing variables without disturbing CUDA configuration."""
    return {
        key: value
        for key, value in env.items()
        if key.upper() not in _CREDENTIAL_ENV_NAMES
        and not any(marker in key.upper() for marker in _CREDENTIAL_ENV_MARKERS)
    }


def _ro_bind_overlaps_denied(candidate: str, prefix: str) -> bool:
    """Whether a ro_bind path overlaps a denied tree in EITHER direction.

    A bind carries the whole subtree, so `/run` exposes `/run/task` exactly as
    naming `/run/task` would; testing only "candidate is at or below prefix"
    would pass every parent of every denied path.
    """
    candidate = candidate.rstrip(os.sep) or os.sep
    prefix = prefix.rstrip(os.sep) or os.sep
    return (candidate == prefix
            or candidate.startswith(prefix + os.sep)      # below a denied tree
            or prefix.startswith(candidate + os.sep))     # carries one in


def command(
    argv: Sequence[str],
    *,
    artifact_dir: str,
    output_dir: str,
    venv_dir: str,
    models_dir: str | None = "/models",
    private_shm: bool = False,
    bind_owner_lifetime: bool = False,
    extra_ro_dirs: Sequence[str] = (),
    ro_binds: Sequence[str] = (),
) -> list[str]:
    """Build the bubblewrap command used for candidate execution.

    ``models_dir=None`` omits the model mount. ``private_shm=True`` overlays
    /dev/shm with a fresh tmpfs so separate candidate invocations cannot carry
    data through the outer container's shared-memory filesystem. Defaults retain
    the existing runtime contract. These switches are grader-owned.

    bind_owner_lifetime=True binds the netns shim to this caller and rearms
    that link after the jail's privilege drop. It does not create a session or
    change the caller's process-group cleanup.

    ``extra_ro_dirs`` read-only-binds additional absolute directories at their
    own paths, for interpreters whose stdlib or site-packages live outside the
    standard binds (a venv over a conda base needs its base prefix; a task may
    pin a second package venv for one leg). Purely additive: nothing changes
    when it is empty.

    ``ro_binds`` mounts additional AGENT-VISIBLE data directories read-only at
    their own paths (source == target, no remapping) — the seam train_reproduce
    tasks use to give the jailed rebuild its task data (e.g. ``/data``). It is
    for data the live agent could already read, so it widens no information
    asymmetry. The entries are grader-chosen, never agent-chosen: the
    validation below asserts the CALLER got it right (absolute, normalized,
    existing, and not overlapping the grader-private and runtime-control zones
    in EITHER direction) rather than defending against the candidate, and
    refuses instead of mounting.
    """
    artifact_dir = os.path.abspath(artifact_dir)
    output_dir = os.path.abspath(output_dir)
    venv_dir = os.path.abspath(venv_dir)
    checked_ro_binds = []
    for entry in ro_binds:
        path = os.path.abspath(entry)
        real = os.path.realpath(path)
        if path != entry:
            raise ValueError(f"ro_binds entry must be absolute and normalized: {entry!r}")
        # Both spellings: abspath keeps a POSIX leading '//' that a literal
        # prefix test would miss, and realpath resolves a symlinked entry.
        for candidate in (path, real):
            if candidate == "/" or any(
                _ro_bind_overlaps_denied(candidate, prefix)
                for prefix in _RO_BIND_DENIED_PREFIXES
            ):
                raise ValueError(f"ro_binds entry refused, caller bug (grader-private or control path): {entry!r}")
        if not os.path.isdir(real):
            raise ValueError(f"ro_binds entry is not an existing directory: {entry!r}")
        checked_ro_binds.append(path)

    cmd = [
        # Netns shim (this file, __main__): puts the ENTIRE jail in a fresh
        # user+net namespace pair before any privilege drop. bwrap must NOT
        # create the netns itself: --unshare-net unconditionally configures
        # loopback via netlink RTM_NEWADDR, which gVisor (Modal) does not
        # implement, so every candidate died before its first workload line
        # (issue #68). One deterministic path on every backend, no probing.
        sys.executable,
        "-I",
        os.path.abspath(__file__),
        ("--netns-exec-locked-affinity"
         if os.environ.get("TASK_CPU_AFFINITY_LOCK") == "1" else "--netns-exec"),
        "--",
        # Drop outer-container privilege before bwrap creates its user namespace.
        # uid 0 inside therefore maps to this unprivileged outer uid, not grader root.
        "setpriv",
        "--reuid", str(_CANDIDATE_UID),
        "--regid", str(_CANDIDATE_GID),
        "--clear-groups",
        "--no-new-privs",
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-uts",
        # Torch elastic's DYNAMIC rendezvous (--standalone / c10d) advertises
        # the worker bootstrap address from getfqdn(), NOT the rdzv endpoint,
        # so an inherited outer hostname sends every rank dialing a name that
        # either does not resolve (gVisor) or resolves to an address absent
        # from the lo-only jail netns (runc) — a guaranteed 300 s rendezvous
        # stall. "localhost" lands it on the jail's own lo via the ro-bound
        # /etc/hosts — a mapping the shim proves before the payload runs
        # (_localhost_resolves_to_loopback_or_die); only the already-private
        # UTS namespace is written (issue #92).
        "--hostname", "localhost",
        "--unshare-ipc",
        # No --unshare-net: the shim above already confined the jail to a netns
        # holding only lo, brought UP there so same-candidate ranks can meet on
        # 127.0.0.1 (torchrun/DDP rendezvous). No other interface and no route:
        # egress stays impossible. CUDA devices arrive via /dev regardless.
        "--unshare-cgroup-try",
        # Namespace root maps to the outer caller: no host authority, while files
        # written to the bound output retain verifier-readable ownership.
        "--uid", "0",
        "--gid", "0",
        "--proc", "/proc",
        # The outer container's /dev is trial-private and carries CUDA devices,
        # including non-nvidia* control nodes on some runtimes.
        "--dev-bind", "/dev", "/dev",
        "--tmpfs", "/tmp",
        "--dir", "/opt",
    ]
    if bind_owner_lifetime:
        cmd[4:4] = ["--owner-pid", str(os.getpid())]
    for path in ("/usr", "/usr/local", "/etc"):
        if os.path.exists(path):
            cmd += ["--ro-bind", path, path]
    for path in ("/bin", "/sbin", "/lib", "/lib64"):
        if os.path.islink(path):
            cmd += ["--symlink", os.readlink(path), path]
        elif os.path.exists(path):
            cmd += ["--ro-bind", path, path]

    cmd += ["--ro-bind", venv_dir, venv_dir]
    for path in extra_ro_dirs:
        path = os.path.abspath(path)
        if os.path.exists(path):
            cmd += ["--ro-bind", path, path]
    if private_shm:
        cmd += ["--tmpfs", "/dev/shm"]
    if models_dir is not None and os.path.exists(models_dir):
        cmd += ["--ro-bind", models_dir, "/models"]
    for path in checked_ro_binds:
        cmd += ["--ro-bind", path, path]

    cmd += [
        # Candidate source is input, never mutable; only /output is writable.
        "--ro-bind", artifact_dir, artifact_dir,
        "--bind", output_dir, "/output",
        "--chdir", artifact_dir,
        "--",
        *argv,
    ]
    return cmd


def _stage_back(
    staging: str, output_dir: str, *, everything: bool, names: Sequence[str]
) -> None:
    """Copy the candidate's /output view back into the caller's directory.

    ``everything`` is for a clean exit. Otherwise only ``names`` come back,
    so a failed run leaves its account of itself behind without leaving
    anything a caller could read as a result.
    """
    try:
        staged = os.listdir(staging)
    except OSError:
        return
    wanted = staged if everything else [n for n in staged if n in set(names)]
    for name in wanted:
        source = os.path.join(staging, name)
        destination = os.path.join(output_dir, name)
        try:
            source_is_dir = os.path.isdir(source) and not os.path.islink(source)
            # Earlier phases can leave candidate-controlled links in output_dir.
            # Never merge into their directory trees or write through such links
            # with the parent's privileges. Regular files retain their inode so
            # a caller's open diagnostic log remains connected to its pathname.
            if os.path.islink(destination):
                os.unlink(destination)
            elif os.path.isdir(destination):
                shutil.rmtree(destination)
            elif os.path.lexists(destination) and (source_is_dir or os.path.islink(source)):
                os.unlink(destination)
            if source_is_dir:
                shutil.copytree(source, destination, symlinks=True)
            else:
                shutil.copy2(source, destination, follow_symlinks=False)
        except OSError:
            # Best-effort for the diagnostics; a clean exit's own copy-back
            # is the caller's result and its failure must still surface.
            if everything:
                raise


def run(
    argv: Sequence[str],
    *,
    artifact_dir: str,
    output_dir: str,
    venv_dir: str,
    env: dict[str, str],
    timeout: float,
    extra_ro_dirs: Sequence[str] = (),
    ro_binds: Sequence[str] = (),
    models_dir: str | None = "/models",
    private_shm: bool = False,
    bind_owner_lifetime: bool = False,
    keep_output_names: Sequence[str] = (),
) -> subprocess.CompletedProcess[bytes]:
    """Run argv in the candidate jail and stage its /output back.

    ``keep_output_names`` names files that are staged back even when the run
    fails or is killed on its timeout. By default nothing is: the copy-back
    happens only on a clean exit, so a caller cannot mistake a dead run's
    leftovers for its result. But that also destroys anything the run wrote
    to explain itself, and the failure path is the one that needs explaining
    - a jailed leg that reported its per-pair cost into /output produced
    nothing at all on the walls it kept hitting. Name a diagnostic here and
    it survives; the result file should not be named, so that reading one
    still means the run finished.
    """
    if os.geteuid() != 0:
        raise PermissionError("candidate execution requires outer root to prepare ownership")

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # A dedicated /tmp staging directory avoids changing permissions or ownership
    # anywhere in the verifier's private directory tree.  The candidate sees only
    # /output; root stages inputs there and copies the resulting tree back.
    staging = tempfile.mkdtemp(prefix="task_candidate_output_")
    for name in os.listdir(output_dir):
        source = os.path.join(output_dir, name)
        destination = os.path.join(staging, name)
        if os.path.isdir(source) and not os.path.islink(source):
            shutil.copytree(source, destination, symlinks=True)
        else:
            shutil.copy2(source, destination, follow_symlinks=False)
    # The candidate owns its WHOLE /output view, recursively: root staged the copies
    # just above (and root staged any earlier run()'s results back into output_dir),
    # so a top-level-only chown would leave every pre-existing file root-owned and a
    # candidate that legitimately REWRITES one -- e.g. phase 2 of a multi-phase
    # grader updating a file phase 1 wrote -- would die on EACCES.
    _chown_tree(staging)

    def _mapped(value: str) -> str:
        if value == output_dir:
            return "/output"
        if value.startswith(output_dir + os.sep):
            return "/output/" + value[len(output_dir + os.sep):]
        return value

    candidate_argv = [_mapped(arg) for arg in argv]
    candidate_env = {key: _mapped(value) for key, value in _candidate_env(env).items()}
    try:
        proc = subprocess.run(
            command(
                candidate_argv,
                artifact_dir=artifact_dir,
                output_dir=staging,
                venv_dir=venv_dir,
                extra_ro_dirs=extra_ro_dirs,
                ro_binds=ro_binds,
                models_dir=models_dir,
                private_shm=private_shm,
                bind_owner_lifetime=bind_owner_lifetime,
            ),
            env=candidate_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        _stage_back(staging, output_dir, everything=proc.returncode == 0,
                    names=keep_output_names)
        return proc
    finally:
        # Whatever the run did - returned, failed, or was killed on its
        # timeout - the named diagnostics come back before staging is gone.
        _stage_back(staging, output_dir, everything=False, names=keep_output_names)
        shutil.rmtree(staging, ignore_errors=True)


def popen(
    argv: Sequence[str],
    *,
    artifact_dir: str,
    exchange_dir: str,
    venv_dir: str,
    env: dict[str, str],
    stdin: int | None = None,
    stdout: int | None = None,
    stderr=None,
    text: bool = False,
    extra_ro_dirs: Sequence[str] = (),
    ro_binds: Sequence[str] = (),
    models_dir: str | None = "/models",
    private_shm: bool = False,
    bind_owner_lifetime: bool = False,
) -> subprocess.Popen:
    """Launch a candidate in the same jail as ``run`` but keep its stdio wired
    to the caller, for parent-driven interactive protocols (e.g. a counted RPC
    over the worker's inherited stdin/stdout, where the parent meters every
    request the candidate makes).

    Differences from ``run``, both forced by interactivity:

    * ``exchange_dir`` is bound writable at ``/output`` DIRECTLY -- no staging
      copy, no copy-back -- because the parent and the candidate exchange files
      mid-flight and each side must see the other's writes immediately.  The
      tree is chowned RECURSIVELY to the candidate uid in place (pre-staged
      files become candidate-owned; files the parent writes DURING the run
      stay parent-owned, which is fine for read-and-unlink exchange), so
      callers MUST pass a dedicated per-run directory they created for this
      candidate, never a verifier-private tree.
    * The caller owns the lifecycle: deadline logic, stdout/stderr plumbing,
      and termination.  Killing the returned process (the netns shim) tears
      down the jail -- bwrap is the private pid namespace's init and dies with
      its parent, taking the whole candidate tree.

    argv and env values under ``exchange_dir`` are remapped to ``/output`` as
    in ``run``.  Note the remapping covers argv/env only: paths the parent
    writes INTO exchanged files (a request JSON, RPC messages) must already be
    ``/output``-relative, because the candidate resolves them inside the jail.
    """
    if os.geteuid() != 0:
        raise PermissionError("candidate execution requires outer root to prepare ownership")

    exchange_dir = os.path.abspath(exchange_dir)
    os.makedirs(exchange_dir, exist_ok=True)
    _chown_tree(exchange_dir)

    def _mapped(value: str) -> str:
        if value == exchange_dir:
            return "/output"
        if value.startswith(exchange_dir + os.sep):
            return "/output/" + value[len(exchange_dir + os.sep):]
        return value

    return subprocess.Popen(
        command(
            [_mapped(arg) for arg in argv],
            artifact_dir=artifact_dir,
            output_dir=exchange_dir,
            venv_dir=venv_dir,
            extra_ro_dirs=extra_ro_dirs,
            ro_binds=ro_binds,
            models_dir=models_dir,
            private_shm=private_shm,
            bind_owner_lifetime=bind_owner_lifetime,
        ),
        env={key: _mapped(value) for key, value in _candidate_env(env).items()},
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        text=text,
    )


def _netlink_loopback_up() -> None:
    """Bring 'lo' UP via rtnetlink RTM_NEWLINK(IFF_UP) when SIOCSIFFLAGS is unsupported.

    Only toggles IFF_UP on 'lo' inside the fresh private netns; never sends
    RTM_NEWADDR (#68), never creates interfaces or routes.
    """
    import socket
    import struct

    lo_index = socket.if_nametoindex("lo")
    seq = 1
    req = struct.pack(
        "=IHHIIBBHiII",
        32,
        _RTM_NEWLINK,
        _NLM_F_REQUEST | _NLM_F_ACK,
        seq,
        0,
        0,
        0,
        0,
        lo_index,
        _IFF_UP,
        _IFF_UP,
    )
    nl = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE)
    try:
        nl.settimeout(5.0)
        nl.bind((0, 0))
        sent = nl.sendto(req, (0, 0))
        if sent != len(req):
            raise OSError(f"short RTM_NEWLINK send ({sent}/{len(req)})")
        reply, peer = nl.recvfrom(4096)
    finally:
        nl.close()
    if peer != (0, 0):
        raise OSError(f"unexpected netlink sender {peer!r}")
    if len(reply) < 20:
        raise OSError(f"short RTM_NEWLINK ACK ({len(reply)} bytes)")
    nl_len, msg_type, _flags, rseq, _pid, nl_err = struct.unpack_from("=IHHIIi", reply, 0)
    if nl_len < 20 or nl_len > len(reply):
        raise OSError(f"malformed RTM_NEWLINK reply length ({nl_len}/{len(reply)})")
    if msg_type != _NLMSG_ERROR or rseq != seq:
        raise OSError(f"unexpected RTM_NEWLINK reply (type={msg_type}, seq={rseq})")
    if nl_err < 0:
        raise OSError(-nl_err, os.strerror(-nl_err))
    if nl_err > 0:
        raise OSError(f"invalid positive netlink error {nl_err}")


def _probe_loopback_tcp() -> None:
    """Prove 127.0.0.1 accepts a real TCP listen/connect/accept/echo round-trip."""
    import socket

    server = socket.socket()
    client = peer = None
    try:
        server.settimeout(5.0)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.create_connection(server.getsockname(), timeout=5.0)
        client.settimeout(5.0)
        peer, _ = server.accept()
        peer.settimeout(5.0)
        client.sendall(b"x")
        if peer.recv(1) != b"x":
            raise OSError("loopback echo mismatch")
    finally:
        if client is not None:
            client.close()
        if peer is not None:
            peer.close()
        server.close()


def _loopback_up_or_die() -> None:
    """Bring the private netns's lo UP and prove 127.0.0.1 works, or die.

    Runs in the shim child once the id maps land: uid 0 in the new userns,
    which owns the netns, so CAP_NET_ADMIN covers interface bring-up. runc and
    Linux KVM create lo DOWN and handle SIOCSIFFLAGS; older gVisor creates lo
    already UP and returns ENOTTY for SIOCSIFFLAGS; newer gVisor
    (google/gvisor@80f80e7ae) creates lo DOWN while still returning ENOTTY for
    SIOCSIFFLAGS, so when ioctl is unsupported and the initial 127.0.0.1 probe
    fails with EADDRNOTAVAIL, we bring lo UP once via rtnetlink
    RTM_NEWLINK(IFF_UP) and re-run the real TCP listen/connect/accept
    self-check as the sole arbiter. Multi-rank candidates (torchrun/DDP
    TCPStore rendezvous) need this loopback; it adds no reach beyond the jail
    because 127.0.0.1 here is namespace-private.

    Diagnostics go to stderr only — under ``popen()`` stdout is the caller's
    RPC channel. FAIL LOUD, NEVER OPEN: on any failure the payload never runs.
    """
    import errno
    import fcntl
    import socket
    import struct

    ioctl_error = ""
    ioctl_errno: int | None = None
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            ifreq = struct.pack("16sH22s", b"lo", 0, b"\0" * 22)
            flags = struct.unpack(
                "16sH22s", fcntl.ioctl(probe.fileno(), _SIOCGIFFLAGS, ifreq)
            )[1]
            if not flags & _IFF_UP:
                fcntl.ioctl(
                    probe.fileno(),
                    _SIOCSIFFLAGS,
                    struct.pack("16sH22s", b"lo", flags | _IFF_UP, b"\0" * 22),
                )
        except OSError as exc:
            ioctl_errno = exc.errno
            ioctl_error = f"; lo flags ioctl: {exc}"
        finally:
            probe.close()

        try:
            _probe_loopback_tcp()
        except OSError as exc:
            if (
                ioctl_errno in (errno.ENOTTY, errno.EOPNOTSUPP, errno.ENOSYS)
                and exc.errno == errno.EADDRNOTAVAIL
            ):
                _netlink_loopback_up()
                _probe_loopback_tcp()
            else:
                raise
    except OSError as exc:
        os.write(
            2,
            f"candidate_exec: loopback self-check failed: {exc}{ioctl_error}\n".encode(),
        )
        os._exit(125)


def _localhost_resolves_to_loopback_or_die() -> None:
    """Prove "localhost" resolves to loopback addresses only, or die.

    bwrap pins the jail hostname to "localhost" (issue #92), so torch
    elastic's getfqdn()-advertised bootstrap address is whatever the image
    resolves "localhost" to. Runs in the shim child: the same /etc the jail
    ro-binds and the same lo-only netns, so resolution here replicates the
    jail's exactly. An image whose /etc/hosts lacks `127.0.0.1 localhost`
    falls through nss files to DNS — unreachable in this netns, so it fails
    fast — and an image mapping localhost to a non-loopback address would
    send every rank dialing out of the jail: both die here in one line of
    stderr instead of stalling the first multi-rank candidate for 300 s.

    Diagnostics go to stderr only — under ``popen()`` stdout is the caller's
    RPC channel. FAIL LOUD, NEVER OPEN: on any failure the payload never runs.
    """
    import ipaddress
    import socket

    try:
        addresses = {info[4][0] for info in socket.getaddrinfo("localhost", 0)}
        rogue = sorted(a for a in addresses if not ipaddress.ip_address(a).is_loopback)
        if rogue:
            raise OSError(f"non-loopback addresses {rogue}")
    except (OSError, ValueError) as exc:
        os.write(
            2,
            f"candidate_exec: 'localhost' must resolve to loopback only "
            f"(does the image's /etc/hosts carry `127.0.0.1 localhost`?): {exc}\n".encode(),
        )
        os._exit(125)


def _lock_cpu_affinity() -> None:
    """Keep the inherited CPU set immutable throughout this candidate tree.

    An affinity mask alone is reversible by its own process. This inherited
    seccomp filter refuses sched_setaffinity for the native ABI and rejects
    alternate ABIs, including x32, before any candidate code can execute.
    Fork, threads, and exec retain both the mask and the filter.
    """
    import ctypes
    import errno
    import platform

    architectures = {
        "x86_64": (0xC000003E, 203),
        "aarch64": (0xC00000B7, 122),
    }
    try:
        audit_arch, syscall = architectures[platform.machine()]
    except KeyError as exc:
        raise OSError("CPU affinity enforcement requires x86_64 or aarch64") from exc

    class Instruction(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                    ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort),
                    ("instructions", ctypes.POINTER(Instruction))]

    deny = 0x00050000 | errno.EPERM
    instructions = (Instruction * 9)(
        Instruction(0x20, 0, 0, 4),              # load seccomp_data.arch
        Instruction(0x15, 1, 0, audit_arch),
        Instruction(0x06, 0, 0, deny),
        Instruction(0x20, 0, 0, 0),              # load seccomp_data.nr
        Instruction(0x45, 0, 1, 0x40000000),     # reject the x32 ABI
        Instruction(0x06, 0, 0, deny),
        Instruction(0x15, 0, 1, syscall),
        Instruction(0x06, 0, 0, deny),
        Instruction(0x06, 0, 0, 0x7FFF0000),     # SECCOMP_RET_ALLOW
    )
    program = Program(len(instructions), instructions)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:         # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "cannot lock candidate privileges")
    if libc.prctl(22, 2, ctypes.byref(program), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot enforce candidate CPU affinity")


def _arm_parent_death(expected_parent: int) -> None:
    """Arm a trusted shim, then close the parent-exited-before-prctl race."""
    try:
        import ctypes

        if (ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0
                or os.getppid() != expected_parent):
            raise OSError("cannot bind parent lifetime")
    except Exception:
        os.write(2, b"candidate_exec: parent lifetime binding failed\n")
        os._exit(125)


def _netns_exec(
    argv: Sequence[str], *, lock_affinity: bool = False, owner_pid: int | None = None
) -> None:
    """Exec ``argv`` inside a fresh user+net namespace pair; never returns.

    Replaces bwrap's ``--unshare-net``, which cannot work under gVisor (Modal):
    bwrap insists on bringing loopback up via netlink RTM_NEWADDR, and gVisor
    does not implement it (issue #68). Creating the pair here needs no
    capability (userns first, netns owned by it) and configures exactly one
    thing — lo is brought UP by ioctl and verified with a live socket pair
    (``_loopback_up_or_die``) — so runc and gVisor take the same code path.
    The parent (outer root) writes the FULL uid/gid maps so the downstream
    ``setpriv --reuid 65534`` and bwrap's own ``--uid 0`` mapping keep working
    unchanged. setgroups is deliberately not written: a CAP_SETGID parent may
    write gid_map directly, and gVisor rejects the setgroups write while
    accepting the map.

    FAIL LOUD, NEVER OPEN: every setup failure kills the child before it can
    exec and exits nonzero. There is no fallback that would run the candidate
    on the host network.
    """
    import ctypes

    if owner_pid is not None:
        _arm_parent_death(owner_pid)
        prefix = ("setpriv", "--reuid", str(_CANDIDATE_UID),
                  "--regid", str(_CANDIDATE_GID), "--clear-groups", "--no-new-privs")
        if tuple(argv[:len(prefix) + 1]) != (*prefix, "bwrap"):
            os.write(2, b"candidate_exec: invalid owner-bound jail command\n")
            os._exit(125)
        argv = [*argv[:len(prefix)], sys.executable, "-I", "-c",
                _OWNER_LIFETIME_GUARD, str(os.getpid()), *argv[len(prefix):]]

    if lock_affinity:
        _lock_cpu_affinity()

    child_ready_r, child_ready_w = os.pipe()
    maps_done_r, maps_done_w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: unshare, wait for the maps, exec the jail
        os.close(child_ready_r)
        os.close(maps_done_w)
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.unshare(_CLONE_NEWUSER | _CLONE_NEWNET) != 0:
            error = os.strerror(ctypes.get_errno())
            os.write(2, f"candidate_exec: unshare(user|net) failed: {error}\n".encode())
            os._exit(125)
        os.write(child_ready_w, b"x")
        os.close(child_ready_w)
        if os.read(maps_done_r, 1) != b"x":  # parent could not write the maps
            os._exit(125)
        os.close(maps_done_r)
        _loopback_up_or_die()
        _localhost_resolves_to_loopback_or_die()
        try:
            os.execvp(argv[0], list(argv))
        except OSError as exc:
            os.write(2, f"candidate_exec: exec {argv[0]!r} failed: {exc}\n".encode())
        os._exit(126)

    # Parent: map the full id range into the child's new user namespace.
    os.close(child_ready_w)
    os.close(maps_done_r)
    ready = os.read(child_ready_r, 1) == b"x"  # EOF means the child already failed
    os.close(child_ready_r)
    if ready:
        name = "uid_map"
        try:
            for name in ("uid_map", "gid_map"):
                with open(f"/proc/{pid}/{name}", "wb") as stream:
                    stream.write(_FULL_ID_MAP)
            os.write(maps_done_w, b"x")
        except OSError as exc:
            print(f"candidate_exec: {name} write failed: {exc}", file=sys.stderr)
            os.kill(pid, signal.SIGKILL)
    os.close(maps_done_w)
    _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    modes = {"--netns-exec", "--netns-exec-locked-affinity"}
    owner_pid = None
    payload_start = 3
    if len(sys.argv) > 2 and sys.argv[2] == "--owner-pid":
        try:
            owner_pid = int(sys.argv[3])
        except (ValueError, IndexError):
            os._exit(125)
        if owner_pid <= 0:
            os._exit(125)
        payload_start = 5
    if (len(sys.argv) <= payload_start or sys.argv[1] not in modes
            or sys.argv[payload_start - 1] != "--"):
        if owner_pid is not None:
            os._exit(125)
        sys.exit("usage: candidate_exec.py --netns-exec[\u002dlocked-affinity] -- ARGV...")
    _netns_exec(sys.argv[payload_start:],
                lock_affinity=sys.argv[1] == "--netns-exec-locked-affinity",
                owner_pid=owner_pid)
