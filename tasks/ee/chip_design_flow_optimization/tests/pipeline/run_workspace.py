"""Own one exact scratch tree even when the official oracle is force-cancelled."""
from __future__ import annotations

import math
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


_CLEANUP_SUPERVISOR = r'''
import os, select, shutil, stat, sys, time
root, device, inode, deadline = sys.argv[1:]
identity = (int(device), int(inode))
deadline = float(deadline)

def owned_root_exists():
    try:
        info = os.lstat(root)
    except FileNotFoundError:
        return False
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or (info.st_dev, info.st_ino) != identity):
        raise RuntimeError("run scratch identity changed; refusing cleanup")
    return True

if not shutil.rmtree.avoids_symlink_attacks or not owned_root_exists():
    raise RuntimeError("run scratch cleanup cannot be established safely")
os.write(1, b"ready\n")
normal_release = False
while time.monotonic() < deadline:
    readable, _, _ = select.select([0], [], [], min(0.1, max(0.0, deadline - time.monotonic())))
    if readable:
        normal_release = os.read(0, 1) == b"C"
        break
# On abrupt cancellation the EDA lifelines and the shared candidate executor
# terminate their own process trees first. They do not inherit this lifeline.
if not normal_release:
    time.sleep(1.0)
if owned_root_exists():
    shutil.rmtree(root)
'''


@contextmanager
def run_workspace(*, deadline: float, parent: str | Path = "/tmp") -> Iterator[Path]:
    """Create a supervised scratch root before any substantial capture or EDA work.

    The supervisor has a separate session from the cancellable oracle process
    group. Its pipe closes on oracle death, including SIGKILL. It removes only
    this newly allocated, inode-checked root, never a pattern of older runs.
    The absolute deadline also bounds a mistakenly retained lifeline.
    """
    if not math.isfinite(deadline) or deadline <= time.monotonic():
        raise ValueError("run workspace deadline has expired")
    root = Path(tempfile.mkdtemp(prefix="openroad_run_", dir=parent)).absolute()
    root.chmod(0o711)
    identity = root.stat()
    supervisor = None
    try:
        supervisor = subprocess.Popen(
            [sys.executable, "-I", "-c", _CLEANUP_SUPERVISOR, str(root),
             str(identity.st_dev), str(identity.st_ino), str(deadline)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
            close_fds=True, start_new_session=True,
        )
        readable, _, _ = select.select([supervisor.stdout], [], [], min(5.0, max(0.0, deadline - time.monotonic())))
        if not readable or os.read(supervisor.stdout.fileno(), 16) != b"ready\n":
            raise OSError("run scratch cleanup supervisor did not become ready")
        supervisor.stdout.close()
        yield root
    finally:
        if supervisor is None:
            shutil.rmtree(root)
        else:
            try:
                os.write(supervisor.stdin.fileno(), b"C")
            except BrokenPipeError:
                pass
            finally:
                supervisor.stdin.close()
                supervisor.stdout.close()
            # Do not kill a cleaner on timeout: it must finish reclaiming the
            # precise owned tree even if the enclosing official run has ended.
            supervisor.wait(timeout=max(0.1, deadline - time.monotonic()))
            if supervisor.returncode != 0 or root.exists():
                raise OSError("run scratch cleanup failed")
