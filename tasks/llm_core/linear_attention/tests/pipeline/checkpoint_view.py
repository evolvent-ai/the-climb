"""Give a sandbox read-only access to a public model checkpoint.

The original run may live below a grader-private directory (umask 077).
Copy only model files into a fresh traversable directory; never relax the
original directory or expose verifier logs, targets, or evaluation data.
"""
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import tempfile


@contextmanager
def checkpoint_view(run_dir):
    with tempfile.TemporaryDirectory(prefix="task_checkpoint_view_") as temporary:
        os.chmod(temporary, 0o755)
        for name in ("ckpt.pt", "meta.json"):
            source = Path(run_dir) / name
            if name == "meta.json" and not source.is_file():
                continue
            destination = Path(temporary) / name
            shutil.copyfile(source, destination)
            destination.chmod(0o644)
        yield temporary
