"""Join independent post-route checks; enable flag is not an isolation proof.

The grader retains its shared executor and native resource/cleanup supervisor.
Public direct make has no such guarantee merely from this enable flag.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    if os.environ.get('TASK_POSTROUTE_ISOLATED') != '1':
        raise RuntimeError('Post-route parallel checks are not enabled')
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    log = Path(env['LOG_DIR'])
    # This exact producer has already emitted and closed the final geometry.
    # -o skips that prerequisite only, not GDS/technology/deck prerequisites.
    commands = [
        ['tclsh', str(root / 'lec.tcl')],
        ['make', '-C', '/OpenROAD-flow-scripts/flow',
         'DESIGN_CONFIG=' + env['DESIGN_CONFIG'],
         '-o', str(log / '6_report.log'), 'drc'],
    ]
    jobs = []
    streams = []
    stopped = False
    parent = os.getppid()

    def cancel(signum, frame):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, cancel)
    try:
        for name, command in zip(('lec', 'geometry'), commands):
            stream = (log / ('overlap_' + name + '.log')).open('xb')
            streams.append(stream)
            jobs.append(subprocess.Popen(command, env=env, stdout=stream,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        start_new_session=True))
        while True:
            codes = [job.poll() for job in jobs]
            if stopped or os.getppid() != parent:
                raise RuntimeError('Parent lost or branch join cancelled')
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError('Post-route branch failed: ' + repr(codes))
            if all(code == 0 for code in codes):
                return
            time.sleep(.05)
    finally:
        # Kill process groups even if their original leaders already exited.
        # The existing enclosing namespace/cgroup handles escaped descendants.
        for job in jobs:
            try:
                os.killpg(job.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for job in jobs:
            job.wait(timeout=10)
        for stream in streams:
            stream.close()


if __name__ == '__main__':
    main()
