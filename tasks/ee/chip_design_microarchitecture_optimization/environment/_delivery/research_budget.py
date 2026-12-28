"""Twelve-hour agent phase followed by a separate, bounded final verifier."""
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

AGENT_SECONDS = 43200
FINAL_SECONDS = 7200
TOTAL_SECONDS = AGENT_SECONDS + FINAL_SECONDS
STATE = Path('/opt/task_grader/noc/research_budget.json')
BODY_SECONDS = AGENT_SECONDS - 100
TERMINAL = STATE.with_suffix('.terminal.json')
ADMISSION = STATE.with_suffix('.admitted.json')
CLAIM = STATE.with_suffix('.final.json')
EVALUATION_LOCK = Path('/var/lib/task-noc/evaluation.lock')
OUTPUT = Path('/logs/verifier')
VERIFY = ['/usr/bin/unshare', '--mount', '--pid', '--fork', '--mount-proc',
          '--propagation', 'private', '--kill-child=KILL', '--',
          '/usr/bin/python3', '-I', '/opt/task_grader/noc/tests/verify.py']


def remaining_final(started, now):
    if not math.isfinite(started) or not math.isfinite(now) or now < started:
        raise ValueError('Invalid monotonic research clock')
    return max(0.0, min(float(FINAL_SECONDS), started + TOTAL_SECONDS - now))


def start(path=STATE):
    if os.geteuid() != 0:
        raise PermissionError('Only the deployment controller starts the research window')
    record = {'started_monotonic': time.monotonic(), 'total_seconds': TOTAL_SECONDS,
              'agent_seconds': AGENT_SECONDS, 'final_seconds': FINAL_SECONDS,
              'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    # A repeated start must never extend the research window.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(descriptor, 'w') as output:
        json.dump(record, output)
        output.flush()
        os.fsync(output.fileno())
    return record


def read_start(path=STATE):
    if path.is_symlink() or path.stat().st_uid != 0 or path.stat().st_mode & 0o222:
        raise ValueError('Research deadline must be root-owned and immutable to the candidate')
    record = json.loads(path.read_text())
    if record['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        raise ValueError('Research deadline belongs to a different boot')
    if (record['total_seconds'], record['agent_seconds'], record['final_seconds']) != (TOTAL_SECONDS, AGENT_SECONDS, FINAL_SECONDS):
        raise ValueError('Research budget mismatch')
    return record['started_monotonic']


def protected_write(path, record):
    if os.geteuid() != 0:
        raise PermissionError('Root controller required')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, 'w') as output:
        json.dump(record, output)
        output.flush()
        os.fsync(output.fileno())


def protected_read(path):
    if path.is_symlink() or path.stat().st_uid != 0 or path.stat().st_mode & 0o222:
        raise ValueError('Expected immutable root controller record')
    return json.loads(path.read_text())


class SupervisorSignal(BaseException):
    def __init__(self, number):
        self.number = number


def namespace_exec(expected_parent, command):
    """Keep the trusted final namespace bound to the exact supervising helper."""
    import ctypes
    if list(command[:9]) != VERIFY[:9] or expected_parent <= 0:
        raise ValueError('Unexpected trusted namespace command')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG failed')
    # If the parent died before signal installation, do not launch anything.
    if os.getppid() != expected_parent:
        raise SystemExit(125)
    os.execv(command[0], command)


def supervise(command, allowance, terminal=None):
    """Wait for jail exit before receipt, including tmux TERM/HUP teardown."""
    if list(command[:9]) == VERIFY[:9]:
        command = ['/usr/bin/python3', '-I', __file__, '_namespace_exec', str(os.getpid()), *command]
    process = subprocess.Popen(command, start_new_session=True)
    watched = (signal.SIGTERM, signal.SIGHUP)
    previous = {number: signal.getsignal(number) for number in watched}

    def interrupted(number, frame):
        # Repeated tmux/host signals cannot interrupt kill/wait/receipt cleanup.
        for item in watched:
            signal.signal(item, signal.SIG_IGN)
        raise SupervisorSignal(number)

    for number in watched:
        signal.signal(number, interrupted)
    try:
        try:
            code = process.wait(timeout=max(0, allowance))
        except subprocess.TimeoutExpired:
            code = 124
        except SupervisorSignal as error:
            code = 128 + error.number
        finally:
            # Once exiting, protect kill/wait and the terminal callback from HUP.
            for number in watched:
                signal.signal(number, signal.SIG_IGN)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        if terminal is not None:
            terminal(code)
        return code
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def agent(command):
    started = read_start()
    allowance = started + BODY_SECONDS - time.monotonic()
    if allowance <= 0:
        raise RuntimeError('Agent body deadline already expired')
    return supervise(command, allowance, terminal=lambda code: protected_write(
        TERMINAL, {'started_monotonic': started, 'return_code': code}))


def read_terminal(started):
    record = protected_read(TERMINAL)
    if record['started_monotonic'] != started:
        raise ValueError('Terminal receipt does not match this window')
    return record


def drain():
    started = read_start()
    read_terminal(started)
    deadline = started + AGENT_SECONDS
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Research window expired before feedback cleanup')
    completed = subprocess.run(
        ['/usr/bin/python3', '-I', '/opt/task_infra/loop_test.py', 'drain'],
        check=True, capture_output=True, timeout=min(40, remaining),
    )
    receipt = json.loads(completed.stdout)
    if receipt.get('ok') is not True or receipt.get('draining') is not True:
        raise RuntimeError('The feedback service did not drain')
    # The daemon can reap its direct subprocess before the evaluator's
    # detached supervisor releases the shared workspace and cgroups.
    fd = os.open(EVALUATION_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as lease:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(min(0.1, remaining))
            else:
                return {'ok': True, 'draining': True}
    raise TimeoutError('Feedback evaluation still owns the workspace')


def admit(profile):
    started = read_start()
    if profile not in ('native', 'terminus', 'oracle'):
        raise ValueError('Unknown profile')
    read_terminal(started)
    if time.monotonic() > started + AGENT_SECONDS:
        raise ValueError('Agent cleanup exceeded phase budget')
    protected_write(ADMISSION, {'started_monotonic': started, 'profile': profile})


def final_run(command=VERIFY, path=STATE):
    started = read_start(path)
    if protected_read(ADMISSION)['started_monotonic'] != started:
        raise ValueError('Final requires matching terminal/drain admission')
    allowance = remaining_final(started, time.monotonic())
    if allowance <= 0:
        return 124
    protected_write(CLAIM, {'started_monotonic': started})
    return supervise(command, remaining_final(started, time.monotonic()))


def failure(reason, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    # Remove either Harbor reward format before recording a failed/incomplete run.
    for name in ('reward.txt', 'reward.json', 'reward_detail.json'):
        (output / name).unlink(missing_ok=True)
    detail = {'reward': 0.0, 'evaluation_completed': False,
              'budget_failure': reason, 'native_cleanup_receipt_complete': False}
    for name, record in [('reward_detail.json', detail), ('reward.json', {'reward': 0.0})]:
        temporary = output / (name + '.budget-tmp')
        with temporary.open('x') as stream:
            json.dump(record, stream)
        os.replace(temporary, output / name)


def final(command=VERIFY, path=STATE, output=OUTPUT):
    failure('final_not_completed', output)
    try:
        code = final_run(command, path)
        if code != 0:
            failure('deadline_or_verifier_exit_' + str(code), output)
        return code
    except Exception as error:
        failure(type(error).__name__ + ': ' + str(error), output)
        return 125


if __name__ == '__main__':
    if len(sys.argv) > 3 and sys.argv[1] == '_namespace_exec':
        namespace_exec(int(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1:] == ['start']:
        print(json.dumps(start()))
    elif sys.argv[1:] == ['final']:
        raise SystemExit(final())
    elif sys.argv[1:3] == ['agent', '--'] and len(sys.argv) > 3:
        raise SystemExit(agent(sys.argv[3:]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'admit':
        admit(sys.argv[2])
    elif sys.argv[1:] == ['drain']:
        print(json.dumps(drain()))
    elif sys.argv[1:] == ['terminal']:
        print(json.dumps(read_terminal(read_start())))
    else:
        raise SystemExit('Expected start, agent -- command, terminal, drain, admit PROFILE, or final')
