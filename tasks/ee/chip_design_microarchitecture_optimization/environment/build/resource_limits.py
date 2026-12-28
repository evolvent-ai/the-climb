"""Native resource accounting for trusted controllers, separate from isolation.

Candidate code still uses the shared candidate executor. A detached process supervisor
owns this context so caller death cannot abandon a limited process tree.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
import uuid


@dataclass(frozen=True)
class ResourceLimits:
    cpu_equivalents: float
    memory_mib: int
    delegate_children: bool = False

    def __post_init__(self):
        if (type(self.cpu_equivalents) not in (int, float)
                or not math.isfinite(self.cpu_equivalents) or not 0 < self.cpu_equivalents <= 128
                or type(self.memory_mib) is not int or not 16 <= self.memory_mib <= 1048576
                or type(self.delegate_children) is not bool):
            raise ValueError('Invalid trusted resource limits')


def counters(path: Path) -> dict:
    return {key: int(value) for key, value in
            (line.split() for line in path.read_text().splitlines())}


def members(group: Path) -> list[int]:
    result = set()
    for path in [group / 'cgroup.procs', *group.rglob('cgroup.procs')]:
        try:
            result.update(int(pid) for pid in path.read_text().split())
        except FileNotFoundError:
            pass  # A nested supervisor has finished removing its group.
    return sorted(result)


class NativeBudget:
    """One native cgroup, owned and closed by the surviving process supervisor."""

    def __init__(self, limits: ResourceLimits, parent: Path):
        base = Path('/sys/fs/cgroup')
        parent = parent.resolve()
        if not (base / 'cgroup.controllers').is_file() or (parent != base and base not in parent.parents):
            raise RuntimeError('A native cgroup-v2 parent is required')
        self.limits = limits
        self.group = parent / ('task-noc-eval-' + uuid.uuid4().hex)
        self.payload = self.group
        self.group.mkdir()
        try:
            cpu_max = f'{round(limits.cpu_equivalents * 100000)} 100000'
            (self.group / 'cpu.max').write_text(cpu_max)
            (self.group / 'memory.max').write_text(str(limits.memory_mib * 1024**2))
            (self.group / 'memory.swap.max').write_text('0')
            (self.group / 'memory.oom.group').write_text('1')
            if ((self.group / 'cpu.max').read_text().strip() != cpu_max
                    or int((self.group / 'memory.max').read_text()) != limits.memory_mib * 1024**2):
                raise RuntimeError('Native resource-limit readback differs')
            if limits.delegate_children:
                (self.group / 'cgroup.subtree_control').write_text('+cpu +memory')
                self.payload = self.group / 'controller'
                self.payload.mkdir()
        except BaseException:
            if self.payload != self.group and self.payload.exists():
                self.payload.rmdir()
            self.group.rmdir()
            raise

    def environment(self, original: dict) -> dict:
        environment = dict(original)
        environment.pop('TASK_NOC_RESOURCE_PARENT', None)
        if self.limits.delegate_children:
            environment['TASK_NOC_RESOURCE_PARENT'] = str(self.group)
        return environment

    def assign_child(self) -> None:
        (self.payload / 'cgroup.procs').write_text('0')

    def terminate(self) -> None:
        if counters(self.group / 'cgroup.events')['populated']:
            (self.group / 'cgroup.kill').write_text('1')

    def close(self) -> dict:
        record = {'limits': asdict(self.limits), 'backend': 'native cgroup v2',
                  'cgroup': str(self.group),
                  'memory_method': 'kernel memory.peak including descendants and charged file cache',
                  'pids_before_cleanup': members(self.group)}
        self.terminate()
        for _ in range(100):
            if not counters(self.group / 'cgroup.events')['populated']:
                break
            time.sleep(.05)
        record.update(remaining_pids=members(self.group), cpu_stat=counters(self.group / 'cpu.stat'),
                      memory_events=counters(self.group / 'memory.events'),
                      peak_memory_bytes=int((self.group / 'memory.peak').read_text()))
        for child in sorted((p for p in self.group.rglob('*') if p.is_dir()),
                            key=lambda p: len(p.parts), reverse=True):
            child.rmdir()
        self.group.rmdir()
        return record
