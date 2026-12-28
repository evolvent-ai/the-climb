"""Capture router RTL and verify the task's fixed handout declarations."""

from pathlib import Path
import json
import sys


TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'environment/build'))
from submission import capture as capture_router


def capture(source: Path, baseline: Path, target: Path) -> dict:
    record = capture_router(source, baseline, target)
    lock = json.loads((TASK / 'environment/source_lock.json').read_text())
    if record['baseline_sha256'] != lock['baseline_hardware_sha256']:
        raise ValueError('The source context differs from the pinned original baseline')
    for name in ('hw/floo_pkg.sv', 'hw/synth/floo_synth_nw_2tiles.sv'):
        if (target / name).read_bytes() != (TASK / 'tests/_handout' / name).read_bytes():
            raise ValueError(f'Captured fixed context differs from the task handout: {name}')
    return record
