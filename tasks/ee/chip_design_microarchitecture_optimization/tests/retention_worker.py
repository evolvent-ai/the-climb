"""Fixed trusted compaction entrypoint, launched only after work-group reaping."""

import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.retention import compact_workspace


def write_receipt(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main(workspace: Path, receipt: Path) -> int:
    # This diagnostic survives a later SIGKILL, OOM or timeout. The supervisor
    # supplies the definitive exit/timeout status and native resource receipt.
    result = {'ok': False, 'error': 'The retention worker has not completed'}
    write_receipt(receipt, result)
    try:
        result = {'ok': True, 'report': compact_workspace(workspace)}
    except Exception as error:
        result = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
        traceback.print_exc()
    write_receipt(receipt, result)
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Expected a private workspace and retention receipt path')
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
