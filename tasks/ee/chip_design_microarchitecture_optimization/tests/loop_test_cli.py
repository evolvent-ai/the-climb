#!/usr/bin/env python3
"""Private feedback backend; the public client decodes the exact flat Q5 response."""

from contextlib import redirect_stdout
import argparse
import json
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'environment'))


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    from feedback import encode_feedback
    from pipeline.entry import run_installed, sanitize_environment

    try:
        sanitize_environment()
        with redirect_stdout(sys.stderr):
            result = run_installed()
        feedback = result['feedback']
        output = encode_feedback(feedback)
    except (TimeoutError, subprocess.TimeoutExpired) as error:
        print(f'NoC evaluation unavailable: {type(error).__name__}: {error}', file=sys.stderr)
        print(json.dumps({'ok': False, 'error': 'evaluation_timeout'}))
        return 1
    except Exception as error:
        print(f'NoC evaluation unavailable: {type(error).__name__}: {error}', file=sys.stderr)
        print(json.dumps({'ok': False, 'error': 'evaluation_failed'}))
        return 1
    print(json.dumps(output, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
