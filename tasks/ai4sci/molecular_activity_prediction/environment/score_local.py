#!/usr/bin/env python3
"""Training-fit diagnostics only; no validation or hidden-test feedback."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from interface import APP_DIR, load_config, predictions_vector, run_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=APP_DIR / 'config.yaml')
    parser.add_argument('--ckpt', type=Path, default=APP_DIR / 'runs/latest')
    args = parser.parse_args()
    config = load_config(args.config)
    with Path(run_value(config, 'train_csv')).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('training data is empty')
    from solution import predict
    values = predictions_vector(predict([row['smiles'] for row in rows], str(args.ckpt),
                                        int(run_value(config, 'seed')), config), len(rows))
    targets = [float(row['target']) for row in rows]
    mean = math.fsum(targets) / len(targets)
    total = math.fsum((value - mean) ** 2 for value in targets)
    error = math.fsum((actual - predicted) ** 2 for actual, predicted in zip(targets, values))
    result = {'r2': 1 - error / total if total else None, 'n': len(rows)}
    print(json.dumps({'split': 'train', 'training_fit_only': True, 'metrics': result}, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
