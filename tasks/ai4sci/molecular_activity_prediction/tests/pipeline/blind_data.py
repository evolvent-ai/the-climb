"""Private provenance and train-only target transforms for the blind handout."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

from common import EvaluationError, GRADER_DIR, digest, stable_bytes

PROTOCOL = 'blind_train_final_v1'
PUBLIC_FIELDS = ['sample_id', 'smiles', 'target']


def manifest(grader_dir: Path = GRADER_DIR) -> dict:
    core = json.loads(stable_bytes(grader_dir / 'data/manifest.json', 2 * 1024**2))
    entry = core.get('blind_data', {})
    if entry.get('manifest_file') != 'blind/manifest.json' or entry.get('protocol') != PROTOCOL:
        raise EvaluationError('blind_manifest_path_mismatch')
    raw = stable_bytes(grader_dir / 'data/blind/manifest.json', 2 * 1024**2)
    if digest(raw) != entry.get('manifest_sha256'):
        raise EvaluationError('blind_manifest_checksum_mismatch')
    value = json.loads(raw)
    sources, transforms = value.get('sources'), value.get('source_target_transforms', {})
    if (value.get('schema_version') != 1 or value.get('protocol') != PROTOCOL
            or not isinstance(sources, list) or len(sources) != 7 or len(set(sources)) != 7
            or set(transforms) != set(sources) or value.get('public_dev') is not False
            or value.get('source_identity_public') is not False
            or value.get('prediction_inputs') != ['smiles']
            or value.get('transforms_fit_on') != 'issued_training_rows_only'
            or value.get('reference_selection') != 'fixed_configuration_final_checkpoint'
            or set(value.get('files', {})) != {'train.csv', 'final_test.csv', 'train_members.json'}
            or value.get('public_manifest_sha256') != entry.get('public_manifest_sha256')):
        raise EvaluationError('invalid_blind_manifest')
    for source in sources:
        transform = transforms[source]
        if (any(type(transform.get(k)) not in (int, float) or not math.isfinite(transform[k]) for k in ('mean', 'scale'))
                or transform['scale'] <= 0
                or transform.get('training_observations') != value['splits']['train']['sources'][source]):
            raise EvaluationError('invalid_train_target_transform')
    return value


def checked_data(split: str, grader_dir: Path = GRADER_DIR) -> bytes:
    if split not in {'train', 'final_test'}:
        raise EvaluationError('unknown_split')
    info = manifest(grader_dir)
    name = split + '.csv'
    raw = stable_bytes(grader_dir / 'data/blind' / name, 8 * 1024**2)
    if digest(raw) != info['files'][name]:
        raise EvaluationError('blind_data_checksum_mismatch')
    return raw


def stage_public(source: Path, grader_dir: Path = GRADER_DIR) -> None:
    private = manifest(grader_dir)
    raw = stable_bytes(grader_dir / 'data/blind/public_manifest.json', 2 * 1024**2)
    if digest(raw) != private['public_manifest_sha256']:
        raise EvaluationError('blind_public_manifest_checksum_mismatch')
    public = json.loads(raw)
    if (set(public) != {'schema_version', 'protocol', 'columns', 'files', 'training_observations',
                        'unique_training_molecules', 'development_set', 'prediction_inputs', 'target',
                        'preprocessing', 'split_policy'}
            or public['protocol'] != PROTOCOL or public['columns'] != PUBLIC_FIELDS
            or public['development_set'] is not False or public['prediction_inputs'] != ['smiles']
            or set(public['files']) != {'train.csv'}):
        raise EvaluationError('blind_public_boundary_mismatch')
    training = checked_data('train', grader_dir)
    if digest(training) != public['files']['train.csv']:
        raise EvaluationError('blind_public_data_checksum_mismatch')
    reader = csv.DictReader(io.StringIO(training.decode()))
    rows = list(reader)
    if reader.fieldnames != PUBLIC_FIELDS or len(rows) != public['training_observations']:
        raise EvaluationError('blind_training_schema_mismatch')
    destination = source / 'data'
    destination.mkdir()
    (destination / 'manifest.json').write_bytes(raw)
    (destination / 'train.csv').write_bytes(training)


def native_predictions(predicted, rows, grader_dir: Path = GRADER_DIR):
    info = manifest(grader_dir)
    if not isinstance(predicted, list) or len(predicted) != len(rows):
        raise ValueError('prediction count mismatch')
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in predicted):
        raise ValueError('predictions must be finite numbers')
    if set(row['source_id'] for row in rows) != set(info['sources']):
        raise ValueError('all scoring sources are required')
    transforms = info['source_target_transforms']
    native = [value * transforms[row['source_id']]['scale'] + transforms[row['source_id']]['mean']
              for value, row in zip(predicted, rows)]
    if not all(math.isfinite(value) for value in native):
        raise ValueError('non-finite inverse target transform')
    return native
