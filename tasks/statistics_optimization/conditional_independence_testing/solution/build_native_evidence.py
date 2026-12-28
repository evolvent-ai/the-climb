#!/usr/bin/env python3
"""Bind an archived native submission to its fresh immutable qualification."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile

import sign_release as release


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_frozen_sources(files: dict[str, str], evidence: Path) -> None:
    """Verify original lineage against archived source bytes, never renamed live code."""
    for name, expected in files.items():
        path = evidence / "frozen_sources" / name
        if sha(path) != expected:
            raise ValueError(f"frozen release source changed: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial-dir', type=Path, required=True)
    parser.add_argument('--qualification-dir', type=Path, required=True)
    parser.add_argument('--formal-report', type=Path, required=True)
    parser.add_argument('--image-digest-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evidence = release.TESTS / 'ladder/origin'
    source_freeze = evidence / 'release_source_freeze.json'
    source = read(evidence / 'native_v2_source_freeze.json')
    scaffold_path = evidence / 'native_v2_scaffold_audit.json'
    scaffold = read(scaffold_path)
    commitment = read(evidence / 'qualification_commitment.json')
    if (commitment['source_freeze_sha256'] != sha(source_freeze)
            or datetime.fromisoformat(commitment['generated_at_utc'])
            <= datetime.fromisoformat(read(source_freeze)['frozen_at_utc'])):
        raise ValueError('qualification was not committed after source freeze')
    validate_frozen_sources(read(source_freeze)['files'], evidence)
    for name, expected in source['evidence'].items():
        if sha(args.trial_dir / name) != expected:
            raise ValueError(f'native origin evidence changed: {name}')
    for name, expected in scaffold['evidence'].items():
        if sha(args.trial_dir / name) != expected:
            raise ValueError(f'native trajectory changed: {name}')
    for name, expected in source['candidate_files'].items():
        if (sha(args.trial_dir / 'artifacts/app' / name) != expected
                or sha(release.TASK / 'solution/L3' / name) != expected):
            raise ValueError(f'native submission was modified: {name}')

    observer_path = args.trial_dir / 'agent/observer-closeout.raw.json'
    observer = read(observer_path)
    if (observer.get('complete') is not True
            or observer.get('cleanup_complete') is not True
            or observer.get('pending_attempt_count') != 0
            or observer.get('identity_gap_attempts')
            or observer.get('identity_mismatch_attempts')
            or observer.get('response_models') != [source['model']]):
        raise ValueError('native provider observer is incomplete or mismatched')
    for name, expected in observer['attempt_files_sha256'].items():
        if sha(args.trial_dir / 'agent/provider-evidence' / name) != expected:
            raise ValueError(f'provider attempt evidence changed: {name}')
    main_session = next((args.trial_dir / 'agent/sessions').rglob(
        f'*{scaffold["main_session_id"]}.jsonl'))
    events = [json.loads(line) for line in main_session.read_text().splitlines()]
    if not any(row['type'] == 'event_msg' and row['payload'].get('type') == 'task_complete'
               for row in events):
        raise ValueError('native main agent did not complete')

    receipt_path = args.qualification_dir / 'result.json'
    archive_path = args.qualification_dir / 'measurement.source.tar.gz'
    receipt = read(receipt_path)
    manifest = release.reference_manifest(release.TESTS, 'L3')
    current = release._current_hashes()
    if (receipt.get('status') != 'complete'
            or receipt.get('completed_cases') != release.final_panel.EXPECTED_CASES
            or receipt.get('panel_fingerprint_sha256') != commitment['fingerprint_sha256']
            or receipt.get('protocol_sha256') != current['protocol_sha256']
            or receipt.get('source_sha256') != manifest['source_sha256']
            or receipt.get('source_files') != manifest['source_files']
            or receipt.get('source_archive_sha256') != sha(archive_path)
            or receipt['score'].get('correctness') != 1
            or receipt['score'].get('validity') != 1):
        raise ValueError('fresh qualification did not complete with the frozen source')
    with tarfile.open(archive_path) as archive:
        members = archive.getmembers()
        if (any(not member.isfile() for member in members)
                or len(members) != len(manifest['source_files'])
                or {member.name: hashlib.sha256(archive.extractfile(member).read()).hexdigest()
                    for member in members} != manifest['source_files']):
            raise ValueError('qualification source archive differs from native source')
    plan = read(args.qualification_dir / 'plan.json')
    if (not plan['image'].endswith('@sha256:' + args.image_digest_sha256)
            or plan['cpu_request'] != 4 or plan['cpu_limit'] != 4
            or plan['memory_request_mb'] != 16384 or plan['memory_limit_mb'] != 16384
            or datetime.fromisoformat(plan['started_utc'])
            <= datetime.fromisoformat(commitment['generated_at_utc'])):
        raise ValueError('qualification image or allocation differs')
    formal = read(args.formal_report)
    formal_row = release._validate_report(formal, 1, args.image_digest_sha256)[0]
    trial_result = read(args.trial_dir / 'result.json')
    run = {
        'trial_id': source['trial_id'], 'model': source['model'],
        'observed_model': observer['response_models'][0],
        'reasoning_effort': observer['reasoning_effort'],
        'identity_scope': observer['identity_scope'],
        'scaffold_mode': scaffold['scaffold_mode'],
        'scaffold_audit_sha256': sha(scaffold_path),
        'completed_provider_generations': observer['completed_generation_count'],
        'job_evidence_sha256': sha(args.trial_dir / 'result.json'),
        'candidate_source_sha256': source['candidate_files']['candidate.py'],
        'source_bundle_sha256': manifest['source_sha256'],
        'agent_trajectory_sha256': sha(main_session),
        'scaffold_sha256': sha(args.trial_dir / 'agent/quality-v2-model-route.json'),
        'provider_evidence_sha256': sha(observer_path),
        'qualification_receipt_sha256': sha(receipt_path),
        'status': 'completed',
        'status_scope': 'native main-agent generation; not the enclosing Harbor job',
        'original_job_exception': trial_result.get('exception_info', {}).get('exception_message'),
        'qualification_cases': receipt['completed_cases'],
        'qualification_metric': receipt['score']['metric'],
        'qualification_validity': receipt['score']['validity'],
        'qualification_correctness': receipt['score']['correctness'],
        'loop_test_calls': scaffold[read(evidence / 'contract.json')['feedback_submit_count_field']],
    }
    report = {
        'schema_version': 2, 'task': 'frontierstats-shift-robust-cit',
        'decision': 'passed', 'execution_protocol': 'qualified_native_agent_sources',
        'image_digest_sha256': args.image_digest_sha256,
        'formal_report_sha256': sha(args.formal_report),
        'formal_l3_metric': formal_row['L3']['metric'],
        **{key: current[key] for key in ('generator_revision_sha256',
            'validity_reference_sha256', 'handout_tree_sha256')},
        'qualification': {
            'protocol_sha256': current['protocol_sha256'],
            'panel_fingerprint_sha256': receipt['panel_fingerprint_sha256'],
            'source_freeze_manifest_sha256': sha(source_freeze),
            'source_freeze_scope': 'archived_original_source_lineage',
            'receipt_archive_sha256': sha(archive_path),
            'generated_after_source_freeze': True,
        },
        'selected_trial_id': source['trial_id'], 'runs': [run],
        'selection_scope': 'Only completed native source on the current DGP; no universal model ranking.',
        'excluded_attempts': [{'trial_id': 'task__L9vNNsm',
            'status': 'retired_before_completion',
            'reason': 'Superseded DGP exposed dependence channel and sign through family metadata.'}],
    }
    release._validate_agent_calibration(report, args.image_digest_sha256,
                                       sha(args.formal_report), formal_row['L3']['metric'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
