"""Train-only reproduction and final scoring; public feedback rescores the same pool."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time

from common import EvaluationError, GRADER_DIR, digest, json_write, stable_bytes
from pipeline import blind_data, dependencies, step_1_submission as submission
from pipeline import step_2_runner as runner, step_3_scorer as scorer


def evaluate(app: Path, *, mode: str, grader_dir: Path = GRADER_DIR,
             receipt_path: Path | None = None, reference_split: str | None = None,
             reference_seed: int | None = None, reference_paper: str | None = None,
             reference_artifact_dir: Path | None = None) -> dict:
    if mode not in {'loop-test', 'final', 'reference'}:
        raise EvaluationError('invalid_evaluation_mode')
    if reference_paper is not None:
        raise EvaluationError('independent_source_training_not_allowed')
    spec = json.loads((grader_dir / 'ladder/spec.json').read_text())
    if mode == 'reference':
        if (reference_split != 'final_test' or type(reference_seed) is not int
                or reference_seed not in spec['qc_training_seeds']):
            raise EvaluationError('invalid_reference_request')
        if reference_artifact_dir is not None and reference_artifact_dir.exists():
            raise EvaluationError('reference_artifact_destination_exists')
    elif any(value is not None for value in (reference_split, reference_seed, reference_artifact_dir)):
        raise EvaluationError('invalid_evaluation_override')
    if receipt_path is not None:
        receipt_path.unlink(missing_ok=True)
    info = blind_data.manifest(grader_dir)
    if (spec['scoring']['benchmark_id'] != blind_data.PROTOCOL
            or spec['held_out']['final_split'] != 'final_test'
            or spec['held_out']['loop_test_split'] != spec['held_out']['final_split']
            or spec['held_out']['subsampling']
            or spec['scoring']['sources'] != info['sources']):
        raise EvaluationError('evaluation_pool_protocol_mismatch')
    budget = spec['phase_budgets']
    started = time.monotonic()
    total_wall = budget['loop_test_total_sec' if mode == 'loop-test' else 'final_total_sec']

    def limit(phase):
        remaining = total_wall - (time.monotonic() - started)
        if remaining <= 0:
            raise EvaluationError('evaluation_timeout')
        return min(float(budget[phase + '_sec']), remaining)

    receipt = {'protocol': 'train_reproduce', 'mode': mode, 'status': 'started', 'phases': [],
               'benchmark_id': blind_data.PROTOCOL, 'scoring': spec['scoring'],
               'metric_sha256': digest((grader_dir / '_handout/metrics.py').read_bytes()),
               'blind_manifest_sha256': digest((grader_dir / 'data/blind/manifest.json').read_bytes()),
               'training_pool': 'blind_train', 'training_counts': info['splits']['train'],
               'checkpoint_policy': 'fixed_configuration_final_checkpoint',
               'development_observations': 0}
    if mode == 'reference':
        receipt.update(reference_seed=reference_seed, reference_split=reference_split)
    with ExitStack() as stack:
        source = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='task_itp_source_')))
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='task_itp_private_')))
        receipt['submission'] = submission.collect(app, source, grader_dir)
        submission.stage_public_data(source, grader_dir)
        receipt['data_manifest_sha256'] = digest((grader_dir / 'data/manifest.json').read_bytes())
        prep_started = time.monotonic()
        deadline = prep_started + limit('prepare')
        dependency_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='task_itp_dependencies_')))
        dependency_root.chmod(0o755)
        receipt['asset_hashes'] = dependencies.prepare_assets(source, deadline=deadline)
        venv = dependencies.prepare_venv(source, dependency_root, runner.load_config(source), deadline=deadline)
        receipt['dependencies'] = {
            'policy': 'fresh_environment_from_submitted_lock',
            'pyproject_sha256': digest((source / 'pyproject.toml').read_bytes()),
            'lock_sha256': digest((source / 'uv.lock').read_bytes()),
            'seconds': time.monotonic() - prep_started,
        }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise EvaluationError('prepare_timeout')
        if mode in {'final', 'reference'}:
            seed = reference_seed if mode == 'reference' else int(spec['final_training_seed'])
            prep_receipt = runner.prepare(source, work, venv, seed=seed, wall_sec=remaining)
            prep_receipt['seconds_with_dependencies'] = time.monotonic() - prep_started
            receipt['phases'].append(prep_receipt)
            checkpoint, train_receipt = runner.train(source, work, venv, seed=seed, wall_sec=limit('train'))
            receipt['phases'].append(train_receipt)
            if reference_artifact_dir is not None:
                receipt['saved_reference_checkpoint'] = submission.capture_checkpoint(checkpoint, reference_artifact_dir)
            rows = scorer.pool('final_test', grader_dir)
        else:
            checkpoint = work / 'current_model'
            receipt['checkpoint'] = submission.capture_checkpoint(app / 'runs/latest', checkpoint)
            # The feedback channel scores the same pool as the final evaluation.
            # No subset is ever carved out for it; only the reported precision differs.
            rows = scorer.pool(spec['held_out']['loop_test_split'], grader_dir)
            seed = int(spec['loop_test_prediction_seed'])
        path, pred_receipt = runner.predict(source, work, venv, checkpoint, scorer.prediction_request(rows),
                                            seed=seed, wall_sec=limit('predict'))
        receipt['phases'].append(pred_receipt)
        score_started = time.monotonic()
        cap = limit('score')
        if mode == 'loop-test':
            # Same pool, same trusted scorer as the final evaluation, rounded to
            # four decimals. Per-source and diagnostic breakdowns stay private.
            result = scorer.coarse(scorer.score(path, rows, grader_dir))['scores']
            by_source, diagnostics = {}, {}
        else:
            result = scorer.score(path, rows, grader_dir)
            by_source = scorer.paper_metrics(path, rows, grader_dir)
            diagnostics = scorer.source_diagnostics(path, rows, 'final_test', grader_dir)
        if time.monotonic() - score_started > cap:
            raise EvaluationError('score_timeout')
        if time.monotonic() - started > total_wall:
            raise EvaluationError('evaluation_timeout')
        receipt.update(status='ok', metrics=result, paper_metrics=by_source, source_diagnostics=diagnostics,
                       evaluation_observations=len(rows), seconds=time.monotonic() - started,
                       prediction_sha256=digest(stable_bytes(path, max(4096, 64 * len(rows)))))
        if receipt_path is not None:
            json_write(receipt_path, receipt)
        return receipt
