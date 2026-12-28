"""Trusted training supervisor: fixed teachers outside the source-only jail."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '_handout'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from deepspec import recipe
from checkpoint_contract import build_public_assets


def executor():
    path = Path(os.environ.get('TASK_INFRA_DIR', '/opt/task_infra')) / 'candidate_exec.py'
    spec = importlib.util.spec_from_file_location('task_candidate_exec', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


class TeacherPool:
    def __init__(self, exchange, target, devices, deadline):
        self.directory = Path(exchange) / '_teacher_rpc'
        self.directory.mkdir()
        self.target, self.devices, self.deadline = target, devices, deadline
        self.processes, self.logs = [], []

    def __enter__(self):
        try:
            for device in range(self.devices):
                log = tempfile.TemporaryFile()
                self.logs.append(log)
                process = subprocess.Popen(
                    [sys.executable, '-I', str(Path(__file__).with_name('teacher_service.py')),
                     '--socket', str(self.directory / f'{device}.sock'), '--device', str(device),
                     '--target', self.target, '--parent-pid', str(os.getpid())],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
                    env=dict(os.environ, OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'))
                self.processes.append(process)
            with selectors.DefaultSelector() as selector:
                for process in self.processes:
                    selector.register(process.stdout, selectors.EVENT_READ, process)
                while selector.get_map():
                    timeout = min(300, self.deadline - time.monotonic())
                    if timeout <= 0:
                        raise TimeoutError('teacher startup exceeded training deadline')
                    ready = selector.select(timeout)
                    if not ready:
                        raise TimeoutError('teacher startup timed out')
                    for key, _ in ready:
                        if key.fileobj.readline().strip() != b'READY':
                            raise RuntimeError('teacher failed to initialize')
                        selector.unregister(key.fileobj)
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *_):
        # Signal every rank first, so cleanup is bounded once rather than
        # accumulating one grace period per GPU.
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 10
        for process in self.processes:
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            process.stdout.close()
        for log in self.logs:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 8000))
            tail = log.read()
            if tail:
                sys.stderr.buffer.write(tail)
            log.close()


def run(source, out_dir, seed, wall_sec, *, max_steps=None):
    """Only the trusted supervisor sees /models. Child output is staged back
    after all candidate/teacher processes have exited; no socket crosses back.
    max_steps is a maintainer probe option, never supplied by step_2_runner.
    """
    start = time.monotonic()
    deadline = start + wall_sec
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    venv = os.environ['TASK_PREBUILT_VENV']
    public_dir = source / '_target_public'
    exchange = Path(tempfile.mkdtemp(prefix='task_sd_train_'))
    candidate = None
    ok = False
    try:
        build_public_assets(recipe.TARGET_MODEL, public_dir)
        devices = torch.cuda.device_count()
        if devices < 1:
            raise RuntimeError('training requires a visible GPU')
        with TeacherPool(exchange, recipe.TARGET_MODEL, devices, deadline) as teachers:
            env = {'PATH': venv + '/bin:/usr/local/bin:/usr/bin:/bin', 'HOME': '/tmp',
                   'PYTHONPATH': str(source), 'OMP_NUM_THREADS': '4', 'HF_HUB_OFFLINE': '1',
                   'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                   'TASK_TEACHER_SOCKET_DIR': str(teachers.directory), 'TASK_TARGET_PUBLIC': str(public_dir)}
            if 'CUDA_VISIBLE_DEVICES' in os.environ:
                env['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
            cmd = [venv + '/bin/python', '-m', 'deepspec.train', '--package', 'draft_algo',
                   '--out-dir', str(exchange), '--seed', str(seed)]
            if max_steps is not None:
                cmd += ['--max-steps', str(max_steps)]
            # Logs are grader-owned files, not pipes that can fill over a long run.
            with ExitStack() as stack:
                out_dir.mkdir(parents=True, exist_ok=True)
                stdout = stack.enter_context((out_dir / 'train.stdout.log').open('wb'))
                stderr = stack.enter_context((out_dir / 'train.stderr.log').open('wb'))
                candidate = executor().popen(cmd, artifact_dir=str(source), exchange_dir=str(exchange),
                    venv_dir=venv, env=env, ro_binds=['/data'], models_dir=None, private_shm=True,
                    stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
                try:
                    candidate.wait(timeout=max(0.01, deadline - time.monotonic()))
                finally:
                    stop(candidate)
                ok = candidate.returncode == 0 and all(p.poll() in (None, 0) for p in teachers.processes)
        return 0 if ok else 1
    except (TimeoutError, subprocess.TimeoutExpired):
        return 124
    finally:
        if candidate is not None:
            stop(candidate)
        # The sockets and any candidate-created aliases are never carried back.
        try:
            shutil.rmtree(exchange / '_teacher_rpc', ignore_errors=True)
            executor()._stage_back(str(exchange), str(out_dir), everything=ok, names=['log.jsonl', 'meta.json'])
        finally:
            shutil.rmtree(exchange, ignore_errors=True)
            shutil.rmtree(public_dir, ignore_errors=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--wall-sec', type=float, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.source, args.out_dir, args.seed, args.wall_sec))
