"""Trusted draft RPC client: the candidate supplies q, the grader draws tokens."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from deepspec import recipe
from deepspec.eval import wire
from deepspec.eval.base_evaluator import DraftProposal
from deepspec.eval.harness_sampler import ShapeContractError


def executor():
    path = Path(os.environ.get('TASK_INFRA_DIR', '/opt/task_infra'))/'candidate_exec.py'
    spec = importlib.util.spec_from_file_location('task_candidate_exec', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DraftProxy:
    def __init__(self, source, checkpoint, device):
        self.device = device
        self.exchange = None
        self.log = None
        self.process = None
        self.budget = {}
        try:
            self.exchange = Path(tempfile.mkdtemp(prefix='task_sd_exchange_'))
            self.log = tempfile.TemporaryFile()
            venv = os.environ['TASK_PREBUILT_VENV']
            env = {'PATH': venv+'/bin:/usr/local/bin:/usr/bin:/bin', 'HOME': '/tmp',
                   'PYTHONPATH': str(source), 'OMP_NUM_THREADS': '1',
                   'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                   'TOKENIZERS_PARALLELISM': 'false'}
            self.process = executor().popen(
                [venv+'/bin/python', '-m', 'deepspec.eval.candidate_worker',
                 '--ckpt', checkpoint, '--device', str(device.index)],
                artifact_dir=source, exchange_dir=str(self.exchange), venv_dir=venv,
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                models_dir=None, private_shm=True, bind_owner_lifetime=True)
            ready = self.receive()
            if ready.get('event') != 'ready':
                raise ShapeContractError('candidate not ready')
            self.gamma = ready.get('gamma')
            self.target_layer_ids = ready.get('target_layer_ids')
            if type(self.gamma) is not int or not 1 <= self.gamma <= recipe.GAMMA:
                raise ShapeContractError('proposal length outside 1..7')
            taps = self.target_layer_ids
            if (not isinstance(taps, list) or len(taps) > len(recipe.TARGET_LAYER_IDS)
                    or any(type(i) is not int or i not in recipe.TARGET_LAYER_IDS for i in taps)
                    or len(set(taps)) != len(taps)):
                raise ShapeContractError('unauthorized target feature taps')
        except BaseException:
            self.close()
            raise

    def receive(self):
        try:
            reply = wire.receive(self.process.stdout, device=self.device, tensor_limit=2*1024*1024)
            if not isinstance(reply, dict):
                raise ShapeContractError('candidate response must be an object')
            return reply
        except (EOFError, ValueError, KeyError, RuntimeError) as exc:
            raise ShapeContractError('invalid candidate response') from exc

    def request(self, command, **kwargs):
        wire.send(self.process.stdin, dict(command=command, **kwargs))

    def output(self, target_output):
        states = target_output.hidden_states
        allowed = {int(k)+1 for k in self.target_layer_ids}
        return {'hidden_states': [v if i in allowed else None for i, v in enumerate(states)]}

    def init_context(self, *, initial_output, output_ids, position_ids, num_input_tokens):
        self.request('init', initial_output=self.output(initial_output),
                     output_ids=output_ids[:, :num_input_tokens+1], position_ids=position_ids,
                     num_input_tokens=num_input_tokens)
        reply = self.receive()
        if isinstance(reply.get('budget'), dict):
            self.budget = reply['budget']
        if reply.get('event') == 'budget_exceeded':
            raise ShapeContractError(str(reply.get('detail') or 'active_param_budget exceeded'))
        if reply.get('event') != 'done':
            raise ShapeContractError('invalid initialization response')
        return self

    def propose(self, *, context, output_ids, position_ids, start, stop_token_ids, sampler, temperature):
        self.request('propose', output_ids=output_ids[:, :start+1], position_ids=position_ids,
                     start=start, stop_token_ids=stop_token_ids, temperature=temperature)
        for _ in range(self.gamma+1):
            reply = self.receive()
            if isinstance(reply.get('budget'), dict):
                self.budget = reply['budget']
            if reply.get('event') == 'draw':
                token = sampler.draw(reply['q'])
                wire.send(self.process.stdin, {'event': 'token', 'token': token})
            elif reply.get('event') == 'proposal':
                return DraftProposal(draft_token_count=int(reply['draft_token_count']),
                                     verify_input_ids=reply['verify_input_ids'])
            elif reply.get('event') == 'budget_exceeded':
                raise ShapeContractError(str(reply.get('detail') or 'active_param_budget exceeded'))
            else:
                raise ShapeContractError('invalid proposal response')
        raise ShapeContractError('too many draft requests')

    def update(self, context, verification):
        self.request('update', verification={
            'target_output': self.output(verification.target_output),
            'accepted_draft_tokens': verification.accepted_draft_tokens,
            'effective_proposal_length': verification.effective_proposal_length,
            'terminated_by_stop_token': verification.terminated_by_stop_token,
            'committed_tokens': verification.committed_tokens,
            'next_token': verification.next_token,
            'accept_prefix_mask': verification.accept_prefix_mask,
            'target_probs': verification.target_probs,
        })
        reply = self.receive()
        if isinstance(reply.get('budget'), dict):
            self.budget = reply['budget']
        if reply.get('event') == 'budget_exceeded':
            raise ShapeContractError(str(reply.get('detail') or 'active_param_budget exceeded'))
        if reply.get('event') != 'done':
            raise ShapeContractError('invalid update response')

    def close(self):
        process, self.process = self.process, None
        log, self.log = self.log, None
        exchange, self.exchange = self.exchange, None
        try:
            if process is not None:
                if process.poll() is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=10)
                if log is not None and process.returncode not in (0, -15):
                    log.seek(0, 2)
                    log.seek(max(0, log.tell()-12000))
                    print(log.read().decode(errors='replace'), flush=True)
        finally:
            streams = [log]
            if process is not None:
                streams.extend([process.stdin, process.stdout])
            for stream in streams:
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if exchange is not None:
                shutil.rmtree(exchange, ignore_errors=True)
