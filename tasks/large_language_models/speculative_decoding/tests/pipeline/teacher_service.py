"""Trusted per-GPU training teacher; imports only the restored harness.

The socket accepts token batches and a fixed tap subset, never paths, state
dictionary keys, Python objects, or target operations chosen by the candidate.
The final normalized hidden state is a training label, not an inference tap.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import signal
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '_handout'))

import torch
from transformers import AutoModel

from deepspec import recipe
from deepspec.eval import wire
from deepspec.trainer.base_trainer import forward_target_online


def validate_request(request, vocab_size):
    if not isinstance(request, dict) or set(request) != {'input_ids', 'attention_mask', 'target_layer_ids'}:
        raise ValueError('invalid teacher request')
    ids, mask, taps = request['input_ids'], request['attention_mask'], request['target_layer_ids']
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64 or ids.ndim != 2:
        raise ValueError('invalid teacher token tensor')
    if ids.shape[0] != recipe.LOCAL_BATCH_SIZE or not 1 <= ids.shape[1] <= recipe.MAX_LENGTH:
        raise ValueError('teacher batch geometry outside recipe')
    if not isinstance(mask, torch.Tensor) or mask.shape != ids.shape or mask.dtype not in (torch.int64, torch.bool):
        raise ValueError('invalid teacher attention mask')
    if not bool(((ids >= 0) & (ids < vocab_size)).all()) or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError('teacher input outside vocabulary/mask')
    if not bool(mask.any()):
        raise ValueError('empty teacher attention mask')
    if (not isinstance(taps, list) or len(taps) > len(recipe.TARGET_LAYER_IDS)
            or any(type(i) is not int or i not in recipe.TARGET_LAYER_IDS for i in taps)
            or len(set(taps)) != len(taps)):
        raise ValueError('unauthorized teacher feature taps')
    return ids, mask, taps


def serve(socket_path, device_index, target_path, parent_pid=None):
    if parent_pid is not None:
        # Bound lifetime even if the supervising verifier is killed on its wall.
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL) != 0:
            raise OSError('cannot bind teacher lifetime to supervisor')
        if os.getppid() != parent_pid:
            raise RuntimeError('teacher supervisor exited during startup')
    torch.set_num_threads(1)
    device = torch.device('cuda', device_index)
    torch.cuda.set_device(device)
    target = AutoModel.from_pretrained(target_path, dtype=torch.bfloat16,
                                      attn_implementation='sdpa').to(device).eval()
    target.requires_grad_(False)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(socket_path))
        os.chmod(socket_path, 0o666)
        listener.listen(1)
        print('READY', flush=True)
        connection, _ = listener.accept()
        with connection, connection.makefile('rwb') as stream, torch.inference_mode():
            # A legal draft may spend many minutes compiling between requests.
            # The supervisor's total wall deadline and parent-death binding
            # bound this service; an idle timeout would kill a healthy trainer.
            while True:
                try:
                    request = wire.receive(stream, tensor_limit=128 * 1024)
                except EOFError:
                    return
                ids, mask, taps = validate_request(request, int(target.config.vocab_size))
                hidden, last = forward_target_online(target_model=target, input_ids=ids.to(device),
                    attention_mask=mask.to(device), target_layer_ids=taps)
                wire.send(stream, {'target_hidden_states': hidden, 'target_last_hidden_states': last})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--target', default=recipe.TARGET_MODEL)
    parser.add_argument('--parent-pid', type=int, required=True)
    args = parser.parse_args()
    serve(args.socket, args.device, args.target, args.parent_pid)
