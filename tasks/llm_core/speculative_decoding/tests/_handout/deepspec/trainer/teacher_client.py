"""Training-only feature RPC. No target decoder is loaded by this client."""
from pathlib import Path
import socket

import torch
from safetensors.torch import load_file

from deepspec.eval import wire


def embedding_modules(public_dir, dtype):
    weights = load_file(str(Path(public_dir) / 'embedding_head.safetensors'))
    embed = torch.nn.Embedding.from_pretrained(weights['embed_tokens.weight'].to(dtype), freeze=True)
    weight = weights['lm_head.weight'].to(dtype)
    with torch.device('meta'):
        head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    return embed, head


class TeacherClient:
    def __init__(self, directory, local_rank, device):
        self.device = device
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.settimeout(180)
        self.socket.connect(str(Path(directory) / f'{int(local_rank)}.sock'))
        self.stream = self.socket.makefile('rwb')

    def features(self, input_ids, attention_mask, target_layer_ids):
        wire.send(self.stream, {'input_ids': input_ids, 'attention_mask': attention_mask,
                               'target_layer_ids': [int(i) for i in target_layer_ids]})
        response = wire.receive(self.stream, device=self.device)
        return response['target_hidden_states'], response['target_last_hidden_states']

    def close(self):
        self.stream.close()
        self.socket.close()
