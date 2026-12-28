"""Frozen prediction worker, executed only inside candidate_exec's sandbox.

Receives input tokens, returns hidden states. Hidden targets, corpus files,
byte counts and reward computation stay in the parent grader.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['residual_connection', 'linear_attention'], required=True)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    protocol = sys.stdout
    # Model imports and compiler diagnostics must not corrupt the RPC stream.
    sys.stdout = sys.stderr
    import torch
    from climb.config import TrainConfig
    checkpoint = torch.load(Path(args.checkpoint) / 'ckpt.pt', map_location='cpu', weights_only=True)
    cfg = TrainConfig.from_dict(checkpoint['config'])
    torch.manual_seed(cfg.seed)
    if args.task == 'residual_connection':
        from climb.model import GPT
        from climb.topology import build_topology
        topology_config = replace(cfg.model)
        topo = build_topology(cfg.topology, topology_config)
        if asdict(topology_config) != asdict(cfg.model):
            raise ValueError("Topology changed the frozen model configuration")
        model = GPT(cfg.model, topo)
    else:
        from climb.model import build_model
        model = build_model(cfg.model)
    state = {k.replace('._orig_mod', '').removeprefix('_orig_mod.'): v
             for k, v in checkpoint['model'].items()}
    model.load_state_dict(state)
    model.cuda().eval()
    del state, checkpoint
    protocol.write(json.dumps({'ready': True}) + '\n')
    protocol.flush()
    for line in sys.stdin:
        request = json.loads(line)
        if request.get('op') == 'close':
            break
        tokens = torch.load('/output/tokens.pt', map_location='cpu', weights_only=True)
        if type(tokens) is not torch.Tensor or tokens.dtype != torch.long or tokens.ndim != 2:
            raise ValueError('Invalid input token tensor')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            # The frozen head is evaluated under BF16 autocast. Transfer its
            # exact BF16 input instead of an unused FP32 copy.
            hidden = model.hidden_states(tokens.cuda()).detach().to(torch.bfloat16).contiguous().cpu()
        torch.save(hidden, '/output/hidden.pt')
        protocol.write(json.dumps({'id': request['id']}) + '\n')
        protocol.flush()


if __name__ == '__main__':
    main()
