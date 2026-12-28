"""One forward in one disposable candidate jail; never emits a verdict."""
import argparse
import os
from pathlib import Path

import torch

from _task_state_codec import STATE_CAP_BYTES, decode, encode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    from climb.config import TrainConfig
    checkpoint = torch.load(Path(args.checkpoint) / 'ckpt.pt', map_location='cpu', weights_only=True)
    cfg = TrainConfig.from_dict(checkpoint['config'])
    if cfg.fla_tilelang != os.environ.get('FLA_TILELANG', '0'):
        raise ValueError('State backend differs from training')
    from climb.model import build_model
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model)
    model.load_state_dict({k.replace('._orig_mod', '').removeprefix('_orig_mod.'): v
                           for k, v in checkpoint['model'].items()}, strict=True)
    model.cuda().eval()
    del checkpoint
    tokens = decode(Path('/output/tokens.bin').read_bytes(), 1024 * 1024, device='cuda')
    if type(tokens) is not torch.Tensor or tokens.dtype != torch.long or tokens.ndim != 2:
        raise ValueError('Invalid segment input')
    state_cap = tokens.shape[0] * STATE_CAP_BYTES
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        x = model.embed(tokens)
        xl = None
        for layer in range(cfg.model.n_layer):
            state = decode(Path(f'/output/state_{layer}.bin').read_bytes(), state_cap,
                           restore_cache=True, device='cuda')
            output, xl, state = model.mixers[layer](model.mixer_norms[layer](x), xl, state=state)
            x = x + output
            x = x + model.mlps[layer](model.mlp_norms[layer](x))
            Path(f'/output/next_{layer}.bin').write_bytes(encode(state, state_cap))
        hidden = model.final_norm(x)
    hidden = hidden.detach().to(torch.bfloat16).cpu()
    cap = tokens.numel() * 576 * 4 + 65536
    Path('/output/hidden.bin').write_bytes(encode(hidden, cap))


if __name__ == '__main__':
    main()
