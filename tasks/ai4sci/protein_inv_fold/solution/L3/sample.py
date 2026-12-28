"""Decode complete chains by iteratively conditioning on sampled residues."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from geometry import features
from model import ALPHABET, MASK_ID, build_model


def load_models(ckpt_dir, device):
    directory = Path(ckpt_dir)
    bundle = directory / 'ensemble.pt'
    if bundle.is_file():
        checkpoints = torch.load(bundle, map_location='cpu', weights_only=True)
    else:
        paths = sorted(directory.glob('model_*.pt'))
        if not paths:
            raise FileNotFoundError(f'no trained models in {directory}')
        checkpoints = [torch.load(path, map_location='cpu', weights_only=True) for path in paths]
    models = []
    for ckpt in checkpoints:
        model = build_model({'model': ckpt['model_config']})
        model.load_state_dict(ckpt['state_dict'])
        models.append(model.to(device).eval())
    return models


def gumbel(shape, device, generator):
    u = torch.rand(shape, device=device, generator=generator).clamp_(1e-8, 1 - 1e-7)
    return -torch.log(-torch.log(u))


def composition_bias(prior, mask, lengths, cfg):
    """Adjust residue-type logits towards the chain's estimated composition."""
    probs = prior.softmax(-1)
    valid = mask[..., None]
    target = (probs * valid).sum(1, keepdim=True) / lengths[:, None, None]
    bias = torch.zeros_like(target)
    temp = cfg['composition_probe_temperature']
    for _ in range(cfg['composition_iterations']):
        observed = ((prior + bias) / temp).softmax(-1)
        observed = (observed * valid).sum(1, keepdim=True) / lengths[:, None, None]
        bias = bias + temp * (target.clamp_min(1e-5).log() - observed.clamp_min(1e-5).log())
        bias = (bias - bias.mean(-1, keepdim=True)).clamp(-cfg['composition_clip'], cfg['composition_clip'])
    return bias


def denoise(models, states, lengths, n, generator, cfg):
    steps = cfg['steps']
    temps = [cfg['temperatures'][i % len(cfg['temperatures'])] for i in range(n)]
    device = lengths.device
    b, length = states[0][0].shape[:2]
    temp = torch.tensor(temps, device=device).repeat(b).view(-1, 1, 1)
    mask = torch.arange(length, device=device) < lengths[:, None]
    mask = mask.repeat_interleave(n, dim=0)
    sizes = lengths.repeat_interleave(n, dim=0)
    states = [(h.repeat_interleave(n, dim=0), bias.repeat_interleave(n, dim=0),
               geom.repeat_interleave(n, dim=0)) for h, bias, geom in states]
    tokens = torch.full((b * n, length), MASK_ID, dtype=torch.long, device=device)
    mix = cfg['geometry_mix']
    def predict(context):
        scores = None
        for model, (enc, bias, geom) in zip(models, states):
            logits = model.decode(enc, bias, context).float()
            logits = (1 - mix) * logits + mix * geom
            scores = logits if scores is None else scores + logits
        return scores / len(models)

    weights = cfg['marginal_weight']
    if isinstance(weights, list):
        weights = [weights[i % len(weights)] for i in range(n)]
        weights = torch.tensor(weights, device=device).repeat(b).view(-1, 1, 1)
    # Approximate per-site marginals by conditioning on diverse partial sequences.
    empty = predict(tokens)
    prior = (empty.view(b, n, length, -1).mean(1) / cfg['marginal_temperature']).softmax(-1)
    for _ in range(cfg['marginal_rounds']):
        sampled = (prior[:, None].clamp_min(1e-8).log() +
                   gumbel((b, n, length, MASK_ID), device, generator)).argmax(-1).view(b * n, length)
        hidden = torch.rand(sampled.shape, device=device, generator=generator) < cfg['marginal_mask']
        context = sampled.masked_fill(hidden | ~mask, MASK_ID)
        prob = (predict(context) / cfg['marginal_temperature']).softmax(-1)
        conditional = (prob * hidden[..., None]).view(b, n, length, -1).sum(1)
        count = hidden.view(b, n, length, 1).sum(1)
        prior = (conditional + cfg['marginal_anchor'] * prior) / (count + cfg['marginal_anchor'])
    prior = prior.repeat_interleave(n, dim=0).clamp_min(1e-8).log() * cfg['marginal_temperature']
    correction = 0.0
    strength = cfg.get('composition_strength')
    if strength:
        if isinstance(strength, list):
            strength = torch.tensor([strength[i % len(strength)] for i in range(n)], device=device)
            strength = strength.repeat(b).view(-1, 1, 1)
        correction = strength * composition_bias(prior, mask, sizes, cfg)

    for t in range(steps):
        conditionals = predict(tokens) if t else empty
        scores = (1 - weights) * conditionals + weights * prior + correction
        proposed = (scores + temp * gumbel(scores.shape, device, generator)).argmax(-1)
        confidence = scores.log_softmax(-1).gather(-1, proposed[..., None]).squeeze(-1)
        order = confidence + cfg['order_noise'] * gumbel(confidence.shape, device, generator)
        available = (tokens == MASK_ID) & mask
        order = order.masked_fill(~available, -1e8)
        need = ((sizes * (t + 1) + steps - 1) // steps - (mask & ~available).sum(-1))
        ranks = order.argsort(dim=-1, descending=True).argsort(dim=-1)
        tokens = torch.where(available & (ranks < need[:, None]), proposed, tokens)

    return tokens.view(b, n, length)


@torch.inference_mode()
def design_shard(batches, ckpt_dir, num_seqs, config, seed, device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    models = load_models(ckpt_dir, device)
    feature_groups = {(m.packing, m.k) for m in models}
    out = {}
    aa = np.array(list(ALPHABET.encode('ascii')), dtype=np.uint8)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for batch in batches:
            sizes = [bb['length'] for bb in batch]
            multiple = config['sample'].get('length_multiple', 8)
            max_len = (max(sizes) + multiple - 1) // multiple * multiple
            coords = np.zeros((len(batch), max_len, 4, 3), np.float32)
            for i, (s, bb) in enumerate(zip(sizes, batch)):
                coords[i, :s] = np.asarray(bb['coords'], np.float32)
            lengths = torch.tensor(sizes, device=device)
            mask = torch.arange(max_len, device=device) < lengths[:, None]
            # Geometry uses float32, including reductions over neighbouring coordinates.
            with torch.autocast(device.type, enabled=False):
                xyz = torch.from_numpy(coords).to(device)
                geom = {(pack, k): features(xyz, mask, k, pack, config['geometry']) for pack, k in feature_groups}
                if device.type == 'cuda':
                    geom = {pack: (node.bfloat16(), pair.bfloat16(), idx)
                            for pack, (node, pair, idx) in geom.items()}
            states = []
            for model in models:
                node, pair, idx = geom[(model.packing, model.k)]
                enc, bias, _ = model.encode(node, pair, idx, mask, xyz)
                states.append((enc, bias, model.geom_readout(enc).float()))
            result = denoise(models, states, lengths, num_seqs, generator, config['sample'])
            result = result.cpu().numpy()
            for i, (s, bb) in enumerate(zip(sizes, batch)):
                out[bb['chain_id']] = [aa[x[:s]].tobytes().decode('ascii') for x in result[i]]
    return out


def design(backbones, ckpt_dir, num_seqs, seed, config):
    if not backbones:
        return {}
    ordered = sorted(backbones, key=lambda c: (c['length'], c['chain_id']))
    batches = []
    current = []
    for bb in ordered:
        if current and (len(current) + 1) * bb['length'] * num_seqs > config['sample']['batch_tokens']:
            batches.append(current)
            current = []
        current.append(bb)
    batches.append(current)
    count = min(len(batches), torch.cuda.device_count())
    if count < 2:
        return design_shard(batches, ckpt_dir, num_seqs, config, seed, 'cuda:0' if count else 'cpu')
    with ThreadPoolExecutor(max_workers=count) as executor:
        stride = config['sample'].get('worker_seed_stride', 1009)
        futures = [executor.submit(design_shard, batches[i::count], ckpt_dir, num_seqs, config,
                                   seed + stride * i, f'cuda:{i}') for i in range(count)]
        return {k: v for future in futures for k, v in future.result().items()}
