"""Train independent ensemble members from random initialization on the issued split."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset import load_data, make_batches, StructureBank
from model import build_model, MASK_ID, NUM_AA


def loss_per_position(logits, target):
    return F.cross_entropy(logits.float().flatten(0, -2), target.flatten(),
                           reduction="none").view_as(target)


def corrupt(labels, mask, tc):
    b, length = labels.shape
    dev = labels.device
    p = torch.rand(b, 1, device=dev) * (1 - tc['min_mask']) + tc['min_mask']
    p = torch.where(torch.rand(b, 1, device=dev) < tc['all_mask_prob'], 1.0, p)
    hidden = (torch.rand(b, length, device=dev) < p) | ~mask
    noise = torch.rand(b, length, device=dev) < tc['corrupt_prob']
    visible = torch.where(noise, torch.randint_like(labels, NUM_AA), labels)
    return torch.where(hidden, MASK_ID, visible), hidden & mask


def train_loss(model, data, tc):
    node, pair, idx, mask, y, rot, contact, xyz = data
    tokens, hidden = corrupt(y, mask, tc)
    # Mild noise on scalar node features regularizes bond and angle measurements.
    if tc['feature_noise']:
        node = node + tc['feature_noise'] * torch.randn_like(node)
    out, geom, rot_pred, pair_pred = model(node, pair, idx, mask, tokens, xyz,
                                          tc['context_noise'], tc['context_temperature'])
    seq_loss = (loss_per_position(out, y) * hidden).sum() / hidden.sum().clamp_min(1)
    full_loss = (loss_per_position(geom, y) * mask).sum() / mask.sum()
    rot_pred = rot_pred.view(*rot.shape, NUM_AA, 3).gather(
        2, y[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    use_rot = mask & (rot >= 0)
    rot_loss = (loss_per_position(rot_pred, rot) * use_rot).sum() / use_rot.sum().clamp_min(1)
    use_pair = mask[..., None] & (contact >= 0) & pair[..., -1].bool()
    pair_loss = (loss_per_position(pair_pred, contact) * use_pair).sum() / use_pair.sum().clamp_min(1)
    loss = (seq_loss + tc['geometry_weight'] * full_loss + tc['rotamer_weight'] * rot_loss +
            tc['contact_weight'] * pair_loss)
    return loss, full_loss.detach()


@torch.no_grad()
def validate(model, bank, cfg, device):
    tc = cfg['train']
    model.eval()
    temperatures = tc.get('val_temperatures', [1.0])
    totals = torch.zeros(2 + len(temperatures), device=device)
    rng = np.random.default_rng(0)
    for ids, length in make_batches(bank, tc['batch_tokens'], tc['length_multiple'], rng):
        node, pair, idx, mask, labels, _, _, xyz = bank.get(ids, length)
        if device.type == 'cpu':
            node, pair = node.float(), pair.float()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            enc, bias, _ = model.encode(node, pair, idx, mask, xyz)
            logits = model.decode(enc, bias, torch.full_like(labels, MASK_ID))
            val_logits = (logits.float() + model.geom_readout(enc).float()) * 0.5
        hits = val_logits.argmax(-1) == labels
        totals[0] += len(ids)
        totals[1] += ((hits * mask).sum(-1) / mask.sum(-1)).sum()
        for k, temperature in enumerate(temperatures):
            loss = loss_per_position(val_logits / temperature, labels)
            totals[k + 2] += ((loss * mask).sum(-1) / mask.sum(-1)).sum()
    stats = (totals[1:] / totals[0]).tolist()
    best = min(range(len(temperatures)), key=lambda i: stats[i + 1])
    model.train()
    return [stats[best + 1], stats[0], temperatures[best]]


def save(model, out_dir, rank, cfg, step, stats):
    dest = Path(out_dir) / f'model_{rank}.pt'
    temporary = dest.with_suffix('.tmp')
    torch.save({'model_config': cfg['model'], 'state_dict': model.state_dict(),
                'steps': step, 'val': stats}, temporary)
    os.replace(temporary, dest)


def fit(member_index, device, items, out_dir, deadline, seed, config):
    cfg = copy.deepcopy(config)
    member = cfg['ensemble'][member_index]
    cfg['model'].update(member.get('model', {}))
    cfg['train'].update(member.get('train', {}))
    tc = cfg['train']
    has_cuda = device.type == 'cuda'
    if has_cuda:
        torch.cuda.set_device(device)
    torch.set_num_threads(tc['threads_per_member'])
    torch.set_float32_matmul_precision('high')
    member_seed = seed + member_index * tc['member_seed_stride']
    torch.manual_seed(member_seed)
    rng = np.random.default_rng(member_seed + tc['batch_seed_offset'])
    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    params = list(model.parameters())
    ema_params = list(ema.parameters())
    opt = torch.optim.AdamW(params, lr=tc['lr'], betas=tuple(tc['betas']),
                            weight_decay=tc['weight_decay'], fused=has_cuda)
    train_bank, val_bank = (StructureBank(x, model.k, device, tc, model.packing, cfg['geometry']) for x in items)
    if has_cuda:
        torch.cuda.synchronize(device)
    start = time.monotonic()
    span = max(1., deadline - start)
    print(f'[member {member_index}] {sum(x.numel() for x in params):,} parameters, '
          f'{len(train_bank.lengths)} chains, {span:.0f}s to train', flush=True)
    step = 0
    best = math.inf
    next_log = start + tc['log_seconds']
    losses = torch.zeros(2, device=device)
    steps_in_log = 0
    count = 0
    log_start = start
    last_checked = 0
    for epoch in range(tc['max_epochs']):
        batches = make_batches(train_bank, tc['batch_tokens'], tc['length_multiple'], rng,
                               tc['deduplicate'])
        for batch_idx, (ids, length) in enumerate(batches):
            now = time.monotonic()
            if now >= deadline:
                break
            step += 1
            elapsed = (epoch + batch_idx / len(batches)) / tc['schedule_epochs']
            cycle = min(1., max(0., (elapsed - tc['hold_fraction']) /
                                     (1 - tc['hold_fraction'])))
            cosine = 0.5 * (1 + math.cos(math.pi * cycle))
            scale = min(1., step / tc['warmup_steps']) * (
                tc['lr_floor'] + (1 - tc['lr_floor']) * cosine)
            opt.param_groups[0]['lr'] = tc['lr'] * scale
            if rng.random() < tc['augment_probability']:
                noise = rng.uniform(*tc['atom_noise'])
                translation = rng.uniform(*tc['residue_noise'])
                clean_nodes = rng.random() < tc['keep_clean_nodes']
                data = train_bank.get(ids, length, noise, translation, clean_nodes)
            else:
                data = train_bank.get(ids, length)
            if not has_cuda:
                data = (data[0].float(), data[1].float(), *data[2:])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=has_cuda):
                loss, geom_loss = train_loss(model, data, tc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tc['grad_clip'], foreach=True)
            opt.step()
            with torch.no_grad():
                alpha = max(1 - tc['ema_decay'], 1 / (1 + step / tc['ema_warmup']))
                torch._foreach_lerp_(ema_params, params, alpha)
                losses[0] += loss.detach()
                losses[1] += geom_loss
            steps_in_log += 1
            count += train_bank.lengths[ids].sum()
            if now >= next_log or step == 1:
                avg_loss = (losses / steps_in_log).tolist()
                rate = count / max(1e-3, time.monotonic() - log_start)
                print(f'[member {member_index}] step {step} epoch {epoch+1} '
                      f'loss {avg_loss[0]:.3f} geom {avg_loss[1]:.3f} '
                      f'{rate:.0f} residues/s lr {tc["lr"] * scale:.6f}', flush=True)
                losses.zero_()
                steps_in_log = count = 0
                log_start = time.monotonic()
                next_log = log_start + tc['log_seconds']
        finished = epoch + 1 == tc['max_epochs'] or time.monotonic() >= deadline
        if step > last_checked and (finished or (epoch + 1) % tc['eval_epochs'] == 0):
            stats = validate(ema, val_bank, cfg, device)
            criterion = stats[0] - tc['selection_recovery_weight'] * stats[1]
            if criterion < best:
                best = criterion
                save(ema, out_dir, member_index, cfg, step, stats)
            print(f'[member {member_index}] epoch {epoch+1} step {step} '
                  f'val NLL {stats[0]:.4f} recovery {stats[1]:.4f}', flush=True)
            last_checked = step
        if finished:
            break
    if step == 0:
        raise RuntimeError('training wall expired before the first update')


def fit_members(worker, workers, items, out_dir, deadline, seed, config, has_cuda):
    device = torch.device(f'cuda:{worker}' if has_cuda else 'cpu')
    assigned = list(range(worker, len(config['ensemble']), workers))
    weights = [config['ensemble'][index]['runtime_weight'] for index in assigned]
    for i, member_index in enumerate(assigned):
        now = time.monotonic()
        member_deadline = now + (deadline - now) * weights[i] / sum(weights[i:])
        fit(member_index, device, items, out_dir, member_deadline, seed, config)


def train(manifest_path, val_manifest_path, data_root, out_dir, wall_sec, seed, config):
    start = time.monotonic()
    reserve = min(config['train']['finish_margin_sec'], wall_sec * 0.09)
    deadline = start + wall_sec - reserve
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(1)
    items = load_data(manifest_path, val_manifest_path, data_root, out_dir, config['train'], seed)
    print(f'Parsed {len(items[0])} train and {len(items[1])} validation structures '
          f'in {time.monotonic() - start:.1f}s', flush=True)
    # device_count uses NVML, allowing both forked workers to initialize CUDA
    # independently after the manifest and structures have been read once.
    count = torch.cuda.device_count()
    members = min(len(config['ensemble']), max(count, 1))
    # Publish only after all independent fits finish. A failed retry cannot mix
    # old parameters with newly trained members in the output directory.
    with tempfile.TemporaryDirectory(dir=out_dir, prefix='training-') as staging:
        args = (members, items, staging, deadline, seed, config, count > 0)
        if members == 1:
            fit_members(0, *args)
        else:
            torch.multiprocessing.start_processes(fit_members, args=args, nprocs=members,
                                                  start_method='fork', join=True)
        states = [torch.load(Path(staging) / f'model_{i}.pt', map_location='cpu', weights_only=True)
                  for i in range(len(config['ensemble']))]
        dest = Path(staging) / 'ensemble.pt'
        torch.save(states, dest)
        os.replace(dest, Path(out_dir) / dest.name)
