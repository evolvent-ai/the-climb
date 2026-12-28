"""Read issued structures and prepare length-bucketed GPU batches."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import gemmi
import numpy as np
import torch

from lib import cath
from lib.manifest import ChainManifest
from geometry import NODE_DIM, PAIR_DIM, features, sidechain_targets
from model import ALPHABET


def xyz(atom):
    p = atom.pos
    return (p.x, p.y, p.z)


def parse_item(args):
    chain_id, path, with_sidechains = args
    _, name = cath.split_entry(chain_id)
    try:
        chain = cath.parse_chain(path, name)
    except cath.CathError:
        return None
    if not chain.passes_length_filter():
        return None
    coords = np.array([[r[a] for a in cath.BACKBONE] for r in chain.coords], np.float32)
    if not np.isfinite(coords).all():
        return None
    seq = np.fromiter((ALPHABET.index(a) for a in chain.seq), np.int8)
    extra = np.full((len(seq), 3, 3), np.nan, np.float32)
    if with_sidechains:
        doc = gemmi.cif.read(path)
        st = gemmi.make_structure_from_block(doc.sole_block())
        st.setup_entities()
        st.remove_alternative_conformations()
        i = 0
        for res in st[0][name]:
            if res.name not in cath.THREE_TO_ONE or any(res.find_atom(a, '*') is None for a in cath.BACKBONE):
                continue
            if res.name == 'GLY':
                extra[i, 2] = coords[i, 1]
            else:
                points = []
                for atom in res:
                    if atom.element.is_hydrogen or atom.name in cath.BACKBONE or atom.name == 'OXT':
                        continue
                    p = xyz(atom)
                    if atom.name == 'CB':
                        extra[i, 0] = p
                    if atom.name in ('CG', 'CG1', 'SG', 'OG', 'OG1', 'SE'):
                        extra[i, 1] = p
                    points.append(p)
                if points:
                    extra[i, 2] = np.mean(points, axis=0)
            i += 1
    return coords, seq, extra


def load_data(manifest_path, val_manifest_path, data_root, out_dir, tc, seed):
    struct = str(Path(data_root) / 'structures')
    manifests = []
    tasks = []
    splits = ((manifest_path, tc['train_limit'], True), (val_manifest_path, tc['val_limit'], False))
    for path, limit, with_sidechains in splits:
        path = Path(path)
        mf = ChainManifest.load(path.stem, manifest_dir=str(path.parent), structure_dir=struct)
        ids = mf.chains
        if limit and limit < len(ids):
            rng = np.random.default_rng(seed + tc['subset_seed_offset'])
            ids = [ids[i] for i in sorted(rng.choice(len(ids), limit, replace=False))]
        tasks.append([(c, mf.structure_path(c), with_sidechains) for c in ids])
        manifests.append(mf)

    with ProcessPoolExecutor(max_workers=tc['parse_workers'], mp_context=mp.get_context("fork")) as pool:
        results = [list(x for x in pool.map(parse_item, task, chunksize=12) if x is not None)
                   for task in tasks]
    for mf in manifests:
        mf.assert_within_budget()
    manifests[0].write_receipt(str(Path(out_dir) / 'manifest_receipt.json'))
    if not all(results):
        raise RuntimeError('a manifest yielded no usable chains')
    return results


class StructureBank:
    """Store invariant geometry once for all epochs. Indices in each graph stay local."""

    def __init__(self, items, k, device, tc, packing=False, settings=None):
        self.device = device
        self.packing = packing
        self.settings = settings
        self.lengths = np.array([len(y) for _, y, _ in items], dtype=np.int64)
        sizes = self.lengths.tolist()
        offsets = np.cumsum([0] + sizes[:-1], dtype=np.int64)
        self.starts = torch.as_tensor(offsets, device=device)
        self.sizes = torch.as_tensor(self.lengths, device=device)
        total = sum(sizes)
        self.node = torch.empty(total, NODE_DIM, dtype=torch.bfloat16, device=device)
        self.pair = torch.empty(total, k, PAIR_DIM, dtype=torch.bfloat16, device=device)
        self.edges = torch.empty(total, k, dtype=torch.int16, device=device)
        self.labels = torch.from_numpy(np.concatenate([it[1] for it in items])).to(device)
        self.rot = torch.empty(total, dtype=torch.int8, device=device)
        self.contact = torch.empty(total, k, dtype=torch.int8, device=device)
        self.xyz = torch.from_numpy(np.concatenate([x for x, _, _ in items])).to(device)
        self.extra = torch.from_numpy(np.concatenate([x for _, _, x in items])).to(device)
        self.seqs = [y.tobytes() for _, y, _ in items]
        order = np.argsort(self.lengths)
        chunk = tc['geometry_batch']
        for start in range(0, len(items), chunk):
            ids = order[start:start + chunk]
            length = max(sizes[i] for i in ids)
            coords = np.zeros((len(ids), length, 4, 3), np.float32)
            extra = np.full((len(ids), length, 3, 3), np.nan, np.float32)
            for j, i in enumerate(ids):
                coords[j, :sizes[i]] = items[i][0]
                extra[j, :sizes[i]] = items[i][2]
            ids = torch.as_tensor(ids.copy(), device=device)
            mask = torch.arange(length, device=device) < self.sizes[ids, None]
            xyz = torch.from_numpy(coords).to(device)
            node, pair, idx = features(xyz, mask, k, packing, settings)
            rot, contact = sidechain_targets(xyz, torch.from_numpy(extra).to(device), idx, packing, settings)
            where = (self.starts[ids, None] + torch.arange(length, device=device))[mask]
            for dest, src in ((self.node, node), (self.pair, pair), (self.edges, idx),
                              (self.rot, rot), (self.contact, contact)):
                dest[where] = src[mask].to(dest.dtype)

    def get(self, ids, length, noise=0.0, translation=0.0, clean_nodes=False):
        ids = torch.as_tensor(ids.copy(), device=self.device)
        pos = torch.arange(length, device=self.device)
        mask = pos < self.sizes[ids, None]
        take = self.starts[ids, None] + pos * mask
        if noise or translation:
            xyz = self.xyz[take]
            shift = torch.randn_like(xyz[:, :, :1]) * translation
            jitter = torch.randn_like(xyz) * noise
            noisy_xyz = xyz + shift + jitter
            node, pair, idx = features(noisy_xyz, mask, self.edges.shape[-1], self.packing, self.settings)
            rot, contact = sidechain_targets(xyz, self.extra[take], idx, self.packing, self.settings)
            if clean_nodes:
                node = self.node[take]
            return (node.to(self.node.dtype), pair.to(self.pair.dtype), idx, mask,
                    self.labels[take].long(), rot, contact, noisy_xyz)
        return (self.node[take], self.pair[take], self.edges[take].long().clamp_max(length - 1),
                mask, self.labels[take].long(), self.rot[take].long(), self.contact[take].long(), self.xyz[take])


def make_batches(bank, tokens, multiple, rng, deduplicate=False):
    ids = np.arange(len(bank.lengths))
    if deduplicate:
        rng.shuffle(ids)
        used = {}
        for i in ids:
            used.setdefault(bank.seqs[i], i)
        ids = np.array(list(used.values()))
    bucket = ((bank.lengths[ids] + multiple - 1) // multiple) * multiple
    batches = []
    for length in np.unique(bucket):
        group = ids[bucket == length].copy()
        rng.shuffle(group)
        n = max(1, tokens // int(length))
        batches.extend((group[i:i+n], int(length)) for i in range(0, len(group), n))
    rng.shuffle(batches)
    return batches
