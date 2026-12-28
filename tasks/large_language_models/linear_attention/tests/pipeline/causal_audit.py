"""Finite statistical checks of the actual scored predictions' causal contract.

Randomness belongs to the parent, not the candidate. This is not a proof of
causality for arbitrary Python: sparse or probe-aware violations can escape a
finite sample. Perturbed-only jails never receive original inputs or original
hidden states; their request count is bounded before replacing the jail.
"""
import math
import secrets


ROWS_PER_BATCH = 4
AUDIT_REQUESTS_PER_WORKER = 64
LENGTH_AUDITS = 2
RELATIVE_TOLERANCE = .05
BOUNDARY_BPB_TOLERANCE = .0005


class CausalAuditError(ValueError):
    """An explicit rejection by the trusted causal audit predicates."""


def audit_rows(count, rng):
    """Capture at most four secret rows per production batch.

    A full batch uses three rows for temporal checks and one for an intact-row
    cross-row check. For fixed above-tolerance temporal violations at fraction
    f of boundaries, the former illustrative exponent N/4 becomes 3*N/16.
    This finite-sample bound does not describe aggregate NLL power, adaptive
    recognition, history attacks, or changes below the numerical tolerance.
    """
    if count < 1:
        raise CausalAuditError('Causal audit failed: empty input batch')
    return sorted(rng.sample(range(count), min(count, ROWS_PER_BATCH)))


def relative_error(reference, observed, cuts=None):
    import torch

    if reference.shape != observed.shape or reference.numel() == 0:
        raise CausalAuditError('Causal audit failed: invalid hidden-state coverage')
    before, after = reference.float(), observed.float()
    error = (after - before).norm(dim=-1) / before.norm(dim=-1).clamp_min(1e-6)
    if cuts is not None:
        mask = torch.arange(error.shape[1])[None, :] < torch.tensor(cuts)[:, None]
        error = error[mask]
    if error.numel() == 0:
        raise CausalAuditError('Causal audit failed: empty checked prefix')
    value = float(error.max())
    if not torch.isfinite(error).all() or value > RELATIVE_TOLERANCE:
        raise CausalAuditError(f'Causal audit failed: maximum token relative error {value}')
    return value


def intervention_plan(count, length, rows, rng):
    """Keep one full anchor and change other rows from token zero where possible.

    B=2 secretly alternates temporal and cross modes, so neither property has
    a deterministic blind spot. Current production batches all have B>=11.
    The returned mode probabilities are for coverage and cross HT weighting;
    temporal NLL retains its original valid-sample mean definition.
    """
    if length < 2 or len(rows) != min(count, ROWS_PER_BATCH):
        raise CausalAuditError('Causal audit failed: invalid intervention shape')
    if len(set(rows)) != len(rows) or any(row < 0 or row >= count for row in rows):
        raise CausalAuditError('Causal audit failed: invalid reference rows')
    anchor = None
    if count == 1 or (count == 2 and rng.randrange(2) == 0):
        temporal = list(rows)
        mode = 'temporal'
    else:
        anchor = rng.choice(rows)
        temporal = rng.sample([row for row in rows if row != anchor], min(3, count - 2))
        mode = 'cross' if count == 2 else 'mixed'
    checked = sorted(temporal + ([] if anchor is None else [anchor]))
    cuts = [0] * count
    for row in temporal:
        cuts[row] = rng.randrange(1, length)
    if anchor is not None:
        cuts[anchor] = length
    roles = ['cross' if row == anchor else 'temporal' for row in checked]
    temporal_probability = .5 if count == 2 else len(temporal) / count
    return dict(mode=mode, checked=checked, cuts=cuts, roles=roles,
                temporal_probability=temporal_probability,
                cross_probability=.5 if count == 2 else 1.)


def replace_suffixes(tokens, stream, rng, cuts=None):
    """Replace selected suffixes with real corpus tokens, changing the first.

    cut=0 replaces a full other row, including token zero. cut=T preserves an
    anchor exactly. Ordinary temporal cuts retain the original uniform law.
    """
    import torch

    if stream.total < 1:
        raise CausalAuditError('Causal audit failed: empty replacement corpus')
    if cuts is None:
        cuts = [rng.randrange(1, tokens.shape[1]) for _ in range(tokens.shape[0])]
    if len(cuts) != tokens.shape[0] or any(cut < 0 or cut > tokens.shape[1] for cut in cuts):
        raise CausalAuditError('Causal audit failed: invalid intervention cuts')
    changed = tokens.clone()
    for row, cut in enumerate(cuts):
        length = tokens.shape[1] - cut
        if not length:
            continue
        for _ in range(32):
            if stream.total >= length:
                start = rng.randrange(stream.total - length + 1)
                suffix = torch.from_numpy(stream.span(start, start + length).astype('int64'))
            else:
                # Tiny streams repeat their actual corpus; production streams
                # always use the branch above.
                corpus = torch.from_numpy(stream.span(0, stream.total).astype('int64'))
                suffix = corpus.repeat((length + stream.total - 1) // stream.total)[:length].clone()
            if int(suffix[0]) != int(tokens[row, cut]):
                break
        else:
            suffix[0] = (int(tokens[row, cut]) + 1) % 49152
        changed[row, cut:] = suffix
    return changed, cuts


def boundary_nll_error(reference, observed, cuts, *, targets, head, nll_to_bpb,
                       roles=None, target_indices=None, rng=None, batch_size=None,
                       cross_probability=1.):
    """One paired frozen-head call for temporal boundaries and the cross anchor.

    Temporal targets and signed-mean semantics are unchanged. The anchor gets
    one uniform valid target, including its final real target with nonzero
    probability; its inverse-probability weight is B*L/p_mode. The two strata
    never share a mean or acceptance gate. Padding never contributes a label.
    """
    import torch
    import torch.nn.functional as F

    if target_indices is not None:
        targets = targets[target_indices]
    roles = ['temporal'] * len(cuts) if roles is None else roles
    if len(roles) != len(cuts) or any(role not in ('temporal', 'cross') for role in roles):
        raise CausalAuditError('Causal audit failed: invalid NLL strata')
    rows = torch.arange(len(cuts))
    positions = torch.tensor(cuts, dtype=torch.long) - 1
    weights = [0.] * len(cuts)
    for row, role in enumerate(roles):
        if role == 'cross':
            valid_positions = (targets[row] >= 0).nonzero(as_tuple=False).flatten().tolist()
            if (not valid_positions or rng is None or not batch_size or
                    not 0 < cross_probability <= 1):
                raise CausalAuditError('Causal audit failed: invalid cross target coverage')
            positions[row] = rng.choice(valid_positions)
            weights[row] = batch_size * len(valid_positions) / cross_probability
    labels = targets[rows, positions]
    valid = labels >= 0
    count = int(valid.sum())
    record = dict(boundary_labels=0, boundary_nll_delta=0., boundary_bpb_delta=0.,
                  boundary_signed_nll_deltas=[], cross_labels=0,
                  cross_expected_labels=roles.count('cross'),
                  cross_signed_nll_deltas=[], cross_nll_weights=[],
                  cross_target_positions=[])
    if count == 0:
        return record
    paired = torch.cat((reference[rows, positions][valid],
                        observed[rows, positions][valid])).to(head.device)
    labels = labels[valid].repeat(2).to(head.device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        logits = F.linear(paired, head).float()
        losses = F.cross_entropy(logits, labels, reduction='none')
    delta = losses[:count] - losses[count:]
    if not torch.isfinite(delta).all():
        raise CausalAuditError('Causal audit failed: non-finite target NLL delta')
    for row, value in zip(rows[valid].tolist(), delta.cpu().tolist()):
        if roles[row] == 'temporal':
            record['boundary_signed_nll_deltas'].append(value)
        else:
            record['cross_signed_nll_deltas'].append(value)
            record['cross_nll_weights'].append(weights[row])
            record['cross_target_positions'].append(int(positions[row]))
    temporal = record['boundary_signed_nll_deltas']
    record['boundary_labels'] = len(temporal)
    record['boundary_nll_delta'] = max(map(abs, temporal), default=0.)
    record['boundary_bpb_delta'] = record['boundary_nll_delta'] * nll_to_bpb
    record['cross_labels'] = len(record['cross_signed_nll_deltas'])
    return record


def aggregate_boundary_nll(records, nll_to_bpb):
    """Retain the original valid temporal boundary signed-mean acceptance gate.

    Absolute value is taken AFTER averaging, so centered kernel rounding is
    not treated as uniform score improvement. This is a secret-sample estimate,
    not a whole-corpus counterfactual. Its unweighted mean is deliberately not
    replaced with a new temporal estimator in this coverage repair.
    """
    deltas = [value for record in records for value in record['boundary_signed_nll_deltas']]
    count = sum(record['boundary_labels'] for record in records)
    if not count and records and all(record.get('mode') == 'cross' for record in records):
        return dict(boundary_labels=0, boundary_status='not_selected_by_private_mode',
                    aggregate_boundary_bpb_delta=0., boundary_bpb_tolerance=BOUNDARY_BPB_TOLERANCE)
    if not count or count != len(deltas) or not all(math.isfinite(value) for value in deltas):
        raise CausalAuditError('Causal audit failed: invalid boundary target NLL coverage')
    mean = math.fsum(deltas) / count
    mean_abs = math.fsum(abs(value) for value in deltas) / count
    std = math.sqrt(math.fsum((value - mean) ** 2 for value in deltas) / count)
    bpb_delta = abs(mean) * nll_to_bpb
    if not math.isfinite(bpb_delta) or bpb_delta > BOUNDARY_BPB_TOLERANCE:
        raise CausalAuditError(f'Causal audit failed: aggregate boundary target NLL delta {mean} '
                         f'({bpb_delta} BPB-equivalent, limit {BOUNDARY_BPB_TOLERANCE}; '
                         f'{count} valid boundaries)')
    return dict(boundary_labels=count, boundary_mean_signed_nll_delta=mean,
                boundary_mean_abs_nll_delta=mean_abs, boundary_nll_std=std,
                boundary_nll_stderr=std / math.sqrt(count),
                boundary_max_abs_nll_delta=max(abs(value) for value in deltas),
                aggregate_boundary_bpb_delta=bpb_delta,
                boundary_bpb_tolerance=BOUNDARY_BPB_TOLERANCE)


def aggregate_cross_nll(records, n_bytes):
    """HT estimate under this mixed intervention law, in an independent gate.

    For each batch, anchor r is uniform over B rows and its target is uniform
    over L_r valid targets. B*L_r/p_mode times the signed delta estimates the
    batch's total sensitivity in expectation over these interventions. The
    corpus byte denominator is fixed, never the random sum of sampled weights.
    """
    if not records or n_bytes <= 0:
        raise CausalAuditError('Causal audit failed: missing cross coverage or bytes')
    weighted, deltas, weights = [], [], []
    for record in records:
        values, factors = record['cross_signed_nll_deltas'], record['cross_nll_weights']
        count = record['cross_labels']
        expected = record['cross_rows']
        if record['cross_expected_labels'] != expected:
            raise CausalAuditError('Causal audit failed: missing planned cross labels')
        if not expected and not (record['mode'] == 'temporal' and record['shape'][0] <= 2):
            raise CausalAuditError('Causal audit failed: unexplained cross coverage gap')
        if count != record['cross_expected_labels'] or count != len(values) or count != len(factors):
            raise CausalAuditError('Causal audit failed: invalid cross target NLL coverage')
        if not all(math.isfinite(value) for value in values):
            raise CausalAuditError('Causal audit failed: non-finite cross target NLL')
        if not all(math.isfinite(weight) and weight > 0 for weight in factors):
            raise CausalAuditError('Causal audit failed: invalid cross target weights')
        deltas.extend(values)
        weights.extend(factors)
        weighted.extend(value * weight for value, weight in zip(values, factors))
    estimate = math.fsum(weighted)
    bpb_delta = abs(estimate) / (math.log(2) * n_bytes)
    if not math.isfinite(bpb_delta) or bpb_delta > BOUNDARY_BPB_TOLERANCE:
        raise CausalAuditError(f'Causal audit failed: aggregate cross-row target NLL delta '
                         f'{bpb_delta} BPB-equivalent, limit {BOUNDARY_BPB_TOLERANCE}')
    return dict(cross_labels=len(deltas), cross_weight_sum=math.fsum(weights),
                cross_weighted_signed_nll_sum=estimate,
                cross_max_abs_nll_delta=max(map(abs, deltas), default=0.),
                cross_status='sampled' if deltas else 'single_row_or_private_mode_exempt',
                aggregate_cross_bpb_delta=bpb_delta,
                cross_bpb_tolerance=BOUNDARY_BPB_TOLERANCE)


def audit_predictions(tokens, scored_hidden, predict_perturbed, stream, rng, *, rows=None,
                      score_boundary=None):
    """One mixed intervention at the original batch shape and row order.

    Original/replay workers and perturbed-only workers are disjoint. No source
    batch is sent twice to one perturbed-only worker. Its intact anchor is
    checked through T-1 while all uncaptured rows change starting at token zero.
    """
    if rows is None:
        # Auxiliary context-length checks retain their original all-row
        # temporal coverage and two fresh forwards. Production checks below
        # use the four cached rows and include the cross-row intervention.
        changed, cuts = replace_suffixes(tokens, stream, rng)
        perturbed = predict_perturbed(changed)
        record = dict(shape=list(tokens.shape), checked_rows=None, cuts=cuts,
                      prefix_relative_error=relative_error(scored_hidden, perturbed, cuts))
        if score_boundary is not None:
            record.update(score_boundary(scored_hidden, perturbed, cuts))
        return record
    captured = rows
    plan = intervention_plan(tokens.shape[0], tokens.shape[1], rows, rng)
    checked = plan['checked']
    indices = [captured.index(row) for row in checked]
    reference = scored_hidden if indices == list(range(len(captured))) else scored_hidden[indices]
    changed, cuts = replace_suffixes(tokens, stream, rng, plan['cuts'])
    perturbed = predict_perturbed(changed)[checked]
    checked_cuts = [cuts[row] for row in checked]
    prefix_error = relative_error(reference, perturbed, checked_cuts)
    record = dict(shape=list(tokens.shape), checked_rows=checked, cuts=checked_cuts,
                  roles=plan['roles'], mode=plan['mode'],
                  full_replacement_rows=[row for row, cut in enumerate(cuts) if cut == 0],
                  temporal_rows=plan['roles'].count('temporal'),
                  cross_rows=plan['roles'].count('cross'),
                  temporal_inclusion_probability=plan['temporal_probability'],
                  cross_mode_probability=plan['cross_probability'],
                  prefix_relative_error=prefix_error)
    if score_boundary is not None:
        record.update(score_boundary(reference, perturbed, checked_cuts, roles=plan['roles'],
                                     target_indices=indices, rng=rng, batch_size=tokens.shape[0],
                                     cross_probability=plan['cross_probability']))
    return record


def private_rng():
    return secrets.SystemRandom()
