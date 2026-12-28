"""Reward mapping for a QC-approved NoC ladder; Q3 score stays unchanged.

Reference approval and physical calibration are separate release obligations.
This module never chooses, swaps or estimates reference implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .calibration import sha256_string
from .step_3_scorer import SCORE_UPPER_BOUND


@dataclass(frozen=True)
class SignedLadder:
    l1: float
    l2: float
    l3: float | None
    tolerance: float
    horizon_value: float = SCORE_UPPER_BOUND
    horizon_gamma: float = 1.0

    def __post_init__(self):
        values = (self.l1, self.l2, self.tolerance, self.horizon_value, self.horizon_gamma)
        if self.l3 is not None:
            values += (self.l3,)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError('Reference values must be finite numbers')
        if self.tolerance < 0 or self.horizon_gamma <= 0 or self.horizon_value > SCORE_UPPER_BOUND:
            raise ValueError('Invalid reference tolerance or reward horizon configuration')
        anchors = (1.0, self.l1, self.l2)
        if self.l3 is not None:
            anchors += (self.l3,)
        anchors += (self.horizon_value,)
        if any(high - low <= self.tolerance for low, high in zip(anchors, anchors[1:])):
            raise ValueError('The specified author ladder must exceed tolerance in its fixed order')


def approved_ladder(spec: dict, metadata: dict, *, calibration_sha256: str,
                    evaluation_sha256: str) -> SignedLadder:
    """Read records already installed in the private, immutable QC context.

    Signature fields are QC receipt identities, not public-key authentication.
    Authority comes from the private installation. Bind every active reference
    to this exact evaluator and normalization; an unsigned L3 remains absent.
    """
    if not sha256_string(calibration_sha256) or not sha256_string(evaluation_sha256):
        raise ValueError('Expected actual evaluator and normalization identities')
    horizon = spec.get('horizon')
    if (spec.get('release_blocked') is not False or spec.get('metric') != 'score'
            or spec.get('direction') != 'higher' or spec.get('tie_tolerance_mode') != 'absolute'
            or spec.get('baseline', {}).get('value') != 1.0
            or not isinstance(horizon, dict)):
        raise ValueError('The NoC reference specification has not passed QC')
    binding = spec['reference_binding']
    if (binding.get('evaluation_sha256') != evaluation_sha256
            or binding.get('calibration_sha256') != calibration_sha256
            or any(not sha256_string(binding.get(key)) for key in
                   ('historical_evaluation_sha256', 'historical_calibration_sha256'))):
        raise ValueError('Reference binding belongs to another evaluator or normalization')
    scores = []
    for level, expected in (('l1', 'credit_based_3_vc'), ('l2', 'preemptive_vc'), ('l3', None)):
        record = metadata[level]
        score = record.get('score', {})
        if level == 'l3' and all(score.get(key) is None for key in
                                 ('value', 'signature_sha256', 'source_sha256')):
            scores.append(None)
            continue
        attributes = record.get('attributes', {})
        if (score.get('eligible') is not True
                or any(not sha256_string(score.get(key)) for key in
                       ('signature_sha256', 'source_sha256'))
                or attributes.get('calibration_sha256') != binding['historical_calibration_sha256']
                or attributes.get('evaluation_sha256') != binding['historical_evaluation_sha256']
                or (expected is not None and record.get('method', {}).get('name') != expected)):
            raise ValueError(f'{level} is unapproved, relabelled or belongs to another setting')
        scores.append(score.get('value'))
    return SignedLadder(*scores, spec.get('tie_tolerance'),
                        horizon_value=horizon.get('value'), horizon_gamma=horizon.get('gamma'))


def reward(score: float, references: SignedLadder) -> dict:
    if (type(score) not in (int, float) or not math.isfinite(score)
            or not 0 <= score <= SCORE_UPPER_BOUND):
        raise ValueError('Expected a valid Q3 score in [0,27]')
    anchors = (1.0, references.l1, references.l2)
    if references.l3 is not None:
        anchors += (references.l3,)
    progress = sum(max(0.0, min(1.0, (score - low) / (high - low)))
                   for low, high in zip(anchors, anchors[1:]))
    horizon = (max(0.0, min(1.0, (score - references.l3)
                            / (references.horizon_value - references.l3))) ** references.horizon_gamma
               if references.l3 is not None else 0.0)
    return {'reward': progress + horizon, 'ladder_progress': progress, 'horizon_index': horizon,
            'l1_clear': int(score >= references.l1 - references.tolerance),
            'l2_clear': int(score >= references.l2 - references.tolerance),
            'l3_clear': int(references.l3 is not None
                            and score >= references.l3 - references.tolerance),
            'l3_established': references.l3 is not None, 'score': score}
