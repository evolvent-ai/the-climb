"""Hajek-Wu-Xu (2017) Algorithm 1 with a residual-spectral initializer."""

from paper_methods import confirm_supports, withholding_proposals


def solve(instance, seed, config, evaluate_candidate):
    return confirm_supports(instance, withholding_proposals(instance, seed, config), evaluate_candidate)
