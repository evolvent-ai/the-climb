"""Miller et al. (2015) residual-spectral threshold localization."""

from paper_methods import confirm_supports, miller_proposals


def solve(instance, seed, config, evaluate_candidate):
    return confirm_supports(instance, miller_proposals(instance, config), evaluate_candidate)
