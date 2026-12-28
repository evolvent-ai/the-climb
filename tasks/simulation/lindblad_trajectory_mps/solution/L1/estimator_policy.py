"""L1 reference policy — estimator.

Second human SOTA. Plain sample mean: this rung's mechanism is the
unravelling, and the control variate is left to the agent. MEAN is
also the only estimator that cannot leave the physical range, since
it averages observations already bounded by 1.
"""


def choose_estimator(stats):
    return {"kind": "MEAN"}
