"""Use the ordinary trajectory mean at all times."""

from . import case_state


def choose_estimator(stats):
    case_state.current.observe(stats)
    return {"kind": "MEAN"}
