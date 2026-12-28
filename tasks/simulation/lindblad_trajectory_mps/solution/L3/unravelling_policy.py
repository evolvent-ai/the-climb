"""Select generator-preserving jump operators using the short-time diagnostics."""

from . import case_state


def choose_unravelling(stats):
    case = case_state.current
    channels = stats["channels"]
    # Projective Pauli jumps reduce entanglement. In the slower rotation
    # regime, prefer low-variance unravellings to extra projections.
    weak = case.field is not None and case.field < (0.775 if case.wall else 0.8)
    if case.model == "xxx" or (weak and case.group != "unital_monitoring"):
        if len(channels) >= 2:
            return {"kind": "HADAMARD_FIRST2"}
        return {"kind": "CHANNELWISE", "ids": ["STD"] * len(channels)}

    family = "ANALOG_TP_PI4" if weak else "PAULI_PROJECTOR"
    ids = [f"{family}_{ch}" if ch in ("x", "y", "z") else "STD" for ch in channels]
    return {"kind": "CHANNELWISE", "ids": ids}
