"""Trusted MPS-to-binary-protocol loader backed by HiGHS' parser."""

from __future__ import annotations

from pathlib import Path
import gzip
import shutil
import tempfile

import highspy
import numpy as np
from scipy import sparse

from lp_protocol import LPInput, normalize


def load_mps(path: Path) -> LPInput:
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    path = path.resolve(strict=True)
    if path.suffix == ".gz":
        # The pinned HiGHS Python wheel has no zlib support. Decompress without
        # changing any MPS coefficient before passing it to the same parser.
        with tempfile.TemporaryDirectory(prefix="lp_mps_") as directory:
            expanded = Path(directory) / path.stem
            with gzip.open(path, "rb") as source, expanded.open("wb") as target:
                shutil.copyfileobj(source, target)
            status = highs.readModel(str(expanded))
    else:
        status = highs.readModel(str(path))
    if status != highspy.HighsStatus.kOk:
        raise ValueError(f"HiGHS rejected MPS input: {status}")
    lp = highs.getLp()
    if any(kind != highspy.HighsVarType.kContinuous for kind in lp.integrality_):
        raise ValueError("headline real track accepts continuous LPs only")
    if lp.a_matrix_.format_ != highspy.MatrixFormat.kColwise:
        raise ValueError("HiGHS did not return the expected columnwise matrix")
    matrix = sparse.csc_matrix(
        (
            np.asarray(lp.a_matrix_.value_, dtype=np.float64),
            np.asarray(lp.a_matrix_.index_, dtype=np.int32),
            np.asarray(lp.a_matrix_.start_, dtype=np.int32),
        ),
        shape=(int(lp.num_row_), int(lp.num_col_)),
    ).tocsr()
    objective = np.asarray(lp.col_cost_, dtype=np.float64)
    if lp.sense_ == highspy.ObjSense.kMaximize:
        objective = -objective
    elif lp.sense_ != highspy.ObjSense.kMinimize:
        raise ValueError(f"unsupported objective sense: {lp.sense_}")
    # Constant objective offsets do not alter the minimizer or KKT equations;
    # the verifier omits the same constant from both primal and dual values.
    return normalize(
        LPInput(
            matrix=matrix,
            objective=objective,
            constraint_lower=np.asarray(lp.row_lower_, dtype=np.float64),
            constraint_upper=np.asarray(lp.row_upper_, dtype=np.float64),
            variable_lower=np.asarray(lp.col_lower_, dtype=np.float64),
            variable_upper=np.asarray(lp.col_upper_, dtype=np.float64),
        )
    )
