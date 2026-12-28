"""One wall clock for setup, generation, candidate execution and scoring."""

from __future__ import annotations

import functools
import inspect
import signal
import time

EVALUATION_WALL_SEC = 5100.0
CORUN_EVALUATION_WALL_SEC = 5500.0


def evaluation_wall_sec(*, corun: bool = False) -> float:
    return (
        CORUN_EVALUATION_WALL_SEC
        if corun and EVALUATION_WALL_SEC == 5100.0
        else EVALUATION_WALL_SEC
    )


class _EvaluationExpired(BaseException):
    """Cross runner error handlers so an exhausted suite cannot keep running."""


def bounded_evaluation(function):
    signature = inspect.signature(function)

    @functools.wraps(function)
    def evaluate(*args, **kwargs):
        def expired(_signum, _frame):
            raise _EvaluationExpired()

        bound = signature.bind_partial(*args, **kwargs)
        corun = bool(bound.arguments.get("resources_prepared", False))
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, evaluation_wall_sec(corun=corun))
        try:
            return function(*args, **kwargs)
        except _EvaluationExpired:
            raise TimeoutError(
                "complete evaluation exceeded its wall-time budget"
            ) from None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    return evaluate


def remaining_time(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("complete evaluation exhausted its wall-time budget")
    return remaining
