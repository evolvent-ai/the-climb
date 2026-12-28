"""One wall clock for setup, generation, candidate execution and scoring."""

from __future__ import annotations

import functools
import signal
import time

EVALUATION_WALL_SEC = 5100.0


class _EvaluationExpired(BaseException):
    """Cross runner error handlers so an exhausted suite cannot keep running."""


def bounded_evaluation(function):
    @functools.wraps(function)
    def evaluate(*args, **kwargs):
        def expired(_signum, _frame):
            raise _EvaluationExpired()

        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, EVALUATION_WALL_SEC)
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
