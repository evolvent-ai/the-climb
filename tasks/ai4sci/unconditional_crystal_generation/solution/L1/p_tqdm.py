# Import-name shim: pinned CDVAE imports the module name ``p_tqdm``, so this
# file must keep exactly that name.
"""Small compatibility subset of :mod:`p_tqdm` used by pinned CDVAE.

The frozen task environment does not contain p_tqdm.  CDVAE only calls
``p_umap(function, *iterables, num_cpus=N)`` while preprocessing crystals.
Joblib is already present through the frozen hydra-joblib dependency and its
loky backend can serialize CDVAE's nested worker function.  No progress UI is
needed in the owner signing log.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable


def _mapped(
    function: Callable[..., Any],
    *iterables: Iterable[Any],
    num_cpus: int = 1,
    **_progress_kwargs: Any,
) -> list[Any]:
    arguments = zip(*iterables)
    workers = max(1, int(num_cpus))
    if workers == 1:
        return [function(*items) for items in arguments]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=workers, backend="loky", batch_size="auto")(
        delayed(function)(*items) for items in arguments
    )


def p_umap(function: Callable[..., Any], *iterables: Iterable[Any], **kwargs: Any):
    return _mapped(function, *iterables, **kwargs)


def p_map(function: Callable[..., Any], *iterables: Iterable[Any], **kwargs: Any):
    return _mapped(function, *iterables, **kwargs)


def p_uimap(function: Callable[..., Any], *iterables: Iterable[Any], **kwargs: Any):
    return iter(_mapped(function, *iterables, **kwargs))


def p_imap(function: Callable[..., Any], *iterables: Iterable[Any], **kwargs: Any):
    return iter(_mapped(function, *iterables, **kwargs))
