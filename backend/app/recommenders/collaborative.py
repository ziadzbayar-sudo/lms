"""What every collaborative method needs: a history and a community.

Collaborative filtering recommends from what *other* learners did. It needs
the served learner's past (whom do they resemble?) and enough other
learners to learn from. When either is missing, the method raises
``NotApplicable`` and the service falls back, saying why: the "cold start"
problem, which the switching hybrid of this step addresses.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .base import Context, NotApplicable

MIN_COMMUNITY = 2


def require_history_and_community(context: Context) -> sparse.csr_matrix:
    if not context.history:
        raise NotApplicable(
            "Aucun cours suivi : le filtrage collaboratif part de votre historique."
        )
    matrix = context.interactions
    if matrix.shape[0] < MIN_COMMUNITY:
        raise NotApplicable("Trop peu d’apprenants pour le filtrage collaboratif.")
    return matrix


def binary(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """1 where a learner has any relation to a course."""
    result = matrix.copy()
    result.data = np.ones_like(result.data)
    return result


def course_counts(matrix: sparse.csr_matrix) -> NDArray[np.float64]:
    """Number of community learners related to each course."""
    return np.asarray(binary(matrix).sum(axis=0), dtype=np.float64).ravel()


def cache_key(context: Context) -> tuple[Any, ...]:
    """What a trained model depends on: the community and the catalogue's ids."""
    return (context.community, tuple(item.id for item in context.items))


_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_CACHE_SIZE = 8
_LOCK = threading.Lock()


def cached[T](key: tuple[Any, ...], compute: Callable[[], T]) -> T:
    """A small LRU cache for trained models, keyed on what they depend on.

    ``functools.lru_cache`` would hash every argument, the served learner's
    profile included: each learner would miss the cache. Here the key is
    explicit (method, parameters, community, catalogue ids).
    """
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]  # type: ignore[no-any-return]
    value = compute()  # outside the lock: training may take a while
    with _LOCK:
        _CACHE[key] = value
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return value


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def history_title(context: Context, index: int) -> str:
    return context.items[index].title
