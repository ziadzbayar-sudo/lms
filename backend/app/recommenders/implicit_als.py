"""Matrix factorisation for implicit feedback (Hu, Koren and Volinsky, 2008).

Learners do not rate courses; they enrol, finish, bookmark. Such *implicit*
feedback says what a learner did, not what they disliked: a course not
followed may simply be unknown. The method therefore separates

* a preference ``p_ui = 1`` if learner u has any relation to course i, else 0;
* a confidence ``c_ui = 1 + α · r_ui`` that grows with the weight r_ui
  (finished counts more than enrolled).

It finds ``f``-dimensional vectors x_u (learners) and y_i (courses) that
minimise, over *all* pairs, the confidence-weighted error plus a penalty::

    Σ_{u,i} c_ui (p_ui − x_uᵀ y_i)² + λ (Σ ‖x_u‖² + Σ ‖y_i‖²)

by alternating least squares: fix Y and solve every x_u exactly, then fix X
and solve every y_i, a few times. The served learner is then *folded in*
(their x_u is solved against the trained Y), so a composed lab profile works
like a real one.

Explanation, also from the paper: x_u = W_u Σ_j c_uj y_j with
W_u = (Yᵀ C_u Y + λI)⁻¹, so the score of course i splits into one
contribution per past course j, ``c_uj · y_iᵀ W_u y_j``. The largest one
names the reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .collaborative import cache_key, cached, history_title, require_history_and_community

Array = NDArray[np.float64]


def _solve(
    fixed: Array, gram: Array, confidences: sparse.csr_matrix, regularisation: float
) -> Array:
    """Solve every row of the other side against the ``fixed`` factors.

    For row u: (YᵀY + Yᵀ(C_u − I)Y + λI) x_u = Yᵀ C_u p_u, using only the
    non-zero entries of the row (Hu et al.'s speed-up).
    """
    factors = fixed.shape[1]
    result = np.zeros((confidences.shape[0], factors))
    identity = regularisation * np.eye(factors)
    for u in range(confidences.shape[0]):
        start, end = confidences.indptr[u], confidences.indptr[u + 1]
        columns = confidences.indices[start:end]
        if len(columns) == 0:
            continue
        c = confidences.data[start:end]
        y = fixed[columns]
        a = gram + (y.T * (c - 1)) @ y + identity
        b = (y.T * c).sum(axis=1)
        result[u] = np.linalg.solve(a, b)
    return result


def train(
    context: Context, factors: int, regularisation: float, alpha: float, iterations: int
) -> Array:
    """Course factors Y (courses x f), deterministic (seeded), cached."""
    return cached(
        ("implicit_als", factors, regularisation, alpha, iterations, *cache_key(context)),
        lambda: _train(context.interactions, factors, regularisation, alpha, iterations),
    )


def _train(
    weights: sparse.csr_matrix, factors: int, regularisation: float, alpha: float, iterations: int
) -> Array:
    confidences = weights.copy()
    confidences.data = 1 + alpha * confidences.data
    by_course = confidences.T.tocsr()
    rng = np.random.default_rng(0)
    users = rng.normal(scale=0.01, size=(weights.shape[0], factors))
    items = rng.normal(scale=0.01, size=(weights.shape[1], factors))
    for _ in range(iterations):
        users = _solve(items, items.T @ items, confidences, regularisation)
        items = _solve(users, users.T @ users, by_course, regularisation)
    return items


class ImplicitALS:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        matrix = require_history_and_community(context)
        alpha = float(parameters["alpha"])
        regularisation = float(parameters["regularisation"])
        factors = max(1, min(int(parameters["factors"]), len(context.items) - 1))
        items = train(context, factors, regularisation, alpha, int(parameters["iterations"]))
        history = context.history
        columns = [index for index, _ in history]
        c = 1 + alpha * np.array([entry.weight for _, entry in history])
        y = items[columns]
        w = np.linalg.inv(items.T @ items + (y.T * (c - 1)) @ y + regularisation * np.eye(factors))
        # contributions[i, j] = c_j · y_iᵀ W y_j; their sum is the score.
        contributions = (items @ w @ y.T) * c
        scores = contributions.sum(axis=1)
        positive = [i for i in context.candidates if scores[i] > 1e-6]
        if not positive:
            raise NotApplicable("Le modèle ne trouve aucun cours lié à votre historique.")
        ids = [item.id for item in context.items]
        entries = []
        for i in top_k(scores.tolist(), positive, ids, limit):
            best = int(np.argmax(contributions[i]))
            entries.append(
                Scored(
                    i,
                    float(scores[i]),
                    f"En lien avec « {history_title(context, columns[best])} », "
                    "d’après les parcours d’apprenants semblables",
                    {"contribution": float(contributions[i, best])},
                )
            )
        return Ranking(entries, "implicit_als", {"community": matrix.shape[0], "factors": factors})
