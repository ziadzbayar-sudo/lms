"""Item-based k nearest neighbours: "learners who followed X also followed Y".

Two courses are similar when the same learners follow them. With ``r`` the
column of weights of a course over all community learners and ``n_ij`` the
number of learners who followed both::

    sim(i, j) = cos(r_i, r_j) · n_ij / (n_ij + s)

The *shrinkage* factor (Koren, 2008) lowers similarities resting on few
learners in common: two courses followed by the same single learner have a
cosine of 1, yet say little. With s = 5, one learner in common keeps a sixth
of the cosine, ten learners two thirds. Each course keeps only its ``k`` most similar neighbours; a
candidate's score is the weighted sum of its similarities to the courses of
the learner's history::

    score(u, i) = Σ_{h ∈ history} w_h · sim_k(i, h)

The item-item matrix changes slowly and is cached on the community.
Popular with e-commerce since Amazon (Linden et al., 2003) because it is
stable, fast and explains itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .collaborative import (
    binary,
    cache_key,
    cached,
    history_title,
    require_history_and_community,
)


def similarities(context: Context, neighbours: int, shrinkage: float) -> NDArray[np.float64]:
    def compute() -> NDArray[np.float64]:
        matrix = context.interactions
        co = (matrix.T @ matrix).toarray()
        norms = np.sqrt(np.diag(co))
        both = binary(matrix)
        common = (both.T @ both).toarray()  # n_ij
        cosine = co / (np.outer(norms, norms) + 1e-12)
        sim: NDArray[np.float64] = cosine * common / (common + shrinkage + 1e-12)
        np.fill_diagonal(sim, 0.0)
        # Keep the k strongest neighbours of each course (row), zero the rest.
        if neighbours < sim.shape[1]:
            weakest = np.argsort(-sim, axis=1, kind="stable")[:, neighbours:]
            np.put_along_axis(sim, weakest, 0.0, axis=1)
        return sim

    return cached(("item_knn", neighbours, shrinkage, *cache_key(context)), compute)


class ItemKNN:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        require_history_and_community(context)
        sim = similarities(context, int(parameters["neighbours"]), float(parameters["shrinkage"]))
        history = context.history
        columns = [index for index, _ in history]
        weights = np.array([entry.weight for _, entry in history])
        contributions = sim[:, columns] * weights  # courses x history
        scores = contributions.sum(axis=1)
        positive = [i for i in context.candidates if scores[i] > 0]
        if not positive:
            raise NotApplicable(
                "Aucun autre apprenant n’a suivi les mêmes cours que vous pour l’instant."
            )
        ids = [item.id for item in context.items]
        entries = []
        for i in top_k(scores.tolist(), positive, ids, limit):
            best = int(np.argmax(contributions[i]))
            source = history_title(context, columns[best])
            entries.append(
                Scored(
                    i,
                    float(scores[i]),
                    f"Les apprenants qui ont suivi « {source} » ont aussi suivi ce cours",
                    {"similarity": float(sim[i, columns[best]])},
                )
            )
        return Ranking(entries, "item_knn", {"community": context.interactions.shape[0]})
