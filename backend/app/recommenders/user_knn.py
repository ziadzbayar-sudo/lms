"""User-based k nearest neighbours: learners whose path resembles yours.

The served learner's history ``u`` and each community learner's row ``v``
are compared by cosine. The ``k`` most similar learners vote for the
courses they followed, each vote weighted by their similarity::

    score(u, i) = Σ_{v ∈ N_k(u)} sim(u, v) · r_vi  /  Σ_{v ∈ N_k(u)} sim(u, v)

The oldest collaborative method (GroupLens, 1994). Intuitive, but costly on
large communities (every learner is compared with every other) and noisy
when histories are short.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .base import Context, NotApplicable, Ranking, Scored, plural, top_k
from .collaborative import binary, require_history_and_community


class UserKNN:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        matrix = require_history_and_community(context)
        target = context.history_vector
        row_norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        similarity = (matrix @ target) / (row_norms * np.linalg.norm(target) + 1e-12)
        order = np.argsort(-similarity, kind="stable")[: int(parameters["neighbours"])]
        neighbours = [v for v in order if similarity[v] > 0]
        if not neighbours:
            raise NotApplicable("Aucun apprenant n’a encore un parcours proche du vôtre.")
        sims = similarity[neighbours]
        votes = matrix[neighbours]
        scores = np.asarray(votes.T @ sims).ravel() / sims.sum()
        voters = np.asarray(binary(votes).sum(axis=0)).ravel()
        positive = [i for i in context.candidates if scores[i] > 0]
        if not positive:
            raise NotApplicable("Vos voisins n’ont suivi aucun autre cours.")
        ids = [item.id for item in context.items]
        entries = [
            Scored(
                i,
                float(scores[i]),
                f"Suivi par {plural(int(voters[i]), 'apprenant')} au parcours proche du vôtre",
                {"neighbours": float(voters[i])},
            )
            for i in top_k(scores.tolist(), positive, ids, limit)
        ]
        return Ranking(
            entries,
            "user_knn",
            {"community": matrix.shape[0], "neighbours_used": len(neighbours)},
        )
