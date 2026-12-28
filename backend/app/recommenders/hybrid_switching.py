"""Switching hybrid: one method or another, depending on the learner.

Collaborative filtering is strong once a learner has a history and useless
before (the cold start); content-based methods work from declared interests
alone. The switching hybrid (Burke, 2002) picks:

* fewer than ``min_history`` past courses -> TF-IDF on the profile;
* otherwise -> item-based k-NN, and TF-IDF if k-NN still cannot rank.

The branch taken is shown in the lab.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, NotApplicable, Ranking
from .hybrid_weighted import COLLABORATIVE, CONTENT
from .item_knn import ItemKNN
from .tfidf import Tfidf


class HybridSwitching:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        threshold = int(parameters["min_history"])
        if len(context.history) >= threshold:
            try:
                ranking = ItemKNN().rank(context, limit, COLLABORATIVE)
                return Ranking(
                    ranking.entries,
                    "hybrid_switching",
                    {"branch": "collaboratif", **ranking.metadata},
                )
            except NotApplicable as reason:
                note = str(reason)
        else:
            note = f"historique de moins de {threshold} cours"
        ranking = Tfidf().rank(context, limit, CONTENT)
        return Ranking(ranking.entries, "hybrid_switching", {"branch": "contenu", "why": note})
