"""Weighted hybrid: content, collaborative, rules and popularity together.

Four components rank all candidates and their rankings are merged (see
``fusion.py``): TF-IDF on the profile, item-based k-NN on the community,
the pedagogical rules, and popularity. A component that cannot run is
simply left out: a newcomer gets content, rules and popularity; a learner
with a history gets all four. Each recommendation keeps the reason of the
component that contributed most to it (Burke, 2002, "weighted" hybrid).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, Ranking, Scored
from .fusion import Component, explain, fuse
from .item_knn import ItemKNN
from .popular import Popular
from .progression import Progression
from .tfidf import Tfidf

CONTENT = {"profile_source": "both"}
COLLABORATIVE = {"neighbours": 20, "shrinkage": 5.0}
RULES = {"easier": "exclude"}


def components(parameters: Mapping[str, Any]) -> list[Component]:
    return [
        Component("content", "Contenu", Tfidf(), CONTENT, float(parameters["w_content"])),
        Component(
            "collaborative",
            "Collaboratif",
            ItemKNN(),
            COLLABORATIVE,
            float(parameters["w_collaborative"]),
        ),
        Component("rules", "Règles", Progression(), RULES, float(parameters["w_rules"])),
        Component("popular", "Popularité", Popular(), {}, float(parameters["w_popular"])),
    ]


class HybridWeighted:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        fused = fuse(context, components(parameters), str(parameters["fusion"]))
        ids = [item.id for item in context.items]
        order = sorted(fused.scores, key=lambda i: (-fused.scores[i], ids[i]))[:limit]
        entries = []
        for index in order:
            reason, details = explain(fused, index)
            entries.append(Scored(index, fused.scores[index], reason, details))
        return Ranking(entries, "hybrid_weighted", {"skipped": fused.skipped})
