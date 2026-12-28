"""Cascade hybrid: propose widely, then let the pedagogical rules decide.

Stage 1, the weighted hybrid without its rule component, proposes the best
``candidate_pool`` courses. Stage 2 applies the pedagogical rules: courses
the rules reject (too hard, too easy) are removed, and the rest are
re-ordered by::

    final = (1 − β) · stage-1 score (rescaled to [0, 1]) + β · rule points (rescaled)

β = 0 keeps the stage-1 order and only filters; β = 1 orders by the rules
alone. A refinement in the sense of Burke (2002): a later stage never
brings in a course an earlier stage did not propose.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored
from .hybrid_weighted import HybridWeighted
from .progression import judge


class HybridCascade:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        pool = int(parameters["candidate_pool"])
        beta = float(parameters["beta"])
        stage_one = HybridWeighted().rank(
            context,
            pool,
            {
                "w_content": 1.0,
                "w_collaborative": 1.0,
                "w_rules": 0.0,
                "w_popular": 0.2,
                "fusion": "rank",
            },
        )
        verdicts = judge(context, {"easier": parameters["easier"]})
        kept = [
            e for e in stage_one.entries if verdicts.get(e.index) and verdicts[e.index].admissible
        ]
        if not kept:
            raise NotApplicable("Aucun cours proposé ne correspond à votre niveau.")
        top = max(e.score for e in stage_one.entries)
        best_points = max(verdicts[e.index].points for e in kept) or 1.0
        ids = [item.id for item in context.items]
        scored = []
        for entry in kept:
            verdict = verdicts[entry.index]
            first = entry.score / top if top > 0 else 0.0
            rules = verdict.points / best_points
            final = (1 - beta) * first + beta * rules
            # A "next step" is the most useful thing a learner can be told.
            reason = verdict.reason if verdict.reason.startswith("Étape suivante") else entry.reason
            scored.append(Scored(entry.index, final, reason, {"stage_one": first, "rules": rules}))
        scored.sort(key=lambda s: (-s.score, ids[s.index]))
        return Ranking(
            scored[:limit],
            "hybrid_cascade",
            {
                "proposed": len(stage_one.entries),
                "removed_by_rules": len(stage_one.entries) - len(kept),
                "skipped": stage_one.metadata.get("skipped", {}),
            },
        )
