"""Association rules: "courses often followed together".

From market-basket analysis (Agrawal et al., 1993). For a past course h
and a candidate i, over the community's N learners::

    support(h → i)    = n(h, i) / N
    confidence(h → i) = n(h, i) / n(h)
    lift(h → i)       = confidence(h → i) / (n(i) / N)

Confidence alone favours courses everyone follows; lift > 1 means h makes i
*more* likely than usual. A rule is kept when at least ``min_count``
learners support it and its lift reaches ``min_lift``; a candidate scores
the confidence of its best rule. The most readable method of all, and the
coarsest: it ignores weights and looks at one past course at a time.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .collaborative import binary, course_counts, history_title, require_history_and_community


class AssociationRules:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        matrix = binary(require_history_and_community(context))
        learners = matrix.shape[0]
        counts = course_counts(matrix)
        columns = [index for index, _ in context.history]
        together = (matrix.T @ matrix[:, columns]).toarray()  # courses x history
        with np.errstate(divide="ignore", invalid="ignore"):
            confidence = np.where(counts[columns] > 0, together / counts[columns], 0.0)
            lift = np.where(counts[:, None] > 0, confidence / (counts[:, None] / learners), 0.0)
        valid = (together >= int(parameters["min_count"])) & (lift >= float(parameters["min_lift"]))
        rule_scores = np.where(valid, confidence, 0.0)
        scores = rule_scores.max(axis=1)
        positive = [i for i in context.candidates if scores[i] > 0]
        if not positive:
            raise NotApplicable("Aucune règle assez fréquente ne part de vos cours.")
        ids = [item.id for item in context.items]
        entries = []
        for i in top_k(scores.tolist(), positive, ids, limit):
            best = int(np.argmax(rule_scores[i]))
            percent = round(100 * confidence[i, best])
            entries.append(
                Scored(
                    i,
                    float(scores[i]),
                    f"{percent} % des apprenants de « {history_title(context, columns[best])} » "
                    "ont aussi suivi ce cours",
                    {
                        "confidence": float(confidence[i, best]),
                        "lift": float(lift[i, best]),
                        "support_count": float(together[i, best]),
                    },
                )
            )
        return Ranking(entries, "association", {"community": learners})
