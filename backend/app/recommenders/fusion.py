"""Running several algorithms and merging their rankings (for the hybrids).

Each component ranks *every* candidate; a component that cannot run (no
history, no community, nothing matching) is skipped and the reason kept for
the lab. Two ways to merge:

* **rank** (default): weighted Reciprocal Rank Fusion (Cormack et al.,
  2009). A course ranked r by component m earns ``w_m / (60 + r)``. Only
  positions matter, so a cosine in [0, 1] and a count of learners can be
  combined without pretending they share a scale.
* **score**: each component's scores rescaled to [0, 1] (min-max), then
  weighted. Keeps the size of the gaps, at the price of trusting the scales.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .base import Algorithm, Context, ModelUnavailable, NotApplicable, Scored

RRF_K = 60


@dataclass(frozen=True)
class Component:
    name: str
    #: French label, for explanations of skipped components in the lab.
    label: str
    algorithm: Algorithm
    parameters: Mapping[str, Any]
    weight: float


@dataclass
class Fused:
    scores: dict[int, float]
    #: Per course: component name -> weighted contribution.
    contributions: dict[int, dict[str, float]]
    #: Per course: component name -> that component's own entry.
    entries: dict[int, dict[str, Scored]]
    skipped: dict[str, str] = field(default_factory=dict)


def fuse(context: Context, components: list[Component], method: str) -> Fused:
    fused = Fused({}, {}, {})
    count = len(context.candidates)
    for component in components:
        if component.weight <= 0:
            continue
        try:
            ranking = component.algorithm.rank(context, count, component.parameters)
        except (NotApplicable, ModelUnavailable) as reason:
            fused.skipped[component.label] = str(reason)
            continue
        entries = ranking.entries
        if method == "score" and entries:
            values = [entry.score for entry in entries]
            low, high = min(values), max(values)
            span = high - low
        for rank, entry in enumerate(entries):
            if method == "score":
                share = (entry.score - low) / span if span > 0 else 1.0
            else:
                share = 1 / (RRF_K + rank + 1)
            value = component.weight * share
            fused.scores[entry.index] = fused.scores.get(entry.index, 0.0) + value
            fused.contributions.setdefault(entry.index, {})[component.name] = value
            fused.entries.setdefault(entry.index, {})[component.name] = entry
    if not fused.scores:
        reasons = " ; ".join(f"{label} : {why}" for label, why in fused.skipped.items())
        raise NotApplicable(f"Aucune méthode n’a pu classer les cours ({reasons}).")
    return fused


def explain(fused: Fused, index: int) -> tuple[str, dict[str, float]]:
    """The reason of the component that contributed most to this course."""
    contributions = fused.contributions[index]
    best = max(contributions, key=lambda name: (contributions[name], name))
    return fused.entries[index][best].reason, dict(contributions)
