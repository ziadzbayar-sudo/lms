"""Pedagogical rules: the right level, the next step, the same path.

Not learnt from data: written by people who teach. The learner's level is
the one they declared, or else the highest level among the courses they
finished (beginner when nothing is known). Then, for each candidate:

=========================================  ======  ==========================
Rule                                       Points  Reason shown
=========================================  ======  ==========================
Next step: a finished course of the same     3     « Étape suivante après … »
topic, exactly one level below
Same level as the learner                    2     « À votre niveau (…) »
One level above (a stretch)                  1     « Un cran au-dessus … »
Topic of a course the learner follows        +1    « Dans un thème que vous … »
Topic or tag matching a declared interest    +1    « Correspond à votre … »
=========================================  ======  ==========================

Courses two levels above the learner are never proposed (too hard), and
easier ones only if ``easier`` allows it. Ties go to the more popular
course. The rules filter as much as they rank: the cascade hybrid uses them
to clean up what the other methods propose.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored
from .text import fold

LEVELS = {"beginner": 0, "intermediate": 1, "advanced": 2}
LEVEL_NAMES = {0: "débutant", 1: "intermédiaire", 2: "avancé"}


@dataclass(frozen=True, slots=True)
class Judgement:
    """What the rules say about one candidate."""

    admissible: bool
    points: float
    reason: str


def learner_level(context: Context) -> tuple[int, str]:
    """(level, where it comes from), for the explanations and the lab."""
    declared = context.profile.level
    if declared in LEVELS:
        return LEVELS[declared], "declared"
    finished = [
        LEVELS.get(context.items[index].level, 0)
        for index, entry in context.history
        if entry.completed
    ]
    if finished:
        return max(finished), "inferred"
    return 0, "default"


def judge(context: Context, parameters: Mapping[str, Any]) -> dict[int, Judgement]:
    level, _ = learner_level(context)
    allow_easier = parameters.get("easier", "exclude") == "allow"
    finished = [context.items[index] for index, entry in context.history if entry.completed]
    followed_topics = {fold(context.items[index].topic) for index, _ in context.history}
    interests = [(interest, fold(interest)) for interest in context.profile.interests]

    verdicts: dict[int, Judgement] = {}
    for index in context.candidates:
        item = context.items[index]
        item_level = LEVELS.get(item.level, 0)
        topic = fold(item.topic)
        if item_level >= level + 2 or (item_level < level and not allow_easier):
            verdicts[index] = Judgement(False, 0.0, "")
            continue

        # (points, priority on a tie, reason): on equal points the more
        # personal reason is shown (next step, interest, topic, then level).
        rules: list[tuple[float, int, str]] = []
        previous = next(
            (
                done
                for done in finished
                if fold(done.topic) == topic and LEVELS.get(done.level, 0) == item_level - 1
            ),
            None,
        )
        if previous is not None:
            rules.append((3.0, 4, f"Étape suivante après « {previous.title} »"))
        if item_level == level:
            rules.append((2.0, 1, f"À votre niveau ({LEVEL_NAMES[level]})"))
        elif item_level == level + 1:
            rules.append((1.0, 1, "Un cran au-dessus de votre niveau"))
        else:
            rules.append((0.5, 1, "Pour revoir les bases"))
        if topic and topic in followed_topics:
            rules.append((1.0, 2, f"Dans un thème que vous suivez : {item.topic}"))
        words = {topic, *(fold(tag) for tag in item.tags)}
        match = next((raw for raw, key in interests if key in words), None)
        if match is not None:
            rules.append((1.0, 3, f"Correspond à votre intérêt « {match} »"))

        points = sum(rule[0] for rule in rules)
        reason = max(rules, key=lambda rule: (rule[0], rule[1]))[2]
        verdicts[index] = Judgement(True, points, reason)
    return verdicts


class Progression:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        verdicts = judge(context, parameters)
        admissible = [i for i, verdict in verdicts.items() if verdict.admissible]
        if not admissible:
            raise NotApplicable("Aucun cours du catalogue ne correspond à votre niveau.")
        order = sorted(
            admissible,
            key=lambda i: (-verdicts[i].points, -context.items[i].learners, context.items[i].id),
        )[:limit]
        level, source = learner_level(context)
        return Ranking(
            [Scored(i, verdicts[i].points, verdicts[i].reason) for i in order],
            "progression",
            {"learner_level": LEVEL_NAMES[level], "level_source": source},
        )
