"""Collaborative filtering, pedagogical rules and hybrids on a hand-made community."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from app.recommenders import collaborative, implicit_als
from app.recommenders.base import Community, Context, HistoryEntry, Item, Profile
from app.recommenders.service import recommend
from app.recommenders.text import course_document

NOW = datetime(2026, 12, 28, tzinfo=UTC)


def course(id_: str, title: str, topic: str, level: str, tags: tuple[str, ...] = ()) -> Item:
    return Item(
        id=id_,
        title=title,
        document=course_document(title=title, topic=topic, tags=tags, summary="", description=""),
        topic=topic,
        tags=tags,
        level=level,
        learners=0,
    )


CATALOGUE = tuple(
    sorted(
        (
            course("p1", "Python débutant", "Programmation", "beginner", ("python",)),
            course("p2", "Python intermédiaire", "Programmation", "intermediate", ("python",)),
            course("p3", "Python avancé", "Programmation", "advanced", ("python",)),
            course("d1", "Données débutant", "Données", "beginner", ("pandas",)),
            course("d2", "Données intermédiaire", "Données", "intermediate", ("pandas",)),
            course("n1", "Réseaux débutant", "Réseaux", "beginner", ("tcp",)),
            course("n2", "Réseaux intermédiaire", "Réseaux", "intermediate", ("tcp",)),
        ),
        key=lambda item: item.id,
    )
)


def rows(*groups: tuple[int, tuple[str, ...]]) -> Community:
    """``(10, ("p1", "p2"))``: ten learners who followed p1 and p2."""
    result = []
    for count, courses in groups:
        result.extend([tuple((c, 1.0) for c in courses)] * count)
    return Community(tuple(result))


COMMUNITY = rows(
    (10, ("p1", "p2")),
    (6, ("p1", "d1")),
    (2, ("p1",)),
    (3, ("n1", "n2")),
    (1, ("p1", "n2")),
)


def context(
    history: tuple[HistoryEntry, ...] = (),
    *,
    interests: tuple[str, ...] = (),
    level: str | None = None,
    community: Community = COMMUNITY,
) -> Context:
    exclude = frozenset(entry.item_id for entry in history)
    return Context(
        CATALOGUE,
        Profile(interests=interests, history=history, exclude=exclude, level=level),
        NOW,
        community,
    )


def ids(result: Any, ctx: Context) -> list[str]:
    return [ctx.items[entry.index].id for entry in result.entries]


FOLLOWS_P1 = (HistoryEntry("p1", 1.0),)
FINISHED_P1 = (HistoryEntry("p1", 2.0, "avez terminé", completed=True),)


@pytest.fixture(autouse=True)
def fresh_cache() -> None:
    collaborative.clear_cache()


# --- Collaborative filtering -----------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["item_knn", "user_knn", "implicit_als", "association"])
def test_collaborative_needs_history_and_community(algorithm: str) -> None:
    newcomer = recommend(algorithm, context(interests=("python",)))
    assert newcomer.fallback == (
        "Aucun cours suivi : le filtrage collaboratif part de votre historique."
    )
    alone = recommend(algorithm, context(FOLLOWS_P1, community=rows((1, ("p1", "p2")))))
    assert alone.fallback == "Trop peu d’apprenants pour le filtrage collaboratif."


def test_item_knn_follows_co_enrolment() -> None:
    ctx = context(FOLLOWS_P1)
    result = recommend("item_knn", ctx, limit=3, fill=False)
    assert ids(result, ctx)[:2] == ["p2", "d1"]
    assert result.entries[0].reason == (
        "Les apprenants qui ont suivi « Python débutant » ont aussi suivi ce cours"
    )
    # cos(p1, p2) = 10 / (√19 · √10) without shrinkage
    raw = recommend("item_knn", ctx, limit=1, parameters={"shrinkage": 0})
    assert raw.entries[0].details["similarity"] == pytest.approx(10 / (19**0.5 * 10**0.5))


def test_shrinkage_discounts_rare_pairs() -> None:
    ctx = context((HistoryEntry("n2", 1.0),))
    plain = recommend("item_knn", ctx, limit=2, fill=False, parameters={"shrinkage": 0})
    shrunk = recommend("item_knn", ctx, limit=2, fill=False, parameters={"shrinkage": 50})
    # n1 shares 3 learners with n2; p1 only 1. Shrinkage widens the gap.
    # Without it: 0.866 against 0.115; with s = 50: × 3/53 against × 1/51.
    gap_plain = plain.entries[0].score / plain.entries[1].score
    gap_shrunk = shrunk.entries[0].score / shrunk.entries[1].score
    assert ids(plain, ctx)[0] == "n1"
    assert gap_shrunk > gap_plain


def test_user_knn_listens_to_similar_learners() -> None:
    ctx = context((HistoryEntry("p1", 1.0), HistoryEntry("d1", 1.0)))
    result = recommend("user_knn", ctx, limit=2, fill=False, parameters={"neighbours": 6})
    # The 6 nearest learners followed exactly p1 and d1: nothing new to vote for...
    assert result.fallback == "Vos voisins n’ont suivi aucun autre cours."
    wider = recommend("user_knn", ctx, limit=2, fill=False, parameters={"neighbours": 30})
    assert ids(wider, ctx)[0] == "p2"
    assert wider.entries[0].reason == "Suivi par 10 apprenants au parcours proche du vôtre"


def test_implicit_als_ranks_explains_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = implicit_als._train

    def counting(*args: Any) -> Any:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(implicit_als, "_train", counting)
    ctx = context(FOLLOWS_P1)
    first = recommend("implicit_als", ctx, limit=3, fill=False)
    assert ids(first, ctx)[0] == "p2"
    assert first.entries[0].reason == (
        "En lien avec « Python débutant », d’après les parcours d’apprenants semblables"
    )
    # Another learner, same community: the trained model is reused.
    other = context((HistoryEntry("n1", 1.0),))
    second = recommend("implicit_als", other, limit=1, fill=False)
    assert ids(second, other) == ["n2"]
    assert len(calls) == 1
    again = recommend("implicit_als", ctx, limit=3, fill=False)
    assert ids(again, ctx) == ids(first, ctx)


def test_association_rules_report_confidence() -> None:
    ctx = context(FOLLOWS_P1)
    result = recommend("association", ctx, limit=5, fill=False)
    # n(p1) = 19 learners; n(p1, p2) = 10; n(p1, n2) = 1 < min_count.
    assert ids(result, ctx) == ["p2", "d1"]
    assert result.entries[0].reason == (
        "53 % des apprenants de « Python débutant » ont aussi suivi ce cours"
    )
    assert result.entries[0].details["support_count"] == 10
    loose = recommend(
        "association", ctx, limit=5, fill=False, parameters={"min_count": 1, "min_lift": 0}
    )
    assert "n2" in ids(loose, ctx)


# --- Pedagogical rules ----------------------------------------------------------------


def test_next_step_comes_first_and_too_hard_is_never_proposed() -> None:
    ctx = context(FINISHED_P1, level="beginner")
    result = recommend("progression", ctx, limit=10, fill=False)
    got = ids(result, ctx)
    assert got[0] == "p2"
    assert result.entries[0].reason == "Étape suivante après « Python débutant »"
    assert "p3" not in got  # two levels above a beginner
    assert result.metadata == {"learner_level": "débutant", "level_source": "declared"}


def test_level_is_inferred_from_finished_courses() -> None:
    ctx = context(FINISHED_P1)
    result = recommend("progression", ctx, limit=10, fill=False)
    assert result.metadata["level_source"] == "inferred"
    intermediate = context(
        (HistoryEntry("p2", 2.0, "avez terminé", completed=True),), interests=("tcp",)
    )
    result = recommend("progression", intermediate, limit=10, fill=False)
    got = ids(result, intermediate)
    assert result.metadata["learner_level"] == "intermédiaire"
    assert got[0] == "p3"  # next step in the same topic
    assert not {"d1", "n1"} & set(got)  # easier courses are excluded by default
    reasons = {intermediate.items[e.index].id: e.reason for e in result.entries}
    # Same level (2 points) and a declared interest (+1): the strongest rule names it.
    assert reasons["n2"] == "À votre niveau (intermédiaire)"
    points = {intermediate.items[e.index].id: e.score for e in result.entries}
    assert points["n2"] == 3 and points["d2"] == 2
    easier = recommend(
        "progression", intermediate, limit=10, fill=False, parameters={"easier": "allow"}
    )
    assert {"d1", "n1"} <= set(ids(easier, intermediate))


# --- Hybrids --------------------------------------------------------------------------


def test_weighted_hybrid_skips_what_cannot_run() -> None:
    ctx = context(interests=("réseaux",))
    result = recommend("hybrid_weighted", ctx, limit=3, fill=False)
    assert result.fallback is None
    assert result.metadata["skipped"] == {
        "Collaboratif": "Aucun cours suivi : le filtrage collaboratif part de votre historique."
    }
    assert ids(result, ctx)[0] == "n1"  # content and rules agree on the beginner course
    alone = recommend(
        "hybrid_weighted",
        ctx,
        limit=1,
        fill=False,
        parameters={"w_content": 1, "w_collaborative": 0, "w_rules": 0, "w_popular": 0},
    )
    assert alone.entries[0].score == pytest.approx(1 / 61)  # first place, k = 60


def test_switching_hybrid_changes_branch_with_history() -> None:
    newcomer = recommend("hybrid_switching", context(FOLLOWS_P1, interests=("python",)), limit=2)
    assert newcomer.metadata["branch"] == "contenu"
    two = (HistoryEntry("p1", 1.0), HistoryEntry("n1", 1.0))
    ctx = context(two)
    known = recommend("hybrid_switching", ctx, limit=2, fill=False)
    assert known.metadata["branch"] == "collaboratif"
    # p2 shares 10 learners with p1; n2 only 3 with n1: stronger evidence wins.
    assert ids(known, ctx)[:2] == ["p2", "n2"]


def test_cascade_removes_what_the_rules_refuse() -> None:
    ctx = context(
        (HistoryEntry("p2", 1.0), HistoryEntry("d1", 1.0)), level="beginner", interests=("python",)
    )
    result = recommend("hybrid_cascade", ctx, limit=5, fill=False)
    got = ids(result, ctx)
    assert "p3" not in got  # proposed by stage 1, two levels above a beginner
    assert result.metadata["removed_by_rules"] >= 1
    assert all({"stage_one", "rules"} <= set(e.details) for e in result.entries)
