"""The learner simulator: structured, reproducible, removable, never in production."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app import cli, simulation
from app.models.course import Enrollment
from app.simulation import CatalogueCourse, generate
from tests.conftest import ClientFactory
from tests.helpers import build_course, make_instructor

NOW = datetime(2026, 12, 28, tzinfo=UTC)


def catalogue() -> list[CatalogueCourse]:
    def course(n: int, topic: str, level: str) -> CatalogueCourse:
        return CatalogueCourse(uuid.UUID(int=n), topic, level, (uuid.UUID(int=1000 + n),))

    return [
        course(1, "Programmation", "beginner"),
        course(2, "Programmation", "intermediate"),
        course(3, "Programmation", "advanced"),
        course(4, "Réseaux", "beginner"),
        course(5, "Réseaux", "intermediate"),
        course(6, "Données", "beginner"),
    ]


def test_generation_is_reproducible_and_consistent() -> None:
    first = generate(catalogue(), 300, seed=3, now=NOW)
    assert first == generate(catalogue(), 300, seed=3, now=NOW)
    assert first != generate(catalogue(), 300, seed=4, now=NOW)
    topics = {"Programmation", "Réseaux", "Données"}
    for learner in first:
        assert learner.email.endswith("@apprenants.invalid")
        assert set(learner.interests) <= topics and 1 <= len(learner.interests) <= 2
        followed = [e.course_id for e in learner.enrolments]
        assert followed and len(followed) == len(set(followed))
        for e in learner.enrolments:
            assert NOW - timedelta(days=simulation.HORIZON_DAYS) <= e.enrolled_at <= NOW
            assert e.completed_at is None or e.enrolled_at < e.completed_at < NOW
            assert not e.feedback or e.completed_at is not None


def test_learners_follow_their_topics_and_paths() -> None:
    learners = generate(catalogue(), 500, seed=1, now=NOW)
    topic_of = {c.id: c.topic for c in catalogue()}
    in_interests = sum(
        topic_of[e.course_id] in learner.interests
        for learner in learners
        for e in learner.enrolments
    )
    total = sum(len(learner.enrolments) for learner in learners)
    assert in_interests / total > 0.7  # topics drive choices
    # Paths: learners of the beginner Python course often take the next level.
    beginner, intermediate = uuid.UUID(int=1), uuid.UUID(int=2)
    took = [{e.course_id for e in learner.enrolments} for learner in learners]
    after = sum(intermediate in s for s in took if beginner in s) / sum(beginner in s for s in took)
    overall = sum(intermediate in s for s in took) / len(took)
    assert after > overall


@pytest.mark.anyio
async def test_create_and_remove(client_factory: ClientFactory, db_session: AsyncSession) -> None:
    async with client_factory() as author:
        await make_instructor(author, db_session)
        await build_course(author, "Les bases de Python")
        await build_course(author, "Réseaux", topic="Réseaux", tags=("réseau",))
    learners, enrolments = await simulation.create(db_session, 25, seed=5)
    assert learners == 25 and enrolments >= 25
    assert await simulation.count_simulated(db_session) == 25
    # Running again replaces the population instead of adding to it.
    await simulation.create(db_session, 10, seed=5)
    assert await simulation.count_simulated(db_session) == 10
    assert await simulation.remove(db_session) == 10
    left = await db_session.scalar(select(func.count()).select_from(Enrollment))
    assert left == 0  # their activity went with them


def test_refused_in_production(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(is_production=True))
    assert cli.main(["simulate-learners"]) == 1
    assert "development only" in capsys.readouterr().out
