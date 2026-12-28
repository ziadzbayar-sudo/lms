"""Fictitious learners, for collaborative filtering and its evaluation.

Collaborative methods learn from what many learners did; a development
database has a handful. ``make simulate`` creates a reproducible population
whose behaviour has *structure* a recommender can discover, without
pretending to be real data:

* each learner has a level and one or two favourite topics, which become
  their declared interests;
* a course appeals to a learner according to its topic (favourite or not),
  its level compared with theirs, and a hidden "quality" drawn once per
  course, so that some courses become popular;
* learners follow paths: after enrolling in a topic's course at some level,
  the next level of that topic becomes three times more attractive;
* enrolments spread over the last 120 days; completion is likelier when the
  level fits; finished courses are sometimes bookmarked and rated.

Simulated accounts have addresses in the reserved ``.invalid`` domain and a
random, never revealed password: nobody can sign in with them. ``make
simulate-remove`` deletes them (cascading to their activity). The commands
refuse to run in production.

``generate`` is pure (catalogue and seed in, learners out), so the
evaluation of step 11 can use it without a database.
"""

from __future__ import annotations

import secrets
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password
from app.core.time import utcnow
from app.models.activity import CourseFavorite, LessonFeedback
from app.models.course import Course, CourseModule, CourseStatus, Enrollment, Lesson, LessonProgress
from app.models.user import LearnerLevel, User, UserRole

DOMAIN = "apprenants.invalid"
LEVELS = ("beginner", "intermediate", "advanced")
LEVEL_SHARES = (0.5, 0.35, 0.15)
HORIZON_DAYS = 120

FIRST_NAMES = (
    "Adam", "Amine", "Anaïs", "Camille", "Chloé", "Hugo", "Inès", "Jade", "Karim", "Léa",
    "Lina", "Louis", "Lucas", "Manon", "Mehdi", "Nora", "Omar", "Rayan", "Sara", "Yasmine",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class CatalogueCourse:
    id: uuid.UUID
    topic: str
    level: str
    lesson_ids: tuple[uuid.UUID, ...]


@dataclass
class SimulatedEnrolment:
    course_id: uuid.UUID
    enrolled_at: datetime
    completed_at: datetime | None
    favorite: bool
    #: (lesson id, useful) answers.
    feedback: list[tuple[uuid.UUID, bool]] = field(default_factory=list)


@dataclass
class SimulatedLearner:
    number: int
    display_name: str
    level: str
    interests: list[str]
    enrolments: list[SimulatedEnrolment]

    @property
    def email(self) -> str:
        return f"simulation.{self.number:04d}@{DOMAIN}"


def _level_fit(learner: int, course: int) -> float:
    """How attractive a course's level is: same 1, one above 0.5, two above 0.05."""
    gap = course - learner
    return {0: 1.0, 1: 0.5, 2: 0.05}.get(gap, 0.3)  # below: 0.3


def generate(
    catalogue: Sequence[CatalogueCourse], count: int, seed: int, now: datetime
) -> list[SimulatedLearner]:
    if not catalogue:
        return []
    rng = np.random.default_rng(seed)
    courses = sorted(catalogue, key=lambda course: str(course.id))
    topics = sorted({course.topic for course in courses})
    topic_sizes = np.array([sum(c.topic == t for c in courses) for t in topics], dtype=float)
    quality = rng.lognormal(mean=0.0, sigma=0.6, size=len(courses))
    level_of = np.array([LEVELS.index(c.level) if c.level in LEVELS else 0 for c in courses])

    learners = []
    for number in range(1, count + 1):
        level = int(rng.choice(3, p=LEVEL_SHARES))
        favourites = set(
            rng.choice(
                len(topics),
                size=min(len(topics), int(rng.integers(1, 3))),
                replace=False,
                p=topic_sizes / topic_sizes.sum(),
            ).tolist()
        )
        affinity = np.array([1.0 if topics.index(c.topic) in favourites else 0.08 for c in courses])
        appeal = quality * affinity * np.array([_level_fit(level, int(lv)) for lv in level_of])

        wanted = min(len(courses), 1 + int(rng.poisson(2.5)))
        chosen: list[int] = []
        weights = appeal.copy()
        for _ in range(wanted):
            weights[chosen] = 0.0
            if weights.sum() <= 0:
                break
            pick = int(rng.choice(len(courses), p=weights / weights.sum()))
            chosen.append(pick)
            # A path: the next level of the same topic becomes more attractive.
            for other, course in enumerate(courses):
                if course.topic == courses[pick].topic and level_of[other] == level_of[pick] + 1:
                    weights[other] *= 3.0

        moment = now - timedelta(days=float(rng.uniform(0, HORIZON_DAYS)))
        enrolments = []
        for pick in chosen:
            course = courses[pick]
            fit = _level_fit(level, int(level_of[pick]))
            completed_at = None
            if rng.random() < 0.55 * min(1.0, fit + 0.2):
                done = moment + timedelta(days=float(rng.uniform(3, 30)))
                completed_at = done if done < now else None
            favorite = rng.random() < (0.25 if completed_at else 0.08)
            feedback = []
            if completed_at and course.lesson_ids:
                for lesson in rng.choice(
                    len(course.lesson_ids), size=min(2, len(course.lesson_ids)), replace=False
                ):
                    useful = rng.random() < min(0.95, 0.55 + 0.25 * quality[pick])
                    feedback.append((course.lesson_ids[int(lesson)], bool(useful)))
            enrolments.append(
                SimulatedEnrolment(course.id, moment, completed_at, bool(favorite), feedback)
            )
            moment = min(now, moment + timedelta(days=float(rng.exponential(10))))

        name = f"{FIRST_NAMES[(number - 1) % len(FIRST_NAMES)]} S.{number:03d}"
        interests = [topics[t] for t in sorted(favourites)]
        learners.append(SimulatedLearner(number, name, LEVELS[level], interests, enrolments))
    return learners


# --- Database ----------------------------------------------------------------------------


async def load_catalogue(db: AsyncSession) -> list[CatalogueCourse]:
    rows = (
        await db.execute(
            select(Course.id, Course.topic, Course.level, Lesson.id)
            .join(CourseModule, CourseModule.course_id == Course.id)
            .join(Lesson, Lesson.module_id == CourseModule.id)
            .where(Course.status == CourseStatus.PUBLISHED)
            .order_by(Course.id, CourseModule.position, Lesson.position)
        )
    ).all()
    lessons: dict[uuid.UUID, list[uuid.UUID]] = {}
    meta: dict[uuid.UUID, tuple[str, str]] = {}
    for course_id, topic, level, lesson_id in rows:
        lessons.setdefault(course_id, []).append(lesson_id)
        meta[course_id] = (topic, level.value)
    return [
        CatalogueCourse(course_id, meta[course_id][0], meta[course_id][1], tuple(ids))
        for course_id, ids in lessons.items()
    ]


async def count_simulated(db: AsyncSession) -> int:
    return int(
        await db.scalar(
            select(func.count()).select_from(User).where(User.email.like(f"%@{DOMAIN}"))
        )
        or 0
    )


async def remove(db: AsyncSession) -> int:
    """Delete every simulated account; their activity goes with them (cascades)."""
    removed = await db.execute(
        delete(User).where(User.email.like(f"%@{DOMAIN}")).returning(User.id)
    )
    count = len(removed.all())
    await db.commit()
    return count


async def create(db: AsyncSession, count: int, seed: int) -> tuple[int, int]:
    """Replace the simulated population. Returns (learners, enrolments)."""
    await remove(db)
    now = utcnow()
    catalogue = await load_catalogue(db)
    learners = generate(catalogue, count, seed, now)
    lessons_of = {course.id: course.lesson_ids for course in catalogue}
    # One hash for all: the password is random and discarded, and hashing
    # 200 times with Argon2 would take a minute for nothing.
    password_hash = hash_password(secrets.token_urlsafe(32))
    enrolments = 0
    for learner in learners:
        user = User(
            email=learner.email,
            password_hash=password_hash,
            display_name=learner.display_name,
            role=UserRole.LEARNER,
            level=LearnerLevel(learner.level),
            interests=learner.interests,
        )
        db.add(user)
        await db.flush()
        for enrolment in learner.enrolments:
            enrolments += 1
            db.add(
                Enrollment(
                    user_id=user.id,
                    course_id=enrolment.course_id,
                    enrolled_at=enrolment.enrolled_at,
                    completed_at=enrolment.completed_at,
                )
            )
            if enrolment.completed_at:
                for lesson_id in lessons_of[enrolment.course_id]:
                    db.add(
                        LessonProgress(
                            user_id=user.id,
                            lesson_id=lesson_id,
                            completed_at=enrolment.completed_at,
                        )
                    )
            if enrolment.favorite:
                db.add(CourseFavorite(user_id=user.id, course_id=enrolment.course_id))
            for lesson_id, useful in enrolment.feedback:
                db.add(LessonFeedback(user_id=user.id, lesson_id=lesson_id, useful=useful))
    await db.commit()
    return len(learners), enrolments
