"""The learner uses a lesson as soon as it repairs past failures, and drops it when it does harm."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agents.lesson_learner import LessonLearner
from agents.lesson_writer import BacktestedLesson, FailedAttempt, LessonWriter
from goal_interpreter.providers.base import BaseLLMProvider
from tracing.knowledge_store import KnowledgeStore

RULE = "Every answer must be in brackets."
TOO_NARROW = "Every answer must be [a]."


def check(task: str, answer: str) -> str | None:
    """Tasks that start with '-' belong to an exception where the plain answer is right."""
    expected = task[1:] if task.startswith("-") else f"[{task}]"
    return None if answer == expected else f"expected {expected}, got {answer}"


class Solver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, task: str, lesson: str | None) -> str:
        self.calls.append((task, lesson))
        plain = task.removeprefix("-")
        return {RULE: f"[{plain}]", TOO_NARROW: "[a]"}.get(lesson or "", plain)


class Writer:
    """Returns scripted lessons and remembers the failures it was shown."""

    def __init__(self, *lessons: str | None) -> None:
        self.lessons = list(lessons)
        self.seen: list[tuple[list[str], str | None, list[str]]] = []

    def write(self, attempts: Sequence[FailedAttempt], check: object, rejected: Sequence[str] = (),
              current: str | None = None) -> BacktestedLesson | None:
        self.seen.append(([a.task for a in attempts], current, list(rejected)))
        text = self.lessons.pop(0)
        return BacktestedLesson(text, len(attempts), len(attempts)) if text else None


def learn(writer: Writer, tasks: list[str]) -> tuple[str | None, Solver]:
    solver = Solver()
    return LessonLearner(writer, solver, check).learn(tasks), solver


def test_a_backtested_lesson_is_used_on_the_very_next_task():
    lesson, solver = learn(Writer(RULE), ["a", "b", "c"])
    assert lesson == RULE
    assert solver.calls == [("a", None), ("b", RULE), ("c", RULE)]


def test_a_failure_under_a_lesson_adds_evidence_and_asks_for_a_better_one():
    writer = Writer(TOO_NARROW, RULE)
    lesson, _ = learn(writer, ["a", "b", "c"])
    assert lesson == RULE
    assert writer.seen[1] == (["a", "b"], TOO_NARROW, [])


def test_evidence_is_the_answer_given_without_the_lesson():
    captured: list[FailedAttempt] = []

    class Recorder(Writer):
        def write(self, attempts, check, rejected=(), current=None):
            captured[:] = attempts
            return super().write(attempts, check, rejected, current)

    learn(Recorder(TOO_NARROW, RULE), ["a", "b"])
    assert captured[1] == FailedAttempt("b", "b", "expected [b], got b")


def test_the_solver_sees_the_examples_and_the_writer_gets_the_bare_rule():
    class WithExample(Writer):
        def write(self, attempts, check, rejected=(), current=None):
            super().write(attempts, check, rejected, current)
            return BacktestedLesson(TOO_NARROW, 1, 1, ("expected [a], got a",))

    writer = WithExample(None, None)
    lesson, solver = learn(writer, ["a", "b"])
    assert lesson == solver.calls[1][1] == f"{TOO_NARROW} Seen in earlier checks: expected [a], got a"
    assert writer.seen[1][1] == TOO_NARROW


def test_a_lesson_that_breaks_a_right_answer_is_dropped_and_remembered():
    writer = Writer(RULE, None)
    lesson, _ = learn(writer, ["a", "-b", "c"])
    assert lesson is None
    assert writer.seen[1] == (["a", "c"], None, [RULE])


def test_no_failures_means_no_lesson():
    writer = Writer()
    assert learn(writer, ["-a", "-b"])[0] is None
    assert writer.seen == []


def test_keeps_collecting_failures_until_a_lesson_passes_its_backtest():
    writer = Writer(None, None, RULE)
    lesson, solver = learn(writer, ["a", "b", "c", "d"])
    assert lesson == RULE
    assert writer.seen[-1][0] == ["a", "b", "c"] and solver.calls[-1] == ("d", RULE)


def test_only_recent_failures_count_so_a_changed_rule_can_be_learned():
    writer = Writer(None, None, None, None, RULE)
    lesson, _ = learn(writer, ["a", "b", "c", "d", "e"])
    assert lesson == RULE
    assert [seen for seen, _, _ in writer.seen][2:] == [["a", "b", "c"], ["b", "c", "d"], ["c", "d", "e"]]


def test_relearns_a_rule_that_changes_halfway():
    """End to end with the real writer: brackets for three tasks, then capitals."""
    changed = {"d", "e", "f"}

    def moving_check(task: str, answer: str) -> str | None:
        expected = task.upper() if task in changed else f"[{task}]"
        return None if answer == expected else f"expected {expected}, got {answer}"

    capitals = "Every answer must be in capital letters."

    class Model(BaseLLMProvider):
        def generate(self, system: str, user: str) -> str:
            if "FAILED ATTEMPT" in user:
                newest = capitals if user.count("expected [") < user.count("expected ") / 2 else RULE
                return f"RULE: {newest}"
            answer = user.rsplit("\n", 1)[1]
            return answer.upper() if capitals in user else f"[{answer}]"

    def solve(task: str, lesson: str | None) -> str:
        if lesson and capitals in lesson:
            return task.upper()
        return f"[{task}]" if lesson and RULE in lesson else task

    def learned(tasks: str) -> str:
        return LessonLearner(LessonWriter(Model()), solve, moving_check).learn(tasks) or ""

    assert learned("abc").startswith(RULE)
    assert learned("abcdef").startswith(capitals) and "expected [" not in learned("abcdef")


def shown(store: KnowledgeStore, request: str) -> list[str]:
    return [lesson.text for lesson in store.retrieve(
        goal_text=request, subgoals=[], run_id="r", agent_name="executor", split="unspecified")]


def test_a_saved_lesson_is_shown_only_in_its_own_scope(tmp_path: Path):
    store = KnowledgeStore(tmp_path / "memory.sqlite")
    store.save_backtested_lesson(scope="condor", text=RULE)
    assert shown(store, "Write cube for project condor") == [RULE]
    assert shown(store, "Write cube for project heron") == []


def test_saving_a_better_lesson_retires_the_old_one(tmp_path: Path):
    store = KnowledgeStore(tmp_path / "memory.sqlite")
    old = store.save_backtested_lesson(scope="condor", text=TOO_NARROW)
    store.save_backtested_lesson(scope="heron", text=TOO_NARROW)
    store.save_backtested_lesson(scope="condor", text=RULE)
    assert shown(store, "project condor") == [RULE] and shown(store, "project heron") == [TOO_NARROW]
    assert old is not None and store.get_lesson(old)["status"] == "retired"


def test_a_dropped_lesson_is_forgotten_and_can_come_back(tmp_path: Path):
    store = KnowledgeStore(tmp_path / "memory.sqlite")
    first = store.save_backtested_lesson(scope="condor", text=RULE)
    assert store.save_backtested_lesson(scope="condor", text=None) is None
    assert shown(store, "project condor") == []
    assert store.save_backtested_lesson(scope="condor", text=RULE) == first
    assert shown(store, "project condor") == [RULE]


@pytest.mark.parametrize("scope, text", [("", RULE), ("condor", "  ")])
def test_rejects_an_empty_scope_or_lesson(tmp_path: Path, scope: str, text: str):
    with pytest.raises(ValueError):
        KnowledgeStore(tmp_path / "memory.sqlite").save_backtested_lesson(scope=scope, text=text)


def test_examples_without_a_rule_are_never_passed_on_as_a_current_or_rejected_rule():
    class ExamplesOnly(Writer):
        def write(self, attempts, check, rejected=(), current=None):
            super().write(attempts, check, rejected, current)
            return BacktestedLesson("", 0, len(attempts), ("expected [a], got a",))

    writer = ExamplesOnly(None, None, None)
    learn(writer, ["a", "b", "-c", "d"])
    assert [(current, rejected) for _, current, rejected in writer.seen] == [(None, [])] * 3
