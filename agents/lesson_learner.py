"""Learn one lesson from a stream of checked tasks, and use it from the next task on.

A lesson does not wait for wins on new tasks. The one that repairs the most past failures is
used at once, it is replaced when a better one is found, and it is dropped when it breaks an
answer that was right without it.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

from agents.lesson_writer import BacktestedLesson, Check, FailedAttempt, LessonWriter

RECENT_FAILURES = 3  # older ones may come from a rule that has changed since


class LessonLearner:
    def __init__(
        self, writer: LessonWriter, solve: Callable[[str, str | None], str], check: Check
    ) -> None:
        self._writer = writer
        self._solve = solve  # (task, lesson or None) -> answer
        self._check = check

    def learn(self, tasks: Iterable[str]) -> str | None:
        lesson: BacktestedLesson | None = None
        failures: list[FailedAttempt] = []
        harmful: list[str] = []
        for task in tasks:
            if lesson and self._check(task, self._solve(task, lesson.prompt)) is None:
                continue
            answer = self._solve(task, None)
            feedback = self._check(task, answer)
            if feedback is None:
                if lesson and lesson.text:
                    harmful.append(lesson.text)
                lesson = None
                continue
            failures = [*failures, FailedAttempt(task, answer, feedback)][-RECENT_FAILURES:]
            lesson = self._writer.write(
                failures, self._check, rejected=harmful, current=lesson.text or None if lesson else None)
        return lesson.prompt if lesson else None
