"""Write a lesson from failed attempts and keep the one that repairs the most of them.

A model that reads its own failures often writes a rule that fits one of them. So every
proposed lesson is backtested first: the model rewrites each failed answer with only that
lesson to go on, and the caller's own check decides whether the new answer passes.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from goal_interpreter.providers.base import BaseLLMProvider

MAX_LESSON_CHARS = 400
MAX_EXAMPLES = 2  # next to a rule
MAX_EXAMPLES_ALONE = 3
MAX_EXAMPLE_CHARS = 200

# (task, answer) -> None if the answer passes, else what was wrong with it.
Check = Callable[[str, str], str | None]

_PROPOSE = """Several answers failed a check for the same hidden reason. Find the one rule they all missed.

Each failed attempt shows a request and what the check reported. The value the answer gave is the
plain result. The expected value is the plain result after the hidden rule was applied to it.
First, for each attempt, write one short line that says how the expected value is built from the
plain result: which parts are fixed, which part is the plain result, and where any other part comes from.
Compare types too: '3' is text and 3 is a number.
Then write the one rule that is true for every attempt. Call the plain result "the result". Do not
mention what any single request is about, and do not copy a value that differs between attempts.
If lessons that fell short are listed, write a different rule.
End with one line, at most 30 words: RULE: Every ... must ..."""

_APPLY = """You correct an answer so that it follows a lesson from earlier work.
Apply the lesson exactly, change nothing else, and keep the answer's format.
Reply with the corrected answer and nothing else."""


def apply_lesson(provider: BaseLLMProvider, task: str, lesson: str, answer: str) -> str:
    """Rewrite an answer with a lesson. The backtest measures this call, so live answers use it too."""
    return provider.generate(
        _APPLY, f"Request: {task}\n\nLesson: {lesson}\n\nAnswer to correct:\n{answer}"
    ).strip()


@dataclass(frozen=True)
class FailedAttempt:
    task: str
    answer: str
    feedback: str


@dataclass(frozen=True)
class BacktestedLesson:
    text: str
    repaired: int
    total: int
    examples: tuple[str, ...] = ()

    @property
    def prompt(self) -> str:
        """The rule, plus what real checks expected: a rule alone is often right but vague."""
        if not self.examples:
            return self.text
        rule = self.text or "Every answer must follow the same pattern as these earlier checks:"
        return f"{rule}{' Seen in earlier checks:' if self.text else ''} {' | '.join(self.examples)}"


def _examples(attempts: Sequence[FailedAttempt], limit: int) -> tuple[str, ...]:
    """The first line of feedback of the newest attempts, newest first."""
    return tuple(a.feedback.strip().split("\n")[0][:MAX_EXAMPLE_CHARS] for a in [*attempts][::-1][:limit])


class LessonWriter:
    def __init__(self, provider: BaseLLMProvider, *, rounds: int = 3, candidates: int = 3) -> None:
        if rounds < 1 or candidates < 1:
            raise ValueError("rounds and candidates must be at least 1")
        self._provider = provider
        self._rounds = rounds
        self._candidates = candidates

    def write(
        self,
        attempts: Sequence[FailedAttempt],
        check: Check,
        rejected: Sequence[str] = (),
        current: str | None = None,
    ) -> BacktestedLesson | None:
        """Return the lesson that repairs the most attempts, or None if there are no attempts.

        The current lesson competes first, so only a better one replaces it. If no rule repairs
        anything, the lesson has no rule, only the failures: a wrong rule would contradict them.
        """
        if not attempts:
            return None
        fell_short = {text: text for text in rejected}
        best = BacktestedLesson("", 0, len(attempts), _examples(attempts, MAX_EXAMPLES_ALONE))
        for round_number in range(0 if current else 1, self._rounds + 1):
            proposals = self._propose(attempts, fell_short, round_number > 1) if round_number else [current or ""]
            for text in proposals:
                fixed = [a for a in attempts if check(a.task, self.apply(text, a)) is None]
                repaired = len(fixed)
                if repaired > best.repaired:
                    # An unrepaired failure may follow another rule, so it is no example of this one.
                    best = BacktestedLesson(text, repaired, len(attempts), _examples(fixed, MAX_EXAMPLES))
                if repaired == len(attempts):
                    return best
                fell_short[text] = f"{text} (repaired {repaired} of {len(attempts)})"
        return best

    def _propose(self, attempts: Sequence[FailedAttempt], fell_short: dict[str, str], show: bool) -> list[str]:
        """Ask once per starting attempt: a new reading order gives a new guess at temperature 0.

        A model tends to copy the lessons it is shown, so the first round does not show them.
        """
        found: dict[str, None] = {}
        for start in range(min(self._candidates, len(attempts))):
            parts = [
                f"=== FAILED ATTEMPT {number} ===\nRequest: {attempt.task}\nCheck: {attempt.feedback}"
                for number, attempt in enumerate([*attempts[start:], *attempts[:start]], 1)
            ]
            if show and fell_short:
                parts.append("=== LESSONS THAT FELL SHORT ===\n" + "\n".join(fell_short.values()))
            rules = re.findall(r"RULE:\W*(\w.*)", self._provider.generate(_PROPOSE, "\n\n".join(parts)))
            text = rules[-1].strip()[:MAX_LESSON_CHARS] if rules else ""
            if " must " in text and text not in fell_short:
                found[text] = None
        return list(found)

    def apply(self, lesson: str, attempt: FailedAttempt) -> str:
        """Rewrite one failed answer with the lesson. The check's feedback is withheld."""
        return apply_lesson(self._provider, attempt.task, lesson, attempt.answer)
