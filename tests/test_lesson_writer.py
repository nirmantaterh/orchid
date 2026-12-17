"""The lesson writer proposes rules from failures and keeps only a rule that repairs them."""
from __future__ import annotations

import pytest

from agents.lesson_writer import FailedAttempt, LessonWriter
from goal_interpreter.providers.base import BaseLLMProvider

BRACKETS = "Every answer must be wrapped in square brackets."
QUOTE_ONE = "Every answer must be [1]."
SHOUT = "Every answer must be in capital letters."
ATTEMPTS = [FailedAttempt(task=f"Say {n}.", answer=str(n), feedback=f"expected [{n}], got {n}") for n in (1, 2, 3)]


class RuleFollower(BaseLLMProvider):
    """Proposes scripted lessons, and follows whichever lesson it is asked to apply."""

    def __init__(self, *proposals: str) -> None:
        self.proposals = list(proposals)
        self.proposing: list[str] = []
        self.applying: list[str] = []

    def generate(self, system: str, user: str) -> str:
        if "FAILED ATTEMPT" in user:
            self.proposing.append(user)
            reply = self.proposals.pop(0)
            return reply if "\n" in reply or not reply.startswith("Every") else f"Thinking first.\nRULE: {reply}"
        self.applying.append(user)
        answer = next(a.answer for a in ATTEMPTS if a.task in user)
        if BRACKETS in user:
            return f"[{answer}]"
        return "[1]" if QUOTE_ONE in user else answer.upper()


def is_bracketed(task: str, answer: str) -> str | None:
    expected = f"[{task.removeprefix('Say ').rstrip('.')}]"
    return None if answer == expected else f"expected {expected}, got {answer}"


def test_keeps_the_lesson_that_repairs_the_most_failures():
    model = RuleFollower(QUOTE_ONE, BRACKETS, SHOUT)
    lesson = LessonWriter(model).write(ATTEMPTS, is_bracketed)
    assert lesson is not None
    assert (lesson.text, lesson.repaired, lesson.total) == (BRACKETS, 3, 3)


def test_each_proposal_reads_the_failures_in_a_different_order():
    model = RuleFollower(QUOTE_ONE, SHOUT, BRACKETS)
    LessonWriter(model).write(ATTEMPTS, is_bracketed)
    first_shown = [user.split("Say ")[1][0] for user in model.proposing]
    assert first_shown == ["1", "2", "3"]


def test_one_failure_is_worth_only_one_proposal_per_round():
    model = RuleFollower(SHOUT)
    LessonWriter(model, rounds=1).write(ATTEMPTS[:1], is_bracketed)
    assert len(model.proposing) == 1


def test_only_the_last_rule_line_of_a_proposal_is_the_lesson():
    model = RuleFollower(f"Attempt 1 must add brackets.\nRULE: {SHOUT}\n**RULE:** {BRACKETS}")
    lesson = LessonWriter(model).write(ATTEMPTS[:1], is_bracketed)
    assert lesson is not None and lesson.text == BRACKETS


def test_the_best_guess_is_kept_when_no_lesson_repairs_everything():
    model = RuleFollower(SHOUT, QUOTE_ONE)
    lesson = LessonWriter(model, rounds=2, candidates=1).write(ATTEMPTS, is_bracketed)
    assert lesson is not None and (lesson.text, lesson.repaired) == (QUOTE_ONE, 1)


def test_examples_are_the_newest_failures_the_lesson_repaired():
    lesson = LessonWriter(RuleFollower(BRACKETS), candidates=1).write(ATTEMPTS, is_bracketed)
    assert lesson is not None and lesson.examples == ("expected [3], got 3", "expected [2], got 2")


def test_failures_the_lesson_did_not_repair_are_no_examples():
    lesson = LessonWriter(RuleFollower(QUOTE_ONE), rounds=1, candidates=1).write(ATTEMPTS, is_bracketed)
    assert lesson is not None and lesson.examples == ("expected [1], got 1",)


def test_a_rule_that_repaired_nothing_is_dropped_and_the_failures_speak_for_themselves():
    lesson = LessonWriter(RuleFollower(SHOUT), rounds=1, candidates=1).write(ATTEMPTS, is_bracketed)
    assert lesson is not None and (lesson.text, lesson.repaired) == ("", 0)
    assert lesson.prompt == ("Every answer must follow the same pattern as these earlier checks: "
                             "expected [3], got 3 | expected [2], got 2 | expected [1], got 1")


def test_the_prompt_joins_the_rule_and_the_first_line_of_each_example():
    attempt = FailedAttempt("Say 1.", "1", "expected [1], got 1\na long trace")
    lesson = LessonWriter(RuleFollower(BRACKETS)).write([attempt], is_bracketed)
    assert lesson is not None
    assert lesson.prompt == f"{BRACKETS} Seen in earlier checks: expected [1], got 1"


def test_the_backtest_does_not_show_the_examples():
    model = RuleFollower(BRACKETS)
    LessonWriter(model, candidates=1).write(ATTEMPTS, is_bracketed)
    assert not any("Seen in earlier checks" in user for user in model.applying)


def test_the_next_round_is_told_which_lessons_fell_short():
    model = RuleFollower(QUOTE_ONE, BRACKETS)
    lesson = LessonWriter(model, rounds=2, candidates=1).write(ATTEMPTS, is_bracketed)
    assert lesson is not None and lesson.text == BRACKETS
    assert QUOTE_ONE not in model.proposing[0]
    assert f"{QUOTE_ONE} (repaired 1 of 3)" in model.proposing[1]


def test_stops_asking_once_a_lesson_repairs_everything():
    model = RuleFollower(BRACKETS, SHOUT)
    LessonWriter(model, rounds=2, candidates=1).write(ATTEMPTS, is_bracketed)
    assert len(model.proposing) == 1


def test_never_backtests_the_same_lesson_twice():
    model = RuleFollower(SHOUT, SHOUT, SHOUT, SHOUT)
    LessonWriter(model, rounds=2, candidates=2).write(ATTEMPTS, is_bracketed)
    assert len(model.applying) == len(ATTEMPTS)


def test_lessons_rejected_earlier_are_not_tried_again():
    model = RuleFollower(SHOUT, BRACKETS)
    lesson = LessonWriter(model, candidates=2).write(ATTEMPTS, is_bracketed, rejected=[SHOUT])
    assert lesson is not None and lesson.text == BRACKETS
    assert not any(SHOUT in user for user in model.applying)


def test_a_model_that_copies_the_lessons_it_is_shown_still_finds_the_new_rule():
    """Small check 3: told that the old rule fell short, the model wrote the old rule again."""
    class Copycat(RuleFollower):
        def generate(self, system: str, user: str) -> str:
            if "FAILED ATTEMPT" in user:
                return f"RULE: {SHOUT if SHOUT in user else BRACKETS}"
            return super().generate(system, user)

    lesson = LessonWriter(Copycat()).write(ATTEMPTS, is_bracketed, rejected=[SHOUT], current=SHOUT)
    assert lesson is not None and lesson.text == BRACKETS


def test_the_backtest_never_sees_the_expected_result():
    model = RuleFollower(BRACKETS)
    LessonWriter(model, candidates=1).write(ATTEMPTS, is_bracketed)
    assert model.applying and not any("expected" in user for user in model.applying)


def test_no_failures_means_no_lesson_and_no_model_call():
    model = RuleFollower()
    assert LessonWriter(model).write([], is_bracketed) is None
    assert model.proposing == []


@pytest.mark.parametrize("reply", ["", "NONE", "RULE: none.", "Every answer is different.\nI see no rule."])
def test_a_reply_without_a_rule_leaves_only_the_examples(reply: str):
    model = RuleFollower(reply)
    lesson = LessonWriter(model, rounds=1, candidates=1).write(ATTEMPTS, is_bracketed)
    assert lesson is not None and lesson.text == "" and len(lesson.examples) == 3
    assert model.applying == []


@pytest.mark.parametrize("options", [{"rounds": 0}, {"candidates": 0}])
def test_rejects_limits_below_one(options: dict[str, int]):
    with pytest.raises(ValueError, match="at least 1"):
        LessonWriter(RuleFollower(), **options)


def test_the_current_lesson_stays_when_it_still_repairs_everything():
    model = RuleFollower()
    lesson = LessonWriter(model).write(ATTEMPTS, is_bracketed, current=BRACKETS)
    assert lesson is not None and lesson.text == BRACKETS
    assert model.proposing == []


def test_the_current_lesson_is_replaced_only_by_a_better_one():
    better = LessonWriter(RuleFollower(BRACKETS), candidates=1).write(
        ATTEMPTS, is_bracketed, current=QUOTE_ONE)
    assert better is not None and better.text == BRACKETS
    no_better = LessonWriter(RuleFollower(SHOUT), rounds=1, candidates=1).write(
        ATTEMPTS[:1] * 2 + ATTEMPTS[1:2], is_bracketed, current=QUOTE_ONE)
    assert no_better is not None and no_better.text == QUOTE_ONE
