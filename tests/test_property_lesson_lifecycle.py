"""Model-based test of the lesson lifecycle in ``KnowledgeStore``.

One Hypothesis state machine drives random sequences of runs and external
grades through the real SQLite store and compares every step with a small
reference model written from the documented policy: a lesson needs one
distinct supporting context to become a hypothesis, three to become
validated, and one or two distinct contradicting contexts to be retired or
refuted. Contexts are (task group, environment) pairs, so repeats of the same
context must never count twice.

It exercises begin_run, finalize_run, record_external_grade, list_evidence,
integrity_check, idempotent regrades, grade-record reuse with different
content, ineligible and unspecified runs, and untrusted graders in one test.
"""

import re
import sqlite3
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
)

from tracing.knowledge_store import KnowledgeStore
from tracing.tracer import Tracer

LESSON_TEXT = "Prefer concise notes for sqlite database tasks"
GRADER = "trusted-test-grader"
GROUPS = ["g0", "g1"]
ENVS = ["env-a", "env-b"]

# Every status transition the policy may ever produce, including staying put.
ALLOWED = {
    "observation": {"observation", "hypothesis", "retired", "refuted"},
    "hypothesis": {"hypothesis", "validated", "retired", "refuted"},
    "validated": {"validated", "retired", "refuted"},
    "retired": {"retired", "refuted"},
    "refuted": {"refuted"},
}


def expected_status(status: str, support: set, contra: set) -> str:
    """Reference policy, written independently of the store implementation."""
    if len(contra) >= 2:
        return "refuted"
    if len(contra) >= 1 and status != "refuted":
        return "retired"
    if status == "observation" and len(support) >= 1:
        return "hypothesis"
    if status == "hypothesis" and len(support) >= 3 and not contra:
        return "validated"
    return status


def _raises_exactly(exc: type[BaseException], message: str):
    return pytest.raises(exc, match=f"^{re.escape(message)}$")


class LessonLifecycleMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(
            Path(self._tmp.name) / "model.sqlite", trusted_graders={GRADER},
        )
        self.run_counter = 0
        self.grade_counter = 0
        self.runs: list[dict] = []  # linked, eligible, development runs
        self.grades: list[dict] = []
        self.lesson_id: str | None = None
        self.status = "observation"
        self.support: set = set()
        self.contra: set = set()
        self.history = ["observation"]

    def teardown(self) -> None:
        self._tmp.cleanup()

    # -- helpers ---------------------------------------------------------
    def _complete(self, group: str, env: str, *, eligible: bool, split: str,
                  observe: bool = True, identity: bool = True) -> str:
        self.run_counter += 1
        run_id = f"run-{self.run_counter}"
        ids = (dict(task_id=f"task-{group}-{env}", task_group_id=group,
                    environment_fingerprint=env) if identity else {})
        self.store.begin_run(run_id, split=split, max_seconds=60,
                             grade_eligible=eligible, **ids)
        tracer = Tracer(run_id=run_id)
        tracer.set_goal("not persisted as raw text")
        tracer.finish("succeeded", [])
        self.store.finalize_run(
            run_id, tracer.build(),
            {
                "goal_features": {"complexity": 3, "scope_tags": ["sqlite", "database"]},
                "plan_actions": {"iterations": []},
                "internal_outcome": "succeeded",
                "call_records": [], "call_count": 0, "total_latency_ms": 1.0,
            },
            [{"text": LESSON_TEXT, "kind": "lesson", "iteration": 0}] if observe else [],
        )
        if self.lesson_id is None and observe:
            con = sqlite3.connect(self.store.path)
            try:
                row = con.execute("SELECT lesson_id FROM lessons LIMIT 1").fetchone()
            finally:
                con.close()
            assert row is not None
            self.lesson_id = str(row[0])
        return run_id

    def _grade_call(self, run: dict, verdict: str, record_id: str,
                    grader: str = GRADER) -> str:
        return self.store.record_external_grade(
            lesson_id=self.lesson_id, run_id=run["run_id"], verdict=verdict,
            grader_id=grader, grader_version="1", source_record_id=record_id,
            task_id=f"task-{run['group']}-{run['env']}",
            task_group_id=run["group"], environment_fingerprint=run["env"],
        )

    def _external_rows(self) -> int:
        con = sqlite3.connect(self.store.path)
        try:
            return int(con.execute(
                "SELECT COUNT(*) FROM evidence "
                "WHERE lesson_id=? AND source_type='external_grade'",
                (self.lesson_id,),
            ).fetchone()[0])
        finally:
            con.close()

    # -- rules -----------------------------------------------------------
    @rule(group=st.sampled_from(GROUPS), env=st.sampled_from(ENVS))
    def complete_eligible_run(self, group, env):
        run_id = self._complete(group, env, eligible=True, split="development")
        self.runs.append({"run_id": run_id, "group": group, "env": env})

    @rule(group=st.sampled_from(GROUPS), env=st.sampled_from(ENVS))
    def complete_eligible_run_without_identity(self, group, env):
        """The first grade records the task identity; later grades must match it."""
        run_id = self._complete(group, env, eligible=True, split="development",
                                identity=False)
        self.runs.append({"run_id": run_id, "group": group, "env": env})

    @precondition(lambda self: bool(self.runs))
    @rule(data=st.data(), verdict=st.sampled_from(
        ["support"] * 4 + ["contradict", "inconclusive"]))
    def grade_new(self, data, verdict):
        run = data.draw(st.sampled_from(self.runs))
        self._grade_and_check(run, verdict)

    @precondition(lambda self: any((r["group"], r["env"]) not in self.support
                                   for r in self.runs))
    @rule(data=st.data())
    def grade_support_from_a_new_context(self, data):
        """Goal-directed: walk toward validated through distinct contexts."""
        fresh = [r for r in self.runs if (r["group"], r["env"]) not in self.support]
        self._grade_and_check(data.draw(st.sampled_from(fresh)), "support")

    @precondition(lambda self: any((r["group"], r["env"]) not in self.contra
                                   for r in self.runs))
    @rule(data=st.data())
    def grade_contradiction_from_a_new_context(self, data):
        """Goal-directed: reach retired and refuted through distinct contexts."""
        fresh = [r for r in self.runs if (r["group"], r["env"]) not in self.contra]
        self._grade_and_check(data.draw(st.sampled_from(fresh)), "contradict")

    def _grade_and_check(self, run, verdict):
        self.grade_counter += 1
        record_id = f"grade-{self.grade_counter}"
        before = self._external_rows()
        returned = self._grade_call(run, verdict, record_id)
        key = (run["group"], run["env"])
        if verdict == "support":
            self.support.add(key)
        elif verdict == "contradict":
            self.contra.add(key)
        self.status = expected_status(self.status, self.support, self.contra)
        assert returned == self.status
        assert self._external_rows() == before + 1
        recorded = {e["run_id"]: e for e in self.store.list_experiences()}[run["run_id"]]
        assert (recorded["task_id"], recorded["task_group_id"],
                recorded["environment_fingerprint"]) == (
            f"task-{run['group']}-{run['env']}", run["group"], run["env"])
        self.history.append(self.status)
        self.grades.append({"run": run, "verdict": verdict, "record_id": record_id,
                            "status_after": self.status})

    @precondition(lambda self: bool(self.grades))
    @rule(data=st.data())
    def regrade_is_idempotent(self, data):
        grade = data.draw(st.sampled_from(self.grades))
        before = self._external_rows()
        returned = self._grade_call(grade["run"], grade["verdict"], grade["record_id"])
        assert returned == self.status
        assert self._external_rows() == before

    @precondition(lambda self: bool(self.grades))
    @rule(data=st.data())
    def reusing_a_grade_id_with_other_content_is_rejected(self, data):
        grade = data.draw(st.sampled_from(self.grades))
        other = "contradict" if grade["verdict"] != "contradict" else "support"
        before = self._external_rows()
        with _raises_exactly(ValueError, "grade record id was reused with different content"):
            self._grade_call(grade["run"], other, grade["record_id"])
        assert self._external_rows() == before

    @precondition(lambda self: bool(self.runs))
    @rule(data=st.data())
    def untrusted_grader_is_rejected(self, data):
        run = data.draw(st.sampled_from(self.runs))
        before = self._external_rows()
        with _raises_exactly(PermissionError, "grader is not in the trusted grader allowlist"):
            self._grade_call(run, "support", "untrusted-record", grader="not-trusted")
        assert self._external_rows() == before

    @rule(group=st.sampled_from(GROUPS), env=st.sampled_from(ENVS))
    def ineligible_run_cannot_move_a_lesson(self, group, env):
        run_id = self._complete(group, env, eligible=False, split="development")
        if self.lesson_id is None:
            return
        before = self._external_rows()
        with _raises_exactly(ValueError, "run is not eligible for learning grades"):
            self._grade_call({"run_id": run_id, "group": group, "env": env},
                             "support", f"inel-{run_id}")
        assert self._external_rows() == before

    @rule(group=st.sampled_from(GROUPS), env=st.sampled_from(ENVS))
    def unspecified_split_run_cannot_move_a_lesson(self, group, env):
        run_id = self._complete(group, env, eligible=False, split="unspecified")
        if self.lesson_id is None:
            return
        before = self._external_rows()
        with _raises_exactly(ValueError, "only development runs may update lesson status"):
            self._grade_call({"run_id": run_id, "group": group, "env": env},
                             "support", f"unspec-{run_id}")
        assert self._external_rows() == before

    @precondition(lambda self: bool(self.grades))
    @rule(data=st.data())
    def grade_with_another_identity_is_rejected(self, data):
        run = dict(data.draw(st.sampled_from(self.grades))["run"], env="env-other")
        before = self._external_rows()
        with _raises_exactly(ValueError, "grade task/environment identity does not match run"):
            self._grade_call(run, "support", f"mismatch-{run['run_id']}")
        assert self._external_rows() == before

    @precondition(lambda self: self.lesson_id is not None)
    @rule()
    def unfinished_or_unknown_runs_cannot_be_graded(self):
        self.run_counter += 1
        unfinished = {"run_id": f"run-{self.run_counter}", "group": "g0", "env": "env-a"}
        self.store.begin_run(unfinished["run_id"], split="development", max_seconds=60,
                             task_id="task-g0-env-a", task_group_id="g0",
                             environment_fingerprint="env-a", grade_eligible=True)
        before = self._external_rows()
        for run in (unfinished, dict(unfinished, run_id="never-started")):
            with _raises_exactly(ValueError, "external grades require a completed recorded run"):
                self._grade_call(run, "support", f"early-{run['run_id']}")
        assert self._external_rows() == before

    @precondition(lambda self: bool(self.runs))
    @rule(data=st.data(), field=st.sampled_from([
        "run_id", "grader_version", "source_record_id", "task_id", "task_group_id",
        "environment_fingerprint"]), value=st.sampled_from(["", "   ", "\t\n", None, 7]))
    def malformed_grades_are_rejected(self, data, field, value):
        run = data.draw(st.sampled_from(self.runs))
        good = dict(
            lesson_id=self.lesson_id, run_id=run["run_id"], verdict="support",
            grader_id=GRADER, grader_version="1", source_record_id="malformed",
            task_id=f"task-{run['group']}-{run['env']}", task_group_id=run["group"],
            environment_fingerprint=run["env"])
        before = self._external_rows()
        with _raises_exactly(ValueError, "grade provenance fields must be non-empty strings"):
            self.store.record_external_grade(**{**good, field: value})
        with _raises_exactly(ValueError, "verdict must be support, contradict, or inconclusive"):
            self.store.record_external_grade(**{**good, "verdict": "maybe"})
        with pytest.raises(KeyError, match="^'unknown lesson lesson_missing'$"):
            self.store.record_external_grade(**{**good, "lesson_id": "lesson_missing"})
        assert self._external_rows() == before

    @rule()
    def holdout_runs_never_write(self):
        with pytest.raises(PermissionError):
            self.store.begin_run("holdout-run", split="holdout", max_seconds=5)

    # -- invariants ------------------------------------------------------
    @invariant()
    def store_matches_reference_model(self):
        if self.lesson_id is None:
            return
        lesson = self.store.get_lesson(self.lesson_id)
        assert lesson is not None
        assert lesson["status"] == self.status
        assert lesson["support_count"] == len(self.support)
        assert lesson["contradiction_count"] == len(self.contra)

    @invariant()
    def transitions_are_always_allowed(self):
        for before, after in zip(self.history, self.history[1:], strict=False):
            assert after in ALLOWED[before], (before, after)

    @invariant()
    def database_integrity_reports_only_ok(self):
        # integrity_check returns SQLite's own "ok" row when the file is healthy.
        assert self.store.integrity_check() == ["ok"]


LessonLifecycleMachine.TestCase.settings = settings(
    max_examples=25,
    stateful_step_count=18,
    deadline=None,
    suppress_health_check=list(HealthCheck),
)
TestLessonLifecycle = LessonLifecycleMachine.TestCase
