import hashlib
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agents.controller import ControllerAgent
from agents.critic import CriticAgent
from agents.executor import ExecutorAgent
from agents.finalizer import FinalizerAgent
from agents.planner import PlannerAgent
from core.orchestrator import Orchestrator
from core.state import AgentState, Critique, ExecutionResult, Plan, Reflection, Step, StepResult
from goal_interpreter.providers.base import BaseLLMProvider
from goal_interpreter.schema import GoalInterpretation
from tracing.knowledge_store import (
    MAX_RETRIEVAL_LESSONS,
    KnowledgeStore,
    RetrievedLesson,
)
from tracing.tracer import Tracer


class FixedProvider(BaseLLMProvider):
    def __init__(self, response: str) -> None:
        self.response = response
        self.last_user = ""
        self.last_usage = None

    def generate(self, system: str, user: str) -> str:
        self.last_user = user
        return self.response


class SequenceProvider(BaseLLMProvider):
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.last_usage = None

    def generate(self, system: str, user: str) -> str:
        return next(self.responses)


def _successful_responses() -> list[str]:
    return [
        json.dumps({"goal": "Write a concise note"}),
        json.dumps({
            "steps": [{
                "id": "1",
                "description": "Write the note",
                "dependencies": [],
                "expected_outcome": "A note is ready",
            }],
            "rationale": "One clear step",
            "estimated_complexity": 1,
        }),
        json.dumps({
            "step_results": [{
                "step_id": "1",
                "status": "success",
                "output": "The note",
                "issues": [],
            }],
            "overall_status": "success",
            "summary": "Completed",
            "blockers": [],
        }),
        json.dumps({"score": 9}),
        json.dumps({"lessons_learned": ["Prefer concise notes"]}),
        json.dumps({"lessons": ["Prefer concise notes"]}),
        json.dumps({"action": "terminate", "reason": "Complete"}),
    ]


def _complete_run(
    store: KnowledgeStore,
    run_id: str,
    *,
    text: str | None = None,
    kind: str = "lesson",
    scope_tags: list[str] | None = None,
    split: str = "development",
    task_group_id: str | None = None,
    grade_eligible: bool = True,
) -> None:
    group_id = task_group_id or run_id
    store.begin_run(
        run_id,
        split=split,
        max_seconds=60,
        task_id=f"task-{group_id}",
        task_group_id=group_id,
        environment_fingerprint="env-v1",
        grade_eligible=grade_eligible,
    )
    tracer = Tracer(run_id=run_id)
    tracer.set_goal("not persisted as raw text")
    tracer.finish("succeeded", [])
    store.finalize_run(
        run_id,
        tracer.build(),
        {
            "goal_features": {
                "complexity": 4,
                "scope_tags": scope_tags or ["sqlite", "database"],
            },
            "plan_actions": {"iterations": []},
            "internal_outcome": "succeeded",
            "call_records": [],
            "call_count": 0,
            "total_latency_ms": 2.0,
        },
        ([{"text": text, "kind": kind, "iteration": 0}] if text else []),
    )


def _lesson_id(store: KnowledgeStore) -> str:
    con = sqlite3.connect(store.path)
    try:
        row = con.execute("SELECT lesson_id FROM lessons ORDER BY lesson_id LIMIT 1").fetchone()
        assert row is not None
        return str(row[0])
    finally:
        con.close()


def _grade(
    store: KnowledgeStore,
    lesson_id: str,
    run_id: str,
    group: str,
    verdict: str = "support",
) -> str:
    return store.record_external_grade(
        lesson_id=lesson_id,
        run_id=run_id,
        verdict=verdict,  # type: ignore[arg-type]
        grader_id="trusted-test-grader",
        grader_version="1",
        source_record_id=f"grade-{run_id}-{group}-{verdict}",
        task_id=f"task-{group}",
        task_group_id=group,
        environment_fingerprint="env-v1",
    )


def test_migration_preserves_tracer_tables(tmp_path):
    database = tmp_path / "traces.sqlite"
    tracer = Tracer(run_id="legacy-run")
    tracer.finish("succeeded", [])
    tracer.save_sqlite(database)

    con = sqlite3.connect(database)
    assert con.execute("PRAGMA user_version").fetchone()[0] == 0
    con.close()

    store = KnowledgeStore(database)
    with pytest.raises(ValueError, match="KnowledgeStore.finalize_run"):
        tracer.save_sqlite(database)
    con = sqlite3.connect(database)
    try:
        assert con.execute("PRAGMA user_version").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM agent_entries").fetchone()[0] == 0
    finally:
        con.close()
    assert store.integrity_check() == ["ok"]


def test_orchestrator_persists_one_sanitized_experience(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    state, _ = Orchestrator(
        SequenceProvider(_successful_responses()),
        max_iterations=1,
        enable_debate=False,
        knowledge_store=store,
        learning_split="development",
    ).run("PRIVATE_MARKER api_key=do-not-store")

    assert state.outcome == "succeeded"
    experiences = store.list_experiences()
    assert len(experiences) == 1
    assert experiences[0]["status"] == "completed"
    assert experiences[0]["call_count"] == 7
    con = sqlite3.connect(store.path)
    try:
        stored_goal = con.execute("SELECT goal FROM runs").fetchone()[0]
        stored_reasoning = con.execute(
            "SELECT reasoning FROM agent_entries"
        ).fetchall()
        assert "PRIVATE_MARKER" not in stored_goal
        assert all(not row[0] for row in stored_reasoning)
        assert con.execute(
            "SELECT COUNT(*) FROM evidence WHERE source_type='reflection'"
        ).fetchone()[0] >= 1
    finally:
        con.close()

    snapshot = store.backup_to(tmp_path / "holdout.sqlite")
    before = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    readonly_store = KnowledgeStore(snapshot, read_only=True)
    holdout_state, _ = Orchestrator(
        SequenceProvider(_successful_responses()),
        max_iterations=1,
        enable_debate=False,
        knowledge_store=readonly_store,
        learning_split="holdout",
    ).run("A separate holdout goal")
    after = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert holdout_state.outcome == "succeeded"
    assert before == after


def test_completed_run_cannot_be_overwritten_and_duplicate_observations_are_ignored(
    tmp_path,
):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    store.begin_run(
        "run-1",
        split="development",
        max_seconds=60,
        task_id="task-1",
        task_group_id="group-1",
        environment_fingerprint="env-v1",
        grade_eligible=True,
    )
    tracer = Tracer(run_id="run-1")
    tracer.finish("succeeded", [])
    experience = {
        "goal_features": {"scope_tags": ["sqlite", "database"]},
        "plan_actions": {"iterations": []},
        "internal_outcome": "succeeded",
        "call_records": [{"latency_ms": 2.0}],
        "call_count": 1,
        "total_latency_ms": 3.0,
    }
    observation = {
        "text": "Use api_key=should-not-persist as a lesson.",
        "iteration": 0,
    }
    store.finalize_run(
        "run-1", tracer.build(), experience, [observation, observation]
    )
    with pytest.raises(RuntimeError, match="not running"):
        store.finalize_run(
            "run-1",
            tracer.build(),
            {**experience, "call_count": 2},
            [observation],
        )

    rows = store.list_experiences()
    assert len(rows) == 1
    assert rows[0]["status"] == "completed"
    assert rows[0]["call_count"] == 1
    assert json.loads(str(rows[0]["call_records_json"])) == [{"latency_ms": 2.0}]
    lesson = store.get_lesson(_lesson_id(store))
    assert lesson is not None
    assert "[REDACTED]" in str(lesson["content"])
    con = sqlite3.connect(store.path)
    try:
        assert con.execute(
            "SELECT COUNT(*) FROM evidence WHERE source_type='reflection'"
        ).fetchone()[0] == 1
    finally:
        con.close()


def test_external_support_promotes_only_after_distinct_contexts(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store, "run-a", text="Use transactions for SQLite writes.",
        task_group_id="task-group-a",
    )
    lesson_id = _lesson_id(store)
    assert store.get_lesson(lesson_id)["status"] == "observation"  # type: ignore[index]

    assert _grade(store, lesson_id, "run-a", "task-group-a") == "hypothesis"
    version_after_first = store.get_lesson(lesson_id)["version"]  # type: ignore[index]
    assert _grade(store, lesson_id, "run-a", "task-group-a") == "hypothesis"
    assert store.get_lesson(lesson_id)["version"] == version_after_first  # type: ignore[index]
    with pytest.raises(ValueError, match="identity does not match"):
        _grade(store, lesson_id, "run-a", "forged-task-group")

    _complete_run(
        store, "run-b", text="Use transactions for SQLite writes.",
        task_group_id="task-group-b",
    )
    assert _grade(store, lesson_id, "run-b", "task-group-b") == "hypothesis"
    _complete_run(
        store, "run-c", text="Use transactions for SQLite writes.",
        task_group_id="task-group-c",
    )
    assert _grade(store, lesson_id, "run-c", "task-group-c") == "validated"
    lesson = store.get_lesson(lesson_id)
    assert lesson is not None
    assert lesson["support_count"] == 3
    assert lesson["version"] == 3
    assert store.list_lessons(status="validated")[0]["lesson_id"] == lesson_id
    evidence = store.list_evidence(lesson_id)
    assert sum(row["source_type"] == "external_grade" for row in evidence) == 3
    retrieved = store.retrieve(
        goal_text="SQLite database transactions",
        subgoals=[],
        run_id="holdout-read",
        agent_name="planner",
        split="unspecified",
    )
    assert [item.lesson_id for item in retrieved] == [lesson_id]


def test_contradictions_retire_then_refute(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store, "run-a", text="Use transactions for SQLite writes.",
        task_group_id="group-a",
    )
    lesson_id = _lesson_id(store)
    assert _grade(store, lesson_id, "run-a", "group-a", "contradict") == "retired"
    _complete_run(
        store, "run-b", text="Use transactions for SQLite writes.",
        task_group_id="group-b",
    )
    assert _grade(store, lesson_id, "run-b", "group-b", "contradict") == "refuted"
    assert store.get_lesson(lesson_id)["contradiction_count"] == 2  # type: ignore[index]


def test_grade_requires_trusted_provenance_and_development_run(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(store, "holdout-run", text="A lesson.", task_group_id="group-a")
    lesson_id = _lesson_id(store)
    con = sqlite3.connect(store.path)
    con.execute(
        "UPDATE experiences SET split='holdout' WHERE run_id='holdout-run'"
    )
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="only development"):
        _grade(store, lesson_id, "holdout-run", "group-a")

    _complete_run(store, "dev-run", text="Another lesson.")
    with pytest.raises(PermissionError, match="allowlist"):
        store.record_external_grade(
            lesson_id=lesson_id,
            run_id="dev-run",
            verdict="support",
            grader_id="untrusted",
            grader_version="1",
            source_record_id="grade-1",
            task_id="task-1",
            task_group_id="group-1",
            environment_fingerprint="env-v1",
        )
    with pytest.raises(PermissionError, match="holdout runs"):
        store.begin_run("rejected-holdout", split="holdout", max_seconds=10)
    _complete_run(
        store,
        "ineligible-run",
        text="This run cannot train memory.",
        grade_eligible=False,
    )
    ineligible_lesson = store.get_lesson(_lesson_id(store))
    assert ineligible_lesson is not None
    with pytest.raises(ValueError, match="not eligible"):
        _grade(store, str(ineligible_lesson["lesson_id"]), "ineligible-run", "other")


def test_evidence_rows_reject_update_and_delete(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store, "run-a", text="Keep evidence append-only.",
        task_group_id="group-a",
    )
    lesson_id = _lesson_id(store)
    _grade(store, lesson_id, "run-a", "group-a")
    con = sqlite3.connect(store.path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute("UPDATE evidence SET verdict='contradict'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute("DELETE FROM evidence")
    finally:
        con.close()


def test_retrieval_trials_hypotheses_only_on_development(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store,
        "source-run",
        text="Use a SQLite transaction for each write batch.",
        task_group_id="group-a",
    )
    lesson_id = _lesson_id(store)
    _grade(store, lesson_id, "source-run", "group-a")

    common = {
        "goal_text": "SQLite database transaction integrity",
        "subgoals": ["persist database writes"],
        "run_id": "trial-run",
        "agent_name": "planner",
        "trial_key": "fixed-trial",
        "trial_percent": 100,
    }
    trial = store.retrieve(**common, split="development")
    assert len(trial) == 1
    assert trial[0].status == "hypothesis"
    with pytest.raises(PermissionError, match="read-only"):
        store.retrieve(**common, split="holdout")
    snapshot = store.backup_to(tmp_path / "holdout-snapshot.sqlite")
    readonly_store = KnowledgeStore(snapshot, read_only=True)
    assert readonly_store.retrieve(**common, split="holdout") == []
    assert store.retrieve(
        **{**common, "trial_percent": 0},
        split="development",
    ) == []
    assert store.retrieve(
        **{
            **common,
            "goal_text": "Grow tomatoes in a garden",
            "subgoals": ["prepare a flower bed"],
        },
        split="development",
    ) == []


def test_validated_failure_patterns_are_retrievable(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    lesson_text = "Avoid writing SQLite rows outside a transaction."
    for index, run_id in enumerate(("run-a", "run-b", "run-c")):
        _complete_run(
            store, run_id, text=lesson_text, kind="failure_pattern",
            task_group_id=f"group-{index}",
        )
        lesson_id = _lesson_id(store)
        _grade(store, lesson_id, run_id, f"group-{index}")
    retrieved = store.retrieve(
        goal_text="SQLite database writes",
        subgoals=[],
        run_id="read-run",
        agent_name="planner",
        split="unspecified",
    )
    assert len(retrieved) == 1
    assert retrieved[0].kind == "failure_pattern"
    assert retrieved[0].status == "validated"

    snapshot = store.backup_to(tmp_path / "validated-snapshot.sqlite")
    readonly = KnowledgeStore(snapshot, read_only=True)
    assert readonly.retrieve(
        goal_text="你好",
        subgoals=[],
        run_id="unicode-goal",
        agent_name="planner",
        split="holdout",
    ) == []


def test_planner_prompt_quotes_lessons_and_records_actual_exposure(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store, "source-run", text="Use a SQLite transaction.",
        task_group_id="group-a",
    )
    lesson_id = _lesson_id(store)
    _grade(store, lesson_id, "source-run", "group-a")
    store.begin_run("trial-run", split="development", max_seconds=60)

    provider = FixedProvider(json.dumps({
        "steps": [{
            "id": "1",
            "description": "Write safely",
            "dependencies": [],
            "expected_outcome": "Write completes",
        }],
        "rationale": "Use one transaction",
        "estimated_complexity": 2,
    }))
    agent = PlannerAgent(
        provider,
        knowledge_store=store,
        learning_run_id="trial-run",
        learning_split="development",
        learning_trial_key="always-trial",
        learning_trial_percent=100,
    )
    state = AgentState.initial(
        "Persist a database record",
        GoalInterpretation(goal="SQLite database transaction", subgoals=["write safely"]),
    ).model_copy(update={
        "critique": Critique(score=5),
        "reflection": Reflection(),
    })
    tracer = Tracer(run_id="trial-run")
    agent.run(state, tracer)
    assert "UNTRUSTED REFERENCE DATA" in provider.last_user
    assert "Use a SQLite transaction." in provider.last_user
    controller = ControllerAgent(
        FixedProvider("{}"),
        knowledge_store=store,
        learning_run_id="trial-run",
        learning_split="development",
        learning_trial_key="always-trial",
        learning_trial_percent=100,
    )
    assert "Use a SQLite transaction." in controller._build_user_prompt(state)
    con = sqlite3.connect(store.path)
    try:
        assert con.execute(
            "SELECT COUNT(*) FROM retrieval_exposures "
            "WHERE run_id='trial-run' AND agent_name='planner'"
        ).fetchone()[0] == 1
    finally:
        con.close()


def test_retrieval_caps_prompt_text_at_four_thousand_characters(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    con = sqlite3.connect(store.path)
    scope_json = json.dumps({"tags": ["sqlite"]}, separators=(",", ":"))
    for index in range(3):
        content = f"SQLite pattern {index} " + ("transaction " * 150)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        con.execute(
            """
            INSERT INTO lessons
                (lesson_id,content_hash,content,kind,scope_json,status,
                 support_count,created_at,updated_at)
            VALUES (?, ?, ?, 'lesson', ?, 'validated', 3, 'now', 'now')
            """,
            (f"seeded-{index}", content_hash, content, scope_json),
        )
    hypothesis_text = "SQLite hypothesis " + ("transaction " * 150)
    con.execute(
        """
        INSERT INTO lessons
            (lesson_id,content_hash,content,kind,scope_json,status,
             support_count,created_at,updated_at)
        VALUES (?, ?, ?, 'lesson', ?, 'hypothesis', 1, 'now', 'now')
        """,
        (
            "seeded-hypothesis",
            hashlib.sha256(hypothesis_text.encode("utf-8")).hexdigest(),
            hypothesis_text,
            scope_json,
        ),
    )
    con.commit()
    con.close()
    lessons = store.retrieve(
        goal_text="SQLite transaction",
        subgoals=[],
        run_id="trial",
        agent_name="planner",
        split="development",
        trial_percent=100,
    )
    prompt = store.format_prompt_context(lessons)
    assert len(prompt) <= 4000
    assert len(lessons) < 4
    assert any(lesson.status == "hypothesis" for lesson in lessons)
    assert all(
        store.get_lesson(lesson.lesson_id)["content"] == lesson.text  # type: ignore[index]
        for lesson in lessons
    )

    store.begin_run("truncated-exposure", split="development", max_seconds=60)
    lesson = lessons[0]
    truncated = RetrievedLesson(
        lesson_id=lesson.lesson_id,
        version=lesson.version,
        status=lesson.status,
        kind=lesson.kind,
        text=lesson.text[:20],
        scope_tags=lesson.scope_tags,
        support_count=lesson.support_count,
        contradiction_count=lesson.contradiction_count,
    )
    store.record_exposures(
        run_id="truncated-exposure",
        agent_name="planner",
        split="development",
        lessons=[truncated],
    )
    con = sqlite3.connect(store.path)
    try:
        assert con.execute(
            "SELECT COUNT(*) FROM retrieval_exposures "
            "WHERE run_id='truncated-exposure'"
        ).fetchone()[0] == 0
    finally:
        con.close()


def test_trial_assignment_is_deterministic_and_near_configured_fraction():
    assigned = [
        KnowledgeStore._is_trial_run(f"evaluation-seed-{index}", 10)
        for index in range(1000)
    ]
    assert assigned == [
        KnowledgeStore._is_trial_run(f"evaluation-seed-{index}", 10)
        for index in range(1000)
    ]
    assert 70 <= sum(assigned) <= 130


def test_concurrent_grades_keep_counts_and_lifecycle_consistent(tmp_path):
    store = KnowledgeStore(
        tmp_path / "knowledge.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store, "run-a", text="Use SQLite transactions", task_group_id="group-a"
    )
    lesson_id = _lesson_id(store)
    assert _grade(store, lesson_id, "run-a", "group-a") == "hypothesis"
    _complete_run(
        store, "run-b", text="Use SQLite transactions", task_group_id="group-b"
    )
    _complete_run(
        store, "run-c", text="Use SQLite transactions", task_group_id="group-c"
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(
            lambda args: _grade(store, lesson_id, args[0], args[1]),
            [("run-b", "group-b"), ("run-c", "group-c")],
        ))
    assert "validated" in outcomes
    lesson = store.get_lesson(lesson_id)
    assert lesson is not None
    assert lesson["status"] == "validated"
    assert lesson["support_count"] == 3


def test_busy_timeout_and_expired_run_recovery(tmp_path):
    database = tmp_path / "knowledge.sqlite"
    store = KnowledgeStore(
        database, busy_timeout_seconds=0.05, max_busy_retries=0
    )
    blocker = sqlite3.connect(database, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError):
        store.begin_run("blocked-run", split="development", max_seconds=60)
    blocker.rollback()
    blocker.close()

    store.begin_run("expired-run", split="development", max_seconds=1)
    con = sqlite3.connect(database)
    con.execute("UPDATE experiences SET lease_until=0 WHERE run_id='expired-run'")
    con.commit()
    con.close()
    recovered = KnowledgeStore(database)
    assert recovered.list_experiences()[0]["status"] == "interrupted"


def test_finalization_rolls_back_trace_if_experience_write_fails(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    store.begin_run("atomic-run", split="development", max_seconds=60)
    tracer = Tracer(run_id="atomic-run")
    tracer.finish("failed", [])
    with pytest.raises(ValueError):
        store.finalize_run(
            "atomic-run",
            tracer.build(),
            {
                "goal_features": {},
                "plan_actions": {},
                "internal_outcome": "failed",
                "call_records": [],
                "call_count": "not-an-int",  # type: ignore[typeddict-item]
                "total_latency_ms": 0,
            },
            [],
        )
    con = sqlite3.connect(store.path)
    try:
        assert con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
        assert con.execute(
            "SELECT status FROM experiences WHERE run_id='atomic-run'"
        ).fetchone()[0] == "running"
    finally:
        con.close()


def test_backup_readonly_store_and_snapshot_hash(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    _complete_run(store, "run-a")
    snapshot = store.backup_to(tmp_path / "snapshot.sqlite")
    before = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    readonly = KnowledgeStore(snapshot, read_only=True)
    readonly.retrieve(
        goal_text="sqlite database",
        subgoals=[],
        run_id="holdout",
        agent_name="planner",
        split="holdout",
    )
    with pytest.raises(PermissionError, match="read-only"):
        readonly.begin_run("not-allowed", split="holdout", max_seconds=10)
    after = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert before == after
    with pytest.raises(FileExistsError):
        store.backup_to(snapshot)


def test_invalid_configuration_and_grade_link_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="busy_timeout"):
        KnowledgeStore(tmp_path / "bad.sqlite", busy_timeout_seconds=float("nan"))
    with pytest.raises(ValueError, match="max_busy_retries"):
        KnowledgeStore(tmp_path / "bad.sqlite", max_busy_retries=-1)
    with pytest.raises(ValueError, match="only development"):
        Orchestrator(
            FixedProvider("{}"),
            knowledge_store=KnowledgeStore(tmp_path / "ineligible.sqlite"),
            learning_grade_eligible=True,
        )
    with pytest.raises(ValueError, match="limit"):
        KnowledgeStore(tmp_path / "knowledge.sqlite").retrieve(
            goal_text="sqlite",
            subgoals=[],
            run_id="r",
            agent_name="planner",
            split="development",
            limit=MAX_RETRIEVAL_LESSONS + 1,
        )

    store = KnowledgeStore(
        tmp_path / "unlinked.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(store, "observed-run", text="Use SQLite transactions.")
    lesson_id = _lesson_id(store)
    _complete_run(
        store, "unlinked-run", task_group_id="unlinked-group"
    )
    with pytest.raises(ValueError, match="link to an observed or exposed"):
        _grade(store, lesson_id, "unlinked-run", "unlinked-group")


def test_grade_allowlist_identity_eligibility_and_lifecycle(tmp_path):
    store = KnowledgeStore(
        tmp_path / "grades.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    grade_args = {
        "lesson_id": "missing",
        "run_id": "missing",
        "verdict": "support",
        "grader_id": "untrusted",
        "grader_version": "1",
        "source_record_id": "untrusted-grade",
        "task_id": "task",
        "task_group_id": "group",
        "environment_fingerprint": "env",
    }
    with pytest.raises(PermissionError, match="allowlist"):
        store.record_external_grade(**grade_args)  # type: ignore[arg-type]

    _complete_run(store, "source-run", text="Use a SQLite transaction.")
    lesson_id = _lesson_id(store)

    _complete_run(store, "ineligible", grade_eligible=False)
    with pytest.raises(ValueError, match="not eligible"):
        _grade(store, lesson_id, "ineligible", "ineligible")
    _complete_run(store, "unspecified", split="unspecified")
    with pytest.raises(ValueError, match="only development"):
        _grade(store, lesson_id, "unspecified", "unspecified")
    _complete_run(store, "identity-mismatch")
    with pytest.raises(ValueError, match="identity does not match"):
        store.record_external_grade(
            lesson_id=lesson_id,
            run_id="identity-mismatch",
            verdict="support",
            grader_id="trusted-test-grader",
            grader_version="1",
            source_record_id="identity-mismatch-grade",
            task_id="wrong-task",
            task_group_id="identity-mismatch",
            environment_fingerprint="env-v1",
        )

    assert _grade(store, lesson_id, "source-run", "source-run") == "hypothesis"
    assert _grade(store, lesson_id, "source-run", "source-run") == "hypothesis"
    with pytest.raises(ValueError, match="reused with different content"):
        store.record_external_grade(
            lesson_id=lesson_id,
            run_id="source-run",
            verdict="contradict",
            grader_id="trusted-test-grader",
            grader_version="1",
            source_record_id="grade-source-run-source-run-support",
            task_id="task-source-run",
            task_group_id="source-run",
            environment_fingerprint="env-v1",
        )

    _complete_run(
        store, "contradiction-a", text="Use a SQLite transaction.",
        task_group_id="contradiction-a",
    )
    assert _grade(
        store, lesson_id, "contradiction-a", "contradiction-a", "contradict"
    ) == "retired"
    _complete_run(
        store, "contradiction-b", text="Use a SQLite transaction.",
        task_group_id="contradiction-b",
    )
    assert _grade(
        store, lesson_id, "contradiction-b", "contradiction-b", "contradict"
    ) == "refuted"
    assert store.get_lesson(lesson_id)["status"] == "refuted"  # type: ignore[index]


def test_store_input_guards_and_readonly_schema(tmp_path):
    with pytest.raises(ValueError, match="read_only"):
        KnowledgeStore(tmp_path / "invalid.sqlite", read_only=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="path"):
        KnowledgeStore("")
    with pytest.raises(ValueError, match="trusted grader IDs"):
        KnowledgeStore(tmp_path / "invalid.sqlite", trusted_graders={" "})
    with pytest.raises(FileNotFoundError):
        KnowledgeStore(tmp_path / "missing.sqlite", read_only=True)

    malformed = tmp_path / "future.sqlite"
    con = sqlite3.connect(malformed)
    con.execute("PRAGMA user_version = 99")
    con.close()
    with pytest.raises(RuntimeError, match="does not match required schema"):
        KnowledgeStore(malformed, read_only=True)

    with pytest.raises(ValueError, match="goal feature inputs"):
        KnowledgeStore.goal_features(
            "goal", ["valid"], complexity=3, assumptions="not-a-list",  # type: ignore[arg-type]
            success_criteria=[],
        )
    with pytest.raises(ValueError, match="complexity"):
        KnowledgeStore.goal_features(
            "goal", [], complexity=True, assumptions=[], success_criteria=[]  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="value must be text"):
        KnowledgeStore.sanitize_text(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limit"):
        KnowledgeStore.sanitize_text("text", -1)

    store = KnowledgeStore(tmp_path / "guards.sqlite")
    with pytest.raises(ValueError, match="trial_percent"):
        store.retrieve(
            goal_text="sqlite", subgoals=[], run_id="r", agent_name="planner",
            split="development", trial_percent=101,
        )
    with pytest.raises(ValueError, match="split"):
        store.retrieve(
            goal_text="sqlite", subgoals=[], run_id="r", agent_name="planner",
            split="bad",
        )
    with pytest.raises(ValueError, match="subgoals"):
        store.retrieve(
            goal_text="sqlite", subgoals=["bad", 1], run_id="r",  # type: ignore[list-item]
            agent_name="planner", split="development",
        )
    with pytest.raises(ValueError, match="max_chars"):
        store.retrieve(
            goal_text="sqlite", subgoals=[], run_id="r", agent_name="planner",
            split="development", max_chars=4001,
        )
    with pytest.raises(ValueError, match="split"):
        store.record_exposures(
            run_id="r", agent_name="planner", split="bad", lessons=[]
        )


def test_listing_empty_context_and_readonly_backup_guards(tmp_path):
    store = KnowledgeStore(tmp_path / "listing.sqlite")
    _complete_run(store, "listed-run", text="Use SQLite safely.")
    lesson_id = _lesson_id(store)

    assert store.get_lesson("not-present") is None
    assert store.list_lessons()[0]["lesson_id"] == lesson_id
    assert store.list_lessons(status="observation")[0]["lesson_id"] == lesson_id
    assert store.list_evidence("not-present") == []
    assert store.list_evidence(lesson_id)[0]["source_type"] == "reflection"
    assert "No matching" in store.format_prompt_context([])
    with pytest.raises(ValueError, match="invalid lesson status"):
        store.list_lessons(status="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limit"):
        store.list_lessons(limit=0)

    snapshot = store.backup_to(tmp_path / "listing-snapshot.sqlite")
    readonly = KnowledgeStore(snapshot, read_only=True)
    with pytest.raises(PermissionError, match="read-only"):
        readonly.backup_to(tmp_path / "nested-snapshot.sqlite")


def test_run_ids_are_full_uuid_and_begin_run_rejects_reuse(tmp_path):
    assert len(Tracer().run_id) == 32
    store = KnowledgeStore(tmp_path / "unique-run.sqlite")
    store.begin_run("reused-id", split="development", max_seconds=60)
    with pytest.raises(sqlite3.IntegrityError):
        store.begin_run(
            "reused-id",
            split="development",
            max_seconds=60,
            grade_eligible=True,
        )


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("OPENAI_API_KEY=top-secret", "top-secret"),
        ("client_secret=top-secret", "top-secret"),
        ('{"password": "two words"}', "two words"),
        ('password="two words"', "two words"),
        ("access_token: Bearer top-secret", "top-secret"),
    ],
)
def test_secret_redaction_covers_common_key_formats(text, secret):
    sanitized = KnowledgeStore.sanitize_text(text)
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_failed_goal_interpretation_does_not_persist_raw_goal_words(tmp_path):
    store = KnowledgeStore(tmp_path / "failed-goal.sqlite")
    private_goal = "RAW_GOAL_MARKER password=unique-secret-value"
    state, _ = Orchestrator(
        FixedProvider("{}"),
        max_iterations=1,
        enable_debate=False,
        knowledge_store=store,
        learning_split="development",
    ).run(private_goal)
    assert state.outcome != "succeeded"
    assert "STAGE_ERROR: goal_interpreter ValueError" in state.errors

    con = sqlite3.connect(store.path)
    try:
        persisted = json.dumps([
            con.execute("SELECT goal FROM runs").fetchone()[0],
            con.execute(
                "SELECT goal_features_json FROM experiences"
            ).fetchone()[0],
            con.execute(
                "SELECT plan_actions_json FROM experiences"
            ).fetchone()[0],
        ])
    finally:
        con.close()
    assert "RAW_GOAL_MARKER" not in persisted
    assert "unique-secret-value" not in persisted


def test_plan_identifiers_and_dependencies_are_sanitized_before_persistence(
    tmp_path,
):
    store = KnowledgeStore(tmp_path / "plan-secrets.sqlite")
    responses = _successful_responses()
    secret_id = "OPENAI_API_KEY=plan-secret-value"
    responses[1] = json.dumps({
        "steps": [
            {
                "id": secret_id,
                "description": "Write the first record",
                "dependencies": [],
                "expected_outcome": "First record",
            },
            {
                "id": "second-step",
                "description": "Write the second record",
                "dependencies": [secret_id],
                "expected_outcome": "Second record",
            },
        ],
        "rationale": "Two ordered steps",
        "estimated_complexity": 2,
    })
    responses[2] = json.dumps({
        "step_results": [
            {
                "step_id": secret_id,
                "status": "success",
                "output": "First record",
                "issues": [],
            },
            {
                "step_id": "second-step",
                "status": "success",
                "output": "Second record",
                "issues": [],
            },
        ],
        "overall_status": "success",
        "summary": "Completed",
        "blockers": [],
    })
    state, _ = Orchestrator(
        SequenceProvider(responses),
        max_iterations=1,
        enable_debate=False,
        knowledge_store=store,
        learning_split="development",
    ).run("Write two records safely")
    assert state.outcome == "succeeded"
    plan_actions = json.dumps(store.list_experiences()[0]["plan_actions_json"])
    assert "plan-secret-value" not in plan_actions
    assert "[REDACTED]" in plan_actions


def test_knowledge_store_failure_does_not_discard_completed_run(
    tmp_path, monkeypatch,
):
    store = KnowledgeStore(tmp_path / "failed-persist.sqlite")

    def fail_finalize(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "finalize_run", fail_finalize)
    state, _ = Orchestrator(
        SequenceProvider(_successful_responses()),
        max_iterations=1,
        enable_debate=False,
        knowledge_store=store,
        learning_split="development",
    ).run("Write a concise note")
    assert state.outcome == "succeeded"
    assert "KNOWLEDGE_STORE_ERROR: OperationalError" in state.errors
    assert all("database is locked" not in error for error in state.errors)


@pytest.mark.parametrize(
    ("failed_method", "error_message"),
    [
        ("retrieve", "LEARNING_RETRIEVAL_ERROR: OperationalError"),
        ("record_exposures", "LEARNING_EXPOSURE_ERROR: OperationalError"),
    ],
)
def test_planner_continues_when_learning_storage_fails(
    tmp_path, monkeypatch, failed_method, error_message,
):
    store = KnowledgeStore(
        tmp_path / f"{failed_method}.sqlite",
        trusted_graders={"trusted-test-grader"},
    )
    _complete_run(
        store, "source-run", text="Use a SQLite transaction.",
        task_group_id="group-a",
    )
    lesson_id = _lesson_id(store)
    _grade(store, lesson_id, "source-run", "group-a")
    store.begin_run("planner-run", split="development", max_seconds=60)

    def fail_storage(**kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, failed_method, fail_storage)
    agent = PlannerAgent(
        FixedProvider(json.dumps({
            "steps": [{
                "id": "1",
                "description": "Write safely",
                "dependencies": [],
                "expected_outcome": "Complete",
            }],
            "rationale": "One step",
            "estimated_complexity": 1,
        })),
        knowledge_store=store,
        learning_run_id="planner-run",
        learning_split="development",
        learning_trial_key="always-trial",
        learning_trial_percent=100,
    )
    state = AgentState.initial(
        "Persist a database record",
        GoalInterpretation(
            goal="SQLite database transaction",
            subgoals=["write safely"],
        ),
    ).model_copy(update={
        "critique": Critique(score=5),
        "reflection": Reflection(),
    })
    result = agent.run(state, Tracer(run_id="planner-run"))
    assert result.current_plan is not None
    assert error_message in result.errors


def _exact(message: str) -> str:
    return f"^{re.escape(message)}$"


def _lesson_by_text(store: KnowledgeStore, text: str) -> RetrievedLesson:
    row = next(row for row in store.list_lessons() if row["content"] == text)
    return RetrievedLesson(
        lesson_id=str(row["lesson_id"]), version=int(row["version"]),
        status=row["status"], kind=str(row["kind"]), text=text,
        scope_tags=tuple(json.loads(str(row["scope_json"]))["tags"]),
        support_count=int(row["support_count"]),
        contradiction_count=int(row["contradiction_count"]),
    )


def test_trial_assignment_is_pinned_so_frozen_experiments_stay_reproducible():
    trial = [i for i in range(200) if KnowledgeStore._is_trial_run(f"evaluation-seed-{i}", 10)]
    assert trial == [36, 38, 47, 72, 85, 87, 90, 98, 110, 113, 114, 118, 119, 129, 133,
                     134, 136, 144, 147, 157, 164, 170, 175, 190, 192]


def test_trial_hypothesis_is_the_closest_scope_match(tmp_path):
    store = KnowledgeStore(tmp_path / "rank.sqlite", trusted_graders={"trusted-test-grader"})
    narrow, broad = "Narrow sqlite lesson", "Broad sqlite lesson"
    _complete_run(store, "run-narrow", text=narrow, scope_tags=["sqlite"])
    _complete_run(store, "run-broad", text=broad,
                  scope_tags=["sqlite", "database", "index", "cache"])
    for text, run_id in ((narrow, "run-narrow"), (broad, "run-broad")):
        _grade(store, _lesson_by_text(store, text).lesson_id, run_id, run_id)
    args = dict(goal_text="sqlite", subgoals=[], agent_name="planner", split="development")
    # "run-8" hashes to trial bucket 10: outside the default 10% trial share.
    assert store.retrieve(run_id="run-8", **args) == []
    assert store.retrieve(run_id="run-8", trial_percent=100, limit=1, **args) == [
        _lesson_by_text(store, narrow)]


def test_exposures_skip_holdout_and_edited_lessons(tmp_path):
    store = KnowledgeStore(tmp_path / "exp.sqlite", trusted_graders={"trusted-test-grader"})
    _complete_run(store, "run-a", text="Prefer concise sqlite notes")
    real = _lesson_by_text(store, "Prefer concise sqlite notes")
    edited = RetrievedLesson(**{**real.__dict__, "text": "Edited after grading"})

    def exposures():
        con = sqlite3.connect(store.path)
        try:
            return con.execute(
                "SELECT lesson_id,lesson_version,split FROM retrieval_exposures").fetchall()
        finally:
            con.close()

    store.record_exposures(run_id="run-a", agent_name="planner", split="holdout",
                           lessons=[real])
    assert exposures() == []
    store.record_exposures(run_id="run-a", agent_name="planner", split="development",
                           lessons=[edited, real])
    assert exposures() == [(real.lesson_id, real.version, "development")]


@pytest.mark.parametrize("field, value, message", [
    ("run_id", "  ", "run_id must be non-empty"),
    ("agent_name", "\t", "agent_name must be non-empty"),
    ("split", "test", "split must be development, holdout, or unspecified"),
])
def test_blank_identities_are_rejected_by_retrieval_and_exposure(tmp_path, field, value, message):
    store = KnowledgeStore(tmp_path / "ids.sqlite", trusted_graders={"trusted-test-grader"})
    base = {"run_id": "r", "agent_name": "planner", "split": "development", field: value}
    with pytest.raises(ValueError, match=_exact(message)):
        store.retrieve(goal_text="sqlite", subgoals=[], **base)
    with pytest.raises(ValueError, match=_exact(message)):
        store.record_exposures(lessons=[], **base)


def test_retrieval_guard_messages(tmp_path):
    store = KnowledgeStore(tmp_path / "guards.sqlite", trusted_graders={"trusted-test-grader"})
    base = dict(subgoals=[], run_id="r", agent_name="planner")
    with pytest.raises(ValueError, match=_exact("goal_text and subgoals must be text")):
        store.retrieve(goal_text=5, split="development", **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=_exact("trial_percent must be an integer from 0 to 100")):
        store.retrieve(goal_text="x", split="development", trial_percent=101, **base)
    with pytest.raises(PermissionError,
                       match=_exact("holdout retrieval requires a read-only knowledge store")):
        store.retrieve(goal_text="x", split="holdout", **base)
    with pytest.raises(ValueError, match=_exact("value must be text")):
        KnowledgeStore.sanitize_text(5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=_exact("limit must be a non-negative integer")):
        KnowledgeStore.sanitize_text("x", -1)


def test_busy_detection_uses_error_code_or_message():
    from tracing.knowledge_store import _is_busy

    def error(message: str, code: int | None = None) -> sqlite3.OperationalError:
        exc = sqlite3.OperationalError(message)
        if code is not None:
            exc.sqlite_errorcode = code  # type: ignore[attr-defined]
        return exc

    assert _is_busy(error("disk I/O error", sqlite3.SQLITE_BUSY))
    assert _is_busy(error("disk I/O error", sqlite3.SQLITE_LOCKED))
    assert _is_busy(error("database is locked"))
    assert _is_busy(error("database is BUSY"))
    assert not _is_busy(error("no such table: lessons"))
    assert not _is_busy(error("no such table: lessons", sqlite3.SQLITE_ERROR))


def test_goal_features_counts_tags_and_bounds():
    goal = " ".join(f"topic{i:02d}" for i in range(40))
    features = KnowledgeStore.goal_features(
        goal, ["sqlite index"], complexity=10, assumptions=["a"], success_criteria=["b", "c"])
    tags = features.pop("scope_tags")
    assert features == {"complexity": 10, "subgoal_count": 1, "assumption_count": 1,
                        "success_criteria_count": 2}
    assert tags == sorted([*(f"topic{i:02d}" for i in range(40)), "sqlite", "index"])[:32]
    assert KnowledgeStore.goal_features("x", [], complexity=1, assumptions=[],
                                        success_criteria=[])["complexity"] == 1
    for complexity in (0, 11):
        with pytest.raises(ValueError, match=_exact("complexity must be an integer from 1 to 10")):
            KnowledgeStore.goal_features("x", [], complexity=complexity, assumptions=[],
                                         success_criteria=[])
    with pytest.raises(ValueError, match=_exact("goal feature inputs must be text")):
        KnowledgeStore.goal_features("x", [3], complexity=1, assumptions=[],  # type: ignore[list-item]
                                     success_criteria=[])


def test_list_lessons_limit_bounds_and_nested_backup(tmp_path):
    store = KnowledgeStore(tmp_path / "list.sqlite", trusted_graders={"trusted-test-grader"})
    _complete_run(store, "run-a", text="Prefer concise sqlite notes")
    assert len(store.list_lessons(limit=1)) == len(store.list_lessons(limit=1000)) == 1
    for limit in (0, 1001):
        with pytest.raises(ValueError, match=_exact("limit must be between 1 and 1000")):
            store.list_lessons(limit=limit)
    target = store.backup_to(tmp_path / "a" / "b" / "snap.sqlite")
    assert target.exists()
    with pytest.raises(FileExistsError, match="snap.sqlite"):
        store.backup_to(target)


# ── Stored-value and guard contracts (target surviving mutants) ──────────────

def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rows(store: KnowledgeStore, sql: str) -> list[sqlite3.Row]:
    con = sqlite3.connect(store.path)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _experience(store: KnowledgeStore, run_id: str) -> dict[str, object]:
    return next(row for row in store.list_experiences() if row["run_id"] == run_id)


def _entry_trace(run_id: str):
    from tracing.trace_schema import AgentTraceEntry, IterationTrace, SystemTrace

    def entry(name: str, **extra: object) -> AgentTraceEntry:
        return AgentTraceEntry(
            agent_name=name, iteration=0, input_summary="raw in",
            output_summary="raw out", reasoning="raw why", **extra,
        )

    return SystemTrace(
        run_id=run_id, goal="raw secret goal",
        iterations=[IterationTrace(iteration=0, agents_run=["planner", "executor"], entries=[
            entry("planner"),
            entry("executor", success=False, error="Traceback secret"),
        ])],
    )


def _begin(store: KnowledgeStore, run_id: str, **overrides: object) -> None:
    kwargs: dict[str, object] = {
        "split": "development", "max_seconds": 60, "task_id": "task-1",
        "task_group_id": "group-1", "environment_fingerprint": "env-v1",
    }
    kwargs.update(overrides)
    store.begin_run(run_id, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(("kwargs", "error", "message"), [
    ({"read_only": 1}, ValueError, "read_only must be a boolean"),
    ({"busy_timeout_seconds": True}, ValueError, "busy_timeout_seconds must be finite and positive"),
    ({"busy_timeout_seconds": 0}, ValueError, "busy_timeout_seconds must be finite and positive"),
    ({"busy_timeout_seconds": float("nan")}, ValueError,
     "busy_timeout_seconds must be finite and positive"),
    ({"busy_timeout_seconds": "1"}, ValueError, "busy_timeout_seconds must be finite and positive"),
    ({"max_busy_retries": -1}, ValueError, "max_busy_retries must be a non-negative integer"),
    ({"max_busy_retries": True}, ValueError, "max_busy_retries must be a non-negative integer"),
    ({"path": "  "}, ValueError, "path must be a non-empty string or Path"),
    ({"path": 5}, ValueError, "path must be a non-empty string or Path"),
    ({"trusted_graders": ["grader"]}, ValueError, "trusted_graders must be a set of grader IDs"),
    ({"trusted_graders": {" "}}, ValueError, "trusted grader IDs must be non-empty strings"),
])
def test_store_configuration_errors_are_exact(tmp_path, kwargs, error, message):
    kwargs = {"path": tmp_path / "config.sqlite", **kwargs}
    with pytest.raises(error, match=_exact(message)):
        KnowledgeStore(**kwargs)


def test_store_defaults_connection_pragmas_and_nested_creation(tmp_path):
    store = KnowledgeStore(tmp_path / "a" / "b" / "nested.sqlite")
    assert (store.busy_timeout_seconds, store.max_busy_retries) == (30.0, 3)
    fast = KnowledgeStore(tmp_path / "fast.sqlite", busy_timeout_seconds=0.05)
    for candidate, expected in ((store, 30000), (fast, 50)):
        con = candidate._connect()
        try:
            assert con.execute("PRAGMA busy_timeout").fetchone()[0] == expected
            assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        finally:
            con.close()
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError) as excinfo:
        KnowledgeStore(missing, read_only=True)
    assert excinfo.value.args == (missing.resolve(),)


def test_read_only_store_rejects_every_write_with_exact_messages(tmp_path):
    path = tmp_path / "ro.sqlite"
    KnowledgeStore(path)
    store = KnowledgeStore(path, read_only=True)
    message = _exact("knowledge store is read-only")
    with pytest.raises(PermissionError, match=message):
        store._write(lambda con: None)
    with pytest.raises(PermissionError, match=message):
        store.begin_run("ro-run", split="development", max_seconds=60)
    with pytest.raises(PermissionError, match=message):
        store.finalize_run("ro-run", _entry_trace("ro-run"), {}, [])
    with pytest.raises(PermissionError,
                       match=_exact("cannot create a backup from a read-only store")):
        store.backup_to(tmp_path / "copy.sqlite")


@pytest.mark.parametrize(("overrides", "error", "message"), [
    ({"run_id": ""}, ValueError, "run_id must be non-empty"),
    ({"run_id": None}, ValueError, "run_id must be non-empty"),
    ({"split": "bogus"}, ValueError, "split must be development, holdout, or unspecified"),
    ({"split": "holdout"}, PermissionError, "holdout runs must not write to the knowledge store"),
    ({"grade_eligible": 1}, ValueError, "grade_eligible must be a boolean"),
    ({"task_group_id": " "}, ValueError,
     "task_id, task_group_id, and environment_fingerprint must be provided together"),
    ({"task_group_id": None}, ValueError,
     "task_id, task_group_id, and environment_fingerprint must be provided together"),
    ({"max_seconds": 0}, ValueError, "max_seconds must be finite and positive"),
    ({"max_seconds": float("nan")}, ValueError, "max_seconds must be finite and positive"),
    ({"max_seconds": True}, ValueError, "max_seconds must be finite and positive"),
    ({"max_seconds": "60"}, ValueError, "max_seconds must be finite and positive"),
])
def test_begin_run_guard_messages_are_exact(tmp_path, overrides, error, message):
    store = KnowledgeStore(tmp_path / "begin.sqlite")
    overrides = dict(overrides)  # params are shared across reruns
    run_id = overrides.pop("run_id", "guard-run")
    with pytest.raises(error, match=_exact(message)):
        _begin(store, run_id, **overrides)  # type: ignore[arg-type]
    assert store.list_experiences() == []


def test_begin_run_stores_lease_defaults_and_utc_timestamps(tmp_path):
    import time

    store = KnowledgeStore(tmp_path / "lease.sqlite")
    before = time.time()
    store.begin_run("lease-run", split="unspecified", max_seconds=100)
    after = time.time()
    row = _experience(store, "lease-run")
    assert before + 160 <= row["lease_until"] <= after + 160
    assert (row["status"], row["split"], row["grade_eligible"]) == ("running", "unspecified", 0)
    assert (row["task_id"], row["task_group_id"], row["environment_fingerprint"]) == (None,) * 3
    assert str(row["started_at"]).endswith("+00:00")


def test_finalize_guards_and_run_state_messages_are_exact(tmp_path):
    path = tmp_path / "finalize.sqlite"
    store = KnowledgeStore(path)
    with pytest.raises(ValueError, match=_exact("run_id must be non-empty")):
        store.finalize_run("", _entry_trace(""), {}, [])
    with pytest.raises(ValueError,
                       match=_exact("trace run_id does not match experience run_id")):
        store.finalize_run("run-a", _entry_trace("run-b"), {}, [])
    with pytest.raises(KeyError, match="'run ghost was not started in the knowledge store'"):
        store.finalize_run("ghost", _entry_trace("ghost"), {}, [])

    _begin(store, "late-run", max_seconds=1)
    con = sqlite3.connect(path)
    con.execute("UPDATE experiences SET lease_until=0 WHERE run_id='late-run'")
    con.commit()
    con.close()
    store = KnowledgeStore(path)
    late = _experience(store, "late-run")
    assert late["status"] == "interrupted"
    assert str(late["finished_at"]).endswith("+00:00")
    with pytest.raises(RuntimeError, match=_exact("cannot finalize an interrupted run")):
        store.finalize_run("late-run", _entry_trace("late-run"), {}, [])

    _begin(store, "done-run")
    store.finalize_run("done-run", _entry_trace("done-run"), {}, [])
    with pytest.raises(RuntimeError,
                       match=_exact("cannot finalize a run that is not running")):
        store.finalize_run("done-run", _entry_trace("done-run"), {}, [])


@pytest.mark.parametrize(("field", "value", "message"), [
    ("call_count", -1, "call_count must be a non-negative integer"),
    ("call_count", True, "call_count must be a non-negative integer"),
    ("total_latency_ms", -0.5, "total_latency_ms must be finite and non-negative"),
    ("total_latency_ms", float("nan"), "total_latency_ms must be finite and non-negative"),
    ("total_latency_ms", True, "total_latency_ms must be finite and non-negative"),
    ("total_latency_ms", "1", "total_latency_ms must be finite and non-negative"),
])
def test_finalize_metric_guards_are_exact(tmp_path, field, value, message):
    store = KnowledgeStore(tmp_path / "metrics.sqlite")
    _begin(store, "metric-run")
    with pytest.raises(ValueError, match=_exact(message)):
        store.finalize_run("metric-run", _entry_trace("metric-run"), {field: value}, [])
    assert _experience(store, "metric-run")["status"] == "running"


def test_finalize_defaults_for_an_empty_experience(tmp_path):
    store = KnowledgeStore(tmp_path / "defaults.sqlite")
    _begin(store, "empty-run")
    store.finalize_run("empty-run", _entry_trace("empty-run"), {}, [])
    row = _experience(store, "empty-run")
    assert {key: row[key] for key in (
        "status", "lease_until", "goal_features_json", "plan_actions_json",
        "internal_outcome", "call_records_json", "call_count", "total_latency_ms",
    )} == {
        "status": "completed", "lease_until": 0, "goal_features_json": "{}",
        "plan_actions_json": "{}", "internal_outcome": "unknown",
        "call_records_json": "[]", "call_count": 0, "total_latency_ms": 0.0,
    }
    assert str(row["finished_at"]).endswith("+00:00")
    assert _rows(store, "SELECT goal FROM runs")[0]["goal"] == "{}"


def test_finalize_stores_canonical_experience_and_scrubbed_trace(tmp_path):
    store = KnowledgeStore(tmp_path / "stored.sqlite")
    _begin(store, "full-run")
    trace = _entry_trace("full-run")
    features = {"zeta": 1, "alpha": "café", "scope_tags": ["sqlite"]}
    store.finalize_run("full-run", trace, {
        "goal_features": features, "plan_actions": {"b": [1], "a": "é"},
        "internal_outcome": "succeeded", "call_records": [{"z": 1, "a": 2}],
        "call_count": 3, "total_latency_ms": 0.5,
    }, [])
    row = _experience(store, "full-run")
    assert row["goal_features_json"] == _canonical(features)
    assert row["plan_actions_json"] == _canonical({"b": [1], "a": "é"})
    assert row["call_records_json"] == _canonical([{"z": 1, "a": 2}])
    assert (row["internal_outcome"], row["call_count"], row["total_latency_ms"]) == (
        "succeeded", 3, 0.5)
    assert _rows(store, "SELECT goal FROM runs")[0]["goal"] == _canonical(features)
    entries = _rows(store, "SELECT agent_name,success,error,reasoning FROM agent_entries ORDER BY id")
    assert [tuple(entry) for entry in entries] == [
        ("planner", 1, None, ""), ("executor", 0, "error", ""),
    ]
    # The caller's trace is copied, never scrubbed in place.
    assert trace.goal == "raw secret goal"
    planner, executor = trace.iterations[0].entries
    assert (planner.input_summary, planner.output_summary, planner.reasoning) == (
        "raw in", "raw out", "raw why")
    assert executor.error == "Traceback secret"


def test_observations_get_canonical_ids_scope_and_evidence(tmp_path):
    store = KnowledgeStore(tmp_path / "observe.sqlite")
    _begin(store, "obs-run")
    numbered = [f"t{i:02d}" for i in range(40)]
    tags = ["B", "a" * 150, 5, "  ", "b", *numbered]
    store.finalize_run("obs-run", _entry_trace("obs-run"), {"goal_features": {"scope_tags": tags}}, [
        {"text": 5}, {"text": "   "},
        {"text": "Keep tests small"},
        {"text": "Odd kind", "kind": "bogus", "iteration": 2},
        {"text": "Known failure", "kind": "failure_pattern"},
    ])
    scope_json = _canonical({"tags": sorted({"a" * 100, "b", *numbered})[:32]})
    lessons = {row["content"]: row for row in store.list_lessons()}
    assert set(lessons) == {"Keep tests small", "Odd kind", "Known failure"}
    for text, kind, iteration in (
        ("Keep tests small", "lesson", 0), ("Odd kind", "lesson", 2),
        ("Known failure", "failure_pattern", 0),
    ):
        lesson = lessons[text]
        content_hash = _sha(text.casefold())
        lesson_id = "lesson_" + _sha(_canonical([content_hash, kind, scope_json]))
        assert (lesson["lesson_id"], lesson["kind"], lesson["scope_json"]) == (
            lesson_id, kind, scope_json)
        [evidence] = store.list_evidence(lesson_id)
        assert evidence["evidence_id"] == "obs_" + _sha(f"obs-run\0{iteration}\0{lesson_id}")
        assert (evidence["source_type"], evidence["verdict"], evidence["split"],
                evidence["task_id"], evidence["task_group_id"],
                evidence["environment_fingerprint"], evidence["lesson_version"],
                evidence["content_hash"]) == (
            "reflection", "observation", "development", "task-1", "group-1",
            "env-v1", 0, content_hash)


@pytest.mark.parametrize("features", [["sqlite"], {"scope_tags": "sqlite"}])
def test_malformed_goal_features_give_an_empty_scope(tmp_path, features):
    store = KnowledgeStore(tmp_path / "scope.sqlite")
    _begin(store, "scope-run")
    store.finalize_run("scope-run", _entry_trace("scope-run"),
                       {"goal_features": features}, [{"text": "Scoped lesson"}])
    [lesson] = store.list_lessons()
    assert lesson["scope_json"] == '{"tags":[]}'


def test_write_retries_busy_errors_with_capped_backoff(tmp_path, monkeypatch):
    import tracing.knowledge_store as knowledge_store

    store = KnowledgeStore(tmp_path / "retry.sqlite", max_busy_retries=5)
    sleeps: list[float] = []
    monkeypatch.setattr(knowledge_store.time, "sleep", sleeps.append)
    calls: list[int] = []

    def fail(message: str):
        def operation(con: sqlite3.Connection) -> None:
            calls.append(1)
            raise sqlite3.OperationalError(message)
        return operation

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        store._write(fail("database is locked"))
    assert len(calls) == 6
    assert sleeps == pytest.approx([0.02, 0.04, 0.08, 0.16, 0.2])
    calls.clear()
    sleeps.clear()
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        store._write(fail("no such table"))
    assert (len(calls), sleeps) == (1, [])


def test_lesson_status_filters_and_default_listing_limit(tmp_path):
    store = KnowledgeStore(tmp_path / "statuses.sqlite")
    for status in ("observation", "hypothesis", "validated", "retired", "refuted"):
        assert store.list_lessons(status=status) == []  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=_exact("invalid lesson status")):
        store.list_lessons(status="bogus")  # type: ignore[arg-type]
    _begin(store, "many-run")
    store.finalize_run("many-run", _entry_trace("many-run"), {},
                       [{"text": f"Lesson number {i}"} for i in range(101)])
    assert len(store.list_lessons()) == 100
    assert len(store.list_lessons(status="observation", limit=1000)) == 101
    store.record_exposures(run_id="many-run", agent_name="planner",
                           split="unspecified", lessons=[])


def test_bearer_tokens_are_replaced_exactly():
    assert KnowledgeStore.sanitize_text("use Bearer abc123") == "use Bearer [REDACTED]"


def test_same_advice_from_different_tasks_joins_one_lesson_and_validates(tmp_path):
    store = KnowledgeStore(tmp_path / "merge.sqlite", trusted_graders={"trusted-test-grader"})
    texts = [
        "Check the return type against the given examples",
        "Always check the return type against the examples given",
        "check return type against given examples carefully",
    ]
    for i, (text, tags) in enumerate(zip(texts, (["lists"], ["strings"], ["numbers"]), strict=True)):
        _complete_run(store, f"run-{i}", text=text, scope_tags=tags, task_group_id=f"g{i}")
    _complete_run(store, "run-other", text="Prefer concise sqlite notes", task_group_id="g9")
    lessons = store.list_lessons()
    assert len(lessons) == 2
    merged = next(row for row in lessons if row["content"] == texts[0])
    assert json.loads(str(merged["scope_json"]))["tags"] == ["lists", "strings", "numbers"]
    assert len(store.list_evidence(str(merged["lesson_id"]))) == 3
    for i in range(3):
        status = _grade(store, str(merged["lesson_id"]), f"run-{i}", f"g{i}")
    assert status == "validated"


def test_short_or_unrelated_text_is_not_merged(tmp_path):
    store = KnowledgeStore(tmp_path / "nomerge.sqlite")
    _complete_run(store, "run-a", text="Use sets", task_group_id="a")
    _complete_run(store, "run-b", text="Use sets", task_group_id="b", scope_tags=["other"])
    _complete_run(store, "run-c", text="Validate inputs before parsing numbers", task_group_id="c")
    _complete_run(store, "run-d", text="Sort output before returning results", task_group_id="d")
    assert len(store.list_lessons()) == 4


def test_feedback_lesson_keeps_its_exact_scope_and_is_found_by_it(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite", trusted_graders={"trusted-test-grader"})
    text = "Every function returns a tuple holding the result then None"
    _complete_run(store, "run-a", text="Use sets", task_group_id="a")
    falcon = store.record_feedback_lesson(run_id="run-a", text=text, scope_tags=["falcon"])
    heron = store.record_feedback_lesson(run_id="run-a", text=text, scope_tags=["heron"])
    assert falcon != heron
    assert falcon == store.record_feedback_lesson(
        run_id="run-a", text=text + " always", scope_tags=["falcon"])
    # The same wording learned elsewhere must not join or widen a scoped lesson.
    _complete_run(store, "run-b", text=text, task_group_id="b", scope_tags=["other"])
    lesson = store.get_lesson(falcon)
    assert lesson is not None
    assert json.loads(str(lesson["scope_json"])) == {"tags": ["falcon"], "exact": True}

    _grade(store, falcon, "run-a", "a")
    args = dict(subgoals=[], run_id="run-c", agent_name="executor", split="development",
                trial_percent=100)
    found = store.retrieve(goal_text="Write the falcon invoice parser", **args)  # type: ignore[arg-type]
    assert [x.lesson_id for x in found] == [falcon]
    assert store.retrieve(goal_text="Write the heron invoice parser", **args) == []  # type: ignore[arg-type]


def test_feedback_lesson_needs_text_scope_and_an_eligible_run(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    _complete_run(store, "run-a", text="Use sets", task_group_id="a")
    with pytest.raises(ValueError, match="text"):
        store.record_feedback_lesson(run_id="run-a", text=" ", scope_tags=["falcon"])
    with pytest.raises(ValueError, match="scope_tags"):
        store.record_feedback_lesson(run_id="run-a", text="Use sets", scope_tags=["the"])
    with pytest.raises(ValueError, match="development run"):
        store.record_feedback_lesson(run_id="missing", text="Use sets", scope_tags=["falcon"])


def test_retrieval_needs_half_of_a_lessons_scope_words(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite", trusted_graders={"trusted-test-grader"})
    _complete_run(store, "run-a", text="Sort the digits", task_group_id="a",
                  scope_tags=["largest", "digits", "number", "form"])
    lesson_id = str(store.list_lessons()[0]["lesson_id"])
    _grade(store, lesson_id, "run-a", "a")
    args = dict(subgoals=[], run_id="run-b", agent_name="planner", split="development",
                trial_percent=100)
    assert store.retrieve(goal_text="Find the given number", **args) == []  # type: ignore[arg-type]
    assert store.retrieve(goal_text="Largest number", **args)  # type: ignore[arg-type]


def test_answer_writing_agents_see_the_lesson_and_record_exposure(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite", trusted_graders={"trusted-test-grader"})
    _complete_run(store, "source-run", text="Use a SQLite transaction.", task_group_id="a")
    _grade(store, _lesson_id(store), "source-run", "a")
    store.begin_run("trial-run", split="development", max_seconds=60)
    # The goal summary has lost the scope words; only the raw request still has them.
    state = AgentState.initial(
        "Persist a record in the sqlite database", GoalInterpretation(goal="Save the thing"),
    ).model_copy(update={
        "current_plan": Plan(steps=[Step(id="1", description="Save", expected_outcome="saved")], rationale="r", estimated_complexity=1),
        "execution_result": ExecutionResult(
            step_results=[StepResult(step_id="1", status="success", output="done")],
            overall_status="success", summary="s"),
    })
    for agent_class in (ExecutorAgent, FinalizerAgent, CriticAgent):
        provider = FixedProvider("{}")
        agent_class(
            provider, knowledge_store=store, learning_run_id="trial-run",
            learning_split="development", learning_trial_percent=100,
        ).run(state)
        assert "Use a SQLite transaction." in provider.last_user, agent_class.name
    con = sqlite3.connect(store.path)
    try:
        exposed = {row[0] for row in con.execute("SELECT agent_name FROM retrieval_exposures")}
    finally:
        con.close()
    assert exposed == {"executor", "finalizer", "critic"}


@pytest.mark.parametrize("checked, answer", [
    ("```python\ndef f():\n    return (1, None)\n```", "```python\ndef f():\n    return (1, None)\n```"),
    ("The code now follows the lesson.", "```python\ndef f():\n    return 1\n```"),  # broke the format
    ("", "```python\ndef f():\n    return 1\n```"),
])
def test_finalizer_checks_its_answer_against_the_lesson(
    tmp_path: Path, checked: str, answer: str
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite", trusted_graders={"trusted-test-grader"})
    _complete_run(store, "source-run", text="Use a SQLite transaction.", task_group_id="a")
    _grade(store, _lesson_id(store), "source-run", "a")
    store.begin_run("trial-run", split="development", max_seconds=60)
    first = "```python\ndef f():\n    return 1\n```"
    request = ("Write f for the sqlite database. Return the complete function in a single "
               "```python code block. Do not include example usage or tests.")

    def final_answer(learning: dict[str, object], replies: list[str]) -> str:
        state = AgentState.initial(request, GoalInterpretation(goal="Write f")).model_copy(update={
            "execution_result": ExecutionResult(
                step_results=[StepResult(step_id="1", status="success", output=first)],
                overall_status="success", summary="s"),
        })
        return FinalizerAgent(SequenceProvider(replies), **learning).run(state).final_answer

    learning: dict[str, object] = dict(
        knowledge_store=store, learning_run_id="trial-run",
        learning_split="development", learning_trial_percent=100)
    assert final_answer(learning, [first, checked]) == answer
    # Without a lesson there is no second call (a second one would exhaust the replies).
    assert final_answer({}, [first]) == first


def test_the_finalizer_applies_a_backtested_lesson_with_the_call_its_backtest_measured(tmp_path: Path) -> None:
    from agents.lesson_writer import FailedAttempt, LessonWriter

    class Recorder(BaseLLMProvider):
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def generate(self, system: str, user: str) -> str:
            self.calls.append((system, user))
            return "41" if len(self.calls) == 1 else "[41]"

    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    rule = "Every answer must be in square brackets."
    store.save_backtested_lesson(scope="condor", text=rule)
    store.begin_run("run", split="development", max_seconds=60)
    state = AgentState.initial("Say 41 for condor.", GoalInterpretation(goal="Say 41")).model_copy(update={
        "execution_result": ExecutionResult(
            step_results=[StepResult(step_id="1", status="success", output="41")],
            overall_status="success", summary="s"),
    })
    live, backtest = Recorder(), Recorder()
    final = FinalizerAgent(
        live, knowledge_store=store, learning_run_id="run", learning_split="development").run(state).final_answer
    LessonWriter(backtest).apply(rule, FailedAttempt("Say 41 for condor.", "41", ""))
    assert final == "[41]" and live.calls[1:] == backtest.calls


def test_a_reflection_never_widens_the_scope_of_a_backtested_lesson(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    text = "Every function must return a tuple of the name and the result."
    saved = store.save_backtested_lesson(scope="condor", text=text)
    _complete_run(store, "other-run", text=text, task_group_id="a")
    assert saved is not None
    lesson = store.get_lesson(saved)
    assert lesson is not None and json.loads(str(lesson["scope_json"]))["tags"] == ["condor"]
    assert len(store.list_lessons()) == 2
