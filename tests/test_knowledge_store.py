import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from agents.controller import ControllerAgent
from agents.planner import PlannerAgent
from core.orchestrator import Orchestrator
from core.state import AgentState, Critique, Reflection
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
