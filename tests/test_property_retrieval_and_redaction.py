"""Properties of lesson retrieval, prompt budgets, holdout isolation and redaction.

A small store with validated and hypothesis lessons over six topics is built
once. Hypothesis then draws goals, limits, character budgets, trial rates and
splits and checks, for every combination, that retrieval:

* never returns more lessons than ``limit`` or more text than ``max_chars``,
* returns only validated or hypothesis lessons that share a scope tag,
* offers at most one hypothesis (the trial slot), and none at 0 percent,
* is deterministic,
* never writes to a read-only holdout snapshot, and refuses mismatched splits.

Redaction properties cover ``sanitize_text``: it is idempotent, bounded by its
limit, strips unprintable characters, and removes generated secrets from the
common ``label = value`` shapes and from bearer headers.
"""

import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from tracing.knowledge_store import (
    MAX_RETRIEVAL_CHARS,
    MAX_RETRIEVAL_LESSONS,
    KnowledgeStore,
    RetrievedLesson,
)
from tracing.tracer import Tracer

TOPICS = ["sqlite", "network", "python", "cache", "queue", "parser"]
GRADER = "trusted-test-grader"
SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))

_built: dict[str, Path] = {}


def _complete(store, run_id, topic, text):
    store.begin_run(run_id, split="development", max_seconds=60, task_id=f"t-{run_id}",
                    task_group_id=run_id, environment_fingerprint="env", grade_eligible=True)
    tracer = Tracer(run_id=run_id)
    tracer.set_goal("not persisted")
    tracer.finish("succeeded", [])
    store.finalize_run(
        run_id, tracer.build(),
        {"goal_features": {"complexity": 3, "scope_tags": [topic]},
         "plan_actions": {"iterations": []}, "internal_outcome": "succeeded",
         "call_records": [], "call_count": 0, "total_latency_ms": 1.0},
        [{"text": text, "kind": "lesson", "iteration": 0}],
    )


def _lesson_id(store, text):
    con = sqlite3.connect(store.path)
    try:
        return con.execute("SELECT lesson_id FROM lessons WHERE content=?", (text,)).fetchone()[0]
    finally:
        con.close()


def _grade(store, lesson_id, run_id):
    store.record_external_grade(
        lesson_id=lesson_id, run_id=run_id, verdict="support", grader_id=GRADER,
        grader_version="1", source_record_id=f"g-{run_id}-{lesson_id}", task_id=f"t-{run_id}",
        task_group_id=run_id, environment_fingerprint="env",
    )


def _fixture_paths() -> tuple[Path, Path]:
    """Build once: topics 0-3 get validated lessons, topics 4-5 stay hypotheses."""
    if "rw" not in _built or not _built["ro"].exists():
        root = Path(tempfile.mkdtemp(prefix="orchid-retrieval-"))
        store = KnowledgeStore(root / "dev.sqlite", trusted_graders={GRADER})
        for index, topic in enumerate(TOPICS):
            text = f"Lesson about {topic} number {index} " + "detail " * (index * 12)
            runs = [f"{topic}-{n}" for n in range(3 if index < 4 else 1)]
            for run_id in runs:
                _complete(store, run_id, topic, text)
            lesson_id = _lesson_id(store, text.strip())
            for run_id in runs:
                _grade(store, lesson_id, run_id)
        snapshot = root / "holdout.sqlite"
        store.backup_to(snapshot)
        _built["rw"], _built["ro"] = root / "dev.sqlite", snapshot
    return _built["rw"], _built["ro"]


@pytest.fixture(scope="module", autouse=True)
def _cleanup():
    yield
    if "rw" in _built:
        shutil.rmtree(_built["rw"].parent, ignore_errors=True)
        _built.clear()  # pytest may run this module again in the same process


goals = st.lists(st.sampled_from(TOPICS + ["noise", "other", "words"]), min_size=0, max_size=5)


@SETTINGS
@given(goal=goals, subgoals=st.lists(goals, max_size=3),
       limit=st.integers(0, MAX_RETRIEVAL_LESSONS),
       max_chars=st.integers(0, MAX_RETRIEVAL_CHARS),
       percent=st.sampled_from([0, 10, 50, 100]), run=st.text("abc123", min_size=1, max_size=6))
def test_retrieval_respects_every_budget_and_scope(goal, subgoals, limit, max_chars, percent, run):
    rw, _ = _fixture_paths()
    store = KnowledgeStore(rw, trusted_graders={GRADER})
    args = dict(goal_text=" ".join(goal), subgoals=[" ".join(g) for g in subgoals],
                run_id=run, agent_name="planner", split="development", trial_percent=percent,
                limit=limit, max_chars=max_chars)
    found = store.retrieve(**args)
    assert found == store.retrieve(**args)  # deterministic
    assert len(found) <= limit
    wanted = {w for g in [goal, *subgoals] for w in g}
    for lesson in found:
        assert lesson.status in {"validated", "hypothesis"}
        assert set(lesson.scope_tags) & wanted
        stored = store.get_lesson(lesson.lesson_id)
        assert stored is not None
        assert (lesson.version, lesson.status, lesson.text, lesson.support_count,
                lesson.contradiction_count) == (
            stored["version"], stored["status"], stored["content"],
            stored["support_count"], stored["contradiction_count"])
    hypotheses = [lesson for lesson in found if lesson.status == "hypothesis"]
    assert len(hypotheses) <= 1
    if percent == 0:
        assert not hypotheses
    if found:
        assert len(KnowledgeStore.format_prompt_context(found)) <= max_chars
    if max_chars == 0 or limit == 0:
        assert found == []
    # With room for everything and no trial, every matching validated lesson is
    # returned, wherever it sorts among the non-matching ones.
    query = set(KnowledgeStore.goal_features(
        args["goal_text"], args["subgoals"], complexity=1, assumptions=[],
        success_criteria=[])["scope_tags"])
    everything = store.retrieve(**{**args, "limit": MAX_RETRIEVAL_LESSONS,
                                   "max_chars": MAX_RETRIEVAL_CHARS, "trial_percent": 0})
    assert {lesson.lesson_id for lesson in everything} == {
        row["lesson_id"] for row in store.list_lessons(status="validated")
        if query & set(json.loads(row["scope_json"])["tags"])}


lessons_st = st.lists(
    st.builds(
        RetrievedLesson,
        lesson_id=st.text("abcdef0123456789", min_size=1, max_size=12).map("lesson_".__add__),
        version=st.integers(1, 50),
        status=st.sampled_from(["validated", "hypothesis"]),
        kind=st.sampled_from(["lesson", "failure_pattern"]),
        text=st.text("abc xyz", min_size=1, max_size=200),
        scope_tags=st.just(("sqlite",)),
        support_count=st.integers(0, 9),
        contradiction_count=st.just(0),
    ),
    max_size=6,
    unique_by=lambda lesson: lesson.lesson_id,
)


def _context_length(lessons):
    return len(KnowledgeStore.format_prompt_context(lessons)) if lessons else 0


@SETTINGS
@given(lessons=lessons_st, data=st.data())
def test_char_cap_is_tight_and_greedy(lessons, data):
    # Budgets near the exact size of some subset hit every off-by-one boundary.
    subset = data.draw(st.lists(st.sampled_from(lessons), unique=True) if lessons else st.just([]))
    max_chars = max(0, _context_length(subset) + data.draw(st.integers(-2, 2)))
    chosen = KnowledgeStore._fit_char_cap(lessons, max_chars)
    order = ([lesson for lesson in lessons if lesson.status == "hypothesis"]
             + [lesson for lesson in lessons if lesson.status != "hypothesis"])
    assert chosen == [lesson for lesson in order if lesson in chosen]
    assert _context_length(chosen) <= max_chars
    for skipped in (lesson for lesson in order if lesson not in chosen):
        widened = [lesson for lesson in order if lesson in chosen or lesson is skipped]
        assert _context_length(widened) > max_chars


@SETTINGS
@given(goal=goals, limit=st.integers(1, MAX_RETRIEVAL_LESSONS))
def test_holdout_snapshot_is_read_only_and_never_changes(goal, limit):
    rw, ro_path = _fixture_paths()
    before = hashlib.sha256(ro_path.read_bytes()).hexdigest()
    ro = KnowledgeStore(ro_path, read_only=True)
    found = ro.retrieve(goal_text=" ".join(goal), subgoals=[], run_id="h", agent_name="planner",
                        split="holdout", limit=limit)
    ro.record_exposures(run_id="h", agent_name="planner", split="holdout", lessons=found)
    assert len(found) <= limit
    assert hashlib.sha256(ro_path.read_bytes()).hexdigest() == before
    with pytest.raises(PermissionError):
        ro.begin_run("x", split="development", max_seconds=5)
    with pytest.raises(PermissionError):  # a writable store may not serve holdout
        KnowledgeStore(rw, trusted_graders={GRADER}).retrieve(
            goal_text="sqlite", subgoals=[], run_id="h", agent_name="p", split="holdout")
    with pytest.raises(PermissionError):  # a read-only snapshot may not serve development
        ro.retrieve(goal_text="sqlite", subgoals=[], run_id="h", agent_name="p",
                    split="development")


LABELS = ["api_key", "API-KEY", "password", "access_token", "SERVICE_TOKEN", "client-secret",
          "private_key", "credential", "token"]
secrets = st.text("abcdefXYZ0123456789", min_size=8, max_size=20).map(lambda s: "Zq" + s)


@SETTINGS
@given(label=st.sampled_from(LABELS), secret=secrets,
       sep=st.sampled_from([": ", "=", " = ", ":"]),
       quote=st.sampled_from(["", '"', "'"]),
       before=st.text(max_size=20), after=st.sampled_from(["", " and more", ", next=1"]))
def test_generated_secrets_never_survive_sanitising(label, secret, sep, quote, before, after):
    raw = f"{before} {label}{sep}{quote}{secret}{quote}{after}"
    cleaned = KnowledgeStore.sanitize_text(raw)
    assert secret not in cleaned
    assume(not set(before) & set("\"':="))  # a label in the prefix could absorb ours
    assert f"{label}{sep}{quote}[REDACTED]{quote}{after}" in cleaned
    assert KnowledgeStore.sanitize_text(f"Authorization: Bearer {secret}") .count(secret) == 0


@SETTINGS
@given(raw=st.text(max_size=300), limit=st.integers(0, 400))
def test_sanitising_is_bounded_clean_and_idempotent(raw, limit):
    cleaned = KnowledgeStore.sanitize_text(raw, limit)
    assert len(cleaned) <= limit
    assert all(c.isprintable() or c in "\n\t" for c in cleaned)
    assert KnowledgeStore.sanitize_text(cleaned, limit) == cleaned


def test_sanitising_twice_is_stable_when_truncation_ends_on_whitespace():
    cleaned = KnowledgeStore.sanitize_text("00000\n0", 6)
    assert KnowledgeStore.sanitize_text(cleaned, 6) == cleaned
