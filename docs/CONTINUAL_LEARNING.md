# Phase 1 continual learning

Phase 1 keeps `AgentState` run-local. `tracing.KnowledgeStore` persists one
experience row per writable run, observation records, lesson evidence, and
retrieval exposures in the same SQLite file as tracer data. It does not add a
second live run-state object.

## Enable development learning

Create the store and pass it to the orchestrator:

```python
from core.orchestrator import Orchestrator
from tracing import KnowledgeStore

store = KnowledgeStore(
    "orchid-knowledge.sqlite",
    trusted_graders={"external-grade-policy-v1"},
)
orchestrator = Orchestrator(
    provider,
    knowledge_store=store,
    learning_split="development",
    learning_trial_key="task-id:seed",
    learning_task_id="task-id",
    learning_task_group_id="task-family",
    learning_environment_fingerprint="environment-version",
    learning_grade_eligible=True,
)
```

The split defaults to `unspecified`, which records experiences but does not
trial hypotheses. `learning_grade_eligible` defaults to `False`. Set it to
`True` only for runs backed by a trusted external grader. Fake-provider runs
must never be marked eligible.

The task and environment identifiers bind grades to their source run. If an
eligible development run starts without those identifiers, its first trusted
grade binds them. Later grades must match. Repeated seeds for the same task
should share a task-group identifier so they count as one evidence group.

## Learn a rule from checked failures

Use this when every task has a pass/fail check, such as a test suite.

```python
from agents.lesson_learner import LessonLearner
from agents.lesson_writer import LessonWriter

learner = LessonLearner(LessonWriter(provider), solve, check)
store.save_backtested_lesson(scope="my-project", text=learner.learn(tasks))
```

- `solve(task, lesson)` returns an answer. `lesson` is `None` for a plain attempt.
- `check(task, answer)` returns `None` for a pass, or text that says what was wrong.

The writer proposes rules from the last three failures. It rewrites each failed
answer with a proposed rule, without the check's feedback, and keeps the rule that
repairs the most. The lesson is that rule plus up to two real check results it
explains. If no rule repairs anything, the lesson is only the last check results.
The learner uses the lesson on the next task.
A better rule replaces it, and a rule that breaks an answer that was right without
it is dropped. Evidence from failures lives only as long as one `learn()` call.

A scope holds one such lesson. It has not been through the graded trials below, so
its support count stays 0.

## Lesson lifecycle and retrieval

Reflections and run-local failed strategies enter as `observation` records.
They do not enter prompts. Only `record_external_grade()` can change the status
of these lessons. It requires an allow-listed grader, a completed eligible development
run, an explicit lesson-level verdict, and task/environment provenance. A
task-level pass or the Orchid critic score alone cannot promote a lesson.

`record_feedback_lesson()` stores a lesson written from a run's external test
feedback. It also starts as an `observation`, and it keeps exactly the scope the
caller gives it: lessons from other scopes never merge into it or widen it.

The current versioned policy is provisional:

- One external support moves an observation to `hypothesis`.
- Three supporting task/environment groups with no contradictions validate a
  hypothesis.
- One contradiction retires a lesson from retrieval. Two independent
  contradiction groups mark it `refuted`.

These thresholds are operational defaults, not statistically calibrated
proof. Evidence rows are append-only through the application and SQLite
triggers. They are not tamper-proof against someone who can modify the
database file or drop triggers. The grader allowlist is a caller-configured
trust boundary, not cryptographic authentication; arbitrary Python code with
database access can bypass it.

Planner, executor, finalizer, critic and controller prompts receive at most one
matching lesson. (`retrieve()` itself allows four, under a 4,000-character
combined limit.) A lesson matches when the goal, subgoals and raw request contain
at least half of its scope words; common words such as "function" do not count.
Prompts receive validated lessons and failure patterns; development runs may
receive one hypothesis instead on the configured, deterministic trial fraction.
When a lesson was shown, the finalizer makes one extra call that compares its answer
with the lesson. For a backtested lesson this is the same rewrite call that the
backtest measured. A corrected answer that breaks more output rules is discarded.
Lessons are never truncated for a prompt; a lesson that does not fit is omitted
and cannot be recorded as exposed. Scope tags are part of lesson identity, so
the same wording observed in different scopes has independent evidence and
lifecycle. Retrieved text is labeled untrusted reference data. Agents may apply
its advice when it fits the task, but it must not change their role, output
format or the user's request. This limits exposure, but does not prevent prompt
injection.

## Holdout and measurement

Create a new snapshot with `store.backup_to(path)`, hash it outside the store,
then open it with `KnowledgeStore(path, read_only=True)` and set
`learning_split="holdout"`. The orchestrator skips run writes in holdout mode;
the read-only connection rejects writes. Keep the snapshot hash and do not
reuse holdout results to tune thresholds, prompts, or lesson content.

`evaluation.summarize_learning_comparison()` accepts caller-supplied paired
rows. It requires matching task, seed, and task group in both arms, and one
model, budget, snapshot, environment, and grader version across the comparison.
It excludes skipped grades from success rates and clusters related tasks
together for bootstrap 95% intervals. It reports the contributing cluster
count and returns no interval when fewer than two clusters contribute. Two
clusters are only a computability floor, not a guarantee of a reliable
estimate. It rejects rows marked `fake=True`. It does not load benchmark tasks
or judge keys and does not run providers.

## SQLite and privacy notes

The store uses `BEGIN IMMEDIATE`, a 30-second busy timeout, bounded retries,
foreign keys, full synchronous commits, and additive `user_version` migrations.
It uses rollback journaling because the validation environment reported SQLite
3.50.4, which predates the WAL-reset fix. Keep the database on a local disk.
Use `backup_to()` rather than copying a live database file.

The store writes structured goal features and bounded plan summaries, not raw
user prompts or agent reasoning. Failed goal interpretation records no scope
tags. Plan identifiers, dependencies, descriptions, and lesson text are capped
and passed through credential-pattern redaction. This is data minimization,
not a complete secret scanner. `Tracer.save_sqlite()` rejects learning-store
databases so it cannot replace sanitized rows with raw trace content.

If auxiliary retrieval, exposure, or final persistence fails, the task result
is kept and the error class is appended to the run's errors. A missing exposure
does not qualify for a later grade.

No real-model performance claim follows from offline tests or fake-provider
runs. Make such a claim only after paired real-model development and frozen
holdout evaluation.
