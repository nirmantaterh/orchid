"""Fault injection across a whole Orchestrator run backed by a real KnowledgeStore.

Hypothesis draws, for every provider call, one of: a valid response, an empty
reply, malformed JSON, fenced JSON, JSON of the wrong shape, text carrying a
secret, or a raised exception. Whatever the sequence, a run must:

* return instead of raising, and end in a terminal outcome,
* leave exactly one finished experience row for the run,
* keep SQLite integrity intact,
* never persist the raw goal or any secret that the provider echoed back,
* be reproducible: the same fault script gives the same outcome and errors.

One test therefore covers the interpreter, planner, executor, critic,
reflection, controller, the runtime wrapper, stage recovery, output rules and
the store's persistence path together.
"""

import json
import sqlite3
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from core.orchestrator import Orchestrator
from goal_interpreter.providers.base import BaseLLMProvider
from tracing.knowledge_store import KnowledgeStore

GOAL = "RAW_GOAL_MARKER write a concise note about sqlite"
SECRET = "sk-LEAKED-SECRET-0123456789abcdef"  # gitleaks:allow (fake fixture)
TERMINAL = {"succeeded", "failed", "iteration_limit", "budget_exhausted"}


def _valid_responses() -> list[str]:
    return [
        json.dumps({"goal": "Write a concise note"}),
        json.dumps({
            "steps": [{"id": "1", "description": "Write the note",
                       "dependencies": [], "expected_outcome": "A note is ready"}],
            "rationale": "One clear step", "estimated_complexity": 1,
        }),
        json.dumps({
            "step_results": [{"step_id": "1", "status": "success",
                              "output": "The note", "issues": []}],
            "overall_status": "success", "summary": "Completed", "blockers": [],
        }),
        json.dumps({"score": 9}),
        json.dumps({"lessons_learned": ["Prefer concise notes"]}),
        json.dumps({"lessons": ["Prefer concise notes"]}),
        json.dumps({"action": "terminate", "reason": "Complete"}),
    ]


FAULTS = [
    "ok", "ok", "ok",  # weight toward valid replies so deep stages are reached
    "empty", "garbage", "truncated", "fenced", "wrong_shape", "secret_text",
    "raise_value", "raise_runtime", "raise_key",
]


class FaultyProvider(BaseLLMProvider):
    def __init__(self, script: list[str]) -> None:
        self.script = script
        self.calls = 0
        self.last_usage = None

    def generate(self, system: str, user: str) -> str:
        index = self.calls
        self.calls += 1
        fault = self.script[index % len(self.script)]
        valid = _valid_responses()[index % 7]
        if fault == "ok":
            return valid
        if fault == "empty":
            return ""
        if fault == "garbage":
            return "<<<not json at all>>>"
        if fault == "truncated":
            return valid[: max(1, len(valid) // 2)]
        if fault == "fenced":
            return f"```json\n{valid}\n```"
        if fault == "wrong_shape":
            return json.dumps(["unexpected", {"shape": 1}])
        if fault == "secret_text":
            return f"api_key={SECRET} {valid}"
        if fault == "raise_value":
            raise ValueError(f"provider failure {SECRET}")
        if fault == "raise_runtime":
            raise RuntimeError(f"provider failure {SECRET}")
        raise KeyError(SECRET)


def _run(script: list[str], iterations: int):
    with tempfile.TemporaryDirectory() as tmp:
        store = KnowledgeStore(Path(tmp) / "fault.sqlite")
        provider = FaultyProvider(script)
        state, tracer = Orchestrator(
            provider, max_iterations=iterations, enable_debate=False,
            knowledge_store=store, learning_split="development",
        ).run(GOAL)
        con = sqlite3.connect(store.path)
        try:
            dump = "\n".join(
                "\t".join(str(c) for c in row)
                for table in ("runs", "experiences", "lessons", "evidence")
                for row in con.execute(f"SELECT * FROM {table}")
            )
        finally:
            con.close()
        return state, tracer, store.list_experiences(), store.integrity_check(), dump, provider.calls


@settings(
    max_examples=60, deadline=None, derandomize=False,
    suppress_health_check=list(HealthCheck),
)
@given(
    script=st.lists(st.sampled_from(FAULTS), min_size=1, max_size=14),
    iterations=st.integers(min_value=1, max_value=3),
)
def test_runs_survive_any_provider_fault_script(script, iterations):
    state, tracer, experiences, integrity, dump, calls = _run(script, iterations)

    assert state.outcome in TERMINAL
    assert calls >= 1
    assert len(experiences) == 1, experiences
    assert experiences[0]["status"] in {"completed", "interrupted", "failed"}
    assert integrity == ["ok"]
    assert "RAW_GOAL_MARKER" not in dump
    assert SECRET not in dump
    assert SECRET not in " ".join(state.errors)

    # Same script, same behaviour: no hidden time or randomness in the run path.
    again, _, _, _, _, calls_again = _run(script, iterations)
    assert again.outcome == state.outcome
    assert again.errors == state.errors
    assert calls_again == calls
