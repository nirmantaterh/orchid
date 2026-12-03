"""A failed stage is replanned within the iteration bound, never reported as success."""

import pytest

from core.orchestrator import Orchestrator
from examples.offline_usage import DemoProvider


class FlakyExecutor(DemoProvider):
    def __init__(self, failures):
        self.failures = failures
        self.executor_calls = 0

    def generate(self, system, user):
        if "Executor" in system:
            self.executor_calls += 1
            if self.executor_calls <= self.failures:
                raise RuntimeError("sensitive-provider-text")
        return super().generate(system, user)


def test_single_stage_error_is_replanned_and_recovered():
    provider = FlakyExecutor(failures=1)
    state, tracer = Orchestrator(provider, max_iterations=3, enable_debate=False).run("Explain")
    assert state.outcome == "succeeded"
    assert state.terminal_status == "success"
    assert state.final_answer == state.final_output != ""
    assert len(state.history) == 2
    assert state.history[0].control_decision.action == "replan"
    assert state.errors == ["STAGE_ERROR: RuntimeError"]
    assert "sensitive-provider-text" not in state.model_dump_json()
    assert tracer.build().total_iterations == 2


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_persistent_stage_error_fails_at_the_iteration_bound(limit):
    provider = FlakyExecutor(failures=limit)
    state, _ = Orchestrator(provider, max_iterations=limit, enable_debate=False).run("Explain")
    assert state.outcome == "failed"
    assert state.terminal_status == "failed"
    assert len(state.history) == limit
    assert provider.executor_calls == limit
    assert state.final_output == ""
    assert state.stop_reason == "RuntimeError"


@pytest.mark.parametrize("outcome,status", [
    ("running", "running"), ("succeeded", "success"), ("failed", "failed"),
    ("iteration_limit", "exhausted"), ("budget_exhausted", "budget_exceeded"),
])
def test_terminal_status_vocabulary(outcome, status):
    state, _ = Orchestrator(DemoProvider(), enable_debate=False).run("Explain")
    assert state.model_copy(update={"outcome": outcome}).terminal_status == status
