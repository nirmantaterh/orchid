"""Resource and transport contracts. All endpoints are replaced with local doubles."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from core.orchestrator import Orchestrator
from examples.offline_usage import DemoProvider
from goal_interpreter.providers.base import BaseLLMProvider
from goal_interpreter.providers.runtime import (
    BudgetExceeded,
    ManagedProvider,
    ProviderResponseError,
    RunLimits,
    estimate_tokens,
    is_transient,
)


class Scripted(BaseLLMProvider):
    def __init__(self, replies, usage=None):
        self.replies = iter(replies)
        self.usage = usage
        self.calls = []

    def generate(self, system, user):
        return self.generate_bounded(system, user, timeout=1, max_output_tokens=1)

    def generate_bounded(self, system, user, **bounds):
        self.calls.append(bounds)
        self.last_usage = self.usage
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.mark.parametrize("field,bad", [
    ("max_calls", 0), ("max_calls", -1), ("max_calls", True), ("max_calls", 1.5),
    ("max_tokens", 0), ("max_tokens", -1), ("max_tokens", False),
    ("max_seconds", 0), ("max_seconds", -0.1), ("max_seconds", float("inf")),
    ("max_seconds", float("nan")), ("max_seconds", True),
    ("max_prompt_chars", 0), ("max_prompt_chars", "100"),
    ("max_output_chars", 0), ("max_output_chars", False),
    ("max_retries", -1), ("max_retries", 11), ("max_retries", 0.5),
])
def test_invalid_run_limits(field, bad):
    with pytest.raises(ValueError):
        RunLimits(**{field: bad})


@pytest.mark.parametrize("failure", [
    TimeoutError(), ConnectionError(), ValueError(), RuntimeError(),
    PermissionError(), ProviderResponseError(),
])
def test_transport_retry_classification(failure):
    assert is_transient(failure) == isinstance(failure, (TimeoutError, ConnectionError))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 409, 422, 429, 500, 502, 503, 504])
def test_http_retry_classification(status):
    error = RuntimeError("untrusted response text")
    error.status_code = status
    assert is_transient(error) == (status in (408, 409, 429, 500, 502, 503, 504))


@pytest.mark.parametrize("retries", [0, 1, 2, 4])
@pytest.mark.parametrize("error_type", [TimeoutError, ConnectionError])
def test_retry_limit_counts_each_failed_attempt(retries, error_type):
    inner = Scripted([error_type("temporary")] * (retries + 1))
    delays = []
    provider = ManagedProvider(inner, RunLimits(max_retries=retries), sleep=delays.append)
    with pytest.raises(error_type):
        provider.generate("system", "question")
    assert len(provider.records) == retries + 1
    assert len(delays) == retries
    assert all(not record.success for record in provider.records)


@pytest.mark.parametrize("reply", ["", " ", "\n", None, 42, [], {}])
def test_empty_and_nontext_responses_are_not_successful(reply):
    provider = ManagedProvider(Scripted([reply]), RunLimits())
    with pytest.raises(ProviderResponseError):
        provider.generate("system", "user")
    assert len(provider.records) == 1
    assert not provider.records[0].success


@pytest.mark.parametrize("usage", [
    None, {}, {"input_tokens": -1, "output_tokens": 2},
    {"input_tokens": True, "output_tokens": 2},
    {"input_tokens": 2}, {"input_tokens": 1.5, "output_tokens": 2},
])
def test_invalid_usage_metadata_is_explicitly_estimated(usage):
    provider = ManagedProvider(Scripted(["answer"], usage), RunLimits())
    assert provider.generate("system", "user") == "answer"
    assert provider.records[0].estimated
    assert provider.total_tokens == estimate_tokens("systemuser") + estimate_tokens("answer")


@pytest.mark.parametrize("usage", [
    {"input_tokens": 0, "output_tokens": 0},
    {"input_tokens": 12, "output_tokens": 7},
    {"input_tokens": 1000, "output_tokens": 300},
])
def test_measured_usage_is_not_replaced_by_character_estimates(usage):
    provider = ManagedProvider(Scripted(["answer"], usage), RunLimits())
    provider.generate("system", "user")
    assert not provider.records[0].estimated
    assert provider.total_tokens == sum(usage.values())


@pytest.mark.parametrize("max_calls", [1, 2, 5])
def test_call_limit_prevents_next_attempt(max_calls):
    provider = ManagedProvider(Scripted(["answer"] * (max_calls + 1)),
                               RunLimits(max_calls=max_calls))
    for _ in range(max_calls):
        provider.generate("s", "u")
    with pytest.raises(BudgetExceeded, match="call"):
        provider.generate("s", "u")
    assert len(provider.inner.calls) == max_calls


def test_retry_cannot_bypass_call_budget():
    inner = Scripted([TimeoutError(), "should not be called"])
    provider = ManagedProvider(inner, RunLimits(max_calls=1), sleep=lambda _: None)
    with pytest.raises(BudgetExceeded):
        provider.generate("s", "u")
    assert len(inner.calls) == 1


def test_prompt_limit_rejects_before_model_call():
    inner = Scripted(["no"])
    provider = ManagedProvider(inner, RunLimits(max_prompt_chars=5))
    with pytest.raises(BudgetExceeded, match="Prompt"):
        provider.generate("123", "456")
    assert not inner.calls


def test_response_limit_records_failed_attempt():
    provider = ManagedProvider(Scripted(["123456"]), RunLimits(max_output_chars=5))
    with pytest.raises(BudgetExceeded, match="Response"):
        provider.generate("s", "u")
    assert not provider.records[0].success


def test_reported_usage_overrun_never_delivers_answer():
    provider = ManagedProvider(
        Scripted(["answer"], {"input_tokens": 5, "output_tokens": 50}),
        RunLimits(max_tokens=20),
    )
    with pytest.raises(BudgetExceeded, match="Token|token"):
        provider.generate("s", "u")
    assert not provider.records[0].success
    assert provider.total_tokens == 55


def test_remaining_budget_is_forwarded_to_supported_provider():
    inner = Scripted(["ok"])
    provider = ManagedProvider(inner, RunLimits(max_tokens=10, max_seconds=4),
                               clock=lambda: 0.0)
    provider.generate("s", "u")
    assert inner.calls[0] == {"timeout": 4.0, "max_output_tokens": 9}


def test_expired_deadline_makes_no_request():
    now = [0.0]
    inner = Scripted(["no"])
    provider = ManagedProvider(inner, RunLimits(max_seconds=1), clock=lambda: now[0])
    now[0] = 1.0
    with pytest.raises(BudgetExceeded, match="time"):
        provider.generate("s", "u")
    assert not inner.calls


def test_late_result_is_not_success_even_for_custom_provider():
    now = [0.0]

    class Slow(Scripted):
        def generate_bounded(self, *args, **kwargs):
            now[0] = 2.0
            return super().generate_bounded(*args, **kwargs)

    provider = ManagedProvider(Slow(["late"]), RunLimits(max_seconds=1),
                               clock=lambda: now[0])
    with pytest.raises(BudgetExceeded):
        provider.generate("s", "u")
    assert not provider.records[0].success


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 6])
def test_orchestrator_preserves_partial_cycle_at_each_call_boundary(limit):
    state, tracer = Orchestrator(
        DemoProvider(), enable_debate=False, limits=RunLimits(max_calls=limit)
    ).run("Explain a health check")
    assert state.outcome == "budget_exhausted"
    assert len(tracer.build().model_calls) == limit
    if limit >= 3:
        assert state.execution_result is not None
        assert state.final_output
    assert state.control_signal.action == "terminate"


@pytest.mark.parametrize("repeats", [2, 5, 20])
def test_repeated_runs_have_independent_accounting_and_state(repeats):
    orch = Orchestrator(DemoProvider(), enable_debate=False)
    previous = None
    for _ in range(repeats):
        state, tracer = orch.run("Explain a health check")
        trace = tracer.build()
        assert state.outcome == "succeeded"
        assert len(state.history) == 1
        assert len(trace.model_calls) == 7
        if previous is not None:
            assert trace.run_id != previous
        previous = trace.run_id


def test_overlapping_run_is_rejected_without_corrupting_active_run():
    entered, release = threading.Event(), threading.Event()

    class Blocking(DemoProvider):
        def generate(self, system, user):
            if not entered.is_set():
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("test synchronization deadline")
            return super().generate(system, user)

    orch = Orchestrator(Blocking(), enable_debate=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(orch.run, "Explain")
        assert entered.wait(5)
        try:
            with pytest.raises(RuntimeError, match="active run"):
                orch.run("overlapping")
        finally:
            release.set()
        assert first.result(timeout=5)[0].outcome == "succeeded"
    assert orch.run("Explain again")[0].outcome == "succeeded"


def test_unknown_backend_error_message_is_not_copied_into_state():
    class Failing(BaseLLMProvider):
        def generate(self, system, user):
            raise RuntimeError("sensitive-example-do-not-log")
    state, tracer = Orchestrator(Failing()).run("Explain")
    assert state.outcome == "failed"
    assert "sensitive-example" not in state.model_dump_json()
    # Span errors preserve only the class, not arbitrary provider text.
    assert tracer.build().model_calls[0]["error"] == "RuntimeError"
