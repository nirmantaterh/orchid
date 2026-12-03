"""End-to-end state-transition tests using only the generate(system,user) API."""
import copy
import importlib
import json
import logging
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from core.orchestrator import Orchestrator
from core.state import ControlDecision, Critique, ExecutionResult
from evaluation.metrics import compute_metrics
from goal_interpreter.providers.base import BaseLLMProvider
from tests.test_independent_contracts import (
    CONTROL,
    CRITIQUE,
    EXECUTION,
    GOAL,
    MEMORY,
    PLAN,
    REFLECTION,
    ScriptProvider,
    ready_state,
)
from tracing.tracer import Tracer


@pytest.fixture(autouse=True)
def quiet_logs():
    old = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(old)


class RoutingProvider(BaseLLMProvider):
    """Dispatch by public prompt role, keeping retries on the same role."""
    def __init__(self, *, status="partial", score=5, action="terminate",
                 specialist="debugging", broken=None):
        self.status, self.score, self.action = status, score, action
        self.specialist, self.broken = specialist, broken
        self.calls = []
        self.counts = {}

    def generate(self, system, user):
        lower = system.lower()
        if "specialist" in lower and ("you are a " in lower or "you are an " in lower):
            role = "specialist"
        elif "you are a strategic planner" in lower:
            role = "planner"
        elif "you are an executor" in lower:
            role = "executor"
        elif "you are a critic" in lower:
            role = "critic"
        elif "you are a reflection" in lower:
            role = "reflection"
        elif "you are a memory manager" in lower:
            role = "memory"
        elif "you are the controller" in lower:
            role = "controller"
        else:
            role = "goal"
        self.calls.append((role, system, user))
        self.counts[role] = self.counts.get(role, 0) + 1
        assert len(self.calls) <= 80, "Run exceeded the offline test's emergency call bound"
        if role == self.broken:
            return '{"broken":'
        execution = copy.deepcopy(EXECUTION)
        execution["overall_status"] = self.status
        execution["step_results"][0]["status"] = self.status
        payloads = {
            "goal": GOAL, "planner": PLAN, "executor": execution,
            "critic": {**CRITIQUE, "score": self.score},
            "reflection": REFLECTION, "memory": MEMORY,
            "controller": {**CONTROL, "action": self.action,
                           "specialist_type": self.specialist if self.action == "specialist" else None},
            "specialist": {**EXECUTION, "summary": "SPECIALIST_RESOLUTION_791"},
        }
        return json.dumps(payloads[role])


@pytest.mark.parametrize("value", [0, -1, -100, True, False, 1.5, "2", None, float("inf")])
def test_max_iterations_requires_positive_strict_integer(value):
    with pytest.raises(ValueError):
        Orchestrator(ScriptProvider([]), max_iterations=value)


@pytest.mark.parametrize("setting", ["debate_threshold", "approval_threshold"])
@pytest.mark.parametrize("value", [-.01, 1.01, float("nan"), float("inf"), -float("inf"), None])
def test_threshold_settings_reject_invalid_values(setting, value):
    with pytest.raises(ValueError):
        Orchestrator(ScriptProvider([]), **{setting: value})


@pytest.mark.parametrize("value", ["", " ", "\n\t", None, 7, [], {"goal": "x"}])
def test_run_rejects_empty_or_nonstring_input_before_provider_call(value):
    provider = ScriptProvider([])
    with pytest.raises(ValueError):
        Orchestrator(provider).run(value)
    assert provider.calls == []


@pytest.mark.parametrize("status", ["success", "partial", "failure"])
@pytest.mark.parametrize("score", [0, 5, 6, 10])
def test_termination_outcome_requires_actual_execution_success(status, score):
    provider = RoutingProvider(status=status, score=score)
    state, tracer = Orchestrator(provider, max_iterations=2, enable_debate=False).run("Find the cause")
    expected = "succeeded" if status == "success" and score >= 6 else "failed"
    assert state.outcome == expected
    assert isinstance(state.stop_reason, str) and state.stop_reason.strip()
    assert state.execution_result.overall_status == status
    assert state.final_output == EXECUTION["step_results"][-1]["output"]
    assert len(state.history) == 1
    assert tracer.build().total_iterations == 1
    assert compute_metrics(state).task_success is (expected == "succeeded")


@pytest.mark.parametrize("action", ["continue", "replan"])
@pytest.mark.parametrize("limit", [1, 2, 3])
def test_iteration_exhaustion_preserves_last_results(action, limit):
    provider = RoutingProvider(action=action)
    state, tracer = Orchestrator(provider, max_iterations=limit, enable_debate=False).run("Find the cause")
    assert state.outcome == "iteration_limit"
    assert len(state.history) == limit
    assert state.execution_result is not None, "Do not clear the final result when stopping"
    assert state.critique.score == 5
    assert state.final_output == EXECUTION["step_results"][-1]["output"]
    assert state.history[-1].execution_result == state.execution_result
    assert tracer.build().total_iterations == limit
    assert not compute_metrics(state).task_success


@pytest.mark.parametrize("chosen", ["continue", "replan", "terminate"])
def test_effective_human_action_is_saved_before_history(chosen):
    provider = RoutingProvider(action="terminate")
    choices = []

    def approve(state, proposed):
        choices.append(proposed)
        return chosen if len(choices) == 1 else "terminate"

    state, tracer = Orchestrator(provider, max_iterations=2, enable_debate=False,
                                 approver=approve).run("Find the cause")
    assert state.history[0].control_decision.action == chosen
    assert tracer.build().iterations[0].control_decision == chosen
    if chosen != "terminate":
        assert state.human_overrides
        assert len(state.history) == 2
        controller_prompts = [u for role, _, u in provider.calls if role == "controller"]
        assert chosen in controller_prompts[-1]


def test_replan_retains_previous_plan_and_critique_in_state_and_prompt():
    state = ready_state().model_copy(update={
        "control_signal": ControlDecision(action="replan", reason="Wrong approach")
    })
    next_state = state.save_iteration().next_iteration(keep_plan=False)
    assert next_state.current_plan is None
    assert next_state.critique is None
    assert next_state.previous_plan == state.current_plan
    assert next_state.previous_critique == state.critique
    provider = ScriptProvider([PLAN])
    from agents.planner import PlannerAgent
    PlannerAgent(provider).run(next_state)
    prompt = provider.calls[0][1]
    assert PLAN["rationale"] in prompt
    assert "8" in prompt


@pytest.mark.parametrize("domain", ["research", "math", "code", "retrieval", "debugging", "security", "optimization"])
def test_specialist_resolution_survives_and_reaches_next_executor(domain):
    provider = RoutingProvider(action="specialist", specialist=domain)
    state, tracer = Orchestrator(provider, max_iterations=2, enable_debate=False).run("Find the cause")
    assert state.specialist_results
    assert state.specialist_results[0].summary == "SPECIALIST_RESOLUTION_791"
    executor_prompts = [u for role, _, u in provider.calls if role == "executor"]
    assert len(executor_prompts) == 2
    assert "SPECIALIST_RESOLUTION_791" in executor_prompts[1]
    trace = tracer.build()
    entries = [e for it in trace.iterations for e in it.entries]
    assert any(e.agent_name == f"specialist:{domain}" and e.success for e in entries)


@pytest.mark.parametrize("broken", ["planner", "executor", "critic", "reflection", "memory", "controller"])
def test_malformed_stage_cannot_produce_stale_success(broken):
    provider = RoutingProvider(status="success", score=10, broken=broken)
    state, tracer = Orchestrator(provider, max_iterations=2, enable_debate=False).run("Find the cause")
    assert state.outcome != "succeeded", f"{broken} failed but the run claimed success"
    assert not compute_metrics(state).task_success
    entries = [e for it in tracer.build().iterations for e in it.entries]
    name = "memory_manager" if broken == "memory" else broken
    failures = [e for e in entries if e.agent_name == name and not e.success]
    assert failures, "Malformed responses must remain visible as unsuccessful spans"


@pytest.mark.parametrize("status", ["success", "partial", "failure"])
@pytest.mark.parametrize("score", [5, 6, 10])
@pytest.mark.parametrize("outcome", ["succeeded", "iteration_limit", "failed"])
def test_legacy_task_success_is_self_assessed_not_just_terminate(status, score, outcome):
    execution = copy.deepcopy(EXECUTION)
    execution["overall_status"] = status
    execution["step_results"][0]["status"] = status
    state = ready_state().model_copy(update={
        "execution_result": ExecutionResult(**execution),
        "critique": Critique(score=score),
        "control_signal": ControlDecision(**CONTROL),
        "outcome": outcome,
    }).save_iteration()
    expected = status == "success" and score >= 6 and outcome == "succeeded"
    assert compute_metrics(state).task_success is expected


def test_metrics_does_not_reuse_prior_cycle_successful_critique():
    state = ready_state().save_iteration().next_iteration(keep_plan=True)
    state = state.model_copy(update={
        "execution_result": ExecutionResult(**EXECUTION), "critique": None,
        "outcome": "failed", "control_signal": ControlDecision(**CONTROL),
    }).save_iteration()
    assert not compute_metrics(state).task_success


@pytest.mark.parametrize("outputs,summary,expected", [
    (["first", "actual final"], "summary", "actual final"),
    (["first", ""], "summary", "summary"),
    (["first", "   \n"], "summary", "summary"),
])
def test_final_output_is_final_step_answer_with_summary_fallback(outputs, summary, expected):
    payload = {**EXECUTION, "summary": summary,
               "step_results": [{"step_id": str(i), "status": "success", "output": out}
                                for i, out in enumerate(outputs)]}
    state = ready_state().model_copy(update={"execution_result": ExecutionResult(**payload)})
    assert state.final_output == expected


def test_initial_state_has_explicit_running_outcome_and_no_answer():
    from core.state import AgentState
    from goal_interpreter.schema import GoalInterpretation
    state = AgentState.initial("Find cause", GoalInterpretation(**GOAL))
    assert state.outcome == "running"
    assert state.final_output == ""
    assert isinstance(state.stop_reason, str)
    assert state.specialist_results == []


def test_sqlite_saving_same_run_twice_is_idempotent(tmp_path):
    tracer = Tracer(run_id="independent-idempotence")
    with tracer.agent_span("executor", "input", 0) as span:
        span.output_summary = "answer"
        span.token_usage = 17
    tracer.close_iteration(0, ["executor"], "terminate")
    path = tmp_path / "trace.sqlite"
    tracer.save_sqlite(path)
    tracer.save_sqlite(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM agent_entries").fetchone()[0] == 1


def test_trace_json_roundtrip_preserves_failed_spans(tmp_path):
    tracer = Tracer(run_id="independent-failure")
    with pytest.raises(RuntimeError, match="offline failure"):
        with tracer.agent_span("executor", "input", 0):
            raise RuntimeError("offline failure")
    tracer.close_iteration(0, ["executor"], "terminate")
    path = tmp_path / "trace.json"
    tracer.save_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["iterations"][0]["entries"][0]["success"] is False
    assert "offline failure" in data["iterations"][0]["entries"][0]["error"]


def test_sqlite_multiple_run_ids_do_not_replace_each_other(tmp_path):
    path = tmp_path / "runs.sqlite"
    for run_id in ["first", "second"]:
        tracer = Tracer(run_id=run_id)
        with tracer.agent_span("planner", "input", 0):
            pass
        tracer.close_iteration(0, ["planner"], "terminate")
        tracer.save_sqlite(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM agent_entries").fetchone()[0] == 2


def test_run_limits_defaults_are_public_and_accepted():
    runtime = importlib.import_module("goal_interpreter.providers.runtime")
    limits = runtime.RunLimits()
    expected = dict(max_calls=100, max_tokens=100000, max_seconds=300,
                    max_prompt_chars=100000, max_output_chars=100000, max_retries=2)
    for key, value in expected.items():
        assert getattr(limits, key) == value
    state, _ = Orchestrator(RoutingProvider(), limits=limits, enable_debate=False).run("Find cause")
    assert state.outcome == "failed"


@pytest.mark.parametrize("key,value", [
    ("max_calls", 0), ("max_calls", -1), ("max_tokens", 0),
    ("max_seconds", 0), ("max_seconds", float("nan")), ("max_seconds", float("inf")),
    ("max_prompt_chars", 0), ("max_output_chars", 0), ("max_retries", -1),
])
def test_run_limits_reject_invalid_budget_settings(key, value):
    runtime = importlib.import_module("goal_interpreter.providers.runtime")
    with pytest.raises(ValueError):
        runtime.RunLimits(**{key: value})


@pytest.mark.parametrize("max_calls", [1, 2, 4])
def test_call_budget_is_enforced_at_provider_boundary(max_calls):
    runtime = importlib.import_module("goal_interpreter.providers.runtime")
    provider = RoutingProvider()
    state, _ = Orchestrator(provider, enable_debate=False,
                            limits=runtime.RunLimits(max_calls=max_calls)).run("Find cause")
    assert len(provider.calls) <= max_calls
    assert state.outcome == "budget_exhausted"
    assert state.stop_reason
    assert not compute_metrics(state).task_success


@pytest.mark.parametrize("provider_kind", ["openai", "anthropic"])
@pytest.mark.parametrize("answer", ["A complete answer", "Unicode 日本語", "```python\nx = 1\n```"])
def test_provider_adapters_use_mock_clients_without_outbound(monkeypatch, provider_kind, answer):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if provider_kind == "openai":
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7),
                choices=[SimpleNamespace(finish_reason="stop",
                                         message=SimpleNamespace(content=answer))],
            )
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=5, output_tokens=7),
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=answer)],
        )

    if provider_kind == "openai":
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_client))
        from goal_interpreter.providers.openai import OpenAIProvider
        provider = OpenAIProvider("offline-not-a-key", model="offline-model")
    else:
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=create))
        monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **kw: fake_client))
        from goal_interpreter.providers.anthropic import AnthropicProvider
        provider = AnthropicProvider("offline-not-a-key", model="offline-model")
    assert provider.generate("system instruction", "user evidence") == answer
    assert len(calls) == 1
    assert calls[0]["model"] == "offline-model"
    if provider_kind == "openai":
        assert calls[0]["messages"] == [{"role": "system", "content": "system instruction"},
                                        {"role": "user", "content": "user evidence"}]
    else:
        assert calls[0]["system"] == "system instruction"
        assert calls[0]["messages"] == [{"role": "user", "content": "user evidence"}]
