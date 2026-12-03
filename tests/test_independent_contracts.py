"""Independent, offline contract tests. Expected results predate the first run."""
import copy
import json
import logging

import pytest
from pydantic import ValidationError

from core.state import (
    AgentState, ControlDecision, Critique, ExecutionResult, Memory, Plan,
    Reflection, Step, StepResult, extract_json,
)
from goal_interpreter import GoalInterpreter
from goal_interpreter.providers.base import BaseLLMProvider
from goal_interpreter.schema import GoalInterpretation
from agents.planner import PlannerAgent
from agents.executor import ExecutorAgent
from agents.critic import CriticAgent
from agents.reflection import ReflectionAgent
from agents.memory_manager import MemoryManagerAgent
from agents.controller import ControllerAgent
from agents.factory import AgentFactory
from agents.debate import DebatePanel
from tracing.tracer import Tracer


@pytest.fixture(autouse=True)
def quiet_logs():
    old = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(old)


class ScriptProvider(BaseLLMProvider):
    """Fails locally if the runtime makes an unexpected additional call."""
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, system, user):
        assert isinstance(system, str) and isinstance(user, str)
        self.calls.append((system, user))
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, str) else json.dumps(value)


GOAL = {"goal": "Summarize the supplied incident", "success_criteria": ["Name the cause"]}
PLAN = {
    "steps": [{"id": "read", "description": "Read the evidence",
               "expected_outcome": "Name the cause"}],
    "rationale": "Use supplied evidence only", "estimated_complexity": 2,
}
EXECUTION = {
    "step_results": [{"step_id": "read", "status": "success",
                      "output": "A missing index caused the timeout."}],
    "overall_status": "success", "summary": "The cause was identified.",
}
CRITIQUE = {"score": 8, "weaknesses": [], "should_replan": False}
REFLECTION = {"lessons_learned": ["Check the query plan"], "confidence": 8}
MEMORY = {"lessons": ["Check the query plan"]}
CONTROL = {"action": "terminate", "reason": "Evidence is complete"}


def ready_state():
    return AgentState.initial("The query timed out because an index was missing.",
                              GoalInterpretation(**GOAL)).model_copy(update={
        "current_plan": Plan(**PLAN), "execution_result": ExecutionResult(**EXECUTION),
        "critique": Critique(**CRITIQUE), "reflection": Reflection(**REFLECTION),
    })


# These are distinct string-lexer hazards, not copies of one payload.
STRINGS = [
    "ordinary answer", "comma before brace ,}", "comma before bracket ,]",
    "numeric label {1: remains text}", "array fragment [1,]",
    'quote "inside" answer', "backslash \\ path", "line one\nline two",
    "tab\tseparated", "Unicode café 日本語", "emoji \U0001f331",
    "```python\nprint('answer')\n```", "```json\n{\"nested\": true}\n```",
    "fence ``` in the middle", "braces {left} and [right]",
    'escaped JSON {"a": "b,}"}', "null true false are words", "",
]


@pytest.mark.parametrize("answer", STRINGS)
@pytest.mark.parametrize("fenced", [False, True], ids=["plain", "outer-fence"])
def test_json_string_values_survive_extraction(answer, fenced):
    payload = {"answer": answer, "nested": {"copy": answer}, "list": [answer]}
    raw = json.dumps(payload, ensure_ascii=False)
    if fenced:
        raw = "```json\n" + raw + "\n```"
    assert json.loads(extract_json(raw)) == payload


MALFORMED = [
    '{"goal": "plausible",', '{"goal":"plausible","complexity":99}',
    '{"goal":"plausible","uncertainty":-1}', '{"goal":"plausible",}',
    '{goal:"plausible"}', '{"goal": "plausible"} trailing garbage',
    '{"goal": "plausible"} {"second": true}', '{"goal":"plausible","x":[1,]}',
    '{"goal":"plausible","subgoals":42}', '{"goal":"plausible","goal":',
]


@pytest.mark.parametrize("raw", MALFORMED)
def test_interpreter_does_not_invent_valid_goal_from_invalid_response(raw):
    with pytest.raises((ValueError, ValidationError)):
        GoalInterpreter(ScriptProvider([raw])).interpret("Summarize the incident")


@pytest.mark.parametrize("answer", STRINGS)
def test_goal_interpreter_preserves_goal_text(answer):
    # Empty goal is tested as a plain JSON string above, not as a valid goal.
    goal = answer or "An explicitly nonempty goal"
    response = "```json\n" + json.dumps({"goal": goal}) + "\n```"
    assert GoalInterpreter(ScriptProvider([response])).interpret("Explain").goal == goal


MODELS = [
    (Plan, PLAN), (ExecutionResult, EXECUTION), (Critique, CRITIQUE),
    (Reflection, REFLECTION), (Memory, MEMORY), (ControlDecision, CONTROL),
]


@pytest.mark.parametrize("model,payload", MODELS, ids=lambda x: getattr(x, "__name__", None))
@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), -float("inf")])
def test_confidence_rejects_nonfinite_and_out_of_bounds(model, payload, bad):
    with pytest.raises(ValidationError):
        model.model_validate({**payload, "agent_confidence": bad})


@pytest.mark.parametrize("model,payload", MODELS, ids=lambda x: getattr(x, "__name__", None))
@pytest.mark.parametrize("boundary", [0.0, 1.0])
def test_confidence_accepts_closed_boundaries(model, payload, boundary):
    assert model.model_validate({**payload, "agent_confidence": boundary}).agent_confidence == boundary


BAD_FIELDS = [
    (GoalInterpretation, GOAL, "complexity", 0),
    (GoalInterpretation, GOAL, "complexity", 11),
    (GoalInterpretation, GOAL, "uncertainty", -1),
    (GoalInterpretation, GOAL, "uncertainty", 11),
    (GoalInterpretation, GOAL, "subgoals", "not a list"),
    (GoalInterpretation, GOAL, "success_criteria", [None]),
    (Plan, PLAN, "estimated_complexity", 0),
    (Plan, PLAN, "estimated_complexity", 11),
    (Plan, PLAN, "steps", None),
    (Plan, PLAN, "steps", [{"id": "missing-fields"}]),
    (ExecutionResult, EXECUTION, "overall_status", "done"),
    (ExecutionResult, EXECUTION, "step_results", [None]),
    (ExecutionResult, EXECUTION, "blockers", "timeout"),
    (Critique, CRITIQUE, "score", -1),
    (Critique, CRITIQUE, "score", 11),
    (Critique, CRITIQUE, "root_causes", [False]),
    (Reflection, REFLECTION, "confidence", -1),
    (Reflection, REFLECTION, "confidence", 11),
    (Memory, MEMORY, "entries", [{"pattern": "x", "outcome": "partial", "last_iteration": 0}]),
    (ControlDecision, CONTROL, "action", "abort"),
    (ControlDecision, CONTROL, "action", ""),
    (ControlDecision, CONTROL, "specialist_type", []),
    (StepResult, EXECUTION["step_results"][0], "status", "done"),
    (StepResult, EXECUTION["step_results"][0], "output", None),
]


@pytest.mark.parametrize("model,payload,key,value", BAD_FIELDS)
def test_schema_rejects_structurally_invalid_payload(model, payload, key, value):
    with pytest.raises(ValidationError):
        model.model_validate({**payload, key: value})


MUTABLE_FIELDS = [
    (GoalInterpretation, GOAL, "subgoals"), (GoalInterpretation, GOAL, "assumptions"),
    (GoalInterpretation, GOAL, "success_criteria"), (Plan, PLAN, "avoids"),
    (Step, PLAN["steps"][0], "dependencies"), (ExecutionResult, EXECUTION, "blockers"),
    (StepResult, EXECUTION["step_results"][0], "issues"), (Critique, CRITIQUE, "strengths"),
    (Critique, CRITIQUE, "suggestions"), (Reflection, REFLECTION, "strategy_updates"),
    (Reflection, REFLECTION, "patterns_identified"), (Memory, MEMORY, "failed_strategies"),
    (Memory, MEMORY, "successful_patterns"), (Memory, MEMORY, "entries"),
]


@pytest.mark.parametrize("model,payload,field", MUTABLE_FIELDS)
def test_mutable_model_defaults_are_per_instance(model, payload, field):
    data = {k: v for k, v in payload.items() if k != field}
    first, second = model(**copy.deepcopy(data)), model(**copy.deepcopy(data))
    getattr(first, field).append("sentinel")
    assert getattr(second, field) == []


AGENTS = [
    ("planner", PlannerAgent, PLAN, "current_plan"),
    ("executor", ExecutorAgent, EXECUTION, "execution_result"),
    ("critic", CriticAgent, CRITIQUE, "critique"),
    ("reflection", ReflectionAgent, REFLECTION, "reflection"),
    ("memory_manager", MemoryManagerAgent, MEMORY, "memory"),
    ("controller", ControllerAgent, CONTROL, "control_signal"),
] + [(f"specialist:{domain}",
      lambda provider, domain=domain: AgentFactory(provider).create_by_type(domain),
      EXECUTION, "execution_result")
     for domain in ["research", "math", "code", "retrieval", "debugging", "security", "optimization"]]


@pytest.mark.parametrize("name,constructor,payload,field", AGENTS, ids=[a[0] for a in AGENTS])
@pytest.mark.parametrize("raw", ["not JSON", '{"unfinished":', "[]", '{"agent_confidence":2}'])
def test_every_agent_records_parse_failure_as_unsuccessful_span(name, constructor, payload, field, raw):
    tracer = Tracer()
    before = ready_state()
    after = constructor(ScriptProvider([raw])).run(before, tracer)
    tracer.close_iteration(0, [name], "terminate")
    entries = tracer.build().iterations[0].entries
    assert len(entries) == 1, "The failed attempt must remain observable"
    assert entries[0].success is False, "Parse failure is not successful execution"
    assert entries[0].error or "PARSE_ERROR" in entries[0].reasoning
    assert after.confidence_history[0][name] <= 0.3
    assert any(t.agent == name for t in after.trace)
    assert before.model_dump() == ready_state().model_dump(), "Agent must not mutate caller state"


@pytest.mark.parametrize("name,constructor,payload,field", AGENTS, ids=[a[0] for a in AGENTS])
def test_every_agent_reports_its_own_confidence_and_reasoning(name, constructor, payload, field):
    response = {**payload, "agent_confidence": 0.83, "reasoning": f"{name} evidence"}
    tracer = Tracer()
    state = constructor(ScriptProvider([response])).run(ready_state(), tracer)
    tracer.close_iteration(0, [name], "terminate")
    entry = tracer.build().iterations[0].entries[0]
    assert entry.success is True
    assert entry.confidence == 0.83
    assert entry.reasoning == f"{name} evidence"
    assert state.confidence_history[0][name] == 0.83
    assert getattr(state, field).agent_confidence == 0.83


@pytest.mark.parametrize("name,constructor,payload,field", AGENTS[:6], ids=[a[0] for a in AGENTS[:6]])
def test_debate_serializes_declared_output_field(name, constructor, payload, field):
    provider = ScriptProvider([{**payload, "agent_confidence": .8},
                               {**payload, "agent_confidence": .8}])
    state = ready_state()
    before = state.model_dump()
    result = DebatePanel([constructor(provider), constructor(provider)], threshold=1).run(state, "review")
    assert len(result.panelist_outputs) == 2
    expected = getattr(ready_state(), field).__class__.model_validate(
        {**payload, "agent_confidence": .8}
    ).model_dump()
    for output in result.panelist_outputs:
        parsed = json.loads(output.output_json)
        for key, value in expected.items():
            assert parsed[key] == value, f"{name} panel serialized the wrong state field"
    assert state.model_dump() == before
