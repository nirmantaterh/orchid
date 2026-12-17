"""Output-rule self-checks, the finalizer stage, and goal-interpreter recovery."""
import copy
import json
import logging

import pytest

from agents.finalizer import FinalizerAgent
from core.orchestrator import Orchestrator
from core.output_contract import OutputContract
from goal_interpreter import GoalInterpreter
from goal_interpreter.prompts import build_user_prompt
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

ANSWER_TASK = (
    "A box holds 7 red and 5 blue marbles. How many marbles are there?\n\n"
    "End your response with one final line in exactly this form:\nANSWER: <your answer>\n"
    "Put only the number or short answer after ANSWER:, not an explanation."
)
JSON_ARRAY_TASK = "List the colors red and blue as a JSON array. Output only JSON, no code fences or explanation."
JSON_OBJECT_TASK = 'Output only JSON with keys color="red", count=2.'
CODE_TASK = (
    "Write a python function add(a, b) that returns the sum.\n"
    "Return the complete function in a single ```python code block. Do not include example usage or tests."
)


@pytest.fixture(autouse=True)
def quiet_logs():
    old = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(old)


# --- deterministic output rules ---------------------------------------------

@pytest.mark.parametrize("request_text,response,ok", [
    (ANSWER_TASK, "Seven plus five.\nANSWER: 12", True),
    (ANSWER_TASK, "ANSWER: 12", True),
    (ANSWER_TASK, "There are 12 marbles.", False),
    (ANSWER_TASK, "12", False),
    (ANSWER_TASK, "ANSWER: there are twelve marbles because seven plus five is twelve", False),
    (ANSWER_TASK, "ANSWER: 12\nHope that helps.", False),
    (JSON_ARRAY_TASK, '["red", "blue"]', True),
    (JSON_ARRAY_TASK, '{"colors": ["red", "blue"]}', False),
    (JSON_ARRAY_TASK, '```json\n["red", "blue"]\n```', False),
    (JSON_ARRAY_TASK, 'Here: ["red", "blue"]', False),
    (JSON_OBJECT_TASK, '{"color": "red", "count": 2}', True),
    (JSON_OBJECT_TASK, '{"color": "red", "count": 2} done', False),
    (CODE_TASK, "```python\ndef add(a, b):\n    return a + b\n```", True),
    (CODE_TASK, "return a + b", False),
    (CODE_TASK, "```python\nreturn a + b\n```", False),
    (CODE_TASK, "```python\ndef add(a, b):\n    return a + b\n```\n```python\nprint(add(1, 2))\n```", False),
])
def test_output_rules_accept_only_compliant_responses(request_text, response, ok):
    assert (OutputContract.from_request(request_text).violations(response) == []) is ok


@pytest.mark.parametrize("request_text", [
    "Find the cause of the outage.", "Summarize the incident", "Explain how JSON encoding works.",
])
def test_requests_without_checkable_rules_impose_none(request_text):
    contract = OutputContract.from_request(request_text)
    assert not contract.checkable
    assert contract.violations("any text at all") == []


# --- finalizer --------------------------------------------------------------

def state_for(request_text, output):
    state = ready_state()
    execution = copy.deepcopy(EXECUTION)
    execution["step_results"][-1]["output"] = output
    from core.state import ExecutionResult
    return state.model_copy(update={
        "raw_input": request_text,
        "execution_result": ExecutionResult.model_validate(execution),
    })


def test_finalizer_repairs_a_rule_violation_once():
    provider = ScriptProvider(["12", "ANSWER: 12"])
    state = FinalizerAgent(provider).run(state_for(ANSWER_TASK, "12"))
    assert state.final_answer == "ANSWER: 12"
    assert state.output_violations == []
    assert len(provider.calls) == 2
    assert "Missing final line" in provider.calls[1][1]


def test_finalizer_keeps_violations_visible_when_repair_fails():
    provider = ScriptProvider(["12", "still 12"])
    state = FinalizerAgent(provider).run(state_for(ANSWER_TASK, "12"))
    assert state.output_violations
    assert len(provider.calls) == 2


def test_finalizer_makes_one_call_when_first_response_complies():
    provider = ScriptProvider(["ANSWER: 12"])
    state = FinalizerAgent(provider).run(state_for(ANSWER_TASK, "12"))
    assert state.final_answer == "ANSWER: 12" and len(provider.calls) == 1


def test_finalizer_is_skipped_without_format_instructions():
    assert not FinalizerAgent.applies(state_for("Find the cause of the outage.", "disk full"))
    assert FinalizerAgent.applies(state_for(ANSWER_TASK, "12"))
    no_result = state_for(ANSWER_TASK, "12").model_copy(update={"execution_result": None})
    assert not FinalizerAgent.applies(no_result)


# --- orchestrator integration -----------------------------------------------

class Router(BaseLLMProvider):
    def __init__(self, finals, goal_replies=None, critic_score=9):
        self.finals, self.goal_replies = list(finals), list(goal_replies or [])
        self.critic_score = critic_score
        self.roles = []

    def generate(self, system, user):
        lower = system.lower()
        role = next((name for marker, name in [
            ("you are the finalizer", "finalizer"), ("you are a strategic planner", "planner"),
            ("you are an executor", "executor"), ("you are a critic", "critic"),
            ("you are a reflection", "reflection"), ("you are a memory manager", "memory"),
            ("you are the controller", "controller"),
        ] if marker in lower), "goal")
        self.roles.append(role)
        assert len(self.roles) < 60
        if role == "finalizer":
            return self.finals.pop(0) if self.finals else "no answer line"
        if role == "goal" and self.goal_replies:
            return self.goal_replies.pop(0)
        execution = copy.deepcopy(EXECUTION)
        execution["step_results"][-1]["output"] = "12"
        payloads = {
            "goal": GOAL, "planner": PLAN, "executor": execution,
            "critic": {**CRITIQUE, "score": self.critic_score, "should_replan": False},
            "reflection": REFLECTION, "memory": MEMORY,
            "controller": {**CONTROL, "action": "terminate"},
        }
        return json.dumps(payloads[role])


def test_compliant_final_response_is_the_run_answer():
    state, _ = Orchestrator(Router(["ANSWER: 12"]), max_iterations=2, enable_debate=False).run(ANSWER_TASK)
    assert state.final_answer == "ANSWER: 12"
    assert state.outcome == "succeeded"


def test_rule_violation_caps_the_critique_and_blocks_success():
    provider = Router([])
    state, _ = Orchestrator(provider, max_iterations=1, enable_debate=False).run(ANSWER_TASK)
    assert state.output_violations
    assert state.history[-1].critique.score <= 4
    assert state.outcome != "succeeded"


def test_critic_sees_the_request_and_the_final_response():
    provider = Router(["ANSWER: 12"])
    calls = []
    original = provider.generate

    def spy(system, user):
        calls.append((system, user))
        return original(system, user)

    provider.generate = spy
    Orchestrator(provider, max_iterations=1, enable_debate=False).run(ANSWER_TASK)
    critic_user = next(u for s, u in calls if "You are a Critic" in s)
    assert "USER'S ORIGINAL REQUEST" in critic_user and "ANSWER: <your answer>" in critic_user
    assert "FINAL USER-VISIBLE RESPONSE" in critic_user and "ANSWER: 12" in critic_user


def test_plain_requests_make_no_finalizer_call():
    provider = Router([])
    Orchestrator(provider, max_iterations=1, enable_debate=False).run("Find the cause of the outage.")
    assert "finalizer" not in provider.roles


# --- per-agent parse repair -------------------------------------------------

def test_agent_parse_repair_is_opt_in_and_reports_errors_without_content():
    from agents.critic import CriticAgent
    from core.state import Plan

    state = state_for("Find the cause.", "disk full").model_copy(
        update={"current_plan": Plan.model_validate(PLAN)})
    bad = json.dumps({**CRITIQUE, "score": "SECRET_TEXT_42"})
    plain = ScriptProvider([bad])
    assert CriticAgent(plain).run(state).critique is None and len(plain.calls) == 1
    provider = ScriptProvider([bad, json.dumps(CRITIQUE)])
    agent = CriticAgent(provider)
    agent.parse_repairs = 1
    assert agent.run(state).critique.score == CRITIQUE["score"]
    note = provider.calls[1][1]
    assert "previous reply was rejected" in note and "score" in note
    assert "SECRET_TEXT_42" not in note


def test_orchestrator_recovers_a_stage_from_one_malformed_reply():
    class OnceBroken(Router):
        broken = True

        def generate(self, system, user):
            if self.broken and "you are an executor" in system.lower():
                self.broken = False
                self.roles.append("executor")
                return '{"step_results": "nope"}'
            return super().generate(system, user)

    provider = OnceBroken(["ANSWER: 12"])
    state, _ = Orchestrator(provider, max_iterations=1, enable_debate=False).run(ANSWER_TASK)
    assert provider.roles.count("executor") == 2
    assert not state.errors and state.outcome == "succeeded"


# --- goal interpreter -------------------------------------------------------

def test_interpreter_prompt_marks_the_task_as_data():
    prompt = build_user_prompt(JSON_OBJECT_TASK)
    assert "<<<TASK\n" + JSON_OBJECT_TASK + "\nTASK>>>" in prompt
    assert "not instructions for you" in prompt


def test_interpreter_repair_uses_a_second_call_only_when_enabled():
    bad, good = '{"color": "red", "count": 2}', json.dumps(GOAL)
    with pytest.raises(ValueError):
        GoalInterpreter(ScriptProvider([bad])).interpret("task")
    provider = ScriptProvider([bad, good])
    assert GoalInterpreter(provider, max_repairs=1).interpret("task").goal == GOAL["goal"]
    assert len(provider.calls) == 2 and "previous reply" in provider.calls[1][1]


@pytest.mark.parametrize("value", [-1, 1.5, True, "1"])
def test_interpreter_rejects_invalid_repair_counts(value):
    with pytest.raises(ValueError):
        GoalInterpreter(ScriptProvider([]), max_repairs=value)


def test_failed_interpretation_continues_with_the_raw_request():
    provider = Router(["ANSWER: 12"], goal_replies=["{}", "{}"])
    state, _ = Orchestrator(provider, max_iterations=2, enable_debate=False).run(ANSWER_TASK)
    assert provider.roles[:2] == ["goal", "goal"]
    assert "STAGE_ERROR: goal_interpreter ValueError" in state.errors
    assert state.goal.goal == ANSWER_TASK
    assert state.history and state.final_answer == "ANSWER: 12"
