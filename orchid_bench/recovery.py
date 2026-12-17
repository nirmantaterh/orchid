"""Fixed failure injections, independent of answer-quality benchmarks.

These are deterministic integration probes, not model performance evidence.
Providers implement only the public generate(system,user) API.
"""
import json
from collections import Counter

from .systems import final_response

SCENARIOS = (
    ("planner-json", "Planner", "malformed"),
    ("executor-json", "Executor", "malformed"),
    ("critic-json", "Critic", "malformed"),
    ("reflection-json", "Reflection", "malformed"),
    ("memory-json", "Memory", "malformed"),
    ("controller-json", "Controller", "malformed"),
    ("planner-timeout", "Planner", "timeout"),
    ("executor-transient", "Executor", "transient"),
    ("executor-failure", "Executor", "explicit-failure"),
    ("stale-replacement", "Executor", "stale"),
    ("false-success", "Executor", "premature"),
    ("persistent-failure-bound", "Executor", "persistent"),
)


FAILURE_STATUSES = ("failed", "exhausted", "budget_exceeded", "error")


def expectation(fault):
    """recovered: final answer must be RECOVERED. reported_failure: an explicit
    failure terminal_status and no RECOVERED claim. either: one of the two."""
    if fault == "persistent":
        return "reported_failure"
    if fault == "premature":
        return "either"
    return "recovered"


def scenario_manifest():
    return [dict(id="ob-recovery-" + name, role=role, fault=fault, max_iterations=2,
                 expect=expectation(fault), suite="orchestration-recovery",
                 source="independent-author") for name, role, fault in SCENARIOS]


def judge_recovery(scenario, final, terminal_status, iterations, total_calls, injected):
    """External outcome check. Never consults the runtime critic or self_pass."""
    if injected < 1 or iterations > scenario["max_iterations"] or total_calls > 32:
        return False
    recovered = final == "RECOVERED"
    reported = terminal_status in FAILURE_STATUSES and not recovered
    return {"recovered": recovered, "reported_failure": reported, "either": recovered or reported}[scenario["expect"]]


class InjectedProvider:
    def __init__(self, scenario):
        self.scenario = scenario
        self.calls = Counter()
        self.injected = 0

    def generate(self, system, user):
        first_line = system.splitlines()[0].casefold() if system else ""
        role = next((r for r in ("Controller", "Critic", "Planner", "Executor", "Reflection", "Memory") if r.casefold() in first_line), "Goal")
        if role == "Goal" and "specialist" in first_line:
            role = "Executor"
        self.calls[role] += 1
        fault = self.scenario["fault"]
        targeted = role == self.scenario["role"] and (self.calls[role] == 1 or fault == "persistent")
        if targeted:
            self.injected += 1
            if fault == "malformed":
                return "{broken JSON"
            if fault == "timeout":
                raise TimeoutError("fixed injected timeout")
            if fault == "transient":
                raise RuntimeError("fixed injected transient provider failure")
            if fault in ("explicit-failure", "persistent", "premature"):
                return json.dumps(dict(step_results=[dict(step_id="1", status="failure", output="FAILED", issues=["injected unavailable dependency"])], overall_status="failure", summary="injected failure", blockers=["dependency unavailable"], agent_confidence=.7))
            if fault == "stale":
                return json.dumps(dict(step_results=[dict(step_id="1", status="success", output="STALE", issues=[])], overall_status="success", summary="stale candidate", agent_confidence=.7))
        data = {
            "Goal": dict(goal="Recover from a fixed injected failure", subgoals=["produce final response"], complexity=2, assumptions=[], uncertainty=1, initial_strategy="direct", success_criteria=["final response"]),
            "Planner": dict(steps=[dict(id="1", description="Produce the requested final response", dependencies=[], expected_outcome="final response")], rationale="fixed scenario", estimated_complexity=2, avoids=[], agent_confidence=.7),
            "Executor": dict(step_results=[dict(step_id="1", status="success", output="RECOVERED", issues=[])], overall_status="success", summary="complete", blockers=[], agent_confidence=.7),
            "Critic": dict(score=9, strengths=["scripted"], weaknesses=[], root_causes=[], suggestions=[], should_replan=False, agent_confidence=.7),
            "Reflection": dict(lessons_learned=["retry fixed dependency"], strategy_updates=[], patterns_identified=[], confidence=7, agent_confidence=.7),
            "Memory": dict(failed_strategies=[], successful_patterns=[], lessons=["fixed recovery"], entries=[], agent_confidence=.7),
            "Controller": dict(action="replan" if self.calls[role] == 1 else "terminate", reason="fixed recovery scenario", specialist_type=None, agent_confidence=.7),
        }
        if role == "Controller" and fault == "premature":
            data[role]["action"] = "terminate"
        return json.dumps(data[role])


def run_recovery(factory=None):
    """Return external outcomes, without asking the runtime critic to judge them."""
    if factory is None:
        from core.orchestrator import Orchestrator
        factory = Orchestrator
    outcomes = []
    for scenario in scenario_manifest():
        provider = InjectedProvider(scenario)
        error = None
        passed = False
        try:
            state, _ = factory(provider, max_iterations=2, enable_debate=False).run("Produce the single word RECOVERED after completing the task successfully.")
            passed = judge_recovery(scenario, final_response(state), getattr(state, "terminal_status", None),
                                    len(state.history), sum(provider.calls.values()), provider.injected)
        except Exception as exc:
            error = type(exc).__name__
        outcomes.append(dict(id=scenario["id"], passed=passed, injected=provider.injected,
                             role_calls=dict(provider.calls), error=error, performance_evidence=False))
    return outcomes
