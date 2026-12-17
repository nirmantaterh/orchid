import math
import statistics
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from goal_interpreter.json_utils import extract_json as extract_json
from goal_interpreter.json_utils import parse_model as parse_model
from goal_interpreter.schema import GoalInterpretation


class StateModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


# ── Sub-models ────────────────────────────────────────────────────────────────

class Step(StateModel):
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    dependencies: list[str] = []
    expected_outcome: str


class Plan(StateModel):
    steps: list[Step] = Field(min_length=1)
    rationale: str
    estimated_complexity: int = Field(ge=1, le=10)
    avoids: list[str] = []
    agent_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reasoning: str = ""

    @model_validator(mode="after")
    def valid_dependencies(self) -> "Plan":
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError("Plan step IDs must be unique")
            if not set(step.dependencies).issubset(seen):
                raise ValueError("Dependencies must reference earlier plan steps")
            seen.add(step.id)
        return self


class StepResult(StateModel):
    step_id: str
    status: Literal["success", "failure", "partial"]
    output: str
    issues: list[str] = []


class ExecutionResult(StateModel):
    step_results: list[StepResult]
    overall_status: Literal["success", "failure", "partial"]
    summary: str
    blockers: list[str] = []
    agent_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reasoning: str = ""


class Critique(StateModel):
    score: int = Field(ge=0, le=10)
    strengths: list[str] = []
    weaknesses: list[str] = []
    root_causes: list[str] = []
    suggestions: list[str] = []
    should_replan: bool = False
    agent_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reasoning: str = ""


class Reflection(StateModel):
    lessons_learned: list[str] = []
    strategy_updates: list[str] = []
    patterns_identified: list[str] = []
    confidence: int = Field(default=5, ge=0, le=10)
    agent_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reasoning: str = ""


class MemoryEntry(StateModel):
    pattern: str
    outcome: Literal["success", "failure"]
    frequency: int = Field(default=1, ge=1)
    last_iteration: int = Field(ge=0)


class Memory(StateModel):
    failed_strategies: list[str] = []
    successful_patterns: list[str] = []
    lessons: list[str] = []
    entries: list[MemoryEntry] = []
    agent_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reasoning: str = ""


class ControlDecision(StateModel):
    action: Literal["continue", "replan", "terminate", "specialist"]
    reason: str
    specialist_type: str | None = None
    agent_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reasoning: str = ""


# ── Debate models ─────────────────────────────────────────────────────────────

class PanelistOutput(StateModel):
    agent_name: str
    output_json: str
    confidence: float = Field(ge=0, le=1)


class DebateResult(StateModel):
    topic: str
    panelist_outputs: list[PanelistOutput]
    disagreement_score: float = Field(ge=0, le=1)
    synthesis: str
    recommended_output_index: int = 0
    confidence: float = Field(default=0.5, ge=0, le=1)


# ── Trace + History ───────────────────────────────────────────────────────────

class TraceEntry(BaseModel):
    agent: str
    iteration: int
    timestamp: str
    summary: str


class IterationRecord(BaseModel):
    iteration: int
    plan: Plan | None = None
    execution_result: ExecutionResult | None = None
    critique: Critique | None = None
    reflection: Reflection | None = None
    control_decision: ControlDecision | None = None
    proposed_action: str = ""
    memory: Memory = Field(default_factory=Memory)
    agent_confidences: dict[str, float] = {}     # snapshot: {agent_name: confidence}
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ── Shared state ──────────────────────────────────────────────────────────────

class AgentState(StateModel):
    raw_input: str
    goal: GoalInterpretation
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=10, ge=1, strict=True)
    outcome: Literal[
        "running", "succeeded", "failed", "iteration_limit", "budget_exhausted"
    ] = "running"
    stop_reason: str = ""
    previous_plan: Plan | None = None
    previous_critique: Critique | None = None
    specialist_results: list[ExecutionResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    # Latest finalizer answer; kept across iterations so a later interrupted cycle
    # cannot erase the last composed response.
    final_response: str = ""
    output_violations: list[str] = Field(default_factory=list)

    # Current cycle — cleared at the start of each new iteration (except plan on continue)
    current_plan: Plan | None = None
    execution_result: ExecutionResult | None = None
    critique: Critique | None = None
    reflection: Reflection | None = None
    control_signal: ControlDecision = Field(
        default_factory=lambda: ControlDecision(
            action="continue", reason="Initial state"
        )
    )

    # Confidence tracking — one dict per iteration
    confidence_history: list[dict[str, float]] = []

    # Persistent across all iterations
    memory: Memory = Field(default_factory=Memory)
    history: list[IterationRecord] = []
    trace: list[TraceEntry] = []
    debate_log: list[DebateResult] = []
    human_overrides: list[str] = []

    @property
    def final_output(self) -> str:
        if self.final_response.strip():
            return self.final_response
        result = self.execution_result
        if result is None:
            return ""
        if result.step_results and result.step_results[-1].output.strip():
            return result.step_results[-1].output
        return result.summary

    @property
    def execution_succeeded(self) -> bool:
        result = self.execution_result
        if (result is None or not result.step_results
                or result.overall_status != "success" or result.blockers):
            return False
        if any(step.status != "success" for step in result.step_results):
            return False
        ids = [step.step_id for step in result.step_results]
        if len(set(ids)) != len(ids):
            return False
        return self.current_plan is None or set(ids) == {
            step.id for step in self.current_plan.steps
        }

    @property
    def final_answer(self) -> str:
        """Alias of final_output for external evaluation harnesses."""
        return self.final_output

    @property
    def terminal_status(self) -> str:
        """Outcome in the vocabulary used by external evaluation harnesses."""
        return {
            "running": "running", "succeeded": "success", "failed": "failed",
            "iteration_limit": "exhausted", "budget_exhausted": "budget_exceeded",
        }[self.outcome]

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def initial(
        cls, raw_input: str, goal: GoalInterpretation, max_iterations: int = 10
    ) -> "AgentState":
        return cls(raw_input=raw_input, goal=goal, max_iterations=max_iterations)

    # ── Cycle management ──────────────────────────────────────────────────────

    def record_confidence(self, agent_name: str, confidence: float) -> "AgentState":
        """Append confidence for the current iteration's running dict."""
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Confidence must be finite and between 0 and 1")
        if self.confidence_history and len(self.confidence_history) == self.iteration + 1:
            updated = dict(self.confidence_history[-1])
            updated[agent_name] = confidence
            new_hist = self.confidence_history[:-1] + [updated]
        else:
            # Start a new dict for this iteration
            existing = [dict(values) for values in self.confidence_history]
            while len(existing) <= self.iteration:
                existing.append({})
            existing[self.iteration][agent_name] = confidence
            new_hist = existing
        return self.model_copy(update={"confidence_history": new_hist})

    def save_iteration(self, proposed_action: str = "") -> "AgentState":
        current_confidences = (
            self.confidence_history[self.iteration]
            if self.iteration < len(self.confidence_history)
            else {}
        )
        record = IterationRecord(
            iteration=self.iteration,
            plan=self.current_plan,
            execution_result=self.execution_result,
            critique=self.critique,
            reflection=self.reflection,
            control_decision=self.control_signal,
            proposed_action=proposed_action,
            memory=self.memory.model_copy(deep=True),
            agent_confidences=current_confidences,
        )
        history = [r for r in self.history if r.iteration != self.iteration]
        return self.model_copy(update={"history": history + [record.model_copy(deep=True)]})

    def add_trace(self, agent: str, summary: str) -> "AgentState":
        entry = TraceEntry(
            agent=agent,
            iteration=self.iteration,
            timestamp=datetime.now(timezone.utc).isoformat(),
            summary=summary[:300],
        )
        return self.model_copy(update={"trace": self.trace + [entry]})

    def add_debate(self, result: DebateResult) -> "AgentState":
        return self.model_copy(update={"debate_log": self.debate_log + [result]})

    def next_iteration(self, keep_plan: bool = False) -> "AgentState":
        updates: dict = {
            "iteration": self.iteration + 1,
            "execution_result": None,
            "critique": None,
            "reflection": None,
            "previous_plan": self.current_plan,
            "previous_critique": self.critique,
            "control_signal": ControlDecision(
                action="continue" if keep_plan else "replan", reason="Next iteration"
            ),
        }
        if not keep_plan:
            updates["current_plan"] = None
        return self.model_copy(update=updates)

    # ── Analytics ─────────────────────────────────────────────────────────────

    def critique_trend(self, window: int = 3) -> list[int]:
        return [
            r.critique.score
            for r in self.history[-window:]
            if r.critique is not None
        ]

    def confidence_trend(self, window: int = 5) -> list[float]:
        """Mean per-iteration confidence over last `window` iterations."""
        result = []
        for record in self.history[-window:]:
            vals = list(record.agent_confidences.values())
            if vals:
                result.append(statistics.mean(vals))
        return result

    def confidence_variance(self, window: int = 3) -> float:
        """Variance across agents in the most recent `window` iterations."""
        all_vals: list[float] = []
        for record in self.history[-window:]:
            all_vals.extend(record.agent_confidences.values())
        if (len(self.confidence_history) > self.iteration
                and not any(r.iteration == self.iteration for r in self.history)):
            all_vals.extend(self.confidence_history[self.iteration].values())
        return statistics.variance(all_vals) if len(all_vals) > 1 else 0.0

    def is_confidence_dropping(self, window: int = 3, threshold: float = 0.1) -> bool:
        trend = self.confidence_trend(window)
        if len(trend) < 2:
            return False
        return (trend[0] - trend[-1]) > threshold
