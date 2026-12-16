import math
import threading
from typing import Callable

from agents.controller import ControllerAgent
from agents.critic import CriticAgent
from agents.debate import DebatePanel
from agents.executor import ExecutorAgent
from agents.factory import AgentFactory
from agents.finalizer import FinalizerAgent
from agents.memory_manager import MemoryManagerAgent
from agents.planner import PlannerAgent
from agents.reflection import ReflectionAgent
from goal_interpreter import GoalInterpreter
from goal_interpreter.providers.base import BaseLLMProvider
from goal_interpreter.providers.runtime import BudgetExceeded, ManagedProvider, RunLimits
from goal_interpreter.schema import GoalInterpretation
from tracing.knowledge_store import KnowledgeStore
from tracing.trace_schema import MemoryUpdateRecord
from tracing.tracer import Tracer

from .logger import get_logger, log
from .state import AgentState, ControlDecision

# (state, proposed action) -> the action to take. Return the proposed action to approve it.
Approver = Callable[[AgentState, str], str]

HUMAN_ACTIONS = ("continue", "replan", "terminate")


def console_approver(state: AgentState, action: str) -> str:
    """Asks a person at the terminal to approve or override the controller."""
    signal = state.control_signal
    print(f"\nIteration {state.iteration}: controller proposes {action!r} ({signal.reason}), confidence {signal.agent_confidence:.2f}")
    answer = input("Enter to approve, or c / r / t to continue, replan or terminate: ").strip().lower()
    return {"c": "continue", "r": "replan", "t": "terminate"}.get(answer, action)


class Orchestrator:
    """
    Main execution loop.

    User Input → GoalInterpreter
      → [Planner → Executor → Critic → Reflection → MemoryManager → Controller] × N
    → terminate

    New capabilities:
      - Full Tracer integration (per-agent spans with confidence + latency)
      - AgentFactory for adaptive specialist creation
      - DebatePanel triggered when agent confidence variance is high
      - Automatic replan when confidence drops across consecutive iterations
      - Optional human approval: an approver confirms every terminate and any
        decision made below approval_threshold confidence
    """

    # Variance threshold above which debate is triggered
    DEBATE_VARIANCE_THRESHOLD = 0.04
    # Confidence drop threshold above which replan is forced
    CONFIDENCE_DROP_THRESHOLD = 0.15

    def __init__(
        self,
        provider: BaseLLMProvider,
        max_iterations: int = 10,
        enable_debate: bool = True,
        debate_threshold: float = 0.25,
        approver: Approver | None = None,
        approval_threshold: float = 0.5,
        limits: RunLimits | None = None,
        knowledge_store: KnowledgeStore | None = None,
        learning_split: str = "unspecified",
        learning_trial_percent: int = 10,
        learning_trial_key: str | None = None,
        learning_task_id: str | None = None,
        learning_task_group_id: str | None = None,
        learning_environment_fingerprint: str | None = None,
        learning_grade_eligible: bool = False,
    ) -> None:
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        for value in (debate_threshold, approval_threshold):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Thresholds must be finite values between 0 and 1")
        if learning_split not in ("development", "holdout", "unspecified"):
            raise ValueError("learning_split must be development, holdout, or unspecified")
        if (type(learning_trial_percent) is not int
                or not 0 <= learning_trial_percent <= 100):
            raise ValueError("learning_trial_percent must be an integer from 0 to 100")
        if type(learning_grade_eligible) is not bool:
            raise ValueError("learning_grade_eligible must be a boolean")
        if learning_grade_eligible and learning_split != "development":
            raise ValueError("only development runs may be grade eligible")
        task_identity = (
            learning_task_id,
            learning_task_group_id,
            learning_environment_fingerprint,
        )
        if any(value is not None for value in task_identity) and any(
            not isinstance(value, str) or not value.strip() for value in task_identity
        ):
            raise ValueError(
                "learning task id, group id, and environment fingerprint "
                "must be provided together"
            )
        if knowledge_store is not None:
            if learning_split == "holdout" and not knowledge_store.read_only:
                raise ValueError("holdout runs require a read-only knowledge store")
            if learning_split != "holdout" and knowledge_store.read_only:
                raise ValueError("read-only knowledge stores require holdout mode")
        self._provider = provider
        self._max_iterations = max_iterations
        self._enable_debate = enable_debate
        self._debate_threshold = debate_threshold
        self._approver = approver
        self._approval_threshold = approval_threshold
        self._logger = get_logger("orchestrator")
        self._limits = limits or RunLimits()
        self._knowledge_store = knowledge_store
        self._learning_split = learning_split
        self._learning_trial_percent = learning_trial_percent
        self._learning_trial_key = learning_trial_key
        self._learning_task_id = learning_task_id
        self._learning_task_group_id = learning_task_group_id
        self._learning_environment_fingerprint = learning_environment_fingerprint
        self._learning_grade_eligible = learning_grade_eligible
        self._run_lock = threading.Lock()

        self._interpreter = GoalInterpreter(provider)
        self._planner = PlannerAgent(provider)
        self._executor = ExecutorAgent(provider)
        self._finalizer = FinalizerAgent(provider)
        self._critic = CriticAgent(provider)
        self._reflection = ReflectionAgent(provider)
        self._memory_manager = MemoryManagerAgent(provider)
        self._controller = ControllerAgent(provider)
        self._factory = AgentFactory(provider)

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, user_input: str) -> tuple[AgentState, Tracer]:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This orchestrator already has an active run")
        try:
            return self._run(user_input)
        finally:
            self._run_lock.release()

    def _run(self, user_input: str) -> tuple[AgentState, Tracer]:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("Input must be non-empty text")
        tracer = Tracer(redact_errors=True)
        managed = ManagedProvider(self._provider, self._limits)
        if self._knowledge_store is not None and self._learning_split != "holdout":
            self._knowledge_store.begin_run(
                tracer.run_id,
                split=self._learning_split,
                max_seconds=self._limits.max_seconds,
                task_id=self._learning_task_id,
                task_group_id=self._learning_task_group_id,
                environment_fingerprint=self._learning_environment_fingerprint,
                grade_eligible=self._learning_grade_eligible,
            )
        # A fresh wrapper and fresh agents prevent accounting/state leaking between runs.
        self._interpreter = GoalInterpreter(managed, max_repairs=1)
        self._planner = PlannerAgent(
            managed,
            knowledge_store=self._knowledge_store,
            learning_run_id=tracer.run_id,
            learning_split=self._learning_split,
            learning_trial_key=self._learning_trial_key,
            learning_trial_percent=self._learning_trial_percent,
        )
        self._executor = ExecutorAgent(managed)
        self._finalizer = FinalizerAgent(managed)
        self._critic = CriticAgent(managed)
        self._reflection = ReflectionAgent(managed)
        self._memory_manager = MemoryManagerAgent(managed)
        self._controller = ControllerAgent(
            managed,
            knowledge_store=self._knowledge_store,
            learning_run_id=tracer.run_id,
            learning_split=self._learning_split,
            learning_trial_key=self._learning_trial_key,
            learning_trial_percent=self._learning_trial_percent,
        )
        self._factory = AgentFactory(managed)
        for agent in (self._planner, self._executor, self._critic, self._reflection,
                      self._memory_manager, self._controller):
            agent.parse_repairs = 1
        self._active_provider = managed
        state = AgentState.initial(
            user_input, GoalInterpretation(goal=user_input), self._max_iterations
        )
        goal_interpreted = False
        try:
            with tracer.agent_span("goal_interpreter", "Interpret input", 0) as span:
                goal = self._interpreter.interpret(user_input)
                span.output_summary = "Structured goal"
            state = state.model_copy(update={"goal": goal})
            tracer.set_goal(goal.goal)
            goal_interpreted = True
        except BudgetExceeded as exc:
            state = self._stop(state, "budget_exhausted", f"Goal interpretation: {type(exc).__name__}")
            tracer.close_iteration(0, ["goal_interpreter"], "terminate")
            tracer.finish(state.outcome, [r.to_dict() for r in managed.records])
            try:
                self._persist_knowledge_run(
                    state, tracer, managed, goal_interpreted=False
                )
            except Exception as persist_error:
                state = self._knowledge_store_failure(state, persist_error)
            return state, tracer
        except Exception as exc:
            # The raw request still defines the task, so continue with it as the goal
            # instead of discarding the run over one malformed interpretation.
            state = state.model_copy(update={
                "errors": [*state.errors, f"STAGE_ERROR: goal_interpreter {type(exc).__name__}"]
            })

        while state.iteration < self._max_iterations:
            previous_memory = state.memory
            previous_errors = len(state.errors)
            debate_invoked = False
            proposed = ""
            self._checkpoint = state
            try:
                managed.check()
                state, debate_invoked = self._run_iteration(state, tracer)
                action: str = state.control_signal.action
                if (action == "continue" and state.is_confidence_dropping(
                        threshold=self.CONFIDENCE_DROP_THRESHOLD)):
                    action = "replan"
                    state = state.model_copy(update={"control_signal": ControlDecision(
                        action="replan", reason="Confidence drop", agent_confidence=0.3
                    )})
                proposed = action
                action = self._ask_human(state, action)
                if action != proposed:
                    state = state.model_copy(update={
                        "control_signal": state.control_signal.model_copy(update={
                            "action": action, "reason": f"Human override: {action}"
                        }),
                        "human_overrides": [*state.human_overrides,
                            f"Iteration {state.iteration}: you proposed {proposed}, a human chose {action}"],
                    })
                    self._checkpoint = state
                if action == "terminate":
                    succeeded = (
                        state.execution_succeeded and state.critique is not None
                        and state.critique.score >= 6
                        and len(state.errors) == previous_errors
                        and not state.output_violations
                    )
                    state = self._stop(
                        state, "succeeded" if succeeded else "failed",
                        state.control_signal.reason,
                    )
                elif state.iteration + 1 >= self._max_iterations:
                    state = self._stop(state, "iteration_limit", "Maximum iterations reached")
                elif action == "specialist":
                    state = self._run_specialist(state, tracer)
                managed_elapsed = managed.clock() - managed.started
                if managed_elapsed >= self._limits.max_seconds:
                    raise BudgetExceeded("Elapsed-time budget exhausted")
            except Exception as exc:
                # The last successful agent checkpoint survives an interrupted cycle.
                if self._checkpoint.iteration == state.iteration:
                    state = self._checkpoint
                if isinstance(exc, BudgetExceeded):
                    state = self._stop(state, "budget_exhausted", type(exc).__name__)
                else:
                    # Only the exception class is kept; provider text may be sensitive.
                    message = f"STAGE_ERROR: {type(exc).__name__}"
                    state = state.model_copy(update={"errors": [*state.errors, message]})
                    if state.iteration + 1 >= self._max_iterations:
                        state = self._stop(state, "failed", type(exc).__name__)
                    else:
                        # A failed stage is replanned in the next iteration instead of
                        # ending the run, so one bad call does not discard the task.
                        state = state.model_copy(update={"control_signal": ControlDecision(
                            action="replan", reason=message, agent_confidence=0.3,
                        )})
            state = state.save_iteration(proposed_action=proposed)
            memory_update = MemoryUpdateRecord(
                iteration=state.iteration,
                added_lessons=[x for x in state.memory.lessons if x not in previous_memory.lessons],
                added_failed_strategies=[
                    x for x in state.memory.failed_strategies
                    if x not in previous_memory.failed_strategies
                ],
                added_successful_patterns=[
                    x for x in state.memory.successful_patterns
                    if x not in previous_memory.successful_patterns
                ],
            )
            tracer.close_iteration(
                state.iteration, self._agents_run_this_cycle(state),
                state.control_signal.action, memory_update, debate_invoked,
            )
            if state.outcome != "running":
                break
            state = state.next_iteration(keep_plan=state.control_signal.action != "replan")
        tracer.finish(state.outcome, [r.to_dict() for r in managed.records])
        try:
            self._persist_knowledge_run(
                state, tracer, managed, goal_interpreted=goal_interpreted
            )
        except Exception as persist_error:
            state = self._knowledge_store_failure(state, persist_error)
        return state, tracer

    def _persist_knowledge_run(
        self,
        state: AgentState,
        tracer: Tracer,
        managed: ManagedProvider,
        *,
        goal_interpreted: bool,
    ) -> None:
        if self._knowledge_store is None or self._learning_split == "holdout":
            return
        goal_features = self._knowledge_store.goal_features(
            state.goal.goal,
            state.goal.subgoals,
            complexity=state.goal.complexity,
            assumptions=state.goal.assumptions,
            success_criteria=state.goal.success_criteria,
        )
        if not goal_interpreted:
            goal_features["scope_tags"] = []
        iterations: list[dict[str, object]] = []
        observations: list[dict[str, object]] = []
        for record in state.history:
            steps: list[dict[str, object]] = []
            if record.plan is not None:
                for step in record.plan.steps[:50]:
                    steps.append({
                        "id": self._knowledge_store.sanitize_text(step.id, 100),
                        "description": self._knowledge_store.sanitize_text(
                            step.description, 300
                        ),
                        "dependencies": [
                            self._knowledge_store.sanitize_text(dependency, 100)
                            for dependency in step.dependencies[:20]
                        ],
                    })
            iterations.append({
                "iteration": record.iteration,
                "steps": steps,
                "proposed_action": record.proposed_action,
                "effective_action": (
                    record.control_decision.action if record.control_decision else ""
                ),
                "execution_status": (
                    record.execution_result.overall_status
                    if record.execution_result else None
                ),
            })
            if record.reflection is not None:
                for text in (
                    *record.reflection.lessons_learned,
                    *record.reflection.patterns_identified,
                    *record.reflection.strategy_updates,
                ):
                    observations.append({
                        "text": text,
                        "kind": "lesson",
                        "iteration": record.iteration,
                    })
            for text in record.memory.failed_strategies:
                observations.append({
                    "text": text,
                    "kind": "failure_pattern",
                    "iteration": record.iteration,
                })
            for text in record.memory.successful_patterns:
                observations.append({
                    "text": text,
                    "kind": "lesson",
                    "iteration": record.iteration,
                })
        trace = tracer.build()
        self._knowledge_store.finalize_run(
            tracer.run_id,
            trace,
            {
                "goal_features": goal_features,
                "plan_actions": {"iterations": iterations},
                "internal_outcome": state.outcome,
                "call_records": [record.to_dict() for record in managed.records],
                "call_count": len(managed.records),
                "total_latency_ms": trace.total_latency_ms,
            },
            observations,
        )

    def _knowledge_store_failure(
        self, state: AgentState, error: Exception
    ) -> AgentState:
        error_type = type(error).__name__
        log(
            self._logger,
            "warning",
            "Knowledge store persistence failed",
            error=error_type,
        )
        return state.model_copy(update={
            "errors": [*state.errors, f"KNOWLEDGE_STORE_ERROR: {error_type}"]
        })

    @staticmethod
    def _stop(state: AgentState, outcome: str, reason: str) -> AgentState:
        return state.model_copy(update={
            "outcome": outcome, "stop_reason": reason,
            "control_signal": ControlDecision(
                action="terminate", reason=reason,
                agent_confidence=state.control_signal.agent_confidence,
            ),
        })

    def _ask_human(self, state: AgentState, action: str) -> str:
        """Routes terminates and low-confidence decisions to the approver, if one is set."""
        if self._approver is None:
            return action
        if action != "terminate" and state.control_signal.agent_confidence >= self._approval_threshold:
            return action
        answer = self._approver(state, action)
        if answer not in HUMAN_ACTIONS:
            log(self._logger, "info", "Ignoring invalid approver answer", answer=answer)
            return action
        if answer != action:
            log(self._logger, "info", "Human override", proposed=action, chosen=answer)
        return answer

    # ── Iteration ─────────────────────────────────────────────────────────────

    def _run_iteration(
        self, state: AgentState, tracer: Tracer
    ) -> tuple[AgentState, bool]:
        log(self._logger, "info", "Iteration start", iteration=state.iteration)
        debate_invoked = False

        needs_plan = (
            state.current_plan is None
            or state.control_signal.action == "replan"
        )
        if needs_plan:
            state = self._planner.run(state, tracer)
            self._checkpoint = state

        state = self._executor.run(state, tracer)
        self._checkpoint = state

        if FinalizerAgent.applies(state):
            state = self._finalizer.run(state, tracer)
            self._checkpoint = state

        # Debate: run two independent critics when confidence variance is high
        if self._enable_debate and self._should_debate(state):
            state, debate_invoked = self._run_debate(state, tracer)
            self._checkpoint = state

        state = self._critic.run(state, tracer)
        state = self._enforce_output_rules(state)
        self._checkpoint = state

        for agent in (self._reflection, self._memory_manager, self._controller):
            state = agent.run(state, tracer)
            self._checkpoint = state

        log(self._logger, "info", "Iteration end",
            iteration=state.iteration,
            critique_score=state.critique.score if state.critique else None,
            confidence_variance=round(state.confidence_variance(), 4))
        return state, debate_invoked

    @staticmethod
    def _enforce_output_rules(state: AgentState) -> AgentState:
        """A response that breaks a checkable output rule cannot score as done."""
        critique = state.critique
        if critique is None or not state.output_violations or critique.score <= 4:
            return state
        weaknesses = [*critique.weaknesses, *state.output_violations][:5]
        return state.model_copy(update={"critique": critique.model_copy(update={
            "score": 4, "weaknesses": weaknesses,
        })})

    # ── Debate ────────────────────────────────────────────────────────────────

    def _should_debate(self, state: AgentState) -> bool:
        """Trigger debate when confidence variance across agents is high."""
        return state.confidence_variance() > self.DEBATE_VARIANCE_THRESHOLD

    def _run_debate(self, state: AgentState, tracer: Tracer) -> tuple[AgentState, bool]:
        log(self._logger, "info", "Triggering debate panel",
            iteration=state.iteration)
        panel = DebatePanel(
            agents=[
                CriticAgent(self._active_provider),
                CriticAgent(self._active_provider),
            ],
            threshold=self._debate_threshold,
            synth_provider=self._active_provider,
        )
        debate_result = panel.run(state, topic=f"Critique iteration {state.iteration}", tracer=tracer)
        state = state.add_debate(debate_result)
        return state, True

    # ── Specialist ────────────────────────────────────────────────────────────

    def _run_specialist(self, state: AgentState, tracer: Tracer) -> AgentState:
        specialist = self._factory.create_for_state(state)
        log(self._logger, "info", "Running specialist",
            type=specialist.name, iteration=state.iteration)
        updated = specialist.run(state, tracer)
        if updated.execution_result is not None and len(updated.errors) == len(state.errors):
            updated = updated.model_copy(update={
                "specialist_results": [*state.specialist_results, updated.execution_result]
            })
        self._checkpoint = updated
        return updated

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_memory_update_record(state: AgentState) -> MemoryUpdateRecord | None:
        """Diff memory vs previous iteration to build a MemoryUpdateRecord."""
        if not state.history:
            return None
        previous = state.history[-2].memory if len(state.history) > 1 else None
        return MemoryUpdateRecord(
            iteration=state.iteration,
            added_lessons=[x for x in state.memory.lessons if previous is None or x not in previous.lessons],
            added_failed_strategies=[x for x in state.memory.failed_strategies if previous is None or x not in previous.failed_strategies],
            added_successful_patterns=[x for x in state.memory.successful_patterns if previous is None or x not in previous.successful_patterns],
        )

    @staticmethod
    def _agents_run_this_cycle(state: AgentState) -> list[str]:
        """Derive agents run this cycle from the trace entries at current iteration."""
        return [
            e.agent for e in state.trace
            if e.iteration == state.iteration
        ]
