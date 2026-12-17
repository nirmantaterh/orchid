from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import TYPE_CHECKING

from core.logger import get_logger, log
from core.state import AgentState, extract_json
from goal_interpreter.providers.base import BaseLLMProvider

if TYPE_CHECKING:
    from tracing.knowledge_store import KnowledgeStore, RetrievedLesson
    from tracing.tracer import Tracer


def _repair_note(exc: Exception) -> str:
    """Describe a rejected reply by error location and type only, never by its content."""
    problems: list[str] = []
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            for item in errors()[:5]:
                where = ".".join(str(part) for part in item.get("loc", ())) or "reply"
                problems.append(f"{where}: {item.get('type', 'invalid')}")
        except Exception:
            problems = []
    detail = "; ".join(problems) or type(exc).__name__
    return (
        "\n\nYour previous reply was rejected (" + detail + "). Reply again with one "
        "JSON object that matches the schema in your instructions exactly."
    )


class BaseAgent(ABC):
    """
    All agents share this contract:
      - receive the full AgentState
      - return a new AgentState with their contribution applied
      - optionally record a Tracer span with confidence + reasoning
      - add a lightweight TraceEntry to the state for post-run inspection
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        tracer: Tracer | None = None,
        *,
        knowledge_store: KnowledgeStore | None = None,
        learning_run_id: str = "",
        learning_split: str = "unspecified",
        learning_trial_key: str | None = None,
        learning_trial_percent: int = 10,
    ) -> None:
        self._provider = provider
        self._tracer = tracer
        self._knowledge_store = knowledge_store
        self._learning_run_id = learning_run_id
        self._learning_split = learning_split
        self._learning_trial_key = learning_trial_key
        self._learning_trial_percent = learning_trial_percent
        self._retrieved_lessons: list[RetrievedLesson] = []
        self._knowledge_errors: list[str] = []
        self._logger = get_logger(self.name)

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def _build_system_prompt(self) -> str: ...

    @abstractmethod
    def _build_user_prompt(self, state: AgentState) -> str: ...

    @abstractmethod
    def _apply(self, raw: str, state: AgentState) -> AgentState: ...

    # Extra calls allowed after an unparseable reply; each repeats the prompt with the
    # validation errors so the model can correct its own output.
    parse_repairs: int = 0

    # Subclasses declare which AgentState field they write their output to.
    _output_field: str = ""

    # ── Confidence extraction ─────────────────────────────────────────────────

    def _get_confidence(self, state: AgentState) -> float:
        """Read agent_confidence from the field this agent writes."""
        field = self._output_field
        if field:
            obj = getattr(state, field, None)
            if obj is not None and hasattr(obj, "agent_confidence"):
                return float(obj.agent_confidence)
        return 0.5

    def _get_reasoning(self, state: AgentState) -> str:
        field = self._output_field
        if field:
            obj = getattr(state, field, None)
            if obj is not None and hasattr(obj, "reasoning") and obj.reasoning:
                return obj.reasoning
        return ""

    def _knowledge_prompt_context(self, state: AgentState) -> str:
        """Return capped cross-run context without adding it to AgentState."""
        if self._knowledge_store is None or not self._learning_run_id:
            self._retrieved_lessons = []
            return "No matching validated lessons or failure patterns."
        try:
            self._retrieved_lessons = self._knowledge_store.retrieve(
                goal_text=state.goal.goal,
                # The model's goal summary can drop the words a lesson is scoped to.
                subgoals=[*state.goal.subgoals, state.raw_input],
                run_id=self._learning_run_id,
                agent_name=self.name,
                split=self._learning_split,
                trial_key=self._learning_trial_key,
                trial_percent=self._learning_trial_percent,
                limit=1,
            )
        except sqlite3.Error as exc:
            self._retrieved_lessons = []
            error_type = type(exc).__name__
            self._knowledge_errors.append(
                f"LEARNING_RETRIEVAL_ERROR: {error_type}"
            )
            log(
                self._logger,
                "warning",
                "Knowledge retrieval failed",
                error=error_type,
            )
            return "No matching validated lessons or failure patterns."
        return self._knowledge_store.format_prompt_context(self._retrieved_lessons)

    def _record_knowledge_exposure(self) -> None:
        if self._knowledge_store is None or not self._retrieved_lessons:
            return
        try:
            self._knowledge_store.record_exposures(
                run_id=self._learning_run_id,
                agent_name=self.name,
                split=self._learning_split,
                lessons=self._retrieved_lessons,
            )
        except sqlite3.Error as exc:
            error_type = type(exc).__name__
            self._knowledge_errors.append(
                f"LEARNING_EXPOSURE_ERROR: {error_type}"
            )
            log(
                self._logger,
                "warning",
                "Knowledge exposure recording failed",
                error=error_type,
            )

    def _attach_knowledge_errors(self, state: AgentState) -> AgentState:
        if not self._knowledge_errors:
            return state
        return state.model_copy(update={
            "errors": [*state.errors, *self._knowledge_errors]
        })

    # ── Public entry point ────────────────────────────────────────────────────

    def run(self, state: AgentState, tracer: "Tracer | None" = None) -> AgentState:
        active_tracer = tracer or self._tracer
        summary = f"[{self.name}] iteration={state.iteration}"
        context = (
            active_tracer.agent_span(self.name, summary, state.iteration)
            if active_tracer else nullcontext(None)
        )
        with context as span:
            return self._perform(state, span)

    def _failure(self, state: AgentState, kind: str, span=None) -> AgentState:
        # Do not log model output or user content on failure.
        message = f"{kind}: {self.name}"
        if span is not None:
            span.success = False
            span.error = message
            span.confidence = 0.3
            span.reasoning = message
        updates: dict = {"errors": [*state.errors, message]}
        if self._output_field == "control_signal":
            from core.state import ControlDecision
            updates["control_signal"] = ControlDecision(
                action="replan", reason=message, agent_confidence=0.3
            )
        elif self._output_field not in ("memory", ""):
            updates[self._output_field] = None
        return (
            state.model_copy(update=updates).add_trace(self.name, message)
            .record_confidence(self.name, 0.3)
        )

    def _perform(self, state: AgentState, span=None) -> AgentState:
        self._knowledge_errors = []
        try:
            system = self._build_system_prompt()
            user = self._build_user_prompt(state)
        except (ValueError, AssertionError, AttributeError):
            return self._failure(state, "PREREQ_MISSING", span)
        raw = self._provider.generate(system, user)
        self._record_knowledge_exposure()
        attempt = 0
        while True:
            try:
                cleaned = extract_json(raw)
                updated = self._apply(cleaned, state)
                break
            except (ValueError, TypeError) as exc:
                if attempt >= self.parse_repairs:
                    return self._attach_knowledge_errors(
                        self._failure(state, "PARSE_ERROR", span)
                    )
                attempt += 1
                raw = self._provider.generate(system, user + _repair_note(exc))
        confidence = self._get_confidence(updated)
        if span is not None:
            span.confidence = confidence
            span.reasoning = self._get_reasoning(updated)
            span.output_summary = f"{self._output_field} updated"
            usage = self._provider.last_usage
            if usage:
                span.token_usage = usage["input_tokens"] + usage["output_tokens"]
        log(self._logger, "info", "Agent complete", agent=self.name, confidence=confidence)
        return self._attach_knowledge_errors(
            updated.record_confidence(self.name, confidence).add_trace(
                self.name, f"{self._output_field} updated"
            )
        )
