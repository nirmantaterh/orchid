from typing import Any

from core.output_contract import OutputContract
from core.state import AgentState
from goal_interpreter.providers.base import BaseLLMProvider

from .base import BaseAgent
from .lesson_writer import apply_lesson

_SYSTEM = """You are the Finalizer in an adaptive multi-agent system.

You write the final response the user will see.
- Take the answer content from the work results. Fix it only if it is clearly wrong or incomplete.
- Follow every output instruction in the user's original request exactly: required final
  lines, answer markers, JSON-only replies, code blocks, function names, and length limits.
- Do not describe the process or the agents. Do not add text the request did not ask for.
Reply with the final response text and nothing else."""

_LESSON_CHECK = """You are the Finalizer's lesson checker.

You get a request, a lesson learned from earlier graded runs, and a finished response.
- If the lesson fits this request and the response does not follow it exactly, rewrite the
  response so that it does. Change nothing else.
- If the response already follows the lesson, or the lesson does not fit, repeat the response unchanged.
- Keep the response's format. Never add an explanation or mention the lesson.
Reply with the final response text and nothing else."""

_MAX_REQUEST_CHARS = 6000
_MAX_RESULT_CHARS = 6000


class FinalizerAgent(BaseAgent):
    """Turns execution results into the user-visible answer and self-checks its format."""

    name = "finalizer"
    _output_field = "final_response"

    def __init__(self, provider: BaseLLMProvider, max_repairs: int = 1, **learning: Any) -> None:
        super().__init__(provider, **learning)
        if type(max_repairs) is not int or max_repairs < 0:
            raise ValueError("max_repairs must be a non-negative integer")
        self._max_repairs = max_repairs

    @staticmethod
    def applies(state: AgentState) -> bool:
        result = state.execution_result
        if result is None or not result.step_results:
            return False
        contract = OutputContract.from_request(state.raw_input)
        return contract.checkable or contract.has_format_instructions

    def _build_system_prompt(self) -> str:
        return _SYSTEM

    def _build_user_prompt(self, state: AgentState) -> str:
        result = state.execution_result
        if result is None:
            raise ValueError("Finalizer requires an execution result")
        work = "\n\n".join(
            f"[step {step.step_id}, {step.status}]\n{step.output}" for step in result.step_results
        )[:_MAX_RESULT_CHARS]
        rules = OutputContract.from_request(state.raw_input).rules()
        return "\n".join([
            "=== USER'S ORIGINAL REQUEST ===",
            state.raw_input[:_MAX_REQUEST_CHARS],
            "",
            "=== WORK RESULTS ===",
            work,
            f"Summary: {result.summary}",
            "",
            "=== CROSS-RUN KNOWLEDGE ===",
            self._knowledge_prompt_context(state),
            "",
            "=== OUTPUT RULES THAT WILL BE CHECKED ===",
            *(f"- {rule}" for rule in rules or ["Follow the request's own format instructions."]),
            "",
            "Write the final response now.",
        ])

    def _apply(self, raw: str, state: AgentState) -> AgentState:
        return state.model_copy(update={"final_response": raw.strip()})

    def _perform(self, state: AgentState, span=None) -> AgentState:
        self._knowledge_errors = []
        try:
            system = self._build_system_prompt()
            user = self._build_user_prompt(state)
        except ValueError:
            return self._failure(state, "PREREQ_MISSING", span)
        contract = OutputContract.from_request(state.raw_input)
        response = self._provider.generate(system, user).strip()
        self._record_knowledge_exposure()
        violations = contract.violations(response)
        repairs = 0
        while violations and repairs < self._max_repairs:
            repairs += 1
            repair_prompt = "\n".join([
                user, "", "=== YOUR PREVIOUS RESPONSE ===", response, "",
                "=== IT BROKE THESE RULES ===", *(f"- {v}" for v in violations), "",
                "Rewrite the response so it follows every rule. Keep the same answer content.",
            ])
            candidate = self._provider.generate(system, repair_prompt).strip()
            candidate_violations = contract.violations(candidate)
            if len(candidate_violations) <= len(violations):
                response, violations = candidate, candidate_violations
        if response and self._retrieved_lessons and self._knowledge_store is not None:
            backtested = next((lesson.text for lesson in self._retrieved_lessons if lesson.backtested), None)
            if backtested:
                checked = apply_lesson(self._provider, state.raw_input[:_MAX_REQUEST_CHARS], backtested, response)
            else:
                checked = self._provider.generate(_LESSON_CHECK, "\n".join([
                    "=== USER'S ORIGINAL REQUEST ===", state.raw_input[:_MAX_REQUEST_CHARS], "",
                    "=== CROSS-RUN KNOWLEDGE ===",
                    self._knowledge_store.format_prompt_context(self._retrieved_lessons), "",
                    "=== FINISHED RESPONSE ===", response,
                ])).strip()
            checked_violations = contract.violations(checked)
            if checked and len(checked_violations) <= len(violations):
                response, violations = checked, checked_violations
        if not response:
            return self._failure(state, "EMPTY_RESPONSE", span)
        confidence = 0.8 if not violations else 0.3
        if span is not None:
            span.confidence = confidence
            span.reasoning = f"{len(violations)} output rule violations after {repairs} repairs"
            span.output_summary = "final_response updated"
        return self._attach_knowledge_errors(state.model_copy(update={
            "final_response": response, "output_violations": violations,
        }).record_confidence(self.name, confidence).add_trace(
            self.name, f"final_response updated, {len(violations)} violations"
        ))
