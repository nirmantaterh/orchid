from __future__ import annotations

import json
from typing import TYPE_CHECKING

from core.state import AgentState, Plan, parse_model
from goal_interpreter.providers.base import BaseLLMProvider

from .base import BaseAgent

if TYPE_CHECKING:
    from tracing.knowledge_store import KnowledgeStore

_SYSTEM = """You are a strategic Planner in an adaptive multi-agent system.

Your job:
- Decompose the goal into concrete, ordered steps.
- Explicitly AVOID any failed strategies listed in memory.
- Incorporate lessons from previous iterations.
- If this is a replan, explain what changed from the previous plan.

Output ONLY valid JSON matching this schema exactly:
{
  "steps": [
    {"id": "1", "description": "...", "dependencies": [], "expected_outcome": "..."}
  ],
  "rationale": "Why this plan will succeed",
  "estimated_complexity": 5,
  "avoids": ["list of failed strategies this plan explicitly sidesteps"],
  "agent_confidence": 0.85,
  "reasoning": "One sentence explaining your confidence in this plan"
}

Rules:
- steps must be ordered (earlier ids complete before later ones).
- dependencies is a list of step ids that must complete first.
- estimated_complexity is 1-10.
- Be specific — vague steps cannot be executed or critiqued.
- Return ONLY the JSON object. No markdown, no explanation."""


class PlannerAgent(BaseAgent):
    name = "planner"
    _output_field = "current_plan"

    def __init__(
        self,
        provider: BaseLLMProvider,
        *,
        knowledge_store: KnowledgeStore | None = None,
        learning_run_id: str = "",
        learning_split: str = "unspecified",
        learning_trial_key: str | None = None,
        learning_trial_percent: int = 10,
    ) -> None:
        super().__init__(
            provider,
            knowledge_store=knowledge_store,
            learning_run_id=learning_run_id,
            learning_split=learning_split,
            learning_trial_key=learning_trial_key,
            learning_trial_percent=learning_trial_percent,
        )

    def _build_system_prompt(self) -> str:
        return _SYSTEM

    def _build_user_prompt(self, state: AgentState) -> str:
        is_replanning = (
            state.control_signal.action == "replan" and state.previous_plan is not None
        )
        parts = [
            f"GOAL: {state.goal.goal}",
            f"SUBGOALS: {json.dumps(state.goal.subgoals)}",
            f"ITERATION: {state.iteration}",
            "",
            "=== MEMORY ===",
            f"Failed strategies to AVOID:\n{json.dumps(state.memory.failed_strategies, indent=2)}",
            f"Lessons learned:\n{json.dumps(state.memory.lessons, indent=2)}",
            f"Successful patterns:\n{json.dumps(state.memory.successful_patterns, indent=2)}",
            "",
            "=== CROSS-RUN KNOWLEDGE ===",
            self._knowledge_prompt_context(state),
        ]
        if is_replanning and state.previous_plan:
            parts += [
                "",
                "=== PREVIOUS PLAN (failed — do not repeat) ===",
                state.previous_plan.model_dump_json(indent=2),
                "",
                "The previous plan was critiqued as follows:",
                state.previous_critique.model_dump_json(indent=2)
                if state.previous_critique else "N/A",
            ]
        parts.append("\nCreate the plan now. Return only valid JSON.")
        return "\n".join(parts)

    def _apply(self, raw: str, state: AgentState) -> AgentState:
        plan = parse_model(Plan, raw)
        return state.model_copy(update={"current_plan": plan})
