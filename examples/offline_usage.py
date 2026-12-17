"""Run with python -m examples.offline_usage. No API key or network required."""

import json

from core.orchestrator import Orchestrator
from goal_interpreter.providers.base import BaseLLMProvider


class DemoProvider(BaseLLMProvider):
    """Scripted wiring example, not evidence of model capability."""

    def generate(self, system: str, user: str) -> str:
        if "Goal Interpreter" in system or "goal interpreter" in system.lower():
            return json.dumps({"goal": "Explain a health check"})
        if "Planner" in system:
            return json.dumps({
                "steps": [{"id": "1", "description": "Answer", "expected_outcome": "Explanation"}],
                "rationale": "One direct answer", "estimated_complexity": 1,
            })
        if "Executor" in system:
            return json.dumps({
                "step_results": [{"step_id": "1", "status": "success",
                                  "output": "A health check tests whether a service is ready."}],
                "overall_status": "success", "summary": "Explained",
            })
        if "Critic" in system:
            return '{"score": 8}'
        if "Reflection" in system:
            return '{"lessons_learned": []}'
        if "Memory Manager" in system:
            return '{"lessons": []}'
        if "Controller" in system:
            return '{"action": "terminate", "reason": "Demo complete"}'
        raise ValueError("Unexpected demo prompt")


def main() -> None:
    state, _ = Orchestrator(DemoProvider(), enable_debate=False).run("Explain a health check")
    if state.outcome != "succeeded":
        raise RuntimeError(f"Demo failed: {state.stop_reason}")
    print(state.final_output)


if __name__ == "__main__":
    main()
