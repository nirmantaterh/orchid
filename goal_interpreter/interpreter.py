from .json_utils import extract_json
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .providers.base import BaseLLMProvider
from .schema import GoalInterpretation


def _clean_json(text: str) -> str:
    return extract_json(text)


class GoalInterpreter:
    def __init__(self, provider: BaseLLMProvider):
        self._provider = provider

    def interpret(self, user_input: str) -> GoalInterpretation:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("Input must be non-empty text")
        raw = self._provider.generate(
            system=SYSTEM_PROMPT,
            user=build_user_prompt(user_input),
        )
        cleaned = _clean_json(raw)
        try:
            return GoalInterpretation.model_validate_json(cleaned)
        except ValueError as exc:
            raise ValueError("Goal interpretation returned invalid JSON or schema") from exc
