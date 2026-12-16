from .json_utils import extract_json
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .providers.base import BaseLLMProvider
from .schema import GoalInterpretation

_REPAIR = (
    "\n\nYour previous reply was not a valid JSON object for the Goal Interpreter schema. "
    "Reply again with only that JSON object."
)


def _clean_json(text: str) -> str:
    return extract_json(text)


class GoalInterpreter:
    def __init__(self, provider: BaseLLMProvider, max_repairs: int = 0):
        if type(max_repairs) is not int or max_repairs < 0:
            raise ValueError("max_repairs must be a non-negative integer")
        self._provider = provider
        self._max_repairs = max_repairs

    def interpret(self, user_input: str) -> GoalInterpretation:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("Input must be non-empty text")
        user = build_user_prompt(user_input)
        for attempt in range(self._max_repairs + 1):
            raw = self._provider.generate(
                system=SYSTEM_PROMPT,
                user=user if attempt == 0 else user + _REPAIR,
            )
            try:
                return GoalInterpretation.model_validate_json(_clean_json(raw))
            except ValueError as exc:
                error = exc
        raise ValueError("Goal interpretation returned invalid JSON or schema") from error
