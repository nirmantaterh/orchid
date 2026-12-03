"""Conservative model-output parsing, without editing JSON string values."""

import json
import re
from typing import TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


def extract_json(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a non-empty text response")
    text = text.strip()
    try:
        json.loads(text)
        return text
    except ValueError:
        pass
    fence = re.fullmatch(r"```(?:json)?\s*\n?([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
    # Invalid syntax remains invalid. Never guess missing structure or rewrite strings.
    return text


def parse_model(model_class: type[ModelT], text: str) -> ModelT:
    return model_class.model_validate_json(text)
