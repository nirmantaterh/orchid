"""Deterministic checks for explicit output instructions in a user request.

Only instructions with an unambiguous, checkable shape are detected. Anything
else is left to the model-based finalizer and critic.
"""

import json
import re
from dataclasses import dataclass

_ANSWER_TEMPLATE = re.compile(r"(?im)^\s*ANSWER:\s*<[^>\n]+>\s*$")
_SHORT_ANSWER = re.compile(r"(?i)\bonly the (?:number|short answer)\b")
_JSON_ONLY = re.compile(
    r"(?i)\b(?:output|return|respond with|reply with)\s+only\s+(?:valid\s+)?json\b"
    r"|\boutput only json\b"
)
_JSON_KIND = re.compile(r"(?i)\bas a json (array|object)\b")
_NO_FENCES = re.compile(r"(?i)\bno (?:code )?fences\b")
_PYTHON_BLOCK = re.compile(r"(?i)single\s+```python\s+code block|in a\s+```python\s+code block")
_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n([\s\S]*?)```")
_FORMAT_HINT = re.compile(
    r"(?i)\bend your response with\b|\bin exactly this form\b|\b(?:output|return|respond|reply)"
    r"(?: with)? only\b|\bcode block\b|\bjson\b|\bformat\b"
)


@dataclass(frozen=True)
class OutputContract:
    answer_line: bool = False
    short_answer: bool = False
    json_only: bool = False
    json_kind: str | None = None
    no_fences: bool = False
    python_block: bool = False
    has_format_instructions: bool = False

    @classmethod
    def from_request(cls, request: str) -> "OutputContract":
        kind = _JSON_KIND.search(request)
        json_only = bool(_JSON_ONLY.search(request))
        return cls(
            answer_line=bool(_ANSWER_TEMPLATE.search(request)),
            short_answer=bool(_SHORT_ANSWER.search(request)),
            json_only=json_only,
            json_kind=kind.group(1).lower() if kind and json_only else None,
            no_fences=bool(_NO_FENCES.search(request)),
            python_block=bool(_PYTHON_BLOCK.search(request)),
            has_format_instructions=bool(_FORMAT_HINT.search(request)),
        )

    @property
    def checkable(self) -> bool:
        return self.answer_line or self.json_only or self.python_block

    def rules(self) -> list[str]:
        rules = []
        if self.answer_line:
            rules.append("The last line must be 'ANSWER: <answer>'.")
            if self.short_answer:
                rules.append("After 'ANSWER:' put only the number or short answer.")
        if self.json_only:
            rules.append(
                "The whole response must be valid JSON"
                + (f" (a JSON {self.json_kind})" if self.json_kind else "")
                + " with no surrounding text."
            )
        if self.no_fences:
            rules.append("Do not use code fences.")
        if self.python_block:
            rules.append("Return exactly one ```python code block containing a complete def.")
        return rules

    def violations(self, response: str) -> list[str]:
        text = response.strip()
        found = []
        if self.answer_line:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            last = lines[-1] if lines else ""
            match = re.fullmatch(r"ANSWER:\s*(.+)", last)
            if match is None:
                found.append("Missing final line 'ANSWER: <answer>'.")
            elif self.short_answer and len(match.group(1).split()) > 8:
                found.append("The ANSWER line holds an explanation, not a short answer.")
        if self.json_only:
            try:
                value = json.loads(text)
            except ValueError:
                found.append("The response is not valid JSON on its own.")
            else:
                expected = {"array": list, "object": dict}.get(self.json_kind or "")
                if expected is not None and not isinstance(value, expected):
                    found.append(f"The JSON value is not a JSON {self.json_kind}.")
        if self.no_fences and "```" in text:
            found.append("The response uses code fences.")
        if self.python_block:
            blocks = _FENCE.findall(text)
            python = [body for lang, body in blocks if lang.lower() in ("python", "py")]
            if len(blocks) != 1 or len(python) != 1:
                found.append("The response must contain exactly one ```python code block.")
            elif not re.search(r"(?m)^\s*def \w+\(", python[0]):
                found.append("The python code block has no complete function definition.")
        return found
