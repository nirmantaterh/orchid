"""Property tests for conservative model-output parsing (``json_utils`` + schema).

No other test references ``goal_interpreter.json_utils``. These properties
cover it together with ``GoalInterpretation`` validation:

* valid JSON passes through byte-for-byte, with or without a code fence;
* extraction never edits string values, so no secret or quote is rewritten;
* extraction is idempotent;
* arbitrary text either extracts and parses into a valid model, or fails with a
  validation error: never a crash of another type, never a half-built model;
* every parsed model satisfies the schema bounds.
"""

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from goal_interpreter.json_utils import extract_json, parse_model
from goal_interpreter.schema import GoalInterpretation

text = st.text(alphabet=st.sampled_from(list("ab '\"`{}[]\\\n\u00e9\u4e2d")) | st.characters(exclude_categories=("Cs",)), max_size=60)
interpretations = st.fixed_dictionaries({"goal": text}, optional={
    "subgoals": st.lists(text, max_size=4),
    "complexity": st.integers(1, 10),
    "assumptions": st.lists(text, max_size=3),
    "uncertainty": st.integers(0, 10),
    "initial_strategy": text,
    "success_criteria": st.lists(text, max_size=3),
})
SETTINGS = settings(max_examples=300, deadline=None,
                    suppress_health_check=list(HealthCheck))


@SETTINGS
@given(payload=interpretations, fence=st.sampled_from(["", "```", "```json"]),
       pad=st.sampled_from(["", " ", "\n", "\t\n "]))
def test_valid_json_round_trips_with_or_without_fence(payload, fence, pad):
    body = json.dumps(payload, ensure_ascii=False)
    wrapped = f"{pad}{fence}\n{body}\n```{pad}" if fence else f"{pad}{body}{pad}"
    extracted = extract_json(wrapped)
    assert json.loads(extracted) == payload
    if not fence:
        assert extracted == wrapped.strip()  # unchanged apart from outer whitespace
    else:
        assert extracted == body
    model = parse_model(GoalInterpretation, extracted)
    assert model.goal == payload["goal"]  # string values are never rewritten
    assert 1 <= model.complexity <= 10 and 0 <= model.uncertainty <= 10
    assert extract_json(extracted) == extracted  # idempotent


@SETTINGS
@given(raw=st.text(max_size=200))
def test_arbitrary_text_never_crashes_or_builds_a_partial_model(raw):
    try:
        extracted = extract_json(raw)
    except ValueError:
        assert not raw.strip()  # only blank input is refused outright
        return
    assert extract_json(extracted) == extracted
    try:
        model = parse_model(GoalInterpretation, extracted)
    except ValidationError:
        return
    # If it parsed, the input really was a JSON object satisfying the schema.
    assert isinstance(json.loads(extracted), dict)
    assert GoalInterpretation.model_validate(model.model_dump()) == model


@SETTINGS
@given(payload=interpretations, cut=st.integers(1, 40))
def test_truncated_json_is_never_repaired(payload, cut):
    body = json.dumps(payload, ensure_ascii=False)
    broken = body[: max(1, len(body) - cut)]
    if broken == body:
        return
    try:
        json.loads(broken)
    except ValueError:
        with pytest.raises(ValidationError):
            parse_model(GoalInterpretation, extract_json(broken))


@pytest.mark.parametrize("blank", [None, 3, [], b"{}", "", "  \n\t"])
def test_non_text_and_blank_inputs_are_rejected(blank):
    with pytest.raises(ValueError, match="^Expected a non-empty text response$"):
        extract_json(blank)  # type: ignore[arg-type]
