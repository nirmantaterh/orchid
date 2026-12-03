"""Independent deterministic judges. No Orchid critic or host code execution.

Only the final user-visible response is ever graded, for every system.
Code requires an explicitly supplied isolated-container backend.
"""
import ast
import json
import re
import warnings
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

POLICY_VERSION = "external-exact-v1"


@dataclass(frozen=True)
class Grade:
    status: str
    detail: str

    @property
    def passed(self):
        return self.status == "pass"


def extract_answer_line(text):
    lines = text.strip().splitlines() if isinstance(text, str) else []
    if not lines or not lines[-1].startswith("ANSWER: "):
        return None
    value = lines[-1][8:].strip()
    return value or None


def parse_number(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if len(value) > 1024:
        return None
    if any(abs(int(e)) > 1000 for e in re.findall(r"[eE]([+-]?\d+)", value)):
        return None
    # Full-match prevents accepting a correct number in a contradictory answer.
    token = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    if not re.fullmatch(token + r"(?:\s*/\s*" + token + r")?", value):
        return None
    try:
        parts = value.split("/")
        result = Fraction(Decimal(parts[0].strip()))
        if len(parts) == 2:
            result /= Fraction(Decimal(parts[1].strip()))
        return result
    except (ValueError, InvalidOperation, ZeroDivisionError, OverflowError):
        return None


def extract_code(text, func):
    if not isinstance(text, str):
        return None
    match = re.fullmatch(r"\s*```(?:python|py)\s*\n(.*?)\n?```\s*", text, re.S)
    if not match:
        return None
    code = match.group(1)
    try:
        with warnings.catch_warnings():
            # Candidate code is only parsed, so its own lint warnings are noise here.
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func for n in tree.body):
        return None
    return code


def strict_json(value):
    def pairs(items):
        obj = {}
        for key, val in items:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = val
        return obj
    def bad_constant(value):
        raise ValueError("nonfinite JSON value")
    return json.loads(value, object_pairs_hook=pairs, parse_constant=bad_constant)


def same_json(actual, expected):
    # bool and int compare equal in Python; benchmark output types must not.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_json(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same_json(a, b) for a, b in zip(actual, expected))
    return actual == expected


def grade(task, final_text, key, *, code_backend=None):
    if not isinstance(final_text, str) or not final_text.strip():
        return Grade("fail", "missing final response")
    kind = task["kind"]
    if kind == "number":
        got = parse_number(extract_answer_line(final_text))
        expected = parse_number(str(key["answer"]))
        ok = got is not None and expected is not None and abs(got - expected) <= Fraction(str(key.get("tol", 1e-6)))
    elif kind == "text":
        got = extract_answer_line(final_text)
        norm = lambda s: " ".join(s.casefold().split())
        ok = got is not None and norm(got) in {norm(v) for v in key["accept"]}
    elif kind == "exact":
        ok = final_text.replace("\r\n", "\n").strip() == key["expected"]
    elif kind == "json":
        try:
            ok = same_json(strict_json(final_text), key["expected"])
        except (ValueError, TypeError, RecursionError):
            ok = False
    elif kind == "code":
        # A timeout or Python -I subprocess is NOT a sandbox. Never fall back.
        if code_backend is None:
            return Grade("skip", "isolated-container backend not explicitly configured")
        from .sandbox import DockerSandbox
        if not isinstance(code_backend, DockerSandbox):
            raise ValueError("only the explicitly configured DockerSandbox is supported")
        code = extract_code(final_text, key["func"])
        if code is None:
            return Grade("fail", "expected one fenced complete Python function")
        return code_backend.grade(code, key)
    else:
        raise ValueError("unknown grading kind")
    return Grade("pass" if ok else "fail", "external " + kind + " check")


def load_judge_keys(root=None):
    """Judge-side only. Never pass this mapping to a runtime or provider."""
    from .tasks import ROOT, verify_freeze
    base = root or ROOT
    verify_freeze(base)
    rows = [json.loads(line) for line in (base / "data/judge_keys.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r for r in rows}
