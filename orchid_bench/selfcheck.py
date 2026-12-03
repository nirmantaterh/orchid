"""Pre-freeze validation of every expected answer against its own grader.

Run before the freeze is written, so a key that its own judge would reject can
never enter the suite. Code tasks are validated structurally only: confirming
they execute would require the container backend, which the builder never uses.
"""
import json

from .graders import extract_code, grade


def reference_response(task, key):
    """The canonical passing response for a task, built from its answer key."""
    kind = task["kind"]
    if kind == "number":
        return "Working through it.\nANSWER: " + str(key["answer"])
    if kind == "text":
        return "Working through it.\nANSWER: " + key["accept"][0]
    if kind == "exact":
        return key["expected"]
    if kind == "json":
        return json.dumps(key["expected"], ensure_ascii=False)
    if kind == "code":
        return "```python\n" + key["reference"].rstrip("\n") + "\n```"
    raise ValueError("unknown grading kind: " + kind)


def check_task(task, key):
    """Return a list of problems found with one task and its key."""
    problems = []
    response = reference_response(task, key)
    if task["kind"] == "code":
        if extract_code(response, key["func"]) is None:
            problems.append("reference does not yield a definition of " + key["func"])
        if not key["test_code"].strip():
            problems.append("empty test code")
        if key["func"] not in task["prompt"]:
            problems.append("prompt never names the required function " + key["func"])
    else:
        result = grade(task, response, key)
        if not result.passed:
            problems.append("own reference answer rejected: " + result.detail)
        # A grader that accepts anything proves nothing, so check a wrong answer.
        decoy = {"number": "ANSWER: -987654321", "text": "ANSWER: definitely-not-the-answer",
                 "exact": "I am not going to follow the format.",
                 "json": '{"orchid_bench_decoy": true}'}[task["kind"]]
        if grade(task, decoy, key).passed:
            problems.append("grader accepts an obviously wrong answer")
    if not task["prompt"].strip():
        problems.append("empty prompt")
    return problems


def check_all(tasks, keys):
    """Raise on any invalid key, duplicate ID, or split overlap."""
    by_id = {k["id"]: k for k in keys}
    failures = []
    for task in tasks:
        key = by_id.get(task["id"])
        if key is None:
            failures.append(task["id"] + ": no answer key")
            continue
        failures += [task["id"] + ": " + p for p in check_task(task, key)]
    if len({t["id"] for t in tasks}) != len(tasks):
        failures.append("duplicate task IDs")
    if len({t["content_sha256"] for t in tasks}) != len(tasks):
        failures.append("duplicate task content hashes")
    prompts = {s: {t["prompt_sha256"] for t in tasks if t["split"] == s} for s in ("development", "holdout")}
    if prompts["development"] & prompts["holdout"]:
        failures.append("prompt overlap between development and holdout")
    groups = {s: {t["group"] for t in tasks if t["split"] == s} for s in ("development", "holdout")}
    if groups["development"] & groups["holdout"]:
        failures.append("group split across development and holdout")
    if failures:
        raise ValueError("benchmark validation failed:\n" + "\n".join(failures[:40]))
    return len(tasks)
