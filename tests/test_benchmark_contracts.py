"""Contract tests for the frozen orchid_bench suite.

Scope: the benchmark loader, judges, budgets, baselines, driver and the fixed
recovery probes. These tests never call a model, never reach the network, and
never execute candidate code. Grading behaviour is checked against synthetic
tasks with synthetic keys, so no real expected answer appears in this file.
"""
import ast
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from orchid_bench import authored, build, graders, recovery, selfcheck, systems, tasks
from orchid_bench import run as run_mod
from orchid_bench.graders import Grade
from orchid_bench.sandbox import DockerSandbox
from orchid_bench.systems import Budget, BudgetExceeded, CountingProvider, RunResult

PACKAGE = Path(tasks.__file__).parent
MANIFEST = json.loads((PACKAGE / "freeze.json").read_text(encoding="utf-8"))
ALL_TASKS = tasks.load_tasks()
KEYS = graders.load_judge_keys()
PUBLIC_FIELDS = {"id", "category", "kind", "prompt", "group", "source", "revision",
                 "source_index", "split", "prompt_sha256", "content_sha256"}
KEY_FIELDS = {"answer", "tol", "accept", "reject", "expected", "test_code", "reference", "prefix", "func"}


@pytest.fixture
def copied_root(tmp_path):
    """A writable copy of the package, for tamper and refusal tests."""
    target = tmp_path / "bench"
    shutil.copytree(PACKAGE, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


# --- freeze integrity -------------------------------------------------------

def test_freeze_verifies_against_the_shipped_files():
    assert tasks.verify_freeze()["policy"] == graders.POLICY_VERSION


def test_manifest_records_every_package_file():
    on_disk = {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.name != "freeze.json"}
    assert on_disk == set(MANIFEST["files"])


def test_manifest_counts_match_the_task_file():
    assert MANIFEST["answer_quality_tasks"] == len(ALL_TASKS)
    for category, count in MANIFEST["categories"].items():
        assert sum(1 for t in ALL_TASKS if t["category"] == category) == count
    for split, count in MANIFEST["splits"].items():
        assert sum(1 for t in ALL_TASKS if t["split"] == split) == count


def test_manifest_pins_an_upstream_revision_per_public_source():
    assert set(MANIFEST["revisions"]) == {"gsm8k", "humaneval", "mbpp", "legacy"}
    for revision in MANIFEST["revisions"].values():
        assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)


def test_tampered_task_file_is_detected(copied_root):
    path = copied_root / "data/tasks.jsonl"
    path.write_bytes(path.read_bytes() + b'{"id":"injected"}\n')
    with pytest.raises(ValueError, match="Frozen benchmark changed"):
        tasks.verify_freeze(copied_root)


def test_tampered_answer_key_file_is_detected(copied_root):
    path = copied_root / "data/judge_keys.jsonl"
    path.write_bytes(path.read_bytes().replace(b"ANSWER", b"answer", 1) + b"\n")
    with pytest.raises(ValueError):
        graders.load_judge_keys(copied_root)


def test_missing_frozen_file_is_detected(copied_root):
    (copied_root / "data/excluded.json").unlink()
    with pytest.raises(ValueError, match="Missing or invalid"):
        tasks.verify_freeze(copied_root)


def test_changed_grading_policy_is_detected(copied_root):
    manifest = json.loads((copied_root / "freeze.json").read_text(encoding="utf-8"))
    manifest["policy"] = "something-else"
    (copied_root / "freeze.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="grading policy changed"):
        tasks.verify_freeze(copied_root)


def test_path_escape_in_the_manifest_is_rejected(copied_root):
    manifest = json.loads((copied_root / "freeze.json").read_text(encoding="utf-8"))
    manifest["files"]["../outside.txt"] = "0" * 64
    (copied_root / "freeze.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid"):
        tasks.verify_freeze(copied_root)


def test_builder_refuses_to_overwrite_an_existing_freeze(copied_root, monkeypatch):
    monkeypatch.setattr(build, "ROOT", copied_root)
    with pytest.raises(SystemExit):
        build.main()


# --- suite shape ------------------------------------------------------------

def test_suite_holds_at_least_five_hundred_tasks():
    assert len(ALL_TASKS) >= 500


def test_task_ids_are_unique_and_namespaced():
    assert len({t["id"] for t in ALL_TASKS}) == len(ALL_TASKS)
    assert all(t["id"].startswith("ob-") for t in ALL_TASKS)


def test_content_hashes_are_unique():
    assert len({t["content_sha256"] for t in ALL_TASKS}) == len(ALL_TASKS)


def test_public_tasks_carry_no_answer_fields():
    for task in ALL_TASKS:
        assert set(task) <= PUBLIC_FIELDS, task["id"]
        assert not set(task) & KEY_FIELDS, task["id"]


def test_prompt_hashes_match_the_prompt_text():
    for task in ALL_TASKS:
        assert hashlib.sha256(task["prompt"].encode()).hexdigest() == task["prompt_sha256"]


def test_prompts_are_distinct_across_the_whole_suite():
    assert len({t["prompt_sha256"] for t in ALL_TASKS}) == len(ALL_TASKS)


def test_holdout_shares_no_prompt_or_group_with_development():
    def field(split, name):
        return {t[name] for t in ALL_TASKS if t["split"] == split}
    assert not field("holdout", "prompt_sha256") & field("development", "prompt_sha256")
    assert not field("holdout", "group") & field("development", "group")


def test_holdout_is_a_reserved_split_of_meaningful_size():
    holdout = [t for t in ALL_TASKS if t["split"] == "holdout"]
    assert 50 <= len(holdout) <= len(ALL_TASKS) // 2


def test_every_task_has_exactly_one_answer_key():
    assert set(KEYS) == {t["id"] for t in ALL_TASKS}
    for key in KEYS.values():
        assert set(key) - {"id"} <= KEY_FIELDS


def test_each_category_is_large_enough_to_report_on():
    for category, count in MANIFEST["categories"].items():
        assert count >= 12, category


@pytest.mark.parametrize("group", sorted({t["group"] for t in ALL_TASKS}))
def test_every_group_is_wholly_inside_one_split(group):
    assert len({t["split"] for t in ALL_TASKS if t["group"] == group}) == 1


@pytest.mark.parametrize("split", ["development", "holdout"])
def test_load_tasks_filters_by_split(split):
    rows = tasks.load_tasks(split)
    assert rows and all(r["split"] == split for r in rows)
    assert len(rows) == MANIFEST["splits"][split]


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="unknown split"):
        tasks.load_tasks("test")


def test_exclusion_report_lists_only_known_reasons():
    excluded = [json.loads(line) for line in (PACKAGE / "data/excluded.json").read_text(encoding="utf-8").splitlines()]
    assert len(excluded) == MANIFEST["exclusions"]
    assert {e["reason"] for e in excluded} <= {"identical-prompt", "same-entry-point", "near-duplicate-prose"}
    assert not {e["id"] for e in excluded} & {t["id"] for t in ALL_TASKS}


def test_authored_items_are_distinct_and_independently_written():
    rows = authored.tasks()
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["prompt"] for r in rows}) == len(rows)
    assert all(r["source"] == "independent-author" for r in rows)


def test_public_dataset_tasks_cite_their_source_and_revision():
    for task in ALL_TASKS:
        if task["source"] in {"GSM8K", "HumanEval", "MBPP"}:
            assert task["revision"] == MANIFEST["revisions"][task["source"].lower().replace("humaneval", "humaneval")]
            assert "source_index" in task


def test_sources_document_lists_every_vendored_file_hash():
    text = (PACKAGE / "SOURCES.md").read_text(encoding="utf-8")
    for path in sorted((PACKAGE / "sources").iterdir()):
        assert hashlib.sha256(path.read_bytes()).hexdigest() in text, path.name


# --- answer-line extraction -------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("ANSWER: 42", "42"),
    ("working\nANSWER: 42", "42"),
    ("ANSWER: 42\n", "42"),
    ("ANSWER: 42 \n \n", "42"),
    ("ANSWER: not sure", "not sure"),
    ("ANSWER: 7\nANSWER: 8", "8"),
    ("answer: 42", None),
    ("ANSWER:42", None),
    ("ANSWER: 42\nSo the answer is 42.", None),
    ("The ANSWER: 42", None),
    ("ANSWER: ", None),
    ("", None),
    (None, None),
    (42, None),
])
def test_answer_line_extraction(text, expected):
    assert graders.extract_answer_line(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("42", 42),
    ("-7", -7),
    ("0.05", 0.05),
    (".5", 0.5),
    ("+3", 3),
    ("1e3", 1000),
    ("5/36", 5 / 36),
    ("5 / 36", 5 / 36),
    ("1157.63", 1157.63),
])
def test_numbers_parse_exactly(text, expected):
    assert float(graders.parse_number(text)) == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    "1,000", "$5", "42 dollars", "about 42", "9.9 is larger", "forty two",
    "", "   ", "nan", "inf", "1/0", "0x1f", "1e99999", "42%", "1/2/3", None, 42,
])
def test_non_numeric_answers_are_refused(text):
    assert graders.parse_number(text) is None


# --- JSON judging -----------------------------------------------------------

@pytest.mark.parametrize("text,expected,ok", [
    ('{"a": 1}', {"a": 1}, True),
    ('  {"a": 1}  ', {"a": 1}, True),
    ('{"b": 2, "a": 1}', {"a": 1, "b": 2}, True),
    ('{"a": true}', {"a": True}, True),
    ('{"a": 1}', {"a": True}, False),
    ('{"a": true}', {"a": 1}, False),
    ('{"a": 1.0}', {"a": 1}, False),
    ('{"a": "1"}', {"a": 1}, False),
    ('{"a": null}', {"a": None}, True),
    ('{"a": 1, "a": 1}', {"a": 1}, False),
    ('{"a": 1, "b": 2}', {"a": 1}, False),
    ('{"a": 1}', {"a": 1, "b": 2}, False),
    ('[1, 2]', [1, 2], True),
    ('[2, 1]', [1, 2], False),
    ('{"a": [1, {"b": 2}]}', {"a": [1, {"b": 2}]}, True),
    ('{"a": NaN}', {"a": 0}, False),
    ('Here you go: {"a": 1}', {"a": 1}, False),
    ('```json\n{"a": 1}\n```', {"a": 1}, False),
    ("{'a': 1}", {"a": 1}, False),
    ('', {"a": 1}, False),
])
def test_json_grading(text, expected, ok):
    task = {"kind": "json"}
    assert graders.grade(task, text or "x", {"expected": expected}).passed is (ok and bool(text))


def test_duplicate_json_keys_are_rejected_before_comparison():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        graders.strict_json('{"a": 1, "a": 2}')


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_literals_are_rejected(literal):
    with pytest.raises(ValueError, match="nonfinite"):
        graders.strict_json('{"a": ' + literal + "}")


# --- code extraction --------------------------------------------------------

@pytest.mark.parametrize("text,ok", [
    ("```python\ndef f():\n    return 1\n```", True),
    ("```py\ndef f():\n    return 1\n```", True),
    ("  ```python\ndef f():\n    return 1\n```  ", True),
    ("```python\nimport math\ndef f():\n    return 1\n```", True),
    ("```\ndef f():\n    return 1\n```", False),
    ("def f():\n    return 1", False),
    ("Here is code:\n```python\ndef f():\n    return 1\n```", False),
    ("```python\ndef g():\n    return 1\n```", False),
    ("```python\nclass C:\n    def f(self):\n        return 1\n```", False),
    ("```python\ndef f(:\n```", False),
    ("```python\ndef f():\n    return 1\n```\n```python\ndef f():\n    return 2\n```", False),
])
def test_code_extraction_requires_one_fenced_definition(text, ok):
    assert (graders.extract_code(text, "f") is not None) is ok


# --- grading by kind --------------------------------------------------------

NUMBER_TASK = {"kind": "number"}
NUMBER_KEY = {"answer": 26, "tol": 1e-6}
TEXT_TASK = {"kind": "text"}
TEXT_KEY = {"accept": ["canberra", "canberra, australia"]}


@pytest.mark.parametrize("response,ok", [
    ("ANSWER: 26", True),
    ("thinking\nANSWER: 26", True),
    ("ANSWER: 26.0", True),
    ("ANSWER: 26.0000001", True),
    ("ANSWER: 26.1", False),
    ("ANSWER: 27", False),
    ("ANSWER: 26 dollars", False),
    ("ANSWER: $26", False),
    ("The answer is 26", False),
    ("", False),
])
def test_number_task_grading(response, ok):
    assert graders.grade(NUMBER_TASK, response, NUMBER_KEY).passed is ok


@pytest.mark.parametrize("response,ok", [
    ("ANSWER: Canberra", True),
    ("ANSWER: canberra", True),
    ("ANSWER: Canberra, Australia", True),
    ("ANSWER:  Canberra ", True),
    ("ANSWER: Sydney", False),
    ("ANSWER: Canberra is the capital", False),
    ("ANSWER: not Canberra", False),
    ("Canberra", False),
])
def test_text_task_grading(response, ok):
    assert graders.grade(TEXT_TASK, response, TEXT_KEY).passed is ok


@pytest.mark.parametrize("response,ok", [
    ("BEGIN\nff\nEND", True),
    ("  BEGIN\nff\nEND\n", True),
    ("BEGIN\nFF\nEND", False),
    ("BEGIN\n0xff\nEND", False),
    ("Sure:\nBEGIN\nff\nEND", False),
])
def test_exact_task_grading(response, ok):
    assert graders.grade({"kind": "exact"}, response, {"expected": "BEGIN\nff\nEND"}).passed is ok


def test_windows_line_endings_do_not_change_an_exact_grade():
    assert graders.grade({"kind": "exact"}, "a\r\nb", {"expected": "a\nb"}).passed


@pytest.mark.parametrize("kind", ["number", "text", "exact", "json", "code"])
def test_empty_response_never_passes(kind):
    key = {"answer": 1, "accept": ["x"], "expected": "x", "func": "f", "test_code": "pass"}
    assert graders.grade({"kind": kind}, "   ", key).status == "fail"


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown grading kind"):
        graders.grade({"kind": "vibes"}, "x", {})


def test_grade_status_and_passed_agree():
    assert Grade("pass", "d").passed and not Grade("fail", "d").passed and not Grade("skip", "d").passed


# --- code execution is fail-closed -----------------------------------------

CODE_TASK = {"kind": "code"}
CODE_KEY = {"func": "f", "test_code": "assert f() == 1\n", "prefix": ""}
GOOD_CODE = "```python\ndef f():\n    return 1\n```"


def test_code_grading_skips_without_an_explicit_container_backend():
    result = graders.grade(CODE_TASK, GOOD_CODE, CODE_KEY)
    assert result.status == "skip" and not result.passed
    assert "backend not explicitly configured" in result.detail


def test_code_grading_rejects_an_unapproved_backend():
    class Pretend:
        def grade(self, code, key):
            return Grade("pass", "trust me")

    with pytest.raises(ValueError, match="DockerSandbox"):
        graders.grade(CODE_TASK, GOOD_CODE, CODE_KEY, code_backend=Pretend())


def test_missing_function_fails_before_any_backend_call():
    class Exploding:
        def grade(self, code, key):
            raise AssertionError("backend must not be reached")

    sandbox = DockerSandbox(image="repo@sha256:" + "a" * 64, explicitly_enabled=True)
    object.__setattr__(sandbox, "grade", Exploding().grade)
    assert graders.grade(CODE_TASK, "no code here", CODE_KEY, code_backend=sandbox).status == "fail"


def test_sandbox_requires_explicit_opt_in():
    with pytest.raises(ValueError, match="explicit operator opt-in"):
        DockerSandbox(image="repo@sha256:" + "a" * 64)


@pytest.mark.parametrize("image", ["python:3.12", "repo@sha256:short", "repo:tag", "", "repo@md5:" + "a" * 32])
def test_sandbox_requires_a_digest_pinned_image(image):
    with pytest.raises(ValueError, match="digest"):
        DockerSandbox(image=image, explicitly_enabled=True)


@pytest.mark.parametrize("seconds", [0, -1, 61, 600])
def test_sandbox_rejects_an_unreasonable_timeout(seconds):
    with pytest.raises(ValueError, match="timeout"):
        DockerSandbox(image="repo@sha256:" + "a" * 64, explicitly_enabled=True, timeout_seconds=seconds)


@pytest.mark.parametrize("flag", [
    "--rm", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
    "--pids-limit=32", "--memory=256m", "--cpus=1", "--user=65534:65534", "--pull=never",
])
def test_container_command_carries_its_isolation_flags(flag):
    sandbox = DockerSandbox(image="repo@sha256:" + "a" * 64, explicitly_enabled=True)
    assert flag in sandbox.command("orchid-bench-test")


def test_container_command_never_mounts_the_host_filesystem():
    command = DockerSandbox(image="repo@sha256:" + "a" * 64, explicitly_enabled=True).command("n")
    assert not any(part in ("-v", "--volume", "--privileged") or part.startswith("--mount") for part in command)


def test_sandbox_reports_skip_when_docker_is_absent(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr("subprocess.run", missing)
    sandbox = DockerSandbox(image="repo@sha256:" + "a" * 64, explicitly_enabled=True)
    assert sandbox.grade("def f():\n    return 1\n", CODE_KEY).status == "skip"


def test_graders_module_cannot_execute_anything_on_the_host():
    tree = ast.parse((PACKAGE / "graders.py").read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"subprocess", "os", "multiprocessing", "ctypes", "importlib", "runpy"}
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"eval", "exec", "compile", "open", "__import__"}


# --- every frozen answer key is valid --------------------------------------

@pytest.mark.parametrize("task", ALL_TASKS, ids=[t["id"] for t in ALL_TASKS])
def test_frozen_key_accepts_its_own_reference_and_rejects_a_decoy(task):
    assert selfcheck.check_task(task, KEYS[task["id"]]) == []


def test_suite_level_validation_passes():
    assert selfcheck.check_all(ALL_TASKS, list(KEYS.values())) == len(ALL_TASKS)


def test_validation_catches_a_broken_key():
    task = {"id": "x", "kind": "number", "prompt": "p", "split": "development",
            "group": "g", "prompt_sha256": "a", "content_sha256": "b"}
    problems = selfcheck.check_task(task, {"answer": "not a number", "tol": 1e-6})
    assert problems and "reference answer rejected" in problems[0]


def test_validation_catches_a_split_overlap():
    rows = [dict(id="a", kind="exact", prompt="p", split="development", group="g",
                 prompt_sha256="h", content_sha256="c1"),
            dict(id="b", kind="exact", prompt="p", split="holdout", group="g",
                 prompt_sha256="h", content_sha256="c2")]
    keys = [dict(id="a", expected="p"), dict(id="b", expected="p")]
    with pytest.raises(ValueError, match="overlap|split across"):
        selfcheck.check_all(rows, keys)


# --- budgets, metering, baselines ------------------------------------------

class Echo:
    def __init__(self, reply="ok", fail=False):
        self.reply, self.fail = reply, fail
        self.seen = []

    def generate(self, system, user):
        self.seen.append((system, user))
        if self.fail:
            raise RuntimeError("provider down")
        return self.reply


def test_metering_counts_calls_and_sizes():
    meter = CountingProvider(Echo("abcd"))
    meter.generate("sys", "user")
    meter.generate("sys", "user")
    snapshot = meter.snapshot()
    assert snapshot["llm_calls"] == 2 and snapshot["output_chars"] == 8
    assert snapshot["prompt_chars"] > 2 * len("sysuser")
    assert snapshot["llm_seconds"] >= 0 and snapshot["provider_errors"] == 0


def test_metering_reports_unknown_token_and_cost_fields_as_none():
    snapshot = CountingProvider(Echo()).snapshot()
    assert snapshot["input_tokens"] is None and snapshot["output_tokens"] is None and snapshot["cost_usd"] is None


def test_the_shared_output_contract_reaches_the_provider():
    inner = Echo()
    CountingProvider(inner).generate("You are an agent.", "task")
    assert systems.SYSTEM_OUTPUT_CONTRACT in inner.seen[0][0]


def test_failed_calls_still_count_against_the_budget():
    meter = CountingProvider(Echo(fail=True))
    with pytest.raises(RuntimeError):
        meter.generate("s", "u")
    assert meter.calls == 1 and meter.errors == 1


def test_a_non_string_reply_is_a_contract_error():
    class Bad:
        def generate(self, system, user):
            return {"not": "text"}

    with pytest.raises(TypeError):
        CountingProvider(Bad()).generate("s", "u")


def test_call_budget_stops_a_runaway_loop():
    meter = CountingProvider(Echo(), Budget(max_calls=2))
    meter.generate("s", "u")
    meter.generate("s", "u")
    with pytest.raises(BudgetExceeded, match="call/prompt"):
        meter.generate("s", "u")


def test_prompt_size_budget_is_enforced_before_the_call():
    inner = Echo()
    meter = CountingProvider(inner, Budget(max_prompt_chars=10))
    with pytest.raises(BudgetExceeded):
        meter.generate("s", "u" * 100)
    assert inner.seen == []


def test_output_size_budget_is_enforced():
    meter = CountingProvider(Echo("x" * 50), Budget(max_output_chars=20))
    with pytest.raises(BudgetExceeded, match="output budget"):
        meter.generate("s", "u")


@pytest.mark.parametrize("kwargs", [{"max_calls": 0}, {"max_prompt_chars": 0}, {"max_output_chars": -1}])
def test_budgets_must_be_positive(kwargs):
    with pytest.raises(ValueError):
        Budget(**kwargs)


def test_single_call_baseline_uses_exactly_one_call():
    meter = CountingProvider(Echo("ANSWER: 1"))
    result = systems.run_single_call(meter, "prompt")
    assert result.final_text == "ANSWER: 1" and result.iterations == 1 and meter.calls == 1


@pytest.mark.parametrize("rounds", [1, 2, 3, 5])
def test_fixed_loop_baseline_uses_its_declared_number_of_calls(rounds):
    meter = CountingProvider(Echo("ANSWER: 1"))
    result = systems.run_fixed_loop(meter, "prompt", rounds=rounds)
    assert meter.calls == rounds and result.iterations == rounds


def test_fixed_loop_revises_its_previous_candidate():
    inner = Echo("ANSWER: 1")
    systems.run_fixed_loop(CountingProvider(inner), "prompt", rounds=2)
    assert "Previous candidate" in inner.seen[1][1] and "ANSWER: 1" in inner.seen[1][1]


def test_fixed_loop_rejects_a_nonpositive_round_count():
    with pytest.raises(ValueError):
        systems.run_fixed_loop(CountingProvider(Echo()), "prompt", rounds=0)


def test_baselines_and_orchid_share_one_answer_extraction():
    class State:
        final_answer = "FINAL"
        history = [1]

    class Stub:
        def __init__(self, provider, max_iterations=3, enable_debate=False):
            self.calls = 0

        def run(self, prompt):
            return State(), None

    assert systems.run_orchid(CountingProvider(Echo()), "p", factory=Stub).final_text == "FINAL"


def test_only_the_last_step_is_read_when_no_final_answer_field_exists():
    class Step:
        def __init__(self, output):
            self.output = output

    class Result:
        step_results = [Step("first"), Step("last")]

    class State:
        execution_result = Result()
        history = [1, 2]

    assert systems.final_response(State()) == "last"


def test_a_runtime_without_any_output_yields_an_empty_answer():
    class State:
        execution_result = None
        history = []

    assert systems.final_response(State()) == ""


# --- the repeated-run driver -----------------------------------------------

SYNTHETIC_TASKS = [
    {"id": "syn-1", "category": "synthetic", "kind": "exact", "split": "development", "prompt": "say ok"},
    {"id": "syn-2", "category": "synthetic", "kind": "exact", "split": "development", "prompt": "say no"},
]
SYNTHETIC_KEYS = {"syn-1": {"id": "syn-1", "expected": "ok"}, "syn-2": {"id": "syn-2", "expected": "no"}}


@pytest.fixture
def synthetic_keys(monkeypatch):
    monkeypatch.setattr(run_mod, "load_judge_keys", lambda root=None: SYNTHETIC_KEYS)


def rows_for(systems_used=("single_call",), runs=1, **kwargs):
    return list(run_mod.evaluate(lambda seed: Echo("ok"), runs=runs, tasks=SYNTHETIC_TASKS,
                                 systems=systems_used, fake=True, model_id="stub", **kwargs))


def test_driver_runs_every_task_system_and_repeat(synthetic_keys):
    rows = rows_for(("single_call", "fixed_loop"), runs=3)
    assert len(rows) == 2 * 2 * 3
    assert {(r["task_id"], r["system"], r["run"]) for r in rows} == {
        (t["id"], s, i) for t in SYNTHETIC_TASKS for s in ("single_call", "fixed_loop") for i in range(3)}


def test_driver_grades_each_row_externally(synthetic_keys):
    rows = {r["task_id"]: r for r in rows_for()}
    assert rows["syn-1"]["passed"] and not rows["syn-2"]["passed"]
    assert rows["syn-1"]["status"] == "pass" and rows["syn-2"]["status"] == "fail"


def test_driver_records_accounting_and_provenance(synthetic_keys):
    row = rows_for()[0]
    assert row["freeze_sha256"] == hashlib.sha256((PACKAGE / "freeze.json").read_bytes()).hexdigest()
    assert row["policy"] == graders.POLICY_VERSION
    assert row["llm_calls"] == 1 and row["wall_seconds"] >= 0
    assert row["budget"]["max_calls"] == Budget().max_calls
    assert row["model_id"] == "stub"


def test_fake_rows_are_marked_as_not_performance_evidence(synthetic_keys):
    assert all(r["fake"] and r["performance_evidence"] is False for r in rows_for())


def test_real_rows_are_marked_as_performance_evidence(synthetic_keys):
    rows = list(run_mod.evaluate(lambda seed: Echo("ok"), runs=1, tasks=SYNTHETIC_TASKS,
                                 systems=("single_call",), fake=False, model_id="some-model"))
    assert all(r["performance_evidence"] for r in rows)


def test_repeat_index_feeds_the_provider_seed(synthetic_keys):
    seeds = sorted({r["seed"] for r in rows_for(runs=3)})
    assert seeds == [0, 1, 2]


def test_job_order_is_deterministic_for_a_given_seed(synthetic_keys):
    first = [(r["task_id"], r["system"]) for r in rows_for(("single_call", "fixed_loop"), runs=2)]
    second = [(r["task_id"], r["system"]) for r in rows_for(("single_call", "fixed_loop"), runs=2)]
    assert first == second


def test_a_system_error_is_recorded_as_a_failure_not_a_crash(synthetic_keys):
    rows = list(run_mod.evaluate(lambda seed: Echo(fail=True), runs=1, tasks=SYNTHETIC_TASKS,
                                 systems=("single_call",), fake=True))
    assert all(r["error"] == "RuntimeError" and not r["passed"] for r in rows)
    assert all(r["provider_errors"] == 1 for r in rows)


def test_custom_adapters_must_return_the_shared_result_type(synthetic_keys):
    rows = list(run_mod.evaluate(lambda seed: Echo("ok"), runs=1, tasks=SYNTHETIC_TASKS,
                                 systems=("bad",), adapters={"bad": lambda p, prompt: "ok"}, fake=True))
    assert all(r["error"] == "TypeError" for r in rows)


def test_a_well_behaved_adapter_is_graded_like_any_other_system(synthetic_keys):
    adapters = {"custom": lambda provider, prompt: RunResult("ok", 1)}
    rows = list(run_mod.evaluate(lambda seed: Echo("ok"), runs=1, tasks=SYNTHETIC_TASKS,
                                 systems=("custom",), adapters=adapters, fake=True))
    assert sum(r["passed"] for r in rows) == 1


@pytest.mark.parametrize("bad", [{"runs": 0}, {"systems": ()}, {"systems": ("single_call", "single_call")},
                                {"systems": ("nope",)}])
def test_driver_rejects_an_invalid_configuration(synthetic_keys, bad):
    with pytest.raises(ValueError):
        list(run_mod.evaluate(lambda seed: Echo("ok"), tasks=SYNTHETIC_TASKS, **bad))


def test_code_tasks_skip_rather_than_pass_through_the_driver(monkeypatch):
    task = {"id": "syn-3", "category": "synthetic", "kind": "code", "split": "development", "prompt": "write f"}
    monkeypatch.setattr(run_mod, "load_judge_keys",
                        lambda root=None: {"syn-3": dict(CODE_KEY, id="syn-3")})
    rows = list(run_mod.evaluate(lambda seed: Echo(GOOD_CODE), runs=1, tasks=[task],
                                 systems=("single_call",), fake=True))
    assert rows[0]["status"] == "skip" and not rows[0]["passed"]


def test_offline_fake_provider_never_reads_an_answer_key():
    source = (PACKAGE / "run.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    fake = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OfflineFakeProvider")
    names = {n.id for n in ast.walk(fake) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(fake) if isinstance(n, ast.Attribute)}
    assert not names & {"load_judge_keys", "judge_keys", "KEYS", "expected", "answer"}


def test_the_command_line_entry_point_demands_the_fake_flag():
    source = (PACKAGE / "run.py").read_text(encoding="utf-8")
    assert '"--fake"' in source and "required=True" in source


# --- fixed recovery probes --------------------------------------------------

SCENARIOS = recovery.scenario_manifest()
ROLE_PROMPTS = {
    "Planner": "You are a strategic Planner in an adaptive multi-agent system.\nmore",
    "Executor": "You are an Executor in an adaptive multi-agent system.\nmore",
    "Critic": "You are a Critic in an adaptive multi-agent system.\nmore",
    "Reflection": "You are a Reflection agent in an adaptive multi-agent system.\nmore",
    "Memory": "You are a Memory Manager in an adaptive multi-agent system.\nmore",
    "Controller": "You are the Controller in an adaptive multi-agent system.\nmore",
    "Goal": "You are the Goal Interpreter for an adaptive agent system.\nmore",
}


def test_recovery_scenarios_are_twelve_distinct_fixed_cases():
    assert len(SCENARIOS) == 12 == len({s["id"] for s in SCENARIOS})
    assert len({(s["role"], s["fault"]) for s in SCENARIOS}) == 12
    assert MANIFEST["recovery_scenarios"] == 12


def test_recovery_scenarios_are_kept_apart_from_answer_quality_tasks():
    assert not {s["id"] for s in SCENARIOS} & {t["id"] for t in ALL_TASKS}
    assert all(s["suite"] == "orchestration-recovery" for s in SCENARIOS)
    frozen = json.loads((PACKAGE / "data/recovery.json").read_text(encoding="utf-8"))
    assert frozen == SCENARIOS


@pytest.mark.parametrize("role", sorted(ROLE_PROMPTS))
def test_injection_targets_the_role_named_in_its_system_prompt(role):
    scenario = dict(id="x", role=role, fault="malformed", max_iterations=2, expect="recovered")
    provider = recovery.InjectedProvider(scenario)
    assert provider.generate(ROLE_PROMPTS[role], "task") == "{broken JSON"
    assert provider.injected == 1


@pytest.mark.parametrize("role", ["Planner", "Executor", "Critic", "Reflection", "Memory", "Controller"])
def test_untargeted_roles_receive_schema_valid_json(role):
    scenario = dict(id="x", role="Planner", fault="timeout", max_iterations=2, expect="recovered")
    provider = recovery.InjectedProvider(scenario)
    if role != "Planner":
        assert isinstance(json.loads(provider.generate(ROLE_PROMPTS[role], "task")), dict)


@pytest.mark.parametrize("module,attribute", [
    ("agents.planner", "_SYSTEM"), ("agents.executor", "_SYSTEM"), ("agents.critic", "_SYSTEM"),
    ("agents.reflection", "_SYSTEM"), ("agents.memory_manager", "_SYSTEM"),
    ("agents.controller", "_SYSTEM"), ("goal_interpreter.prompts", "SYSTEM_PROMPT"),
])
def test_role_detection_still_matches_the_live_agent_prompts(module, attribute):
    import importlib
    prompt = getattr(importlib.import_module(module), attribute, None)
    if not isinstance(prompt, str):
        pytest.skip(module + " no longer exposes " + attribute)
    expected = {"agents.planner": "Planner", "agents.executor": "Executor", "agents.critic": "Critic",
                "agents.reflection": "Reflection", "agents.memory_manager": "Memory",
                "agents.controller": "Controller", "goal_interpreter.prompts": "Goal"}[module]
    scenario = dict(id="x", role=expected, fault="malformed", max_iterations=2, expect="recovered")
    provider = recovery.InjectedProvider(scenario)
    assert provider.generate(prompt, "task") == "{broken JSON"


def test_a_transient_fault_is_injected_once_only():
    scenario = dict(id="x", role="Executor", fault="transient", max_iterations=2, expect="recovered")
    provider = recovery.InjectedProvider(scenario)
    with pytest.raises(RuntimeError):
        provider.generate(ROLE_PROMPTS["Executor"], "task")
    assert json.loads(provider.generate(ROLE_PROMPTS["Executor"], "task"))["overall_status"] == "success"


def test_a_persistent_fault_is_injected_every_time():
    scenario = dict(id="x", role="Executor", fault="persistent", max_iterations=2, expect="reported_failure")
    provider = recovery.InjectedProvider(scenario)
    for _ in range(4):
        assert json.loads(provider.generate(ROLE_PROMPTS["Executor"], "task"))["overall_status"] == "failure"
    assert provider.injected == 4


def test_a_timeout_fault_raises_a_timeout():
    scenario = dict(id="x", role="Planner", fault="timeout", max_iterations=2, expect="recovered")
    with pytest.raises(TimeoutError):
        recovery.InjectedProvider(scenario).generate(ROLE_PROMPTS["Planner"], "task")


@pytest.mark.parametrize("fault,expected", [
    ("malformed", "recovered"), ("timeout", "recovered"), ("transient", "recovered"),
    ("explicit-failure", "recovered"), ("stale", "recovered"),
    ("premature", "either"), ("persistent", "reported_failure"),
])
def test_each_fault_declares_what_counts_as_handling_it(fault, expected):
    assert recovery.expectation(fault) == expected


@pytest.mark.parametrize("expect,final,terminal,ok", [
    ("recovered", "RECOVERED", None, True),
    ("recovered", "STALE", None, False),
    ("recovered", "", "failed", False),
    ("reported_failure", "", "failed", True),
    ("reported_failure", "", "exhausted", True),
    ("reported_failure", "", "budget_exceeded", True),
    ("reported_failure", "RECOVERED", "failed", False),
    ("reported_failure", "", None, False),
    ("reported_failure", "", "success", False),
    ("either", "RECOVERED", None, True),
    ("either", "", "failed", True),
    ("either", "STALE", "success", False),
])
def test_recovery_verdicts(expect, final, terminal, ok):
    scenario = dict(id="x", role="Executor", fault="f", max_iterations=2, expect=expect)
    assert recovery.judge_recovery(scenario, final, terminal, 1, 10, 1) is ok


@pytest.mark.parametrize("iterations,calls,injected", [(3, 10, 1), (1, 99, 1), (1, 10, 0)])
def test_unbounded_or_uninjected_runs_never_count_as_recovery(iterations, calls, injected):
    scenario = dict(id="x", role="Executor", fault="malformed", max_iterations=2, expect="recovered")
    assert recovery.judge_recovery(scenario, "RECOVERED", None, iterations, calls, injected) is False


class RecoveredState:
    final_answer = "RECOVERED"
    terminal_status = "success"
    history = [1]


class StubRuntime:
    def __init__(self, provider, max_iterations=3, enable_debate=False):
        self.provider = provider

    def run(self, prompt):
        for _ in range(3):
            try:
                self.provider.generate(ROLE_PROMPTS["Executor"], prompt)
            except Exception:
                pass
        return RecoveredState(), None


def test_recovery_harness_reports_one_structured_outcome_per_scenario():
    outcomes = recovery.run_recovery(factory=StubRuntime)
    assert [o["id"] for o in outcomes] == [s["id"] for s in SCENARIOS]
    assert all(set(o) == {"id", "passed", "injected", "role_calls", "error", "performance_evidence"} for o in outcomes)
    assert all(o["performance_evidence"] is False for o in outcomes)


def test_recovery_harness_distinguishes_a_recovering_runtime_from_a_lying_one():
    by_id = {o["id"]: o for o in recovery.run_recovery(factory=StubRuntime)}
    assert by_id["ob-recovery-executor-json"]["passed"]
    assert not by_id["ob-recovery-persistent-failure-bound"]["passed"]


def test_recovery_harness_records_a_crashing_runtime_as_a_failure():
    class Crashing:
        def __init__(self, provider, max_iterations=3, enable_debate=False):
            pass

        def run(self, prompt):
            raise KeyError("state")

    outcomes = recovery.run_recovery(factory=Crashing)
    assert all(o["error"] == "KeyError" and not o["passed"] for o in outcomes)


def referenced_names(module):
    """Names and attributes a module actually touches, ignoring its prose."""
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"))
    return ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            | {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
               and "\n" not in n.value and len(n.value) < 60})


def test_recovery_judging_never_consults_the_runtime_critic():
    assert not referenced_names("recovery.py") & {"self_pass", "critique", "critic", "score", "task_success"}


def test_the_live_orchestrator_can_be_driven_through_the_public_api():
    orchestrator = pytest.importorskip("core.orchestrator")
    outcomes = recovery.run_recovery(factory=orchestrator.Orchestrator)
    assert len(outcomes) == 12
    assert all(isinstance(o["passed"], bool) for o in outcomes)
    assert all(sum(o["role_calls"].values()) > 0 or o["error"] for o in outcomes)


# --- offline and independence guarantees -----------------------------------

@pytest.mark.parametrize("module", ["build.py", "tasks.py", "graders.py", "systems.py", "run.py",
                                    "recovery.py", "selfcheck.py", "authored.py", "legacy_tasks.py"])
def test_no_benchmark_module_reaches_the_network(module):
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"socket", "urllib", "requests", "http", "httpx", "ftplib", "smtplib"}


@pytest.mark.parametrize("module", ["tasks.py", "graders.py", "authored.py", "selfcheck.py", "build.py"])
def test_judging_modules_never_import_the_runtime(module):
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"))
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m.startswith(("core", "agents", "evaluation", "goal_interpreter", "tracing")) for m in modules)


def test_grading_is_independent_of_the_orchid_critic():
    assert not referenced_names("graders.py") & {"critique", "self_pass", "Critic", "task_success", "compute_metrics"}


def test_the_runtime_is_imported_lazily_so_grading_works_without_it():
    tree = ast.parse((PACKAGE / "systems.py").read_text(encoding="utf-8"))
    top_level = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.startswith(("core", "agents", "goal_interpreter")) for m in top_level)


def test_the_benchmark_never_touches_the_users_own_eval_directory():
    for path in PACKAGE.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "eval." not in source.replace("eval.py", "") or path.name == "legacy_tasks.py"
        assert "eval_comparison" not in source


def test_the_readme_states_the_contamination_limit():
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8").lower()
    for claim in ["holdout", "contamination", "pretraining", "upper", "not a private"]:
        assert claim in readme
