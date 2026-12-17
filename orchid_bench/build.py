"""Offline deterministic builder. Never evaluates downloaded Python programs.

Run once with python -m orchid_bench.build. Existing freeze files are refused.
Source bytes are vendored; this module makes no network requests.
"""
import ast
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from .authored import tasks as authored_tasks
from .legacy_tasks import MATH, FACTS, LOGIC, ANSWER_SUFFIX, CODE_SUFFIX
from .selfcheck import check_all

ROOT = Path(__file__).parent
SEED = 0
HOLDOUT_GROUPS = frozenset({"humaneval-functions"})
REVISIONS = {
    "gsm8k": "3101c7d5072418e28b9008a6636bde82a006892c",
    "humaneval": "b9453e8f1865df0a0057a1383767caa400acfbcf",
    "mbpp": "2d88d558b4f8fb32f5023719b2ea3efe97a6ccd7",
    "legacy": "dc3095c123adba1633ea2b04c0481459b6dbf41f",
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def entry_point(code, test):
    """The tested function MBPP defines, not the outermost call in its assert.

    Several MBPP tests wrap the call (``assert set(f(...)) == ...``), so reading
    the first callee would pick a builtin instead of the task's function.
    """
    defined = {n.name for n in ast.parse(code.replace("\r\n", "\n")).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in re.findall(r"[A-Za-z_]\w*", test):
        if name in defined:
            return name
    raise ValueError("no MBPP entry point shared by its solution and its test")


def generate():
    rows = []
    for original in MATH + FACTS + LOGIC:
        row = dict(original, id="ob-" + original["id"], source="eval-v2", revision=REVISIONS["legacy"])
        # Exact aliases replace eval-v2's substring matching. Require a short answer.
        row["prompt"] += "\nPut only the number or short answer after ANSWER:, not an explanation."
        row["group"] = {"math": "numeric-reasoning", "facts": "factual-recall", "logic": "short-logic"}[row["category"]]
        if row["id"] == "ob-facts-03":
            row["accept"] = ["jane austen", "austen"]
        if row["id"] == "ob-logic-08":
            row["prompt"] = "The sequence is defined by a_n=n(n+1) for integers n>=1. What is a_6?" + ANSWER_SUFFIX + "\nPut only the number or short answer after ANSWER:, not an explanation."
        rows.append(row)
    gsm = read_lines(ROOT / "sources/gsm8k.jsonl")
    if len(gsm) != 1319:
        raise ValueError("unexpected upstream GSM8K test size")
    for i in sorted(random.Random(SEED).sample(range(len(gsm)), 250)):
        r = gsm[i]
        rows.append(dict(id=f"ob-gsm8k-{i:04d}", category="gsm8k", kind="number", prompt=r["question"] + ANSWER_SUFFIX, answer=r["answer"].split("####")[-1].strip().replace(",", ""), tol=1e-6, group="numeric-reasoning", source="GSM8K", revision=REVISIONS["gsm8k"], source_index=i))
    for r in read_lines(ROOT / "sources/HumanEval.jsonl.gz"):
        rows.append(dict(id="ob-he-" + r["task_id"].split("/")[1].zfill(3), category="humaneval", kind="code", prompt="Return the complete function including required imports and helpers.\n\n" + r["prompt"] + CODE_SUFFIX, func=r["entry_point"], test_code=r["test"] + "\ncheck(" + r["entry_point"] + ")\n", reference=r["prompt"] + r["canonical_solution"], prefix="", group="humaneval-functions", source="HumanEval", revision=REVISIONS["humaneval"], source_index=r["task_id"]))
    mbpp = [r for r in read_lines(ROOT / "sources/mbpp.jsonl") if 11 <= r["task_id"] <= 510]
    if len(mbpp) != 500:
        raise ValueError("unexpected upstream MBPP test split size")
    for r in sorted(random.Random(SEED).sample(mbpp, 100), key=lambda x: x["task_id"]):
        entry = entry_point(r["code"], r["test_list"][0])
        rows.append(dict(id=f"ob-mbpp-{r['task_id']:03d}", category="mbpp", kind="code", prompt=r["text"] + "\nExample test:\n" + r["test_list"][0] + CODE_SUFFIX, func=entry, test_code="\n".join(r["test_list"]) + "\n", prefix=r.get("test_setup_code", "") or "", reference=r["code"].replace("\r\n", "\n"), group="mbpp-functions", source="MBPP", revision=REVISIONS["mbpp"], source_index=r["task_id"]))
    rows.extend(authored_tasks())
    return rows


def deduplicate(rows):
    """Reject exact prompts, same code entry point, or near-identical code prose.

    All code remains in one split to prevent cross-dataset algorithm leakage.
    This mechanical screen is not proof of semantic novelty.
    """
    seen_prompts, seen_functions, code_prose = set(), set(), []
    kept, excluded = [], []
    for row in rows:
        norm = re.sub(r"\s+", " ", row["prompt"]).strip().casefold()
        reason = None
        if norm in seen_prompts:
            reason = "identical-prompt"
        if row["kind"] == "code":
            name = row["func"].casefold().replace("_", "")
            prose = norm.replace("return the complete function including required imports and helpers.", "").replace(CODE_SUFFIX.casefold(), "")
            words = re.findall(r"[a-z]+", prose.split("example test:")[0])
            shingles = set(zip(words, words[1:], words[2:]))
            if name in seen_functions:
                reason = "same-entry-point"
            if shingles and any(len(shingles & old) / len(shingles | old) > .55 for old in code_prose):
                reason = "near-duplicate-prose"
            if not reason:
                seen_functions.add(name)
                code_prose.append(shingles)
        if reason:
            excluded.append({"id": row["id"], "reason": reason})
        else:
            kept.append(row)
            seen_prompts.add(norm)
    return kept, excluded


def main():
    if (ROOT / "freeze.json").exists():
        raise SystemExit("Refusing to overwrite an existing benchmark freeze. Create a reviewed version instead.")
    rows, excluded = deduplicate(generate())
    public, keys = [], []
    for row in rows:
        key = {k: row[k] for k in ("answer", "tol", "accept", "reject", "expected", "test_code", "reference", "prefix", "func") if k in row}
        task = {k: v for k, v in row.items() if k not in key}
        # Whole groups are reserved, so no prompt template or source family is split.
        task["split"] = "holdout" if task["group"] in HOLDOUT_GROUPS else "development"
        task["prompt_sha256"] = hashlib.sha256(task["prompt"].encode()).hexdigest()
        task["content_sha256"] = digest(row)
        public.append(task)
        keys.append(dict(id=row["id"], **key))
    if len(public) < 500:
        raise ValueError("suite below minimum size")
    check_all(public, keys)
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    for name, values in (("tasks.jsonl", public), ("judge_keys.jsonl", keys), ("excluded.json", excluded)):
        (data / name).write_bytes(b"".join(canonical(v) + b"\n" for v in values))
    from .recovery import scenario_manifest
    (data / "recovery.json").write_bytes(canonical(scenario_manifest()) + b"\n")
    files = [p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "freeze.json" and p.suffix not in (".pyc", ".log")]
    from .graders import POLICY_VERSION
    manifest = dict(version=1, seed=SEED, policy=POLICY_VERSION, revisions=REVISIONS, answer_quality_tasks=len(public), categories=dict(Counter(t["category"] for t in public)), splits=dict(Counter(t["split"] for t in public)), recovery_scenarios=len(scenario_manifest()), exclusions=len(excluded), files={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})
    (ROOT / "freeze.json").write_bytes(canonical(manifest) + b"\n")
    print(json.dumps({k:v for k,v in manifest.items() if k != "files"}, indent=2))
    print("freeze_sha256=" + hashlib.sha256((ROOT / "freeze.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
