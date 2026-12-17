"""Public task loader. Does not read expected answers or import runtime code."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent


def verify_freeze(root=None):
    base = Path(root).resolve() if root else ROOT.resolve()
    manifest = json.loads((base / "freeze.json").read_text(encoding="utf-8"))
    from .graders import POLICY_VERSION
    if manifest["policy"] != POLICY_VERSION:
        raise ValueError("grading policy changed since the freeze: " + manifest["policy"])
    for name, expected in manifest["files"].items():
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError("Missing or invalid frozen benchmark file: " + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen benchmark changed: " + name)
    return manifest


def load_tasks(split=None, *, verify=True, root=None):
    base = Path(root) if root else ROOT
    if split not in (None, "development", "holdout"):
        raise ValueError("unknown split")
    if verify:
        verify_freeze(base)
    rows = [json.loads(line) for line in (base / "data/tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate task IDs")
    return [r for r in rows if split is None or r["split"] == split]
