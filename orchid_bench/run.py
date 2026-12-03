"""Repeated external evaluation. CLI is offline-only; inject real providers in Python."""
import argparse
import hashlib
import logging
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

from .graders import grade, load_judge_keys, POLICY_VERSION
from .systems import Budget, CountingProvider, RunResult, run_single_call, run_fixed_loop, run_orchid
from .tasks import ROOT, load_tasks, verify_freeze


class OfflineFakeProvider:
    """Plumbing only. Never imports or looks up benchmark expected answers."""
    def __init__(self, seed=0):
        from .recovery import InjectedProvider, scenario_manifest
        self.script = InjectedProvider(scenario_manifest()[0])

    def generate(self, system, user):
        if system.startswith("You are a helpful assistant."):
            return "ANSWER: 0"
        return self.script.generate(system, user)


def evaluate(provider_factory, *, runs=3, seed=0, split="development", systems=("single_call", "fixed_loop", "orchid"), budget=Budget(), tasks=None, adapters=None, model_id="unspecified", fake=False, code_backend=None):
    verify_freeze()
    if runs < 1 or not systems or len(set(systems)) != len(systems):
        raise ValueError("positive runs and distinct systems required")
    registry = {"single_call": run_single_call, "fixed_loop": run_fixed_loop, "orchid": run_orchid}
    if adapters:
        registry.update(adapters)
    if any(s not in registry for s in systems):
        raise ValueError("unknown system")
    tasks = load_tasks(split) if tasks is None else list(tasks)
    keys = load_judge_keys()
    freeze_hash = hashlib.sha256((ROOT / "freeze.json").read_bytes()).hexdigest()
    jobs = [(repeat, task, system) for repeat in range(runs) for task in tasks for system in systems]
    random.Random(seed).shuffle(jobs)
    jobs.sort(key=lambda j: j[0])
    for repeat, task, system in jobs:
        # A fresh provider per job avoids conversation/cache state across systems.
        # The provider factory must apply the supplied model seed where supported.
        job_seed = seed + repeat
        meter = CountingProvider(provider_factory(job_seed), budget)
        start = time.monotonic()
        result, error = RunResult("", 0), None
        try:
            produced = registry[system](meter, task["prompt"])
            if not isinstance(produced, RunResult):
                raise TypeError("adapter must return RunResult")
            result = produced
            outcome = grade(task, result.final_text, keys[task["id"]], code_backend=code_backend)
        except Exception as exc:
            from .graders import Grade
            error = type(exc).__name__
            outcome = Grade("fail", "system or provider error")
        yield dict(task_id=task["id"], category=task["category"], split=task["split"], system=system,
                   run=repeat, seed=job_seed, model_id=model_id, fake=fake,
                   performance_evidence=not fake, freeze_sha256=freeze_hash, policy=POLICY_VERSION,
                   budget=asdict(budget), status=outcome.status, passed=outcome.passed,
                   detail=outcome.detail, error=error, final_text=result.final_text,
                   iterations=result.iterations, self_pass=result.self_pass,
                   wall_seconds=time.monotonic()-start, **meter.snapshot())


def main():
    # The runtime logs every agent step, which would bury the row count.
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true", required=True, help="offline plumbing, never performance evidence")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    selected = load_tasks(args.split)[:args.limit]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse accidental overwrite or mixing incompatible resumed runs.
    with path.open("x", encoding="utf-8") as handle:
        count = 0
        for row in evaluate(OfflineFakeProvider, runs=args.runs, tasks=selected, fake=True, model_id="offline-fake"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            count += 1
    print(f"Wrote {count} offline plumbing rows; NOT model performance evidence")


if __name__ == "__main__":
    main()
