"""Offline paired summaries for externally graded learning comparisons.

This module consumes caller-supplied rows only. It does not load benchmark
tasks, judge keys, providers, or make network calls.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

GradeStatus = Literal["pass", "fail", "skip"]
LearningArm = Literal["off", "on"]


@dataclass(frozen=True)
class LearningRun:
    task_id: str
    task_group_id: str
    seed: int
    arm: LearningArm
    model_id: str
    budget_id: str
    snapshot_id: str
    environment_fingerprint: str
    grader_id: str
    grader_version: str
    grade: GradeStatus
    calls: int
    latency_ms: float
    fake: bool


def summarize_learning_comparison(
    rows: list[LearningRun],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Summarize paired learning-on/off rows with task-clustered bootstrap CIs.

    Success denominators exclude ``skip`` grades. Calls and latency include all
    completed rows. Paired rows must share task, seed, and task group; all rows
    must share model, budget, snapshot, environment, and grader identity.
    Positive differences mean the learning-on arm had a higher metric value.
    """
    if type(bootstrap_samples) is not int or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer of at least 100")
    if not rows:
        raise ValueError("at least one run row is required")
    for row in rows:
        required_ids = (
            row.task_id, row.task_group_id, row.model_id, row.budget_id,
            row.snapshot_id, row.environment_fingerprint, row.grader_id,
            row.grader_version,
        )
        if any(not isinstance(value, str) or not value.strip() for value in required_ids):
            raise ValueError(
                "task, group, model, budget, snapshot, environment, and "
                "grader IDs must be non-empty"
            )
    consistent_fields = (
        ("model_id", "model_id"),
        ("budget_id", "budget_id"),
        ("snapshot_id", "dataset snapshot"),
        ("environment_fingerprint", "environment"),
        ("grader_id", "grader"),
        ("grader_version", "grader version"),
    )
    for field, label in consistent_fields:
        if len({getattr(row, field) for row in rows}) != 1:
            raise ValueError(f"all runs must use the same {label}")

    by_pair: dict[tuple[str, int], dict[str, LearningRun]] = {}
    task_groups_by_id: dict[str, str] = {}
    for row in rows:
        if type(row.fake) is not bool:
            raise ValueError("fake must be a boolean")
        if row.fake:
            raise ValueError("fake-provider rows are not performance evidence")
        if type(row.seed) is not int or type(row.calls) is not int or row.calls < 0:
            raise ValueError("seed and calls must be integers; calls must be non-negative")
        if (isinstance(row.latency_ms, bool) or not isinstance(row.latency_ms, (int, float))
                or not math.isfinite(row.latency_ms) or row.latency_ms < 0):
            raise ValueError("latency_ms must be finite and non-negative")
        if row.arm not in ("off", "on") or row.grade not in ("pass", "fail", "skip"):
            raise ValueError("invalid arm or external grade status")
        pair = by_pair.setdefault((row.task_id, row.seed), {})
        if row.arm in pair:
            raise ValueError(f"duplicate {row.arm} row for task/seed pair")
        pair[row.arm] = row
        existing_group = task_groups_by_id.setdefault(
            row.task_id, row.task_group_id
        )
        if existing_group != row.task_group_id:
            raise ValueError("each task_id must belong to exactly one task_group_id")

    for key, pair in by_pair.items():
        if set(pair) != {"off", "on"}:
            raise ValueError(f"task/seed pair {key} must contain both learning arms")
        if (pair["off"].model_id != pair["on"].model_id
                or pair["off"].budget_id != pair["on"].budget_id
                or pair["off"].task_group_id != pair["on"].task_group_id):
            raise ValueError(
                f"task/seed pair {key} must match model, budget, and task group"
            )

    task_groups: dict[str, list[dict[str, LearningRun]]] = {}
    for pair in by_pair.values():
        task_groups.setdefault(pair["off"].task_group_id, []).append(pair)
    for pairs in task_groups.values():
        pairs.sort(key=lambda pair: pair["off"].seed)

    rng = random.Random(seed)
    metrics = ("success_rate", "calls_mean", "latency_ms_mean")

    on_rows = [pair["on"] for pair in by_pair.values()]
    off_rows = [pair["off"] for pair in by_pair.values()]
    result: dict[str, object] = {
        "n_tasks": len({task_id for task_id, _ in by_pair}),
        "n_task_groups": len(task_groups),
        "n_pairs": len(by_pair),
        "bootstrap_samples": bootstrap_samples,
        "arms": {},
        "paired_difference_on_minus_off": {},
    }
    arm_output: dict[str, object] = {}
    arms: tuple[LearningArm, LearningArm] = ("off", "on")
    for arm in arms:
        arm_rows = off_rows if arm == "off" else on_rows
        graded = [row for row in arm_rows if row.grade != "skip"]
        success_task_clusters = _task_cluster_count(
            task_groups, "success_rate", arm=arm
        )
        all_task_clusters = _task_cluster_count(task_groups, "calls_mean")
        arm_output[arm] = {
            "graded_runs": len(graded),
            "skipped_grades": len(arm_rows) - len(graded),
            "success_rate": (
                sum(row.grade == "pass" for row in graded) / len(graded)
                if graded else None
            ),
            "success_rate_ci95": _interval(_clustered_bootstrap_values(
                task_groups, "success_rate", rng, bootstrap_samples, arm=arm
            )),
            "success_rate_task_clusters": success_task_clusters,
            "calls_mean": sum(row.calls for row in arm_rows) / len(arm_rows),
            "calls_ci95": _interval(_clustered_bootstrap_values(
                task_groups, "calls_mean", rng, bootstrap_samples, arm=arm
            )),
            "calls_task_clusters": all_task_clusters,
            "latency_ms_mean": sum(row.latency_ms for row in arm_rows) / len(arm_rows),
            "latency_ms_ci95": _interval(_clustered_bootstrap_values(
                task_groups, "latency_ms_mean", rng, bootstrap_samples, arm=arm
            )),
            "latency_ms_task_clusters": all_task_clusters,
        }
    result["arms"] = arm_output

    differences: dict[str, object] = {}
    for metric in metrics:
        values = _paired_values(list(by_pair.values()), metric)
        task_clusters = _task_cluster_count(task_groups, metric)
        differences[metric] = {
            "mean": sum(values) / len(values) if values else None,
            "ci95": _interval(_clustered_bootstrap_values(
                task_groups, metric, rng, bootstrap_samples
            )),
            "paired_n": len(values),
            "task_clusters_n": task_clusters,
        }
    result["paired_difference_on_minus_off"] = differences
    return result


def _paired_values(
    pairs: list[dict[str, LearningRun]], metric: str
) -> list[float]:
    values: list[float] = []
    for pair in pairs:
        off, on = pair["off"], pair["on"]
        if metric == "success_rate":
            if off.grade == "skip" or on.grade == "skip":
                continue
            values.append(float(on.grade == "pass") - float(off.grade == "pass"))
        elif metric == "calls_mean":
            values.append(float(on.calls - off.calls))
        elif metric == "latency_ms_mean":
            values.append(float(on.latency_ms - off.latency_ms))
        else:
            raise ValueError(f"unknown metric: {metric}")
    return values


def _task_cluster_count(
    task_groups: dict[str, list[dict[str, LearningRun]]],
    metric: str,
    *,
    arm: LearningArm | None = None,
) -> int:
    if metric != "success_rate":
        return len(task_groups)
    if arm is not None:
        return sum(
            any(pair[arm].grade != "skip" for pair in pairs)
            for pairs in task_groups.values()
        )
    return sum(
        any(
            pair["off"].grade != "skip" and pair["on"].grade != "skip"
            for pair in pairs
        )
        for pairs in task_groups.values()
    )


def _clustered_bootstrap_values(
    task_groups: dict[str, list[dict[str, LearningRun]]],
    metric: str,
    rng: random.Random,
    bootstrap_samples: int,
    *,
    arm: LearningArm | None = None,
) -> list[float]:
    task_ids = sorted(task_id for task_id, pairs in task_groups.items() if (
        metric != "success_rate"
        or (
            any(pair[arm].grade != "skip" for pair in task_groups[task_id])
            if arm is not None else
            any(
                pair["off"].grade != "skip" and pair["on"].grade != "skip"
                for pair in pairs
            )
        )
    ))
    if len(task_ids) < 2:
        return []

    values: list[float] = []
    for _ in range(bootstrap_samples):
        sampled_task_ids = [rng.choice(task_ids) for _ in task_ids]
        if arm is not None:
            rows = [
                pair[arm]
                for task_id in sampled_task_ids
                for pair in task_groups[task_id]
            ]
            if metric == "success_rate":
                rows = [row for row in rows if row.grade != "skip"]
                sample_value = (
                    sum(row.grade == "pass" for row in rows) / len(rows)
                    if rows else None
                )
            elif metric == "calls_mean":
                sample_value = sum(row.calls for row in rows) / len(rows)
            elif metric == "latency_ms_mean":
                sample_value = sum(row.latency_ms for row in rows) / len(rows)
            else:
                raise ValueError(f"unknown metric: {metric}")
            if sample_value is not None:
                values.append(float(sample_value))
        else:
            sampled_pairs = [
                pair
                for task_id in sampled_task_ids
                for pair in task_groups[task_id]
            ]
            paired = _paired_values(sampled_pairs, metric)
            if paired:
                values.append(sum(paired) / len(paired))
    return values


def _interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return [_quantile(ordered, 0.025), _quantile(ordered, 0.975)]


def _quantile(ordered: list[float], probability: float) -> float:
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight
