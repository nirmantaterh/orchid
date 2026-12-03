import pytest

from evaluation.learning_comparison import LearningRun, summarize_learning_comparison


def _row(
    task: str,
    seed: int,
    arm: str,
    grade: str,
    calls: int,
    latency: float,
    *,
    task_group: str | None = None,
    model: str = "model-v1",
    budget: str = "budget-v1",
    snapshot: str = "snapshot-v1",
    environment: str = "environment-v1",
    grader: str = "grader-v1",
    grader_version: str = "1",
    fake: bool = False,
) -> LearningRun:
    return LearningRun(
        task_id=task,
        task_group_id=task_group or task,
        seed=seed,
        arm=arm,  # type: ignore[arg-type]
        model_id=model,
        budget_id=budget,
        snapshot_id=snapshot,
        environment_fingerprint=environment,
        grader_id=grader,
        grader_version=grader_version,
        grade=grade,  # type: ignore[arg-type]
        calls=calls,
        latency_ms=latency,
        fake=fake,
    )


def test_summary_reports_paired_metrics_and_excludes_skipped_grades():
    rows = [
        _row("task-a", 0, "off", "pass", 3, 30),
        _row("task-a", 0, "on", "pass", 4, 40),
        _row("task-a", 1, "off", "fail", 5, 50),
        _row("task-a", 1, "on", "pass", 6, 60),
        _row("task-b", 0, "off", "skip", 2, 20),
        _row("task-b", 0, "on", "fail", 3, 35),
    ]
    result = summarize_learning_comparison(rows, bootstrap_samples=200, seed=17)
    assert result["n_tasks"] == 2
    assert result["n_task_groups"] == 2
    assert result["n_pairs"] == 3
    arms = result["arms"]
    assert arms["off"]["graded_runs"] == 2
    assert arms["off"]["skipped_grades"] == 1
    assert arms["off"]["success_rate"] == 0.5
    assert arms["on"]["success_rate"] == pytest.approx(2 / 3)
    differences = result["paired_difference_on_minus_off"]
    assert differences["success_rate"]["mean"] == 0.5
    assert differences["success_rate"]["paired_n"] == 2
    assert differences["success_rate"]["task_clusters_n"] == 1
    assert differences["success_rate"]["ci95"] is None
    assert differences["calls_mean"]["mean"] == 1.0
    assert differences["calls_mean"]["task_clusters_n"] == 2
    assert differences["latency_ms_mean"]["mean"] == pytest.approx(35 / 3)
    assert len(differences["calls_mean"]["ci95"]) == 2


def test_summary_is_deterministic_for_same_seed():
    rows = [
        _row("task-a", 0, "off", "fail", 3, 30),
        _row("task-a", 0, "on", "pass", 4, 40),
        _row("task-b", 0, "off", "pass", 5, 50),
        _row("task-b", 0, "on", "pass", 5, 45),
    ]
    left = summarize_learning_comparison(rows, bootstrap_samples=150, seed=42)
    right = summarize_learning_comparison(rows, bootstrap_samples=150, seed=42)
    assert left == right


def test_summary_requires_complete_pairs_and_matching_configuration():
    with pytest.raises(ValueError, match="both learning arms"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, 10),
        ])
    with pytest.raises(ValueError, match="same model"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, 10),
            _row("task-a", 0, "on", "pass", 2, 10, model="model-v2"),
        ])
    with pytest.raises(ValueError, match="same budget"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, 10),
            _row("task-a", 0, "on", "pass", 2, 10, budget="budget-v2"),
        ])
    with pytest.raises(ValueError, match="dataset snapshot"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, 10),
            _row("task-a", 0, "on", "pass", 2, 10, snapshot="snapshot-v2"),
        ])
    with pytest.raises(ValueError, match="grader version"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, 10),
            _row("task-a", 0, "on", "pass", 2, 10, grader_version="2"),
        ])


def test_bootstrap_clusters_related_tasks_together():
    rows = [
        _row("task-a", 0, "off", "fail", 2, 10, task_group="family-a"),
        _row("task-a", 0, "on", "pass", 3, 12, task_group="family-a"),
        _row("task-b", 0, "off", "pass", 2, 11, task_group="family-a"),
        _row("task-b", 0, "on", "pass", 2, 11, task_group="family-a"),
        _row("task-c", 0, "off", "fail", 2, 10, task_group="family-b"),
        _row("task-c", 0, "on", "pass", 3, 12, task_group="family-b"),
    ]
    result = summarize_learning_comparison(rows, bootstrap_samples=200)
    assert result["n_tasks"] == 3
    assert result["n_task_groups"] == 2
    assert (
        result["paired_difference_on_minus_off"]["success_rate"]
        ["task_clusters_n"]
        == 2
    )


def test_summary_rejects_duplicate_and_invalid_measurements():
    row = _row("task-a", 0, "off", "pass", 2, 10)
    with pytest.raises(ValueError, match="duplicate"):
        summarize_learning_comparison([
            row,
            row,
            _row("task-a", 0, "on", "pass", 2, 10),
        ])
    with pytest.raises(ValueError, match="latency"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, float("inf")),
            _row("task-a", 0, "on", "pass", 2, 10),
        ])
    with pytest.raises(ValueError, match="bootstrap_samples"):
        summarize_learning_comparison(
            [
                _row("task-a", 0, "off", "pass", 2, 10),
                _row("task-a", 0, "on", "pass", 2, 10),
            ],
            bootstrap_samples=2,
        )
    with pytest.raises(ValueError, match="fake-provider"):
        summarize_learning_comparison([
            _row("task-a", 0, "off", "pass", 2, 10, fake=True),
            _row("task-a", 0, "on", "pass", 2, 10),
        ])


def test_all_skipped_grades_report_no_success_rate_ci():
    result = summarize_learning_comparison([
        _row("task-a", 0, "off", "skip", 2, 10),
        _row("task-a", 0, "on", "skip", 3, 12),
    ], bootstrap_samples=100)
    assert result["arms"]["off"]["success_rate"] is None
    assert result["arms"]["off"]["success_rate_ci95"] is None
    assert result["paired_difference_on_minus_off"]["success_rate"]["mean"] is None
