"""Fresh-process import and legacy provider compatibility checks."""

import subprocess
import sys

import pytest

from core.orchestrator import Orchestrator
from evaluation.metrics import compute_metrics
from examples.offline_usage import DemoProvider


@pytest.mark.parametrize("module", ["agents", "core", "core.state", "agents.base"])
def test_public_package_import_order(module):
    result = subprocess.run(
        [sys.executable, "-c",
         f"import {module}; from core import Orchestrator; assert callable(Orchestrator)"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_unknown_core_export_raises_attribute_error():
    import core

    with pytest.raises(AttributeError):
        _ = core.not_an_export


def test_generate_only_provider_remains_supported():
    class GenerateOnly:
        def generate(self, system, user):
            return DemoProvider().generate(system, user)

    state, tracer = Orchestrator(GenerateOnly(), enable_debate=False).run("Explain")
    assert state.outcome == "succeeded"
    assert len(tracer.build().model_calls) == 7


def test_running_state_is_not_a_successful_metric():
    state, _ = Orchestrator(DemoProvider(), enable_debate=False).run("Explain")
    assert compute_metrics(state).task_success
    assert not compute_metrics(state.model_copy(update={"outcome": "running"})).task_success
