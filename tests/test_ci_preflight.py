"""CI preflight checks use synthetic locks and wheel names, not private assets."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from scripts import verify_private_dependencies as dependencies


def lock_text():
    return "\n".join(
        f"{name}==1.0 --hash=sha256:" + "a" * 64
        for name in sorted(dependencies.REQUIRED_PACKAGES)
    ) + "\n"


def test_exact_hash_pins_are_accepted_with_comments_and_continuations():
    text = "# Synthetic lock, not real dependency artifacts\n" + lock_text()
    text = text.replace(
        "pydantic==1.0 --hash=sha256:" + "a" * 64,
        "pydantic==1.0 \\\n  --hash=sha256:" + "a" * 64 + " \\\n  --hash=sha256:" + "b" * 64,
    )
    assert dependencies.locked_packages(text) == dependencies.REQUIRED_PACKAGES


@pytest.mark.parametrize(
    "entry",
    [
        "unsafe>=1.0",
        "unsafe==1.* --hash=sha256:" + "a" * 64,
        "unsafe==1.0",
        "unsafe==1.0 --hash=md5:" + "a" * 32,
        "unsafe==1.0 --hash=sha256:short",
        "unsafe @ https://invalid.example/package.whl --hash=sha256:" + "a" * 64,
        "unsafe @ file:///private/package.whl --hash=sha256:" + "a" * 64,
        "--index-url https://invalid.example/simple",
        "--extra-index-url https://invalid.example/simple",
        "--find-links https://invalid.example/wheels",
        "--trusted-host invalid.example",
        "-r another-file.txt",
        "-e .",
        "unsafe[extra]==1.0 --hash=sha256:" + "a" * 64,
        'unsafe==1.0; python_version >= "3.11" --hash=sha256:' + "a" * 64,
    ],
)
def test_network_directives_unpinned_requirements_and_other_formats_are_rejected(entry):
    with pytest.raises(ValueError, match="only exact pins"):
        dependencies.locked_packages(lock_text() + entry + "\n")


def test_canonical_duplicate_pins_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        dependencies.locked_packages(lock_text() + "PyTest_Cov==1.0 --hash=sha256:" + "b" * 64)


def test_required_build_and_test_dependencies_must_be_present():
    with pytest.raises(ValueError, match="dependencies are missing"):
        dependencies.locked_packages("")
    with pytest.raises(ValueError, match="dependencies are missing"):
        dependencies.locked_packages(
            lock_text().replace("setuptools==1.0 --hash=sha256:" + "a" * 64 + "\n", "")
        )


def test_incomplete_continuation_is_rejected():
    with pytest.raises(ValueError, match="incomplete continuation"):
        dependencies.locked_packages(lock_text() + "unsafe==1.0 \\")


@pytest.fixture
def install_inputs(tmp_path):
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    (wheelhouse / "synthetic-1.0-py3-none-any.whl").write_bytes(b"synthetic filename-only input")
    requirements = tmp_path / "requirements-private.txt"
    requirements.write_text(lock_text(), encoding="utf-8")
    return wheelhouse, requirements


def test_local_inputs_return_package_count_and_exact_lock_digest(install_inputs):
    wheelhouse, requirements = install_inputs
    count, digest = dependencies.verify_inputs(wheelhouse, requirements)
    assert count == len(dependencies.REQUIRED_PACKAGES)
    assert digest == hashlib.sha256(requirements.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["source.tar.gz", "note.txt", "subdirectory"])
def test_wheelhouse_rejects_sources_and_nonwheel_entries(install_inputs, name):
    wheelhouse, requirements = install_inputs
    if name == "subdirectory":
        (wheelhouse / name).mkdir()
    else:
        (wheelhouse / name).write_bytes(b"synthetic extra entry")
    with pytest.raises(ValueError, match="only regular wheel"):
        dependencies.verify_inputs(wheelhouse, requirements)


def test_missing_and_empty_wheelhouses_are_rejected(tmp_path):
    requirements = tmp_path / "requirements-private.txt"
    requirements.write_text(lock_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="local wheelhouse"):
        dependencies.verify_inputs(tmp_path / "missing", requirements)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="only regular wheel"):
        dependencies.verify_inputs(empty, requirements)


def test_missing_requirements_are_rejected(install_inputs):
    wheelhouse, requirements = install_inputs
    requirements.unlink()
    with pytest.raises(ValueError, match="trusted requirements"):
        dependencies.verify_inputs(wheelhouse, requirements)


@pytest.mark.parametrize("target", ["wheelhouse", "wheel", "requirements"])
def test_dependency_input_symlinks_are_rejected(install_inputs, tmp_path, target):
    wheelhouse, requirements = install_inputs
    link = tmp_path / ("linked.whl" if target == "wheel" else "linked")
    source = requirements if target == "requirements" else wheelhouse
    if target == "wheel":
        source = next(wheelhouse.iterdir())
        link = wheelhouse / "linked.whl"
    try:
        link.symlink_to(source, target_is_directory=target == "wheelhouse")
    except OSError:
        pytest.skip("Creating symlinks is unavailable on this host")
    with pytest.raises(ValueError):
        dependencies.verify_inputs(
            link if target == "wheelhouse" else wheelhouse,
            link if target == "requirements" else requirements,
        )


def test_dependency_cli_uses_only_synthetic_inputs(install_inputs, monkeypatch, capsys):
    wheelhouse, requirements = install_inputs
    monkeypatch.setattr(
        sys, "argv", ["verify", "--wheelhouse", str(wheelhouse),
                      "--requirements", str(requirements)],
    )
    dependencies.main()
    output = capsys.readouterr().out
    assert "Offline dependency input format verified" in output
    assert "Reviewed" not in output
    assert "6 hash-pinned packages" in output
    assert hashlib.sha256(requirements.read_bytes()).hexdigest() in output


def test_public_workflow_checks_head_sha_and_all_branch_pushes():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "  push:\n  pull_request:" in workflow
    assert "github.event.pull_request.head.sha" in workflow
    assert workflow.count("ref: ${{ env.CANDIDATE_SHA }}") == 2
    assert workflow.count('if [[ "$TESTED_SHA" != "$CANDIDATE_SHA" ]]') == 2
    assert "python -m mypy && python -m mypy scripts" in workflow


def test_private_workflow_installs_offline_before_restoring_fixtures():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github" / "workflows" / "private-benchmark.yml").read_text(
        encoding="utf-8"
    )
    install = workflow.index("- name: Install offline dependencies before fixture access")
    restore = workflow.index("- name: Restore and verify private snapshot")
    run = workflow.index("- name: Run unchanged frozen contracts and offline suite")
    assert install < restore < run
    assert "ref: ${{ inputs.candidate_sha }}" in workflow
    assert 'if [[ "$TESTED_SHA" != "$CANDIDATE_SHA" ]]' in workflow
    assert "--no-index --find-links" in workflow
    assert "--require-hashes" in workflow
    assert "--only-binary=:all:" in workflow
    assert "--no-index --no-deps --no-build-isolation" in workflow
    assert workflow.count('ORCHID_BENCHMARK_FIXTURES: ""') == 2
    assert "pip install" not in workflow[run:]
