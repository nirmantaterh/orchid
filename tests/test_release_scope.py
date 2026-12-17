"""Release checks use fabricated archives and fixtures, never private assets."""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts import check_release_artifacts as release
from scripts import stage_private_benchmark_fixtures as private


@pytest.mark.parametrize(
    "name",
    [
        "orchid_bench/data/judge_keys.jsonl",
        "orchid_bench/data/nested/tasks.jsonl",
        "orchid-orchestrator-0.2.0/orchid_bench/sources/gsm8k.jsonl",
        "orchid_orchestrator-0.2.0/eval/output.json",
        "reports/note.md",
        "research_notes/source.json",
        "eval_comparison.log",
        ".env",
        "package/.env.local",
        "elsewhere/judge_keys.jsonl",
        "../outside",
        "/absolute",
        "C:\\absolute\\file",
    ],
)
def test_private_or_unsafe_names_are_rejected(name):
    assert release.forbidden_paths([name]) == [name]


def test_public_code_notices_and_freeze_metadata_are_allowed():
    names = [
        "core/orchestrator.py",
        "orchid_bench/graders.py",
        "orchid_bench/README.md",
        "orchid_bench/freeze.json",
        "docs/RELEASE_SCOPE.md",
        "tests/test_benchmark_contracts.py",
    ]
    assert release.forbidden_paths(names) == []


def archive(path, name="core/__init__.py"):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path, "w") as output:
            output.writestr(name, b"synthetic fixture")
    else:
        with tarfile.open(path, "w:gz") as output:
            member = tarfile.TarInfo("orchid-orchestrator-0.2.0/" + name)
            member.size = len(b"synthetic fixture")
            output.addfile(member, io.BytesIO(b"synthetic fixture"))


@pytest.mark.parametrize("filename", ["test.whl", "test.tar.gz"])
def test_archive_checks_both_formats(tmp_path, filename):
    path = tmp_path / filename
    archive(path)
    release.check_archive(path)
    archive(path, "orchid_bench/data/nested/tasks.jsonl")
    with pytest.raises(ValueError, match="private or unsafe"):
        release.check_archive(path)


def test_source_archive_cannot_link_to_private_assets(tmp_path):
    path = tmp_path / "test.tar.gz"
    with tarfile.open(path, "w:gz") as output:
        member = tarfile.TarInfo("orchid-orchestrator-0.2.0/public")
        member.type = tarfile.SYMTYPE
        member.linkname = "orchid_bench/data/tasks.jsonl"
        output.addfile(member)
    with pytest.raises(ValueError, match="private or unsafe"):
        release.check_archive(path)


def test_release_cli_requires_both_formats(tmp_path, monkeypatch, capsys):
    archive(tmp_path / "test.whl")
    monkeypatch.setattr(sys, "argv", ["check", "--artifact-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="Both a wheel"):
        release.main()
    archive(tmp_path / "test.tar.gz")
    release.main()
    assert "passed for 2 archives" in capsys.readouterr().out


def test_tracked_check_rejects_force_added_private_file(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        assert command == ["git", "-C", str(tmp_path), "ls-files", "-z"]
        return subprocess.CompletedProcess(command, 0, b"orchid_bench/data/tasks.jsonl\0")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="Git tracks private"):
        release.check_tracked(tmp_path)


@pytest.fixture
def snapshot(tmp_path):
    source = tmp_path / "snapshot"
    (source / "data" / "nested").mkdir(parents=True)
    (source / "sources").mkdir()
    (source / "data" / "nested" / "fake.jsonl").write_bytes(b"fabricated fixture, not a task\n")
    (source / "sources" / "fake.txt").write_bytes(b"fabricated source\n")
    checkout = tmp_path / "checkout"
    (checkout / "orchid_bench").mkdir(parents=True)
    return source, checkout


def test_pinned_fixture_copy_preserves_original_and_exact_names(snapshot):
    source, checkout = snapshot
    digest = private.fingerprint(source)
    before = (source / "data" / "nested" / "fake.jsonl").read_bytes()
    private.stage_fixtures(source, checkout, digest)
    assert private.fingerprint(checkout / "orchid_bench") == digest
    assert (source / "data" / "nested" / "fake.jsonl").read_bytes() == before
    assert (checkout / "orchid_bench" / "data" / "nested" / "fake.jsonl").read_bytes() == before
    with pytest.raises(ValueError, match="overwrite"):
        private.stage_fixtures(source, checkout, digest)


def test_fingerprint_covers_file_names_and_bytes(snapshot):
    source, _ = snapshot
    original = private.fingerprint(source)
    path = source / "sources" / "fake.txt"
    path.write_bytes(b"changed synthetic bytes\n")
    changed = private.fingerprint(source)
    assert changed != original
    path.rename(path.with_name("renamed.txt"))
    assert private.fingerprint(source) != changed


@pytest.mark.parametrize("digest", ["", "0" * 64, "Z" * 64, "0" * 63])
def test_bad_pin_never_creates_destination_assets(snapshot, digest):
    source, checkout = snapshot
    with pytest.raises(ValueError):
        private.stage_fixtures(source, checkout, digest)
    assert not (checkout / "orchid_bench" / "data").exists()
    assert not (checkout / "orchid_bench" / "sources").exists()


def test_existing_destination_is_not_overwritten(snapshot):
    source, checkout = snapshot
    existing = checkout / "orchid_bench" / "sources"
    existing.mkdir()
    sentinel = existing / "user.txt"
    sentinel.write_bytes(b"user work")
    with pytest.raises(ValueError, match="overwrite"):
        private.stage_fixtures(source, checkout, private.fingerprint(source))
    assert sentinel.read_bytes() == b"user work"
    assert not (checkout / "orchid_bench" / "data").exists()


def test_overlapping_snapshot_and_checkout_are_rejected(snapshot):
    source, _ = snapshot
    with pytest.raises(ValueError, match="separate"):
        private.stage_fixtures(source, source, private.fingerprint(source))


def test_partial_copy_rolls_back_only_new_destination_assets(snapshot, monkeypatch):
    source, checkout = snapshot
    original = private.shutil.copytree
    package = checkout / "orchid_bench"
    sentinel = package / "existing.py"
    sentinel.write_bytes(b"existing code")

    def fail_second_destination(src, dst, *args, **kwargs):
        if Path(dst) == package / "sources":
            raise OSError("synthetic copy failure")
        return original(src, dst, *args, **kwargs)

    monkeypatch.setattr(private.shutil, "copytree", fail_second_destination)
    with pytest.raises(OSError, match="synthetic copy failure"):
        private.stage_fixtures(source, checkout, private.fingerprint(source))
    assert not (package / "data").exists()
    assert not (package / "sources").exists()
    assert sentinel.read_bytes() == b"existing code"
    assert (source / "sources" / "fake.txt").is_file()


def test_snapshot_symlinks_are_rejected_without_following_them(snapshot):
    source, _ = snapshot
    try:
        (source / "data" / "link").symlink_to(source / "sources" / "fake.txt")
    except OSError:
        pytest.skip("Creating symlinks is unavailable on this host")
    with pytest.raises(ValueError, match="symlinks"):
        private.fingerprint(source)


def test_missing_snapshot_directories_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="regular private snapshot"):
        private.fingerprint(tmp_path / "missing")
    with pytest.raises(ValueError, match="data and sources"):
        private.fingerprint(tmp_path)


def test_private_fixture_cli_uses_synthetic_snapshot(snapshot, monkeypatch, capsys):
    source, checkout = snapshot
    monkeypatch.setattr(sys, "argv", ["stage", "--fingerprint", str(source)])
    private.main()
    digest = capsys.readouterr().out.strip()
    assert digest == private.fingerprint(source)
    monkeypatch.setattr(
        sys, "argv",
        ["stage", "--fixtures", str(source), "--checkout", str(checkout),
         "--expected-sha256", digest],
    )
    private.main()
    assert capsys.readouterr().out == "Private snapshot restored and fingerprint verified.\n"


@pytest.mark.parametrize(
    "name",
    [
        "orchid_bench/graders.py",
        "orchid_bench/freeze.json",
        "tests/test_independent_contracts.py",
        "tests/test_independent_runtime.py",
        "tests/test_benchmark_contracts.py",
        "docs/INDEPENDENT_TEST_PROTOCOL.md",
    ],
)
def test_frozen_paths_preserve_exact_bytes_with_windows_git_conversion(tmp_path, name):
    repository = tmp_path / "repository"
    repository.mkdir()
    attributes = Path(__file__).resolve().parents[1] / ".gitattributes"
    (repository / ".gitattributes").write_bytes(attributes.read_bytes())
    path = repository / name
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"synthetic frozen bytes\r\nwith both line endings\n"
    path.write_bytes(payload)

    def git(*args):
        return subprocess.run(
            ["git", "-c", "core.autocrlf=true", "-C", str(repository), *args],
            check=True, capture_output=True,
        ).stdout

    git("init")
    git("add", "--", ".gitattributes", name)
    assert git("show", ":" + name) == payload
    git("diff", "--cached", "--check")
    exported = tmp_path / "exported"
    exported.mkdir()
    git("checkout-index", "--all", "--prefix=" + exported.as_posix() + "/")
    assert (exported / name).read_bytes() == payload
    path.write_bytes(b"synthetic trailing spaces  \r\n")
    git("add", "--", name)
    with pytest.raises(subprocess.CalledProcessError):
        git("diff", "--cached", "--check")
