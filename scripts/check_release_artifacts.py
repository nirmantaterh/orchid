"""Check file names only. Never open evaluation payloads."""

from __future__ import annotations

import argparse
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

PRIVATE_DIRECTORIES = {"eval", "reports", "research_notes"}


def forbidden_paths(names: list[str]) -> list[str]:
    forbidden = []
    for name in names:
        parts = PurePosixPath(name.replace("\\", "/")).parts
        if parts and parts[0].startswith(("orchid-orchestrator-", "orchid_orchestrator-")):
            parts = parts[1:]
        private_benchmark = any(
            parts[index:index + 2] in (("orchid_bench", "data"), ("orchid_bench", "sources"))
            for index in range(len(parts) - 1)
        )
        if (
            private_benchmark
            or (parts and parts[0] in PRIVATE_DIRECTORIES)
            or any(
                part in {".env", "eval_comparison.log", "judge_keys.jsonl"}
                or part.startswith(".env.")
                for part in parts
            )
            or ".." in parts
            or PurePosixPath(name).is_absolute()
            or PureWindowsPath(name).is_absolute()
        ):
            forbidden.append(name)
    return forbidden


def check_archive(path: Path) -> None:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            members = archive.getmembers()
            names = [member.name for member in members]
            names.extend(member.linkname for member in members if member.issym() or member.islnk())
    else:
        raise ValueError("Unsupported release archive")
    if forbidden_paths(names):
        raise ValueError("Release archive contains private or unsafe paths")


def check_tracked(root: Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True, capture_output=True,
    )
    names = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    if forbidden_paths(names):
        raise ValueError("Git tracks private evaluation assets or local artifacts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked-root", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    if args.tracked_root is None and args.artifact_dir is None:
        parser.error("Specify --tracked-root or --artifact-dir")
    if args.tracked_root is not None:
        check_tracked(args.tracked_root)
        print("Tracked release scope passed.")
    if args.artifact_dir is not None:
        wheels = list(args.artifact_dir.glob("*.whl"))
        sdists = list(args.artifact_dir.glob("*.tar.gz"))
        if not wheels or not sdists:
            raise ValueError("Both a wheel and a source distribution are required")
        for path in wheels + sdists:
            check_archive(path)
        print(f"Release archive scope passed for {len(wheels) + len(sdists)} archives.")


if __name__ == "__main__":
    main()
