"""Validate local hash-locked dependency inputs without contacting a registry."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

REQUIRED_PACKAGES = {"setuptools", "pydantic", "pytest", "pytest-cov", "openai", "anthropic"}
LOCKED_REQUIREMENT = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)==[0-9][A-Za-z0-9._+!-]*"
    r"(?:\s+--hash=sha256:[0-9a-f]{64})+"
)


def locked_packages(text: str) -> set[str]:
    """Accept exact pins and SHA-256 hashes, never URLs or pip directives."""
    packages: set[str] = set()
    pending = ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        logical = pending + line
        pending = ""
        match = LOCKED_REQUIREMENT.fullmatch(logical)
        if match is None:
            raise ValueError("Requirements must contain only exact pins with SHA-256 hashes")
        name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        if name in packages:
            raise ValueError("Duplicate dependency pins are not permitted")
        packages.add(name)
    if pending:
        raise ValueError("The requirements file ends with an incomplete continuation")
    if not REQUIRED_PACKAGES.issubset(packages):
        raise ValueError("Required build, test, and provider dependencies are missing")
    return packages


def verify_inputs(wheelhouse: Path, requirements: Path) -> tuple[int, str]:
    if wheelhouse.is_symlink() or not wheelhouse.is_dir():
        raise ValueError("A regular local wheelhouse directory is required")
    wheels = list(wheelhouse.iterdir())
    if not wheels or any(
        path.is_symlink() or not path.is_file() or path.suffix != ".whl"
        for path in wheels
    ):
        raise ValueError("The wheelhouse must contain only regular wheel files")
    if requirements.is_symlink() or not requirements.is_file():
        raise ValueError("A regular trusted requirements file is required")
    data = requirements.read_bytes()
    packages = locked_packages(data.decode("utf-8"))
    return len(packages), hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    args = parser.parse_args()
    count, digest = verify_inputs(args.wheelhouse, args.requirements)
    print(f"Offline dependency input format verified: {count} hash-pinned packages.")
    print(f"Requirements SHA-256: {digest}")


if __name__ == "__main__":
    main()
