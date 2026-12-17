"""Stage a pinned, trusted private snapshot into a disposable checkout."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

ASSET_DIRECTORIES = ("data", "sources")


def fingerprint(root: Path) -> str:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("A regular private snapshot directory is required")
    files = []
    for name in ASSET_DIRECTORIES:
        directory = root / name
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("The snapshot must contain regular data and sources directories")
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError("Private snapshot symlinks are not permitted")
            if path.is_file():
                files.append(path)
            elif not path.is_dir():
                raise ValueError("Private snapshots may contain only regular files")
    if not files:
        raise ValueError("The private snapshot is empty")
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        encoded_name = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def stage_fixtures(fixtures: Path, checkout: Path, expected_sha256: str) -> None:
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError("A lowercase SHA-256 snapshot fingerprint is required")
    if fixtures.is_symlink() or checkout.is_symlink():
        raise ValueError("Snapshot and checkout roots must not be symlinks")
    fixtures = fixtures.resolve(strict=True)
    checkout = checkout.resolve(strict=True)
    if fixtures.is_relative_to(checkout) or checkout.is_relative_to(fixtures):
        raise ValueError("The private snapshot must be separate from the checkout")
    package = checkout / "orchid_bench"
    if package.is_symlink() or not package.is_dir():
        raise ValueError("The disposable checkout must contain the benchmark package")
    destinations = [package / name for name in ASSET_DIRECTORIES]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise ValueError("Refusing to overwrite existing benchmark assets")
    if fingerprint(fixtures) != expected_sha256:
        raise ValueError("The private snapshot does not match the trusted fingerprint")
    created: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="orchid-fixtures-") as temporary:
        staged = Path(temporary)
        for name in ASSET_DIRECTORIES:
            shutil.copytree(fixtures / name, staged / name, symlinks=True)
        if fingerprint(staged) != expected_sha256:
            raise ValueError("The copied snapshot does not match the trusted fingerprint")
        try:
            for destination in destinations:
                destination.mkdir()
                created.append(destination)
                shutil.copytree(staged / destination.name, destination, dirs_exist_ok=True)
            if fingerprint(package) != expected_sha256:
                raise ValueError("The restored snapshot fingerprint changed")
        except Exception:
            for destination in created:
                shutil.rmtree(destination)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fingerprint", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if args.fingerprint is not None:
        if any(value is not None for value in (args.fixtures, args.checkout, args.expected_sha256)):
            parser.error("--fingerprint cannot be combined with staging arguments")
        print(fingerprint(args.fingerprint))
    else:
        if any(value is None for value in (args.fixtures, args.checkout, args.expected_sha256)):
            parser.error("Staging requires --fixtures, --checkout, and --expected-sha256")
        stage_fixtures(args.fixtures, args.checkout, args.expected_sha256)
        print("Private snapshot restored and fingerprint verified.")


if __name__ == "__main__":
    main()
