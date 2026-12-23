"""Stage the built _rust extension from a wheel into the source package tree.

The PyPy CI lane runs pytest against the repository tests with the source
tree on sys.path (tests/ is a package, so pytest prepends the repository
root). Installing the wheel puts kogwistar._rust into site-packages, but the
source package shadows it there. Copying the freshly built extension into the
source package lets the CI tests import the same native module the wheel
carries, without changing any runtime semantics.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


def find_wheel(wheelhouse: Path) -> Path:
    wheels = sorted(wheelhouse.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(
            f"expected exactly one wheel in {wheelhouse}, found {len(wheels)}: {wheels}"
        )
    return wheels[0]


def extension_members(archive: zipfile.ZipFile) -> list[str]:
    members = [
        name
        for name in archive.namelist()
        if name.startswith("kogwistar/_rust")
        and not name.endswith("/")
        and Path(name).suffix not in (".py", ".pyi")
    ]
    if not members:
        raise SystemExit("wheel does not contain a kogwistar/_rust extension")
    return sorted(members)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheelhouse", required=True, type=Path)
    parser.add_argument("--package-dir", required=True, type=Path)
    args = parser.parse_args()

    if not args.package_dir.is_dir():
        raise SystemExit(f"package directory does not exist: {args.package_dir}")

    wheel = find_wheel(args.wheelhouse)
    with zipfile.ZipFile(wheel) as archive:
        members = extension_members(archive)
        for name in members:
            target = args.package_dir / Path(name).name
            target.write_bytes(archive.read(name))
            print(f"staged {name} -> {target}")

    print("wheel:", wheel)
    print("implementation:", sys.implementation.name)
    print("executable:", sys.executable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
