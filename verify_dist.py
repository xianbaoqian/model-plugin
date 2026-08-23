#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail if built Spark3 distributions contain stale or unexpected packages."""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGE_FILES = {
    "vllm_spark3/__init__.py",
    "vllm_spark3/config.py",
    "vllm_spark3/model.py",
    "vllm_spark3/registration.py",
    "vllm_spark3/tool_parser.py",
}
SDIST_FILES = {
    "CONTRIBUTING.md",
    "DESIGN.md",
    "LICENSE",
    "MANIFEST.in",
    "PR_COMPARISON.md",
    "README.md",
    "USAGE.md",
    "VERIFICATION.md",
    "pyproject.toml",
    "run_dummy.py",
    "verify.py",
    "verify_dist.py",
    "spark3_dummy_model/config.json",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"distribution check failed: {message}")


def _single(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    _require(len(matches) == 1, f"expected one {pattern}, found {len(matches)}")
    return matches[0]


def _check_wheel(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = {name for name in archive.namelist() if not name.endswith("/")}
        dist_info_roots = {
            name.split("/", 1)[0] for name in names if ".dist-info/" in name
        }
        _require(len(dist_info_roots) == 1, "wheel needs exactly one .dist-info")
        dist_info = dist_info_roots.pop()
        top_levels = {name.split("/", 1)[0] for name in names}
        _require(
            top_levels == {"vllm_spark3", dist_info},
            f"unexpected wheel top-level entries: {sorted(top_levels)}",
        )

        package_python = {
            name
            for name in names
            if name.startswith("vllm_spark3/") and name.endswith(".py")
        }
        _require(
            package_python == PACKAGE_FILES,
            f"unexpected package files: {sorted(package_python ^ PACKAGE_FILES)}",
        )

        entry_points = archive.read(f"{dist_info}/entry_points.txt").decode()
        _require("[vllm.general_plugins]" in entry_points, "missing plugin group")
        _require(
            "spark3 = vllm_spark3.registration:register" in entry_points,
            "wrong spark3 entry point",
        )

        metadata = archive.read(f"{dist_info}/METADATA").decode()
        _require("Name: vllm-spark3-plugin" in metadata, "wrong project name")
        compact_metadata = metadata.replace(" ", "")
        _require(
            "Requires-Dist:vllm<0.28,>=0.26.0" in compact_metadata,
            "wrong vLLM dependency range",
        )


def _check_sdist(sdist: Path) -> None:
    with tarfile.open(sdist, "r:gz") as archive:
        names = {member.name for member in archive.getmembers() if member.isfile()}

    roots = {name.split("/", 1)[0] for name in names}
    _require(len(roots) == 1, "sdist needs exactly one root directory")
    root = roots.pop()
    relative = {
        name.removeprefix(f"{root}/") for name in names if name.startswith(f"{root}/")
    }
    _require(
        relative >= SDIST_FILES, f"sdist is missing {sorted(SDIST_FILES - relative)}"
    )

    source_python = {
        name for name in relative if name.startswith("src/") and name.endswith(".py")
    }
    source_packages = {
        name.split("/", 2)[1] for name in source_python if len(name.split("/", 2)) == 3
    }
    _require(
        source_packages == {"vllm_spark3"},
        f"unexpected sdist source packages: {sorted(source_packages)}",
    )
    _require(
        {f"src/{name}" for name in PACKAGE_FILES} <= source_python,
        "sdist is missing Spark3 package files",
    )


def main() -> int:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    _require(directory.is_dir(), f"not a directory: {directory}")
    wheel = _single(directory, "*.whl")
    sdist = _single(directory, "*.tar.gz")
    _check_wheel(wheel)
    _check_sdist(sdist)
    print(f"ok wheel: {wheel.name}")
    print(f"ok sdist: {sdist.name}")
    print("Distribution contents are clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
