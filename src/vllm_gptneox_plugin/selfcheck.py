# SPDX-License-Identifier: Apache-2.0
"""`python -m vllm_gptneox_plugin.selfcheck` — does this plugin still fit this vLLM?

CI runs this against the pinned release *and* against last night's `main`. The
nightly leg is the point: it is what converts "a user discovers the plugin is broken
three months later" into "the owner gets a red build the morning after the refactor
lands". Without it, an out-of-tree model repo rots silently — vLLM's own reference
model plugin sat pinned at `vllm<=0.24.0` while upstream shipped 0.25, 0.26 and 0.27.

Exit codes: 0 verified and intact, 0 untested but intact (unless --strict), 1 broken.
"""

from __future__ import annotations

import argparse
import sys

from ._compat import (
    VERIFIED_BUILDS,
    installed_vllm_build,
    probe_api_surface,
    render_report,
)


def _record_line(commit: str | None, today: str) -> str:
    version, short = installed_vllm_build()
    released = "+" not in version or not (short or "").startswith("g")

    if commit:
        sha, marker = commit, ""
    elif short:
        # The local segment only carries the short SHA; wheels.vllm.ai wants the full
        # one. Do not guess it — say so.
        sha, marker = short.lstrip("g"), "  # SHORT SHA — expand with `git rev-parse`"
    else:
        sha, marker = "<full-sha>", "  # fill in"

    return (
        "    VerifiedBuild(\n"
        f'        version="{version}",\n'
        f'        commit="{sha}",{marker}\n'
        f'        tested_on="{today}",\n'
        f"        released={released},\n"
        '        notes="",\n'
        "    ),"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vllm_gptneox_plugin.selfcheck")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also fail when the installed vLLM is newer than any verified build",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="print the VERIFIED_BUILDS entry to paste after a green test run",
    )
    parser.add_argument(
        "--commit",
        default=None,
        help="full upstream SHA, for --record against an unreleased build",
    )
    parser.add_argument(
        "--today",
        default=None,
        help="ISO date to stamp into --record output (defaults to today)",
    )
    args = parser.parse_args(argv)

    report = probe_api_surface()
    print(render_report(report))

    if args.record:
        from datetime import date

        today = args.today or date.today().isoformat()
        print("\n# paste into VERIFIED_BUILDS in _compat.py:")
        print(_record_line(args.commit, today))

    if not report.api_ok:
        return 1
    if args.strict and report.status != "verified":
        newest = VERIFIED_BUILDS[-1]
        print(
            f"\n--strict: {report.installed} is not in VERIFIED_BUILDS "
            f"(newest verified: {newest.version}).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
