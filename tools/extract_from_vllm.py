#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pull a model file out of vLLM and make it importable from a plugin package.

The whole extraction is two mechanical edits — rewrite the package-relative imports
to absolute, stamp a provenance banner — which is the point: if extracting a model
were hard, per-model plugin repos would not be a serious proposal. It is not hard.
Keeping the copy *honest* over time is the hard part, which is what `--check` and the
`VERIFIED_BUILDS` table in `_compat.py` are for.

    # first extraction, or re-extract against a newer vLLM
    python tools/extract_from_vllm.py --vllm-ref v0.26.0

    # CI: is our copy still upstream's file plus exactly the known edits?
    python tools/extract_from_vllm.py --vllm-ref v0.26.0 --check

    # what to paste into REQUIRED_VLLM_API after a re-extraction
    python tools/extract_from_vllm.py --vllm-ref v0.26.0 --print-api

Sources, in order of preference:
  --vllm-repo PATH   a local vLLM clone; uses `git show REF:PATH` (offline, exact)
  otherwise          raw.githubusercontent.com at REF

Stdlib only, on purpose. A tool whose job is to keep a dependency honest should not
add dependencies of its own.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UPSTREAM_PATH = "vllm/model_executor/models/gpt_neox.py"
DEFAULT_LOCAL_PATH = REPO_ROOT / "src" / "vllm_gptneox_plugin" / "gpt_neox.py"
RAW_BASE = "https://raw.githubusercontent.com/vllm-project/vllm"

# Models live in `vllm.model_executor.models`, so `from .utils import x` upstream must
# become `from vllm.model_executor.models.utils import x` once the file moves out.
MODELS_PKG = "vllm.model_executor.models"

BANNER_START = "PROVENANCE — do not edit this banner by hand"


def fetch_upstream(ref: str, upstream_path: str, vllm_repo: Path | None) -> tuple[str, str]:
    """Return `(source, resolved_commit)` for `upstream_path` at `ref`."""
    if vllm_repo is not None:
        source = subprocess.run(
            ["git", "-C", str(vllm_repo), "show", f"{ref}:{upstream_path}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        commit = subprocess.run(
            ["git", "-C", str(vllm_repo), "rev-parse", f"{ref}^{{commit}}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return source, commit

    url = f"{RAW_BASE}/{ref}/{upstream_path}"
    with urllib.request.urlopen(url, timeout=60) as response:
        source = response.read().decode("utf-8")
    # raw.githubusercontent.com does not hand back the resolved SHA for a tag.
    commit = ref if re.fullmatch(r"[0-9a-f]{40}", ref) else f"<unresolved:{ref}>"
    return source, commit


def rewrite_relative_imports(source: str) -> tuple[str, list[str]]:
    """Absolutise `from .x import ...` / `from . import x`. Returns (source, notes)."""
    notes: list[str] = []

    def repl(match: re.Match[str]) -> str:
        dots, module = match.group("dots"), match.group("module") or ""
        if len(dots) != 1:
            raise SystemExit(
                f"extract: cannot rewrite a multi-level relative import: {match.group(0)!r}. "
                "This model reaches outside vllm.model_executor.models and needs a human."
            )
        target = f"{MODELS_PKG}.{module}" if module else MODELS_PKG
        notes.append(f"from .{module} -> from {target}")
        return f"from {target} import"

    rewritten = re.sub(
        r"^from (?P<dots>\.+)(?P<module>[A-Za-z0-9_.]*) import",
        repl,
        source,
        flags=re.MULTILINE,
    )
    return rewritten, notes


def stamp_provenance(source: str, ref: str, commit: str, upstream_path: str) -> str:
    """Replace the module docstring's provenance banner, or add one."""
    banner = (
        f"\n\n{BANNER_START}; `tools/extract_from_vllm.py` writes it.\n"
        f"  source:  {upstream_path}\n"
        f"  upstream: https://github.com/vllm-project/vllm\n"
        f"  tag:     {ref}\n"
        f"  commit:  {commit}\n\n"
        "The only edit applied to the upstream file is rewriting the package-relative\n"
        "imports to absolute `vllm.model_executor.models.*` paths, because this file no\n"
        "longer lives inside that package. Everything else is byte-identical to upstream,\n"
        "so `tools/extract_from_vllm.py --check` can prove it.\n"
    )

    tree = ast.parse(source)
    doc = ast.get_docstring(tree, clean=False)
    if doc is None:
        raise SystemExit("extract: upstream file has no module docstring to stamp")

    first_line = doc.strip().splitlines()[0]
    new_doc = f'"""{first_line}{banner}"""'

    node = tree.body[0]
    lines = source.splitlines(keepends=True)
    start = node.lineno - 1
    end = node.end_lineno  # type: ignore[union-attr]
    return "".join(lines[:start]) + new_doc + "\n" + "".join(lines[end:])


def derive_api_surface(source: str) -> list[tuple[str, str]]:
    """The `(module, symbol)` pairs the extracted file imports from vLLM."""
    tree = ast.parse(source)
    found: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or not node.module or not node.module.startswith("vllm"):
                continue
            for alias in node.names:
                found.add((node.module, alias.name))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("vllm"):
                    found.add((alias.name, ""))
    return sorted(found)


def strip_banner(source: str) -> str:
    """Drop the provenance banner so two extractions can be compared on content."""
    return re.sub(
        rf"\n\n{re.escape(BANNER_START)}.*?\n(?=\"\"\")", "\n", source, flags=re.DOTALL
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vllm-ref", required=True, help="vLLM tag, branch or SHA")
    parser.add_argument(
        "--vllm-repo", type=Path, default=None, help="local vLLM clone (offline, exact SHA)"
    )
    parser.add_argument("--upstream-path", default=DEFAULT_UPSTREAM_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_LOCAL_PATH)
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 if the local file differs from a fresh extraction",
    )
    parser.add_argument(
        "--print-api",
        action="store_true",
        help="print the REQUIRED_VLLM_API tuple for _compat.py and exit",
    )
    args = parser.parse_args(argv)

    upstream, commit = fetch_upstream(args.vllm_ref, args.upstream_path, args.vllm_repo)
    rewritten, notes = rewrite_relative_imports(upstream)
    extracted = stamp_provenance(rewritten, args.vllm_ref, commit, args.upstream_path)

    if args.print_api:
        print("REQUIRED_VLLM_API: tuple[tuple[str, str], ...] = (")
        for module, symbol in derive_api_surface(extracted):
            print(f'    ("{module}", "{symbol}"),')
        print(")")
        return 0

    if args.check:
        if not args.out.exists():
            print(f"check: {args.out} does not exist", file=sys.stderr)
            return 1
        local = args.out.read_text(encoding="utf-8")
        if strip_banner(local) == strip_banner(extracted):
            print(
                f"check: OK — {args.out.name} is {args.upstream_path} @ {args.vllm_ref} "
                f"plus {len(notes)} import rewrite(s), nothing else."
            )
            return 0
        print(
            f"check: DRIFT — {args.out.name} is not a clean extraction of "
            f"{args.upstream_path} @ {args.vllm_ref}:",
            file=sys.stderr,
        )
        diff = difflib.unified_diff(
            strip_banner(extracted).splitlines(keepends=True),
            strip_banner(local).splitlines(keepends=True),
            fromfile=f"upstream@{args.vllm_ref}",
            tofile=str(args.out),
        )
        sys.stderr.writelines(diff)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(extracted, encoding="utf-8")
    print(f"wrote {args.out} from {args.upstream_path} @ {args.vllm_ref} ({commit})")
    for note in notes:
        print(f"  rewrote: {note}")
    print("\nnow refresh REQUIRED_VLLM_API in _compat.py if the imports moved:")
    print(f"  python {Path(__file__).name} --vllm-ref {args.vllm_ref} --print-api")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
