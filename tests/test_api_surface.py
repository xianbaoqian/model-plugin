# SPDX-License-Identifier: Apache-2.0
"""The cheap tests: no GPU, no checkpoint, no engine. Seconds, not minutes.

These are the ones CI runs against vLLM nightly every morning. They cannot tell you
the model still produces correct numbers, but they catch the failure that actually
happens to out-of-tree models — upstream moved or renamed a symbol — and they catch it
the day it lands instead of whenever a user next tries the model.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from vllm_gptneox_plugin import _compat

MODEL_FILE = Path(_compat.__file__).with_name("gpt_neox.py")


def _imports_declared_by_model_file() -> set[tuple[str, str]]:
    """Re-derive the vLLM API surface straight from the model file's import block."""
    tree = ast.parse(MODEL_FILE.read_text(encoding="utf-8"), filename=str(MODEL_FILE))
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
    return found


def test_required_api_matches_the_model_file_exactly():
    """`REQUIRED_VLLM_API` must be the model file's real import list, not a stale copy.

    Without this, re-extracting the model from a newer vLLM would silently leave the
    probe checking symbols the model no longer uses — and not checking ones it does.
    """
    declared = set(_compat.REQUIRED_VLLM_API)
    actual = _imports_declared_by_model_file()

    assert declared == actual, (
        "REQUIRED_VLLM_API has drifted from gpt_neox.py.\n"
        f"  only in _compat.py : {sorted(declared - actual)}\n"
        f"  only in model file : {sorted(actual - declared)}"
    )


def test_no_relative_imports_survive_extraction():
    """The model file no longer lives in `vllm.model_executor.models`.

    A leftover `from .utils import ...` resolves to `vllm_gptneox_plugin.utils`, which
    does not exist — so this is the one edit extraction must get right.
    """
    tree = ast.parse(MODEL_FILE.read_text(encoding="utf-8"), filename=str(MODEL_FILE))
    relative = [
        f"line {n.lineno}: from {'.' * n.level}{n.module or ''} import ..."
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.level
    ]
    assert not relative, "package-relative imports left in the extracted file:\n" + "\n".join(
        relative
    )


def test_api_probe_passes_against_installed_vllm():
    """Every symbol the model imports still exists in the vLLM that is installed."""
    report = _compat.probe_api_surface()
    assert report.api_ok, "\n" + _compat.render_report(report)


def test_a_moved_symbol_is_reported_as_upstream_drift(monkeypatch):
    """The failure this plugin exists to make legible, exercised for real.

    `vllm/attention/` was deleted upstream in #32064 (151 files) and `Attention` moved to
    `vllm.model_executor.layers.attention`. Any plugin written before that still says
    `from vllm.attention import Attention`. Point the probe at the old path — which
    genuinely no longer resolves — and the report must name it rather than shrug.
    """
    old_path = tuple(
        ("vllm.attention", "Attention") if module.endswith("layers.attention") else pair
        for pair in _compat.REQUIRED_VLLM_API
        for module in (pair[0],)
    )
    monkeypatch.setattr(_compat, "REQUIRED_VLLM_API", old_path)

    report = _compat.probe_api_surface()
    assert not report.api_ok
    assert any(module == "vllm.attention" for module, _ in report.unimportable)

    rendered = _compat.render_report(report)
    assert "API surface         : BROKEN" in rendered
    assert "vllm.attention" in rendered
    # The message has to say what to do, not just that something is wrong.
    assert "re-extract" in rendered
    assert "wheels.vllm.ai" in rendered


def test_installed_vllm_is_a_verified_build():
    """Soft gate: warn, don't fail, when running ahead of the recorded builds.

    Failing here would make every nightly CI run red for a reason that is usually
    fine, and a test suite that is always red is a test suite nobody reads. The
    nightly job asserts intactness (above); recording is a human decision.
    """
    status, matched, installed = _compat.classify_installed_vllm()
    if status != "verified":
        newest = _compat.VERIFIED_BUILDS[-1]
        pytest.skip(
            f"vLLM {installed} is not in VERIFIED_BUILDS "
            f"(newest verified: {newest.version}, tested {newest.tested_on}). "
            "Run `python -m vllm_gptneox_plugin.selfcheck --record` if the suite is green."
        )
    assert matched is not None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("0.26.0", None),
        ("0.26.0+cpu", None),  # build variant, not a commit
        ("0.26.1rc1.dev457+cu130", None),
        ("0.26.1rc1.dev457+gc810e5ee9", "gc810e5ee9"),
        # The shape that used to break: SHA *and* variant in one local segment. Matching
        # the whole segment gave "gc810e5ee9.cu130", which matches no recorded SHA, so a
        # CUDA-variant nightly was reported untested even when it had been recorded.
        ("0.26.1rc1.dev457+gc810e5ee9.cu130", "gc810e5ee9"),
        ("0.26.1rc1.dev457+cu130.gc810e5ee9", "gc810e5ee9"),
    ],
)
def test_commit_is_extracted_from_every_local_segment_shape(raw, expected):
    assert _compat.commit_from_version(raw) == expected


def test_commit_extraction_survives_an_unparseable_version():
    """`vllm.__version__` degrades to the literal "dev" when `_version.py` is missing
    (version.py:11), and `packaging.Version("dev")` raises. A compat check that explodes
    on a weird version string is worse than one that shrugs."""
    assert _compat.commit_from_version("dev") is None
    assert _compat.commit_from_version("") is None


def test_verified_builds_table_is_well_formed():
    """A malformed record is worse than no record — it makes the lock lie."""
    assert _compat.VERIFIED_BUILDS, "at least one verified build must be recorded"
    for build in _compat.VERIFIED_BUILDS:
        assert len(build.commit) == 40, f"{build.version}: want a full 40-char SHA"
        assert build.commit.isalnum(), f"{build.version}: bad SHA {build.commit!r}"
        assert build.tested_on.count("-") == 2, f"{build.version}: want an ISO date"
        expected = (
            f"https://wheels.vllm.ai/{build.version}"
            if build.released
            else f"https://wheels.vllm.ai/{build.commit}"
        )
        assert build.wheel_index == expected
