# SPDX-License-Identifier: Apache-2.0
"""The version lock between this plugin and vLLM.

Why this file exists
--------------------
A pip dependency range (`vllm>=0.26,<0.28`) is the only thing pip can enforce, and
it is a promise about *numbers*, not about *symbols*. vLLM's model-facing API is
internal and moves on its own schedule: in the twelve months before v0.26.0 the
upstream `gpt_neox.py` was touched 15 times and **not once for a GPT-NeoX reason** —
every edit was a fan-out from a vLLM-wide refactor (the `vllm/attention` package was
deleted outright, `rope_scaling` became `rope_parameters`, model-protocol methods were
renamed). Any of those lands inside a satisfied pip range and breaks an out-of-tree
copy anyway.

So the lock has three layers, weakest to strongest:

1. `pyproject.toml` range     — what pip can check at install time. Coarse.
2. `VERIFIED_BUILDS` below    — exact builds someone actually ran the tests against,
                                including unreleased ones keyed by git commit.
3. `probe_api_surface()`      — asks the installed vLLM whether the 21 symbols this
                                model imports still exist. This is the layer that
                                actually catches upstream refactors.

Nothing in this module imports vllm at module-import time. `register()` runs inside
every vLLM process, including forked workers, so the cheap check must not drag torch
or CUDA into a fork. The expensive probe runs only from `selfcheck` and from the
guarded import in `model.py`, where importing is already safe.

This module is the single source of truth for compatibility. CI reads it by importing
it — there is deliberately no parallel TOML/YAML copy to drift out of sync.
"""

from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "MODEL_ARCHITECTURES",
    "REQUIRED_VLLM_API",
    "VERIFIED_BUILDS",
    "CompatReport",
    "VerifiedBuild",
    "classify_installed_vllm",
    "installed_vllm_build",
    "probe_api_surface",
    "render_report",
]

# --------------------------------------------------------------------------------
# What this plugin provides
# --------------------------------------------------------------------------------

MODEL_ARCHITECTURES: tuple[str, ...] = ("GPTNeoXForCausalLM",)

# The pip-visible range lives in `pyproject.toml` and only there — duplicating it here
# would be a second source of truth for one fact, which is the drift this whole module
# exists to prevent. For the record of why it is a floor and not a cap: an exact `==`
# pin takes the version choice away from the operator, and capping buys nothing because
# the breakages that matter land *inside* a satisfied range. Out-of-range is a warning;
# a failed API probe is the hard error.


# --------------------------------------------------------------------------------
# The API surface this model actually depends on
# --------------------------------------------------------------------------------
# Derived from the import block of gpt_neox.py. `tests/test_api_surface.py` re-derives
# this list with an AST parse of the model file and fails if the two ever disagree, so
# it cannot silently rot when the model file is re-extracted from a newer vLLM.

REQUIRED_VLLM_API: tuple[tuple[str, str], ...] = (
    ("vllm.compilation.decorators", "support_torch_compile"),
    ("vllm.config", "CacheConfig"),
    ("vllm.config", "VllmConfig"),
    ("vllm.distributed", "get_pp_group"),
    ("vllm.distributed", "get_tensor_model_parallel_world_size"),
    ("vllm.model_executor.layers.activation", "get_act_fn"),
    ("vllm.model_executor.layers.attention", "Attention"),
    ("vllm.model_executor.layers.linear", "ColumnParallelLinear"),
    ("vllm.model_executor.layers.linear", "QKVParallelLinear"),
    ("vllm.model_executor.layers.linear", "RowParallelLinear"),
    ("vllm.model_executor.layers.logits_processor", "LogitsProcessor"),
    ("vllm.model_executor.layers.quantization", "QuantizationConfig"),
    ("vllm.model_executor.layers.rotary_embedding", "get_rope"),
    ("vllm.model_executor.layers.vocab_parallel_embedding", "ParallelLMHead"),
    ("vllm.model_executor.layers.vocab_parallel_embedding", "VocabParallelEmbedding"),
    ("vllm.model_executor.models.interfaces", "SupportsPP"),
    ("vllm.model_executor.models.utils", "AutoWeightsLoader"),
    ("vllm.model_executor.models.utils", "make_empty_intermediate_tensors_factory"),
    ("vllm.model_executor.models.utils", "make_layers"),
    ("vllm.model_executor.models.utils", "maybe_prefix"),
    ("vllm.sequence", "IntermediateTensors"),
)


# --------------------------------------------------------------------------------
# Builds this plugin has actually been tested against
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedBuild:
    """One vLLM build the test suite has been run against, green.

    `commit` is the full upstream SHA. For unreleased builds this is the only stable
    identifier: `vllm.__version__` for a nightly looks like
    `0.26.1rc1.dev457+gc810e5ee9`, whose local segment `gc810e5ee9` is the short SHA.
    That is what makes an unsubmitted build addressable at all.
    """

    version: str
    commit: str
    tested_on: str  # ISO date the suite was last green against this build
    released: bool  # False => nightly / unsubmitted, installable only from wheels.vllm.ai
    notes: str = ""

    @property
    def short_commit(self) -> str:
        return self.commit[:9]

    @property
    def wheel_index(self) -> str:
        """The index that can actually serve this exact build."""
        if self.released:
            return f"https://wheels.vllm.ai/{self.version}"
        return f"https://wheels.vllm.ai/{self.commit}"


# Append-only. Add a row by running `python -m vllm_gptneox_plugin.selfcheck --record`
# against the build once its tests are green, and pasting the line it prints.
VERIFIED_BUILDS: tuple[VerifiedBuild, ...] = (
    VerifiedBuild(
        version="0.26.0",
        commit="568afb3a13806beb53bb2e6bd518269357b237c0",
        tested_on="2026-08-07",
        released=True,
        notes="Extraction baseline. gpt_neox.py is byte-identical to this tag.",
    ),
)


# --------------------------------------------------------------------------------
# Cheap classification — no vllm import, safe inside a forked worker
# --------------------------------------------------------------------------------

Status = Literal["verified", "untested", "unknown"]


def commit_from_version(raw: str) -> str | None:
    """Pull the git short SHA out of a vLLM version string, if there is one.

    Nightlies carry it in the local segment: `0.26.1rc1.dev457+gc810e5ee9`. The local
    segment is dot-separated and can mix the SHA with a build variant — `+gc810e5ee9.cu130`
    is a real shape — so the whole segment is not the SHA. Matching it wholesale yielded
    `"gc810e5ee9.cu130"`, which equals no recorded SHA, and a variant nightly was reported
    `untested` even after being recorded. `+cpu` / `+cu130` / `+rocm700` carry no commit.
    """
    from packaging.version import InvalidVersion, Version

    try:
        local = Version(raw).local
    except InvalidVersion:
        # `vllm.__version__` degrades to the literal "dev" when _version.py is missing.
        return None

    for field_ in (local or "").split("."):
        if re.fullmatch(r"g[0-9a-f]{7,}", field_):
            return field_
    return None


def installed_vllm_build() -> tuple[str, str | None]:
    """Return `(version, short_commit_or_None)` for the installed vLLM.

    Reads distribution metadata rather than importing vllm, so this stays safe to
    call from `register()` inside a forked worker process.
    """
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as dist_version

    try:
        raw = dist_version("vllm")
    except PackageNotFoundError:
        return ("<not installed>", None)

    return (raw, commit_from_version(raw))


def classify_installed_vllm() -> tuple[Status, VerifiedBuild | None, str]:
    """Classify the installed vLLM against `VERIFIED_BUILDS`. Pure string work."""
    raw, commit = installed_vllm_build()

    if commit is not None:
        for build in VERIFIED_BUILDS:
            if build.short_commit == commit or build.commit.startswith(commit[1:]):
                return ("verified", build, raw)

    base = raw.split("+", 1)[0]
    for build in VERIFIED_BUILDS:
        if build.version == base:
            return ("verified", build, raw)

    if raw == "<not installed>":
        return ("unknown", None, raw)
    return ("untested", None, raw)


# --------------------------------------------------------------------------------
# The real check — imports vllm, so callers must be somewhere importing is safe
# --------------------------------------------------------------------------------


@dataclass
class CompatReport:
    installed: str
    status: Status
    matched: VerifiedBuild | None
    missing: list[tuple[str, str]] = field(default_factory=list)
    unimportable: list[tuple[str, str]] = field(default_factory=list)

    @property
    def api_ok(self) -> bool:
        return not self.missing and not self.unimportable

    @property
    def ok(self) -> bool:
        return self.api_ok and self.status != "unknown"


def probe_api_surface() -> CompatReport:
    """Ask the installed vLLM whether every symbol the model imports still exists.

    This is the layer that catches an upstream refactor that a satisfied pip range
    let through. Importing is required, so do not call this from `register()`.
    """
    status, matched, raw = classify_installed_vllm()
    report = CompatReport(installed=raw, status=status, matched=matched)

    for module_name, symbol in REQUIRED_VLLM_API:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # ImportError, but upstream can raise anything
            report.unimportable.append((module_name, f"{type(exc).__name__}: {exc}"))
            continue
        if not hasattr(module, symbol):
            report.missing.append((module_name, symbol))

    return report


def render_report(report: CompatReport) -> str:
    """Human-readable diagnosis, aimed at whoever has to fix the plugin."""
    newest = VERIFIED_BUILDS[-1]
    lines = [
        "vllm-gptneox-plugin compatibility report",
        f"  installed vLLM      : {report.installed}",
        f"  status              : {report.status}",
        (
            f"  last verified build : {newest.version} ({newest.short_commit}, "
            f"tested {newest.tested_on})"
        ),
    ]
    if report.matched is not None:
        lines.append(f"  matched             : {report.matched.version}")

    if report.api_ok:
        lines.append(f"  API surface         : all {len(REQUIRED_VLLM_API)} symbols present")
    else:
        lines.append("  API surface         : BROKEN")
        for module_name, reason in report.unimportable:
            lines.append(f"    - cannot import {module_name}: {reason}")
        for module_name, symbol in report.missing:
            lines.append(f"    - {module_name} no longer exports {symbol}")
        lines += [
            "",
            "  This is an upstream refactor, not a bug in your setup. Either:",
            (
                f"    - install a verified build:  pip install 'vllm=={newest.version}' "
                f"--extra-index-url {newest.wheel_index}"
            ),
            "    - or re-extract the model against the newer vLLM:",
            "        python tools/extract_from_vllm.py --vllm-ref <tag-or-sha>",
        ]

    if report.status == "untested" and report.api_ok:
        lines += [
            "",
            "  This build is newer than anything recorded in VERIFIED_BUILDS. The API",
            "  surface is intact, so the model will load, but no test has confirmed the",
            "  numerics. Run the suite and record it:",
            "        pytest && python -m vllm_gptneox_plugin.selfcheck --record",
        ]

    return "\n".join(lines)


def force_enabled() -> bool:
    """Escape hatch: `GPTNEOX_PLUGIN_FORCE=1` downgrades hard errors to warnings."""
    return os.environ.get("GPTNEOX_PLUGIN_FORCE", "") not in ("", "0", "false")
