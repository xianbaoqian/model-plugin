# SPDX-License-Identifier: Apache-2.0
"""What this plugin has to get right, and nothing else.

Every test here corresponds to a failure that was actually observed while building this —
not to a hypothetical. The ones that were dropped in the reduction tested the test
apparatus rather than the plugin.

Tests that touch the process-wide `ModelRegistry` run in a subprocess: it is global mutable
state shared with vLLM, and restoring it in-process works right up until it doesn't, at
which point some unrelated test flakes. A subprocess is also the honest test, since it
exercises discovery from a cold interpreter.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
import textwrap
from importlib.metadata import entry_points
from pathlib import Path

import pytest

import vllm_gptneox_plugin as plugin

ARCH = plugin.ARCHITECTURE
MODEL_MODULE = "vllm_gptneox_plugin.gpt_neox"
SRC_ROOT = Path(plugin.__file__).parent


@pytest.fixture(scope="session", autouse=True)
def _isolated_vllm_cache(tmp_path_factory):
    """Give the whole session a private, empty vLLM cache.

    vLLM memoises `_ModelInfo` to `$VLLM_CACHE_ROOT/modelinfos/<module>-<class>.json`,
    keyed on a hash of the target module (`_get_modelinfo_module_hash`,
    registry.py:876-892). That function branches: an `__init__.py` target hashes the whole
    package via `rglob("*.py")`, anything else hashes *only that file*. `MODEL_TARGET`
    names `gpt_neox.py`, so the key is exactly the vendored file — re-vendor it and the
    entry invalidates, which is the reason the target names the model file rather than a
    shim (see the module docstring in `__init__.py`).

    What that key does **not** contain is a vLLM version — not in the directory
    (`VLLM_CACHE_ROOT/modelinfos`, registry.py:868-869), not in the filename
    (:871-873), not in the hash. Compare `compilation/decorators.py:259`, which does
    `sha256_hash.update(vllm.__version__.encode())`. So an unchanged plugin file across a
    vLLM upgrade reuses cached capability flags — `is_text_generation_model`,
    `supports_pp`, `attn_type` and the rest — computed against the *previous* vLLM. An
    in-tree model cannot hit this: its bytes ship with vLLM and change every release. It
    is a plugin-only staleness vector, and a frozen plugin is the case that triggers it.

    Tests must not depend on any of that, so: start cold.

    Subprocesses inherit this through `run()`, which copies `os.environ`.
    """
    root = tmp_path_factory.mktemp("vllm-cache")
    previous = os.environ.get("VLLM_CACHE_ROOT")
    os.environ["VLLM_CACHE_ROOT"] = str(root)
    yield
    if previous is None:
        os.environ.pop("VLLM_CACHE_ROOT", None)
    else:
        os.environ["VLLM_CACHE_ROOT"] = previous


def run(body: str, env: dict[str, str] | None = None, timeout: int = 600) -> str:
    """Run `body` in a fresh interpreter; return stdout, or fail with stderr."""
    # Drop the plugin's own knob from the ambient environment: a maintainer who has
    # exported it (it is the documented override) would otherwise get a red suite.
    base = {k: v for k, v in os.environ.items() if k != plugin.OVERRIDE_ENV}
    full = {**base, "VLLM_LOGGING_LEVEL": "ERROR", **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env=full,
        timeout=timeout,
        check=False,  # we assert on returncode ourselves, with stderr attached
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed ({proc.returncode})\n--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr[-4000:]}"
        )
    return proc.stdout


# --------------------------------------------------------------------------------
# The integration contract
# --------------------------------------------------------------------------------


def test_entry_point_is_in_the_group_vllm_actually_reads():
    """`vllm.general_plugins`, not `vllm.plugins`.

    Worth asserting literally: vLLM's own reference model plugin tells people to check
    `entry_points(group="vllm.plugins")`, which matches nothing and makes a working plugin
    look broken.
    """
    names = {ep.name: ep.value for ep in entry_points(group="vllm.general_plugins")}
    assert names.get("gptneox") == "vllm_gptneox_plugin:register", names
    assert "gptneox" not in {ep.name for ep in entry_points(group="vllm.plugins")}


def test_register_does_not_import_the_model():
    """Registration must stay lazy: `register()` runs in every forked worker, and importing
    a model that touches CUDA before a fork gives `Cannot re-initialize CUDA`."""
    out = run(
        """
        import sys
        from vllm import ModelRegistry
        import vllm_gptneox_plugin

        # Force the registering branch: while vLLM still ships the arch, register()
        # stands down and never calls register_model, which made this test vacuous.
        ModelRegistry.models.pop("GPTNeoXForCausalLM", None)
        vllm_gptneox_plugin.register()
        assert "GPTNeoXForCausalLM" in ModelRegistry.get_supported_archs(), "did not register"
        print("MODEL_IMPORTED", "vllm_gptneox_plugin.gpt_neox" in sys.modules)
        """
    )
    assert "MODEL_IMPORTED False" in out, out


def test_package_imports_without_vllm_or_torch():
    """If this package failed to import, vLLM would log a traceback, skip the plugin, and
    then serve the model through its Transformers backend while nothing downstream failed
    (measured: `Resolved architecture: TransformersForCausalLM`). Importing only stdlib is
    what makes that outcome unreachable."""
    out = run(
        """
        import sys

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("vllm", "torch"):
                    raise ImportError(f"blocked: {name}")
                return None

        sys.meta_path.insert(0, Blocker())
        for m in [m for m in sys.modules if m.split(".")[0] in ("vllm", "torch")]:
            del sys.modules[m]

        import vllm_gptneox_plugin
        print("IMPORTED_OK", vllm_gptneox_plugin.ARCHITECTURE)
        """
    )
    assert "IMPORTED_OK" in out, out


def test_every_module_in_the_package_imports():
    """The failure that killed vLLM's own reference model plugin.

    bart-plugin ships two model files with different import hygiene. `bart.py:40-53`
    wraps the `vllm.attention` -> `vllm.model_executor.layers.attention` move in a
    try/except; `florence2.py:16` makes the same import unguarded. vLLM deleted that
    package in a608b4c6c2 (#32064), first released in v0.16.0 — so Florence-2 has raised
    `ModuleNotFoundError: No module named 'vllm.attention'` ever since, across most of the
    range bart-plugin itself declares (`vllm>=0.13.0,<=0.24.0`). Reproduced against vLLM
    0.26.0 on 2026-08-14; vLLM still directs Florence-2 users there from
    `_OOT_SUPPORTED_MODELS`.

    Nothing caught it because registration is lazy. `register()` hands vLLM a
    `"module:class"` string and returns success, so the plugin reports both architectures
    registered and looks healthy right up until somebody asks for that model.

    This package has one model file, and `test_model_target_resolves_to_the_real_class`
    imports it — but only because it is the *registered* target. That is luck, not
    coverage. Walk every module, so a second model file cannot rot in silence, and report
    all failures at once instead of stopping at the first.
    """
    modules = sorted(
        f"{plugin.__name__}.{path.stem}"
        for path in SRC_ROOT.glob("*.py")
        if path.name != "__init__.py"
    )
    assert modules, f"no importable modules found under {SRC_ROOT}"

    failures = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 — report every failure, not the first
            failures.append(f"{name}: {type(exc).__name__}: {exc}")

    assert not failures, "modules that do not import:\n  " + "\n  ".join(failures)


def test_tested_vllm_is_readable_the_way_ci_reads_it():
    """CI derives the pinned wheel from `TESTED_VLLM` instead of restating it.

    The version used to live in two places kept "in lockstep" by a comment, and for
    several commits the constant named by that comment did not exist at all — while
    `ci.yml` and CONTRIBUTING.md both told maintainers to bump it. A promise no code
    checks is worse than no promise, so this checks it.

    Shape matters as much as presence: the pinned job interpolates the value straight
    into `vllm==${PINNED_VLLM}+cpu` and a wheels.vllm.ai URL, so anything with
    whitespace or a stray quote fails later and less clearly.
    """
    assert isinstance(plugin.TESTED_VLLM, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", plugin.TESTED_VLLM), plugin.TESTED_VLLM


def test_no_vllm_prefixed_env_vars():
    """`vllm/envs.py::validate_environ` flags every unknown `VLLM_*` name — a warning on
    every startup, and a hard `ValueError` under `--fail-on-environ-validation`. This
    plugin used `VLLM_GPTNEOX_PLUGIN_OVERRIDE` and tripped exactly that."""
    import vllm.envs as vllm_envs

    quoted = re.compile(r"""["'](VLLM_[A-Z0-9_]+)["']""")
    offenders = [
        f"{path.name}:{n}: {m.group(1)}"
        for path in sorted(SRC_ROOT.rglob("*.py"))
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        for m in quoted.finditer(line)
        if m.group(1) not in vllm_envs.environment_variables
    ]
    assert not offenders, (
        "VLLM_-prefixed env vars vLLM does not define:\n  " + "\n  ".join(offenders)
    )


# --------------------------------------------------------------------------------
# Registration behaviour
# --------------------------------------------------------------------------------


def test_stands_down_while_vllm_still_ships_the_arch():
    """Installing a plugin must never silently swap out an in-tree implementation."""
    out = run(
        f"""
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        load_general_plugins()
        print("RESOLVED", ModelRegistry.models["{ARCH}"].module_name)
        """
    )
    assert "RESOLVED vllm.model_executor.models.gpt_neox" in out, out


def test_override_env_hands_the_arch_to_the_plugin():
    out = run(
        f"""
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        load_general_plugins()
        print("RESOLVED", ModelRegistry.models["{ARCH}"].module_name)
        """,
        env={plugin.OVERRIDE_ENV: "1"},
    )
    assert f"RESOLVED {MODEL_MODULE}" in out, out


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        ("", False),
        ("0", False),
        ("false", False),
        # The ones the obvious `not in ("", "0", "false")` got wrong: all of these used
        # to mean *override*, silently handing the arch to the plugin.
        ("False", False),
        ("FALSE", False),
        ("no", False),
        ("off", False),
        (" ", False),
    ],
)
def test_override_env_is_an_allowlist_not_a_denylist(monkeypatch, value, expected):
    monkeypatch.setenv(plugin.OVERRIDE_ENV, value)
    assert plugin._override_requested() is expected


def test_fully_replaces_in_tree_support_once_vllm_drops_it():
    """The end state this exists for, simulated by deleting the arch before plugins load —
    which is what upstream removal leaves behind. Also covers re-entrancy."""
    out = run(
        f"""
        from vllm import ModelRegistry
        import vllm_gptneox_plugin
        ModelRegistry.models.pop("{ARCH}", None)
        for _ in range(3):
            vllm_gptneox_plugin.register()
        cls = ModelRegistry._try_load_model_cls("{ARCH}")
        # _try_load_model_cls catches everything and returns None; say so plainly rather
        # than dying on AttributeError and hiding the real cause in the log.
        assert cls is not None, "resolution returned None — see the ERROR log above"
        print("CLASS", cls.__module__, cls.__name__)
        """
    )
    assert f"CLASS vllm_gptneox_plugin.gpt_neox {ARCH}" in out, out


def test_model_target_resolves_to_the_real_class():
    """`MODEL_TARGET` is a string, so nothing but a test can prove it is not a typo.

    It is built from `__name__` rather than hardcoded, so renaming the package cannot
    leave it dangling — but the module and class halves are still text. Import them the
    same way vLLM's `_LazyRegisteredModel` does, and check the result is the class we
    think it is.
    """
    module_name, _, class_name = plugin.MODEL_TARGET.partition(":")
    assert module_name and class_name, plugin.MODEL_TARGET

    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    assert cls is not None, f"{plugin.MODEL_TARGET} does not resolve"
    assert cls.__name__ == plugin.ARCHITECTURE

    # And the target must name the model file itself, not a re-exporting shim: vLLM keys
    # its on-disk _ModelInfo cache on a hash of this module, so pointing at a file that
    # does not change when the model is re-vendored serves a stale entry.
    assert Path(module.__file__).name == "gpt_neox.py", module.__file__


# --------------------------------------------------------------------------------
# It actually runs
# --------------------------------------------------------------------------------

# Every generation payload carries the module that served it, so a test comparing outputs
# can prove the two runs really were different implementations. Without it, an override
# that silently failed to apply makes both legs the *same* in-tree model, the texts match,
# and the comparison passes having tested nothing — the vacuous-green shape that let
# bart-plugin report success while half of what it registers could not even import.
#
# Read it *after* `LLM(...)`, never at module scope. `load_general_plugins()` runs inside
# `EngineArgs.__post_init__`, so before the engine is built the registry still holds vLLM's
# in-tree entry and this reports `vllm.model_executor.models.gpt_neox` no matter what the
# override says. The first version of this read it too early and the assertion caught it.
_SERVED_BY = """
import vllm_gptneox_plugin as _p
from vllm import ModelRegistry as _R
_served = _R.models[_p.ARCHITECTURE].module_name
"""

GEN_IDS = (
    """
import json
from vllm import LLM, SamplingParams
llm = LLM(model="EleutherAI/pythia-70m", max_model_len=256, enforce_eager=True,
          dtype="float32", {extra})
"""
    + _SERVED_BY
    + """
o = llm.generate(["The capital of France is"],
                 SamplingParams(temperature=0.0, max_tokens=12))[0].outputs[0]
print("@@" + json.dumps({{"token_ids": list(o.token_ids), "text": o.text,
                          "served_by": _served}}))
"""
)

GEN = (
    """
import json
from vllm import LLM, SamplingParams
llm = LLM(model="EleutherAI/pythia-70m", max_model_len=256, enforce_eager=True,
          dtype="float32", {extra})
"""
    + _SERVED_BY
    + """
out = llm.generate(["The capital of France is"],
                   SamplingParams(temperature=0.0, max_tokens=12))
print("@@" + json.dumps({{"text": out[0].outputs[0].text, "served_by": _served}}))
"""
)


def _generate(extra: str = "", env: dict[str, str] | None = None) -> dict:
    """Generate once in a fresh interpreter; return `{"text": …, "served_by": …}`."""
    out = run(
        GEN.format(extra=extra),
        env={"VLLM_CPU_KVCACHE_SPACE": "2", **(env or {})},
        timeout=1800,
    )
    marker = [ln for ln in out.splitlines() if ln.startswith("@@")]
    assert marker, out[-3000:]
    return json.loads(marker[-1][2:])


@pytest.mark.weights
def test_plugin_generates_and_matches_the_in_tree_model():
    """The test that makes extraction trustworthy rather than hopeful.

    Only possible while vLLM still ships the architecture; once it drops it there is
    nothing to compare against — which is the argument for extracting *before* removal.
    """
    plugin_run = _generate(env={plugin.OVERRIDE_ENV: "1"})
    assert plugin_run["text"].strip(), "empty completion"

    in_tree_run = _generate(env={"VLLM_PLUGINS": ""})  # empty allowlist => no plugins

    # Assert the two legs really are different implementations *before* comparing them.
    # If the override quietly failed to apply, both would be vLLM's own model, the texts
    # would match trivially, and this test would be green while proving nothing.
    assert plugin_run["served_by"] == MODEL_MODULE, plugin_run["served_by"]
    assert in_tree_run["served_by"].startswith("vllm."), in_tree_run["served_by"]

    assert plugin_run["text"] == in_tree_run["text"], (
        f"extracted model diverged from in-tree\n  plugin : {plugin_run['text']!r}\n"
        f"  in-tree: {in_tree_run['text']!r}"
    )


@pytest.mark.weights
def test_works_from_source_without_being_installed():
    """The pre-wheel path. Entry points live in `.dist-info`, so a plain checkout registers
    nothing; `model_class_overrides` is vLLM's escape hatch and it re-applies inside every
    worker. Guards against the plugin growing a dependency on being installed."""
    # `VLLM_PLUGINS=""` is an empty allowlist, so no plugin loads and the entry point
    # cannot be what registers the arch. Asserting that precondition is the point: an
    # earlier version of this test silently proved nothing because the plugin was still
    # installed and doing the work. (The same shape as a stale *.egg-info making the
    # "pure source" check pass — verify the precondition, never assume it.)
    out = run(
        f"""
        from importlib.metadata import entry_points
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        load_general_plugins()
        assert "{ARCH}" not in ModelRegistry.models or \\
            ModelRegistry.models["{ARCH}"].module_name.startswith("vllm."), \\
            "plugin registered despite VLLM_PLUGINS='' — precondition broken"
        print("PRECONDITION_OK")
        """,
        env={"VLLM_PLUGINS": ""},
    )
    assert "PRECONDITION_OK" in out, out

    # No `served_by` assertion here, deliberately: `model_class_overrides` is applied at
    # resolve time and never writes to `ModelRegistry`, so the registry still names vLLM's
    # own module even though the plugin's class is what gets loaded. The precondition
    # above is what makes this leg meaningful.
    payload = _generate(
        extra=f'model_class_overrides={{"{ARCH}": "{MODEL_MODULE}:GPTNeoXForCausalLM"}}',
        env={"VLLM_PLUGINS": ""},
    )
    assert payload["text"].strip(), "empty completion via model_class_overrides"


@pytest.mark.weights
def test_output_matches_the_recorded_golden():
    """The oracle that outlives the reference.

    `test_plugin_generates_and_matches_the_in_tree_model` is the better check, but its
    oracle is vLLM's own copy of the model — which disappears on the day vLLM drops the
    architecture, i.e. exactly when this plugin starts mattering. So the reference output
    was recorded from the in-tree model *while it still existed*
    (`tests/golden/*.json`) and is compared against from then on.

    A mismatch is not automatically a bug. It means one of: upstream changed the
    numerics, the extraction changed the model, or you are on a different backend from
    the one the golden was recorded on (CPU wheel, float32, greedy). Find out which
    before regenerating — regenerating is how a real regression gets laundered into a
    new baseline.
    """
    golden_path = Path(__file__).parent / "golden" / "pythia-70m-greedy-fp32.json"
    golden = json.loads(golden_path.read_text())

    out = run(
        GEN_IDS.format(extra=""),
        env={"VLLM_CPU_KVCACHE_SPACE": "2", plugin.OVERRIDE_ENV: "1"},
        timeout=1800,
    )
    marker = [ln for ln in out.splitlines() if ln.startswith("@@")]
    assert marker, out[-3000:]
    got = json.loads(marker[-1][2:])
    # The golden is only evidence about *this* plugin if the plugin served it.
    assert got["served_by"] == MODEL_MODULE, got["served_by"]

    assert got["token_ids"] == golden["token_ids"], (
        "plugin output differs from the recorded golden.\n"
        f"  golden : {golden['token_ids']}\n  got    : {got['token_ids']}\n"
        f"  golden text: {golden['text']!r}\n  got text   : {got['text']!r}\n"
        f"  recorded on: {golden['_recorded']}"
    )
