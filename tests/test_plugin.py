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
# The registered target is the package, not model.py — see __init__.py note (3) on
# vLLM's model-info cache hashing the whole package only for an __init__.py target.
MODEL_MODULE = "vllm_gptneox_plugin"
SRC_ROOT = Path(plugin.__file__).parent


@pytest.fixture(scope="session", autouse=True)
def _isolated_vllm_cache(tmp_path_factory):
    """Give the whole session a private, empty vLLM cache.

    vLLM memoises `_ModelInfo` to `$VLLM_CACHE_ROOT/modelinfos/<module>-<class>.json`,
    keyed on a hash of the target module (registry.py:912). That hash covers this whole
    package, so a re-extracted `gpt_neox.py` does invalidate it — but only because the
    registered target is the package. Any future change back to a per-file target, or a
    cache entry orphaned by renaming the target, would let a test pass against a model it
    is not actually loading. Cheapest way to never think about it again: start cold.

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
    """If this package failed to import, vLLM would log it, skip the plugin, and then serve
    the model through its Transformers backend with no error at all (measured:
    `Resolved architecture: TransformersForCausalLM`). Importing only stdlib is what makes
    that outcome unreachable."""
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
    assert not offenders, "VLLM_-prefixed env vars vLLM does not define:\n  " + "\n  ".join(
        offenders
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
        ("1", True), ("true", True), ("TRUE", True), ("yes", True), ("on", True),
        ("", False), ("0", False), ("false", False),
        # The ones the obvious `not in ("", "0", "false")` got wrong: all of these used
        # to mean *override*, silently handing the arch to the plugin.
        ("False", False), ("FALSE", False), ("no", False), ("off", False), (" ", False),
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


def test_upstream_drift_produces_an_actionable_error():
    """Simulate the refactor that actually happened — `vllm/attention/` deleted, the model's
    `Attention` import unresolvable — and check the message says what to do rather than
    leaving a bare ImportError five frames into engine startup."""
    out = run(
        """
        import sys

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name == "vllm.model_executor.layers.attention":
                    raise ImportError("cannot import name 'Attention'")
                return None

        sys.meta_path.insert(0, Blocker())
        sys.modules.pop("vllm.model_executor.layers.attention", None)
        try:
            import vllm_gptneox_plugin.model  # noqa: F401
            print("NO_ERROR")
        except ImportError as exc:
            print("MESSAGE_START")
            print(exc)
        """
    )
    assert "NO_ERROR" not in out, out
    assert "upstream refactor" in out, out
    assert "extract_from_vllm.py" in out, out
    assert plugin.TESTED_VLLM in out, out


# --------------------------------------------------------------------------------
# It actually runs
# --------------------------------------------------------------------------------

GEN = """
import json
from vllm import LLM, SamplingParams
llm = LLM(model="EleutherAI/pythia-70m", max_model_len=256, enforce_eager=True,
          dtype="float32", {extra})
out = llm.generate(["The capital of France is"],
                   SamplingParams(temperature=0.0, max_tokens=12))
print("@@" + json.dumps({{"text": out[0].outputs[0].text}}))
"""


def _generate(extra: str = "", env: dict[str, str] | None = None) -> str:
    out = run(
        GEN.format(extra=extra),
        env={"VLLM_CPU_KVCACHE_SPACE": "2", **(env or {})},
        timeout=1800,
    )
    marker = [ln for ln in out.splitlines() if ln.startswith("@@")]
    assert marker, out[-3000:]
    return json.loads(marker[-1][2:])["text"]


@pytest.mark.weights
def test_plugin_generates_and_matches_the_in_tree_model():
    """The test that makes extraction trustworthy rather than hopeful.

    Only possible while vLLM still ships the architecture; once it drops it there is
    nothing to compare against — which is the argument for extracting *before* removal.
    """
    plugin_text = _generate(env={plugin.OVERRIDE_ENV: "1"})
    assert plugin_text.strip(), "empty completion"

    in_tree_text = _generate(env={"VLLM_PLUGINS": ""})  # empty allowlist => no plugins
    assert plugin_text == in_tree_text, (
        f"extracted model diverged from in-tree\n  plugin : {plugin_text!r}\n"
        f"  in-tree: {in_tree_text!r}"
    )


@pytest.mark.weights
def test_works_from_source_without_being_installed():
    """The pre-wheel path. Entry points live in `.dist-info`, so a plain checkout registers
    nothing; `model_class_overrides` is vLLM's escape hatch and it re-applies inside every
    worker. Guards against the plugin growing a dependency on being installed."""
    text = _generate(
        extra=f'model_class_overrides={{"{ARCH}": "{MODEL_MODULE}:GPTNeoXForCausalLM"}}',
        env={"VLLM_PLUGINS": ""},  # prove it is the override doing the work, not the plugin
    )
    assert text.strip(), "empty completion via model_class_overrides"
