# SPDX-License-Identifier: Apache-2.0
"""Does vLLM actually pick this plugin up, and does it serve the model from here?

Each test that touches the process-wide `ModelRegistry` runs in a subprocess. The
registry is global mutable state shared with vLLM itself; mutating it in-process and
restoring it afterwards works right up until it doesn't, and the failure looks like an
unrelated test flaking. A subprocess also happens to be the honest test — it exercises
entry-point discovery from a cold interpreter, which is what really happens.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from vllm_gptneox_plugin import _compat
from vllm_gptneox_plugin._compat import MODEL_ARCHITECTURES


def _compat_module_file() -> str:
    return _compat.__file__

ARCH = MODEL_ARCHITECTURES[0]
PLUGIN_MODULE = "vllm_gptneox_plugin.model"
MODEL_MODULE = "vllm_gptneox_plugin.gpt_neox"


def run_in_subprocess(body: str, env: dict[str, str] | None = None) -> str:
    """Run `body` in a fresh interpreter; return stdout. Raise with stderr on failure."""
    import os

    full_env = {**os.environ, **(env or {})}
    full_env.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=300,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed ({proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout


def test_entry_point_is_declared_in_the_group_vllm_reads():
    """`vllm.general_plugins` is the only group `load_general_plugins()` looks at.

    Worth asserting literally: vLLM's own reference plugin README tells people to check
    `entry_points(group="vllm.plugins")`, which matches nothing and makes a working
    plugin look broken.
    """
    names = {ep.name: ep.value for ep in entry_points(group="vllm.general_plugins")}
    assert "gptneox" in names, f"plugin not in vllm.general_plugins; found {names}"
    assert names["gptneox"] == "vllm_gptneox_plugin:register"

    stale = {ep.name for ep in entry_points(group="vllm.plugins")}
    assert "gptneox" not in stale, "vllm.plugins is not a group vLLM reads"


def test_plugin_owns_no_vllm_prefixed_env_vars():
    """A plugin must not squat on the `VLLM_` env-var namespace.

    `vllm/envs.py::validate_environ` walks `os.environ` and flags every `VLLM_*` name
    that is not one of vLLM's own: a warning on every startup by default, and a hard
    `ValueError` under `vllm serve --fail-on-environ-validation`. This plugin originally
    used `VLLM_GPTNEOX_PLUGIN_OVERRIDE` and tripped exactly that — measured:

        ValueError: Unknown vLLM environment variable detected: VLLM_GPTNEOX_PLUGIN_OVERRIDE

    Own your own prefix instead. Only *string literals* are checked: an env-var name is
    only dangerous once it reaches `os.environ`, and matching bare identifiers would flag
    ordinary module constants.
    """
    import vllm.envs as vllm_envs

    src_root = Path(_compat_module_file()).parent
    quoted_vllm_name = re.compile(r"""["'](VLLM_[A-Z0-9_]+)["']""")
    offenders: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in quoted_vllm_name.finditer(line):
                name = match.group(1)
                if name not in vllm_envs.environment_variables:
                    offenders.append(f"{path.name}:{lineno}: {name}")

    assert not offenders, (
        "plugin references VLLM_-prefixed env vars that vLLM does not define; "
        "validate_environ will warn or hard-fail on these:\n  " + "\n  ".join(offenders)
    )


def test_plugin_package_imports_without_vllm_or_torch():
    """The entry point must survive a vLLM that has been refactored out from under it.

    This is load-bearing, and the reason is nastier than it looks. `load_plugins_by_group`
    wraps `plugin.load()` in a bare `except Exception` and only logs — so if importing
    this package raised, the plugin would be skipped silently and the architecture would
    never be registered. vLLM then falls back to the Transformers backend and **serves the
    model anyway**, with one INFO line (`Resolved architecture: TransformersForCausalLM`)
    and no error. The user gets a silently different, slower implementation instead of a
    failure they can act on.

    So `vllm_gptneox_plugin` and `._compat` import stdlib and `packaging` only. Nothing
    vLLM can do to its own internals can stop the entry point from loading and reporting.
    """
    out = run_in_subprocess(
        """
        import sys

        class Blocker:
            def find_module(self, name, path=None):
                return None
            def find_spec(self, name, path=None, target=None):
                if name == "vllm" or name.startswith("vllm.") or name == "torch" \\
                        or name.startswith("torch."):
                    raise ImportError(f"blocked: {name}")
                return None

        sys.meta_path.insert(0, Blocker())
        for mod in [m for m in sys.modules if m.startswith(("vllm", "torch"))]:
            del sys.modules[mod]

        import vllm_gptneox_plugin
        from vllm_gptneox_plugin import _compat
        status, _, installed = _compat.classify_installed_vllm()
        print("IMPORTED_OK", status, installed)
        """
    )
    assert "IMPORTED_OK" in out, out


def test_registration_is_lazy_and_does_not_import_the_model():
    """`register()` runs in every forked worker, so it must not drag torch in early.

    vLLM's docs call this out: eagerly importing a model that touches CUDA yields
    `Cannot re-initialize CUDA in forked subprocess`. Handing the registry a
    `"module:class"` string defers the import to the process that builds the model.
    """
    out = run_in_subprocess(
        """
        import sys
        import vllm_gptneox_plugin
        vllm_gptneox_plugin.register()
        print("MODEL_IMPORTED", "vllm_gptneox_plugin.gpt_neox" in sys.modules)
        """
    )
    assert "MODEL_IMPORTED False" in out, out


def test_plugin_stands_down_when_vllm_still_ships_the_arch():
    """Installing a plugin must not silently swap out an in-tree implementation."""
    out = run_in_subprocess(
        """
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        in_tree = ModelRegistry.models["GPTNeoXForCausalLM"].module_name
        load_general_plugins()
        print("RESOLVED", ModelRegistry.models["GPTNeoXForCausalLM"].module_name)
        print("WAS_IN_TREE", in_tree)
        """
    )
    assert "RESOLVED vllm.model_executor.models.gpt_neox" in out, out


def test_override_env_hands_the_arch_to_the_plugin():
    out = run_in_subprocess(
        """
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        load_general_plugins()
        print("RESOLVED", ModelRegistry.models["GPTNeoXForCausalLM"].module_name)
        """,
        env={"GPTNEOX_PLUGIN_OVERRIDE": "1"},
    )
    assert f"RESOLVED {PLUGIN_MODULE}" in out, out


def test_plugin_fully_replaces_in_tree_support_once_vllm_drops_it():
    """The end state this whole exercise is for.

    Simulated by deleting the arch from the registry before the plugin loads, which is
    exactly what vLLM removing `gpt_neox.py` would leave behind. The class vLLM then
    resolves must come out of the plugin package.
    """
    out = run_in_subprocess(
        """
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins

        # Simulate vLLM having deprecated the architecture out of tree.
        ModelRegistry.models.pop("GPTNeoXForCausalLM", None)
        assert "GPTNeoXForCausalLM" not in ModelRegistry.get_supported_archs()

        load_general_plugins()
        cls = ModelRegistry._try_load_model_cls("GPTNeoXForCausalLM")
        print("CLASS_MODULE", cls.__module__)
        print("CLASS_NAME", cls.__name__)
        """
    )
    assert f"CLASS_MODULE {MODEL_MODULE}" in out, out
    assert "CLASS_NAME GPTNeoXForCausalLM" in out, out


def test_register_is_reentrant():
    """vLLM calls plugins once per process and warns they may be called repeatedly."""
    out = run_in_subprocess(
        """
        from vllm import ModelRegistry
        import vllm_gptneox_plugin
        ModelRegistry.models.pop("GPTNeoXForCausalLM", None)
        for _ in range(3):
            vllm_gptneox_plugin.register()
        print("RESOLVED", ModelRegistry.models["GPTNeoXForCausalLM"].module_name)
        """
    )
    assert f"RESOLVED {PLUGIN_MODULE}" in out, out


def test_vllm_plugins_allowlist_can_isolate_this_plugin():
    """`VLLM_PLUGINS` is a comma-separated allowlist of plugin *names*.

    Unset loads everything; an empty string loads nothing. It is not a boolean — the
    reference plugin's README suggests `VLLM_PLUGINS=all`, which silently loads no
    plugin at all, because no plugin is named "all".
    """
    out = run_in_subprocess(
        """
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        ModelRegistry.models.pop("GPTNeoXForCausalLM", None)
        load_general_plugins()
        print("PRESENT", "GPTNeoXForCausalLM" in ModelRegistry.get_supported_archs())
        """,
        env={"VLLM_PLUGINS": "gptneox"},
    )
    assert "PRESENT True" in out, out

    out = run_in_subprocess(
        """
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins
        ModelRegistry.models.pop("GPTNeoXForCausalLM", None)
        load_general_plugins()
        print("PRESENT", "GPTNeoXForCausalLM" in ModelRegistry.get_supported_archs())
        """,
        env={"VLLM_PLUGINS": "all"},
    )
    assert "PRESENT False" in out, (
        "VLLM_PLUGINS=all should match no plugin name and load nothing:\n" + out
    )


def test_selfcheck_cli_exits_zero_on_a_verified_build():
    proc = subprocess.run(
        [sys.executable, "-m", "vllm_gptneox_plugin.selfcheck"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "API surface" in proc.stdout


@pytest.mark.parametrize("arch", MODEL_ARCHITECTURES)
def test_declared_architectures_are_non_empty_strings(arch):
    assert isinstance(arch, str) and arch
