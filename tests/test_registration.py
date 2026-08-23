# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoConfig
from vllm import ModelRegistry
from vllm.tool_parsers import ToolParserManager

from vllm_spark3.config import Spark3Config
from vllm_spark3.registration import (
    ARCHITECTURE,
    MODEL_TARGET,
    TOOL_PARSER_ALIASES,
    TOOL_PARSER_TARGET,
    _register_tool_parser_aliases,
    register,
)


@pytest.fixture
def isolated_registries(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    monkeypatch.setattr(
        ToolParserManager,
        "tool_parsers",
        ToolParserManager.tool_parsers.copy(),
    )
    monkeypatch.setattr(
        ToolParserManager,
        "lazy_parsers",
        ToolParserManager.lazy_parsers.copy(),
    )
    ModelRegistry.models.pop(ARCHITECTURE, None)
    for alias in TOOL_PARSER_ALIASES:
        ToolParserManager.tool_parsers.pop(alias, None)
        ToolParserManager.lazy_parsers.pop(alias, None)


def test_registration_module_is_lightweight_in_a_fresh_process() -> None:
    plugin_src = Path(__file__).resolve().parents[1] / "src"
    script = f"""
import sys
sys.path.insert(0, {str(plugin_src)!r})
import vllm_spark3.registration
unexpected = {{name for name in ('torch', 'transformers', 'vllm',
    'vllm_spark3.config', 'vllm_spark3.model', 'vllm_spark3.tool_parser')
    if name in sys.modules}}
assert not unexpected, unexpected
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_register_is_reentrant_and_keeps_model_and_parser_lazy(
    isolated_registries,
) -> None:
    register()
    first_model = ModelRegistry.models[ARCHITECTURE]
    register()

    assert isinstance(AutoConfig.for_model("spark3"), Spark3Config)
    assert ModelRegistry.models[ARCHITECTURE] is first_model
    assert (first_model.module_name, first_model.class_name) == tuple(
        MODEL_TARGET.split(":", 1)
    )
    assert all(
        ToolParserManager.lazy_parsers[alias] == TOOL_PARSER_TARGET
        for alias in TOOL_PARSER_ALIASES
    )


def test_register_call_keeps_implementation_modules_lazy_in_a_fresh_process() -> None:
    script = """
import sys
from vllm_spark3.registration import register
register()
assert 'vllm_spark3.model' not in sys.modules
assert 'vllm_spark3.tool_parser' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_registration_rejects_a_different_model_owner(
    isolated_registries,
    monkeypatch,
) -> None:
    monkeypatch.setitem(
        ModelRegistry.models,
        ARCHITECTURE,
        SimpleNamespace(module_name="another_plugin.model", class_name="OtherModel"),
    )

    with pytest.raises(RuntimeError, match="already registered"):
        register()


@pytest.mark.parametrize("collision_kind", ["lazy", "eager"])
@pytest.mark.parametrize("alias", TOOL_PARSER_ALIASES)
def test_parser_collision_preflight_has_no_partial_registration(
    isolated_registries,
    monkeypatch,
    collision_kind,
    alias,
) -> None:
    other_alias = next(name for name in TOOL_PARSER_ALIASES if name != alias)
    if collision_kind == "lazy":
        monkeypatch.setitem(
            ToolParserManager.lazy_parsers,
            alias,
            ("another_plugin.parser", "OtherParser"),
        )
    else:
        foreign = type("OtherParser", (), {})
        foreign.__module__ = "another_plugin.parser"
        monkeypatch.setitem(ToolParserManager.tool_parsers, alias, foreign)

    with pytest.raises(RuntimeError, match=alias):
        _register_tool_parser_aliases()

    assert other_alias not in ToolParserManager.lazy_parsers
    assert other_alias not in ToolParserManager.tool_parsers


def test_installed_entry_point_is_unique() -> None:
    matching = [
        point
        for point in entry_points(group="vllm.general_plugins")
        if point.name == "spark3"
    ]

    assert [(point.name, point.value) for point in matching] == [
        ("spark3", "vllm_spark3.registration:register")
    ]


@pytest.mark.parametrize("allowlist", ["", "spark3"])
def test_real_plugin_loader_honors_the_allowlist(tmp_path, allowlist) -> None:
    script = """
import json
import sys
from vllm import ModelRegistry
from vllm.plugins import load_general_plugins
from vllm.tool_parsers import ToolParserManager
load_general_plugins()
entry = ModelRegistry.models.get('Spark3ForCausalLM')
print(json.dumps({
    'model': None if entry is None else [entry.module_name, entry.class_name],
    'parsers': [name for name in ('spark', 'spark3')
                if name in ToolParserManager.list_registered()],
    'model_imported': 'vllm_spark3.model' in sys.modules,
    'parser_imported': 'vllm_spark3.tool_parser' in sys.modules,
}))
"""
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = allowlist
    env["VLLM_CACHE_ROOT"] = str(tmp_path / "cache")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.splitlines()[-1])
    if allowlist:
        assert payload == {
            "model": ["vllm_spark3.model", "Spark3ForCausalLM"],
            "parsers": ["spark", "spark3"],
            "model_imported": False,
            "parser_imported": False,
        }
    else:
        assert payload == {
            "model": None,
            "parsers": [],
            "model_imported": False,
            "parser_imported": False,
        }
