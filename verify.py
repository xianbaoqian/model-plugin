#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-friendly verification of the installed Spark3 plugin boundary."""

from __future__ import annotations

import os
import tempfile
from importlib.metadata import entry_points
from pathlib import Path

import torch
from transformers import AutoConfig

os.environ.setdefault("VLLM_PLUGINS", "spark3")
os.environ.setdefault(
    "VLLM_CACHE_ROOT", str(Path(tempfile.gettempdir()) / "vllm-spark3-cache")
)


def main() -> int:
    from vllm import ModelRegistry
    from vllm.tool_parsers import ToolParserManager

    from vllm_spark3.model import Spark3ForCausalLM
    from vllm_spark3.registration import (
        ARCHITECTURE,
        MODEL_TARGET,
        TOOL_PARSER_ALIASES,
        register,
    )
    from vllm_spark3.tool_parser import Spark3ToolParser

    failures: list[str] = []

    print("== packaging and re-entrant registration ==")
    installed = [
        point
        for point in entry_points(group="vllm.general_plugins")
        if point.name == "spark3"
    ]
    entry_ok = len(installed) == 1 and installed[0].value == (
        "vllm_spark3.registration:register"
    )
    print(f"  {'ok ' if entry_ok else 'FAIL'} installed spark3 entry point")
    if not entry_ok:
        failures.append("packaging entry point")

    register()
    register()
    registered = ModelRegistry.models.get(ARCHITECTURE)
    target = (
        f"{getattr(registered, 'module_name', '')}:"
        f"{getattr(registered, 'class_name', '')}"
    )
    registration_ok = target == MODEL_TARGET
    print(f"  {'ok ' if registration_ok else 'FAIL'} {ARCHITECTURE} -> {target}")
    if not registration_ok:
        failures.append("model registration")

    print("\n== local Hugging Face config ==")
    model_dir = Path(__file__).parent / "spark3_dummy_model"
    config = AutoConfig.from_pretrained(model_dir)
    config_ok = config.model_type == "spark3" and config.architectures == [ARCHITECTURE]
    print(f"  {'ok ' if config_ok else 'FAIL'} {type(config).__name__}")
    if not config_ok:
        failures.append("config registration")

    round_trip = type(config).from_dict(config.to_dict())
    rope_ok = set(round_trip.rope_parameters) == {
        "full_attention",
        "sliding_attention",
    }
    print(f"  {'ok ' if rope_ok else 'FAIL'} nested RoPE config round trip")
    if not rope_ok:
        failures.append("config round trip")

    print("\n== lazy model inspection ==")
    info = ModelRegistry._try_inspect_model_cls(ARCHITECTURE)
    inspect_ok = bool(info and info.is_text_generation_model and info.supports_pp)
    detail = (
        f"text={info.is_text_generation_model} pp={info.supports_pp}"
        if info
        else "inspection failed"
    )
    print(f"  {'ok ' if inspect_ok else 'FAIL'} {detail}")
    if not inspect_ok:
        failures.append("model inspection")

    print("\n== checkpoint-name mapping ==")
    source_names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
    ]
    mapped = list(
        Spark3ForCausalLM.hf_to_vllm_mapper.apply(
            (name, torch.empty(0)) for name in source_names
        )
    )
    expected = [
        ("model.layers.0.self_attn.q_k_v_proj.weight", "q"),
        ("model.layers.0.self_attn.q_k_v_proj.weight", "k"),
        ("model.layers.0.self_attn.q_k_v_proj.weight", "v"),
        ("model.layers.0.mlp.gate_up_proj.weight", 0),
        ("model.layers.0.mlp.gate_up_proj.weight", 1),
    ]
    mapper_ok = [
        (name, getattr(tensor, "shard_id", None)) for name, tensor in mapped
    ] == expected
    print(f"  {'ok ' if mapper_ok else 'FAIL'} all five packed projections")
    if not mapper_ok:
        failures.append("weight mapping")

    print("\n== tool-parser aliases ==")
    parser_ok = all(
        ToolParserManager.get_tool_parser(alias) is Spark3ToolParser
        for alias in TOOL_PARSER_ALIASES
    )
    print(f"  {'ok ' if parser_ok else 'FAIL'} {', '.join(TOOL_PARSER_ALIASES)}")
    if not parser_ok:
        failures.append("tool-parser aliases")

    print()
    if failures:
        print(f"FAIL: {', '.join(failures)}")
        return 1
    print("All source-level checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
