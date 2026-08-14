#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the DeepSeek-V4 extraction experiment. See FINDINGS.md for the results.

    VLLM_PLUGINS=deepseek_v4 python verify.py

Needs vLLM 0.26.0 installed (CPU wheel is fine — no GPU is used). Exits non-zero if any
of the things that *should* transfer stopped transferring.
"""

from __future__ import annotations

import sys

ARCHS = ["DeepseekV4ForCausalLM", "DeepSeekV4MTPModel", "DSparkDraftModel"]


def main() -> int:
    from vllm import ModelRegistry
    from vllm.plugins import load_general_plugins

    failures: list[str] = []

    # Simulate the post-eviction world: vLLM no longer ships these architectures.
    for arch in ARCHS:
        ModelRegistry.models.pop(arch, None)
    load_general_plugins()

    print("== registration ==")
    for arch in ARCHS:
        entry = ModelRegistry.models.get(arch)
        ok = entry is not None and entry.module_name.startswith("vllm_deepseek_v4_plugin")
        print(f"  {'ok ' if ok else 'FAIL'} {arch:24s} -> {entry.module_name if entry else None}")
        if not ok:
            failures.append(f"registration: {arch}")

    print("\n== class resolution (imports 17,930 LOC of MLA + MoE + kernels) ==")
    for arch in ARCHS:
        cls = ModelRegistry._try_load_model_cls(arch)
        ok = cls is not None and cls.__module__.startswith("vllm_deepseek_v4_plugin")
        print(f"  {'ok ' if ok else 'FAIL'} {arch:24s} -> {cls.__module__ if cls else 'FAILED'}")
        if not ok:
            failures.append(f"resolution: {arch}")

    print("\n== vLLM model inspection (the gate test_initialization relies on) ==")
    for arch in ["DeepseekV4ForCausalLM", "DeepSeekV4MTPModel"]:
        info = ModelRegistry._try_inspect_model_cls(arch)
        ok = info is not None and getattr(info, "is_text_generation_model", False)
        detail = (
            f"text_gen={info.is_text_generation_model} pp={getattr(info, 'supports_pp', '?')}"
            if info
            else "INSPECTION FAILED"
        )
        print(f"  {'ok ' if ok else 'FAIL'} {arch:24s} -> {detail}")
        if not ok:
            failures.append(f"inspection: {arch}")

    print("\n== quantization method registered from the plugin ==")
    from vllm.model_executor.layers.quantization import get_quantization_config

    try:
        mod = get_quantization_config("deepseek_v4_fp8").__module__
        ok = mod.startswith("vllm_deepseek_v4_plugin")
        print(f"  {'ok ' if ok else 'FAIL'} deepseek_v4_fp8 -> {mod}")
        if not ok:
            failures.append("quantization")
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL deepseek_v4_fp8 -> {type(exc).__name__}: {exc}")
        failures.append("quantization")

    print("\n== the plugin owns its torch operator namespace ==")
    import torch

    ok = hasattr(torch.ops, "vllm_deepseek_v4_plugin")
    print(f"  {'ok ' if ok else 'FAIL'} torch.ops.vllm_deepseek_v4_plugin exists")
    if not ok:
        failures.append("torch namespace")

    print("\n== NOT provided by the plugin (needs vLLM; see FINDINGS.md) ==")
    import inspect

    from vllm.config.speculative import SpeculativeConfig

    src = inspect.getsource(SpeculativeConfig.hf_config_override)
    print(f"  speculative.py hard-codes 'deepseek_v4': {'deepseek_v4' in src}")
    print("    -> MTP/DSpark routing works today only because vLLM keeps that branch.")

    print()
    if failures:
        print(f"FAILURES: {failures}")
        return 1
    print("All transferable capabilities verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
