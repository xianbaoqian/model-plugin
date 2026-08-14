# SPDX-License-Identifier: Apache-2.0
"""Entry point for the DeepSeek-V4 plugin experiment.

This is a SEPARATE top-level module rather than the package's `__init__.py`, and that is
forced by the shape of `vllm/models/<name>/`: upstream's `__init__.py` is a platform
dispatcher that imports `current_platform` and then pulls in the whole nvidia/amd/xpu
model at import time. `register()` runs in every vLLM process including forked workers,
so it must not do that. A plugin that mirrors the `vllm/models/<name>/` layout therefore
needs one extra light module that the entry point targets.

Everything registered here is reachable from a third-party package. What is NOT reachable
is recorded in FINDINGS.md, which is the actual output of this experiment.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Mirrors vllm/model_executor/models/registry.py:96, :622, :648 — three architectures,
# all pointing into one package.
ARCHITECTURES = {
    "DeepseekV4ForCausalLM": "vllm_deepseek_v4_plugin:DeepseekV4ForCausalLM",
    "DSparkDraftModel": "vllm_deepseek_v4_plugin:DSparkDeepseekV4ForCausalLM",
    "DeepSeekV4MTPModel": "vllm_deepseek_v4_plugin:DeepSeekV4MTP",
}


def register() -> None:
    from vllm import ModelRegistry

    for arch, target in ARCHITECTURES.items():
        ModelRegistry.register_model(arch, target)
    logger.info("vllm-deepseek-v4-plugin: registered %s", ", ".join(ARCHITECTURES))

    _register_quantization()
    _register_hf_config()


def _register_quantization() -> None:
    """`deepseek_v4_fp8` — in tree this is a hard-coded entry in two places.

    vllm/model_executor/layers/quantization/__init__.py:36 lists the method name and :164
    maps it to the class. `register_quantization_config` is the sanctioned third-party
    route, so this part transfers cleanly.
    """
    from vllm.model_executor.layers.quantization import register_quantization_config

    from vllm_deepseek_v4_plugin.quant_config import DeepseekV4FP8Config

    try:
        register_quantization_config("deepseek_v4_fp8")(DeepseekV4FP8Config)
    except ValueError as exc:
        # In-tree vLLM already owns this name; the decorator refuses to overwrite.
        logger.info("deepseek_v4_fp8 already registered in-tree (%s)", exc)


def _register_hf_config() -> None:
    """`DeepseekV4Config` — vLLM's own `_CONFIG_REGISTRY` is a closed LazyConfigDict
    (vllm/transformers_utils/config.py:89), so the sanctioned route is the transformers
    side: `AutoConfig.register`. This is what any plugin for a model transformers does not
    know must do, and it must happen before the config is parsed."""
    from transformers import AutoConfig

    try:
        from vllm.transformers_utils.configs.deepseek_v4 import DeepseekV4Config
    except ImportError:
        logger.info("no in-tree DeepseekV4Config to re-register")
        return

    try:
        AutoConfig.register("deepseek_v4", DeepseekV4Config, exist_ok=True)
    except Exception as exc:  # noqa: BLE001 — informational for the experiment
        logger.info("AutoConfig.register skipped: %s", exc)
