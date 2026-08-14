# SPDX-License-Identifier: Apache-2.0
"""Light entry point. Imports nothing heavy: register() runs in every worker."""
import logging

logger = logging.getLogger(__name__)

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

    # deepseek_v4_fp8 lived in the evicted directory; vLLM's quantization __init__
    # still lazily imports it, so the plugin has to supply it or that path breaks.
    try:
        from vllm.model_executor.layers.quantization import register_quantization_config

        from vllm_deepseek_v4_plugin.quant_config import DeepseekV4FP8Config

        register_quantization_config("deepseek_v4_fp8")(DeepseekV4FP8Config)
        logger.info("vllm-deepseek-v4-plugin: registered deepseek_v4_fp8")
    except Exception as exc:  # noqa: BLE001 - report, do not kill the process
        logger.warning("quant registration skipped: %s", exc)
