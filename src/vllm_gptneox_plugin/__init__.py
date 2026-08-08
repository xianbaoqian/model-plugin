# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin providing GPT-NeoX / Pythia support out of tree.

vLLM discovers this through the `vllm.general_plugins` entry point declared in
`pyproject.toml`, and calls `register()` in **every** process it creates — the API
server, the engine core, and each TP/PP worker. So `register()` has to be re-entrant
and it has to be cheap, and it must not import torch or touch CUDA, because doing
that before a fork is what produces `Cannot re-initialize CUDA in forked subprocess`.

Both constraints are met by handing `ModelRegistry` a `"module:class"` *string*. vLLM
stores it as a `_LazyRegisteredModel` and imports it later, in the process that will
actually build the model. Nothing in this module imports the model itself.
"""

from __future__ import annotations

import logging
import os

from ._compat import (
    MODEL_ARCHITECTURES,
    VERIFIED_BUILDS,
    classify_installed_vllm,
)

__all__ = ["register"]

logger = logging.getLogger(__name__)

_MODEL_TARGET = "vllm_gptneox_plugin.model:GPTNeoXForCausalLM"

# Set to 1 to take over an architecture vLLM still ships in tree. Default is to stand
# down, so installing this plugin can never silently change which code serves a model
# that vLLM already supports.
_OVERRIDE_ENV = "GPTNEOX_PLUGIN_OVERRIDE"


def _override_requested() -> bool:
    return os.environ.get(_OVERRIDE_ENV, "") not in ("", "0", "false")


def register() -> None:
    """Entry point called by `vllm.plugins.load_general_plugins()`."""
    from vllm import ModelRegistry

    status, matched, installed = classify_installed_vllm()
    newest = VERIFIED_BUILDS[-1]

    if status == "untested":
        # Not fatal: the API surface may well be intact. The real verdict comes from
        # model.py's guarded import, which runs where importing vllm internals is safe.
        logger.warning(
            "vllm-gptneox-plugin has not been tested against vLLM %s "
            "(newest verified build: %s, tested %s). The model will still be "
            "registered; run `python -m vllm_gptneox_plugin.selfcheck` to check the "
            "API surface, or `pytest` to confirm numerics.",
            installed,
            newest.version,
            newest.tested_on,
        )
    elif status == "verified":
        logger.debug(
            "vllm-gptneox-plugin: vLLM %s is a verified build (tested %s).",
            installed,
            matched.tested_on if matched else "unknown",
        )

    already = set(ModelRegistry.get_supported_archs())
    for arch in MODEL_ARCHITECTURES:
        if arch in already and not _override_requested():
            logger.info(
                "vllm-gptneox-plugin: %s is already supported by vLLM %s in tree; "
                "leaving the in-tree implementation in place. Set %s=1 to override.",
                arch,
                installed,
                _OVERRIDE_ENV,
            )
            continue

        ModelRegistry.register_model(arch, _MODEL_TARGET)
        logger.info(
            "vllm-gptneox-plugin: registered %s -> %s%s",
            arch,
            _MODEL_TARGET,
            " (overriding in-tree implementation)" if arch in already else "",
        )
