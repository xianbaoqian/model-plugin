# SPDX-License-Identifier: Apache-2.0
"""GPT-NeoX / Pythia support for vLLM, out of tree.

The whole integration is one entry point and one call. vLLM discovers
`vllm.general_plugins` from installed distribution metadata and runs `register()` in
**every** process it creates — API server, engine core, and each TP/PP worker.

Two properties of this module are load-bearing, and both are about what it does *not* do:

1. **It imports nothing from vLLM or torch at module level.** `load_plugins_by_group`
   wraps the entry-point import in a bare `except Exception` and only logs, so a module
   that fails to import is skipped silently — after which vLLM resolves the architecture
   through its Transformers backend and serves a *different, slower model with no error*
   (measured: one INFO line, `Resolved architecture: TransformersForCausalLM`). Keeping
   this file free of heavy imports is what makes that unreachable.

2. **It hands the registry a `"module:class"` string, not a class.** vLLM stores it as a
   `_LazyRegisteredModel` and imports it later, in the process that builds the model.
   Importing the model here would touch CUDA before a fork and produce
   `Cannot re-initialize CUDA in forked subprocess`.

No environment variable here may start with `VLLM_`: `vllm/envs.py::validate_environ`
flags every unknown `VLLM_*` name, warning by default and raising under
`vllm serve --fail-on-environ-validation`.
"""

from __future__ import annotations

import logging
import os

__all__ = ["ARCHITECTURE", "TESTED_VLLM", "register"]

logger = logging.getLogger(__name__)

ARCHITECTURE = "GPTNeoXForCausalLM"
MODEL_TARGET = "vllm_gptneox_plugin.model:GPTNeoXForCausalLM"

# The newest vLLM this plugin's tests were green against. Only used to make the error in
# `model.py` actionable; the enforceable pin is `vllm>=…` in pyproject.toml.
TESTED_VLLM = "0.26.0 (568afb3a1, 2026-08-08)"

# Take over an architecture vLLM still ships in tree. Default is to stand down, so
# installing this can never silently change which code serves your model.
OVERRIDE_ENV = "GPTNEOX_PLUGIN_OVERRIDE"


def register() -> None:
    """Entry point for `vllm.plugins.load_general_plugins()`. Must be re-entrant."""
    from vllm import ModelRegistry

    override = os.environ.get(OVERRIDE_ENV, "") not in ("", "0", "false")
    if ARCHITECTURE in ModelRegistry.get_supported_archs() and not override:
        logger.info(
            "vllm-gptneox-plugin: %s is already supported in tree; standing down. "
            "Set %s=1 to override.",
            ARCHITECTURE,
            OVERRIDE_ENV,
        )
        return

    ModelRegistry.register_model(ARCHITECTURE, MODEL_TARGET)
    logger.info("vllm-gptneox-plugin: registered %s -> %s", ARCHITECTURE, MODEL_TARGET)
