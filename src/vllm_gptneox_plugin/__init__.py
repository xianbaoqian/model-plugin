# SPDX-License-Identifier: Apache-2.0
"""GPT-NeoX / Pythia support for vLLM, out of tree.

The whole integration is one entry point and one call. vLLM discovers
`vllm.general_plugins` from installed distribution metadata and runs `register()` in
**every** process it creates — API server, engine core, and each TP/PP worker.

Two properties of this module are load-bearing, and both are about what it does *not* do:

1. **It imports nothing from vLLM or torch at module level.** `load_plugins_by_group`
   wraps the entry-point import in a bare `except Exception` and only logs, so a module
   that fails to import is skipped without raising — a traceback goes to the log and
   startup continues, after which vLLM resolves the architecture through its Transformers
   backend and serves a *different, slower model* while nothing downstream fails
   (measured: `Resolved architecture: TransformersForCausalLM`).

2. **It hands the registry a `"module:class"` string, not a class.** vLLM stores it as a
   `_LazyRegisteredModel` and imports it later, in the process that builds the model.
   Importing the model here would touch CUDA before a fork and produce
   `Cannot re-initialize CUDA in forked subprocess`.

The target names the model module directly. That is not arbitrary: vLLM caches the
model's `_ModelInfo` to disk keyed on a hash of the target module
(`_LazyRegisteredModel._get_modelinfo_module_hash`), so pointing at the file that actually
changes when you re-vendor is what makes the cache invalidate. An earlier version routed
through a static `model.py` shim and had to register the *package* — whose hash covers
every file — to get the same effect; naming `gpt_neox.py` gets it for free.

The string is built from `__name__`, so renaming the package cannot leave it dangling, and
`test_model_target_resolves` imports it to prove it points at a real class.

No environment variable here may start with `VLLM_`: `vllm/envs.py::validate_environ`
flags every unknown `VLLM_*` name, warning by default and raising under
`vllm serve --fail-on-environ-validation`.
"""

from __future__ import annotations

import logging
import os

__all__ = ["ARCHITECTURE", "MODEL_TARGET", "register"]

logger = logging.getLogger(__name__)

ARCHITECTURE = "GPTNeoXForCausalLM"
MODEL_TARGET = f"{__name__}.gpt_neox:{ARCHITECTURE}"

# Take over an architecture vLLM still ships in tree. Default is to stand down, so
# installing this can never silently change which code serves your model.
OVERRIDE_ENV = "GPTNEOX_PLUGIN_OVERRIDE"

_TRUE = frozenset({"1", "true", "yes", "on"})


def _override_requested() -> bool:
    """Anything not explicitly truthy means "stand down".

    Deliberately an allowlist. The obvious `value not in ("", "0", "false")` reads fine and
    is wrong: it makes `False`, `no`, `off` and a single space all mean *override*, which
    breaks this plugin's one safety promise for anyone who writes `=false`.
    """
    return os.environ.get(OVERRIDE_ENV, "").strip().lower() in _TRUE


def register() -> None:
    """Entry point for `vllm.plugins.load_general_plugins()`. Must be re-entrant."""
    from vllm import ModelRegistry

    if (
        ARCHITECTURE in ModelRegistry.get_supported_archs()
        and not _override_requested()
    ):
        logger.info(
            "vllm-gptneox-plugin: %s is already supported in tree; standing down. "
            "Set %s=1 to override.",
            ARCHITECTURE,
            OVERRIDE_ENV,
        )
        return

    ModelRegistry.register_model(ARCHITECTURE, MODEL_TARGET)
    logger.info("vllm-gptneox-plugin: registered %s -> %s", ARCHITECTURE, MODEL_TARGET)
