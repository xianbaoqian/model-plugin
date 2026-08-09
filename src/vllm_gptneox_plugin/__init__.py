# SPDX-License-Identifier: Apache-2.0
"""GPT-NeoX / Pythia support for vLLM, out of tree.

The whole integration is one entry point and one call. vLLM discovers
`vllm.general_plugins` from installed distribution metadata and runs `register()` in
**every** process it creates — API server, engine core, and each TP/PP worker.

Three properties of this module are load-bearing, and all three are about what it does
*not* do:

1. **It imports nothing from vLLM or torch at module level.** `load_plugins_by_group`
   wraps the entry-point import in a bare `except Exception` and only logs, so a module
   that fails to import is skipped without raising — an 18-line traceback goes to the log
   and startup continues, after which vLLM resolves the architecture through its
   Transformers backend and serves a *different, slower model* while nothing downstream
   fails (measured: `Resolved architecture: TransformersForCausalLM`).

2. **It hands the registry a `"module:class"` string, not a class.** vLLM stores it as a
   `_LazyRegisteredModel` and imports it later, in the process that builds the model.
   Importing the model here would touch CUDA before a fork and produce
   `Cannot re-initialize CUDA in forked subprocess`.

3. **The registered target is this package, not `model.py`** — resolved lazily by the
   `__getattr__` below, so (1) and (2) still hold. This matters for cache correctness:
   `_LazyRegisteredModel._get_modelinfo_module_hash` (vLLM `registry.py:912`) hashes the
   *whole package* when the target module is an `__init__.py`, but only that one file
   otherwise. Pointing at `model.py` — a static shim that never changes — would key
   vLLM's on-disk model-info cache to a file that is invariant under re-extraction, so a
   freshly extracted `gpt_neox.py` would be served from a stale cache entry.

No environment variable here may start with `VLLM_`: `vllm/envs.py::validate_environ`
flags every unknown `VLLM_*` name, warning by default and raising under
`vllm serve --fail-on-environ-validation`.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # import only for type checkers; never at runtime
    from .model import GPTNeoXForCausalLM

__all__ = ["ARCHITECTURE", "TESTED_VLLM", "GPTNeoXForCausalLM", "register"]

logger = logging.getLogger(__name__)

ARCHITECTURE = "GPTNeoXForCausalLM"
MODEL_TARGET = "vllm_gptneox_plugin:GPTNeoXForCausalLM"

# The newest vLLM this plugin's tests were green against. Only used to make the error in
# `model.py` actionable; the enforceable pin is `vllm>=…` in pyproject.toml.
TESTED_VLLM = "0.26.0 (568afb3a1, 2026-08-08)"

# Take over an architecture vLLM still ships in tree. Default is to stand down, so
# installing this can never silently change which code serves your model.
OVERRIDE_ENV = "GPTNEOX_PLUGIN_OVERRIDE"

_TRUE = frozenset({"1", "true", "yes", "on"})


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute, so `vllm_gptneox_plugin:GPTNeoXForCausalLM` resolves
    without importing torch when the package itself is imported."""
    if name == "GPTNeoXForCausalLM":
        from .model import GPTNeoXForCausalLM

        return GPTNeoXForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _override_requested() -> bool:
    """Anything not explicitly truthy means "stand down".

    Deliberately an allowlist. The obvious `value not in ("", "0", "false")` reads fine and
    is wrong: it makes `False`, `no`, `off` and a single space all mean *override*, which
    silently breaks this plugin's one safety promise for anyone who writes `=false`.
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
