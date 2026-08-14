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

__all__ = ["ARCHITECTURE", "MODEL_TARGET", "TESTED_VLLM", "register"]

logger = logging.getLogger(__name__)

ARCHITECTURE = "GPTNeoXForCausalLM"
MODEL_TARGET = f"{__name__}.gpt_neox:{ARCHITECTURE}"

# The vLLM build this suite last went green against, real generation included.
#
# Not a constraint — `pyproject.toml` declares a floor (`vllm>=`) on purpose, because an
# `==` pin steals the version choice from the operator and is stale within a fortnight.
# This is the other half of that trade: the operator picks the version, and this records
# what was actually verified, so a bug report carries both numbers instead of one.
#
# Packaging metadata cannot hold it — PyPI has 93 `vllm` releases and 0 with `rc`, `dev`,
# or a local segment, so a plugin literally cannot say "I work with main" in a pin. A
# string in code can. `register()` logs it beside the running version, and `ci.yml` reads
# it, so this is the one place to bump when you re-vendor.
TESTED_VLLM = "0.26.0"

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
    import vllm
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
    # Both versions, always, on the one line an operator greps for. vLLM logs a plugin's
    # *name* but never its version or what it was built against, so without this a bug
    # report says "the plugin is broken" and the first round trip is spent asking which
    # vLLM. Emitting it unconditionally — rather than warning only on mismatch — keeps
    # this a single path with no threshold to tune and no false alarm to suppress.
    logger.info(
        "vllm-gptneox-plugin: registered %s -> %s (tested against vLLM %s, running %s)",
        ARCHITECTURE,
        MODEL_TARGET,
        TESTED_VLLM,
        vllm.__version__,
    )
