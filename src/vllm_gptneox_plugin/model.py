# SPDX-License-Identifier: Apache-2.0
"""Import shim that turns an upstream refactor into a legible error.

`register()` hands vLLM the string `"vllm_gptneox_plugin.model:GPTNeoXForCausalLM"`,
so this module is imported lazily, deep inside engine startup, in the process that
builds the model. That is exactly where a vLLM refactor surfaces — and where the raw
traceback is least useful:

    ImportError: cannot import name 'Attention' from 'vllm.attention'

which tells the user nothing about *why*, and looks like their installation is broken.
It is not: `vllm/attention/` was deleted upstream in #32064 and the symbol moved to
`vllm.model_executor.layers.attention`. Catching that here and re-raising with the
probe result names the actual cause and the two ways out.
"""

from __future__ import annotations

from ._compat import force_enabled, probe_api_surface, render_report

__all__ = ["GPTNeoXForCausalLM"]

try:
    from .gpt_neox import GPTNeoXForCausalLM
except Exception as exc:
    report = probe_api_surface()
    if report.api_ok and not force_enabled():
        # Every symbol resolves, so this is not version drift. Do not editorialise
        # over a real bug — let the original traceback through untouched.
        raise
    diagnosis = render_report(report)
    if force_enabled():
        import logging

        logging.getLogger(__name__).error(
            "vllm-gptneox-plugin failed to import but GPTNEOX_PLUGIN_FORCE is "
            "set; re-raising anyway because there is no working model to fall back "
            "on.\n%s",
            diagnosis,
        )
    raise ImportError(
        f"vllm-gptneox-plugin could not load its model against the installed vLLM.\n\n"
        f"{diagnosis}\n\noriginal error: {type(exc).__name__}: {exc}"
    ) from exc
