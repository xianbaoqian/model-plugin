# SPDX-License-Identifier: Apache-2.0
"""Import shim: turn an upstream refactor into an error that says what to do.

`register()` hands vLLM the string `"vllm_gptneox_plugin.model:GPTNeoXForCausalLM"`, so
this module is imported lazily, deep inside engine startup. That is where a vLLM refactor
surfaces, and where the raw traceback is least useful:

    ImportError: cannot import name 'Attention' from 'vllm.attention'

Python has already done the hard part — it named the symbol and the module. What it cannot
know is that `vllm/attention/` was deleted upstream in #32064 and this copy of the model
predates that. Adding that sentence is the entire job of this file.

An earlier version of this plugin kept a hand-maintained table of the 21 symbols the model
imports and probed them one by one. That was a reimplementation of the `import` statement,
kept in sync with the real imports by a test — and it reported "all 21 symbols present"
during a run where the wrong wheel was installed and nothing could generate. The exception
object is a better oracle than a list that restates it.
"""

from __future__ import annotations

from . import TESTED_VLLM

__all__ = ["GPTNeoXForCausalLM"]


def _installed_vllm() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("vllm")
    except PackageNotFoundError:
        return "<not installed>"


try:
    from .gpt_neox import GPTNeoXForCausalLM
except ImportError as exc:
    raise ImportError(
        f"vllm-gptneox-plugin could not import its model against vLLM "
        f"{_installed_vllm()}.\n\n"
        f"  {type(exc).__name__}: {exc}\n\n"
        f"This is most likely an upstream refactor, not a broken install: the model file "
        f"is a verbatim copy of vLLM's own, and vLLM moves symbols between releases "
        f"without deprecating them. Last version whose tests were green here: "
        f"{TESTED_VLLM}. Either install that version, or re-extract the model against "
        f"the newer one:\n"
        f"    python tools/extract_from_vllm.py --vllm-ref <tag-or-sha>"
    ) from exc
