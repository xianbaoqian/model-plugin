# SPDX-License-Identifier: Apache-2.0
"""The expensive test: does the plugin actually produce tokens?

Marked `weights` because it downloads `EleutherAI/pythia-70m` (~166 MB, the same
checkpoint vLLM's own `tests/models/registry.py` names for this architecture) and runs
a real engine. It needs no GPU — vLLM publishes CPU wheels for x86_64 and aarch64, so
this leg runs on ordinary CI runners:

    pip install 'vllm==0.26.0+cpu' --extra-index-url https://wheels.vllm.ai/0.26.0/cpu \\
        --index-strategy first-index --torch-backend cpu

Skip it with `-m 'not weights'`.

Runtime deps beyond the wheel, on a bare Debian/Ubuntu runner:
    apt-get install -y libnuma1 g++
`libnuma1` is dlopened by `vllm._C`; `g++` is needed by the torch inductor CPU backend
even under `enforce_eager=True`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.weights

PROMPT = "The capital of France is"
MODEL = "EleutherAI/pythia-70m"


def _generate(env_extra: dict[str, str]) -> str:
    """Run one generation in a subprocess and return the completion text.

    Subprocess, not in-process: vLLM spawns an engine-core process and a worker, and
    building two engines inside one pytest session on CPU is a good way to get a hang
    that looks like a plugin bug.
    """
    script = textwrap.dedent(
        f"""
        import json
        from vllm import LLM, SamplingParams

        llm = LLM(
            model={MODEL!r},
            max_model_len=256,
            enforce_eager=True,
            dtype="float32",
        )
        out = llm.generate([{PROMPT!r}], SamplingParams(temperature=0.0, max_tokens=12))
        print("@@RESULT@@" + json.dumps({{"text": out[0].outputs[0].text}}))
        """
    )
    env = {
        **os.environ,
        "VLLM_CPU_KVCACHE_SPACE": "2",
        "VLLM_LOGGING_LEVEL": "ERROR",
        **env_extra,
    }
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=1800
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"generation failed ({proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr ---\n{proc.stderr[-4000:]}"
        )
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@RESULT@@")]
    assert marker, f"no result marker in output:\n{proc.stdout[-4000:]}"
    return json.loads(marker[-1].removeprefix("@@RESULT@@"))["text"]


def test_plugin_generates_text():
    """End to end through the plugin's copy of the model."""
    text = _generate({"GPTNEOX_PLUGIN_OVERRIDE": "1"})
    assert text.strip(), f"empty completion: {text!r}"
    # pythia-70m is small and loops, but it must produce real words, not garbage.
    assert len(text.split()) >= 3, f"suspiciously short completion: {text!r}"


def test_plugin_output_matches_in_tree_implementation():
    """The extracted copy must be numerically indistinguishable from vLLM's own.

    This is the test that makes extraction trustworthy rather than hopeful, and it only
    works while vLLM still ships the architecture. Once upstream drops it there is
    nothing left to compare against — which is the argument for extracting *before*
    removal, not after.
    """
    from vllm import ModelRegistry

    if "GPTNeoXForCausalLM" not in ModelRegistry.get_supported_archs():
        pytest.skip("vLLM no longer ships this architecture in tree; nothing to compare")

    plugin_text = _generate({"GPTNEOX_PLUGIN_OVERRIDE": "1"})
    in_tree_text = _generate({"VLLM_PLUGINS": ""})  # empty allowlist => load no plugins

    assert plugin_text == in_tree_text, (
        "extracted model diverged from the in-tree implementation\n"
        f"  plugin  : {plugin_text!r}\n"
        f"  in-tree : {in_tree_text!r}"
    )
