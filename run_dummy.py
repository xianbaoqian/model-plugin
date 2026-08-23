# SPDX-License-Identifier: Apache-2.0
"""Smoke-test the Spark3 plugin without a checkpoint or tokenizer.

The generated token IDs are intentionally meaningless: ``load_format="dummy"``
initializes synthetic weights. A successful run demonstrates plugin discovery,
model inspection and construction, and one prefill/decode cycle.
"""

from pathlib import Path

from vllm import LLM, ModelRegistry, SamplingParams
from vllm.inputs import TokensPrompt

MODEL_DIR = Path(__file__).resolve().parent / "spark3_dummy_model"


def main() -> None:
    llm = LLM(
        model=str(MODEL_DIR),
        model_impl="vllm",
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=64,
        enforce_eager=True,
        max_num_seqs=1,
        gpu_memory_utilization=0.2,
    )

    prompt = TokensPrompt(prompt_token_ids=[1, 17, 42, 9])
    params = SamplingParams(temperature=0, max_tokens=2, seed=0)
    output = llm.generate(prompt, params, use_tqdm=False)[0]

    token_ids = list(output.outputs[0].token_ids)
    if not token_ids:
        raise RuntimeError("Spark3 dummy run produced no decode tokens")
    registered = ModelRegistry.models.get("Spark3ForCausalLM")
    if getattr(registered, "module_name", None) != "vllm_spark3.model":
        raise RuntimeError("Spark3ForCausalLM is not owned by the installed plugin")

    print("prompt token IDs:", output.prompt_token_ids)
    print("output token IDs:", token_ids)
    print("SPARK3_DUMMY_OK")


if __name__ == "__main__":
    main()
