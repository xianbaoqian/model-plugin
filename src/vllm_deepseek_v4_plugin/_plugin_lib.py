# SPDX-License-Identifier: Apache-2.0
"""A torch operator namespace this plugin actually owns.

Not present upstream — added by the extraction, and the reason it is needed is the most
interesting result of this experiment.

In tree, the model calls `direct_register_custom_op(op_name="...")`, which defaults to
`vllm_lib = Library("vllm", "FRAGMENT")` (vllm/utils/torch_utils.py). That is correct for
code that ships *as* vLLM. A copy of that code living in a plugin registers the same
`vllm::<name>` operator a second time, and `torch.library` does not overwrite — it raises:

    Tried to register an operator (vllm::fused_inv_rope_fp8_quant_kernel(...)) with the
    same name and overload name multiple times.

So the plugin must own its namespace. `direct_register_custom_op` already supports this
via `target_lib`, and its docstring says so. The cost is that the extracted files are no
longer byte-identical to upstream, and the operator's qualified name changes from
`vllm::x` to `vllm_deepseek_v4_plugin::x` — which matters, because
`CompilationConfig._attention_ops` matches on the fully-qualified name.

The Library object must stay alive for the lifetime of the operators, hence module level.
"""

from torch.library import Library

PLUGIN_LIB = Library("vllm_deepseek_v4_plugin", "FRAGMENT")  # noqa: TID251
