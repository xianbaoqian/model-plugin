# vllm-deepseek-v4-plugin — an experiment, not a product

**Question:** can `vllm/models/deepseek_v4/` — a *frontier* model directory, 39 files and
17,930 LOC of MLA with sparse attention, a MoE stack, a compressor, an FP8 quant config,
custom Triton and CuteDSL kernels, and per-vendor `nvidia/`/`amd/`/`xpu/` subtrees — be
lifted out of tree and served through vLLM's `vllm.general_plugins` entry point?

**Answer: structurally yes, and it is still the wrong model to do it to.** Full write-up
with the evidence in [`FINDINGS.md`](FINDINGS.md).

This branch is deliberately separate from `master`, which holds
[`vllm-gptneox-plugin`](https://github.com/xianbaoqian/model-plugin/tree/master) — the
*flat*-architecture case (one file, 318 lines, output byte-identical to in-tree). The two
are the opposite ends of the same question: the smallest extractable model and one of the
largest.

## What was established

| | |
|---|---|
| All 3 architectures register and resolve from the plugin | ✅ incl. the MTP head and the DSpark draft model |
| vLLM's own model inspection (`_ModelInfo`) | ✅ the gate `tests/models/test_initialization.py` relies on |
| `deepseek_v4_fp8` quantization, via `register_quantization_config` | ✅ |
| Plugin-owned torch operator namespace | ✅ `torch.ops.vllm_deepseek_v4_plugin` |
| On 4× GB300 (sm_103, CUDA 13.3, aarch64) | reaches the forward pass and fails **identically** to vLLM's in-tree copy — same three frames, same line, same reason |

That last row is the strongest result available without the real checkpoint: the extracted
plugin is behaviourally indistinguishable from in-tree, down to failing on the same line of
the same file. (Both fail on a `load_format="dummy"` artifact, not a plugin-boundary
problem — see FINDINGS.md.)

## The blocker worth carrying to any kernel-bearing plugin

A verbatim copy of in-tree kernel code re-registers the same `vllm::<name>` torch operator,
and `torch.library` **raises** rather than overwriting:

```
Tried to register an operator (vllm::fused_inv_rope_fp8_quant_kernel(...)) with the same
name and overload name multiple times.
```

The fix is sanctioned — `direct_register_custom_op(target_lib=...)` — and costs
`_plugin_lib.py` plus 6 line edits across 2 files. The price is that the copy is no longer
byte-identical to upstream, so the provenance check that makes the GPT-NeoX plugin
trustworthy does not apply here. A directory-shaped extraction needs a patch-series model,
not a verbatim-copy model.

## Why DeepSeek-V4 is the wrong candidate

The mechanics work; the economics do not.

- **21 of its 39 files changed in the 12 days** between v0.26.0 and main — 1,280 lines. A
  plugin would be stale on arrival. GPT-NeoX's model file was byte-identical over the same
  window.
- **It is becoming a shared dependency** — `vllm/models/kimi_k3/` imports
  `DeepseekV4MegaMoEExperts` from it.
- **vLLM is hoisting shared ops out of it**, so main's copy is *less* self-contained than
  v0.26.0's.
- **63 distinct vLLM modules imported**, versus 11 for GPT-NeoX.

## What genuinely does not transfer

MTP and DSpark routing (`config/speculative.py::hf_config_override` hard-codes
`model_type == "deepseek_v4"` inside a static `if/elif`), KV-cache sizing
(`v1/kv_cache_interface.py` special-cases the FP8 MLA layout), and tokenizer / renderer /
engine-parser registry entries that live outside the model directory. The plugin *provides*
the MTP classes, so it works today — but only because vLLM keeps the branch.

## Issues found

Everything below was measured or executed against vLLM 0.26.0 (`torch 2.11.0+cpu`,
`transformers 5.14.1`) on 2026-08-14. **None of it is fixed** — this branch is the record
of the experiment, not a maintained package.

### In this code

1. **`register()` eagerly imports the entire model.** The entry module itself is genuinely
   light — importing `vllm_ds4_entry` costs 8.5 ms and loads *zero* plugin modules, which
   is the design its docstring argues for. But `register()` then calls
   `_register_quantization()`, which does
   `from vllm_deepseek_v4_plugin.quant_config import DeepseekV4FP8Config` — and that
   executes the package `__init__.py` platform dispatcher, pulling in the whole model.
   Measured marginal cost with torch and vLLM already loaded: **577 ms and 25 plugin
   modules (763 modules total), in every process that loads plugins, forked workers
   included.** It defeats the lazy `"module:class"` registration the same file advocates.

2. **The dead `except ValueError` around the quant registration.** The comment claims
   *"In-tree vLLM already owns this name; the decorator refuses to overwrite."* It does
   not. Executed:
   ```
   in-tree deepseek_v4_fp8 -> vllm.models.deepseek_v4.quant_config.DeepseekV4FP8Config
   after plugin register   -> vllm_deepseek_v4_plugin.quant_config.DeepseekV4FP8Config
   OVERRIDDEN
   ```
   `register_quantization_config` silently replaces the in-tree method — same
   overwrite-without-warning shape as `ModelRegistry.register_model`. The handler is dead
   code and the comment is wrong.

3. **Architectures are registered against the *package*, not the model file.**
   `vllm_deepseek_v4_plugin:DeepseekV4ForCausalLM` resolves to `__init__.py`, and vLLM's
   `_ModelInfo` disk cache hashes the whole package in that case (`rglob("*.py")`,
   `registry.py::_get_modelinfo_module_hash`) rather than a single file. Correct, but it
   is the opposite of what the `master` branch deliberately does.

4. **No tests and no CI.** `verify.py` is a reproduction script, not a suite. Nothing here
   would notice an upstream refactor.

5. **No provenance check is possible.** The `target_lib` edits mean the copy is not
   byte-identical to upstream, so the `--check` that makes the GPT-NeoX plugin trustworthy
   does not apply.

6. **`vllm==0.26.0` is pinned exactly**, which takes the version choice away from the
   operator. Justified here by the churn (21 of 39 files in 12 days) and still a real cost.

### In vLLM, surfaced by this experiment

1. **`direct_register_custom_op` defaults to the `vllm` torch Library**, so a verbatim copy
   of kernel-bearing model code collides fatally with the in-tree original. Sanctioned fix
   exists (`target_lib=`), at the cost of byte-identity.
2. **MTP / DSpark routing is unreachable from outside.**
   `config/speculative.py::hf_config_override` hard-codes `model_type == "deepseek_v4"`
   inside a static `if/elif` and rewrites `architectures`. The plugin provides those
   classes, so it works today *only because vLLM keeps the branch*.
3. **KV-cache sizing special-cases the model by name** in `v1/kv_cache_interface.py`.
4. **`vllm::deepseek_v4_attention` is listed in `CompilationConfig._attention_ops`, but no
   such operator exists at runtime** and nothing in the tree defines it — a dangling entry,
   unrelated to this extraction.
5. **`vllm/models/<name>/__init__.py` cannot be a plugin entry point**, because it is a
   platform dispatcher that imports `current_platform` and the whole model. Any
   directory-shaped plugin needs one extra light module.
6. **The `_ModelInfo` disk cache key contains no vLLM version** — not in the directory, the
   filename, or the hash — while `compilation/decorators.py` *does* hash
   `vllm.__version__`. A plugin file that does not change across a vLLM upgrade therefore
   reuses capability flags computed against the previous vLLM. In-tree models cannot hit
   this, since their bytes ship with vLLM.

## Reproduce

```bash
VLLM_PLUGINS=deepseek_v4 python verify.py
```

Requires `vllm==0.26.0` (pinned exactly in `pyproject.toml`, not as a range — with 21 of 39
files changing in 12 days, a range would be a lie). Real generation needs the actual
multi-GPU checkpoint; vLLM's own registry marks the repo `is_available_online=False`.

## Provenance and licence

The contents of `src/vllm_deepseek_v4_plugin/` are extracted from
[vLLM](https://github.com/vllm-project/vllm) v0.26.0 and remain under Apache-2.0; every
file keeps its original SPDX headers. Modifications are limited to package-path rewrites
and the `target_lib` change described above.
