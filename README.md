# vllm-deepseek-v4-plugin — DeepSeek-V4 served entirely from out of tree

**Verified working on 4× GB300 (sm_103, aarch64, CUDA 13.3) on 2026-08-14**, against a vLLM
that ships none of this model.

```
vLLM branch:  xianbaoqian/vllm @ evict-deepseek-v4 (e7e19aa359)
              vllm/models/deepseek_v4/ deleted — 40 files, 18,838 lines

CONTROL — plugin disabled (VLLM_PLUGINS=""):
  DeepseekV4ForCausalLM in registry = False

PLUGIN ENABLED:
  DeepseekV4ForCausalLM      from=vllm_deepseek_v4_plugin
  DSparkDraftModel           from=vllm_deepseek_v4_plugin
  DeepSeekV4MTPModel         from=vllm_deepseek_v4_plugin

  torch ops:  vllm::fused_inv_rope_fp8_quant_kernel      <- one namespace, no duplicate

  arch                = DeepseekV4ForCausalLM
  is_text_generation  = True
  supports_pp         = True
  quantization        = deepseek_v4_fp8
  SERVED BY           = vllm_deepseek_v4_plugin.nvidia.model.DeepseekV4ForCausalLM
```

The control is the point: with the plugin switched off the architecture does not resolve at
all, so nothing here is being quietly served by a leftover in-tree copy.

## In sync by construction

The package is `vllm/models/deepseek_v4/` taken from **`827a2af806`** — the exact parent of
the eviction commit, i.e. the same tree the vLLM under test was built from. It cannot drift
from its host, because it *is* its host's code.

**39 files, 18,835 lines, one edit:** the package path, `vllm.models.deepseek_v4` →
`vllm_deepseek_v4_plugin`, in 19 files. Zero remaining references to the old path. Plus one
small entry module (`vllm_ds4_entry.py`) and a `pyproject.toml`.

Reproduce it exactly:

```bash
git -C <vllm> archive 827a2af806 vllm/models/deepseek_v4 | tar -x -C src
mv src/vllm/models/deepseek_v4 src/vllm_deepseek_v4_plugin && rm -rf src/vllm
grep -rl 'vllm\.models\.deepseek_v4' src --include='*.py' \
  | xargs sed -i 's/vllm\.models\.deepseek_v4/vllm_deepseek_v4_plugin/g'
```

`sha256` of all `src/**/*.py` concatenated in sorted order:
`4c87d54feb8d385646effb42d69f403708a22ce48e6ce890cfad1394bed9d437` — identical to the tree
that produced the result above.

## The torch-operator collision was an artifact, not a property

Earlier work (see [`FINDINGS.md`](FINDINGS.md)) hit this and treated it as the headline
result:

```
Tried to register an operator (vllm::fused_inv_rope_fp8_quant_kernel(...)) with the same
name and overload name multiple times.
```

and fixed it with `direct_register_custom_op(target_lib=PLUGIN_LIB)`, giving up
byte-identity with upstream.

**That was only ever necessary because the in-tree copy was still present.** This version
keeps upstream's registration **verbatim — zero `target_lib`** — and there is no collision,
because with the model evicted nothing else defines `vllm::<op>`. The plugin registers into
vLLM's own namespace, once, exactly as the in-tree code did.

That matters beyond tidiness: `CompilationConfig._attention_ops` matches on the
*fully-qualified* operator name, so an owned namespace (`vllm_deepseek_v4_plugin::x`) can
never match an entry written as `vllm::x` and silently opts out of piecewise-compilation
splitting. Keeping the upstream namespace keeps that working.

The general rule for a plugin author: **vendor only what is model-private, reuse everything
shared.** Both ops here (`fused_inv_rope_fp8_quant_kernel`,
`deepseek_v4_mega_moe_experts`) exist only under `vllm/models/deepseek_v4/`, so they are
genuinely the plugin's to own once the model is evicted.

## Two things that had to change on the vLLM side

Both are in `xianbaoqian/vllm @ evict-deepseek-v4`, and both are real eviction work rather
than plugin work:

1. **`quantization/__init__.py` still imported the deleted module.**
   `get_quantization_config()` had `from vllm.models.deepseek_v4 import DeepseekV4FP8Config`
   **unconditionally** inside its lazy-import block, so after eviction *every* call crashed
   — for `fp8`, `awq`, `gptq`, everything, not just `deepseek_v4_fp8`. Commit `e7e19aa359`
   removes the import, the `method_to_config` entry, and the name from the
   `QuantizationMethods` literal. A plugin then supplies the method cleanly:
   `register_quantization_config` re-appends the name to `QUANTIZATION_METHODS` and
   `method_to_config.update(_CUSTOMIZED_METHOD_TO_QUANT_CONFIG)` lets it win.

2. **Kimi-K3 hard-depends on this model's internals.**
   `vllm/models/kimi_k3/nvidia/model.py:94-95` imports `DeepseekV4MegaMoEExperts` and
   `prepare_megamoe_inputs` at module level, so DeepSeek-V4 is **no longer independently
   evictable**. Left broken on the eviction branch deliberately — it is the finding. Every
   other outside reference (three sparse-MLA backend entries, `sparse_swa.py`,
   `llm_base_proposer.py`, the triton warmup) is function-local and survives deletion.

## Packaging: do not pin exactly

`dependencies = ["vllm"]`, a floor. The previous `vllm==0.26.0` caused `uv pip install -e .`
to **uninstall the locally-built evicted vLLM and restore stock vLLM from PyPI**, silently
re-introducing the in-tree model and invalidating the experiment. Install against a local
vLLM build with:

```bash
uv pip install -e . --no-deps
```

## What is and is not proven

**Proven on hardware:** plugin discovery, registration of all three architectures,
resolution to the plugin's class rather than a Transformers fallback, vLLM's own
`_ModelInfo` inspection, `tokenizer_mode` auto-selection, and the `deepseek_v4_fp8`
quantization method — with vLLM shipping none of the model.

**Not proven:** weight loading and generation. That needs the real DeepSeek-V4 checkpoint,
which vLLM's own registry marks `is_available_online=False`. The nearest reachable step is
constructing the model with `load_format="dummy"` on a shrunk config.

## Provenance and licence

`src/vllm_deepseek_v4_plugin/` is extracted from [vLLM](https://github.com/vllm-project/vllm)
at `827a2af806` and remains Apache-2.0; every file keeps its original SPDX headers. The only
modification is the package-path rewrite described above.

## History

The `master` branch holds [`vllm-gptneox-plugin`](../../tree/master), the flat-file case.
[`FINDINGS.md`](FINDINGS.md) is the earlier v0.26.0 experiment, kept as the record of how
this got here — including the collision that turned out to be an artifact, and the
economics argument (21 of 39 files changed in 12 days) that still stands.
