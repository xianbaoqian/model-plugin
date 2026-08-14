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

## Real generation, and parity with in-tree

Full run with the **actual 149 GB checkpoint**, TP4 on 4× GB300, `kv_cache_dtype=fp8_ds_mla`,
greedy, `max_model_len=4096`. Each leg is the same script; only the vLLM and `VLLM_PLUGINS`
differ.

| leg | served_by | KV blocks | tok/s |
|---|---|---|---|
| A-intree *(cold JIT)* | `vllm.models.deepseek_v4` | 218806 | 18.7 |
| A2 | `vllm.models.deepseek_v4` | 218806 | 19.8 |
| A3 | `vllm.models.deepseek_v4` | 218806 | 19.8 |
| **B (plugin)** | **`vllm_deepseek_v4_plugin`** | **218806** | **19.5** |

Token-id comparison across all four legs:

```
A2 vs A3 : identical 3/3 prompts        A-intree vs A2 : differs p1@tok46
A2 vs B  : identical 3/3 prompts        A-intree vs A3 : differs p1@tok46
A3 vs B  : identical 3/3 prompts        A-intree vs B  : differs p1@tok46
```

**The plugin is token-identical to in-tree.** The outlier is the *first* run, which
disagrees with every later run including other in-tree runs — vLLM's own cold-JIT
nondeterminism, not a plugin effect. Running the control twice is what makes that
attributable; with a single control leg the diff would have been unexplained.

KV block count is identical across all four, which matters because that is the axis a
plugin-owned KV-cache spec silently corrupts. Throughput is within 1.5%.

Sample output (identical in both legs):

```
"The capital of France is Paris."
"def fibonacci(n): if n <= 0: return 0 / elif n == 1: return 1 / else: fibonacci(n-1) + fibonacci(n-2)"
"The sky is blue because of Rayleigh scattering, where shorter blue wavelengths ..."
```

### What it took: five incompletenesses in the eviction, none in the plugin

Every red run was vLLM-side or harness-side:

1. registry entries (by design)
2. `quantization/__init__.py` imported the deleted module **unconditionally**, breaking
   *every* quantization method — fixed in `e7e19aa359`
3. missing `kv_cache_dtype="fp8_ds_mla"` — harness error
4. `AttentionBackendEnum` members whose values point into the evicted directory — turned
   out **not** to matter here, because DSv4 selects its backend model-driven via
   `Attention(attn_backend=...)`, so the enum is never consulted. A `register_backend`
   rebind was written, measured to be inert, and deleted rather than shipped.
5. `kimi_k3_triton_warmup` imported Kimi-K3 — which hard-imports DeepSeek-V4 — for
   **every** model, so the warmup killed workers serving something else entirely. Fixed in
   `946ef37680`. This was the actual blocker.

Three of those share one root cause worth naming: **an unconditional import inside a
function that is otherwise lazily gated** (`quantization/__init__.py`,
`kimi_k3_triton_warmup.py`, `sparse_mla_triton_warmup.py`). That is what makes a model
directory look evictable when it is not, and all three surface **in the workers**, after the
front end has reported healthy architecture and quantization resolution. A front-end-only
test passes every time.

### Still not proven

Long context (tested at 4096, model supports 1M), concurrency and TTFT/TPOT under load,
gsm8k or any task eval, TP≠4, and the MTP/DSpark draft paths. See
[PLUGIN-WORKFLOW.md](../../blob/master/PLUGIN-WORKFLOW.md) §5 for the matrix these belong in.

## Provenance and licence

`src/vllm_deepseek_v4_plugin/` is extracted from [vLLM](https://github.com/vllm-project/vllm)
at `827a2af806` and remains Apache-2.0; every file keeps its original SPDX headers. The only
modification is the package-path rewrite described above.

## History

The `master` branch holds [`vllm-gptneox-plugin`](../../tree/master), the flat-file case.
[`FINDINGS.md`](FINDINGS.md) is the earlier v0.26.0 experiment, kept as the record of how
this got here — including the collision that turned out to be an artifact, and the
economics argument (21 of 39 files changed in 12 days) that still stands.
