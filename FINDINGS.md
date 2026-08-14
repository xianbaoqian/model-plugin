# Can `vllm/models/deepseek_v4/` be lifted out of tree?

An experiment, not a product. Run `VLLM_PLUGINS=deepseek_v4 python verify.py` to reproduce
(vLLM 0.26.0, CPU wheel, no GPU). Result: **yes structurally, with one hard blocker that
has a sanctioned fix — but DeepSeek-V4 is the wrong model to do it to.**

## What was lifted

`vllm/models/deepseek_v4/` from the installed v0.26.0 wheel: **39 files, 17,930 LOC** —
MLA with sparse attention, a MoE stack, a compressor, an FP8 quant config, custom Triton
and CuteDSL kernels, and per-vendor `nvidia/`, `amd/`, `xpu/` subtrees. Three registered
architectures: the model, its MTP head, and the DSpark draft model.

At v0.26.0 the directory is genuinely self-contained: **zero** imports from other
`vllm.models.*` packages. The only edit needed to relocate it is rewriting its own package
path — the same two-line-class of change the GPT-NeoX extraction needed.

## What transfers, verified

| | |
|---|---|
| All 3 architectures register and resolve from the plugin | ✅ incl. MTP head and DSpark draft |
| vLLM's model inspection (`_ModelInfo`) | ✅ `is_text_generation_model=True`, `supports_pp=True` |
| `deepseek_v4_fp8` quantization method | ✅ via `register_quantization_config` |
| Plugin-owned torch operator namespace | ✅ `torch.ops.vllm_deepseek_v4_plugin` |

Model inspection passing is the meaningful one: it is the gate vLLM's own
`tests/models/test_initialization.py` relies on, and it runs in vLLM's inspection
subprocess, so the plugin's classes satisfy the real interface, not a mock of it.

## The hard blocker: torch operator namespace collision

The first attempt died here, and this is the finding worth carrying to any other model
with kernels:

```
Tried to register an operator (vllm::fused_inv_rope_fp8_quant_kernel(...)) with the same
name and overload name multiple times.
```

In tree, the model calls `direct_register_custom_op(op_name="...")`, which defaults to
`vllm_lib = Library("vllm", "FRAGMENT")` (`vllm/utils/torch_utils.py`). Correct for code
that *is* vLLM. A copy of that code in a plugin registers the same `vllm::<name>` operator
a second time — and `torch.library` does not overwrite, it raises. So:

- a kernel-carrying plugin **cannot coexist** with the in-tree version it was copied from, and
- two plugins that pick the same op name **collide fatally**, not silently.

This is worse than the Python-level `op_registry_oot` collision, because torch raises
rather than clobbering — though "worse" here means "louder", which is the better failure.

**The fix is sanctioned and documented.** `direct_register_custom_op` takes
`target_lib`, and its docstring says to pass your own `Library`. Applied here as
`_plugin_lib.py` plus 6 line edits across 2 files: 2 registrations gain
`target_lib=PLUGIN_LIB`, 2 call sites move from `torch.ops.vllm.x` to
`torch.ops.vllm_deepseek_v4_plugin.x`. (Two other `torch.ops.vllm.mhc_pre` calls stay —
that op really is vLLM's.)

The cost is that the copy is **no longer byte-identical to upstream**, so the provenance
`--check` that makes the GPT-NeoX plugin trustworthy does not apply. A directory-shaped
extraction needs a patch-series model, not a verbatim-copy model.

## Second friction: the `__init__.py` cannot be the entry point

`vllm/models/<name>/__init__.py` is a platform dispatcher — it imports `current_platform`
and then the whole nvidia/amd/xpu model. `register()` runs in every process including
forked workers and must not do that. So a plugin mirroring this layout needs one extra
light module (`vllm_ds4_entry.py` here) that the entry point targets.

## How far it actually runs

Registration and inspection are static. The real question is whether the plugin's code
*executes*. Attempted with the real `deepseek-ai/DeepSeek-V4-Flash` `config.json` (43
layers, 4096 hidden, 256 experts, fp8) shrunk to 1 layer / 8 experts, `load_format="dummy"`,
`skip_tokenizer_init=True`, on CPU.

It got a long way in. First attempt, with the quant config stripped:

```
Resolved architecture: DeepseekV4ForCausalLM
Defaulting to tokenizer_mode='deepseek_v4' for DeepseekV4ForCausalLM
... worker started, gloo distributed init OK, load_model -> get_model -> loader.load_model
  vllm_deepseek_v4_plugin/nvidia/model.py:808  -> _select_dsv4_attn_cls(vllm_config)
  vllm_deepseek_v4_plugin/nvidia/flashmla.py:39
  vllm_deepseek_v4_plugin/attention.py:290     -> _resolve_dsv4_kv_cache_dtype
AssertionError: DeepseekV4 fp8_ds_mla layout only supports fp8 kv-cache, got auto
```

That is the **model's own assertion**, raised from inside the plugin package — engine
startup built the decoder layer, dispatched to the right attention class, and reached the
model's KV-dtype resolution. Nothing about the plugin boundary failed; I had simply
removed the fp8 config the model requires.

Giving it back (`kv_cache_dtype="fp8_ds_mla"`) advances one more frame to the real wall:

```
  vllm_deepseek_v4_plugin/nvidia/ops/o_proj.py:22 -> compute_fp8_einsum_recipe()
AssertionError: DeepseekV4 attention requires a CUDA device
```

**The boundary held; the hardware ran out.** Every frame in both tracebacks is either
vLLM's engine or the plugin's own code, in the expected order. There is no GPU on this
machine, so this is where a CPU-only verification necessarily stops — confirming the code
paths but not the numerics. Generation would need a real multi-GPU node and the full
checkpoint (vLLM's own registry marks it `is_available_online=False`).

## On real hardware: 4× GB300 (2026-08-08)

Reserved a tray via `warden` (job 5882 → `pod4-gb300-4-tray08-f3`): 4× NVIDIA GB300,
**sm_103**, 278 GiB/GPU, CUDA 13.3, aarch64. Installed the documented user path — the PyPI
`vllm==0.26.0` aarch64 CUDA wheel — plus both plugins, and released the node afterwards.

**The CPU wall is gone.** Construction now gets past `compute_fp8_einsum_recipe()` and all
the way **into the forward pass**:

```
Resolved architecture: DeepseekV4ForCausalLM
  vllm_deepseek_v4_plugin/nvidia/model.py:1457  forward
  vllm_deepseek_v4_plugin/nvidia/model.py:1106  forward
  vllm_deepseek_v4_plugin/nvidia/model.py:882   forward
AssertionError
```

Line 882 is `assert self.hc_attn_fn_broadcast is not None`. That attribute is populated by
`DeepseekV4Model.finalize_mhc_broadcast_weights()`, which is called **from
`load_weights()`** (`nvidia/model.py:1544`) — and `load_format="dummy"` skips `load_weights`
entirely. So this is a dummy-weight-loader artifact, not a plugin-boundary failure.

**Proved by control.** The same command with `VLLM_PLUGINS=""` — no plugins, vLLM's own
in-tree `DeepseekV4ForCausalLM` — fails **identically**: same three frames, lines
1457 → 1106 → 882, same bare `AssertionError`. Only the path differs
(`site-packages/vllm/models/deepseek_v4/` instead of the plugin's copy).

That is the strongest result available without the real 43-layer checkpoint: **the
extracted plugin is behaviourally indistinguishable from in-tree, down to failing on the
same line of the same file for the same reason.** Real generation needs the actual weights
(hundreds of GB; vLLM's own registry marks the repo `is_available_online=False`), which is
not a plugin question.

`verify.py` is green on GPU too — all three architectures register, resolve, and pass
vLLM's model inspection; the quant method and the plugin's torch namespace both come from
the plugin.

### Operational notes from the run

- **The PyPI aarch64 CUDA wheel ships `_C_stable_libtorch.abi3.so`, not `_C.abi3.so`.**
  `import vllm._C` fails on it and that is normal — the CPU wheel is the one with `_C`.
  Don't assert on `vllm._C` in a portable check.
- **`ninja` is not preinstalled** and vLLM's JIT path needs it on `PATH`
  (`FileNotFoundError: 'ninja'` from inside EngineCore).
- **Keep `TMPDIR` short.** vLLM's ZMQ IPC socket path must fit `sockaddr_un.sun_path`
  (107 chars); a long per-run scratch dir yields
  `ZMQError: ipc path … is longer than 107 characters`. `/tmp/tz` works.
- **A freshly reserved "clean" node had another user's process on GPU 0**, outside SLURM —
  exactly the hazard the cluster runbook warns about. It surfaced as
  `AssertionError: Error in memory profiling. Initial free memory 191.57 GiB, current free
  memory 273.96 GiB`. Swapped trays rather than touching their job.

## What does NOT transfer — needs vLLM

- **MTP and DSpark routing.** `config/speculative.py::hf_config_override` hard-codes
  `if hf_config.model_type == "deepseek_v4"` and rewrites `architectures` to
  `["DeepSeekV4MTPModel"]`; a second branch sets `["DSparkDraftModel"]`. The plugin
  *provides* those classes, so it works today — **only because vLLM keeps the branch**.
  Delete the branch on eviction and MTP dies, unfixable from outside: it is an `if/elif`
  chain inside a staticmethod, 18 `model_type ==` literals long.
  The code comment also confirms the worst case: *"DSpark reuses the full DeepSeek-V4
  config and its weights ship in the target checkpoint."*
- **KV-cache sizing.** `v1/kv_cache_interface.py` special-cases
  `model_version == "deepseek_v4"` for the 448B+128B+8B FP8 MLA layout, inside vLLM's own
  spec classes.
- **Tokenizer, renderer, and engine parser registries** each carry a `deepseek_v4` entry
  outside the model directory.
- `MODELS_CONFIG_MAP` and the arch config convertor are plain dicts a plugin can poke at
  runtime, but that is unsanctioned and nothing stops upstream renaming them.

Two smaller notes: `register_quantization_config` **silently overrode** the in-tree
`deepseek_v4_fp8` rather than refusing — same overwrite-without-warning shape as
`ModelRegistry.register_model`. And `vllm::deepseek_v4_attention` is listed in
`CompilationConfig._attention_ops` but the operator does not exist at runtime and nothing
in the tree defines it — a dangling entry, unrelated to this extraction.

## Why DeepSeek-V4 is the wrong candidate anyway

The mechanics work. The economics do not:

- **21 of 39 files changed in the 12 days between v0.26.0 and main — 1,280 lines.**
  Compare GPT-NeoX, whose model file was byte-identical across the same window. This model
  is under active daily development; a plugin would be stale on arrival.
- **It is becoming a shared dependency.** `vllm/models/kimi_k3/nvidia/model.py` imports
  `DeepseekV4MegaMoEExperts` and `prepare_megamoe_inputs` from it. The new tier is growing
  the same cross-model coupling the flat tier has.
- **vLLM is hoisting shared ops out of it.** `fused_qk_rmsnorm.py` lived in
  `deepseek_v4/common/ops/` at v0.26.0 and moved to `vllm/models/common/ops/` by main — so
  main's copy is *less* self-contained than v0.26.0's, and an extraction from main needs a
  package that v0.26.0 does not have.
- **63 distinct vLLM modules imported**, versus 11 for GPT-NeoX.

## What this changes about the "mirror `vllm/models/<name>/`" advice

The advice holds, with two amendments:

1. **The shape is right and the boundary is real** — a frontier model directory does lift
   out, register, resolve, and pass vLLM's own inspection, kernels and all. That is a
   stronger result than I expected.
2. **But the shape alone is not sufficient.** A directory-shaped plugin needs an owned
   torch namespace and a separate light entry module, and it gives up verbatim provenance.
   And the directories vLLM is investing in are the ones changing fastest and starting to
   depend on each other — so the right candidates are still models that have *stopped
   moving*, whatever tier they live in.
