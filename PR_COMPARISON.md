# Spark3 PR #53373 compared with this plugin

This document compares the out-of-tree plugin with
[vLLM PR #53373](https://github.com/vllm-project/vllm/pull/53373) at its only
commit,
[`81efe7883f30582696b69f9b9ea93c4819a8c608`](https://github.com/vllm-project/vllm/commit/81efe7883f30582696b69f9b9ea93c4819a8c608).
That PR changes eight files, adds 786 lines, and adds no tests.

## Coverage verdict

Every executable Spark3 code category added by the PR has a plugin counterpart:

- Spark3 configuration and config discovery;
- native decoder model registration and implementation;
- sliding/full attention, per-type RoPE, headwise gating, and GeGLU;
- weight loading and packed projection metadata;
- tensor/pipeline-parallel and quantization plumbing;
- Spark3 tool-parser implementation and parser registration; and
- user-facing model documentation.

For conforming configs and well-formed tool calls, the intended Spark3 behavior
is preserved. The plugin is not byte-for-byte identical: it relocates all
integration into a separately installed package, updates APIs for vLLM
0.26–0.27, fixes correctness issues, and rejects malformed inputs more safely.

This is implementation coverage, not proof of every claim in the PR body. Real
Spark3 checkpoint loading, reference logits, one-million-token execution,
published throughput, and model-quality claims remain outside the verified
boundary.

## File-by-file mapping

| Original PR change | Plugin counterpart | Result |
| --- | --- | --- |
| `vllm/transformers_utils/configs/spark3.py` | `src/vllm_spark3/config.py` | All Spark3 defaults, layer schedule, and RoPE modes preserved; validation and serialization fixes added |
| `vllm/transformers_utils/config.py` | `src/vllm_spark3/registration.py` | `model_type="spark3"` registered through `AutoConfig` |
| `vllm/transformers_utils/configs/__init__.py` | plugin package import | No vLLM export is needed because the plugin owns the config |
| `vllm/model_executor/models/spark3.py` | `src/vllm_spark3/model.py` | Native decoder, attention, MLP, logits, parallel construction, quant plumbing, and loading represented |
| `vllm/model_executor/models/registry.py` | `src/vllm_spark3/registration.py` | The same `Spark3ForCausalLM` architecture is registered lazily |
| `vllm/tool_parsers/spark3_tool_parser.py` | `src/vllm_spark3/tool_parser.py` | Spark XML protocol, schema typing, extraction, and atomic streaming preserved and hardened |
| `vllm/tool_parsers/__init__.py` | `src/vllm_spark3/registration.py` | PR-compatible `spark` parser name plus a `spark3` alias |
| `docs/models/supported_models.md` | `README.md`, `USAGE.md`, `DESIGN.md`, and `VERIFICATION.md` | Documentation moves with the plugin; the vLLM documentation tree stays unchanged |

The in-tree import/export lines are not copied literally because the general
plugin entry point supplies their behavior without modifying vLLM.

## Configuration comparison

The defaults are equivalent:

| Field | Original PR | Plugin |
| --- | ---: | ---: |
| hidden size | 2048 | 2048 |
| intermediate size | 6656 | 6656 |
| layers | 28 | 28 |
| query heads | 8 | 8 |
| KV heads | 2 | 2 |
| head size | 256 | 256 |
| headwise attention gate | enabled | enabled |
| sliding window | 512 | 512 |
| vocabulary | 131072 | 131072 |
| RMSNorm epsilon | 1e-6 | 1e-6 |
| default maximum positions | 8192 | 8192 |
| tied embeddings | disabled | disabled |

Both implementations default to three sliding-attention layers followed by one
full-attention layer. Sliding attention uses theta 10,000 with full rotary
width; full attention uses theta 5,000,000 with one-quarter rotary width.

The plugin additionally validates positive dimensions, layer-count equality,
supported layer types, Q/KV-head relationships, available RoPE entries, and an
even integral rotary width. It also preserves the nested per-attention RoPE
dictionary through Transformers 5 serialization. The PR truncates an overlong
layer list and otherwise defers many invalid-config failures until model
construction.

## Model behavior comparison

For a valid Spark3 config, both implementations perform the same core math:

1. normalize the residual stream;
2. compute fused Q/K/V and split it in Q, K, V row order;
3. apply the layer-selected NeoX RoPE to Q and K;
4. run sliding or full attention with scale `head_dim**-0.5`;
5. compute the headwise gate from the same normalized input in float32;
6. multiply each attention head by `sigmoid(gate)` and project the result;
7. apply the second fused residual/RMSNorm step; and
8. run exact GeGLU, `GELU(gate) * up`, followed by the down projection.

Both use stock vLLM parallel linear, embedding, attention, normalization, RoPE,
and sampling components. The gate projection remains unquantized, matching the
PR, while the other supported projections receive vLLM's quantization config.

## Correctness and compatibility changes

| Original PR behavior | Plugin behavior | Why |
| --- | --- | --- |
| `AutoWeightsLoader(..., skip_prefixes=...)` | current supported loader constructor | The PR keyword is unsupported by the loader at its own base revision and would raise `TypeError` |
| gate/up mapping only | gate/up plus optional split Q/K/V mapping; fused QKV still passes through | Supports both reference fused weights and converted split projections |
| tied PP output references the input embedding even when absent on the last rank | endpoint embedding is allocated and the last-rank head is tied through `tie_weights` | Avoids a missing-layer reference under multi-stage PP |
| KV/TP compatibility asserted | Q and KV layouts validated with user-facing errors | Fails before malformed sharding |
| older `hf_config` access | current decoder-only `hf_text_config` access | Matches supported vLLM 0.26–0.27 model APIs |
| quantization plumbing without an advertised model-interface marker | `SupportsQuant` is declared | Makes the existing interface explicit; real quantized checkpoint execution is still unverified |
| direct global registry edits | lazy, re-entrant, collision-safe plugin registration | Keeps vLLM unchanged and refuses to override another owner silently |
| parser name `spark` | `spark` plus `spark3` alias | Preserves actual PR behavior and also covers the name used in parts of the PR description |

The PR uses a layer factory written as `lambda prefix: ...`; the plugin uses a
keyword-only `lambda *, prefix: ...`. Both accept vLLM's `prefix=` call, so this
is an explicit signature contract, not a functional PR bug.

## Tool-parser differences

The plugin preserves the PR's Spark3 protocol:

- `<tool_call>`, `<arg_key>`, and `<arg_value>` tags;
- JSON-Schema-based argument typing;
- compact OpenAI-compatible tool calls;
- multiple complete calls and surrounding assistant content;
- atomic streaming once a complete tool block is available; and
- suppression of a fully opened but truncated call at stream completion.

It deliberately tightens unsafe or incomplete behavior:

| Case | Original PR | Plugin |
| --- | --- | --- |
| no tools or `tool_choice="none"` | request is ignored during extraction | content passes through without execution |
| named tool choice | not enforced | only the selected Chat or Responses tool is accepted |
| unknown/disallowed call | XML can disappear from content | raw block is preserved as assistant content |
| malformed or dangling XML | partially tolerated | whole call is rejected and preserved safely |
| duplicate XML/JSON keys | last value can win | duplicate call is rejected |
| nullable or union schema types | string `type` only | nullable lists and unambiguous `anyOf`/`oneOf` supported |
| invalid/non-finite/huge numeric values | float fallback can corrupt or fail JSON | bounded finite conversion or safe string preservation |
| structured-output conflict | not handled | forced-choice conflicts are rejected or cleared explicitly |
| Chat versus Responses namespaces | not handled | bare and flattened named choices are resolved |

Malformed-output behavior is therefore intentionally different. This is
hardening, not a missing Spark3 feature.

## Packaging and lifecycle differences

| Topic | Original PR | Plugin |
| --- | --- | --- |
| ownership | files copied into vLLM | one flat `vllm_spark3` package |
| installation | available only in a patched vLLM build | separate editable, wheel, or source-archive install |
| vLLM changes | eight in-tree files changed | zero vLLM files changed |
| compatibility | tied to the PR's vLLM revision | declared `vllm>=0.26.0,<0.28` and tested at both boundaries |
| collisions | in-tree registry entry wins globally | plugin fails closed if config/model/parser names have another owner |
| tests in the change | none | 72 CPU contract cases, distribution checks, and dummy-engine qualification |
| removal | requires reverting/replacing core changes | uninstall or disable the `spark3` plugin entry point |

If equivalent native Spark3 support later lands in vLLM, disable or uninstall
this plugin. It is designed to report the ownership collision rather than
silently override native support.

## What is not yet proven

The PR references `XHToken/Spark3-1.7B` and describes other checkpoint/product
capabilities. The following are not established by either a code-path mapping
or the current dummy-weight evidence:

- loading an authoritative Spark3 1.7B or 4B checkpoint with a complete tensor
  inventory;
- pre-softmax logit and greedy-token parity with the reference implementation;
- tokenizer and chat-template compatibility;
- one-million-token execution;
- the PR body's concurrency and throughput result;
- TP greater than 1 or PP greater than 1 on hardware;
- a real quantized Spark3 checkpoint; or
- language, reasoning, coding, education, or model-quality claims.

The PR's serving example enables `--trust-remote-code`. The native plugin model
and config do not require remote model code. Add that option only if an actual
checkpoint's tokenizer or chat template explicitly requires it and you trust
the checkpoint repository; this path could not be verified without access to
the referenced checkpoint.

## Why the Spark3 dummy configuration remains

`spark3_dummy_model/config.json` is a reduced Spark3 configuration, not a
separate model. It retains:

- `model_type="spark3"` and `Spark3ForCausalLM`;
- the three-sliding/one-full attention schedule;
- both Spark3 RoPE profiles;
- the headwise attention-output gate; and
- BF16 native-engine execution.

Only dimensions and sequence length are reduced. Synthetic weights make it
possible to test installed-plugin discovery, native construction, loading,
prefill, and decode when the real checkpoint is unavailable. Removing this
fixture would remove the only checkpoint-free engine-level test; it still does
not prove checkpoint naming, tokenization, logits, or model quality.
