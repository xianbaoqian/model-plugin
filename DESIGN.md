# Spark3 plugin design

## Goal and boundary

The plugin uses one flat out-of-tree package: the installed distribution owns
every Spark3-specific Python file, while vLLM remains an unmodified dependency.

```text
installed distribution metadata
          |
          v
vllm.general_plugins: spark3
          |
          +--> AutoConfig: spark3 -> Spark3Config
          +--> ModelRegistry: Spark3ForCausalLM -> lazy model.py target
          `--> ToolParserManager: spark/spark3 -> lazy tool_parser.py target
```

The package does not mirror vLLM's internal directory hierarchy. Spark3 has no
custom kernels or platform-specific code, so such directories would add
ownership ambiguity without adding capability.

`__init__.py` exports nothing eagerly. `registration.py` imports only the
standard library at module import time. Calling `register()` imports the
minimum registry/config code, but leaves `model.py` and `tool_parser.py` lazy.
This matters because general plugins execute in front-end, inspection, engine,
and worker processes.

## Registration invariants

Registration is re-entrant and fail-closed:

- the `spark3` Transformers model type may be absent or owned by this exact
  config class;
- `Spark3ForCausalLM` may be absent or owned by the exact lazy module/class
  target;
- both parser aliases may be absent or owned by the exact lazy/eager parser
  target; and
- all parser collisions are checked before either alias is added, preventing a
  half-registered process.

The entry-point name, architecture, model type, and parser aliases are
process-global resources. Silently overwriting a different owner would make
serving depend on plugin discovery order, so it is treated as an error.

## Config semantics

`Spark3Config` preserves the PR defaults but validates the executable
contract:

- sizes and counts are positive;
- query heads are divisible by KV heads;
- `layer_types` has exactly `num_hidden_layers` entries and contains only full
  or sliding attention;
- every used attention type has a positive RoPE theta;
- the partial rotary factor is in `(0, 1]`; and
- the resulting rotary width is integral and even.

When no schedule is supplied, layers 3, 7, 11, and so on are full attention;
the other layers are sliding attention.

Transformers 5 normalizes `rope_parameters` during base configuration
construction. Assigning Spark3's nested per-attention dictionary before
`super().__init__()` causes top-level scalar keys to be injected and breaks a
save/load round trip. The plugin validates local values first, initializes the
base config, then assigns the nested structure. It also passes the default
architecture explicitly because the base config otherwise overwrites the
class-level default with `None`.

The checkpoint's serialized `vocab_size` and `tie_word_embeddings` always win.
The two public reference implementations disagree on their defaults, and no
accessible checkpoint resolved that disagreement.

## Model computation

For normalized hidden state `x`, Q/K/V are projected together and split in
Q-then-K-then-V row order. Q and K receive NeoX-style RoPE selected by the
layer's attention type. Sliding layers pass `sliding_window` unchanged to
vLLM's per-layer attention API; full layers pass `None`.

The attention gate is computed from the same normalized pre-attention input:

```text
q, k, v = split(q_k_v_proj(x))
q, k = rope(q, k)
a = attention(q, k, v)
g = cast(sigmoid(float32(g_proj(x))), dtype(a))
a = flatten(unflatten(a, heads, head_dim) * g[..., :, None])
y = out_proj(a)
```

The gate projection intentionally receives `quant_config=None`, matching both
public references. This preserves its native floating-point weights even when
other projections use a supported quantizer.

Decoder residual order follows vLLM's fused RMSNorm convention:

```text
x, residual = input_norm(x, residual)
x = attention(x)
x, residual = post_attention_norm(x, residual)
x = down_proj(GELU(gate) * up)
```

The model class advertises `SupportsPP` and `SupportsQuant`. It does not claim
LoRA, multimodal, MTP, or a custom attention backend.

## Parallel construction

Tensor parallelism partitions Q heads and either partitions or replicates KV
heads using vLLM's `QKVParallelLinear` rules. The plugin raises clear errors
when the requested TP size cannot divide the Q/KV layout. For the PR defaults,
TP sizes 1, 2, 4, and 8 are shape-compatible; only TP=1 was exercised by the
dummy engine qualification.

Pipeline parallel construction follows the current vLLM tied-embedding
pattern:

- the first rank owns the input embedding;
- if embeddings are tied, the last rank also owns an embedding copy;
- the last rank always constructs a `ParallelLMHead`; and
- a tied head shares that rank's embedding parameter through `tie_weights`.

This fixes the PR path that attempted to use a missing embedding on the last
rank. The plugin uses the `AutoWeightsLoader` constructor shared by vLLM 0.26
and 0.27 and the canonical checkpoint name `model.embedding.weight`; it does
not pass the PR's removed `skip_prefixes` argument.

## Checkpoint loading

The primary public reference contract uses fused
`self_attn.q_k_v_proj.weight`. That name passes through unchanged. For
converters that emit ordinary split projections, `WeightsMapper` attaches the
expected shard IDs:

```text
.q_proj    -> .q_k_v_proj, shard "q"
.k_proj    -> .q_k_v_proj, shard "k"
.v_proj    -> .q_k_v_proj, shard "v"
.gate_proj -> .gate_up_proj, shard 0
.up_proj   -> .gate_up_proj, shard 1
```

Tests exercise actual `AutoWeightsLoader` traversal with sentinel tensors, not
just string replacement. A dummy engine run still bypasses checkpoint naming,
so a real artifact must pass the release gate separately.

## Tool parser

Spark3's wire tags match another vLLM parser, but its value contract does not:
Spark3 uses the selected function's JSON Schema to type argument values.
Reusing that parser would quietly turn numbers and booleans into strings.
Therefore the flat package owns one lazy parser module.

The parser applies these safety rules:

- no tools or `tool_choice="none"`: pass text through unchanged;
- named choice: only the selected function can become a tool call, including
  bare or flattened Responses namespace names;
- forced Chat choice plus `response_format`: reject the conflicting request;
- unknown, disallowed, malformed, empty-key, dangling, duplicate XML-key, or
  nested duplicate JSON-key calls: preserve the raw block as content;
- string or undeclared values: preserve raw text;
- integer: exact integer conversion without a float fallback;
- number: finite decimal conversion, retaining unsafe, underflowed, or
  amplification-sized values as strings;
- boolean: only `true`, `1`, `false`, or `0`;
- array/object: strict JSON with the declared container type; and
- exact case-insensitive `null`: JSON null, matching the public Spark3
  reference behavior.

Serialization uses compact JSON with `allow_nan=False`, so the parser cannot
emit non-standard `NaN` or `Infinity` values. Streaming buffers a complete XML
block and emits its compact arguments atomically. At end of stream, a partial
opening-marker prefix is released as content, while a fully opened but
truncated protocol block is suppressed, matching the public reference policy.

## Intentional differences from PR #53373

| PR behavior | Plugin adaptation | Reason |
| --- | --- | --- |
| edits vLLM config/model/registry/parser files | installed general plugin only | zero core delta |
| obsolete `AutoWeightsLoader(skip_prefixes=...)` | current loader constructor | PR crashes on current main |
| gate/up mapper only | fused QKV pass-through plus split Q/K/V fallback | conversion compatibility |
| tied PP head aliases a missing embedding | current endpoint allocation/tie pattern | correct last-rank construction |
| no Q-head TP check | explicit Q and KV layout validation | fail before malformed sharding |
| config architecture can be `None` | explicit instance default | reliable local configs |
| nested RoPE mutates on serialization | assign validated nested data after base init | round-trip stability |
| parser ignores tool choice and malformed tails | request-aware strict parser | prevent data loss or wrong calls |
| permissive numeric fallback | finite, schema-consistent coercion | valid JSON and type safety |

The PR's `lambda prefix: ...` and the plugin's keyword-only
`lambda *, prefix: ...` both accept `prefix=`. The plugin signature simply makes
the callback contract explicit; it is not a functional PR fix. See
[PR_COMPARISON.md](PR_COMPARISON.md) for the complete mapping.

## Verification boundary

CPU tests deliberately replace device/distributed execution leaves while
retaining the real plugin hierarchy, mapper, and outer loader. This validates
model composition and names without pretending that a CPU fallback proves a
GPU attention backend.

The recorded BF16 dummy GPU matrix validates registration, native model
construction, synthetic weight initialization, prefill, and decode from both
the built wheel and source archive in the two stable boundary runtimes plus a
commit-pinned nightly runtime. A release-quality real checkpoint still needs:

1. exact config/tokenizer/chat-template loading;
2. a complete loaded-tensor set with no unexplained missing/unexpected names;
3. logits and greedy-token comparison with an authoritative implementation;
4. a sequence crossing the sliding-window boundary; and
5. every advertised dtype, TP, PP, and quantization combination.

Until that gate is complete, do not claim checkpoint parity, model quality,
quantization support, one-million-token context, or a production parallelism
matrix.
