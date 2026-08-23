# Spark3 model plugin for vLLM

This package adds native Spark3 model and tool-call support to vLLM without
modifying the vLLM repository. It is an out-of-tree adaptation of
[vLLM PR #53373](https://github.com/vllm-project/vllm/pull/53373) at PR-head
commit
[`81efe7883f30582696b69f9b9ea93c4819a8c608`](https://github.com/vllm-project/vllm/commit/81efe7883f30582696b69f9b9ea93c4819a8c608),
with compatibility and correctness fixes described in [DESIGN.md](DESIGN.md).

Start with [USAGE.md](USAGE.md) for task-oriented install, build, container,
smoke-test, serving, and tool-calling commands. See
[PR_COMPARISON.md](PR_COMPARISON.md) for the exact file and behavior mapping
against the original PR.

The public Spark3 checkpoint referenced by that PR was not accessible during
verification. The package is verified for discovery, configuration, model
inspection, synthetic weight mapping/loading, CPU structural execution, tool
parsing, and BF16 dummy-weight GPU execution. The GPU check passed from both a
wheel and a source archive in official prebuilt vLLM 0.26.0, 0.27.0, and
commit-pinned nightly images. It is not verified for a real Spark3 checkpoint
or reference-logit parity. See
[VERIFICATION.md](VERIFICATION.md) for the exact boundary.

## What the plugin registers

One `vllm.general_plugins` entry point named `spark3` registers:

- `model_type="spark3"` as `vllm_spark3.config.Spark3Config`;
- `Spark3ForCausalLM` as the lazy target
  `vllm_spark3.model:Spark3ForCausalLM`; and
- `spark` as the PR-compatible tool-parser name. `spark3` is also provided as
  a convenience parser alias.

Everything new lives under one flat package:

```text
src/vllm_spark3/
├── __init__.py
├── registration.py
├── config.py
├── model.py
└── tool_parser.py
```

Spark3 uses vLLM's stock parallel linear, attention, RoPE, normalization,
embedding, and weight-loader components. It needs no copied platform tree,
custom operator, worker, scheduler, or vLLM source patch.

## First-time setup

The package metadata declares Python 3.10–3.14 with
`vllm>=0.26.0,<0.28`; the exact recorded runs used Python 3.12 on arm64. Both
stable boundary CPU wheels and official arm64 GB300 GPU images are in the
verification matrix. This plugin is not currently published on PyPI. Install
the vLLM build appropriate for the target platform first; vLLM's
[installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/)
is the source of truth for platform-specific wheels.

For a first checkout, the editable install is the shortest development path.
`--no-deps` is intentional: it prevents pip from replacing the vLLM build you
selected for the machine.

```bash
git clone --branch example/spark3-model-plugin --single-branch \
  https://github.com/xianbaoqian/model-plugin.git
cd model-plugin
python -m pip install -e . --no-deps
python -m pip check
```

For a release-like install, build both publishable Python artifacts and install
the wheel in a fresh environment:

```bash
python -m pip install build twine
DIST_DIR="$(mktemp -d)"
python -m build --outdir "$DIST_DIR"
python -m twine check "$DIST_DIR"/*
python verify_dist.py "$DIST_DIR"
python -m pip install "$DIST_DIR"/*.whl --no-deps
```

Test the source-archive path in another fresh environment by replacing the last
command with:

```bash
python -m pip install "$DIST_DIR"/*.tar.gz --no-deps
```

The wheel and source archive were built and installed locally using the same
formats accepted by PyPI; version 0.1.0 has not been uploaded to PyPI. The exact
six-cell prebuilt-image procedure is in
[VERIFICATION.md](VERIFICATION.md#9-qualify-prebuilt-gpu-images).

Allowlist the entry point so unrelated installed plugins are not loaded:

```bash
export VLLM_PLUGINS=spark3
```

Run the CPU-friendly contract verification:

```bash
python verify.py
python -m pytest -q
```

Expected final lines are:

```text
All source-level checks passed.
<N> passed
```

The current recorded count is 72; it can increase as tests are added. Any
failure before those sentinels is a real verification failure.

## Checkpoint-free model smoke test

On a BF16-capable, vLLM-supported GPU, run:

```bash
VLLM_PLUGINS=spark3 python run_dummy.py
```

The script forces the native vLLM implementation, loads synthetic weights,
skips tokenizer initialization, and performs prefill plus two decode steps. It
also asserts that the installed plugin—not an in-tree implementation—owns the
architecture. Success ends with:

```text
SPARK3_DUMMY_OK
```

The generated token IDs are meaningless. A successful smoke test proves
engine/model plumbing; it cannot prove checkpoint compatibility or model
quality.

## Serving an accessible Spark3 checkpoint

Once a checkpoint contains its config, weights, tokenizer, and chat template,
the intended command is:

```bash
VLLM_PLUGINS=spark3 vllm serve /models/spark3 \
  --model-impl vllm \
  --enable-auto-tool-choice \
  --tool-call-parser spark
```

Keep `--model-impl vllm` during qualification so a Transformers fallback
cannot hide a plugin registration failure. Before production use, complete the
real-checkpoint and reference-parity gate in [VERIFICATION.md](VERIFICATION.md).

## Architecture in one page

Spark3 is a decoder-only model with a four-layer repeating attention schedule:
three sliding-window layers followed by one full-attention layer. The PR
defaults are 28 layers, hidden size 2048, GeGLU intermediate size 6656, eight
query heads, two KV heads, and head size 256.

The two attention types use different RoPE settings:

| Attention type | Window | RoPE theta | Rotary fraction |
| --- | ---: | ---: | ---: |
| `sliding_attention` | 512 | 10,000 | 1.0 |
| `full_attention` | full context | 5,000,000 | 0.25 |

Each attention layer has a headwise output gate. If `A(x)` is the attention
result and `G(x)` is the unquantized gate projection, the value sent to the
output projection is:

```text
reshape(A(x), heads, head_dim)
  * sigmoid(float32(G(x)))[..., heads, None]
```

The MLP is exact GeGLU: `GELU(gate) * up`, followed by the down projection.
All projections and norms are bias-free in the reference implementation.

## Weight-name contract

The public reference implementations agree on a fused checkpoint Q/K/V tensor
and split gate/up MLP tensors. The loader also accepts split Q, K, and V as a
defensive conversion path.

| Checkpoint name | Runtime target |
| --- | --- |
| `model.embedding.weight` | vocabulary-parallel embedding |
| `model.layers.L.self_attn.q_k_v_proj.weight` | fused Q/K/V projection |
| `model.layers.L.self_attn.{q,k,v}_proj.weight` | optional packed Q/K/V shards |
| `model.layers.L.self_attn.g_proj.weight` | headwise attention gate |
| `model.layers.L.self_attn.out_proj.weight` | row-parallel output |
| `model.layers.L.mlp.{gate,up}_proj.weight` | packed GeGLU projection |
| `model.layers.L.mlp.down_proj.weight` | row-parallel MLP output |
| `model.layers.L.{input_layernorm,post_attention_layernorm}.weight` | residual norms |
| `model.norm.weight` | final norm |
| `lm_head.weight` | output head when embeddings are untied |

At the PR defaults, fused Q/K/V has logical shape `[3072, 2048]`: Q occupies
2048 rows, then K and V occupy 512 rows each. The plugin's synthetic loader
tests check both fused loading and all five split-to-packed mappings.

## Tool-call format

Spark3 emits XML-like calls:

```text
<tool_call>set_state
<arg_key>count</arg_key><arg_value>42</arg_value>
<arg_key>active</arg_key><arg_value>true</arg_value>
</tool_call>
```

Unlike a superficially similar parser already in vLLM, Spark3 converts values
using each function's JSON Schema. Integers, finite numbers, booleans, arrays,
objects, and `null` become matching JSON values; strings and undeclared fields
remain strings. Malformed, unknown, duplicate XML argument-key, nested JSON
duplicate-key, or disallowed named calls are preserved as assistant content
rather than executed. Forced Chat tool choices reject a simultaneous
`response_format` instead of silently applying conflicting output grammars.

Streaming is atomic per completed tool block: XML fragments are buffered until
`</tool_call>`, then one compact JSON argument object is emitted. It is not
incremental argument streaming. Ordinary text after a tool call should be
treated as aggregate assistant content because one parser delta cannot encode
arbitrary content/tool/content ordering.

## Compatibility and claims

The package metadata deliberately requires `vllm>=0.26.0,<0.28`; exact CPU
runtimes at both minor-version boundaries, a current unmodified source SHA, and
both distribution formats in the two stable plus one pinned-nightly GPU images
are covered by the recorded matrix. vLLM model internals are not a stable
plugin ABI, so widen that range only after running the complete verification
matrix.

Verified claims and remaining gates are maintained in
[VERIFICATION.md](VERIFICATION.md). Implementation rationale and the exact
differences from PR #53373 are in [PR_COMPARISON.md](PR_COMPARISON.md), with
design rationale in [DESIGN.md](DESIGN.md). Contributors should start with
[CONTRIBUTING.md](CONTRIBUTING.md).
