# Verifying the Spark3 plugin

This guide starts from a fresh checkout and separates what can be proved
without Spark3 weights from the final real-checkpoint gate.

## 1. Confirm the zero-core-change invariant

If you keep a separate vLLM source checkout for compatibility testing, first
confirm that it has no plugin patches:

```bash
git -C /absolute/path/to/vllm status --short
git -C /absolute/path/to/vllm diff --exit-code
git -C /absolute/path/to/vllm diff --cached --exit-code
git -C /absolute/path/to/vllm rev-parse HEAD
```

The first command must print nothing and both diff commands must exit zero.
Record the final SHA with the result. If testing current `origin/main`, also
confirm `HEAD` equals `origin/main`; a clean branch can still be behind it.

No later step writes to that checkout. All Spark3 files belong to this plugin.

## 2. Create the Python environment

Install the vLLM build appropriate for the target platform, then install the
plugin without allowing pip to replace it:

```bash
git clone --branch example/spark3-model-plugin --single-branch \
  https://github.com/xianbaoqian/model-plugin.git
cd model-plugin
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the platform-appropriate vLLM build in >=0.26,<0.28 here.
python -m pip install -e . --no-deps
python -m pip install "pytest>=8,<10" "ruff>=0.12,<1" build twine
python -m pip check
```

Confirm the versions and entry point:

```bash
python - <<'PY'
from importlib.metadata import entry_points, version

print("vLLM:", version("vllm"))
print("plugin:", version("vllm-spark3-plugin"))
print([
    (point.name, point.value)
    for point in entry_points(group="vllm.general_plugins")
    if point.name == "spark3"
])
PY
```

There must be exactly one entry:

```text
('spark3', 'vllm_spark3.registration:register')
```

## 3. Run formatting and static checks

```bash
ruff check src tests run_dummy.py verify.py verify_dist.py
ruff format --check src tests run_dummy.py verify.py verify_dist.py
```

Both commands must exit zero.

## 4. Run the CPU contract suite

```bash
VLLM_PLUGINS=spark3 python -m pytest -q
```

The suite covers:

- config defaults, validation, architecture ownership, and serialization;
- installed entry-point allowlisting, disabled-plugin control, laziness,
  re-entrancy, and collisions;
- native vLLM model-interface inspection;
- four-layer sliding/sliding/sliding/full construction;
- both RoPE parameter sets and per-layer sliding-window selection;
- headwise gating, optional gating, PP endpoint tying, and TP rejection cases;
- fused Q/K/V loading plus split Q/K/V and gate/up packing through the real
  outer `AutoWeightsLoader`; and
- schema-typed, malformed, duplicate-key, namespace/named-choice,
  non-streaming, character-streaming, and every-two-chunk-split parser
  behavior.

These tests use PyTorch stand-ins only at device/distributed execution leaves.
They do not claim to emulate a GPU attention backend.

## 5. Verify the installed plugin boundary

```bash
VLLM_PLUGINS=spark3 \
VLLM_CACHE_ROOT=/tmp/vllm-spark3-cache \
python verify.py
```

The script requires installed distribution metadata and checks:

1. exactly one `spark3` general entry point;
2. repeated config/model/parser registration;
3. loading `tiny_model/config.json` through `AutoConfig`;
4. nested RoPE serialization round trip;
5. lazy model inspection reports text generation and PP;
6. all five split-to-packed projection mappings; and
7. both parser aliases resolve to the plugin parser.

Success ends with `All source-level checks passed.`

## 6. Test against an unmodified vLLM source revision

This catches Python API drift without copying files into vLLM:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD/src:/absolute/path/to/vllm" \
VLLM_PLUGINS=spark3 \
VLLM_CACHE_ROOT=/tmp/vllm-spark3-source-cache \
python -m pytest -q
```

Then rerun step 1 and confirm the vLLM checkout is still clean and at the same
SHA. The plugin source path comes first; vLLM still resolves from its own
checkout.

## 7. Build and inspect distributions

```bash
DIST_DIR="$(mktemp -d)"
python -m build --outdir "$DIST_DIR"
twine check "$DIST_DIR"/*
python verify_dist.py "$DIST_DIR"
```

The default build creates the wheel from a fresh source archive, avoiding stale
local `build/` contents. `verify_dist.py` enforces that the wheel contains only
`vllm_spark3` plus metadata, and that the source archive contains the package,
tests, tiny config, scripts, license, and documentation. Do not replace this
with a direct dirty-tree wheel build.

For the strongest packaging test, use a fresh environment containing the
chosen vLLM runtime, install the wheel with `--no-deps`, change to an unrelated
directory, and probe only installed metadata and resolution:

```bash
python -m pip install "$DIST_DIR"/*.whl --no-deps
cd /tmp
VLLM_PLUGINS=spark3 python - <<'PY'
from importlib.metadata import entry_points

from transformers import AutoConfig
from vllm import ModelRegistry

points = [
    point
    for point in entry_points(group="vllm.general_plugins")
    if point.name == "spark3"
]
assert len(points) == 1
points[0].load()()
assert type(AutoConfig.for_model("spark3")).__module__ == "vllm_spark3.config"
model = ModelRegistry.models["Spark3ForCausalLM"]
assert model.module_name == "vllm_spark3.model"
print("SPARK3_WHEEL_OK")
PY
```

Run pytest and `verify.py` from the checkout or unpacked source archive; those
test assets intentionally are not installed by the wheel.

## 8. Run the dummy-weight engine smoke test

On a BF16-capable, vLLM-supported GPU:

```bash
VLLM_PLUGINS=spark3 python run_dummy.py
```

The script uses the checked-in four-layer config, BF16 synthetic weights,
native model implementation, eager execution, token-ID input, a conservative
0.2 memory-utilization limit, and two decode steps. Success ends with
`SPARK3_DUMMY_OK`.

A successful run proves discovery through decode. It does not read a Spark3
checkpoint, tokenizer, or chat template.

## 9. Complete the real-checkpoint release gate

When an authoritative checkpoint becomes accessible:

1. save its exact immutable revision;
2. inspect `config.json` rather than relying on defaults;
3. load it with `model_impl="vllm"` and strict plugin allowlisting;
4. capture the complete loaded, missing, skipped, and unexpected tensor sets;
5. compare pre-softmax logits for a short prompt with the authoritative
   implementation;
6. compare greedy tokens for prefill and decode;
7. repeat with a sequence crossing the configured sliding window;
8. exercise its real tokenizer, chat template, auto tool choice, required tool
   choice, and named tool choice; and
9. qualify each dtype, TP, PP, and quantizer before documenting it as
   supported.

Do not turn a dummy-weight result into a checkpoint-E2E claim. If logits differ,
stop at the first divergent layer and check Q/K/V row order, rotary fraction,
sliding-window convention, attention-gate placement, GeGLU activation, and
weight tying.

## Recorded verification

The current branch was verified with the following exact matrix. Both vLLM
source diff checks were empty before and after testing.

| Check | Exact environment | Result |
| --- | --- | --- |
| Installed lower-bound CPU runtime | Python 3.12.13, aarch64, `vllm 0.26.0+cpu` | 72 tests and `verify.py` passed |
| Installed upper-minor CPU runtime | Python 3.12.13, aarch64, `vllm 0.27.0+cpu` | 72 tests and `verify.py` passed |
| Unmodified current source API | `v0.27.2rc0-424-g30b34171b1`, SHA `30b34171b113887e0e08d7f6d06e2e5a5c33b9d2` | 72 tests and `verify.py` passed |
| Distribution build and contents | isolated wheel-from-sdist build | `twine` and `verify_dist.py` passed |
| BF16 dummy engine | aarch64 NVIDIA GB300 (compute capability 10.3), Python 3.12.3, `vllm 0.26.1rc1.dev1102+ge9d1398d9`, Torch `2.13.0+cu130`, CUDA 13.0 | `verify.py`, plugin ownership, dummy load, prefill, and two-token decode passed; `SPARK3_DUMMY_OK` |
| Real checkpoint load and reference parity | checkpoint unavailable | not verified |

The first GPU attempt was useful: it failed during construction because the
plugin's layer factory accepted a positional prefix while real vLLM calls it as
`prefix=`. The factory and CPU test helper now use that exact keyword contract;
the full matrix and GPU smoke test passed after the fix. This is why the
stand-in suite does not replace the final engine run.

## Why this workflow is smaller

The verification stays focused because the implementation is focused:

- one flat package instead of a copied vLLM tree;
- lazy model and parser targets instead of device imports at discovery time;
- stock vLLM layers instead of custom platform kernels;
- one deterministic tiny fixture for discovery and engine smoke tests;
- synthetic tensors that test the actual loader boundary before large weights
  are involved; and
- one reusable distribution allowlist instead of manual archive inspection.

Those simplifications reduce setup and debugging time without weakening the
real-checkpoint gate.
