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
3. loading `spark3_dummy_model/config.json` through `AutoConfig`;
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
tests, Spark3 dummy config, scripts, license, and documentation. Do not replace this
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

## 9. Qualify prebuilt GPU images

The release-like matrix uses the exact wheel and source archive built once in
step 7. It does not use an editable install, resolve plugin dependencies, or
modify the vLLM package in the image. The public image pins used for the
recorded arm64 GB300 qualification are:

| Runtime | Immutable official image | Selected arm64 child digest |
| --- | --- | --- |
| vLLM 0.26.0 | `vllm/vllm-openai:v0.26.0@sha256:ffb2d59b1c059a5bd8d781320c9f5189de8293693b7d95da54befddaa54abf52` | `sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1` |
| vLLM 0.27.0 | `vllm/vllm-openai:v0.27.0@sha256:07ea4e292adf3a26b05ac97114b28849cf4551a26beb1fbe7decd3842d752ed7` | `sha256:7441a0579b7974fe00eec2c41a5710bcd0dc3dafc03edcdc5663158dd68286cf` |
| Commit-pinned nightly | `vllm/vllm-openai:nightly-e9d1398d9edfd90fcc1cf783805240e3effec013@sha256:95bed119f39e2414973cf7224df31c9a3ed213566138722346d7bd360edf842b` | `sha256:b0b0bb22a4033d905e0096e1a94df5321c421e636c172df8ebf88a6ef2686e8a` |

Run this immediately after step 7, while `DIST_DIR` still names the directory
containing exactly one wheel and one source archive:

```bash
PLUGIN_ROOT="$(pwd)"
WHEEL_NAME="$(basename "$DIST_DIR"/*.whl)"
SDIST_NAME="$(basename "$DIST_DIR"/*.tar.gz)"

run_cell() {
  local image="$1"
  local artifact="$2"
  docker run --rm --gpus all --ipc=host --platform linux/arm64 \
    --entrypoint /bin/bash \
    -e VLLM_PLUGINS=spark3 \
    -e VLLM_CACHE_ROOT=/tmp/s3-cache \
    -e TMPDIR=/tmp/s3 \
    -e "ARTIFACT=/artifacts/$artifact" \
    -v "$DIST_DIR:/artifacts:ro" \
    -v "$PLUGIN_ROOT:/plugin-src:ro" \
    "$image" -lc '
      set -euo pipefail
      mkdir -p "$TMPDIR"
      python3 -c "import importlib.util; assert importlib.util.find_spec(\"vllm_spark3\") is None"
      python3 -m pip check >/tmp/pip-before.txt 2>&1 || true
      python3 -m pip install --no-deps "$ARTIFACT"
      python3 -m pip check >/tmp/pip-after.txt 2>&1 || true
      cmp /tmp/pip-before.txt /tmp/pip-after.txt
      python3 -c "import platform, torch; from importlib.metadata import version; assert platform.machine() == \"aarch64\"; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability(0) == (10, 3); print(version(\"vllm\"), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
      python3 -c "from pathlib import Path; import vllm_spark3; assert \"site-packages\" in str(Path(vllm_spark3.__file__).resolve())"
      cd /plugin-src
      python3 verify.py
      python3 run_dummy.py
    '
}

IMAGES=(
  "vllm/vllm-openai:v0.26.0@sha256:ffb2d59b1c059a5bd8d781320c9f5189de8293693b7d95da54befddaa54abf52"
  "vllm/vllm-openai:v0.27.0@sha256:07ea4e292adf3a26b05ac97114b28849cf4551a26beb1fbe7decd3842d752ed7"
  "vllm/vllm-openai:nightly-e9d1398d9edfd90fcc1cf783805240e3effec013@sha256:95bed119f39e2414973cf7224df31c9a3ed213566138722346d7bd360edf842b"
)

for image in "${IMAGES[@]}"; do
  run_cell "$image" "$WHEEL_NAME"
  run_cell "$image" "$SDIST_NAME"
done
```

Why compare `pip check` before and after? A prebuilt runtime image can contain
unrelated system-package diagnostics. Requiring identical output proves the
plugin adds no dependency conflict without incorrectly treating those base
image diagnostics as plugin failures.

Keep `TMPDIR` short. vLLM appends a UUID for an IPC socket, and Linux limits
Unix-domain socket paths to 107 bytes. A deeply nested temporary directory can
therefore fail before model construction even when the plugin is correct.

Every cell must start with no importable `vllm_spark3`, resolve the installed
module from `site-packages`, finish `verify.py`, and end the engine run with
`SPARK3_DUMMY_OK`. Building and installing these two PyPI-format artifacts does
not publish them to PyPI. The source-archive cells deliberately retain normal
pip build isolation, covering the build-from-source installation path.

## 10. Complete the real-checkpoint release gate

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

On 2026-08-23, artifacts built once from plugin commit
`e40008650e463a75283a2abdbd80bf1955ceeabc` were tested in six isolated GPU
install cells. For every public image above, the wheel and source archive were
installed independently with `--no-deps`. Both vLLM source diff checks were
empty before and after the separate source-compatibility tests.

| Check | Exact environment | Result |
| --- | --- | --- |
| Installed lower-bound CPU runtime | Python 3.12.13, aarch64, `vllm 0.26.0+cpu` | 72 tests and `verify.py` passed |
| Installed upper-minor CPU runtime | Python 3.12.13, aarch64, `vllm 0.27.0+cpu` | 72 tests and `verify.py` passed |
| Unmodified current source API | `v0.27.2rc0-424-g30b34171b1`, SHA `30b34171b113887e0e08d7f6d06e2e5a5c33b9d2` | 72 tests and `verify.py` passed |
| Distribution build and contents | isolated wheel-from-sdist build at plugin commit `e40008650e463a75283a2abdbd80bf1955ceeabc`; wheel SHA-256 `f9ea2e136f4bbed62e345f94a356efee3da554af3c1b9b3b558c06ae0f6ddf97`; source-archive SHA-256 `beeb8527f39b45b04cb238dd460c44f4cf73cda69edc77e3d46360f9465f606f` | `twine` and `verify_dist.py` passed |
| Official v0.26.0 GPU image × wheel and source archive | aarch64 NVIDIA GB300 (compute capability 10.3), Python 3.12.13, `vllm 0.26.0`, Torch `2.11.0+cu130`, CUDA 13.0 | both cells passed clean installed-boundary and dependency-delta checks, `verify.py`, plugin ownership, dummy load, prefill, and two-token decode; `SPARK3_DUMMY_OK` |
| Official v0.27.0 GPU image × wheel and source archive | aarch64 NVIDIA GB300 (compute capability 10.3), Python 3.12.13, `vllm 0.27.0`, Torch `2.13.0+cu130`, CUDA 13.0 | both cells passed clean installed-boundary and dependency-delta checks, `verify.py`, plugin ownership, dummy load, prefill, and two-token decode; `SPARK3_DUMMY_OK` |
| Official commit-pinned nightly GPU image × wheel and source archive | aarch64 NVIDIA GB300 (compute capability 10.3), Python 3.12.3, `vllm 0.26.1rc1.dev1102+ge9d1398d9`, Torch `2.13.0+cu130`, CUDA 13.0 | both cells passed clean installed-boundary and dependency-delta checks, `verify.py`, plugin ownership, dummy load, prefill, and two-token decode; `SPARK3_DUMMY_OK` |
| Spark3-only fixture/package recheck after the documentation cleanup | plugin implementation commit `a4725a85cb88faf0747693eb1d2a28e0060094a6`; wheel SHA-256 `3a9aa8e8dfae9c4eff814f17c86fa9f3660baeac895603d8bf05a8371a5281fc`; source-archive SHA-256 `dd21047ebb509cf853238be122e8b6b242cc046a5f61083e233eb52ed60712b3`; same official v0.27.0 GB300 environment as above | independently installed wheel and source archive both passed clean boundaries, dependency-delta checks, distribution inspection, renamed `spark3_dummy_model` discovery, `verify.py`, native BF16 load/prefill/decode, `SPARK3_DUMMY_OK`, and `SPARK3_POST_RENAME_CELL_OK` |
| Real checkpoint load and reference parity | checkpoint unavailable | not verified |

The first GPU attempt was useful: an intermediate extraction used a callback
parameter name that did not match the `prefix=` keyword passed by `make_layers`.
The final callback and CPU helper use that exact keyword contract. The original
PR's `lambda prefix: ...` already accepts `prefix=`, so this was an adaptation
bug rather than a defect in the PR. This is why the stand-in suite does not
replace the final engine run.

The expanded distribution matrix also found two verification-harness issues,
not plugin defects: a temporary path that exceeded the IPC socket limit, and
pre-existing dependency diagnostics in the runtime images. The final procedure
above uses a short temporary path and requires a zero diagnostic delta across
plugin installation. No Spark3 or vLLM source change was needed for either.

## Why this workflow is smaller

The verification stays focused because the implementation is focused:

- one flat package instead of a copied vLLM tree;
- lazy model and parser targets instead of device imports at discovery time;
- stock vLLM layers instead of custom platform kernels;
- one deterministic Spark3 dummy fixture for discovery and engine smoke tests;
- synthetic tensors that test the actual loader boundary before large weights
  are involved; and
- one reusable distribution allowlist instead of manual archive inspection.

Those simplifications reduce setup and debugging time without weakening the
real-checkpoint gate.
