# Using the Spark3 plugin

This guide is for first-time users. It covers the shortest command sequence for
each common scenario. For qualification details, exact image digests, and the
boundary of the current evidence, see [VERIFICATION.md](VERIFICATION.md).

The plugin currently supports `vllm>=0.26.0,<0.28`. It is not published on
PyPI, so install it from this checkout or from a wheel/source archive that you
build from this checkout. Always install vLLM first, then install the plugin
with `--no-deps` so pip does not replace the runtime selected for your machine.

## Choose a scenario

| Goal | Use this path |
| --- | --- |
| Edit or test the plugin | [Editable development install](#editable-development-install) |
| Install a normal Python package | [Build both distribution formats](#build-both-distribution-formats), then [install the wheel](#install-the-wheel) |
| Test build-from-source packaging | [Install the source archive](#install-the-source-archive) |
| Try it in a prebuilt GPU image | [Run in an official prebuilt image](#run-in-an-official-prebuilt-image) |
| Validate without a GPU | [Run CPU-friendly checks](#run-cpu-friendly-checks) |
| Validate native GPU execution without weights | [Run the Spark3 dummy-weight smoke test](#run-the-spark3-dummy-weight-smoke-test) |
| Serve an accessible Spark3 checkpoint | [Serve a real checkpoint](#serve-a-real-checkpoint) |
| Enable Spark3 tool calls | [Use tool calling](#use-tool-calling) |

## Get the source

```bash
git clone --branch example/spark3-model-plugin --single-branch \
  https://github.com/xianbaoqian/model-plugin.git
cd model-plugin
```

## Prepare a Python environment

Create a clean environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the vLLM build for the target platform before installing this plugin.
The vLLM [installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/)
is the source of truth for GPU-specific packages.

For a Linux CPU-only environment, this is the exact upper-boundary runtime used
by the recorded contract checks:

```bash
python -m pip install "vllm==0.27.0+cpu" \
  --extra-index-url https://wheels.vllm.ai/0.27.0/cpu
```

Use `0.26.0+cpu` and the matching `/0.26.0/cpu` index to reproduce the lower
boundary instead.

## Editable development install

Use this when changing plugin code:

```bash
python -m pip install -e . --no-deps
python -m pip install "pytest>=8,<10" "ruff>=0.12,<1" build twine
python -m pip check
export VLLM_PLUGINS=spark3
python verify.py
python -m pytest -q
```

Expected final lines include:

```text
All source-level checks passed.
72 passed
```

The exact test count can increase as contracts are added.

## Build both distribution formats

Build once from a clean checkout. `python -m build` creates the wheel from a
fresh source archive, avoiding stale local build output:

```bash
python -m pip install build twine
DIST_DIR="$(mktemp -d)"
python -m build --outdir "$DIST_DIR"
python -m twine check "$DIST_DIR"/*
python verify_dist.py "$DIST_DIR"
ls -1 "$DIST_DIR"
```

Expected files:

```text
vllm_spark3_plugin-0.1.0-py3-none-any.whl
vllm_spark3_plugin-0.1.0.tar.gz
```

Keep the `DIST_DIR` value for the install commands below. These are the same
wheel and source-archive formats accepted by PyPI, but this command does not
publish either file.

## Install the wheel

Use a fresh environment that already contains the intended vLLM runtime:

```bash
python -m pip install \
  "$DIST_DIR/vllm_spark3_plugin-0.1.0-py3-none-any.whl" \
  --no-deps
export VLLM_PLUGINS=spark3
python verify.py
```

The final line must be `All source-level checks passed.`

## Install the source archive

Use another fresh environment so this path is independent of the wheel test:

```bash
python -m pip install \
  "$DIST_DIR/vllm_spark3_plugin-0.1.0.tar.gz" \
  --no-deps
export VLLM_PLUGINS=spark3
python verify.py
```

The normal source-archive command uses pip build isolation and may download the
declared `setuptools` and `wheel` build requirements. For an offline machine,
install those requirements first and add `--no-build-isolation`.

## Confirm plugin discovery

This probe works for editable, wheel, and source-archive installs:

```bash
VLLM_PLUGINS=spark3 python - <<'PY'
from importlib.metadata import entry_points, version

points = [
    point
    for point in entry_points(group="vllm.general_plugins")
    if point.name == "spark3"
]
assert [(point.name, point.value) for point in points] == [
    ("spark3", "vllm_spark3.registration:register")
]
print("vllm-spark3-plugin", version("vllm-spark3-plugin"))
print("SPARK3_PLUGIN_DISCOVERY_OK")
PY
```

## Run in an official prebuilt image

This example uses the verified vLLM 0.27.0 arm64 image and installs the wheel.
It requires Docker with NVIDIA GPU support. Run it from the plugin checkout
after [building the distributions](#build-both-distribution-formats):

```bash
PLUGIN_ROOT="$(pwd)"
IMAGE="vllm/vllm-openai:v0.27.0-aarch64"
ARTIFACT_NAME="vllm_spark3_plugin-0.1.0-py3-none-any.whl"

docker run --rm --gpus all --ipc=host --platform linux/arm64 \
  --entrypoint /bin/bash \
  -e VLLM_PLUGINS=spark3 \
  -e VLLM_CACHE_ROOT=/tmp/s3-cache \
  -e TMPDIR=/tmp/s3 \
  -e "ARTIFACT=/artifacts/$ARTIFACT_NAME" \
  -v "$DIST_DIR:/artifacts:ro" \
  -v "$PLUGIN_ROOT:/plugin-src:ro" \
  "$IMAGE" -lc '
    set -euo pipefail
    mkdir -p "$TMPDIR"
    python3 -m pip install "$ARTIFACT" --no-deps
    cd /plugin-src
    python3 verify.py
    python3 run_dummy.py
  '
```

Success ends with `SPARK3_DUMMY_OK`. To exercise other verified scenarios,
change only these variables:

| Scenario | `IMAGE` | `ARTIFACT_NAME` |
| --- | --- | --- |
| vLLM 0.26 wheel | `vllm/vllm-openai:v0.26.0-aarch64` | `vllm_spark3_plugin-0.1.0-py3-none-any.whl` |
| vLLM 0.26 source archive | `vllm/vllm-openai:v0.26.0-aarch64` | `vllm_spark3_plugin-0.1.0.tar.gz` |
| vLLM 0.27 wheel | `vllm/vllm-openai:v0.27.0-aarch64` | `vllm_spark3_plugin-0.1.0-py3-none-any.whl` |
| vLLM 0.27 source archive | `vllm/vllm-openai:v0.27.0-aarch64` | `vllm_spark3_plugin-0.1.0.tar.gz` |
| Nightly wheel | `vllm/vllm-openai:nightly-aarch64` | `vllm_spark3_plugin-0.1.0-py3-none-any.whl` |
| Nightly source archive | `vllm/vllm-openai:nightly-aarch64` | `vllm_spark3_plugin-0.1.0.tar.gz` |

The nightly tag moves. Use the immutable image pins in
[VERIFICATION.md](VERIFICATION.md#9-qualify-prebuilt-gpu-images) when recording
a qualification result. The recorded GB300 result is arm64; choose an image and
platform appropriate for a different host architecture.

## Run CPU-friendly checks

These checks do not need Spark3 weights or a GPU:

```bash
export VLLM_PLUGINS=spark3
export VLLM_CACHE_ROOT=/tmp/vllm-spark3-cache
python verify.py
python -m pytest -q
```

They validate config registration, model inspection, weight-name mapping,
structural model contracts, and tool parsing. They do not execute a GPU
attention backend.

## Run the Spark3 dummy-weight smoke test

On a BF16-capable GPU supported by the installed vLLM runtime:

```bash
export VLLM_PLUGINS=spark3
export VLLM_CACHE_ROOT=/tmp/vllm-spark3-cache
export TMPDIR=/tmp/s3
mkdir -p "$TMPDIR"
python run_dummy.py
```

`spark3_dummy_model/config.json` is a reduced Spark3 configuration, not a
separate model. It keeps the Spark3 architecture name, three-sliding/one-full
attention schedule, both RoPE profiles, headwise gate, and BF16 execution while
reducing dimensions for a fast check. Synthetic weights, token-ID input,
prefill, and two decode steps avoid downloading a checkpoint or tokenizer. The
generated token IDs are meaningless; success is the final `SPARK3_DUMMY_OK`
line. This does not validate checkpoint tensors, tokenization, logits, or model
quality.

## Serve a real checkpoint

If an accessible checkpoint contains a Spark3 config, weights, tokenizer, and
chat template:

```bash
VLLM_PLUGINS=spark3 vllm serve /models/spark3 \
  --model-impl vllm \
  --enable-auto-tool-choice \
  --tool-call-parser spark
```

`--model-impl vllm` prevents a Transformers fallback from hiding a plugin
registration failure. `spark3` is also accepted as a parser alias.

The native plugin model and config do not require remote model code. Add
`--trust-remote-code` only if a checkpoint's tokenizer or chat template
explicitly requires it and you trust that checkpoint repository.

The public checkpoint referenced by the source PR was unavailable during
qualification. Complete the real-checkpoint gate in
[VERIFICATION.md](VERIFICATION.md#10-complete-the-real-checkpoint-release-gate)
before treating this command as production-qualified.

## Use tool calling

With the server running and a checkpoint whose chat template supports tools:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/models/spark3",
    "messages": [{"role": "user", "content": "Set the count to 42"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "set_state",
        "description": "Set application state",
        "parameters": {
          "type": "object",
          "properties": {"count": {"type": "integer"}},
          "required": ["count"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

The `spark` parser converts Spark3's XML-like output to OpenAI-compatible tool
calls and uses the function JSON Schema to type argument values.

## Upgrade or reinstall the plugin

Rebuild the artifacts, then reinstall the wheel without touching vLLM:

```bash
python -m pip install \
  "$DIST_DIR/vllm_spark3_plugin-0.1.0-py3-none-any.whl" \
  --force-reinstall --no-deps
VLLM_PLUGINS=spark3 python verify.py
```

Restart any vLLM server processes after changing the installed plugin because
registration is process-local.

## Uninstall

```bash
python -m pip uninstall vllm-spark3-plugin
unset VLLM_PLUGINS
```

No vLLM source files need to be restored because the plugin never modifies the
vLLM package.

## Troubleshooting

- `No package metadata was found`: install the plugin, not just its source
  dependencies. Use the editable, wheel, or source-archive command above.
- Spark3 is not in `ModelRegistry`: set `VLLM_PLUGINS=spark3` before starting
  the process and run the discovery probe.
- vLLM selects another implementation: keep `--model-impl vllm` during
  qualification and confirm `verify.py` reports
  `vllm_spark3.model:Spark3ForCausalLM`.
- pip tries to replace vLLM: reinstall the plugin with `--no-deps`; vLLM must be
  installed first.
- An IPC socket path is too long: set `TMPDIR` to a short path such as
  `/tmp/s3`.
- The dummy run warns that no tokenizer is available: this is expected because
  `run_dummy.py` deliberately sets `skip_tokenizer_init=True`.
- The dummy run reports no CUDA or BF16 support: use the CPU-friendly checks or
  select a supported GPU runtime.
- A real checkpoint fails or produces different logits: do not infer support
  from the dummy run; follow the real-checkpoint investigation in
  [VERIFICATION.md](VERIFICATION.md).
