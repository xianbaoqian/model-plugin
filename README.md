# vllm-gptneox-plugin

You want to serve GPT-NeoX or Pythia weights on vLLM, and the architecture is not in vLLM
anymore. Install this next to vLLM and it comes back — same model code, same speed, no
fork, no `trust_remote_code`.

> Maintainer docs: [CONTRIBUTING.md](CONTRIBUTING.md) · why it is built this way:
> [DESIGN.md](DESIGN.md)

## What you get

Two pip installs, then vLLM resolves `GPTNeoXForCausalLM` out of this package instead of
its own tree:

```
$ python -c "
from vllm import LLM, SamplingParams
llm = LLM(model='EleutherAI/pythia-70m', max_model_len=256, enforce_eager=True, dtype='float32')
print(llm.generate(['The capital of France is'], SamplingParams(temperature=0.0, max_tokens=12))[0].outputs[0].text)
"
 the capital of the country, and the capital of the country
```

That run is a 70M-parameter checkpoint on a CPU-only container. The same suite also passes
on 4× NVIDIA GB300 (sm_103), including tensor parallelism.

## Install in 30 seconds

vLLM first, then the plugin:

```bash
uv pip install 'vllm==0.26.0+cpu' \
  --extra-index-url https://wheels.vllm.ai/0.26.0/cpu \
  --index-strategy first-index --torch-backend cpu

uv pip install vllm-gptneox-plugin
```

On a GPU box, drop the CPU index and install the ordinary wheel — `pip install
vllm==0.26.0` — then the plugin. This package contains no compiled code and is identical
on both.

On a bare Debian/Ubuntu image the CPU wheel needs three system packages:

```bash
apt-get install -y libnuma1 g++ python3-dev
```

`libnuma1` is dlopened by `vllm._C`; `g++` and the Python headers are used by the torch
inductor CPU backend, which compiles C++ that `#include`s `Python.h` **even under
`enforce_eager=True`**. Without them you get `ImportError: libnuma.so.1`,
`InvalidCxxCompiler: No working C++ compiler found`, or `fatal error: Python.h: No such
file or directory`. All three were found by running this install on a clean Ubuntu 24.04
container, not by reasoning about it.

!!! **Do not use `uv run` inside this repo.** In a directory with a `pyproject.toml`, `uv
run` re-syncs the environment from that file — uninstalling the `vllm==0.26.0+cpu` wheel
you just pinned and installing PyPI's CUDA build in its place, silently. Measured:
`Uninstalled 8 packages … 0.26.0+cpu → 0.26.0`, after which `vllm._C` is gone and every
generation dies with `RuntimeError: Device string must not be empty`. Use
`.venv/bin/python`, or `uv run --no-sync`.

## First successful use

```bash
vllm serve EleutherAI/pythia-70m --max-model-len 256 --enforce-eager
```

Nothing in that command mentions the plugin. vLLM finds it through the
`vllm.general_plugins` entry point and loads it in every process it spawns. Check the
startup log says `Resolved architecture: GPTNeoXForCausalLM` — see the first bullet under
"When this doesn't work" for why that line matters.

## Running it before there is a wheel

The entry point in `pyproject.toml` is **install metadata**. `importlib.metadata` reads
`.dist-info`, not your source tree, so a plain checkout on `PYTHONPATH` registers nothing —
measured: `entry points visible: []`, `arch registered: False`. Entry points cannot be
moved out of packaging config; that is what they are.

You do not need them to develop, though. vLLM has a first-class escape hatch:

```bash
PYTHONPATH=src python -c "
from vllm import LLM, SamplingParams
llm = LLM(model='EleutherAI/pythia-70m', max_model_len=256, enforce_eager=True,
          model_class_overrides={'GPTNeoXForCausalLM':
                                 'vllm_gptneox_plugin.model:GPTNeoXForCausalLM'})
print(llm.generate(['The capital of France is'],
                   SamplingParams(temperature=0.0, max_tokens=12))[0].outputs[0].text)"
```

or on the server: `vllm serve … --model-class-overrides '{"GPTNeoXForCausalLM":
"vllm_gptneox_plugin.model:GPTNeoXForCausalLM"}'`.

That is `ModelConfig.model_class_overrides` (`vllm/config/model.py:307`), taking the same
`"module:class"` target as `ModelRegistry.register_model`. vLLM applies it at the single
chokepoint every model resolve passes through, **including inside each worker** — verified:
the `Applying model_class_overrides` warning appears once in the front end and again with a
`(Worker pid=…)` prefix, and output matches the installed path exactly.

| | mechanism | needs install | who sets it |
|---|---|---|---|
| **shipping** | `vllm.general_plugins` entry point | yes | nobody — `vllm serve` just works |
| **pre-wheel** | `PYTHONPATH` + `--model-class-overrides` | no | you, per run |

vLLM labels the override "for development and debugging purposes only", which is the right
reading: it is the loop you use while writing the model, not how users install it.

## Why this repo is mostly not code

The model is a **verbatim copy** of vLLM's `gpt_neox.py`, with exactly two edits — the
package-relative imports made absolute — and CI proves it:

```bash
$ python tools/extract_from_vllm.py --vllm-ref v0.26.0 --check
check: OK — gpt_neox.py is vllm/model_executor/models/gpt_neox.py @ v0.26.0 plus 2 import rewrite(s), nothing else.
```

That property is the whole maintenance strategy. vLLM ships a minor release every ~14 days
and its model-facing internals are not a public API: in the twelve months before v0.26.0,
upstream's `gpt_neox.py` was edited 15 times and **not once for a GPT-NeoX reason** — every
change was fallout from a vLLM-wide refactor (`vllm/attention/` deleted, `rope_scaling` →
`rope_parameters`, model-protocol methods renamed). Because this copy is provably
unmodified, upgrading is a **re-extraction, not a merge**.

When an upstream refactor does break the import, the error says so instead of surfacing as
a bare `ImportError` five frames into engine startup:

```
ImportError: vllm-gptneox-plugin could not import its model against vLLM 0.27.0.

  ImportError: cannot import name 'Attention' from 'vllm.model_executor.layers.attention'

This is most likely an upstream refactor, not a broken install: … Last version whose tests
were green here: 0.26.0 (568afb3a1, 2026-08-08). Either install that version, or re-extract
the model against the newer one:
    python tools/extract_from_vllm.py --vllm-ref <tag-or-sha>
```

## When this doesn't work

- **A silently-skipped plugin does not error — it gives you a different model.** If this
  package failed to import, vLLM would log it and move on (its loader catches everything),
  the architecture would never register, and vLLM would resolve `GPTNeoXForCausalLM`
  through its Transformers backend instead. Measured: one INFO line, `Resolved
  architecture: TransformersForCausalLM`, then normal-looking output from a slower
  implementation. The defence is that `__init__.py` imports only stdlib — no vLLM, no
  torch — so an upstream refactor cannot stop it loading.
- **This plugin ships no kernels — a choice, not a limit.** GPT-NeoX composes vLLM's stock
  layers. A plugin that needs more can go further: `Attention(..., attn_backend=…)` takes
  an out-of-tree backend, `AttentionLayerBase` adds a novel attention-like layer,
  `@register_kv_cache_spec` adds a KV layout, `direct_register_custom_op(target_lib=…)`
  ships real Triton/CUDA kernels **in your own torch namespace** (reuse `vllm::` and
  `torch.library` raises on the duplicate). What still needs an upstream PR is changing a
  *shared* layer's semantics, and MTP/speculative wiring in `config/speculative.py`.
- **`VLLM_PLUGINS` is an allowlist of names, not a switch.** `VLLM_PLUGINS=gptneox` loads
  only this plugin. Unset loads everything. `VLLM_PLUGINS=""` loads nothing. `VLLM_PLUGINS=all`
  loads *nothing*, because no plugin is named `all`. It is also **global across five of
  vLLM's six plugin groups**, so naming one plugin silently disables the others.
- **The plugin defers to vLLM by default.** While vLLM still ships `GPTNeoXForCausalLM` in
  tree, installing this changes nothing — it logs that it stood down. Set
  `GPTNEOX_PLUGIN_OVERRIDE=1` to take over.
- **No Linux CPU nightly wheel.** `https://wheels.vllm.ai/nightly/cpu` publishes only a
  macOS arm64 build, so the nightly CI leg installs the manylinux CUDA wheel with CPU torch
  and runs import-level tests only. Released versions do have Linux CPU wheels.

## Troubleshooting

**`ValueError: Model architectures ['GPTNeoXForCausalLM'] are not supported`**
The plugin is not installed in the same environment as vLLM. Check the group name — it is
`vllm.general_plugins`, not `vllm.plugins`:

```bash
python -c "from importlib.metadata import entry_points; print([(e.name, e.value) for e in entry_points(group='vllm.general_plugins')])"
```

**vLLM logs `is already supported in tree; standing down`** — working as intended. Set
`GPTNEOX_PLUGIN_OVERRIDE=1`.

**`ImportError: libnuma.so.1`** — `apt-get install -y libnuma1`.

**`InvalidCxxCompiler`** — `apt-get install -y g++`.

**`fatal error: Python.h`** — `apt-get install -y python3-dev`.

**`RuntimeError: Device string must not be empty`** — your vLLM is no longer the CPU build.
`pip show vllm | grep Version` should say `0.26.0+cpu`. If the `+cpu` is gone, something
re-resolved your environment — most often `uv run` inside this repo.

## Project layout

```
src/vllm_gptneox_plugin/
  __init__.py     register() — the entry point vLLM calls in every process
  model.py        guarded import; turns an upstream refactor into a legible error
  gpt_neox.py     the model, extracted verbatim from vLLM v0.26.0
tools/
  extract_from_vllm.py   re-extract, or --check that the copy is still honest
tests/
  test_plugin.py  the contract, then real generation on EleutherAI/pythia-70m
```

The plugin itself is **113 lines** (`__init__.py` + `model.py`). `gpt_neox.py` is
upstream's 330 lines, unmodified. The remaining ~480 are the extraction tool and the tests
— i.e. the machinery for keeping the copy honest costs four times the integration it
protects, which is the honest shape of out-of-tree model ownership.

## License

Apache-2.0, matching vLLM. `gpt_neox.py` retains its upstream copyright headers; it is
vLLM's code, adapted in turn from Hugging Face's `modeling_gpt_neox.py`.
