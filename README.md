# vllm-gptneox-plugin

You want to serve GPT-NeoX or Pythia weights on vLLM, and the architecture is not in
vLLM anymore. Install this next to vLLM and it comes back — same model code, same
speed, no fork, no `trust_remote_code`.

> Maintainer docs: [CONTRIBUTING.md](CONTRIBUTING.md) · why it is built this way:
> [DESIGN.md](DESIGN.md)

## What you get

Two pip installs, then vLLM resolves `GPTNeoXForCausalLM` out of this package instead
of its own tree:

```
$ python -m vllm_gptneox_plugin.selfcheck
vllm-gptneox-plugin compatibility report
  installed vLLM      : 0.26.0+cpu
  status              : verified
  last verified build : 0.26.0 (568afb3a1, tested 2026-08-07)
  matched             : 0.26.0
  API surface         : all 21 symbols present
```

```
$ python -c "
from vllm import LLM, SamplingParams
llm = LLM(model='EleutherAI/pythia-70m', max_model_len=256, enforce_eager=True, dtype='float32')
print(llm.generate(['The capital of France is'], SamplingParams(temperature=0.0, max_tokens=12))[0].outputs[0].text)
"
 the capital of the country, and the capital of the country
```

That run is a 70M-parameter checkpoint on a CPU-only aarch64 container. No GPU
anywhere in this README.

## Install in 30 seconds

vLLM first, then the plugin. Pin vLLM to a build this plugin has been tested against
(see [Version locking](#version-locking) for why the pin matters more than usual):

```bash
uv pip install 'vllm==0.26.0+cpu' \
  --extra-index-url https://wheels.vllm.ai/0.26.0/cpu \
  --index-strategy first-index --torch-backend cpu

uv pip install vllm-gptneox-plugin
```

On a GPU box, drop the CPU index and install the ordinary wheel — `pip install
vllm==0.26.0` — then the plugin. The plugin itself contains no compiled code and is
identical on both.

On a bare Debian/Ubuntu image the CPU wheel needs three system packages:

```bash
apt-get install -y libnuma1 g++ python3-dev
```

`libnuma1` is dlopened by `vllm._C`; `g++` and the Python headers are used by the torch
inductor CPU backend, which compiles C++ that `#include`s `Python.h` **even under
`enforce_eager=True`**. Without them you get `ImportError: libnuma.so.1`,
`InvalidCxxCompiler: No working C++ compiler found`, or
`fatal error: Python.h: No such file or directory`. All three were found by running the
install on a clean Ubuntu 24.04 container, not by reasoning about it.

!!! **Do not use `uv run` inside this repo.** Inside a directory with a `pyproject.toml`,
`uv run` re-syncs the environment from that file — which uninstalls the
`vllm==0.26.0+cpu` wheel you just pinned and installs PyPI's CUDA `0.26.0` in its place,
silently. Measured in a clean container: `Uninstalled 8 packages … vllm 0.26.0+cpu →
0.26.0`, after which `vllm._C` is gone and every generation attempt dies with
`RuntimeError: Device string must not be empty`. Use `.venv/bin/python` (or
`uv run --no-sync`) instead. Note the API probe still reports all 21 symbols present in
that broken state — it checks symbols, not that the runtime works.

## Running it before there is a wheel

The entry point in `pyproject.toml` is **install metadata**. `importlib.metadata` reads
`.dist-info`, not your source tree, so a plain checkout on `PYTHONPATH` registers nothing —
measured: `entry points visible: []`, `arch registered: False`, and vLLM then silently
serves the model through its Transformers backend instead of erroring. Entry points cannot
be moved out of packaging config; that is what they are.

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

or on the server: `vllm serve … --model-class-overrides '{"GPTNeoXForCausalLM": "vllm_gptneox_plugin.model:GPTNeoXForCausalLM"}'`.

That is `ModelConfig.model_class_overrides` (`vllm/config/model.py:307`), taking the same
`"module:class"` target as `ModelRegistry.register_model`. vLLM applies it at the single
chokepoint every model resolve passes through, **including inside each worker process** —
verified: the `Applying model_class_overrides` warning appears once in the front end and
again with a `(Worker pid=…)` prefix, and generation matches the installed path exactly.

So there are two paths, and they are for different moments:

| | mechanism | needs install | who sets it |
|---|---|---|---|
| **shipping** | `vllm.general_plugins` entry point | yes (wheel or `-e`) | nobody — `vllm serve` just works |
| **pre-wheel** | `PYTHONPATH` + `--model-class-overrides` | no | you, per run |

vLLM labels the override "for development and debugging purposes only", which is the right
reading: it is the loop you use while writing the model, not the way users install it.

## First successful use

```bash
python -m vllm_gptneox_plugin.selfcheck
```

Exit code 0 and `API surface: all 21 symbols present` means vLLM still exposes every
symbol the model needs. Then serve it:

```bash
vllm serve EleutherAI/pythia-70m --max-model-len 256 --enforce-eager
```

Nothing in that command mentions the plugin. vLLM finds it through the
`vllm.general_plugins` entry point and loads it in every process it spawns.

## The bit that matters: the plugin tells you when vLLM breaks it

This model file imports 21 symbols from vLLM's internals. Those internals are not a
public API and they move. In the twelve months before v0.26.0, upstream's
`gpt_neox.py` was edited 15 times and **not once for a GPT-NeoX reason** — every
change was fallout from a vLLM-wide refactor. Six of them would have broken a copy
living outside the repo:

| Upstream change | What an out-of-tree copy sees |
|---|---|
| `vllm/attention/` deleted (#32064, 151 files) | `ImportError: cannot import name 'Attention'` |
| `rope_scaling` → `rope_parameters` (#28542, 104 files) | wrong config key, silent or crash |
| model protocol methods renamed (#27583, 164 files) | model no longer satisfies the interface |
| `prefix` added to Linear constructors (#31669) | `TypeError` on init |

So this plugin does not trust the pip range. Before anything else it asks the
installed vLLM whether those 21 symbols are still there, and when they are not it says
so in words instead of dying with a stray `ImportError` five frames into engine
startup:

```
  API surface         : BROKEN
    - cannot import vllm.attention: ModuleNotFoundError: No module named 'vllm.attention'

  This is an upstream refactor, not a bug in your setup. Either:
    - install a verified build:  pip install 'vllm==0.26.0' --extra-index-url https://wheels.vllm.ai/0.26.0
    - or re-extract the model against the newer vLLM:
        python tools/extract_from_vllm.py --vllm-ref <tag-or-sha>
```

## Version locking

vLLM shipped **7 minor releases in the 101 days** to 2026-08-07 — one roughly every
two weeks. A `vllm==X.Y.Z` hard pin would be wrong within a fortnight and would make
this plugin uninstallable beside any other plugin. A loose range does not help either,
because the breakages above all land *inside* a satisfied range.

This repo locks in three layers instead:

| Layer | Where | Catches |
|---|---|---|
| `vllm>=0.26.0` | `pyproject.toml` | obviously-too-old installs, at pip time |
| `VERIFIED_BUILDS` | `src/vllm_gptneox_plugin/_compat.py` | "nobody has run the tests on this build" |
| `probe_api_surface()` | same file, run at import | the symbol actually moved |

`VERIFIED_BUILDS` records exact builds the suite was green against, **including
unreleased ones**. An unsubmitted vLLM identifies itself by the git SHA in its version
string — `0.26.1rc1.dev457+gc810e5ee9` — and `https://wheels.vllm.ai/<sha>` will serve
that exact build back to you. After a green run against any build:

```bash
pytest && python -m vllm_gptneox_plugin.selfcheck --record
```

which prints the `VerifiedBuild(...)` line to paste in.

## When this doesn't work

- **vLLM main moves faster than this repo.** Nothing prevents that. The nightly CI leg
  is the mitigation: it runs the API probe against vLLM `main` daily, so drift shows up
  as a red build the morning after, not as a user's bug report months later. vLLM's own
  reference model plugin has no CI and sat pinned at `vllm<=0.24.0` while upstream
  shipped 0.25, 0.26 and 0.27.
- **A silently-skipped plugin does not produce an error — it produces a different
  model.** If the plugin package fails to import, vLLM logs it and moves on (its plugin
  loader catches everything), the architecture never registers, and vLLM resolves
  `GPTNeoXForCausalLM` through its Transformers backend instead. Measured here: one INFO
  line, `Resolved architecture: TransformersForCausalLM`, then normal-looking output from
  a slower implementation. The defence is that this package imports only stdlib and
  `packaging` — no vLLM, no torch — so an upstream refactor cannot stop it loading and
  reporting. If you need certainty, `python -m vllm_gptneox_plugin.selfcheck` before
  serving, and check the startup log says `Resolved architecture: GPTNeoXForCausalLM`.
- **This plugin ships no kernels — but that is a choice, not a limit.** GPT-NeoX composes
  vLLM's stock layers, so this package is pure Python. A plugin that needs more can go
  much further than this one does: `Attention(..., attn_backend=MyBackend)` takes an
  out-of-tree attention backend as a plain constructor argument, `AttentionLayerBase` lets
  you add a wholly novel attention-like layer, `@register_kv_cache_spec` adds a KV layout,
  and `direct_register_custom_op` ships real Triton/CUDA kernels. What still needs an
  upstream PR is changing a *shared* layer's semantics, and wiring MTP/speculative decoding
  into `config/speculative.py`'s hard-coded `model_type` chain.
- **No Linux CPU nightly wheel.** `https://wheels.vllm.ai/nightly/cpu` currently
  publishes only a macOS arm64 wheel, so the nightly CI leg installs the manylinux CUDA
  wheel with CPU torch and runs the import-level probe only. Released versions do have
  Linux CPU wheels (`https://wheels.vllm.ai/0.26.0/cpu`).
- **`VLLM_PLUGINS` is an allowlist of names, not a switch.** `VLLM_PLUGINS=gptneox`
  loads only this plugin. Unset loads everything. `VLLM_PLUGINS=""` loads nothing.
  `VLLM_PLUGINS=all` loads *nothing*, because no plugin is named `all`.
- **The plugin defers to vLLM by default.** While vLLM still ships
  `GPTNeoXForCausalLM` in tree, installing this changes nothing — it logs that it stood
  down. Set `GPTNEOX_PLUGIN_OVERRIDE=1` to take over. That default exists so
  installing a plugin can never silently swap out the implementation serving your model.

## Troubleshooting

**`ValueError: Model architectures ['GPTNeoXForCausalLM'] are not supported`**
The plugin is not installed in the same environment as vLLM, or its entry point is
missing. Check the group name — it is `vllm.general_plugins`, not `vllm.plugins`:

```bash
python -c "from importlib.metadata import entry_points; print([(e.name, e.value) for e in entry_points(group='vllm.general_plugins')])"
```

You should see `('gptneox', 'vllm_gptneox_plugin:register')`.

**vLLM logs `is already supported by vLLM ... in tree`**
Working as intended. Set `GPTNEOX_PLUGIN_OVERRIDE=1` if you want this copy to win.

**`ImportError: libnuma.so.1`** — `apt-get install -y libnuma1`.

**`InvalidCxxCompiler: No working C++ compiler found`** — `apt-get install -y g++`.

**`fatal error: Python.h: No such file or directory`** — `apt-get install -y python3-dev`.

**`RuntimeError: Device string must not be empty`**
Your vLLM is no longer the CPU build. Check it:

```bash
pip show vllm | grep Version     # want 0.26.0+cpu, not 0.26.0
```

If the `+cpu` is gone, something re-resolved your environment — most often `uv run` inside
this repo. Reinstall the CPU wheel and use `.venv/bin/python`.

**Compatibility report says `untested`**
Your vLLM is newer than anything in `VERIFIED_BUILDS`. The model will still load if the
probe passes. Run `pytest` to confirm numerics, then `--record` it.

## Project layout

```
src/vllm_gptneox_plugin/
  __init__.py     register() — the entry point vLLM calls in every process
  _compat.py      version lock: verified builds + the 21-symbol API probe
  model.py        guarded import; turns an upstream refactor into a legible error
  gpt_neox.py     the model, extracted from vLLM v0.26.0
tools/
  extract_from_vllm.py   re-extract the model, or --check the copy is honest
tests/
  test_api_surface.py    fast, no weights — what nightly CI runs
  test_registration.py   does vLLM actually pick this up
  test_generate.py       real tokens, and byte-equality with the in-tree model
```

`gpt_neox.py` is upstream's file with exactly two edits — the package-relative imports
made absolute — and CI proves it:

```bash
$ python tools/extract_from_vllm.py --vllm-ref v0.26.0 --vllm-repo /path/to/vllm --check
check: OK — gpt_neox.py is vllm/model_executor/models/gpt_neox.py @ v0.26.0 plus 2 import rewrite(s), nothing else.
```

## License

Apache-2.0, matching vLLM. `gpt_neox.py` retains its upstream copyright headers; it is
vLLM's code, adapted in turn from Hugging Face's `modeling_gpt_neox.py`.
