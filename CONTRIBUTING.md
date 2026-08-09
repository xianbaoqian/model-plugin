# Contributing

## Set up

Everything here runs on CPU. You do not need a GPU to develop or test this plugin.

```bash
uv venv --python 3.12
uv pip install 'vllm==0.26.0+cpu' \
  --extra-index-url https://wheels.vllm.ai/0.26.0/cpu \
  --index-strategy first-index --torch-backend cpu
uv pip install -e '.[test]'
sudo apt-get install -y libnuma1 g++ python3-dev   # Debian/Ubuntu; see README for why
```

**You do not have to install this to run it.** `pip install -e .` is convenient but still
an install — it writes `.dist-info`, which is what makes the entry point visible. For a
plain checkout, skip packaging (see README §"Running it before there is a wheel"):

```bash
PYTHONPATH=src python -m pytest -q -m "not weights"
```

A stale `src/*.egg-info` from a previous editable install *also* makes the entry point
resolve from source, so delete it before testing the no-install path or you will fool
yourself, as I did.

**Run everything through `.venv/bin/python`, never `uv run`.** In a directory with a
`pyproject.toml`, `uv run` re-syncs from it and silently replaces the pinned
`vllm==0.26.0+cpu` wheel with PyPI's CUDA build, after which nothing generates.

## Test

```bash
pytest -q -m "not weights"   # ~60 s, no downloads — what nightly CI runs
pytest -q                    # adds real generation on EleutherAI/pythia-70m
```

Each test corresponds to a failure that was actually observed, not a hypothetical; if you
add one, hold it to that bar.

The suite runs against a **private, empty vLLM cache** (session fixture
`_isolated_vllm_cache`), because vLLM memoises `_ModelInfo` to
`$VLLM_CACHE_ROOT/modelinfos/<module>-<class>.json` and a stale entry can let a test pass
against a model it is not actually loading. You do not have to remember this — but before
believing any *manual* result, start from a clean slate:

```bash
rm -rf ~/.cache/vllm                                       # vLLM model-info cache
find . -name __pycache__ -type d -prune -exec rm -rf {} +
find . -name '*.egg-info' -type d -prune -exec rm -rf {} + # also masks the no-install path
rm -rf .pytest_cache
```

Two of those bit this repo for real. A stale `*.egg-info` made the "works from pure source"
check pass when it should have failed — `importlib.metadata` reads `.egg-info` as
distribution metadata, so the entry point resolved from a build artefact. And renaming the
registered target from `vllm_gptneox_plugin.model` to `vllm_gptneox_plugin` orphaned a
`vllm_gptneox_plugin-model-*.json` cache entry that sat there describing a target that no
longer exists.

## The routine that keeps this repo alive

vLLM ships a minor release roughly every 14 days and its model-facing internals are not a
public API. The job is not writing code — it is noticing breakage early and re-extracting.

**When nightly CI goes red**, upstream moved something the model imports:

```bash
python tools/extract_from_vllm.py --vllm-ref main       # re-extract
pytest                                                  # prove it still works
```

Then bump `TESTED_VLLM` in `src/vllm_gptneox_plugin/__init__.py` and `PINNED_VLLM` in
`.github/workflows/ci.yml` to the version you just went green on.

**When a new vLLM release lands**, same thing with `--vllm-ref vX.Y.Z`.

## Rules for this repo

- **`gpt_neox.py` is not editable.** It must stay byte-identical to upstream apart from the
  two import rewrites; `tools/extract_from_vllm.py --check` enforces it in CI, and
  `pyproject.toml` excludes it from ruff — `ruff check --fix` re-sorted its imports once
  and broke the property immediately. To change model behaviour, change it upstream and
  re-extract.
- **No `VLLM_`-prefixed environment variables.** `vllm/envs.py::validate_environ` flags
  every unknown one; there is a test.
- **Nothing new gets imported from vLLM without a reason.** Every symbol added is another
  thing that can move underneath us.
- **`__init__.py` imports only stdlib.** If it ever raises, vLLM skips the plugin silently
  and serves the model through its Transformers backend instead — no error, wrong model.

## Using this repo as a template for another model

The machinery is model-agnostic; four things are model-specific.

1. Pick a model whose file imports no sibling model file — 64% of vLLM's flat-tier model
   files qualify, and `from .llama import ...` means it does not. For a model under
   `vllm/models/<name>/` the whole directory lifts out, but you must give it **its own
   torch operator namespace** via `direct_register_custom_op(target_lib=…)`, or
   `torch.library` will raise on the duplicate `vllm::` op.
2. `python tools/extract_from_vllm.py --vllm-ref vX.Y.Z --upstream-path vllm/model_executor/models/<model>.py --out src/<pkg>/<model>.py`
3. Update `ARCHITECTURE` / `MODEL_TARGET` in `__init__.py` and the entry point in
   `pyproject.toml`.
4. Point the generation test at the checkpoint vLLM's own `tests/models/registry.py` names
   for that architecture — it is the one upstream tests against.

## What was deliberately left out

An earlier version carried a 302-line `_compat.py`: a hand-maintained table of the 21
vLLM symbols the model imports, a probe that imported them one at a time, a
`VERIFIED_BUILDS` table, and a `selfcheck` CLI. It was removed, and it is worth knowing why
before reintroducing it.

The probe was a reimplementation of the `import` statement, kept in sync with the real
imports by a test — and it reported "all 21 symbols present" during a run where the wrong
wheel was installed and nothing could generate. It verified that names resolve, which was
never the thing at risk. `VERIFIED_BUILDS` was structurally stuck at one row, because the
rule that governed it ("record only after a green pytest") cannot be met by the nightly leg,
which cannot generate. And most bugs that apparatus caught were bugs *in* that apparatus.

What replaced all of it: the pip pin (which is the version lock), one `TESTED_VLLM` string
used to make the import error actionable, and tests that run the model.
