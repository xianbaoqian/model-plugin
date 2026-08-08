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

**You do not have to install this to run it.** `pip install -e .` is convenient but it is
still an install — it writes `.dist-info` so the entry point becomes visible. For a plain
checkout, skip packaging entirely:

```bash
PYTHONPATH=src python -m pytest -q -m "not weights"   # unit tests need no entry point
PYTHONPATH=src python -c "...LLM(..., model_class_overrides={'GPTNeoXForCausalLM': 'vllm_gptneox_plugin.model:GPTNeoXForCausalLM'})"
```

See README §"Running it before there is a wheel". Note that a stale `src/*.egg-info` left
by a previous editable install *also* makes the entry point resolve from source — so if you
are testing the no-install path, remove it first or you will fool yourself, as I did.

**Run everything through `.venv/bin/python`, never `uv run`.** In a directory with a
`pyproject.toml`, `uv run` re-syncs from that file and silently replaces the pinned
`vllm==0.26.0+cpu` wheel with PyPI's CUDA build, after which nothing generates. This is
worth internalising rather than working around: the whole version-lock story in
`_compat.py` can be undone by the package manager, without a warning, in one command.

## Test

```bash
pytest -m "not weights"   # ~40 s, no downloads — what nightly CI runs
pytest                    # adds real generation on EleutherAI/pythia-70m (~95 s)
```

Both were green at the time of writing: 14 passed for the fast set, 2 passed for
`weights`, against `vllm==0.26.0+cpu` on aarch64 Linux.

## The routine that keeps this repo alive

vLLM ships a minor release roughly every 14 days and its model-facing internals are not
a public API. The job is not to write code; it is to notice breakage early and re-extract.

**When nightly CI goes red** (it will), it means upstream moved a symbol the model
imports:

```bash
# 1. see what moved
python -m vllm_gptneox_plugin.selfcheck

# 2. re-extract against the newer vLLM
python tools/extract_from_vllm.py --vllm-ref main

# 3. refresh the probe list if the imports changed
python tools/extract_from_vllm.py --vllm-ref main --print-api
#    paste into REQUIRED_VLLM_API in src/vllm_gptneox_plugin/_compat.py
#    tests/test_api_surface.py fails if you skip this

# 4. prove it still works, then record the build
pytest
python -m vllm_gptneox_plugin.selfcheck --record
#    paste the VerifiedBuild(...) line into VERIFIED_BUILDS in _compat.py
```

**When a new vLLM release lands**, do the same with `--vllm-ref vX.Y.Z`, and bump
`PINNED_VLLM` in `.github/workflows/ci.yml` to match the newest verified build.

## Recording an unreleased build

`--record` reads the version string, so for a nightly it can only see the short SHA that
setuptools-scm embeds (`0.26.1rc1.dev457+gc810e5ee9` → `c810e5ee9`). `wheels.vllm.ai`
wants the full 40-char SHA, and `test_verified_builds_table_is_well_formed` enforces it:

```bash
git -C /path/to/vllm rev-parse c810e5ee9
python -m vllm_gptneox_plugin.selfcheck --record --commit <full-sha>
```

## Rules for this repo

- **`gpt_neox.py` is not editable.** It must stay byte-identical to upstream apart from
  the two import rewrites; `tools/extract_from_vllm.py --check` enforces it in CI. To
  change model behaviour, change it upstream and re-extract.
- **`REQUIRED_VLLM_API` is not hand-maintained.** Generate it with `--print-api`.
- **`VERIFIED_BUILDS` is append-only**, and only after a green `pytest`. A row that was
  never tested makes the version lock lie, which is worse than having no lock.
- **Nothing new gets imported from vLLM without a reason.** Every symbol added there is
  another thing that can move underneath us.

## Using this repo as a template for another model

The plugin machinery is model-agnostic; only four things are model-specific.

1. Pick a model whose file imports no sibling model file — 64% of vLLM's model files
   qualify, and `from .llama import ...` means it does not.
2. `python tools/extract_from_vllm.py --vllm-ref vX.Y.Z --upstream-path vllm/model_executor/models/<model>.py --out src/<pkg>/<model>.py`
3. Update `MODEL_ARCHITECTURES` and `REQUIRED_VLLM_API` in `_compat.py`, and the entry
   point in `pyproject.toml`.
4. Point `tests/test_generate.py` at the checkpoint vLLM's own `tests/models/registry.py`
   names for that architecture — it is the one upstream tests against.

The tests are written to be copied. They assert on the plugin contract, not on GPT-NeoX.
