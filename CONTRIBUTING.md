# Contributing

Changes should preserve the central invariant: Spark3 support belongs entirely
to this installed plugin, and vLLM remains an unmodified dependency.

## Development setup

Use Python 3.10–3.14 with the declared `vllm>=0.26,<0.28` range. The exact
verified versions are recorded in [VERIFICATION.md](VERIFICATION.md):

```bash
python -m venv .venv
source .venv/bin/activate
# Install the platform-appropriate vLLM build first.
python -m pip install -e . --no-deps
python -m pip install "pytest>=8,<10" "ruff>=0.12,<1" build twine
python -m pip check
```

Run before submitting a change:

```bash
ruff check src tests run_dummy.py verify.py verify_dist.py
ruff format --check src tests run_dummy.py verify.py verify_dist.py
VLLM_PLUGINS=spark3 python -m pytest -q
VLLM_PLUGINS=spark3 python verify.py
python -m build
twine check dist/*
python verify_dist.py dist
```

Run `VLLM_PLUGINS=spark3 python run_dummy.py` on a BF16-capable supported GPU
when changing the model, config, loader, packaging, or supported vLLM range.

## Where code belongs

- `registration.py`: only collision-safe registry wiring. Keep model and parser
  implementation imports lazy.
- `config.py`: serialized checkpoint semantics and validation.
- `model.py`: native vLLM model composition and weight mapping.
- `tool_parser.py`: Spark3-specific XML and schema-typing behavior.
- `spark3_dummy_model/config.json`: deterministic checkpoint-free Spark3
  engine fixture.
- `verify_dist.py`: wheel/source-archive package allowlist.
- `tests/`: CPU contracts and source/installed plugin boundaries.
- `USAGE.md`: copy-paste commands for user installation and serving scenarios.
- `PR_COMPARISON.md`: evidence-backed mapping to PR #53373; update it when the
  upstream PR or adaptation changes.

Do not add platform directories or custom operators unless Spark3 introduces
math that stock vLLM cannot express. Do not copy files into a `vllm/` namespace
inside this distribution.

## Expected tests by change type

Config changes need invalid cases plus `to_dict`/`from_dict` and `AutoConfig`
round trips. Registration changes need fresh-process laziness, repeated calls,
disabled/enabled allowlists, exact owners, and collision tests.

Model or loader changes need exact source names, shard IDs, sentinel loading,
returned loaded-name sets, PP tied/untied construction, TP constraints, model
inspection, and a dummy engine run. A new checkpoint naming claim also needs a
real artifact manifest and reference-logit comparison.

Parser changes need no-tools/none/required/named choices, Chat and Responses
requests, type coercion, malformed/unknown/duplicate calls, normal content,
multiple calls, every split boundary, character chunks, and end-of-stream
flush behavior. Never fix malformed model output by executing a guess.

Version-range changes require the full matrix in
[VERIFICATION.md](VERIFICATION.md): CPU contracts at both boundaries and the
wheel/source-archive GPU cells for each stable boundary plus a commit-pinned
nightly image. Successful imports alone are not compatibility evidence.

## Pull-request notes

Include:

- the exact vLLM version or source SHA;
- commands run and whether each used CPU or GPU execution;
- checkpoint revision, if any;
- loaded/missing/unexpected weight summary for checkpoint changes;
- reference-logit tolerance and result, if any;
- parallelism, dtype, and quantization combinations actually exercised; and
- remaining unsupported or blocked cases.

Keep claims narrower than the evidence. In particular, dummy weights do not
prove checkpoint compatibility, model quality, context length, or
quantization.
