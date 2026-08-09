# Design notes

Why this repo is shaped the way it is. Users want [README.md](README.md); this is for
whoever maintains it, or copies it as a template for another model.

## The problem this repo is a test of

vLLM cannot review new model contributions as fast as models arrive: 86 new model files
landed in `vllm/model_executor/models/` in the six months to 2026-08-07, and 787 commits
touched that directory. The proposal is to hand model ownership back to model authors —
one model, one repo, registered through the `vllm.general_plugins` entry point.

The mechanism for that already exists and works. This repo proves it end to end. The
open question was never "can it be done"; it is "does the copy stay correct". Everything
below is aimed at that second question.

## The number that drives every decision here

`vllm/model_executor/models/gpt_neox.py`, upstream, over the twelve months to v0.26.0:

- 15 commits
- **0** of them for a GPT-NeoX reason
- 6 that would break a copy living outside the repo

The commits are things like *"[5/N][Attention] Finish eliminating `vllm/attention`
folder"* (151 files), *"Rename clashing method names for vLLM model protocol"* (164
files), *"Update `rope_scaling` to `rope_parameters`"* (104 files). Inside vLLM these are
cheap: one author runs one sweep, CI checks all 290 models at once, done. Outside vLLM
the same sweep becomes N repos that each break silently.

So moving a model out of tree does not delete that maintenance cost. It converts an
atomic, CI-verified, one-author edit into distributed, uncoordinated, silent breakage.
The only way an out-of-tree model survives is if it **detects** that breakage
automatically and cheaply. That is what this repo is built around.

## The version lock is the pip pin, and nothing else

`dependencies = ["vllm>=0.26.0"]` in `pyproject.toml`. That is the whole enforceable lock,
and it is deliberately a floor rather than a cap: an `==` pin takes the version choice away
from the operator, who may want a newer vLLM for an unrelated fix, and it would be stale
within two weeks anyway — vLLM shipped 7 minor releases in the 101 days to 2026-08-07.
Capping buys nothing when the breakages land *inside* the range.

Nothing else in this repo checks versions, and that is a correction, not an omission.
This plugin previously carried a 302-line `_compat.py` implementing a "three-layer lock":
a hand-maintained table of the 21 vLLM symbols the model imports, a probe that imported
them one at a time, and a `VERIFIED_BUILDS` table. Three things killed it:

1. **The probe was a reimplementation of `import`.** `from vllm…attention import Attention`
   already raises `ImportError: cannot import name 'Attention' from …`, naming the symbol
   and the module. The table restated information that lives in the model file, and a test
   existed only to keep the restatement in sync.
2. **It gave a false green when it mattered.** During a clean-room run where `uv run` had
   swapped the CPU wheel for the CUDA one and nothing could generate, the probe reported
   `API surface: all 21 symbols present`. It verified that names resolve — never the thing
   at risk.
3. **`VERIFIED_BUILDS` could not grow.** Its own rule — record only after a green
   `pytest` — had no automated path to satisfy it, so the table sat at one row while the
   thing it claimed to track moved every fortnight. A ledger nobody can append to is
   decoration. (CI now runs the full suite against nightly, so the *information* it wanted
   exists — as a CI log, which is where a record of "what was green when" belongs.)

What survives is one string, `TESTED_VLLM`, used solely to make the import error in
`model.py` actionable. The detector is not a probe; it is **CI running the real tests
against vLLM main every morning**, which is the one variable that separated
`vllm-gguf-plugin` (healthy, upstream CI) from `bart-plugin` (three minors stale, none).

## Why `register()` does almost nothing

vLLM calls plugin entry points in **every** process it creates — API server, engine
core, and each TP/PP worker — and its own docs warn that eagerly importing a model that
touches CUDA yields `Cannot re-initialize CUDA in forked subprocess`.

So `register()` does one thing: `ModelRegistry.register_model(arch, "module:class")`. The
string form makes vLLM store a `_LazyRegisteredModel` and import it later, in the process
that will actually build the model. `test_register_does_not_import_the_model` asserts
`vllm_gptneox_plugin.gpt_neox` is absent from `sys.modules` afterwards.

`__init__.py` also imports only stdlib, and that is load-bearing for a second reason:
`load_plugins_by_group` wraps the entry-point import in a bare `except Exception` and only
logs, so a module that fails to import is skipped **without raising** — an
18-line traceback goes to the log and startup continues, after which vLLM resolves the
architecture through its Transformers backend and serves a different, slower model. Nothing
downstream fails, which is what makes it dangerous.

## Why the plugin stands down by default

`ModelRegistry.register_model` overwrites silently — it logs at `debug` and replaces the
entry. A plugin that grabbed `GPTNeoXForCausalLM` on install would change which code
serves a user's model without telling them, and the failure mode (subtly different
numerics from a version-skewed copy) is nasty.

So the default is to yield to vLLM whenever the architecture is still in tree, log that
it did, and take over only under `GPTNEOX_PLUGIN_OVERRIDE=1`. Once vLLM drops the
architecture there is no conflict and the plugin serves it unconditionally — that path is
tested by popping the arch from the registry before loading plugins, which is exactly
what upstream removal leaves behind.

## Why the model file is byte-identical to upstream

`tools/extract_from_vllm.py --check` re-fetches upstream's file, applies the two import
rewrites, and diffs. Keeping the copy provably unmodified means:

- upgrading to a newer vLLM is a re-extraction, not a merge
- `test_plugin_generates_and_matches_the_in_tree_model` comparing against the in-tree model
  is a real check, not a tautology
- nobody can quietly "fix" the model here and diverge from upstream without CI noticing

The moment someone needs a local change, that property is gone and the repo needs a
different story — a patch series against a pinned upstream, most likely.

## Known gaps

- **No PyPI release.** vLLM's own reference model plugin (`vllm-bart-plugin`) is 404 on
  PyPI too, so the advertised "two pip installs" is currently "one pip install and one
  git clone" for every model plugin that exists.
- **Unreleased vLLM cannot be a dependency.** PyPI carries 93 `vllm` releases and zero
  with `rc`, `dev`, or a local segment — vLLM's release CI excludes them on purpose.
  Depending on a specific unsubmitted build is only expressible out of band, via
  `https://wheels.vllm.ai/<sha>` — so "which nightly did this work on" can only ever be a
  note in `TESTED_VLLM` and a CI log, never something pip enforces.
- **A signature change that still imports is only caught by generation.** `get_rope`
  losing a keyword argument imports fine and fails at runtime. Both CI legs now run the
  `weights` tests — `https://wheels.vllm.ai/nightly/cpu` publishes manylinux wheels, so the
  nightly leg gets a real CPU build — which is the difference between a drift detector that
  sees import breakage and one that sees behaviour changes too.
- **No test harness to borrow.** vLLM's wheel ships no `tests/`, no `vllm.testing`, and
  no `pytest11` plugin, so every plugin repo writes its own. The tests here are
  deliberately small enough to copy wholesale into the next model's repo.
- **This model is the easy case.** GPT-NeoX is a plain decoder-only model that imports no
  sibling model file. **53%** of vLLM's registry-listed model modules import another
  model's code (measured at v0.26.0 by AST over 211 files), and those cannot be
  extracted independently at all.
- **This plugin uses one of the six plugin hooks.** It registers a model and stops there.
  A plugin can also ship its own attention backend, KV-cache spec, kernels, quantization
  method, tool-call parser, chat template, logits processor and HTTP routes — the six entry-point groups are
  `vllm.general_plugins`, `vllm.platform_plugins`, `vllm.io_processor_plugins`,
  `vllm.stat_logger_plugins`, `vllm.endpoint_plugins` (`vllm/plugins/__init__.py:18-30`)
  and `vllm.logits_processors` (`vllm/v1/sample/logits_processor/__init__.py:48`). Nothing here is doing that because GPT-NeoX
  needs none of it; do not read this repo's narrowness as the ceiling.
