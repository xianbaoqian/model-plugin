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

## Three layers of version lock, because one is not enough

| Layer | Mechanism | Catches | Misses |
|---|---|---|---|
| `vllm>=0.26.0` | pip metadata | grossly old installs | everything that breaks inside the range — which is all of it |
| `VERIFIED_BUILDS` | table in `_compat.py` | "nobody ran the tests on this build" | nothing, but it only warns |
| `probe_api_surface()` | 21 import checks | the symbol actually moved | signature changes that still import |

The pip layer is deliberately weak. An `==` pin makes the plugin uninstallable next to
any other plugin, and would be stale within two weeks — vLLM shipped 7 minor releases in
the 101 days to 2026-08-07. Capping the range buys nothing when the breakages land
inside it.

The probe is the layer that earns its keep, and it is honest about its limit: it proves
symbols still *exist*, not that they still *mean the same thing*. `get_rope` losing a
keyword argument imports fine and fails later. Only the `weights` tests catch that,
which is why the pinned CI job runs them.

## Why `register()` does almost nothing

vLLM calls plugin entry points in **every** process it creates — API server, engine
core, and each TP/PP worker — and its own docs warn that eagerly importing a model that
touches CUDA yields `Cannot re-initialize CUDA in forked subprocess`.

So `register()` does two cheap things: a pure-string version classification that imports
nothing, and `ModelRegistry.register_model(arch, "module:class")`. The string form makes
vLLM store a `_LazyRegisteredModel` and import it later, in the process that will
actually build the model. `tests/test_registration.py::test_registration_is_lazy_and_does_not_import_the_model`
asserts `vllm_gptneox_plugin.gpt_neox` is absent from `sys.modules` afterwards.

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
- `test_plugin_output_matches_in_tree_implementation` comparing against the in-tree model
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
  `https://wheels.vllm.ai/<sha>`. `VERIFIED_BUILDS` records those SHAs because pip
  cannot.
- **The probe cannot see signature changes.** See the table above.
- **No test harness to borrow.** vLLM's wheel ships no `tests/`, no `vllm.testing`, and
  no `pytest11` plugin, so every plugin repo writes its own. The tests here are
  deliberately small enough to copy wholesale into the next model's repo.
- **This model is the easy case.** GPT-NeoX is a plain decoder-only model that imports no
  sibling model file. 36% of vLLM's model files import another model's code, and those
  cannot be extracted independently at all.
- **This plugin uses one of the six plugin hooks.** It registers a model and stops there.
  A plugin can also ship its own attention backend, KV-cache spec, kernels, quantization
  method, tool-call parser, chat template, logits processor and HTTP routes — see
  `../PLUGIN-API.md` for the verified map. Nothing here is doing that because GPT-NeoX
  needs none of it; do not read this repo's narrowness as the ceiling.
