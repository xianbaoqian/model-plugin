# Design notes

Users want [README.md](README.md). This is for whoever maintains this repo, or copies it as
a template for another model.

Vendoring a model out of vLLM is `curl` plus two `sed` rewrites. **Everything that is
actually hard lives in the 154 lines that connect it to vLLM**, and almost none of it is
guessable — every rule below exists because the obvious version of it failed, measurably,
while building this.

## The integration contract

| # | Rule | What the obvious version does instead |
|---|---|---|
| 1 | Entry point group is **`vllm.general_plugins`** | `vllm.plugins` matches nothing; the plugin looks installed and does nothing |
| 2 | `register()` runs in **every process** and must be re-entrant | works in the front end, model missing in the workers |
| 3 | Hand the registry a **`"module:class"` string**, never a class | imports torch before a fork → `Cannot re-initialize CUDA in forked subprocess` |
| 4 | Register the **package**, not the submodule | vLLM's model-info cache keys on one static file and serves a stale entry after re-vendoring |
| 5 | `__init__.py` imports **stdlib only** | the import error is logged and swallowed; vLLM silently serves the Transformers backend |
| 6 | **Stand down** while the arch is in tree; parse the override with an **allowlist** | installing the plugin changes which code serves the model — and `=False` means *on* |
| 7 | **Guard** the model import | upstream drift surfaces as a bare `ImportError` five frames into engine startup |
| 8 | No **`VLLM_`-prefixed** env vars | `validate_environ` warns every startup, hard-fails under `--fail-on-environ-validation` |
| 9 | Shipping kernels? Own your **torch namespace** | re-registering a `vllm::` op raises; the plugin cannot coexist with the in-tree copy |

The rest of this section is why.

### 1–2. Discovery, and the multi-process problem

vLLM reads `vllm.general_plugins` from **installed distribution metadata** and calls the
function in the API server, the engine core, and each TP/PP worker. Two things catch people:
the group name is easy to get wrong (vLLM's own reference plugin documents `vllm.plugins`,
which matches nothing), and a plain source checkout registers **nothing**, because
`importlib.metadata` reads `.dist-info` and not your tree. For the pre-wheel loop use
`--model-class-overrides` (README §"Running it before there is a wheel").

Because `register()` runs once per process it must be re-entrant and cheap. Ours makes one
registry call.

### 3–4. What you register matters twice

Pass a **string**, so vLLM stores a `_LazyRegisteredModel` and imports it in the process
that will actually build the model. Passing the class imports torch in the parent and breaks
forked workers.

Pass the **package** (`pkg:Class`), not the submodule (`pkg.model:Class`).
`_LazyRegisteredModel._get_modelinfo_module_hash` (vLLM `registry.py:912`) hashes the whole
package only when the target is an `__init__.py`; otherwise just that file. Pointing at a
static shim keys vLLM's on-disk model-info cache to something that never changes when you
re-vendor, so a fresh model is served from a stale entry. Rules 3 and 4 pull against each
other — the package must be importable without torch — and PEP 562 `__getattr__` satisfies
both.

### 5. The failure mode that produces no error at all

`load_plugins_by_group` wraps the entry-point import in a bare `except Exception` and logs.
A plugin that fails to import is skipped, the architecture never registers, and vLLM
resolves it through the **Transformers backend** instead. Measured: one INFO line,
`Resolved architecture: TransformersForCausalLM`, then normal-looking output from a
different, slower model. Nothing downstream fails.

Keeping `__init__.py` on stdlib is what makes that unreachable, and it is worth more than
any version check. Corollary: `Resolved architecture: <YourArch>` is **not** proof your
plugin is serving — it prints identically for the in-tree implementation. Log your own line.

### 6. Stand down, and parse the flag as an allowlist

`ModelRegistry.register_model` overwrites silently. A plugin that grabs the architecture on
install changes which code serves a user's model without telling them, and version-skewed
numerics are a nasty way to discover that. So: yield while vLLM ships the arch, take over
only under `GPTNEOX_PLUGIN_OVERRIDE=1`, serve unconditionally once upstream drops it.

Parse that flag with an allowlist. The natural `value not in ("", "0", "false")` makes
`False`, `no`, `off` and a stray space all mean *override*, inverting the safety default for
the most common spellings. When the default is the safe state, unknown input must fall to
safe.

### 7. Make drift legible

Python already names the moved symbol. What it cannot say is *"this is an upstream refactor,
here is the last version that worked, re-vendor."* `model.py` catches the import —
`Exception`, not just `ImportError`, because the model runs upstream machinery at import
time (`@support_torch_compile`, vLLM base classes) so drift can surface as `TypeError` at
class-creation — and re-raises with that sentence, keeping the original as `__cause__`.

An earlier version instead kept a table of the 21 symbols the model imports and probed them
one by one. That was a reimplementation of `import`, and it reported "all 21 symbols
present" during a run where the wrong wheel was installed and nothing could generate. The
exception object is a better oracle than a list restating it.

## The version lock is the pip pin, and nothing else

`dependencies = ["vllm>=0.26.0"]` — a floor, not a cap. An `==` pin takes the version choice
away from the operator and would be stale within a fortnight regardless (7 minor releases in
the 101 days to 2026-08-07); capping buys nothing when the breakages land *inside* the range.

The detector is not a version check. It is **CI running the real tests against vLLM main
every morning** — the one variable separating `vllm-gguf-plugin` (healthy, tested in vLLM's
own CI) from `bart-plugin` (three minors stale, no CI anywhere). Both legs now run
generation, because `wheels.vllm.ai/nightly/cpu` publishes manylinux wheels; import-level
checks cannot see a signature change that still imports.

## Why the model file is a verbatim copy

`gpt_neox.py` is upstream's file plus two import rewrites, and nothing else. That means:

- upgrading is a **re-vendor, not a merge**
- comparing output against vLLM's in-tree model is a real check, not a tautology
- every diff against upstream is signal, so divergence shows up in review

The moment someone needs a local change the property is gone, and this repo needs a
different story — a patch series against a pinned upstream, most likely.

Over twelve months upstream's `gpt_neox.py` took 15 commits and **none were for a GPT-NeoX
reason**: `vllm/attention/` deleted (151 files), model-protocol methods renamed (164 files),
`rope_scaling` → `rope_parameters` (104 files). In tree those sweeps are one author, one PR,
CI over all 290 models at once. Out of tree the same sweep breaks N repos that each find out
separately. Extraction relocates that cost; it does not remove it.

## Known gaps

- **No PyPI release.** vLLM's own `vllm-bart-plugin` is 404 too, so "two pip installs" is
  currently one pip install and one git clone for every model plugin that exists.
- **Unreleased vLLM cannot be a dependency.** PyPI carries 93 `vllm` releases and zero with
  `rc`/`dev`/local segments, by deliberate CI policy. "Which nightly was this green on" can
  only ever be a CI log.
- **The in-tree oracle expires.** `test_plugin_generates_and_matches_the_in_tree_model` is
  the strongest check here, and it dies the day vLLM drops the architecture — exactly when
  this plugin starts mattering. Hence the recorded golden in `tests/golden/`.
- **This model is the easy case.** GPT-NeoX imports no sibling model. **53%** of vLLM's
  registry-listed model modules import another model's code (AST over 211 files at v0.26.0)
  and cannot be extracted independently.
- **This plugin uses one of six hooks.** It registers a model and stops. A plugin can also
  ship an attention backend, a KV-cache spec, kernels, a quantization method, tool and
  reasoning parsers, a chat template, and HTTP routes. The six entry-point groups are
  `vllm.general_plugins`, `vllm.platform_plugins`, `vllm.io_processor_plugins`,
  `vllm.stat_logger_plugins`, `vllm.endpoint_plugins` (`vllm/plugins/__init__.py:18-30`) and
  `vllm.logits_processors` (`vllm/v1/sample/logits_processor/__init__.py:48`).
