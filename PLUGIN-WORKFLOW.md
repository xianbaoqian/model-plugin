# Running, building and releasing a vLLM model plugin

Everything here was executed against vLLM `0.26.0` and `evict-deepseek-v4` (`e7e19aa359`,
≈ 0.27.2rc0) on 2026-08-14, on CPU aarch64 and on 4× GB300. Claims that were only read, not
run, are marked **UNVERIFIED**.

---

## 1. Running the two together

There is no "plugin flag". Discovery is automatic: vLLM reads the `vllm.general_plugins`
entry-point group from installed distribution metadata and calls your `register()` in
**every** process — API server, engine core, and each TP/PP worker. If the package is
installed in the same environment as vLLM, it is already loaded.

The two flags that matter are for *control* and *proof*:

```bash
VLLM_PLUGINS=deepseek_v4 vllm serve <model> --model-impl vllm
```

### `VLLM_PLUGINS` — an allowlist of plugin **names**, not a switch

Semantics, from `vllm/plugins/__init__.py`:

```python
if allowed_plugins is None or plugin.name in allowed_plugins:
```

| value | effect |
|---|---|
| unset | **every** installed plugin loads |
| `deepseek_v4` | only the plugin whose entry-point *name* is `deepseek_v4` |
| `""` | nothing loads — the control condition for any honest test |
| `all` | **nothing loads.** No plugin is named `all`. A README saying otherwise is wrong. |

Two traps. The name is the entry-point key (`[project.entry-points."vllm.general_plugins"]
deepseek_v4 = ...`), not the distribution name. And the filter is **global across five of
vLLM's six plugin groups**, so naming one plugin silently disables the others.

### `--model-impl` — `auto` | `vllm` | `transformers` | `terratorch`

Default is `auto` (`vllm/config/model.py:109,343`). Under `auto`, if your plugin fails to
load, vLLM falls through to the Transformers backend and serves **a different
implementation with no error** — verified post-eviction:

```
INFO [model.py:682] Resolved architecture: TransformersMoEForCausalLM
```

Plugin load failures are swallowed (`except Exception: logger.exception(...)`), so a broken
plugin looks like a working server. **Use `--model-impl vllm` in every test.** In
production it is also the honest choice: it turns a silent substitution into a hard error.

### Installing against a locally-built vLLM

```bash
uv pip install -e . --no-deps
```

`--no-deps` is not optional. A plugin declaring `vllm==0.26.0` made the resolver
**uninstall a locally-built vLLM and restore stock vLLM from PyPI**, silently reintroducing
the in-tree model and invalidating a whole experiment. Verified; it cost a full run.

---

## 2. Choosing which vLLM to build against

Three channels, and the choice determines everything downstream.

| track | install | what you can express as a dependency |
|---|---|---|
| **stable** | `uv pip install vllm==X.Y.Z` (PyPI) | `vllm>=X.Y.Z` |
| **nightly** | `--extra-index-url https://wheels.vllm.ai/nightly/cpu` | nothing — see below |
| **HEAD / a commit** | `--extra-index-url https://wheels.vllm.ai/<sha>` or build from source | nothing |

**PyPI cannot express an unreleased build.** Measured: 95 `vllm` releases on PyPI, **zero**
with `rc`, `dev`, or a local segment. So a plugin literally cannot say "I work with main" in
packaging metadata. Only `wheels.vllm.ai` serves those, out of band.

The consequence is a rule: **the pin is not where version truth lives.**

- `pyproject.toml` declares a **floor** (`dependencies = ["vllm"]` or `["vllm>=X.Y.Z"]`).
  An `==` pin steals the version choice from the operator, goes stale in a fortnight
  (7 minor releases in 101 days), and — as above — can destroy the environment it is
  installed into.
- A `TESTED_VLLM` string in code records what actually passed, and `register()` logs it
  next to the running version, so a bug report carries both numbers:
  ```
  registered GPTNeoXForCausalLM -> ... (tested against vLLM 0.26.0, running 0.27.1)
  ```
- CI reads `TESTED_VLLM` out of the source rather than restating it, so there is one place
  to bump. That works only because the package imports on the stdlib alone.

### Which track to pick

- **Extract while the model is still in tree** if you possibly can. It gives you a
  reference oracle — you can diff your output against vLLM's own implementation. The moment
  the model is evicted, that oracle is gone, which is the argument for extracting *before*
  removal, not after.
- **Build against a released version** if you want users. Build against **HEAD** only if you
  are chasing an eviction, and then vendor from the exact commit (§3).

---

## 3. Creating the plugin

### The extraction

Vendor from a **named commit**, never "latest":

```bash
git -C <vllm> archive <SHA> vllm/models/<name> | tar -x -C src
mv src/vllm/models/<name> src/<your_pkg> && rm -rf src/vllm
grep -rl 'vllm\.models\.<name>' src --include='*.py' \
  | xargs sed -i 's/vllm\.models\.<name>/<your_pkg>/g'
```

For the flat tier it is one file and two import rewrites; for a directory-shaped model it
was 39 files, 18,835 lines, and a package-path rewrite in 19 of them. **Keep the copy
otherwise byte-identical** — then re-vendoring is a copy, not a merge, and every diff
against upstream is signal. Record the SHA in a banner, and exclude the vendored file from
your formatter (`ruff format` re-sorting its imports once turns every future diff into
noise).

### Entry point

```toml
[project.entry-points."vllm.general_plugins"]
<name> = "<your_pkg>_entry:register"
```

Three properties of `register()` are load-bearing:

1. **Import nothing from vLLM or torch at module scope.** The entry-point *import* is
   wrapped in a bare `except Exception` that only logs, so a module that fails to import is
   skipped silently and vLLM serves a different model. Importing only stdlib makes that
   outcome unreachable.
2. **Register a `"module:class"` string, not a class.** vLLM stores it as
   `_LazyRegisteredModel` and imports it in the process that builds the model. Importing the
   model in `register()` touches CUDA before a fork → `Cannot re-initialize CUDA in forked
   subprocess`.
3. **Be re-entrant.** `register()` runs in every process.

A directory-shaped model needs a **separate light entry module**: `vllm/models/<name>/__init__.py`
is a platform dispatcher that imports `current_platform` and then the whole model, so it
cannot be the entry point.

Point the target at the **model file**, not a shim: vLLM keys its on-disk `_ModelInfo` cache
on a hash of the target module, and `_get_modelinfo_module_hash` hashes the *whole package*
only when the target is an `__init__.py`, otherwise just that one file
(`registry.py:876-892`). Naming the model file makes re-vendoring invalidate the cache
exactly.

### Torch custom ops — reuse first

Do **not** blindly copy `direct_register_custom_op(op_name=...)`. It defaults to
`Library("vllm", "FRAGMENT")`, and `torch.library` raises rather than overwriting:

```
Tried to register an operator (vllm::<op>) with the same name and overload name multiple times.
```

The decision rule, all three branches verified:

| situation | do |
|---|---|
| vLLM still defines the op | **reuse it** — `getattr(torch.ops.vllm, name)`. Probing is safe; it returns `None`, it does not raise. |
| the op is model-private and the model is evicted | keep upstream's registration **verbatim** — nothing else defines `vllm::<op>`, so there is no collision |
| you must coexist with an in-tree copy | `target_lib=<your Library>` |

`target_lib` is the last resort, not the default, for two reasons: it duplicates a kernel
the process already has, and it changes the operator's fully-qualified name — so
`CompilationConfig._attention_ops`, which matches on exactly that string, silently stops
matching and you lose piecewise-compilation splitting. Note also that `target_lib` does
**not** make registration idempotent: registering the same name twice raises even into a
namespace you own.

**General rule: vendor only what is model-private; reuse everything shared.**

---

## 4. Co-evolution: staying alive across releases

vLLM ships a minor release roughly every **14 days** and its model-facing internals are not
a public API. Breakage is a matter of when. The single most important structural fact:

> A module boundary can be drawn anywhere; the observability boundary must follow it.
> Ownership without a detector is not delegation, it is abandonment.

The natural experiment: `vllm-gguf-plugin` (vLLM's own CI installs it and runs its tests —
healthy) versus `bart-plugin` (no CI anywhere — pinned `vllm<=0.24.0` while upstream shipped
0.25, 0.26, 0.27, with **half of what it registers unable to import for ~6 months**). Same
mechanism, same org, opposite outcomes. The detector is the whole difference.

### The loop

1. **Nightly CI against `wheels.vllm.ai/nightly/cpu`, running the full suite including real
   generation.** Not a symbol probe — an import-level check cannot see a signature change
   that still imports, and a symbol probe reported "all 21 symbols present" while the
   runtime was completely broken.
2. **On red: re-vendor from the new ref, rerun, bump `TESTED_VLLM`.** Because the copy is
   unmodified, this is a copy, not a merge.
3. **File the drift automatically.** A daily job that opens/updates a labelled issue turns
   silent rot into a same-day signal. On a 14-day cadence, a plugin without that is not
   maintained, it is merely not broken *yet*.

### The two breakage classes, and why one is invisible

- **Symbol moved** — loud, cheap, `sed`-able.
- **Semantic deletion** — the symbol stopped existing. ~62–65% of twelve-month breakage.
  Observed live: a plugin vendored at 0.26.0 died on main with
  `ImportError: cannot import name 'FusedMoE'` — removed by
  `dc68bd8c41 [MoE Refactor] FusedMoE/MoERunner inversion refactor (#41184)`. No alias layer
  or codemod makes deleted meaning free.

**And screen twice.** An eviction diff measures decoupling from *vLLM* and is silent about
coupling to *transformers*. A model whose imports all resolve, whose signatures all bind and
which passes `py_compile` can still `KeyError` on the first layer of every load because
transformers renamed the *values* in a config field. Diff the model's HF config class across
every transformers release since your last green run.

---

## 5. Verification

**The bar is parity with the in-tree implementation, not "it produced tokens".** A plugin
that resolves, generates plausible text and is 30% slower, or quietly halves the KV cache,
or breaks at 200k context, has failed — and every one of those is invisible to a smoke test.

Two consequences shape the whole plan:

1. **Every metric is a diff, not an absolute.** The question is never "is 196 tok/s good",
   it is "is it what vLLM's own copy did on this machine".
2. **Record the baselines while the model is still in tree.** After eviction the oracle is
   gone for throughput, memory and long-context behaviour exactly as it is gone for tokens.
   A baseline you did not capture before removal cannot be reconstructed.

### The matrix

Run each leg twice — `VLLM_PLUGINS=""` (in-tree) and `VLLM_PLUGINS=<name> --model-impl vllm`
(plugin) — on the same node, same flags, same seed, and compare.

| axis | measure | tool | pass condition |
|---|---|---|---|
| **Numerics** | greedy token ids, fp32/bf16, fixed seed | your own harness | **bit-identical** to in-tree |
| **Task correctness** | gsm8k 5-shot, strict + flex | `tests/evals/gsm8k` (`accuracy_threshold`, `num_questions: 1319`, `num_fewshot: 5`) or `mqa-run --task gsm8k --shot-num 5` | within noise of in-tree; absolute above threshold |
| **Long context** | MRCR at the model's real `max_model_len` | `tests/evals/mrcr` | matches in-tree at 32k / 128k / max |
| **Memory** | weights VRAM, KV-cache blocks at startup, peak during profiling | vLLM startup log + `nvidia-smi` | KV block count **equal**; peak within a few % |
| **Latency** | TTFT, TPOT, single-stream tok/s | `vllm bench latency` | within noise |
| **Throughput** | tok/s across a concurrency ladder (1/8/32/128) | `vllm bench throughput`, `vllm bench serve` | no regression at any point on the ladder |
| **Startup** | cold and warm engine init, incl. JIT/compile | `vllm bench startup` | warm start comparable; cold start explained |
| **Parallelism** | TP2 and TP4 (and PP if supported) | serve at each | identical output; `register()` fired in every worker |
| **Quantization** | every quant path the model supports | serve per method | each resolves to the expected config class and matches |
| **Spec decode / MTP** | acceptance rate and net tok/s | serve with `--speculative-config` | matches in-tree, if the model has a draft head |

### Which plugin-specific bug each axis catches

This is why the matrix is not generic ceremony — several plugin failure modes are
**invisible except through one specific metric**:

- **`@support_torch_compile` forgotten during extraction** → the model silently runs eager
  with no CUDA graphs, announced only by a startup warning. Correctness is perfect. Only
  **latency and throughput** catch it.
- **Custom op registered into your own namespace** → `CompilationConfig._attention_ops`
  matches fully-qualified names, so your op stops being a piecewise-compilation split point.
  Again correctness-clean, **perf-only**.
- **A plugin-owned KV-cache spec registered at import time** → `_ensure_registered()`
  short-circuits on `if _REGISTRY_KVCACHESPEC_LIST: return`, so vLLM's *built-in* specs
  never register. Surfaces as wrong **KV block count** or a hard failure in the worker, not
  in the front end. (Mitigation: register lazily by `"module:Class"` string.)
- **Stale `_ModelInfo` disk cache** → the cache key is the plugin file's hash with **no vLLM
  version component** (unlike the compile cache, which does hash `vllm.__version__`), so an
  unchanged plugin file across a vLLM upgrade reuses capability flags computed against the
  old vLLM. Surfaces as the wrong runner or a missing capability — catch it by running the
  matrix with a **cold `VLLM_CACHE_ROOT`** at least once.
- **Shipping any `vllm.logits_processors` entry point** → vLLM checks *installed*, not
  *used*, and appends "custom logits processors" to the Model-Runner-V2 unsupported list.
  A whole deployment silently falls back to the V1 runner. **Throughput-only** symptom.
- **Long-context / KV-layout divergence** → an MLA or sparse-attention model whose KV spec
  the plugin now owns can be perfect at 4k and wrong at 200k. Only the **long-context** leg
  sees it.

### Sequencing (cost-ordered)

1. **CPU, every commit** — control + module-import walk + registration/resolution/inspection
   + small-model greedy token equality. Catches every import and signature break, and
   numerics on a tiny checkpoint. No GPU.
2. **CPU nightly, against `wheels.vllm.ai/nightly/cpu`** — the same suite, full, including
   real generation. This is the drift detector.
3. **GPU, once per vLLM release** — the full matrix above at TP4, plus one long-context run.
   Budget one GPU run per release, not per commit.
4. **GPU, before any release you ask people to install** — the whole matrix, plus the cold
   cache run, recorded in the release notes as numbers, not adjectives.

### Reporting

Publish the numbers as a table with both legs side by side and the delta, plus the machine,
the vLLM SHA, the plugin SHA, and the flags. "No regression" without the table is not a
result. Where a leg was not run, say so — `is_available_online=False` models genuinely
cannot be generation-tested by a third party, and that is a fine thing to write down.

### Always: the control

```bash
VLLM_PLUGINS="" ...   # the architecture must NOT resolve
VLLM_PLUGINS=<name> --model-impl vllm ...   # and now it must, from your module
```

A test that does not assert **which module served** proves nothing. Comparing plugin output
to in-tree output is vacuous if the override silently failed — both legs are then the same
in-tree model and the texts match trivially. Assert the module, then compare:

```python
assert served_by == "your_pkg.model"          # plugin leg
assert other_leg_served_by.startswith("vllm.") # reference leg
```

Read that value **after** the engine is built: `load_general_plugins()` runs inside
`EngineArgs.__post_init__`, so at module scope the registry still holds vLLM's entry.

### While the model is still in tree

You have an oracle. Use all of it:

- byte-equality of generated tokens against vLLM's own implementation
- a **recorded golden** (token ids, greedy, fixed dtype) — the oracle that outlives the
  reference, since vLLM's copy disappears exactly when your plugin starts mattering
- a provenance check proving the vendored file is upstream's plus N known rewrites

Guard the takeover: while vLLM still ships the architecture, **stand down by default** and
require an explicit env var to override, so installing your plugin can never silently change
which code serves the model.

### After eviction

The oracle is gone; test the boundary instead — registration, resolution to *your* class,
vLLM's own `_ModelInfo` inspection, quantization method, tokenizer mode. Verified end to
end on GB300:

```
CONTROL, plugin disabled : DeepseekV4ForCausalLM in registry = False
plugin enabled           : all 3 archs from=vllm_deepseek_v4_plugin
torch ops                : vllm::fused_inv_rope_fp8_quant_kernel   (one, no duplicate)
resolve + inspect        : text_gen=True, pp=True, quantization=deepseek_v4_fp8,
                           SERVED BY vllm_deepseek_v4_plugin.nvidia.model
```

### Every module must import

The failure that killed vLLM's own reference plugin: two model files with different import
hygiene, one guarded and one not. Registration is lazy, so `register()` reports success and
the plugin rots until somebody asks for that model. Walk **every** module in the package and
import it; report all failures, not the first. Checking only the registered target is luck,
not coverage.

### What CPU can and cannot tell you

CPU-only CI catches every import and signature break, and real generation on a small
checkpoint catches numerics. It cannot catch kernel-path or device-dispatch problems. Budget
one GPU run per release, not per commit.

---

## 6. Packaging and release

### `pyproject.toml`

```toml
[project]
name = "vllm-<model>-plugin"
version = "0.1.0"
license = "Apache-2.0"
dependencies = ["vllm"]          # floor, never ==

[project.entry-points."vllm.general_plugins"]
<name> = "<pkg>_entry:register"
```

One packaging file. Two (`setup.py` *and* `pyproject.toml`) is two sources of truth that
will disagree — observed: `__version__ = "0.1.0"` against tags `v0.3.4`/`v0.4.0`/`v0.5.0`,
plus a `github.com/yourusername/...` placeholder shipped in real METADATA.

Every configured tool must have a job that runs it, and every declared path must exist —
a `py.typed` in `package-data` with no such file, or a CI comment telling maintainers to
bump a constant that was deleted two commits ago, is worse than no promise at all.

### Provenance

The vendored code stays Apache-2.0 with its original SPDX headers, plus a banner recording
the upstream ref. State in the README exactly what was modified — for a clean extraction
that is one line: the package path.

Publish a **content hash** of the vendored tree so a reader can verify the release is the
tree that was tested:

```bash
find src -name '*.py' | sort | xargs cat | sha256sum
```

### Release checklist

1. Full suite green on the pinned version, generation included.
2. Nightly green, or a filed drift issue explaining why not.
3. `TESTED_VLLM` bumped to the build that passed; `register()` logs it.
4. Content hash recorded in the README, matching what CI ran.
5. Version bumped in exactly one place.
6. README states what is proven and what is not. "Registration and resolution verified;
   generation not tested" is a fine sentence. Implying otherwise is not.
7. Publish to PyPI. `bart-plugin` is **404 on PyPI** while vLLM's registry tells users to
   install it — an install instruction pointing at nothing.

### The thing worth more than any of the above

Get a job in **vLLM's own CI** that installs your plugin from PyPI and runs its tests —
non-optional, hard-fail, with `source_file_dependencies` that actually cover
`vllm/model_executor/models/` and `vllm/model_executor/layers/`. vLLM's refactors then break
vLLM's own CI, and vLLM fixes them. That single mechanism is worth more than every
version-pinning scheme here, and it is the measured difference between the one healthy
out-of-tree plugin and the one that rotted.
