# AGENTS.md

Repository-specific reference for `auxinax` (Python 3.12+ JAX/Optax optimizers, schedules, and fine-tuning utilities).

## Blueprints, Specs, And Docs

- **Codebase map & invariants:** Read [src/auxinax/EGM.md](src/auxinax/EGM.md) (and [src/EGM.md](src/EGM.md)) for
  package topology (`optim`, `schedules`, `finetune`, `integrations`), global invariants, and links to every
  per-directory `EGM.md`. Read the target directory's `EGM.md` (including its `## Verification` command) before
  modifying code in it.
- **Public stability & release gates:** See [docs/stability.md](docs/stability.md) for the 3.x public surface,
  deprecation, and checkpoint schema policy, and [docs/release-checklist.md](docs/release-checklist.md) for release
  gates.
- **Design specs:** Authoritative specs live under [docs/designs/SITEMAP.md](docs/designs/SITEMAP.md). Mutate existing
  `docs/designs/0X-*.md` specs in place when behavior evolves—any creation or edit under `docs/designs/` requires prior
  approval.
- **Post-change sync:** After checks pass, update every affected per-directory `EGM.md` in its existing style (no prior
  approval needed), and update `README.md` / `docs/` / `examples/` when public contracts change.
- **Scratch & intake:** Write ephemeral EGM scratch (briefs, plans, checklists, reports) to git-ignored `tmp/egm/`. Raw
  team intake lives in git-ignored `tmp/intake/`; extract durable constraints into `docs/designs/` only when asked, and
  never link `tmp/intake/` from tracked files.

## Cross-Cutting Code Conventions

- **Base import firewall & public API snapshot:** Base `import auxinax` depends only on `jax` and `optax`—never pull
  `equinox`, `meristax`, `auxinax.finetune`, or `auxinax.integrations` into the base import path. To detect eager
  optional imports, inspect `sys.modules` immediately after `import auxinax` in a fresh process with the extras
  installed. Intentional `__all__` changes across public packages ([docs/stability.md](docs/stability.md)) must update
  `tests/compat/public_api_v3.json`. Keep the released 2.x snapshot for historical comparisons. Keep `version` in
  `pyproject.toml` and `src/auxinax/__init__.py` identical (CI asserts equality).
- **Optax PyTree, sharding, precision, and `apply_updates`:** Keep `init`/`update` pure over JAX PyTrees (`None` and
  `optax.MaskedNode` preserved, static args validated at construction, input shardings preserved via helpers in
  `src/auxinax/utils.py` and `src/auxinax/optim/_matrix_runtime.py`). Run sensitive reductions, norms, moments, bias
  correction, and matrix iterations in `float32` (or `complex64`) before casting to storage dtypes. Apply parameter
  deltas with `auxinax.apply_updates` / `apply_updates_prefix` (pass `stochastic=False` on deterministic paths; reserve
  `optax.apply_updates` for reference/compatibility tests). Conjugate complex JAX cotangents once in the step for a real
  loss. Direct optimizer calls expect Euclidean gradients.
- **Weight decay:** Use `_add_decayed_weights` when chaining decay. A weak scalar in `optax.add_decayed_weights` can
  underflow in FP16 before the FP32 addition. Test the returned delta with zero gradients before applying it to a
  low-precision parameter.
- **CUDA-graph-safe control flow & batched PRNG:** Avoid top-level `jax.lax.cond` in traced update paths (causes ~390 ms
  CUDA-graph capture stalls on some H100 drivers; guarded by `tests/test_optimizer_performance.py`). Use `jnp.where` for
  cheap elementwise or EMA/SWA selection, and gate expensive idle work once across all leaves with
  `auxinax.utils._run_if` (keep `lax.cond` only inside loop bodies). On GPU, `vmap` `jax.random.split` / `normal` over
  key batches to avoid per-leaf Threefry compile growth (except for gradient-sized noise, where stacking doubles peak
  memory).

## Commands And Tooling Pitfalls

Use `uv` (or `devenv shell -- <cmd>` on NixOS) from the repository root:

```bash
uv run pytest tests/path/to/test_file.py -q                                 # focused test
uv run pytest                                                               # full suite
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
    tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py      # 4-device sharding & checkpoint suite
uv run --no-project --isolated --with-editable . python -c "import auxinax" # minimal base-dependency import check
uv run ruff check . && uv run ruff format --check . && uv run ty check      # lint, format, type check
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
uv run pytest tests/test_docs_snippets.py -q                                # run README/docs examples, check links
```

- When copying tests into a fresh checkout, exclude `__pycache__`. Pytest's rewritten bytecode can retain the original
  filename, which breaks warning location checks against `__file__`. A fresh `PYTHONPYCACHEPREFIX` isolates the run.
- **Executable docs:** `tests/test_docs_snippets.py` runs every ```` ```python ```` fence of `README.md` and `docs/`
  (except `docs/releases/`, `docs/dev/` and the migration guides), one namespace per page, and checks relative links and
  heading anchors in all tracked Markdown. Tag Meristax- or Equinox-dependent fences
  `docs-test:requires=meristax,equinox` and unrunnable fragments `docs-test:skip`; an untagged fence must not depend on
  a tagged one. Renaming a heading breaks inbound anchors, which the link test reports. `ruff format` also reformats
  Python fences in Markdown at 88 columns, so run it on edited pages before `mdformat`. Run checkpoint guides against
  the Meristax checkout. Its adapter bundle is a directory whose `adapter_config.json` records each weight shard's
  digest.
- **Gitignored `uv.lock` & dual-version CI matrix:** `uv.lock` is gitignored, so CI resolves newest allowed dependencies
  while local runs use the local lock, and `.gitlab-ci.yml` (`test-minimum`) tests `jax==0.11.2` and `optax==0.2.8` with
  Meristax and four CPU devices. Code and `ty` annotations must work across both bounds. To reproduce CI's fresh
  resolution, install `--group pyproject.toml:dev` into an external venv and run `ty check --python <venv>/bin/python`.
- **Reference parity:** CPU traces in `tests/reference/` contain upstream inputs, outputs and source revisions. Compare
  projected methods in the same coordinates. SVD signs and Gaussian draws can differ across backends. For mixed
  precision with deterministic rounding, compare FP32 masters across meshes and check each visible weight against its
  rounded master. Two close masters can fall on opposite sides of a BF16 rounding midpoint.
- **Per-leaf tuple results:** A `jax.tree.map` that returns several values per leaf must be split with
  `auxinax.utils._unzip_leaf_tuple_tree(..., like=<mapped tree>, is_leaf=<same predicate>)`. Model containers can be
  tuples of any length, so a result tuple cannot be recognized by its length. Test new matrix paths on a tuple of leaves
  whose length equals the number of returned values.
- **State size estimates:** A plan family whose state is not two moments per parameter needs a traced estimate: list it
  in `_TRACED_STATE_FAMILIES` and in the traced report estimate of `compile_optimizer`
  (`src/auxinax/finetune/builders.py`). Check a new family by comparing `bundle.report.estimated_state_bytes` and
  `estimate_optimizer_state_memory` with the logical bytes of an initialized state. For device budgets use
  `shard.data.on_device_size_in_bytes()`. `dtype.itemsize` counts a full byte for native four-bit codes.
- **Dion2/3 selection:** Top-k on a global automatic mesh needs the whole score axis for each quota. Include
  auto-sharded BF16 row and column selections in GPU checks because a CPU reference can pass while XLA GPU fails to
  compile.
- **Dion3 polar parity:** Compare compiled FP16 against the pinned PyTorch polar trace. Eager execution alone can miss
  XLA eliding an intermediate FP16 rounding. For the CUDA triangular path, check a compiled custom call, mirrored edge
  tiles and manually sharded independent matrices. Use the operand mesh for dispatch. An auto-sharded argument can carry
  a multi-device mesh when `get_abstract_mesh()` is empty.
- **Coordinate-dependent state:** Qualify stage transfers with the next update on at least two same-shaped parameters
  with distinct gradients. A shape check alone cannot detect swapped moments or a moment paired with the wrong basis.
  Toggle weight decay on an AdamW group and compare the next rounding key and learning rate. The optional decay
  transform shifts the schedule's chain index. Nested Muon and AdamW schedules still need distinct identities.
- **FP16 master gradients:** On XLA GPU an FP32→FP16→FP32 round trip can disappear in both the forward pass and its
  transpose. Keep the FP16 barrier in `finetune/step.py` and test a compiled finite loss whose scaled gradient overflows
  before unscaling. The CPU run alone misses this failure.
- **Convolution layouts:** Group counts and packed channel axes come from the layer or an explicit layout. For new
  matrix paths, check both output- and input-sharded kernels, including eager and compiled initialization. Fourier
  reference parity uses a full spatial DFT and a singular-value polynomial.
- **Sharded resume:** Eager optimizer initialization can produce uncommitted single-device counters alongside mesh
  arrays. JIT can move those counters. Array checkpoint restore must preserve that behavior. Use the logical sharding
  index map for typed RNG keys, whose shard indices can include a physical key-word axis. Verify the next compiled
  update when changing restoration logic. For mid-window resumes, put the largest observer value before the save. A
  matching parameter update alone can hide a lost pending maximum.
- **Compiled factor placement:** Test `jax.jit(tx.init)` inside `jax.set_mesh(mesh)` with explicit axes. Assert factor
  layouts immediately after initialization. The first update can repartition an accidentally replicated buffer.
- **Frozen backbones:** For composite steps, pass `plan.frozen` through the outermost JIT and exclude it from donation.
  Closing over a quantized model can embed every frozen array in the compiled step.
- **CUDA qualification with callbacks:** Set `JAX_PLATFORMS=cuda,cpu` and assert that the default devices are GPUs. The
  host-side observer in the loss-bundle boundary test requires a CPU backend even when every training step runs on CUDA.
- **Stochastic storage keys:** Check both seed and per-leaf variation under `rbg`. JAX repeats the pair of seed words in
  split keys. XOR of the halves alone collapses the entire batch to one stream. Compare key words and integer counters
  exactly on restart. Floating tolerances can hide different streams. For stochastic parameter rounding, use
  `GradientPolicy.resolve_partition_axes()`. Reading only `partition_axis_names` repeats draws on inferred shards.
- **Local `Meristax` integration testing:** Integration tests default to the `meristax` release in `uv.lock`; test an
  unreleased checkout by installing `uv pip install --python <venv>/bin/python -e . -e <meristax-checkout> --group dev`
  into a separate virtual environment. Run its `python -m pytest tests/test_meristax_integration.py tests/integrations`.
- **Hyperball layout parity:** Compare packed and unpacked logical matrices after applying updates. For manual shards,
  test unequal caution acceptance fractions and a direction below the norm floor. Track 3 replays compare FP32 Auxinax
  against the authors’ BF16 polynomial.
- **XLA GPU `uint8` clamp-add comparison:** XLA GPU (JAX 0.11–0.12) miscompiles
  `jnp.where(u8 < jnp.uint8(255), u8 + jnp.uint8(1), u8).astype(jnp.int32) == 255` under `jax.jit`, inverting the
  `== 255` predicate. Keep clamped index increments in `int32` (`jnp.minimum(lo_i32 + 1, 255)`) and cast to `uint8` only
  at storage output.
- **Elementwise Threefry round floor & kernel caching:** Elementwise Threefry-2x32 stochastic rounding in
  `src/auxinax/_storage.py` must keep `>= 12` rounds (BigCrush-passing Threefry-2x32-12) inside `@jax.jit`-cached leaf
  kernels with `_key_to_words` unwrapping (avoiding per-leaf scalar 20-round `jax.random.bits`). Dropping below `12`
  rounds falls under XLA GPU's `HorizontalInputFusion` threshold and merges multi-leaf commits into `> 10x` transient
  HBM mega-fusions on `4–9 MiB` tensors.
