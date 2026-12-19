# Developer guide

Use the [source map](../../src/auxinax/EGM.md) to find a module's invariants and focused checks. Follow the
[design index](../designs/SITEMAP.md) for architectural decisions and the [release checklist](release-checklist.md) for
dependency, packaging and accelerator gates. See [repository instructions](../../AGENTS.md) before editing a spec.

## Changing a public contract

Review the [API map](../reference/api/index.md), [stability policy](../reference/stability.md), affected examples and
[wheel skill](../../src/auxinax/.agents/skills/auxinax/SKILL.md) together. Run
`JAX_PLATFORMS=cpu uv run pytest tests/test_docs_snippets.py tests/test_examples.py` from the checkout. The tests
execute each public page top to bottom and each script in a temporary directory. They reject missing optional
dependencies, invalid fence tags and network calls. Supply local fixtures and assert an observable outcome.

The portal consumes public Markdown and [redirects](../redirects.json) from this repository. When moving a page, map its
former URL directly to the new public page. Update incoming links and anchors in the same change, including approved
design references. Link directly to developer-only material from specs. Public pages should link to other public pages,
examples and sources. Keep old release material, developer-only qualification and design notes out of the public
navigation.

## Historical records

- [Fine-tuning audit](finetuning-audit.md) and [test audit](testing-audit.md)
- [3.0.0 changes](releases/3.0.0.md), [earlier release notes](releases/), [rename history](releases/migrating-to-2.0.md)
  and the [1.0 migration](releases/migrating-to-1.0.md)

## Numerical and hardware qualification

Read the relevant notes when changing optimizer internals. Validate CPU behavior on local fixtures. Report accelerator
results separately with the backend, compilation settings, mesh and input shapes.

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
  (`src/auxinax/training/builders.py`). Check a new family by comparing `bundle.report.estimated_state_bytes` and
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
  transpose. Keep the FP16 barrier in `training/step.py` and test a compiled finite loss whose scaled gradient overflows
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
