# Auxinax Source (`src`) Blueprint

## System Overview

Source root (`src/`) for the `auxinax` Python library of experimental JAX/Optax gradient transformations, learning-rate
schedules, Schedule-Free wrappers, plan-driven fine-tuning pipelines, and optional third-party plan integrations. All
training code resides under the [`auxinax`](./auxinax/EGM.md) package and operates on JAX PyTrees. Plan compilation,
diagnostics and checkpoint I/O run on the host. The supported runtime is Python 3.12+, JAX 0.11.2+ and Optax
`>=0.2.8,<0.3.0`. [Support policy](../docs/reference/stability.md)

## Subdirectories & System Boundaries

- `auxinax`: [`./auxinax/EGM.md`](./auxinax/EGM.md) - Top-level package re-exporting public optimizers, schedules,
  `apply_updates` and `apply_updates_prefix`. The shared PyTree, sharding, collective and stochastic-rounding helpers
  live in `utils.py`.
  - `auxinax/optim`: [`./auxinax/optim/EGM.md`](./auxinax/optim/EGM.md) - First-order (`adam`, `adam8`, `adafactor`),
    immutable optimizer-state codecs (`codecs`), subspace-projected (`galore`, `apollo`), spectral/orthogonalized matrix
    (the Dion family, `muon`, `normuon`, `trasmuon`, `pion`, `prism`, `aurora`, `rmnp`, `orthogonalization`),
    tensor-preconditioned (`soap`, `shampoo`, `psgd`), per-matrix norm-projected (`hyperball`, including Track 3
    recipes), initialization-anchored (`soda`), sharpness-aware (`sam`), and momentum-masked (`magma`) Optax
    transformations. `convolution` supplies explicit kernel layouts and groupwise matrix routing.
    `cautious_preconditioner` filters an inner transform's direction by agreement with the gradient sign.
  - `auxinax/schedules`: [`./auxinax/schedules/EGM.md`](./auxinax/schedules/EGM.md) - Learning-rate schedules
    (`wsd_schedule`, `power_decay_schedule`, `cosine_annealing_schedule`, `interval_schedule`) and Schedule-Free /
    Schedule-Free+ iterate-averaging wrappers (`schedulefree.py`).
  - `auxinax/finetune`: [`./auxinax/finetune/EGM.md`](./auxinax/finetune/EGM.md) - Plan validation, parameter-group
    rules, recipes, optimizer/step compilation, paired adapter updates, AdaLoRA controllers, Flora gradient
    accumulation, EMA/SWA/Schedule-Free evaluation views, memory/precision diagnostics, host offload, state migration,
    and single-file pickle or multi-host NPY array checkpoints.
  - `auxinax/integrations`: [`./auxinax/integrations/EGM.md`](./auxinax/integrations/EGM.md) - Optional lazy PEP 562
    third-party plan (`meristax.py`) and state-codec (`lignax.py`) adapters isolated from core imports.

## Global Invariants

- The wheel includes `auxinax/py.typed` and the [canonical skill](auxinax/.agents/skills/auxinax/SKILL.md). Keep source
  maps out of wheel data. The [release verifier](../tests/doctor/verify_release.py) checks artifact parity.

- Optax & JAX PyTree Purity (`[auxinax/utils.py]`, `[auxinax/optim/_matrix_runtime.py]`, `[auxinax/finetune/step.py]`):
  Optimizer `init` and `update` paths remain pure functions over JAX PyTrees compatible with `jax.jit`, preserving
  `None` and `optax.MaskedNode` leaves, preserving input shardings (`with_reference_sharding`), and validating static
  arguments at construction time without converting traced arrays to Python scalars/booleans.

- Numerical Precision & Stochastic Rounding (`[auxinax/utils.py:apply_updates]`, `[auxinax/finetune/_precision.py]`,
  `[auxinax/optim/aurora.py:_polar]`): Numerically sensitive reductions, norms, moment updates, bias corrections and
  matrix iterations normally execute in FP32 or complex64. Aurora uses FP32 CANS-12 by default. Its fixed quintic
  alternative and Dion's polynomial storage allow narrower dtypes. Keep Frobenius normalization in FP32. Applying
  parameter deltas with stochastic BF16 rounding requires an explicit key. Optimizers that round their internal state
  can own a seeded key themselves.

- CUDA-Graph-Safe Branching (`[auxinax/utils.py:_run_if]`, `[auxinax/finetune/transforms.py:always_skip_nonfinite]`):
  Traced update paths avoid top-level `jax.lax.cond`, using `jnp.where` for cheap elementwise selection and shared
  `_run_if` zero-or-one-trip `while_loop` gates for expensive periodic or probabilistic work.

- Optional Dependency & Trust Boundaries (`[auxinax/__init__.py]`, `[auxinax/integrations/meristax.py]`,
  `[auxinax/finetune/serialization.py]`, `[auxinax/finetune/array_storage.py]`): The base installation requires JAX and
  Optax. `load_state_checkpoint` rejects pickle deserialization unless `trusted=True`, and `load_array_state_checkpoint`
  enforces resource limits, `O_NOFOLLOW` regular-file checks, SHA-256 verification, and template-guided PyTree
  reconstruction without instantiating schema-named classes.

## Global Side Effects

- Global JAX PyTree Registration (`[auxinax/optim/codecs.py]`, `[auxinax/optim/apollo.py]`, `[auxinax/optim/galore.py]`,
  `[auxinax/finetune/config.py]`): Registers `EncodedStateLeaf`, `APOLLOLeafState`, `GaLoreLeafState`, `LossBundle`,
  `AccumulationState`, `StepCounters`, `RNGStreams`, and `FineTuneStepState` in JAX's process-wide PyTree registry at
  module import time.
- SPMD & Multi-Host Collectives (`[auxinax/utils.py:dist_reduce]`, `[auxinax/optim/magma.py:apply_magma_internal]`,
  `[auxinax/schedules/schedulefree.py]`, `[auxinax/finetune/step.py]`, `[auxinax/finetune/array_storage.py]`): Executes
  cross-device reductions (`psum`, `pmean`, `pmax`, `pmin`) and multi-process barrier/broadcast collectives
  (`process_allgather`, `broadcast_one_to_all`) when distributed axes or multi-host array checkpoints are active.
- Filesystem Checkpoint I/O & Device-Host Synchronization (`[auxinax/finetune/serialization.py]`,
  `[auxinax/finetune/array_storage.py]`, `[auxinax/finetune/offload.py]`): Reads/writes/fsyncs checkpoint files and
  shard directories in `auxinax.finetune`, and performs explicit `jax.device_get` / `jax.device_put` transfers during
  host offload, checkpointing, and host-side diagnostics/validation.

## System Verification

Run from the repository root with the development dependencies and four logical CPU devices to include the mesh and
checkpoint cases. For an unreleased Meristax checkout, use the separate environment described in the
[repository testing instructions](../AGENTS.md#commands-and-tooling-pitfalls).

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest
```
