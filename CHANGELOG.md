# Changelog

All notable changes to Auxinax, published as Rollfast until 1.7.1, are documented here. Auxinax follows
[Semantic Versioning](https://semver.org/) for the supported public API defined in
[`docs/reference/stability.md`](docs/reference/stability.md).

## [3.0.0]

Detailed release notes are available in [`docs/dev/releases/3.0.0.md`](docs/dev/releases/3.0.0.md).

- Use `auxinax.training` to compile training plans for scratch runs and fine-tuning. The new checkpoint format
  identifiers require fresh optimizer state for runs predating this API. See
  [checkpoint compatibility](docs/reference/compatibility.md).

- Count per-device optimizer bytes from the local shard buffers, including native sub-byte arrays. Totals and estimates
  continue to report logical bytes.

- Conjugate complex JAX cotangents once in training steps for real losses, including SAM and observed updates. Direct
  optimizer calls still take Euclidean gradients.

- Preserve FP16 overflow detection in compiled CUDA master-parameter updates. Start new QAT groups with fresh Adam
  moments and bias correction, reporting any other leaves whose shared state must restart.

- Use the resolved parameter axes for [stochastic rounding](docs/how-to/precision.md#distributed-training). Master-free
  BF16 and split masters now draw independent noise on inferred shards and share it across replicas.

- Prevent finite update spikes in compressed Adam, GaLore, APOLLO and Pion when variance rounds to zero but momentum
  survives. Reject E8M0 as direct or fallback moment storage and preserve device order on explicit meshes.

- Align [PSGD Kron](docs/reference/preconditioned.md#psgd-kron) with Li's whitening updates. Keep `Q0.5EQ1.5` (default),
  `EQ` and `QUAD`. Remove `EXP`, `TAYLOR2`, `HYPER` and `NS`. Omit length-one axes from the factor state and default to
  `"highest"` matmul precision for fitting and applying the factors. Expose `preconditioner_mode` in `KronConfig` and
  `hybrid_kron_adam_from_plan`. Keep fitted scales and random streams when relabeling groups. Preserve independent AdamW
  rounding streams across a rule change and keep the learning-rate clock when toggling decay.

- Use Lignax 0.3 for optional codec integration. Reject flattened multi-axis moment layouts at construction.

- Forward the fallback AdamW arguments that some constructors dropped: `adam_nesterov` on `contramuon`, `contranormuon`,
  `rmnp`, `trasmuon`, `pion`, `rmnp_hyperball`, `prism_hyperball`, `soda_prism` and `soda_rmnp`; `adam_eps` on
  `trasmuon`; `adam_eps_root` on `pion`; `adam_eps`, `adam_nesterov` and `orthogonalize_fn` on `muon_hyperball` and
  `soda_muon`; `eps_root` on `schedule_free_adam`. MuonH defaults its auxiliary branch to ordinary Adam.

- Align the Muon momentum and iteration arguments on `beta1` and `ns_iters`. Give Hyperball independent FP32 radii for
  stacked matrices and convolution groups, sharding-safe caution and Track 3 AdamH, MuonH and NorMuonH recipes.

- Add opt-in convolution layouts for Fourier Muon-C, NorMuon and original PRISM, groupwise matrix optimizers, Equinox
  routing and training checkpoint manifests.

- Require JAX 0.11.2 or later. Compiled matrix optimizer initialization partitions factored state on explicit mesh axes.
  Array checkpoints accept shape-only restore templates for typed PRNG keys.

- Add FP32 Adafactor and the Dion, Dion2 and Dion3 optimizer families. Support compressed Dion replica averaging,
  selectable shard-local top-k and memory estimates from initialized state shapes. Dion3 defaults to restarted Gram
  Newton–Schulz with triangular CUDA GEMMs, FP32 accumulation and selectable FP16 polynomial storage.

- Add Flora microbatch accumulation with resumable sketches and weighted loss bundles. ASAM accepts an independent
  adaptive mask. Add reference replays for the Dion family, Flora and Meristax DoRA, plus two-GPU qualification.

- Add SOAP, original and scalable Shampoo, LoRA-FA and LoRA-Pro. Expose method configurations through the plan compiler.
  Cautious masking is available for SOAP and as a composable Optax preconditioner wrapper.

- Align GaLore projection, APOLLO scaling and refresh, RMNP row scaling and Pion defaults with their upstream
  implementations. Preserve explicit matrix-axis layouts for two-dimensional weights.

- Add per-weight AdaLoRA scoring, rank allocation from live gradients and resumable controller state. Support explicit
  LoRA+ learning-rate anchors and adapter binding from Meristax plans.

- Add upstream CPU update fixtures, mixed-precision sharding checks, and benchmark reporting of steady and refresh
  timings, persistent state per device and compiler temporary buffers. [Research profiles](docs/research/profiles.md).

- Record the effective momentum and averaging settings in new checkpoints. Resume 2.x runs with their
  [original checkpoint reader](docs/reference/compatibility.md#choosing-a-checkpoint-reader). To start a new 3.0 run
  from [2.x weights](docs/reference/compatibility.md#starting-from-2x-weights), initialize fresh optimizer state.

- Stabilize Shampoo inverse roots for rank-deficient gradients, apply LoRA-Pro's coupled update when starting from
  trained adapters, and preserve movable JAX counters when restoring a checkpoint to a device mesh.

- `ax.contramuon` and `ax.scale_by_normuon(beta2=None)` no longer allocate a second-moment buffer:
  `ScaleByNorMuonState.nu` is `None` when the normalization is off. Optimizer state saved with the buffer does not
  restore into the new structure.

- Fix `offload_optimizer_state(state)` returning the state unchanged: without a policy it now moves every array leaf to
  host memory, as `restore_offloaded_optimizer_state` and `with_state_offload` already assumed. An explicitly disabled
  policy is still a no-op.

- Fix NorMuon, ContraNorMuon, TrasMuon and Pion on parameter trees containing a tuple whose length equals the number of
  values the optimizer computes per leaf: two for NorMuon and ContraNorMuon, five for TrasMuon, four or five for Pion.
  NorMuon and ContraNorMuon could return a neighboring leaf's statistics as an update, and `NorMuonConfig` failed on
  plans with two stacked blocks.

- Compile `ScheduleFreeConfig` on an AdamW recipe as the authors' Schedule-Free AdamW: no inner first moment, and the
  recipe's warmup followed by a constant learning rate instead of its decay. ScheduleFree+ keeps the recipe's `b1`, and
  an explicit `schedule=` or an optimizer config named `schedule_free_adam` is used as given.
  [Defaults with and without a recipe](docs/how-to/optimizers.md#defaults-without-a-recipe).

- End the cooldown of `schedule_free_adam`, `schedule_free_prism`, `schedule_free_aurora` and `schedule_free_kron` at
  `1 / decay_steps` of the peak, as in the schedule analysed for Schedule-Free, instead of zero. The last update of a
  run was zero. [Prebuilt optimizers](docs/how-to/schedules.md#prebuilt-optimizers).

- Size the state of Muon, Aurora, PRISM and Schedule-Free plans from their initializer, in both
  `estimate_optimizer_state_memory` and the compile report, which also covers Kron. They assumed two moments per
  parameter: on a small ViT that overstated Muon's state by 63% and omitted Schedule-Free's averaged sequence.
  [Optimizer memory](docs/how-to/memory.md#estimate-before-training).

- Accept `accumulation=AccumulationConfig(...)` in every `*_from_plan` builder, next to the `accumulation_steps`
  shorthand. It raised `TypeError`, so Flora and the other accumulation options needed `compile_optimizer`.

- Remove `AlgorithmSemantics`, `AuxLossRule`, `CompiledPolicyTrees`, `NormalizedLeaf` and `OptimizerProfile` from
  `auxinax.training`: nothing produced or read them. Remove the `enabled` field of `SAMConfig` and `ASAMConfig`, which
  the SAM steps never read; a step built from either config always perturbs.

- Remove the `ema_state`, `swa_state`, `projection_state` and `schedule_free_state` fields of `TrainState` and the
  matching `init_train_state` arguments: no step read them and no checkpoint stored them. Remove the unread
  `quantization` and `controller` streams of `RNGStreams`. `init_rng_streams` now splits a seed three ways, so the same
  seed yields different streams, and 2.x checkpoints that store `RNGStreams` fail the schema check.

- Remove `state_policy="preserve_by_path_and_shape"` from `transfer_optimizer_state` and `reconfigure_optimizer`. It
  matched state exactly as `"preserve_shared"` does.

- Remove `auxinax.training.adalora_orthogonality_loss`. Losses belong to the model library: use
  `meristax.training.adalora_orthogonality_loss(model)`, which sums squared Frobenius norms where the removed function
  averaged unsquared ones.

- Reorganize the documentation around workflows: a landing-page README, a documentation index, guides for each optimizer
  family, and training guides that start from a Meristax plan and switch method with one argument. The test suite now
  runs every Python example in the README and guides and checks relative links. [Documentation index](docs/index.md).

- Preserve Magma's gradient alignment across extreme scales, synchronize whole mask keys across shards and honor
  group-specific seeds in the training compiler. Save sharded typed PRNG keys using their logical indices. Add a
  ten-step PyTorch replay for weights, scores and Adam moments.

## [2.0.0] - 2026-12-08

Rollfast is now Auxinax: the PyPI distribution is `auxinax` and the import package is `auxinax`. The algorithms,
defaults, and optimizer state structure are unchanged from Rollfast 1.7.1, but checkpoints are not portable. Detailed
release notes are available in [`docs/dev/releases/2.0.0.md`](docs/dev/releases/2.0.0.md), and
[`docs/dev/releases/migrating-to-2.0.md`](docs/dev/releases/migrating-to-2.0.md) covers the switch.

### Changed

- **Breaking:** the distribution and import package are renamed from `rollfast` to `auxinax`. Every public name keeps
  its place under `auxinax`, `auxinax.optim`, `auxinax.schedules`, `auxinax.finetune`, and `auxinax.integrations`.
- **Breaking:** checkpoint identifiers name `auxinax`: the pickle and array checkpoint formats
  (`auxinax.finetune.optimizer_state`, `auxinax.finetune.array_state`), the module paths recorded in array checkpoint
  schemas, and the symmetric int8 codebook ID. Loading a checkpoint written by Rollfast 1.x raises
  `OptimizerStateRestoreError` saying so.
- **Breaking:** manifests record the installed version as `auxinax_revision` instead of `rollfast_revision`, and
  fine-tuning method profiles name `auxinax` (`implemented_profile="auxinax_muon"`,
  `matrix_optimizer="auxinax.optim.muon"`, `projection_profile="auxinax_memory_min_auto"`, and the like).
- **Breaking:** the model-library integration follows that library's rename to Meristax. `auxinax.integrations.equimo`
  is now `auxinax.integrations.meristax`, exporting `adamw_from_meristax_plan`, `from_meristax_plan`,
  `make_meristax_update_step`, and `transition_lpft_stage`. The development integration requires
  `meristax>=3.0.0,<4.0.0`, and the fine-tuning examples are named `examples/finetuning/meristax_*.py`.
- Project links point to the public repository at https://github.com/RhizomeResearch/auxinax.

## [1.7.1] - 2026-12-08

Rollfast has been renamed to Auxinax. This is the last Rollfast release. Detailed release notes are available in
[`docs/dev/releases/1.7.1.md`](docs/dev/releases/1.7.1.md).

### Changed

- `import rollfast` emits a `FutureWarning` announcing the rename to `auxinax`. The code is otherwise identical to
  1.7.0.

## [1.7.0] - 2026-11-18

`ScheduleConfig` can hold any schedule for a fixed number of updates, such as once per epoch, and adds PyTorch's
`CosineAnnealingLR` as `kind="cosine_annealing"`. Every fine-tuning builder accepts a `GradientPolicy`. Detailed release
notes are available in [`docs/dev/releases/1.7.0.md`](docs/dev/releases/1.7.0.md).

### Added

- `ScheduleConfig(steps_per_interval=k)` holds the learning rate of every schedule kind for `k` updates, so a schedule
  can be stepped once per epoch as PyTorch schedulers usually are. `total_steps`, `warmup_steps`, `decay_steps`, and
  `t_max` then count intervals, and `ScheduleConfig.total_updates` gives the run's length in updates. The default `k=1`
  returns the same schedule function as before.
- `ScheduleConfig(kind="cosine_annealing")` follows PyTorch's `CosineAnnealingLR` closed form after the shared warmup,
  with `t_max` (the annealing period, by default the run after warmup) and `after_end` (`"clamp"` at the floor, or
  PyTorch's `"cycle"`). With `warmup_fraction=0.0` and `end_lr_ratio=0.0` it matches PyTorch's scheduler stepped once
  per epoch.
- `rollfast.schedules.cosine_annealing_schedule` and `rollfast.schedules.interval_schedule` provide the same schedules
  for optimizers used without a plan.
- Every `*_from_plan` builder accepts `gradient_policy`, as `compile_optimizer` does, so the nonfinite policy and other
  `GradientPolicy` fields no longer need `compile_optimizer`. `clip_global_norm` and `axis_name` remain shorthands and
  raise if they conflict with an explicit policy.

### Changed

- The SWA start fraction, `OptimizerReport.total_steps`, and the default `preview_schedule` steps count updates
  (`ScheduleConfig.total_updates`). They differ from before only when `steps_per_interval` is greater than 1.
- `ScheduleKind` no longer lists `"custom"`, which `ScheduleConfig` always rejected.
- Checkpoint manifests record `steps_per_interval`, `t_max`, and `after_end`. Manifests written before these fields
  existed restore under strict validation with their defaults.

## [1.6.0] - 2026-11-11

Optimizer and fine-tuning updates no longer stall on H100 GPUs with NVIDIA driver 595, and `ScheduleConfig` can index
the learning-rate schedule by update attempts. Detailed release notes are available in
[`docs/dev/releases/1.6.0.md`](docs/dev/releases/1.6.0.md).

### Added

- `ScheduleConfig(step_counter="attempt")` advances the schedule on every update attempt, including rejected updates,
  discarded accumulation windows, and skipped batches, while Adam moments, bias correction, and weight decay still
  follow applied updates. `apollo_adamw_from_plan`, `galore_adamw_from_plan`, and `schedule_free_adam_from_plan` accept
  only `"optimizer"`.
- `make_skip_attempt_step(bundle)` records a batch without training targets as a skipped attempt without computing a
  loss or touching parameters, optimizer moments, model state, loss scale, or RNG streams.

### Fixed

- Update paths no longer contain a `lax.cond` that XLA captures into a CUDA graph. On H100 GPUs with driver 595.91 each
  such conditional cost about 390 ms per execution, taken or not. Cheap branches now compute and select; expensive,
  usually skipped work runs in a zero-or-one-trip loop shared by all leaves. On an H100 with eight 2048x2048 layers, one
  step went from about 400 ms to 14 ms for hybrid Kron fine-tuning, 389 ms to 1.5 ms for APOLLO, 156 ms to 1.6 ms with
  EMA and SWA, 148 ms to 1.1 ms for an accumulating loss-bundle step, 116 ms to 15 ms for Pion, and 367 ms to 0.05 ms
  for the AdaLoRA controller. Other GPUs did not stall; there the skip loops add about 0.1 to 0.2 ms per step, and EMA
  and SWA updates are about 23% faster.
- `make_accumulating_loss_bundle_update_step` with a declared collective axis skips a window on every partition when any
  partition saw a nonfinite microbatch. Previously only that partition skipped, leaving the others in the optimizer's
  collectives.

## [1.5.0] - 2026-11-09

Non-finite rejection no longer branches around the optimizer, which removes about 390 ms per update on H100 GPUs. Kron
and Riemannian Aurora update and compile faster, and `ScheduleConfig` can select WSD warmup and decay shapes. Detailed
release notes are available in [`docs/dev/releases/1.5.0.md`](docs/dev/releases/1.5.0.md).

### Added

- `galore_adamw` and `apollo_adamw` accept `weight_decay_mask`, a boolean tree or a callable returning one, like the
  other AdamW variants.
- `ScheduleConfig` accepts `warmup_shape`, `decay_shape`, `warmup_power`, `decay_power`, and `exponential_rate` for WSD
  schedules. Existing configurations and checkpoints keep linear WSD schedules.

### Changed

- `DEFAULT_NO_DECAY_TAGS` also lists `block.layer_scale`, `ssm`, and `vector` (arrays with at most one axis), matching
  the default no-decay policy of Meristax 2.8 (released under its former name).

### Fixed

- `GroupRule` weight-decay overrides no longer enable decay on groups the plan marks as no-decay. A broad rule such as
  `GroupRule(role="backbone", weight_decay_value=0.05)` previously decayed the backbone's biases, norms, and position
  embeddings.
- The non-finite guard and fine-tuning update commit no longer branch around the optimizer. On H100 GPUs this removes
  about 390 ms per update, and with donated buffers it avoids copying parameters and optimizer state. A rejected
  fine-tuning update now runs one optimizer pass on zero gradients and discards it.
- `scale_by_adam`, `galore_adamw`, `apollo_adamw`, and `apply_hyperball` no longer read parameters for a static zero
  weight decay. Default AdamW saves one multiply and add over all parameters per update.
- Kron no longer branches around its lazy scale initialization and factor balancing, which takes one update from about
  800 ms to 5 ms on an H100 GPU for 30 256x128 matrices. The preconditioner update itself remains conditional.
- Kron shares its per-factor key splits and norm-estimator noise across leaves, which shortens XLA compile time without
  changing the drawn values. Compile time now follows the number of distinct factor shapes rather than the number of
  leaves.
- Riemannian Aurora keeps its loops rolled, which takes one update from about 48 s to 26 ms on an H100 GPU for 8 256x128
  matrices and compile time from 90 s to 2.5 s.

## [1.4.0] - 2026-10-21

Supplied master parameters follow the precision policy, and the AdamW builders name their Adam hyperparameters. Detailed
release notes are available in [`docs/dev/releases/1.4.0.md`](docs/dev/releases/1.4.0.md).

### Added

- Name `b1`, `b2`, and `eps` in the signatures of `adamw_from_plan`, `adamw8_from_plan`, and `galore_adamw_from_plan`.
  Their defaults are unchanged; `eps` stays `1e-6`, against `1e-8` in Optax and PyTorch.

### Fixed

- Reject master parameters passed to `init_finetune_step_state` or a master-aware step when the precision policy keeps
  none, such as `master_params="never"`, float32 weights under `"auto"`, or stochastic parameter rounding. The state
  silently kept them before: a `"never"` policy trained float32 masters that the precision report denied, and the
  checkpoint stored them.

## [1.3.0] - 2026-10-15

Low-precision fine-tuning: explicit BF16/FP16 precision modes, master-free stochastic parameter rounding, and composite
steps that honor the whole precision policy. Detailed release notes are available in
[`docs/dev/releases/1.3.0.md`](docs/dev/releases/1.3.0.md).

### Added

- Add `PrecisionConfig.parameter_rounding="stochastic"` for master-free BF16 parameter storage. The composite and
  stateful steps draw rounding keys from `RNGStreams.stochastic_rounding`, which advances only with applied updates, and
  give each parameter partition independent noise.
- Report the resolved precision mode, master and moment storage, rounding, and parameter bytes in
  `OptimizerReport.precision` (`PrecisionReport`) and the manifest's `resolved_precision`.
- Add the `bf16_mixed_precision`, `bf16_master_free_precision`, and `fp16_mixed_precision` presets, and a `precision=`
  argument on every `*_from_plan` builder.
- Support gradient accumulation in `make_finetune_update_step`, and add `make_finetune_sam_step` for SAM/ASAM with
  master parameters, loss scaling, and stochastic parameter rounding.
- Register `FineTuneStepState`, `RNGStreams`, and `StepCounters` as PyTrees so composite steps run under `jax.jit` and
  `jax.lax.scan`.
- Add `make_step_state_checkpoint` and `step_state_from_checkpoint` for exact resume of a composite step state.
- Add `PrecisionConfig.min_loss_scale` and `max_loss_scale` bounds for dynamic loss scaling.
- Add `low_precision_update_metrics`, and master-parameter accounting in `optimizer_state_memory_summary` and
  `estimate_optimizer_state_memory`.
- Report `grads_finite` and `update_applied` in stateful step info.
- Document the precision modes, helper capabilities, and troubleshooting in
  [`docs/how-to/precision.md`](docs/how-to/precision.md), with a runnable example.

### Changed

- With declared collective axes, every parameter partition reaches the same accept or reject decision.
- Dynamic loss scaling lowers the scale only on gradient overflow and stays within its configured bounds.
- The perturbed pass of `make_sam_step` evaluates the model at the trainable dtype, and its microbatch sums, like those
  of the `LossBundle` steps, accumulate in the accumulation dtype.
- `init_finetune_step_state` validates supplied master parameters, and its default accumulation record holds no
  gradient-sized buffer.
- Complex trainable leaves keep complex master parameters instead of being rejected.
- Direct-parameter helpers warn when they ignore the bundle's master parameters or loss scaling, and reject stochastic
  parameter rounding. `make_state_checkpoint` warns when a policy that keeps masters omits them.
- Reject precision settings that had no effect: non-floating dtypes, a non-float32 `update_compute_dtype`, sub-float32
  master dtypes, an `accumulation_dtype` that differs from `AccumulationConfig.accumulate_dtype`, a non-float32
  `preconditioner_dtype` outside `kron_adam`, and quantized moments whose `moment_dtype` differs from the fallback
  dtype. `hybrid_kron_adam_from_plan` now honors `precision.preconditioner_dtype`.
- `validate_accumulation_complete` accepts a `FineTuneStepState`.

### Fixed

- Keep the state structure of master-aware steps stable when the policy keeps no masters, such as float32 weights under
  `master_params="auto"`. They return `None` for master parameters instead of a copy of the visible parameters, which
  made a jitted step recompile on its second call and stopped checkpoint templates from matching. Policies that keep
  masters still need them, and any loss-scale state, passed from the first call; the composite steps create both up
  front.
- Reject updates that overflow the visible dtype even when the gradients are finite.
- Compute global-norm clipping and SAM norms by promoting to float32 before squaring, so FP16 gradients above 256 no
  longer overflow, and apply the clip scale in float32.
- Project and square BF16 gradients in float32 in GaLore and APOLLO.
- Keep every NaN a NaN under BF16 stochastic rounding.
- Keep the precision of float64 and complex leaves in `make_master_params`.

## [1.2.1] - 2026-09-30

### Fixed

- Make plan and model-state structural fingerprints deterministic across Python processes, including supported static
  callables, partial arguments, dataclasses, and dtype metadata. Reject unsupported static metadata explicitly.

### Changed

- Introduce deterministic fingerprint format v1 and require its version during strict optimizer checkpoint restore. Old
  unversioned checkpoints are incompatible and must be regenerated; checkpoint schema and array format remain v1.

## [1.2.0] - 2026-09-24

Fine-tuning state, checkpoint, and update coordination improvements. Detailed release notes are available in
[`docs/dev/releases/1.2.0.md`](docs/dev/releases/1.2.0.md).

### Added

- Add bounded, non-executable array checkpoints with checksum and layout validation, including distributed saves and
  restores on a shared filesystem that store each replicated shard once. Restores follow the template's placement,
  accept shape-only `jax.ShapeDtypeStruct` templates, and assemble arrays across a changed mesh or partition.
- Add checkpoint-bound optimizer and EMA evaluation views, explicit update outcomes for accumulation windows, and a
  host-side check for incomplete accumulation.

### Changed

- Check logical checkpoint state structure and component presence, effective optimizer groups, and optional model
  identity and update position during restore. Existing schema-version-1 checkpoints remain readable using a matching
  restore template when needed.
- Qualify full-encoder and frozen-encoder query-model plans, stateful updates, and checkpoint replay with Meristax 2.4.0
  (released under its former name), and require it for the optional development integration.
- Document plan compilation, checkpoint migration, loss normalization, and evaluation-view ownership.

### Fixed

- Reject required group rules that select no trainable parameters, and report discarded accumulation windows without
  advancing their applied-update counters.
- Restore typed PRNG keys from array checkpoints on the minimum supported JAX version.
- Preserve model normalization state on rejected stateful steps, including SAM, and reject gradients that overflow when
  cast to the configured precision.

## [1.1.0] - 2026-09-05

Performance and maintenance improvements with the existing v1 public API, optimizer defaults, and checkpoint layouts
preserved. Detailed release notes are available in [`docs/dev/releases/1.1.0.md`](docs/dev/releases/1.1.0.md).

### Performance

- Compute GaLore SVD bases and transport projected moments only when a basis refresh is due; regenerate APOLLO
  projections only at their refresh cadence.
- Skip EMA/SWA parameter casting and averaging, and AdaLoRA rank allocation, outside their configured update boundaries.
- Stop Aurora conjugate-gradient matrix products after convergence while retaining differentiation through the solver.
- Use sequential JAX scans for SAM and `LossBundle` microbatch accumulation to reduce tracing and compilation work while
  retaining accumulation order.
- Cache Adam8 codebooks, construct quantized zero moments directly, and avoid unused PRNG splits while preserving
  stochastic-rounding key progression.
- Skip pure optimizer computations on rejected loss-scaled and stateful SAM steps, retaining collective participation
  and custom optimizer effects.
- Evaluate factorized AdamW learning-rate schedules once per parameter group and remove redundant PSGD preconditioner
  selection.
- Batch eligible optimizer-state transfers to the host.

### Changed

- Consolidate shared optimizer, schedule, compiler, update, and state traversal helpers, and use public Optax symbols
  where equivalent APIs are available.
- Consolidate duplicate test fixtures and cases, replace selected forwarding mocks with numerical references, and record
  readable v1 public API snapshots.
- Add regressions for conditional execution, microbatch totals, PRNG sequences, low-precision state, differentiation,
  and multi-device CPU sharding.
- Document the production and test simplification audits.

## [1.0.0] - 2026-07-13

The first stable API release. Detailed release notes are available in
[`docs/dev/releases/1.0.0.md`](docs/dev/releases/1.0.0.md), and 0.x users should read
[`docs/dev/releases/migrating-to-1.0.md`](docs/dev/releases/migrating-to-1.0.md).

### Added

- Plan-aware fine-tuning compilation, grouping, schedules, update-step helpers, averaging, state migration, diagnostics,
  and checkpoint manifests under `rollfast.finetune`.
- AdamW with blockwise 8-bit optimizer state.
- Muon, NorMuon/ContraMuon, Pion, RMNP, TrasMuon, SODA, GaLore, APOLLO, SAM, and Hyperball optimizer primitives and
  wrappers.
- Dimension-number helpers, mixed-precision policies, complex-parameter validation, partition-aware reductions, and
  optional Meristax integration.
- Public-import and optimizer-signature compatibility tests.

### Changed

- Python 3.12 or newer is required.
- Optax support is constrained to `>=0.2.8,<0.3.0` because Rollfast uses selected Optax implementation helpers.
- Public API, optimizer state, defaults, and checkpoint compatibility now follow the v1 stability policy.

### Security

- Pickle checkpoint loading is fail-closed unless callers explicitly pass `trusted=True`; non-executable backend-native
  formats remain recommended across trust boundaries.

[1.0.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.0.0
[1.1.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.1.0
[1.2.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.2.0
[1.2.1]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.2.1
[1.3.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.3.0
[1.4.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/commit/56a1d2bb4e2246771b67434be8e42d09ad886e62
[1.5.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.5.0
[1.6.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.6.0
[1.7.0]: https://gitlab.com/rhizome-labs/public/rollfast/-/tags/v1.7.0
[1.7.1]: https://github.com/RhizomeResearch/auxinax/tree/v1.7.1
[2.0.0]: https://github.com/RhizomeResearch/auxinax/tree/v2.0.0
[3.0.0]: https://github.com/RhizomeResearch/auxinax/tree/v3.0.0
