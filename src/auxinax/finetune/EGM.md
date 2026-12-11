# `auxinax.finetune`

## Overview

Plan-driven fine-tuning subsystem compiling parameter-group rules, learning-rate schedules, mixed-precision/quantization
policies, EMA/SWA/Schedule-Free evaluation views, stateful and SAM/ASAM update steps, paired adapter methods, AdaLoRA
rank controllers, dense or Flora gradient accumulation, optimizer state migration, diagnostics, host offloading, and
single-file or multi-host array checkpoints.

## Interface

- Protocols & Plan Validation (`[_protocols.py]`, `[validation.py]`, `[groups.py]`):

  - `PyTree`, `GroupSpecProtocol`, `FineTunePlanProtocol`, `CombinableFineTunePlanProtocol` (`[_protocols.py:__all__]`).
  - `NormalizedPlan`, `validate_plan`, `plan_fingerprint` (`[validation.py:__all__]`). `[_fingerprint.py]` encodes
    static PyTree metadata and key paths for reproducible plan fingerprints.
  - `compile_groups`, `matches_rule`, `preview_groups`, `unmatched_rule_warnings` (`[groups.py:__all__]`).

- Configuration, Recipes & Schedules (`[config.py]`, `[recipes.py]`, `[schedules.py]`):

  - `SCHEMA_VERSION`, `OptimizerConfig`, `ScheduleConfig`, `SchedulePoint`, `GradientPolicy`, `AccumulationConfig`,
    `PrecisionConfig`, `PrecisionReport`, `StateQuantizationConfig`, `GroupRule`, `PlanGroup`, `CompiledGroup`,
    `EMAConfig`, `SWAConfig`, `SAMConfig`, `ASAMConfig`, `AdaLoRAControllerConfig`, `GaLoreConfig`, `AdafactorConfig`,
    `DionConfig`, `Dion2Config`, `Dion3Config`, `APOLLOConfig`, `MuonConfig`, `NorMuonConfig`, `AuroraConfig`,
    `PrismConfig`, `KronConfig`, `SOAPConfig`, `ShampooConfig`, `ScheduleFreeConfig`, `LoRAPlusConfig`,
    `ShardingPolicy`, `StateOffloadPolicy`, `LossBundle`, `OptimizerReport`, `OptimizerBundle`, `AccumulationState`,
    `LossScaleState`, `StepCounters`, `RNGStreams`, `FineTuneStepState`, `AveragingSourceView` (`[config.py:__all__]`,
    `[__init__.py:__all__]`), plus module `Literal` type aliases `ScheduleKind`, `StepCounter`, `NonFinitePolicy`,
    `Normalization`, `SAMNorm`, `ParameterRounding`, `PrecisionMode`, and `OptimizerName` (`[config.py]`).
  - `DEFAULT_NO_DECAY_TAGS`, `FineTuneOptimizerRecipe`, `no_decay_rules`, `discriminative_adamw_rules`,
    `head_backbone_adamw`, `full_ft_adamw`, `partial_ft_adamw`, `linear_probe_adamw`, `lora_adamw`, `adapters_adamw`,
    `prompts_adamw`, `bitfit_adamw`, `bf16_mixed_precision`, `bf16_master_free_precision`, `fp16_mixed_precision`
    (`[recipes.py:__all__]`).
  - `build_schedule`, `preview_schedule` (`[schedules.py:__all__]`).

- Dense accumulation retains the Optax `MultiStepsState` layout. It sums or averages in at least FP32, preserves complex
  gradients, and runs the inner optimizer only on completed windows. Named collectives execute on every participant and
  counters select the committed result. A nonfinite primary objective invalidates a guarded window even when its
  derivative is finite.

- `AccumulationConfig.flora_rank` enables a one-sided FP32 sketch for eligible real matrices. Other leaves accumulate
  densely. A window stores a key used to regenerate its projections at the update boundary. Both compiled accumulation
  and the weighted loss-bundle step use this representation (`[flora.py]`).

- Optimizer Compilation, Transforms & Step Builders (`[builders.py]`, `[transforms.py]`, `[step.py]`,
  `[update_status.py]`):

  - `compile_optimizer`, `optimizer_from_plan`, `adamw_from_plan`, `adamw8_from_plan`, `galore_adamw_from_plan`,
    `apollo_adamw_from_plan`, `schedule_free_adam_from_plan`, `hybrid_aurora_adam_from_plan`,
    `hybrid_prism_adam_from_plan`, `hybrid_kron_adam_from_plan`, `muon_adam_from_plan`, `estimate_optimizer_state`
    (`[builders.py:__all__]`).
  - `AlwaysSkipNonFiniteState`, `always_skip_nonfinite`, `clip_by_global_norm` (`[transforms.py:__all__]`).
  - `init_finetune_step_state`, `init_accumulation_state`, `init_loss_scale_state` (`[step.py:init_loss_scale_state]`,
    re-exported in `[__init__.py:__all__]`), `init_rng_streams`, `init_step_counters`, `make_master_params`,
    `make_update_step`, `make_plan_update_step`, `make_master_update_step`, `make_plan_master_update_step`,
    `make_loss_scaled_master_update_step`, `make_plan_loss_scaled_master_update_step`,
    `make_stateful_loss_scaled_master_update_step`, `make_finetune_update_step`, `make_skip_attempt_step`,
    `make_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`, `make_accumulating_loss_bundle_update_step`,
    `make_sam_step`, `make_stateful_sam_step`, `make_finetune_sam_step`, `sam_cost_report`, `ModelStateAggregator`,
    `SAMStepInfo`, `StatefulStepInfo`, `StatefulSAMStepInfo`, `AccumulatingLossBundleInfo` (`[step.py:__all__]`).
  - `UpdateStatus`, `validate_accumulation_complete` (`[update_status.py:__all__]`).

- Controllers, Evaluation, Diagnostics, Offload & Checkpoints (`[adalora.py]`, `[averaging.py]`, `[evaluation.py]`,
  `[diagnostics.py]`, `[offload.py]`, `[serialization.py]`, `[array_storage.py]`, `[state_migration.py]`,
  `[reconfigure.py]`):

  - `AdaLoRAController`, `AdaLoRAState`, `make_adalora_controller`, `adalora_triplet_importance`, `allocate_rank_mask`
    (`[adalora.py:__all__]`).
  - `AveragingState` (`[__init__.py:__all__]`), plus submodule exports `averaging_enabled`, `default_eval_view`,
    `eval_views`, `make_averaging_eval_fn`, `wrap_with_averaging` (`[averaging.py:__all__]`) and `EvalFn`
    (`[averaging.py:EvalFn]`); `EvaluationView`, `bind_evaluation_view` (`[evaluation.py:__all__]`).
  - `StateLeafSummary`, `OptimizerStateMemorySummary`, `OptimizerStateMemoryEstimate`, `optimizer_state_memory_summary`,
    `estimate_optimizer_state_memory`, `low_precision_update_metrics` (`[diagnostics.py:__all__]`).
  - `with_state_offload`, `offload_optimizer_state`, `restore_offloaded_optimizer_state`, `state_offload_manifest`
    (`[offload.py:__all__]`).
  - `OptimizerStateCheckpoint`, `OptimizerStateRestoreError`, `state_manifest`, `make_state_checkpoint`,
    `make_step_state_checkpoint`, `step_state_from_checkpoint`, `restore_state_checkpoint`, `save_state_checkpoint`,
    `load_state_checkpoint` (`[serialization.py:__all__]`).
  - `ArrayCheckpointLimits`, `save_array_state_checkpoint`, `load_array_state_checkpoint`
    (`[array_storage.py:__all__]`).
  - `StatePolicy`, `CounterPolicy`, `OptimizerMigrationReport`, `StateTransferReport`, `reconfigure_optimizer`,
    `transfer_optimizer_state` (`[state_migration.py:__all__]`, re-exported by `[reconfigure.py:__all__]`).

- `compile_optimizer(convolution_spec=...)` accepts an explicit layout tree or an Equinox routing mode. Muon, NorMuon
  and original PRISM support Fourier kernels. Aurora, Dion/Dion2/Dion3, GaLore and APOLLO support groupwise flattening
  or delegation. The manifest records matrix axes, convolution layouts and delegated leaves by logical parameter ID
  under `method_config["convolution_routes"]`.
  [Routing guide](../../../docs/finetuning/research_profiles.md#convolution-kernels)

- `compile_optimizer(method=...)` and `FineTuneOptimizerRecipe.method` accept typed projected, tensor, hybrid,
  Schedule-Free and paired adapter methods. `Dion3Config` serializes and forwards the Gram recurrence, symmetric kernel
  and polar dtype choices. `LoRAPlusConfig` controls the A/B ratio and anchor. Grouped AdamW derives per-group Magma
  keys from the compiler key. Projected plans enable Magma only on explicit AdamW groups. The compiler rejects Magma
  when the chosen plan has no implementation for it.

- A `ScheduleFreeConfig` given with an `adamw`-named `OptimizerConfig` compiles with `b1=0.0`, because `sf_b1` is the
  method's momentum (`[builders.py:_resolve_method]`); ScheduleFree+ and a config named `schedule_free_adam` keep their
  `b1`. Passed as `method=` over a recipe written for another optimizer, it keeps the recipe schedule's warmup and sets
  `end_lr_ratio=1.0` unless `schedule=` is given (`[builders.py:compile_optimizer]`).

- `[adapter_optim.py]` binds `AdapterPair` logical IDs with their forward scale. `LoRAFAConfig.gradient_input` selects
  whether the optimizer applies the frozen-A correction or the model already supplied corrected gradients.
  `LoRAProConfig` uses FP32 dense-equivalent Adam moments for each pair. The zero-B shortcut depends on the current
  factors, including when a fresh optimizer is initialized from trained adapters.

- `AdaLoRATriplet` and `AdaLoRAFactorState` support per-weight importance and cadence on applied updates. The
  orthogonality penalty is a model loss and lives in Meristax. Composite checkpoints include optional rank state.

- `estimate_optimizer_state_memory` uses abstract initialization for every family in
  `[builders.py:_TRACED_STATE_FAMILIES]` (the Dion family, Adafactor, SOAP, Shampoo, Muon, NorMuon, Aurora, PRISM,
  Schedule-Free, projected and paired-adapter methods) and for bundles with multi-step accumulation or explicit
  convolution routes. Single-step AdamW, AdamW8 and Kron use per-leaf models. A hypothetical Kron factor dtype also uses
  the per-leaf model; AdamW8 estimates use the same group and size eligibility rules as the optimizer
  (`[state_estimation.py]`). `OptimizerReport.estimated_state_bytes` counts the complete wrapped state for accumulation
  and convolution routes. For single-step plain AdamW and AdamW8 it counts moments, for GaLore and APOLLO it counts
  projected storage, and for research transforms it counts the inner state. Complex Adam stores a real squared
  magnitude. Measured reports count shard bytes on each addressable device, including replicas. Diagnostics and
  migration share state traversal and path encoding in `[_state_tree.py]`.

## Invariants

- Plan alignment and group-spec rules (`[validation.py:validate_plan]`, `[groups.py:compile_groups]`,
  `[builders.py:_validate_complex_plan_compatibility]`): `trainable`, `frozen`, `labels`, and `identities` must share an
  identical PyTree structure (`None` as leaf); every active trainable leaf must be `jnp.inexact` with `frozen is None`,
  a non-`"frozen"` group label in `group_specs`, and a unique `logical_id`; `*_no_decay` specs require
  `weight_decay == False` (`GroupRule` cannot re-enable decay on undecayed plan groups). The compiler permits complex
  trainable leaves for plain AdamW and the Aurora, PRISM, Muon, NorMuon and Kron hybrids. The matrix/Adam hybrids
  delegate complex leaves to Adam. Other compiler families reject complex trainable parameters during validation.

- Schedule clocks, fail-closed config variants, and evaluation views (`[config.py:ScheduleConfig]`,
  `[builders.py:_SCHEDULE_CLOCK_STATES]`, `[builders.py:_require_optimizer_schedule_clock]`,
  `[builders.py:_apply_gradient_policy]`, `[averaging.py:_require_initialized]`): `ScheduleConfig.total_steps` counts
  intervals of `steps_per_interval` updates while `total_updates` (`total_steps * steps_per_interval`) drives
  `OptimizerReport.total_steps`, SWA start steps, and default previews; `step_counter="attempt"` advances only
  `ScaleByScheduleState` and `_FactorizedAdamWState` counts on rejected/skipped attempts and is forbidden
  (`NotImplementedError`) for Schedule-Free Adam, GaLore, APOLLO, Adafactor, Dion/Dion2/Dion3, SOAP, Shampoo, LoRA-FA
  and LoRA-Pro, whose learning-rate counts also drive optimizer state. Several `Literal`-typed config options fail
  closed (`ScheduleConfig(step_counter="micro")`, `GradientPolicy(nonfinite="raise")`, non-default `AccumulationConfig`
  remainder/reduction/finite policies, `PrecisionConfig` with `update_compute_dtype != float32` or
  `cast_back != "nearest"`, `GaLoreConfig(basis_method != "svd")`, and non-`"adamw"` `fallback_optimizer` on
  `APOLLOConfig`/`MuonConfig`). `MuonConfig` and `NorMuonConfig` use `beta1` and `ns_iters`. `MuonConfig.from_dict` also
  reads the earlier field names. Enabled EMA/SWA wrappers require current parameters on `update`, and resolving `"ema"`
  or `"swa"` views via `eval_params` requires host execution outside `jax.jit` (`TypeError` on tracers) with `count > 0`
  (`ValueError`).

- Precision, accumulation, and CUDA-graph-safe step commits (`[_precision.py:validate_precision]`,
  `[transforms.py:always_skip_nonfinite]`, `[step.py:_check_accumulation_guard]`, `[step.py:_commit_optimizer_result]`,
  `[step.py:_make_sam_core]`): `PrecisionConfig.accumulation_dtype` must equal `AccumulationConfig.accumulate_dtype`;
  `parameter_rounding="stochastic"` requires `master_params="never"`, at least one BF16 trainable leaf, and an owned
  rounding stream in the step. Wider trainable leaves may coexist with BF16. FP16 leaves require a different policy.
  Loss-scaled and stateful master step builders (`make_loss_scaled_master_update_step`,
  `make_plan_loss_scaled_master_update_step`, `make_stateful_loss_scaled_master_update_step`,
  `make_finetune_update_step`) require `gradient_policy.nonfinite="skip"` when `accumulation.steps > 1`
  (`NotImplementedError`); SAM builders, `make_skip_attempt_step`, and `make_accumulating_loss_bundle_update_step`
  require `optimizer.accumulation_config.steps == 1` (with `make_accumulating_loss_bundle_update_step` taking its own
  `accumulation.steps > 1` config). Step commits, `always_skip_nonfinite`, and EMA/SWA updates select via `jnp.where`
  without `jax.lax.cond`. Finiteness and acceptance require agreement across the declared parameter-partition axes. The
  weighted step gates reconstruction and the optimizer update on a complete finite window
  (`[step.py:_agree_across_axes]`).

- Checkpoint trust boundaries and schema compatibility (`[serialization.py:load_state_checkpoint]`,
  `[serialization.py:make_step_state_checkpoint]`, `[serialization.py:_compatibility_view]`,
  `[_checkpoint_tree.py:_FIELD_SCHEMA_DATACLASSES]`, `[array_storage.py:_prepare_array_load]`,
  `[array_storage.py:_reject_symlinked_parents]`, `[array_storage.py:_open_checkpoint_file]`): `load_state_checkpoint`
  refuses to unpickle unless `trusted=True` (`OptimizerStateRestoreError`); `make_step_state_checkpoint` stores optional
  `adalora_state`; `RNGStreams` and `StepCounters` retain `"dataclass"` schema kind in `_FIELD_SCHEMA_DATACLASSES`;
  strict manifest restore backfills `_PRECISION_FIELDS_ADDED_IN_1_3` and `_SCHEDULE_FIELDS_ADDED_AFTER_1_4`; array
  checkpoint I/O rejects symlinked parent directories (`_reject_symlinked_parents`) and opens checkpoint files with
  `O_NOFOLLOW` + `S_ISREG`, enforces `ArrayCheckpointLimits` and SHA-256 checksums before NPY header parsing, requires
  gapless shard grids, and enforces cross-process generation agreement. Restoring to a concrete uncommitted
  single-device template keeps the leaf movable for the next sharded JIT call. Array checkpoints index typed PRNG keys
  by logical key coordinates. The trailing key-word dimension belongs to each shard's payload. Both concrete and
  shape-only templates supply the typed key dtype for reconstruction.

- Historical checkpoints (`[serialization.py:_validate_checkpoint_schema]`,
  `[serialization.py:_validate_update_equations]`). Rollfast 1.x formats raise `OptimizerStateRestoreError`. For Auxinax
  2.x checkpoints the reader checks the saved update equations even with `strict=False`. Older GaLore and APOLLO
  equations, missing Adam fallback momentum settings in Muon/Aurora/PRISM, or missing Schedule-Free averaging settings
  require a weights-only warm start in 3.x.
  [Compatibility by optimizer](../../../docs/finetuning/compatibility.md#resuming-a-2x-run)

- Standalone weighted windows carry their config as static PyTree metadata. Strict array restore checks the separately
  recorded `external_accumulation_config` against the template and checks legacy pending counts after reading the
  arrays.

- Staged transfers resolve indexed and parameter-shaped storage via logical IDs. Projected moments and their coordinates
  transfer together. Clock reports distinguish groups that restart from groups that keep their counts. The finite guard
  shares the step helpers' parameter-partition agreement rule.

## Side Effects

- Import-time PyTree registration (`[config.py:LossBundle]`, `[config.py:AccumulationState]`,
  `[config.py:StepCounters]`, `[config.py:RNGStreams]`, `[config.py:FineTuneStepState]`): Registers frozen dataclasses
  in JAX's global PyTree node registry at import time.

- Filesystem checkpoint I/O (`[serialization.py:save_state_checkpoint]`, `[serialization.py:load_state_checkpoint]`,
  `[array_storage.py:save_array_state_checkpoint]`, `[array_storage.py:load_array_state_checkpoint]`): Writes/fsyncs
  atomic pickle files or multi-rank `.{name}.generations/{generation}/rank-*/*.npy` shard directories and JSON
  manifests, and reads checkpoint files from disk.

- Device-host transfers, collectives & warnings (`[offload.py:offload_optimizer_state]`,
  `[offload.py:restore_offloaded_optimizer_state]`, `[evaluation.py:bind_evaluation_view]`,
  `[averaging.py:_require_initialized]`, `[update_status.py:validate_accumulation_complete]`,
  `[schedules.py:preview_schedule]`, `[adalora.py:AdaLoRAController.rank_report]`, `[step.py:_agree_across_axes]`,
  `[array_storage.py:save_array_state_checkpoint]`, `[array_storage.py:load_array_state_checkpoint]`,
  `[step.py:_check_direct_precision]`, `[serialization.py:make_state_checkpoint]`): Transfers arrays/counters between
  device and host via `jax.device_get` / `jax.device_put`, runs SPMD and multi-host collectives (`jax.lax.psum`,
  `process_allgather`, `broadcast_one_to_all`), queries `importlib.metadata.version("auxinax")` in
  `OptimizerBundle.manifest()`, and emits `UserWarning` via `warnings.warn` when master parameters or loss scaling are
  bypassed.

## Verification

- Run the plan and step tests together with their mesh and research-profile checks:

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
      tests/finetune tests/test_multidevice_cpu.py tests/test_research_profiles.py tests/test_convolution.py
  ```
