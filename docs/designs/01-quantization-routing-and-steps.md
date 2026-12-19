# Quantization-Aware Parameter Routing, Wrapped-Layer Discovery, and Step Hooks

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-10

______________________________________________________________________

## Overview

Auxinax `3.0.0` needs zero-optional-dependency support for Quantization-Aware Training (QAT), QLoRA fine-tuning, and
running model-state observers produced by pure-JAX quantization libraries such as Lignax and model frameworks such as
Meristax `3.0.0`. This specification (`01-quantization-routing-and-steps.md`, referred to as Spec `01`) defines the core
layer: how `auxinax.optim` and `auxinax.finetune` route quantization-tagged parameter groups, protect wrapped Equinox
weights and standalone Optax loops from silent corruption, thread a dedicated quantization PRNG stream and window-atomic
model-state aggregation through training steps, and enforce idempotent parameter feasibility projections across training
updates and evaluation views (`EMA`, `SWA`, and `Schedule-Free`).

Base `import auxinax` remains strictly dependent on `jax` and `optax`. Spec `01` owns only low-level compiler, routing,
wrapped-layer, PRNG, model-state, and projection mechanics. User-facing zero-optional-dependency QAT and `E2E-QP`
recipes (`qat_group_rules`, `qat_adamw`, `qat_scale_only_adamw`), `C-AdamW` for `adamw` and `adamw8`, opt-in dynamic
`project_params_takes_frozen=True` projection, quantized-closure warnings, and 0-child registered PyTree checkpointing
live in companion Spec `02`
([02-qat-recipes-cautious-adamw-and-dynamic-projection.md](02-qat-recipes-cautious-adamw-and-dynamic-projection.md),
implemented). Low-precision leaf storage (`_storage.py`), immutable `StateCodec` (`CompandedCodec`, `SplitCodec`,
`Blockwise8Codec`), split BF16+INT8 masters, optional lazy `auxinax.integrations.lignax`, and `LignaxQSpecCodec` live in
companion Spec `03` ([03-low-precision-storage-and-codecs.md](03-low-precision-storage-and-codecs.md), implemented).

## The Problem

The design addresses six failure modes in plan-driven fine-tuning (`auxinax.finetune`) and standalone optimizer usage
(`auxinax.optim`). The following cases describe the behavior of an unprotected optimizer.

1. **Rank- and size-based heuristics corrupt learned quantizer scales and zero points.** Quantizers that preserve
   broadcast axes (`keepdims=True`, negative-from-right reduction axes) produce scale and zero-point tensors with shapes
   such as `(out_features, 1)`, `(out_channels, 1, 1, 1)`, or `(out_features, in_features // 32)`. Because `ndim >= 2`
   and blockwise scale sizes routinely exceed `4096`:

   - Hybrid matrix builders (`muon_adam`, `normuon_adam`, `aurora_adam`, `prism_adam`, `kron_adam`) and research
     builders (`dion`, `dion2`, `dion3`, `soap`, `shampoo`, `adafactor`, `lora_fa`, `lora_pro`) reject mixed
     `group.optimizer == "adamw"` overrides and treat 2D quantizer scales as weight matrices—orthogonalizing them via
     Newton-Schulz, low-rank projecting them, or allocating Kronecker factors for them. Even when hybrid builders
     delegate to AdamW, `compile_optimizer` overwrites `optimizer.b1` with matrix momentum (`0.95`) before building
     groups.
   - Plans that omit `weight_decay=False` on `"quant.scale"` decay step sizes centered at `1.0` toward `0.0`, and
     `validate_plan` does not reject plans that merge quantizer parameters (`"quant.scale"`, `"quant.zero_point"`) and
     latent weights (`"quant.latent"`) under one group label.
   - `StateQuantizationConfig.keep_fp32_tags` only gates 8-bit `adamw8` and falls back to `fallback_dtype`, so
     `PrecisionConfig(moment_dtype=jnp.bfloat16)` silently stores quantizer scale moments in BF16 across
     `_adamw_for_group` and `_build_factorized_adamw_transform`.
   - `flora._eligible` (`src/auxinax/finetune/flora.py`) sketches every real 2D tensor with `min(shape) >= 128` and
     `max(shape) <= 16 * min(shape)`, matching 2D blockwise scale tensors and corrupting scale gradients with rank-$r$
     Gaussian sketches.
   - `_sam_perturb_mask` (`src/auxinax/finetune/step.py`) excludes only `"bias"` and `"norm"`, so Sharpness-Aware
     Minimization (`SAM`) and Adaptive SAM (`ASAM`) ascent perturbations push `raw_scale` below `eps` or
     `raw_zero_point` outside `[0, 1]` on Pass 2.

1. **Missing freeze horizons, static-enum fingerprinting crashes, and drifting state-size estimates.**

   - `GroupRule` and `CompiledGroup` have no per-group freeze horizon, preventing zero-state scale freezing during QAT
     cooldown while latent weights finish settling.
   - `encode_static` (`src/auxinax/finetune/_fingerprint.py`) rejects `enum.Enum` static metadata carried by third-party
     PyTrees, raising `TypeError` in `plan_fingerprint`.
   - `compile_optimizer` (`src/auxinax/finetune/builders.py`) and `estimate_optimizer_state_memory`
     (`src/auxinax/finetune/diagnostics.py`) diverge on traced vs. analytic state estimation for mixed-optimizer,
     forced-FP32-scale, `kron_adam`, and research-family bundles, causing `bundle.report.estimated_state_bytes` to
     disagree with `estimate_optimizer_state_memory` and actual initialized state bytes.

1. **Wrapped weight containers break Equinox discovery and standalone `auxinax.optim` corrupts frozen payloads.**

   - `equinox_convolution_spec` (`src/auxinax/optim/convolution.py`) matches only `path == (GetAttrKey("weight"),)` and
     `_make_equinox_matrix_spec` (`src/auxinax/optim/dimension_numbers.py`) reads `layer.weight.ndim` directly. When an
     Equinox `Linear`, `Conv`, `ConvTranspose`, or custom layer holds a `.weight`-wrapping PyTree container (such as
     `lignax.FakeQuantized`), both helpers either drop the layer into AdamW, route 2D sibling `raw_scale` leaves into
     matrix updates, or fail. Similarly, default matrix/Hyperball/Dion partitioners route 2D sibling `raw_scale` leaves
     into matrix or sphere updates.
   - Standalone `auxinax.optim` transforms and `apply_updates` do not reject integer array leaves. Passing an
     unpartitioned quantized model (containing frozen `int8`/`int4`/`uint8` payloads) allocates FP32 optimizer moments
     for frozen weights (8 bytes per parameter for two FP32 moments—56 GB on a 7B model) and silently truncates
     fractional updates back to integers. Passing active `"quant.frozen"` float scales (such as `StaticQuantizer.scale`
     or `LearnedQuantizer.base_scale`) directly into standalone transforms corrupts frozen calibration buffers via
     decoupled weight decay or matrix updates.

1. **No uniform, CUDA-graph-preserving mechanism enforces parameter feasibility across commits and evaluation views.**
   Latent QAT weights drift unboundedly in dead Straight-Through Estimator (`STE`) regions unless projected back to
   representable bounds (for example via `lignax.clip_latent`), and learned scales/zero points must stay within
   `[eps, +inf)` and `[0, 1]`. Today:

   - `OptimizerBundle` and the 14 parameter-updating step builders in `src/auxinax/finetune/step.py` have no built-in
     feasibility projection path, forcing custom loops and step builders to wire duplicate post-update callbacks.
   - `wrap_with_averaging` (`src/auxinax/finetune/averaging.py`) updates `ema_params` and `swa_params` *inside*
     `bundle.tx.update` before outer step code runs, so an outer projection lets unclipped spikes enter Exponential
     Moving Average (`EMA`) and Stochastic Weight Averaging (`SWA`) buffers and fails when `bundle.eval_params` runs
     without `plan.frozen`.
   - `ScheduleFreeState` (`src/auxinax/schedules/schedulefree.py`) reconstructs the averaged iterate implicitly via
     $x_t = (y_t - (1 - \beta_1) z_t)/\beta_1$. Projecting $y_{t+1}$ outside `schedule_free` while leaving $z_{t+1}$
     unconstrained injects $1/\beta_1$-amplified drift in the opposite direction into `schedule_free_eval_params`.
   - Applying saturating projections such as `jnp.clip` before finiteness checks turns `+/-inf` overflows into finite
     boundary commits, corrupting optimizer moments.

1. **Forward stochastic quantization and low-precision compute need independent randomness.** A state carrying only
   `(forward, sam, stochastic_rounding)` couples these draws to dropout, perturbations or parameter storage. Stochastic
   fake quantization (`lignax.resolve(..., key=...)`), NVFP4 gradient rounding and randomized Hadamard transforms need a
   dedicated, checkpointed per-microbatch key that replays identically across SAM Pass 1 and Pass 2 without pre-folding
   `jax.lax.axis_index` or shifting user batch `*args` in `loss_fn`.

1. **Running model-state aggregation is neither two-stage per-leaf nor window-atomic across accumulated microbatches.**
   `ModelStateAggregator` (`src/auxinax/finetune/step.py`) applies one binary function to the entire `model_state`
   PyTree, so a model carrying both running averages and peak `amax` tensors cannot dispatch different intra-window and
   inter-step reductions per leaf. Passing `model_state_aggregator` with default `state_policy="frozen"` silently
   discards updates, observer updates have no scheduled freeze horizon, and `_make_stateful_master_step` mutates
   `model_state` on every finite microbatch rather than rolling back when a later microbatch in an accumulation window
   overflows.

## Goals

- **Zero base-import regression:** `import auxinax` loads strictly `jax` and `optax`, verified in an isolated minimal
  environment and in a fresh process with `lignax`, `equinox`, and `meristax` installed.
- **Safe default QAT routing across all 18 compiler families:** Groups tagged or roled `"quant.scale"` or
  `"quant.zero_point"` automatically route to zero-decay, forced-FP32-moment AdamW (`adam_b1`, never matrix `beta1`),
  bypass Flora sketching and SAM/ASAM perturbations, support per-group freeze horizons (`freeze_after_steps` /
  `freeze_after_fraction`) with state-migration continuity, and report matching state estimates and JSON-safe group
  tables.
- **Wrapped-weight discovery and standalone fail-fast safety:** Equinox spec builders and default matrix/Hyperball/Dion
  partitioners unwrap `.weight`-wrapping PyTree containers and exclude sibling quantizer leaves (including scale-only
  `weight=None` wrappers) without importing `lignax` or misclassifying composite modules. Stateful standalone optimizers
  and active update leaves reject non-inexact arrays (`TypeError`) and passive-detect active `"quant.frozen"` Lignax
  buffers (`ValueError`).
- **Single-surface, single-CUDA-graph feasibility projection:** `OptimizerBundle.project_params_fn` and
  `OptimizerBundle.apply_updates` enforce validated, overflow-preserving feasibility projection across custom loops, all
  14 parameter-updating step builders, `EMA`/`SWA`, and single-outer `Schedule-Free` with zero `jax.lax.cond` or
  `_run_if` graph splits and zero FP32 master HBM double-buffering.
- **Checkpointed quantization PRNG and window-atomic per-leaf `model_state`:** `RNGStreams.quantization` delivers
  checkpointed, SAM-replayed per-microbatch quantization keys without altering existing streams, while two-stage
  `make_leaf_state_aggregator` and `freeze_model_state_after_steps` reuse `FineTuneStepState.accumulation` for
  window-atomic rollback and unbiased intra-window/inter-step reductions.

## Non-Goals

- **User-facing QAT recipes, `C-AdamW`, and dynamic `frozen` projection:** Zero-optional-dependency QAT / `E2E-QP`
  recipes (`GroupRule.terms_any`, `GroupRule.forbidden`, `qat_group_rules`, `qat_adamw`, `qat_scale_only_adamw`),
  `C-AdamW` for `adamw` and `adamw8`, opt-in dynamic `project_params_takes_frozen=True` projection, quantized-closure
  warnings, and 0-child registered PyTree checkpointing belong in companion Spec `02`
  ([02-qat-recipes-cautious-adamw-and-dynamic-projection.md](02-qat-recipes-cautious-adamw-and-dynamic-projection.md),
  implemented).
- **Low-precision storage refactor, state codecs, and optional `lignax` integration:** Private `_storage.py`, public
  `StateCodec` / `EncodedStateLeaf`, `_checkpoint_tree.py` codec `metadata()`, `CompandedCodec` 8-bit moments, non-QAT
  BF16 `Split` (`bf16+int8`) parameter residuals, lazy `auxinax.integrations.lignax`, `LignaxQSpecCodec`, and optional
  `lignax` extra declarations belong in companion Spec `03`
  ([03-low-precision-storage-and-codecs.md](03-low-precision-storage-and-codecs.md), implemented).
- **Direct latent-free grid parameter updates and public delayed FP8 scaling.** Grid updates depend on upstream
  `lignax.grids(model)`. The [observed step](#53-observing-both-sides-of-differentiation) exercises delayed scaling in
  benchmarks only. Public step builders have no FP8 history contract.
- **Companion Meristax changes:** Stateless lazy `lignax.leaf_roles` tag delegation (emitting `"quant.latent"`,
  `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`, `"buffer"`), `LoRALinear` over `QArray`, activation sites,
  packed checkpoints, and ONNX export live in the Meristax repository.
- **Unreleased `3.0.0` legacy shims:** Auxinax `3.0.0` is unreleased; `RNGStreams`, `CompiledGroup`, `GroupRule`,
  `SAMConfig`, and `OptimizerBundle` are finalized directly for `3.0.0` under the clean `SCHEMA_VERSION = 1` checkpoint
  baseline (with pre-PyPI `1.x`/`2.x` manifest and checkpoint backfill shims removed in Spec `03` while retaining
  `tests/compat/public_api_v2.json` for historical API diffing).

## Open Questions

None. All five design questions are resolved in the Technical Plan below:

- Quantizer-group override precedence: [Section 1.2](#12-specificity-gated-precedence-in-compile_groups) and
  [Alternative B](#alternative-b-low-priority-default-rules-priority-1-or-hard-non-overridable-invariant-in-compile_groups).
- Per-group freeze horizons and state migration:
  [Section 1.3](#13-per-group-freeze-horizon-schema-outer-freeze_groups-and-state-migration) and
  [Alternative C](#alternative-c-schedule-level-zeroing-lr--00-or-per-group-inner-freeze-wrappers).
- `Schedule-Free` non-averaging scale routing and coupled projection:
  [Section 2.2](#22-uniform-builder-routing-across-all-five-builder-families),
  [Section 4.3](#43-schedule-free-coupled-projection), and
  [Alternative D](#alternative-d-outer-optaxmulti_transform-partitioning-around-schedule_free).
- Window-atomic `model_state` buffering and unpacked step arity:
  [Section 5.2](#52-window-atomic-model_state-aggregation-and-make_leaf_state_aggregator) and
  [Alternative F](#alternative-f-adding-a-separate-pendingmodelstate-type-and-widening-unpacked-step-signatures).
- Dedicated `RNGStreams.quantization` stream vs. folding from `forward`: [Section 5.1](#51-rngstreamsquantization) and
  [Alternative I](#alternative-i-deriving-quantization-keys-via-fold_inforward_key--instead-of-a-dedicated-rngstreamsquantization-field).

## Critical User Journeys (CUJs)

### CUJ 1: Hybrid Matrix or Research Optimizer QAT with Automatic Scale Protection, SAM, and Scale Freezing

- **Given**: A `FineTunePlan` for a quantized Vision Transformer whose `group_specs` separate `"quant.latent"` (2D/4D
  latent weights), `"quant.scale"` (2D `(out, 1)` and `(out, in // 32)` step sizes), `"quant.zero_point"`, and
  unquantized float head/embedding weights—plus static PyTree metadata containing an `enum.Enum` field—configured with:
  - `PrecisionConfig(moment_dtype=jnp.bfloat16)` for BF16-moment-capable builders (`MuonConfig`, `KronConfig`, `AdamW`),
    and FP32 `PrecisionConfig()` for FP32-only research builders (`Dion3Config`, `SOAPConfig`, `LoRAProConfig`);
  - Flora gradient accumulation (`accumulation.flora_rank = 64`), `SAMConfig()` (default `perturb_quant_params=False`),
    and a scale-freeze rule at `freeze_after_fraction=0.75` resolved against `schedule.total_updates`.
- **When**: The user calls `compile_optimizer(plan, ...)` (or `muon_adam_from_plan` / `hybrid_*_from_plan`) and runs
  training steps via `make_finetune_update_step` or `make_finetune_sam_step`.
- **Then**:
  - `plan_fingerprint` succeeds on the `enum.Enum` static metadata.
  - `"quant.scale"` and `"quant.zero_point"` groups automatically route to zero-decay FP32-moment AdamW using `adam_b1`
    (not matrix `beta1`), accumulate densely in FP32 without Flora sketching, and are excluded from SAM/ASAM ascent
    perturbations.
  - `OptimizerReport` and `bundle.manifest()` display exact routed optimizer names, per-group `state_policies`, and
    `freeze_after_steps`. `bundle.report.estimated_state_bytes` matches
    `estimate_optimizer_state_memory(...).total_bytes` (and matches `tree_state_nbytes(bundle.init(...))` on traced
    bundles).
  - After `freeze_after_steps`, quantizer scale and zero-point updates are exact zeros across all subsequent steps,
    their gradients no longer affect global-norm clipping or `bundle.update` non-finite checks, and latent weights
    continue training through cooldown.

### CUJ 2: Feasibility-Projected QAT Across Custom Loops, `EMA`, `SWA`, and `Schedule-Free` on a Single CUDA Graph

- **Given**: A QAT `FineTunePlan` paired with an idempotent `project_params_fn: Callable[[Trainable], Trainable]` bound
  on `compile_optimizer` (capturing only lightweight static quantizer scale metadata, never `plan.frozen`, to clamp
  latent weights to `[lo, hi]` and `raw_scale >= eps`), with `EMAConfig(enabled=True)`, `SWAConfig(enabled=True)`, or
  `ScheduleFreeConfig()` (where `"quant.scale"` / `"quant.zero_point"` groups use non-averaging AdamW with
  `adam_b1=0.9`), and `accumulation.steps == 1`.
- **When**: The user runs either `jax.jit(make_finetune_update_step(...))` or a custom JAX loop calling
  `bundle.update(...)` followed by `bundle.apply_updates(params, updates)` for $N$ steps, then evaluates using
  `bundle.eval_params(trainable, state, view="ema" | "swa" | "schedule_free")` or `bind_evaluation_view`.
- **Then**:
  - Traced HLO contains zero top-level `jax.lax.cond` primitives and zero `_run_if` `while_loop` CUDA-graph splits.
  - On master-parameter runs, projection applies to FP32 masters *before* casting down to visible parameters; fused
    elementwise non-finite preservation ensures saturating projections (e.g., `jnp.clip`) never mask `+/-inf` overflows
    into finite commits on guarded steps; structure/shape/dtype-mutating projections fail fast at trace time with
    `ValueError`.
  - `EMA` and `SWA` accumulate projected iterates (`source_view="schedule_free_eval"` remains uncorrupted and
    `Schedule-Free` is never double-projected), `Schedule-Free` projects an unmasked `(z_next, non_participating_next)`
    candidate tree without $1/\beta_1$ extrapolation drift while leaving scale leaves on standard AdamW, and
    `bundle.eval_params` returns feasible parameters without needing `plan.frozen` or raising
    `lignax.PartitionedNodeError`.

### CUJ 3: Checkpointed Stochastic Quantization PRNG Across Microbatch Accumulation and Two-Pass SAM

- **Given**: A stateful fine-tuning step (`make_finetune_update_step` or `make_finetune_sam_step`) built with
  `pass_quantization_key=True`, a `loss_fn(model, model_state, forward_key, *batch, quantization_key=None)` accepting
  `quantization_key` by keyword, and `step_state = init_finetune_step_state(bundle, trainable, rng_seed=42)`.
- **When**: The user trains across `accumulation.steps > 1` microbatches (including an injected non-finite microbatch),
  runs two-pass SAM, saves an array checkpoint (`save_array_state_checkpoint`), reloads on a 4-device CPU mesh, and
  resumes training.
- **Then**:
  - `init_rng_streams` produces bit-identical `forward`, `sam`, and `stochastic_rounding` keys compared to 3-stream
    `RNGStreams`, and passing a `loss_fn` that does not accept `quantization_key` raises Python's native `TypeError` on
    the first traced call (without rejecting valid `jax.checkpoint` or C-wrapped callables).
  - Each finite committed microbatch receives a fresh `quantization_key` (never pre-folded with `axis_index`) exposed on
    `StatefulStepInfo.quantization_key`, SAM Pass 1 and Pass 2 replay the identical `quantization_key`, and non-finite
    rejected microbatches do not advance `rng.quantization`.
  - Restoring from checkpoint reproduces bit-identical subsequent `quantization_key` draws and parameter updates.

### CUJ 4: Window-Atomic Two-Stage Per-Leaf `model_state` Aggregation with Scheduled Freeze

- **Given**: A model carrying mixed `model_state` (running EMA tensors and peak `amax` tensors), initialized with
  `step_state = init_finetune_step_state(bundle, plan.trainable, model_state=model_state)` and trained with
  `make_finetune_update_step(..., state_policy="optimizer_step_aggregate", model_state_aggregator=make_leaf_state_aggregator(rules={"**.amax": "window_max", "**.running_*": ("ema", 0.99)}), freeze_model_state_after_steps=T)`
  and `accumulation.steps == 4` (or `make_accumulating_loss_bundle_update_step` with intra-window `"window_max"` /
  `"mean"` rules).
- **When**: Microbatches 1–3 are finite and microbatch 4 overflows (`NaN` loss/gradient, or observer-only `NaN`
  `proposed_model_state`), followed by a clean 4-microbatch window and then steps past `freeze_model_state_after_steps`.
- **Then**:
  - Passing `model_state_aggregator` with default `state_policy="frozen"`, combining `accumulation.steps > 1` with
    `state_policy="optimizer_step_aggregate"` on unpacked `make_stateful_loss_scaled_master_update_step`, or passing an
    inter-step `step_update != "replace"` aggregator to `make_accumulating_loss_bundle_update_step` fails fast at step
    build time with `ValueError`.
  - `FineTuneStepState` keeps an invariant PyTreeDef from step 0 inside `jax.lax.scan` and `donate_argnums` without
    repeating `state_policy` on `init_finetune_step_state` (while callers with large frozen `model_state` can pass
    `state_policy="frozen"` to `init_finetune_step_state` to keep `pending_model_state=None`).
  - Both gradient overflows and observer-only `NaN` `proposed_model_state` roll back pending microbatch updates so
    `step_state.model_state` remains unchanged (without injecting synthetic `NaN`s into finite gradients or falsely
    halving dynamic loss scale); the clean window commits unbiased intra-window mean / window max followed by one
    inter-step `EMA` or `replace`/`max` update; steps past `freeze_model_state_after_steps` keep `model_state` frozen.

### CUJ 5: Standalone Researcher Safety and Wrapped Equinox Layer Discovery

- **Given**: A researcher using standalone `auxinax.optim` (without `auxinax.finetune`) on an Equinox model (`Linear`,
  `Conv2d`, `LoRALinear`, or custom module holding `.weight`-wrapping PyTree containers under `.weight` or arbitrary
  attribute names such as `.w1`, including scale-only `weight=None` wrappers), or a model still containing unpartitioned
  integer quantized payloads or active `"quant.frozen"` Lignax buffers.
- **When**: The researcher calls `equinox_convolution_spec(model)` / `get_equinox_prism_spec(model)` /
  `get_equinox_aurora_spec(model)`, or calls `auxinax.muon(1e-3).init(model)` /
  `auxinax.muon_hyperball(1e-3).init(model)` / `auxinax.dion(1e-3).init(model)` /
  `auxinax.apply_updates(model, updates)` / `auxinax.apply_updates_prefix(model, updates)`.
- **Then**:
  - Equinox spec helpers assign the convolution/matrix spec strictly at `(GetAttrKey("weight"), GetAttrKey("weight"))`
    and `None` to sibling quantizer leaves (returning all-`None` subtrees when `.weight` is `None`), and default matrix,
    `Hyperball`, and `Dion` partitioners exclude 2D sibling quantizer leaves while routing composite module weights
    (`LoRALinear.lora_A`, `Block.proj`) normally—without importing `lignax`.
  - Passing active integer payloads raises `TypeError` naming exact PyTree path and dtype before allocating optimizer
    state (while frozen `None`-updated integer payloads in `apply_updates_prefix` QLoRA trees pass). Passing active
    `"quant.frozen"` float buffers when `lignax` is loaded raises `ValueError` naming path, role, and remediation, while
    explicit `"quant.scale"` / `"quant.zero_point"` overrides are not blocked by the `lignax.roles` check.

## Technical Plan (Architecture)

### Implementation Contracts

The per-directory `EGM.md` contracts document the module signatures, private helpers, error types, and invariants
implementing this specification; this document focuses on cross-cutting architecture and behavioral contracts:

- [src/auxinax/EGM.md](../../src/auxinax/EGM.md): `_require_trainable_tree`, `_check_lignax_frozen_leaves`,
  `_apply_validated_projection`, `apply_updates`, and `apply_updates_prefix`.
- [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md): `.weight`-wrapper discovery and sibling exclusion across
  default matrix, convolution, `Hyperball`, and `Dion` routing, plus standalone optimizer `init` trainability guards.
- [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md): single-outer
  `schedule_free(..., averaging_mask=..., project_params_fn=...)` and
  `schedule_free_eval_params(..., project_params_fn=...)` (renamed from unreleased `project_fn` and extended with
  `project_params_takes_frozen=False` in Spec `02`).
- [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md): quantization group routing, `freeze_groups`,
  forced-FP32 scale moments, Flora exclusion, SAM protection, shared traced state estimation,
  `OptimizerBundle.project_params_fn` / `apply_updates`, `EMA`/`SWA` averaging projection, `RNGStreams.quantization`,
  window-atomic `make_leaf_state_aggregator` + `freeze_model_state_after_steps`, manifest compatibility, and
  `state_migration.py`.

### System Overview and Data Flow

Base `import auxinax` depends strictly on `jax` and `optax`. Quantization awareness in Spec `01` operates through plain
string role/tag conventions (`"quant.scale"`, `"quant.zero_point"`, `"quant.latent"`), structural duck typing on
`.weight`-wrapping PyTree containers, a single bundle-bound `project_params_fn` / `OptimizerBundle.apply_updates`
surface backed by a shared overflow-preserving validator in `utils.py`, centralized `_require_trainable_tree` checks at
transform `init` boundaries, a checkpointed `RNGStreams.quantization` stream, and window-atomic two-stage aggregation
reusing `FineTuneStepState.accumulation`.

```text
+------------------------------------------------------------------------------+
| FineTunePlan (trainable, frozen, labels, group_specs, identities)            |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
| validate_plan (inexact + passive quant.frozen check) + encode_static (Enum)  |
|   -> compile_groups (specificity-gated quant.scale / quant.zero_point        |
|      defaults: adamw, wd=0.0; quant.latent recognition; freeze_after_steps)  |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
| compile_optimizer(..., project_params_fn=...)                                |
|   1. Group transform routing (all 5 builder families):                       |
|      - quant.scale / quant.zero_point -> forced FP32 AdamW (adam_b1, wd=0)   |
|      - Schedule-Free: single-outer schedule_free(averaging_mask,             |
|        project_params_fn)                                                    |
|   2. Outer freeze_groups (only when any group freezes; pure jnp.where        |
|      upstream of always_skip_nonfinite and clip_by_global_norm, inside       |
|      accumulation; preserves MultiTransform / ScheduleFree / Adapter states) |
|   3. Flora exclusion mask (stored on OptimizerBundle; dense FP32 scales)     |
|   4. wrap_with_averaging (projects after _averaging_source_params when       |
|      source_view in {None, "optimizer"} and Schedule-Free is inactive)       |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
| Step Execution (14 parameter-updating builders + custom bundle.apply_updates)|
|   RNGStreams(forward, sam, stochastic_rounding, quantization)                |
|     -> loss_fn(..., quantization_key=q_key)  [replayed on SAM Pass 1 & 2]    |
|     -> _unscale_gradients + _sam_perturb_mask (perturb_quant_params=False)   |
|     -> bundle.update_with_status(grads, opt_state, opt_params)               |
|     -> bundle.apply_updates (utils._apply_validated_projection: shape/dtype  |
|        validation + fused elementwise jnp.isfinite preservation)             |
|     -> _cast_tree_like (masters -> visible) + _tree_all_finite (guarded)     |
|     -> _commit_update + FineTuneStepState.accumulation rollback /            |
|        two-stage _LeafStateAggregator commit + RNG commit                    |
+--------------------------------------+---------------------------------------+

Standalone auxinax.optim path (no FineTunePlan):
  Model -> _map_default_matrix_leaf / _unwrap_weight_path (dimension_numbers,
           convolution, hyperball, dion: unwrap .weight, exclude wrapper siblings)
        -> _require_trainable_tree (once at transform init: reject non-inexact
           with path + dtype; passive sys.modules.get("lignax") rejects quant.frozen)
```

### 1. Plan Validation, Specificity-Gated Group Compilation, and Freeze Horizons

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for module-level validation, rule-compilation,
freeze-transform, and migration contracts.

#### 1.1 Semantic Term Matching and `encode_static`

- Canonical term sets (`QUANT_PARAM_TERMS = {"quant.scale", "quant.zero_point"}` and
  `QUANT_LATENT_TERMS = {"quant.latent", "latent_weight"}`) match exact lowercased strings against `group.role` and
  `group.tags` (never substring matching).
- `axft.DEFAULT_NO_DECAY_TAGS` intentionally omits `"quant.scale"` and `"quant.zero_point"` (differing from
  `meristax.core.parameters.DEFAULT_NO_DECAY_TAGS`, with `tests/integrations/test_meristax_plan.py` verifying parity on
  all non-quantization tags) because quantizer parameters default to zero decay via specificity-gated routing in
  `compile_groups` rather than `no_decay_rules(priority=1)`, leaving `priority=0` quantizer-specific user overrides
  unshadowed. `StateQuantizationConfig.keep_fp32_tags` controls additional exemptions when a codec is enabled. Its
  defaults are `bias`, `norm`, `embed`, `embedding`, `prompt`, `ia3` and `scale_shift`. These match case-insensitive
  substrings of the source label, role or tags. Quantizer protection applies even with an empty exemption list.
- `encode_static` encodes `enum.Enum` static metadata canonically (`["enum", type_name, encoded_value]`) so third-party
  PyTrees carrying enum metadata pass `plan_fingerprint`; runtime checkpoint schemas (`_checkpoint_tree.py`) do not add
  enum serialization because runtime states do not hold `Enum` leaves.

#### 1.2 Specificity-Gated Precedence in `compile_groups`

- Any `PlanGroup` matching `QUANT_PARAM_TERMS` defaults to `optimizer="adamw"` and `weight_decay_value=0.0` in
  `compile_groups`.
- A matching `GroupRule` is **quantizer-specific** if it selects the exact label, its role or tag names a quantizer
  parameter, or every entry in a nonempty `terms_any` names a quantizer parameter. Labels, roles and tags match
  case-sensitively. `terms_any` matches roles and tags case-insensitively.
- On quantizer-parameter groups, broad rules still apply `lr_multiplier` and freeze horizons (and appear in
  `matched_rule_names` only when they contribute a non-ignored setting), **but are excluded from `optimizer` and
  `weight_decay` resolution**. Quantizer-specific rules override `optimizer` and `weight_decay` under standard priority
  conflict rules while preserving `group.weight_decay == False` from the upstream plan.
- `validate_plan` rejects any group matching both `QUANT_PARAM_TERMS` and `QUANT_LATENT_TERMS` (`ValueError`).

#### 1.3 Per-Group Freeze Horizon Schema, Outer `freeze_groups`, and State Migration

- `GroupRule` adds mutually exclusive `freeze_after_steps: int | None` (non-negative `Integral`, rejecting `bool`) and
  `freeze_after_fraction: float | None` (finite `Real` in `[0.0, 1.0]`, rejecting `bool`, resolved against
  `total_updates` via `int(round(fraction * total_updates))`). `compile_groups(..., total_updates=...)` resolves
  highest-priority rules into `CompiledGroup.freeze_after_steps` (checking same-priority conflicts after fraction
  resolution and requiring `total_updates` when a matched rule uses a fraction), exposed uniformly in `preview_groups`
  and `OptimizerReport.group_table`.
- When at least one group sets `freeze_after_steps is not None`, the compiler inserts a single pure-`jnp.where` outer
  `freeze_groups` wrapper (`FreezeGroupsState(freeze_count, inner_state)`) immediately outside `always_skip_nonfinite`
  and inside accumulation (`MultiSteps` / `flora_multisteps`). When no group freezes, the state tree is unchanged.
- Per step, `freeze_groups` zeroes frozen-group incoming gradients upstream of clipping and `always_skip_nonfinite` and
  carries the incoming finiteness vote through the mask in a guarded accumulation window. A nonfinite gradient in a
  frozen group then discards that window even if masking leaves only finite gradients. It zeroes frozen-group output
  deltas, and recursively preserves frozen state subtrees across `MultiTransformState`, `ScheduleFreeState`, and
  `AdapterState` without introducing top-level `jax.lax.cond` splits.
- Schedule-Free participants share one coefficient for recovering the evaluation weights from the trainable and
  auxiliary iterates. If that coefficient changes after a group freezes, its evaluation weights can drift even with both
  iterates fixed. While `sf_b1` anneals, nonempty Schedule-Free groups must freeze together. The final coefficient is
  used at zero-based update `sf_b1_anneal_steps`, so different horizons are safe from `sf_b1_anneal_steps + 1` completed
  updates onward. Constant coefficients and plain AdamW partitions allow independent horizons throughout.
- `FreezeGroupsState.freeze_count` follows `step_counter` (`"optimizer"` vs. `"attempt"`), advances in
  `_advance_schedule_clocks`, and integrates with `state_migration.py` (unwrapping nested `FreezeGroupsState` and
  handling `_FactorizedAdamWState <-> MultiTransformState` transitions so `same_layout`, `EMA`/`SWA`, and
  `ScheduleFreeState` per-leaf trees survive freeze-rule edits, with `"freeze_schedule"` emitted in
  `report.clock_behavior` only when freeze horizons are present and newly added `freeze_count` seeded under
  `"continue_global_step"` when source clocks agree).

When changing trainable leaves or wrapping the optimizer with averaging, preserve the current Schedule-Free `b1` and
rounding key with the shared `z` leaves. At fixed training weights `y`, changing this coefficient changes the evaluation
point `x = y + ((1 - b1) / b1) * (y - z)`. The Polyak norm statistic follows its bias-correction counter. Test
[stage migration](../../tests/finetune/test_state_migration.py) with annealing active and a new trainable leaf.

### 2. Forced FP32 Scale Moments, All-Builder Routing, Flora/SAM Protection, and State Size Estimation

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for builder invariants, `state_policies`, and
diagnostics contracts.

#### 2.1 Quantizer moments and codec exemptions

- `group_forces_fp32_moments(group)` returns `True` strictly for `QUANT_PARAM_TERMS` groups (`"quant.scale"` /
  `"quant.zero_point"`).
- `_group_moment_storage` assigns dense FP32 moments to quantizer parameters. With a codec enabled, groups matching
  `keep_fp32_tags` also receive FP32. Other leaves that are too small or have incompatible shapes use the codec's
  `fallback_dtype`, which defaults to `precision.moment_dtype`.
- The factorized AdamW path requires at least one group, an AdamW or AdamW8 optimizer in every group and in the plan, no
  Magma and no group freeze. A [mixed storage test](../../tests/finetune/test_quant_routing.py) checks that a single
  state tree can contain encoded moments, BF16 fallback leaves and dense FP32 exemptions together.

#### 2.2 Uniform Builder Routing Across All Five Builder Families

All five builder families accept `"adamw"` groups alongside the family's native optimizer and force FP32 moments on
quantizer-parameter groups:

- **Grouped AdamW (`adamw`, `adamw8`):** Both the factorized and partitioned paths resolve moment storage by group. The
  factorized path maps those choices onto `scale_by_adam`'s `leaf_storage` tree.
- **Hybrids (`muon_adam`, `normuon_adam`, `aurora_adam`, `prism_adam`, `kron_adam`).** AdamW groups retain the original
  `adam_b1` when the matrix method sets its momentum. They use `adam_b2`, `adam_eps`, the resolved `adam_nesterov`,
  `use_magma=False` and the per-group storage rules in §2.1. Kron has no internal Adam fallback. Its method manifest
  records `adam_b1` only when the plan has an AdamW partition. Both `KronConfig` and `hybrid_kron_adam_from_plan` select
  the same [three factor updates](../reference/preconditioned.md#preconditioner-modes). Store the canonical string
  `preconditioner_mode` in the method manifest. Equal-shaped factors from different update rules are incompatible on
  strict restore.
- **Research (`dion`, `dion2`, `dion3`, `soap`, `shampoo`, `adafactor`, `lora_fa`, `lora_pro`):** Builds plain FP32
  `adamw` directly for `"adamw"` groups (bypassing `partition_convolutions`). For `LoRA-FA` and `LoRA-Pro`,
  `adapter_transform` rejects paired adapter factors routed to `"adamw"` or `LoRA-Pro` pairs with mismatched
  `freeze_after_steps` (`ValueError`). Both factors may have different labels. A LoRA-Pro pair shares one dense moment
  pair at B. LoRA-FA stores moments for B and can reuse a correction derived from frozen A. See the
  [adapter guide](../how-to/adapters.md#switch-to-lora-pro-or-lora-fa) for the two gradient conventions. The paired
  transform runs before the AdamW partition so the pair can be updated jointly. Without overrides it returns a single
  `AdapterState`. In a mixed plan the paired directions pass through one identity partition, and each AdamW group owns
  its own moments, bias correction and learning-rate clock. The joint count pauses when all native groups freeze. The
  compiled label map determines memory attribution. Position-indexed slots and shared counters contribute to total bytes
  even where group ownership cannot be inferred.
- **Projected (`galore_adamw`, `apollo_adamw`).** AdamW fallback groups use the same storage rules as hybrids (§2.1).
- **Schedule-Free (`schedule_free_adam`):** Uses single-outer
  `schedule_free(..., averaging_mask=..., project_params_fn=project_params_fn)` wrapping a unified clipped
  `_multi_transform` base optimizer (extended with `project_params_takes_frozen=False` in Spec `02`). `"adamw"` groups
  (including quantizer scales) get `averaging_mask=False`, captured `adam_b1` (defaulting `0.0 -> 0.9`), per-group
  moment storage (§2.1), `None` across per-leaf `ScheduleFreeState` trees (`z`, `weight_sum`, `lr_max`, `scheduled_lr`),
  exclusion from `ScheduleFree+` (`polyak=True`, `use_adamc=True`) reductions/decay, direct `base_updates` pass-through,
  and current $y_t$ in `schedule_free_eval_params`. Include the effective `adam_b1` in the method manifest whenever
  these groups exist. The resolved Schedule-Free inner momentum alone cannot identify their update.

#### 2.3 Flora Sketch Exclusion, SAM Scale Protection, and Shared Traced State Estimation

- **Flora:** `flora.py` adds `exclude_mask` (`None` at frozen leaves, `bool` at active leaves) with uniform `None`
  pass-through and upgrades `flora_multisteps` to `optax.GradientTransformationExtraArgs`. `compile_optimizer` stores a
  lightweight `flora_exclude_mask` on `OptimizerBundle` (marking `QUANT_PARAM_TERMS` leaves `True` for dense FP32
  accumulation) and threads it into `flora_multisteps`, `init_accumulation_state(..., bundle=..., exclude_mask=...)`,
  and `make_accumulating_loss_bundle_update_step`.
- **SAM / ASAM:** `SAMConfig` and `ASAMConfig` add `perturb_quant_params: bool = False` (serialized with default
  `False`), excluding `QUANT_PARAM_TERMS` groups from ascent perturbations unless opted in.
- **Shared traced state estimation & unified `state_policies`:** `compile_optimizer` and
  `estimate_optimizer_state_memory` share `_uses_traced_state_estimate`, tracing the final wrapped `tx.init` once via
  `tree_state_nbytes(jax.eval_shape(...))` whenever the bundle uses `_TRACED_STATE_FAMILIES`, `kron_adam`,
  `accumulation.steps > 1`, Flora, `convolution_spec`, mixed group optimizers, forced-FP32 quantizer overrides over
  non-FP32 `precision.moment_dtype`, or `freeze_after_steps is not None`. A conflicting Kron factor dtype override
  requires a single-step, unmixed bundle without freezing, state quantization, convolution routes or Flora. It changes
  only the byte estimates of real preconditioner factors in the trace. The estimator retains complex64 factors, moments,
  Lipschitz estimates and wrapper state. Category detection reads the optimizer slot before interpreting parameter
  names, which can themselves be `projection`, `v` or `mu`. Unified `_state_policies` reports `"adamw_fp32_moments"`
  whenever forced FP32 overrides a non-FP32/quantized/non-AdamW config, and diagnostics classify `freeze_count` as
  `"counter"`.

### 3. Wrapped Equinox Layer Discovery and Standalone Zero-Import Guards

See [src/auxinax/EGM.md](../../src/auxinax/EGM.md) and [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md) for
exact helper signatures and error messages.

#### 3.1 Duck-Typed `.weight`-Wrapper Discovery and Sibling Exclusion

- Zero-import `_is_weight_wrapper(node, parent_key)` identifies registered non-container PyTree nodes whose one-level
  children include `GetAttrKey("weight")` and either have exact child keys
  `{GetAttrKey("weight"), GetAttrKey("quantizer")}` (matching `lignax.FakeQuantized` at any slot) or sit under a
  `.weight` slot and are non-callable (matching custom wrapper dataclasses while never matching callable `eqx.Module`
  layers like `Linear`, `LoRALinear`, or `Block`).
- Shared helpers (`_unwrap_weight_path`, `_assign_layer_weight_spec`, `_map_default_matrix_leaf`) unwrap arbitrarily
  nested `.weight` containers, read `inner.ndim` from the terminal weight array (handling scale-only `weight=None`
  wrappers cleanly), preserve `None` and `optax.MaskedNode`, exclude sibling quantizer leaves, and traverse composite
  modules normally across `_get_dimension_numbers`, `equinox_convolution_spec`, `get_equinox_prism_spec`,
  `get_equinox_aurora_spec`, `_default_rank2_hyperball_mask`, and `dion`/`dion2`/`dion3` default routing.

#### 3.2 Centralized `_require_trainable_tree` and Passive `"quant.frozen"` Guard

- `_require_trainable_tree(tree, caller, *, check_lignax=True)` runs once at line 1 of every standalone optimizer and
  wrapper `init` boundary (all stateful standalone optimizers plus stateless `cautious_preconditioner` and
  `schedule_free`, never inside `_zeros_like_tree`):
  - Walks active non-aux leaves (`None` and `optax.MaskedNode` skipped) and rejects all non-inexact active leaves
    uniformly with `TypeError` naming `caller`, PyTree path, dtype/type, and partitioning remediation—covering integer
    and boolean arrays, JAX extended PRNG key dtypes, and non-array Python leaves.
  - Passively checks `sys.modules.get("lignax")` (never importing `lignax`); if loaded, inspects `lignax.roles` and
    raises `ValueError` on active `"quant.frozen"` leaves while allowing `"quant.scale"` and `"quant.zero_point"`.
- `apply_updates` and `apply_updates_prefix` apply the same active-leaf non-inexact `TypeError` guard inside
  `_apply_update_leaf` only on updated `(p, u)` pairs, leaving `None`/`MaskedNode`-updated frozen integer leaves and
  non-array frozen subtrees in QLoRA prefix updates untouched.
- `validate_plan` reports path and dtype on non-inexact trainable leaves and calls `_check_lignax_frozen_leaves`.

### 4. Feasibility Projection Across Custom Loops, Steps, `EMA`/`SWA`, and `Schedule-Free`

See [src/auxinax/EGM.md](../../src/auxinax/EGM.md), [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md),
and [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for detailed projection and view invariants.

#### 4.1 Shared `_apply_validated_projection`, `project_params_fn`, and `OptimizerBundle.apply_updates`

- `_apply_validated_projection(project_fn, candidate, *, caller, ...)` validates trace-time PyTreeDef, active non-aux
  leaf positions, shapes, and dtypes (`ValueError` on mismatch) and applies fused elementwise
  `jnp.where(jnp.isfinite(raw_leaf), proj_leaf, raw_leaf)` so saturating projections (e.g., `jnp.clip`) never mask
  `+/-inf` or `NaN` overflows into finite commits, with zero extra global reduction and zero duplicate FP32 master HBM
  buffering (extended in Spec `02` with optional dynamic `frozen` / `takes_frozen`).
- `compile_optimizer(..., project_params_fn=...)` binds an idempotent `Trainable -> Trainable` projector (or opt-in
  `(Trainable, Frozen) -> Trainable` with `project_params_takes_frozen=True` in Spec `02`) on
  `OptimizerBundle.project_params_fn` (never retaining `plan.frozen`; recorded via `"has_project_params_fn"` in
  `bundle.manifest()`).
- `OptimizerBundle.apply_updates(params, updates, *, key=None, stochastic=None)` is the single canonical projected
  update helper (resolving default `stochastic` from `precision_config.parameter_rounding`, calling
  `auxinax.apply_updates`, and running `_apply_validated_projection` when `project_params_fn` is set and Schedule-Free
  is inactive). `eval_params(..., view="optimizer")` returns `params` verbatim, and no separate step-only
  `post_update_fn` hooks exist.

#### 4.2 `EMA` and `SWA` Averaging Integration

- `wrap_with_averaging` projects `next_params` at most once per step when `project_params_fn` is set, Schedule-Free is
  inactive, and an enabled average uses `source_view in {None, "optimizer"}` (avoiding double-projection on
  `Schedule-Free` and leaving `source_view == "schedule_free_eval"` intact). `make_averaging_eval_fn` projects resolved
  `"ema"` and `"swa"` views without requiring `plan.frozen`.

#### 4.3 `Schedule-Free` Coupled Projection

- `schedule_free(..., averaging_mask=..., project_params_fn=...)` (extended with `project_params_takes_frozen=False` in
  Spec `02`) assembles one unmasked candidate tree (`z_next` on participating leaves,
  `(params + base_updates).astype(params.dtype)` on non-participating leaves), applies `_apply_validated_projection`
  once so coupled bounds (such as `(weight, raw_scale)`) see live values together, writes projected participating leaves
  to `z_next` before $y_t$ interpolation (preventing $1/\beta_1$ extrapolation drift), and emits non-participating
  output deltas in FP32.
- `schedule_free_eval_params(state, params, *, project_params_fn=None, ...)` reconstructs $x_t$ on participating leaves,
  applies `_apply_validated_projection` when provided, and restores non-participating (`z is None`) leaves to current
  `params` verbatim (including single-leaf `z is None` trees).

#### 4.4 Step Commit Execution Order and 14-Builder Classification

At the differentiation boundary, convert
[JAX cotangents](https://docs.jax.dev/en/latest/301/cookbook.html#complex-numbers-and-differentiation) of a real
objective to Euclidean gradients by conjugating each complex leaf once. Do this before accumulation, clipping or either
SAM update. Apply the same rule to the cotangents from an observation hook. Auxiliary outputs and model state keep their
original values. An optimizer used directly expects Euclidean gradients.

All 14 parameter-updating builders use `_commit_update`. It obtains `UpdateStatus` and the candidate optimizer state
from `update_with_status`, forms the projected candidate using `apply_updates` or `apply_split_updates`, then selects
**both** visible weights and masters only on accepted, applied updates. A zero delta alone cannot protect a latent
weight outside the projection interval. Selection keeps the projection path free of a top-level conditional. The
accumulator and attempt clock can advance without updating the weights. `make_skip_attempt_step` never computes a
parameter candidate.

- Seven direct builders rely on the optimizer guard. They do not add a vote after projection.
- Six loss-scaled or stateful builders also vote on projected parameters, masters and completed optimizer state. Reject
  invalid candidates across parameter shards. A bad primary loss or unscaled gradient backs off dynamic loss scaling.
  Observer-only or candidate-only failure does not. A completed accumulation resets its dense or projected buffer, so
  check optimizer moments and averaging slots without scanning the cleared buffer. Keep the final scalar decision behind
  a JAX optimization barrier so compiling rollback across hundreds of leaves stays tractable. A joint rollback restores
  the previous guard diagnostic counters. A guard rejection at an accumulation boundary increments them. Detect rejected
  composite attempts using `info.update_applied` and `counters.attempted_update`.
- The weighted accumulation builder uses this same guarded commit after checking the normalized primary loss, aggregated
  model state and averaged gradients, even under `nonfinite="none"`.

#### 4.5 Weighted losses

Every `LossBundle` factory requires a single-step optimizer. Pool numerator gradients and totals before normalizing,
including unequal valid counts. The per-call microbatch reduction shares a loop with SAM. Widen small integer and
boolean counts to at least 32 bits and floating totals to at least the accumulation dtype before addition. A single-call
step can split one input over a nonnegative microbatch axis. Across calls, use
`make_accumulating_loss_bundle_update_step`.

For a fixed scan carry and a fresh checkpoint template, pass the loss abstract result as `loss_template` to
`init_accumulation_state` with the same observer aggregator as the step. Initialize metric and auxiliary mappings from
the result's keys, shapes and dtypes. A model-state template allocates buffers without marking them valid. Window
completion clears the totals, invalidates the pending proposal and advances any Flora sketch key without changing the
array layout. The [checkpoint example](../how-to/state-and-checkpoints.md#weighted-accumulation-windows) exercises a
mid-window restore.

### 5. `RNGStreams.quantization` and Window-Atomic `model_state` Aggregation

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for step-builder signatures, counter lockstep, and
checkpoint schema contracts.

#### 5.1 `RNGStreams.quantization`

- `RNGStreams` adds a required 4th field `quantization: Any` for `3.0.0`, derived in `init_rng_streams(seed)` via
  `jax.random.fold_in(root, 0x5155414E)` (`"QUAN"`) so existing `forward`, `sam`, and `stochastic_rounding` streams
  remain bit-identical.
- `StatefulStepInfo` and `StatefulSAMStepInfo` append `quantization_key: Any | None = None`.
- The four stateful step builders (`make_stateful_loss_scaled_master_update_step`, `make_finetune_update_step`,
  `make_stateful_sam_step`, `make_finetune_sam_step`) accept `pass_quantization_key: bool = False`:
  - No `inspect.signature` reflection is used (preserving `jax.checkpoint` / C-wrapped callables); unsupported losses
    raise Python's native `TypeError` on the first traced call. Runtime guards raise `ValueError` if `rng is None` and
    `TypeError` if the caller also passes `"quantization_key"` in `**kwargs`.
  - When enabled, each finite committed microbatch splits and advances `rng.quantization`, passes
    `quantization_key=quant_key` by keyword (never pre-folding `axis_index`), and replays the identical key across SAM
    Pass 1 and Pass 2.

#### 5.2 Window-Atomic `model_state` Aggregation and `make_leaf_state_aggregator`

- **Reusing `FineTuneStepState.accumulation` with `donate_argnums` safety:**
  - `init_finetune_step_state` accepts optional
    `state_policy: Literal["frozen", "microbatch_sequential", "optimizer_step_aggregate", "external"] | None = None`.
    When `accumulation.steps > 1`, `model_state is not None`, and `state_policy in (None, "optimizer_step_aggregate")`,
    `AccumulationState.pending_model_state` is initialized as a distinct zeroed template (`_zero_model_state_template`,
    not buffer-shared with `model_state`) with `pending_model_state_valid = False` so `FineTuneStepState` stays safely
    donatable under `donate_argnums` while avoiding duplicate `state_policy` arguments on the idiomatic path; callers
    with large frozen `model_state` may pass `state_policy="frozen"` (or `"microbatch_sequential"` / `"external"`) to
    keep `pending_model_state = None`.
  - Validate supplied materialized components and step checkpoints at the host boundary. The observer record's
    `microsteps_in_window` must equal the gradient accumulator's `mini_step` in `[0, accumulation.steps)`, including
    under averaging and Flora. Shape-only templates have no live position. Strict restore checks the saved positions
    after loading. Weighted loss bundles track their own position alongside the gradient numerator. A valid pending
    observation requires an open composite window. If the caller explicitly initializes an aggregate step with model
    state, a finite open window also requires an observation. Require a model-state proposal on every call when
    aggregating a stateful model over multiple microbatches. A missing proposal at a boundary would bypass the window
    reset.
  - Unpacked `make_stateful_loss_scaled_master_update_step` keeps its 6-input / 7-output signature and rejects
    `accumulation.steps > 1` + `state_policy="optimizer_step_aggregate"` at build time (`ValueError`), directing callers
    to `make_finetune_update_step`.
  - `make_finetune_update_step` and `make_finetune_sam_step` add `freeze_model_state_after_steps: int | None = None`
    (non-negative `Integral`, rejecting `bool`), freezing committed `model_state` updates once
    `successful_update >= freeze_model_state_after_steps` under both `"optimizer_step_aggregate"` and
    `"microbatch_sequential"`.
- **Window-atomic commit and non-destructive finiteness:**
  - Passing `model_state_aggregator` with `state_policy != "optimizer_step_aggregate"` raises `ValueError` across all
    four stateful step builders.
  - `make_finetune_update_step` and `make_finetune_sam_step` share one internal model-state commit helper (checking
    Pass-1 `proposed_model_state` finiteness on SAM and separating `grad_committed` from `info.all_finite` so
    observer-only `NaN` never halves dynamic loss scale, desynchronizes `counters.loss_scale_growth_step`, or replays
    RNG streams).
  - Both gradient overflows and observer-only non-finite `proposed_model_state` roll back pending microbatch state
    without mutating committed `model_state`. Window-boundary reset (`pending_model_state_valid = False`,
    `all_finite = True`, `microsteps_in_window = 0`) fires only when the window actually closes
    (`next_microsteps == 0`), keeping `step_state.accumulation` aligned with `optimizer_state` on boundary
    candidate-overflow rollback.
  - Under `accumulation.steps == 1`, `_LeafStateAggregator` calls `commit_step(model_state, proposed)` directly. Under
    `accumulation.steps > 1`, `_LeafStateAggregator` seeds microbatch 1 from `proposed` (preserving `model_state` on
    `"keep"` leaves), runs `reduce_window(pending, proposed, window_count)` on microbatches `2..k`, and commits via
    `commit_step(model_state, next_pending)` at window close; plain binary `ModelStateAggregator(old, new)` callables
    seed from `model_state` on microbatch 1 and replace `model_state` at window close without double-counting.
- **Two-stage `make_leaf_state_aggregator`:**
  - Exposes `make_leaf_state_aggregator(default="latest", *, rules=())` (and `LeafStateReduction`) mapping each leaf
    path (segment-aware `*` / `**` globs or predicates, first-match-wins) to a `(window_reduce, step_update)` pair:
    intra-window `{"mean", "max", "min", "latest", "keep"}` (unbiased FP32 online mean) and inter-step
    `{"replace", "max", "min", "keep", ("ema", decay)}` (FP32 EMA applied once per committed window,
    `0.0 <= decay < 1.0`, sharding preserved). Rejects non-inexact leaves under `"mean"` / `("ema", decay)`
    (`ValueError` with path and dtype) and rejects `step_update != "replace"` on
    `make_accumulating_loss_bundle_update_step` (`ValueError`).

#### 5.3 Observing both sides of differentiation

The [experimental step](../../benchmarks/finetuning/observed.py) accepts a transformation of the scaled loss. It returns
the ordinary value, auxiliary data and gradients plus per-site triples for inputs, weights and incoming output
cotangents. Use unscaled absolute maxima, seen masks and range-failure masks. The differentiated program must observe
the actual cotangent and divide it by the current loss scale. A forward state aggregator cannot recover this value. FP16
narrowing needs an optimization barrier so that a compiled FP32 master round trip still exposes real FP16 overflow
during the pullback.

For delayed FP8, Lignax measures operands and Meristax supplies projection labels. Auxinax owns the history and
optimizer decision in this experiment. Seed each operand with a positive finite maximum. The reference for the next
window uses the maximum over accepted observations, retaining the last positive maximum when the entire history is zero.
The helper defaults to 16 slots. Meristax's `benchmarks/delayed_fp8.py` uses four slots, a margin of three powers of two
and three accumulated microsteps. It runs a rejection and recovery probe separately from timed updates. These settings
differ from
[Transformer Engine's defaults](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/common/recipe/__init__.py#L165-L242).

The native optimizer owns gradient accumulation. All participants propose the same operations before voting over the
declared partition and replica axes. Inside a manual mesh, declare every participant and synchronize gradients
separately. The vote includes measured range, loss, true gradient, optimizer, parameter and merged model-state validity.
A partial window retains pending maxima and model state. An accepted update writes exactly one history entry for each
seen operand. A zero is a measurement. An unseen operand retains its cursor.

On rejection, close the entire window, clear pending state and reset the native accumulator. Flora advances its window
key once. Preserve committed weights, optimizer slots, averaging, model state and history. Apply the first matching
failure rule below. Save the site, cause, factor and rejection streak in the array checkpoint.

| Priority | Cause and recorded code                                     | Recovery                                                                                                |
| -------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| 1        | Nonfinite gradient (3)                                      | Reduce a dynamic FP16 loss scale. Record site `-1`.                                                     |
| 2        | Invalid observed maximum (2)                                | Report the first affected projection. Keep both scale settings.                                         |
| 3        | Invalid loss or proposed update, including merged state (4) | Keep both scale settings. Record site `-1`.                                                             |
| 4        | Finite range failure on an otherwise valid step (1)         | Double each affected operand's reference until its next accepted observation. Keep the FP16 loss scale. |

Stop at the rejection limit (three consecutive rejected windows by default) and recalibrate. Resume only from a clean
boundary with the same observation schema. The arrays in `ObservedWindow` carry numeric slots. A same-size reordering of
projections cannot be detected from their shapes. The model owner must bind the ordered paths, operand order and scaling
settings to the checkpoint. Meristax's `benchmarks/delayed_fp8.py --devices 2 --resume-devices 4` checks that metadata
and compares the next window against a direct transfer after rejection and before ring wrap. Add `--flora-rank 16` to
check the sketch key and accumulators. On H100 with JAX 0.11.2 and B200 with 0.12.1, the native two-to-four GPU runs
replayed both checkpoints exactly in one process with each accumulator. Flora reduced the accumulator from 263,680 to
34,312 bytes at width 128. Compiler temporary storage increased by about 0.5 MB per GPU.

The [controls](../../tests/finetune/test_observed_step.py) exercise a last-replica spike, ring wrap, early and late
failure, overflow in merged state, genuine gradient overflow and restart. This experiment remains outside the wheel.

### 6. Public API and Checkpoint Schema Summary

| Surface                                                                     | Change in Spec `01`                                                                                                                                                                                                                                                                          | `SCHEMA_VERSION` / `3.0.0` Baseline                                                                                                                 |
| :-------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auxinax.finetune.__all__` (`tests/compat/public_api_v3.json`)              | Add 2 sorted exports: `LeafStateReduction`, `make_leaf_state_aggregator`                                                                                                                                                                                                                     | Additive `3.0.0` surface (`public_api_v2.json` kept for API diffing)                                                                                |
| `OptimizerBundle` (`config.py`)                                             | Add `project_params_fn`, `flora_exclude_mask`, `apply_updates(params, updates, *, key=None, stochastic=None)`, manifest `"has_project_params_fn": bool`                                                                                                                                      | `SCHEMA_VERSION = 1`; `"has_project_params_fn"` is strictly validated in `_compatibility_view` (pre-PyPI `2.x` backfill shims removed in Spec `03`) |
| `GroupRule` / `CompiledGroup` (`config.py`)                                 | Add `freeze_after_steps`, `freeze_after_fraction` (`GroupRule`); `freeze_after_steps` (`CompiledGroup`, emitted uniformly in `group_table`)                                                                                                                                                  | `SCHEMA_VERSION = 1`; `"freeze_after_steps"` emitted uniformly in `3.0.0` `group_table` rows                                                        |
| `SAMConfig` / `ASAMConfig` (`config.py`)                                    | Add `perturb_quant_params: bool = False`                                                                                                                                                                                                                                                     | Defaults to `False` in `from_dict()` when absent                                                                                                    |
| `RNGStreams` (`config.py`)                                                  | Add required 4th field `quantization: Any` (`fold_in(root, 0x5155414E)`)                                                                                                                                                                                                                     | Strict `match_tree_schema` rejects legacy 3-field `RNGStreams` payloads; `forward`/`sam`/`stochastic_rounding` bit-identical                        |
| `StatefulStepInfo` / `StatefulSAMStepInfo` (`step.py`)                      | Append `quantization_key` (optional, default `None`)                                                                                                                                                                                                                                         | Defaulted final field                                                                                                                               |
| `schedule_free` / `schedule_free_eval_params` (`schedules/schedulefree.py`) | Add optional `averaging_mask`, `project_params_fn` (initially `project_fn` in Spec `01`, unified to `project_params_fn` + `project_params_takes_frozen` in Spec `02`)                                                                                                                        | Default-preserving when omitted                                                                                                                     |
| `transforms.__all__` (`finetune/transforms.py`)                             | Add `FreezeGroupsState`, `freeze_groups` (internal to `finetune.transforms`)                                                                                                                                                                                                                 | Only inserted into `opt_state` when a group sets `freeze_after_steps`                                                                               |
| Step builders (`step.py`)                                                   | Add `pass_quantization_key: bool = False` (4 stateful builders), `freeze_model_state_after_steps` (optional `int` on `make_finetune_update_step`, `make_finetune_sam_step`), `state_policy` (optional on `init_finetune_step_state`), `bundle` / `exclude_mask` on `init_accumulation_state` | All existing positional signatures unchanged                                                                                                        |

## Alternatives Considered

### Alternative A: Monolithic Spec Combining Core Plumbing (`01`), User-Facing QAT Controls (`02`), and Storage Codecs (`03`)

- **Pros**: Places every quantization and low-precision change across `auxinax.optim`, `auxinax.finetune`, and
  `auxinax.integrations` in one document and avoids cross-spec coordination.
- **Cons**: Couples deterministic CPU-verifiable compiler and step fixes to target-GPU-gated storage codecs (`Companded`
  and `Split`), stalling Meristax QAT and QLoRA integration on unrelated kernel work.
- **Reason for Rejection**: Splitting into three subsystem specs (`01` zero-import core plumbing, `02` zero-import QAT /
  `E2E-QP` recipes, `C-AdamW`, and dynamic `frozen`-threaded projection, `03` storage refactor, optional `lignax`
  integration, and GPU-gated codecs) keeps Spec `01` independently verifiable on CPU and lets user-facing QAT workflows
  be qualified against live Lignax and Meristax models in Spec `02`.

### Alternative B: Low-Priority Default Rules (`priority=-1`) or Hard Non-Overridable Invariant in `compile_groups`

- **Pros**: Low-priority default rules reuse `lora_plus_rules`'s `priority=-1` pattern; a hard invariant makes
  accidental decay or Newton-Schulz corruption impossible.
- **Cons**: Low-priority rules (`priority=-1`) are silently overridden whenever a broad rule such as
  `GroupRule(role="backbone", optimizer="muon_adam", weight_decay_value=0.05)` (`priority=0`) matches backbone quantizer
  scales. A hard invariant blocks researchers from testing non-AdamW optimizers or nonzero regularization on quantizer
  scales.
- **Reason for Rejection**: Specificity-gated overrides prevent broad rules from corrupting quantizer parameters while
  honoring rules that explicitly target `"quant.scale"`, `"quant.zero_point"`, or an exact group label.

### Alternative C: Schedule-Level Zeroing (`lr = 0.0`) or Per-Group Inner Freeze Wrappers

- **Pros**: Schedule-level zeroing adds zero wrapper nodes to `opt_state`; per-group inner freeze wrappers localize
  freeze checks to each group inside `MultiTransformState`.
- **Cons**: Schedule-level zeroing lets optimizer moments keep mutating post-freeze, lets frozen STE gradients distort
  `clip_by_global_norm` and trigger `always_skip_nonfinite`, and fails to halt `Schedule-Free` $y_t$ interpolation.
  Per-group inner wrappers duplicate `count` scalars, still run after clipping/non-finite checks, and do not cover
  `ScheduleFreeState.z` or `AdapterState`. A second `_skip_when_frozen` `_run_if` layer via `**extra_args` also crashes
  on BF16->FP32 carry dtypes, is stripped by plain `GradientTransformation` wrappers, and duplicates multi-stage matrix
  freezing already solved structurally by `reconfigure_optimizer`.
- **Reason for Rejection**: One pure-`jnp.where` outer `freeze_groups` wrapper upstream of `always_skip_nonfinite` and
  `clip_by_global_norm`—paired with `_strip_freeze_groups_tree` in `state_migration.py`—eliminates gradient pollution,
  preserves a single unsplit CUDA graph across all groups, and keeps stage migrations intact.

### Alternative D: Outer `optax.multi_transform` Partitioning Around `schedule_free`

- **Pros**: Reuses `schedule_free` without adding `averaging_mask`.
- **Cons**: Outer `optax.multi_transform` masks sibling `raw_scale` leaves to `optax.MaskedNode` inside the
  Schedule-Free branch (breaking coupled `lignax.clip_latent`), strips `GradientTransformationExtraArgs` (breaking
  `ScheduleFree+` `polyak=True`), breaks `learning_rate_tree` and `_decay_mask_from_labels`, and forces synthetic
  wrapper special-casing across five modules.
- **Reason for Rejection**: Extending single-outer `schedule_free` with `averaging_mask` and `project_params_fn` keeps
  live `(weight, raw_scale)` pairs unmasked for projection, preserves `polyak=True` and `learning_rate_tree`, allocates
  `None` on non-participating state leaves, and avoids five-file synthetic partition plumbing.

### Alternative E: Adding Step-Only `post_update_fn` / `post_update_model_fn` Hooks Alongside `project_params_fn`

- **Pros**: Lets `make_plan_*_step` callers pass a `CombinedModel -> CombinedModel` callback directly to a step builder.
- **Cons**: Duplicates projection plumbing across 14+ step builders, requires conflict guards against `EMA`/`SWA`/
  `Schedule-Free`, leaves custom `bundle.update` loops out of sync, and encourages capturing `plan.frozen` in closures.
- **Reason for Rejection**: Making `OptimizerBundle.project_params_fn` and `OptimizerBundle.apply_updates` the sole
  projection surface keeps custom JAX loops, all 14 parameter-updating step builders, `EMA`/`SWA`, and `Schedule-Free`
  consistent with zero duplicated wiring and zero `plan.frozen` retention.

### Alternative F: Adding a Separate `PendingModelState` Type and Widening Unpacked Step Signatures

- **Pros**: Lets direct callers of unpacked `make_stateful_loss_scaled_master_update_step` accumulate `model_state`
  without switching to `make_finetune_update_step`.
- **Cons**: Duplicates fields that already exist on `FineTuneStepState.accumulation` and `counters.successful_update`,
  adds two new public symbols, and widens `make_stateful_loss_scaled_master_update_step` from a 6-input / 7-output
  positional tuple to 7-input / 8-output, breaking callers passing positional batch `*args`.
- **Reason for Rejection**: Reusing `FineTuneStepState.accumulation` avoids duplicate public state types, preserves
  unpacked 6-input / 7-output step arity, and fails fast only when `accumulation.steps > 1` is combined with
  `state_policy="optimizer_step_aggregate"`, directing callers to `make_finetune_update_step`.

### Alternative G: Stateful Nagel et al. (ICML 2022) Iterative Weight Freezing or CEWT Empirical Distribution Sorting

- **Pros**: Nagel iterative freezing halts chronic boundary oscillators in $\le 4$-bit BatchNorm ConvNets;
  Calibration-Free Empirical Weight-Distribution Training (`CEWT`, `arXiv:2609.32659`) suppresses oscillations during
  from-scratch pre-training without extra per-parameter state.
- **Cons**: Nagel iterative freezing allocates 3–6 bytes of extra state per quantized weight (previous bin, flip EMA,
  freeze mask), erasing low-precision memory savings on Transformers and Vision Transformers. `CEWT` requires an
  $O(N \log N)$ sort per tensor every step and enforces a zero-mean Gaussian prior that distorts heavy-tailed pretrained
  weights during fine-tuning.
- **Reason for Rejection**: Excluded due to its 3–6 B/param state overhead (Nagel) and $O(N \log N)$ sorting plus
  Gaussian-prior distortion (`CEWT`); replaced by zero-per-parameter-state QAT controls built on Spec `01`'s hooks and
  delivered in companion Spec `02`
  ([02-qat-recipes-cautious-adamw-and-dynamic-projection.md](02-qat-recipes-cautious-adamw-and-dynamic-projection.md)).

### Alternative H: Importing `lignax` Directly Inside Base `auxinax.optim` and `auxinax.finetune`

- **Pros**: Allows direct `isinstance(node, lignax.FakeQuantized)` and `lignax.roles(params)` checks without duck typing
  or passive `sys.modules` lookups.
- **Cons**: Violates Auxinax's base import firewall (`import auxinax` depends strictly on `jax` and `optax`) and pulls
  `ml_dtypes` and `lignax` into non-quantized installs.
- **Reason for Rejection**: Duck-typed `.weight`-wrapper detection, string role/tag routing, and passive
  `sys.modules.get("lignax")` lookups preserve the base import firewall with one dictionary lookup per optimizer `init`
  when `lignax` is unloaded.

### Alternative I: Deriving Quantization Keys via `fold_in(forward_key, ...)` Instead of a Dedicated `RNGStreams.quantization` Field

- **Pros**: Preserves the 3-field `RNGStreams` checkpoint schema and avoids carrying an extra PRNG key on non-quantized
  runs.
- **Cons**: Couples quantization randomness to the `forward` stream (which serves dropout and data augmentation, and
  diverges from SAM's `sam` stream semantics), prevents independent checkpointing or replay of quantization draws when
  non-quantized forward RNG changes, and breaks cross-library ownership shared with Lignax `resolve(..., key=...)` and
  NVFP4 backward rounding.
- **Reason for Rejection**: Because Auxinax `3.0.0` is unreleased, adding `RNGStreams.quantization` (derived via
  `fold_in(root, 0x5155414E)` so existing `forward`/`sam`/`stochastic_rounding` draws stay bit-identical) establishes a
  dedicated, checkpointed stream with uniform SAM Pass 1/Pass 2 replay. The extra key costs 8 bytes for Threefry-2x32 or
  16 bytes for RBG.

## Risks & Limits

- **Duck-typed `.weight`-wrapper structural contract and single-optimizer preconditioners:** `_is_weight_wrapper`
  recognizes `{GetAttrKey("weight"), GetAttrKey("quantizer")}` anywhere and non-callable `.weight`-slot wrappers. Custom
  third-party wrappers using different attribute names (e.g., `.data` + `.scale`) must provide explicit
  `weight_dimension_numbers` or `convolution_spec`. Single-optimizer preconditioners (`soap`, `shampoo`, `kron`,
  `adafactor`) precondition all leaves passed to them unless partitioned via `optax.multi_transform` or
  `auxinax.finetune`.
- **Non-serializable `project_params_fn` closures:** Recording `"has_project_params_fn": bool` in `bundle.manifest()`
  catches omitting `project_params_fn` on strict restore, but callers remain responsible for passing an equivalent
  projection function on resume.
- **Post-freeze compute on frozen groups under `jnp.where`:** Keeping `freeze_groups` pure `jnp.where` preserves a
  single unsplit CUDA graph across all groups. Elementwise cost is negligible for small quantizer scale tensors; callers
  freezing large matrix parameter groups across multi-stage training should remove those groups from `plan.trainable`
  via `reconfigure_optimizer` to reclaim both HBM and matrix compute.
- **Flora dense-FP32 memory scaling on fine-grained blockwise scales:** Excluded `"quant.scale"` leaves keep dense FP32
  accumulators, scaling linearly with scale leaf size on extreme micro-block formats.
- **Coupled `(weight, scale, zero_point)` eval residual in `Schedule-Free`:** Projecting `z_next` preserves convex-set
  feasibility for fixed bounds and pure `(weight, raw_scale)` constraints, while bilinear `raw_zero_point` coupling can
  leave a small residual on $x_t$ clamped by `schedule_free_eval_params(..., project_params_fn=...)`.
- **Checkpoint trust boundary:** Strict manifest and `match_tree_schema` validation guard tree structure, field layout,
  shapes, and dtypes, while pickle deserialization still trusts the checkpoint producer (array checkpoints remain the
  preferred format for untrusted or cross-topology restores).

______________________________________________________________________

## Non-Functional Requirements

- **CUDA-Graph & XLA Compilation Safety:** Zero top-level `jax.lax.cond` primitives introduced in traced update or step
  paths (enforced by `tests/test_optimizer_performance.py` to avoid ~390 ms H100 CUDA-graph capture stalls).
  `freeze_groups`, `make_leaf_state_aggregator`, `freeze_model_state_after_steps`, and unconditional `project_params_fn`
  use `jnp.where` with zero `while_loop` graph splits (`_run_if` remains limited to existing `LossBundle` / Flora
  accumulation boundaries).
- **Import Firewall & Minimal Runtime Surface:** Fresh-process `import auxinax` with `lignax`, `equinox`, and `meristax`
  installed leaves `"lignax"`, `"equinox"`, `"meristax"`, `"auxinax.finetune"`, and `"auxinax.integrations"` absent from
  `sys.modules`. All code and `ty` annotations pass across both `test-minimum` (`jax==0.11.2`, `optax==0.2.8`) and
  current CI resolutions.
- **Multi-Device Sharding & Checkpoint Integrity:** `FreezeGroupsState`, `averaging_mask`-partitioned
  `ScheduleFreeState`, `AccumulationState.pending_model_state`, `_LeafStateAggregator`, and `RNGStreams.quantization`
  preserve arbitrary explicit mesh shardings (verified on a 4-device CPU mesh: `with_reference_sharding`, compiled
  `jax.jit(tx.init)` placement, typed PRNG logical shard indexing in `array_storage.py`).
  `OptimizerReport.group_table(verbose=False)` remains strictly JSON-primitive, and `SCHEMA_VERSION = 1` strict manifest
  validation and warm-start compatibility checks remain intact.
- **Memory Isolation:** `OptimizerBundle` never retains references to `plan.frozen`. `project_params_fn` operates on
  `Trainable -> Trainable` by default (or dynamic `(Trainable, Frozen) -> Trainable` under
  `project_params_takes_frozen=True` in Spec `02`, still without storing `plan.frozen` on `OptimizerBundle`),
  `flora_exclude_mask` holds only `bool` / `None` leaves, and elementwise `jnp.isfinite` preservation inside
  `_apply_validated_projection` avoids keeping a duplicate full-model FP32 `raw_candidate` tree alive during step
  commits.

______________________________________________________________________

## Additional Resources

- [src/auxinax/EGM.md](../../src/auxinax/EGM.md), [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md),
  [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md), and
  [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) — Package contracts and verification suites.
- [stability policy](../reference/stability.md) and [checkpoint compatibility](../reference/compatibility.md) — Auxinax
  `3.x` public API surface, checkpoint contract, and supported runtime matrix.
- Upstream Lignax core design (`lignax` `docs/designs/01-core-spine.md`) — `FakeQuantized`, `LearnedQuantizer`,
  `StaticQuantizer`, `QArray`, `roles`, `clip_latent`, and `round_to` semantics.
- Reference papers:
  - Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740), for loss scaling and FP32 master
    weights. The pending accumulation window and retry rules belong to the step contract above.
  - The [JAX manual parallelism guide](https://docs.jax.dev/en/latest/notebooks/shard_map.html) explains when mapped
    values vary across devices. Check both gradient reductions and replica agreement on whether an update commits.
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving low-bit quantization through learnable offsets and better initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Nagel et al., *Overcoming Oscillations in Quantization-Aware Training*, ICML 2022
    ([arXiv:2203.11086](https://arxiv.org/abs/2203.11086)).
  - Chen et al., *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models*, ACL 2025
    ([arXiv:2407.11062](https://arxiv.org/abs/2407.11062)).
  - Liu et al., *ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization*, 2025
    ([arXiv:2502.02631](https://arxiv.org/abs/2502.02631)).
  - Jordan et al., *Muon: An optimizer for hidden layers in neural networks*, 2024
    ([kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/)).

## Future Improvements

- **Companion Spec `02`
  ([02-qat-recipes-cautious-adamw-and-dynamic-projection.md](02-qat-recipes-cautious-adamw-and-dynamic-projection.md),
  Implemented):** Consumes Spec `01`'s `project_params_fn`, `"quant.latent"` routing, and `freeze_groups` hooks, adding
  zero-optional-dependency QAT / `E2E-QP` recipes (`GroupRule.terms_any`, `GroupRule.forbidden`, `qat_group_rules`,
  `qat_adamw`, `qat_scale_only_adamw`, `lora_adamw(..., eps=...)`), `C-AdamW` preserving factorized QAT state via masked
  `cautious_preconditioner`, fail-closed dynamic `project_params_takes_frozen=True` projection unified across
  `schedule_free*` / `OptimizerBundle` / `EMA` / `SWA` / composite steps, zero-import quantized-closure warnings, and
  0-child registered PyTree checkpointing.
- **Companion Spec `03` ([03-low-precision-storage-and-codecs.md](03-low-precision-storage-and-codecs.md),
  Implemented):** Consolidates BF16 storage and DAZ/FTZ-safe `bf16+int8` split primitives in `src/auxinax/_storage.py`,
  ships public immutable `StateCodec` / `EncodedStateLeaf`, logical-axis `CompandedCodec` 8-bit EMA moments,
  `SplitCodec`, zero-gather `Blockwise8Codec`, non-QAT BF16 `Split` (`bf16+int8`) master residuals, and optional lazy
  `auxinax.integrations.lignax` / `LignaxQSpecCodec`.
- **Additional stochastic rounding policies.** Use the same `RNGStreams.quantization` contract as the
  [NVFP4 integration test](../../tests/integrations/test_meristax_plan.py). It passes `quantization_key` to
  `mxq.bind_compute_keys` before batching model calls. Test replay across SAM passes and checkpoint restore.
- **Delayed FP8 qualification.** Measure the complete optimizer step with matched scale granularity on independent
  training trajectories. Require comparable quality, at least 5% lower step time than current FP8 and lower latency than
  BF16. Validate distributed agreement, rejection and restart with real model gradients. The synthetic window tests and
  the ViT timing benchmark each cover only part of this contract.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
