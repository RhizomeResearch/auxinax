# Quantization-Aware Parameter Routing, Wrapped-Layer Discovery, and Step Hooks

- **Author:** clementpoiret
- **Status:** Approved
- **Date:** 2026-12-10

______________________________________________________________________

## Overview

Auxinax `3.0.0` needs zero-optional-dependency support for Quantization-Aware Training (QAT), QLoRA fine-tuning, and
running model-state observers produced by pure-JAX quantization libraries such as Lignax `v0.1.0` and model frameworks
such as Meristax `3.0.0`. This specification (`01-quantization-routing-and-steps.md`, referred to as Spec `01`) defines
the core layer: how `auxinax.optim` and `auxinax.finetune` route quantization-tagged parameter groups, protect wrapped
Equinox weights and standalone Optax loops from silent corruption, thread a dedicated quantization PRNG stream and
window-atomic model-state aggregation through training steps, and enforce idempotent parameter feasibility projections
across training updates and evaluation views (`EMA`, `SWA`, and `Schedule-Free`).

Base `import auxinax` remains strictly dependent on `jax` and `optax`. Spec `01` owns only low-level compiler, routing,
wrapped-layer, PRNG, model-state, and projection mechanics. All four user-facing QAT controls (`qat_group_rules` with
`latent_weight_decay=0.0`, `qat_proximal_dampening` and its decoupled-drift hook, `qat_scale_only_adamw` for end-to-end
quantization-parameter fine-tuning \[`E2E-QP`\], and cautious QAT masking) alongside `auxinax.integrations.lignax` live
in companion Spec `02` (`02-lignax-integration-and-qat.md`). Low-precision storage codecs (`_LeafStorageSpec`,
`StateCodec`, `Companded`, and `Split`) live in companion Spec `03` (`03-low-precision-storage-and-codecs.md`).

## The Problem

When a quantized or QAT model enters Auxinax `3.0.0` today, six concrete failure modes occur across plan-driven
fine-tuning (`auxinax.finetune`) and standalone optimizer usage (`auxinax.optim`):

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

1. **Forward stochastic quantization and future low-precision compute lack a checkpointed PRNG stream.** `RNGStreams`
   (`src/auxinax/finetune/config.py`) carries only `(forward, sam, stochastic_rounding)`. Stochastic fake-quantization
   rounding (`lignax.resolve(..., key=...)`), future `"noise"` QAT rounding, and future Lignax Design 03 NVFP4 backward
   stochastic rounding / random Hadamard transforms inside `@jax.custom_vjp` need a dedicated, checkpointed
   per-microbatch key that replays identically across SAM Pass 1 and Pass 2 without pre-folding `jax.lax.axis_index` and
   without shifting user batch `*args` in `loss_fn`.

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

- **User-facing QAT controls, decoupled-drift hooks, and Lignax integration helpers:** Lazy `auxinax.integrations`,
  `src/auxinax/integrations/lignax.py`, `make_trainable_clip_latent`, `partition_for_qat`, `decoupled_drift_tx`, all
  four zero-per-parameter-state QAT controls (`qat_group_rules` with `latent_weight_decay=0.0`,
  `qat_proximal_dampening`, `qat_scale_only_adamw` / `E2E-QP`, and unscaled-direction cautious QAT wiring),
  `LignaxQSpecCodec`, SPMD QAT health and flip telemetry, `make_meristax_finetune_step`, and `pyproject.toml`
  optional-extra declarations belong in companion Spec `02` (`02-lignax-integration-and-qat.md`).
- **Low-precision storage refactor and state codecs:** `_LeafStorageSpec`, public `StateCodec` / `EncodedStateLeaf`,
  `_checkpoint_tree.py` codec `metadata()`, `Companded` 8-bit moments, and non-QAT BF16 `Split` (`bf16+int8`) parameter
  residuals belong in companion Spec `03` (`03-low-precision-storage-and-codecs.md`).
- **Direct latent-free grid parameter updates and delayed FP8 scaling:** Deferred until upstream Lignax ships
  `lignax.grids(model)` and Lignax Design 03 XLA FP8 lowered GEMM (`xla_fp8`) clears its `>= 5%` GPU step-time gate.
  Spec `01` locks only the forward-compatible `RNGStreams.quantization` and window-atomic `model_state` seams.
- **Companion Meristax changes:** Foreign-node tag registration (emitting `"quant.latent"`, `"quant.scale"`,
  `"quant.zero_point"`, `"buffer"`), `LoRALinear` over `QArray`, activation sites, packed checkpoints, and ONNX export
  live in the Meristax repository.
- **Unreleased `3.0.0` legacy shims:** Auxinax `3.0.0` is unreleased; `RNGStreams`, `CompiledGroup`, `GroupRule`,
  `SAMConfig`, and `OptimizerBundle` are finalized directly for `3.0.0` while preserving existing `2.x`
  optimizer-manifest compatibility and warm-start detection.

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
    (`LoRALinear.lora_a`, `Block.proj`) normally—without importing `lignax`.
  - Passing active integer payloads raises `TypeError` naming exact PyTree path and dtype before allocating optimizer
    state (while frozen `None`-updated integer payloads in `apply_updates_prefix` QLoRA trees pass). Passing active
    `"quant.frozen"` float buffers when `lignax` is loaded raises `ValueError` naming path, role, and remediation, while
    explicit `"quant.scale"` / `"quant.zero_point"` overrides are not blocked by the `lignax.roles` check.

## Technical Plan (Architecture)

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
|      - Schedule-Free: single-outer schedule_free(averaging_mask, project_fn) |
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
|     -> bundle.update(grads, opt_state, opt_params)                           |
|     -> bundle.apply_updates (utils._apply_validated_projection: shape/dtype  |
|        validation + fused elementwise jnp.isfinite preservation)             |
|     -> _cast_tree_like (masters -> visible) + _tree_all_finite (guarded)     |
|     -> _commit_optimizer_result + FineTuneStepState.accumulation rollback /  |
|        two-stage _LeafStateAggregator commit + RNG commit                    |
+--------------------------------------+---------------------------------------+

Standalone auxinax.optim path (no FineTunePlan):
  Model -> _map_default_matrix_leaf / _unwrap_weight_path (dimension_numbers,
           convolution, hyperball, dion: unwrap .weight, exclude wrapper siblings)
        -> _require_trainable_tree (once at transform init: reject non-inexact
           with path + dtype; passive sys.modules.get("lignax") rejects quant.frozen)
```

### 1. Plan Validation, Specificity-Gated Group Compilation, and Freeze Horizons

#### 1.1 Semantic Term Matching and `encode_static`

- Define canonical term sets in `src/auxinax/finetune/groups.py`:
  - `QUANT_PARAM_TERMS = frozenset({"quant.scale", "quant.zero_point"})`
  - `QUANT_LATENT_TERMS = frozenset({"quant.latent", "latent_weight"})`
- `_group_matches_terms(group, terms)` matches exact lowercased terms against `group.role` and each entry of
  `group.tags` (never substring matching).
- Leave `DEFAULT_NO_DECAY_TAGS` (`src/auxinax/finetune/recipes.py`) and default `StateQuantizationConfig.keep_fp32_tags`
  (`src/auxinax/finetune/config.py`) unchanged so `no_decay_rules(priority=1)` does not shadow `priority=0` user rules
  and `2.x` `quantization_metadata` manifests remain bit-identical.
- Extend `encode_static` in `src/auxinax/finetune/_fingerprint.py` to encode `enum.Enum` instances canonically as
  `["enum", _type_name(cls), encode_static(value.value)]` so third-party PyTree static metadata containing enums passes
  `plan_fingerprint`. Do not add enum serialization to `src/auxinax/finetune/_checkpoint_tree.py`, because runtime
  optimizer and step-state checkpoints do not store `Enum` leaves.

#### 1.2 Specificity-Gated Precedence in `compile_groups`

- Any `PlanGroup` matching `QUANT_PARAM_TERMS` receives default `optimizer="adamw"` and `weight_decay_value=0.0` inside
  `compile_groups`.
- A `GroupRule` is classified as **quantizer-specific** if and only if its lowercased `tag` or `role` is in
  `QUANT_PARAM_TERMS`, or its `label` equals `group.label`. (`matches_rule` itself stays case-sensitive to match
  existing rule semantics.)
- For a quantizer-parameter group:
  - Broad rules (such as `GroupRule(role="backbone", optimizer="muon_adam", weight_decay_value=0.05)`) still apply
    `lr_multiplier` and freeze horizons unless overridden, **but are excluded from `optimizer` and `weight_decay`
    resolution** (and are recorded in `CompiledGroup.matched_rule_names` only if they contributed a non-ignored
    setting).
  - Quantizer-specific rules override `optimizer` and `weight_decay` using normal `priority` conflict checking while
    preserving `group.weight_decay == False` when the upstream plan marked the group non-decayed.
- In `validate_plan` (`src/auxinax/finetune/validation.py`), after `_normalize_group`, reject any `PlanGroup` that
  simultaneously matches `QUANT_PARAM_TERMS` and `QUANT_LATENT_TERMS` (`ValueError`).

#### 1.3 Per-Group Freeze Horizon Schema, Outer `freeze_groups`, and State Migration

- Add two mutually exclusive optional fields to `GroupRule` (`src/auxinax/finetune/config.py`, validated in
  `__post_init__`—`GroupRule` has no `to_dict()`/`from_dict()`):
  - `freeze_after_steps: int | None = None`: non-negative `Integral`, explicitly rejecting `bool`.
  - `freeze_after_fraction: float | None = None`: finite `Real` in `[0.0, 1.0]`, explicitly rejecting `bool`, resolved
    against `total_updates` as `int(round(fraction * total_updates))`.
- Extend `compile_groups(groups, optimizer, rules=(), *, total_updates: int | None = None)` (`groups.py`): resolve
  highest-priority freeze rules into `CompiledGroup.freeze_after_steps: int | None = None`, raising `ValueError` if a
  *matched* rule specifies `freeze_after_fraction` when `total_updates is None` or if same-priority rules conflict
  *after* fraction resolution. Keep `preview_groups(groups: tuple[CompiledGroup, ...])` signature unchanged and emit
  `"freeze_after_steps": group.freeze_after_steps` in its returned dicts. Include `"freeze_after_steps"` uniformly in
  every row of `OptimizerReport.group_table(verbose=False)` and `(verbose=True)`.
- Implement a single outer `FreezeGroupsState(NamedTuple)` (`freeze_count: jax.Array`, `inner_state: optax.OptState`)
  and
  `freeze_groups(inner, *, labels, group_freeze_steps, step_counter="optimizer") -> optax.GradientTransformationExtraArgs`
  in `src/auxinax/finetune/transforms.py`:
  - **Placement:** Added in `_with_guard_and_accumulation` **only when at least one `CompiledGroup` sets
    `freeze_after_steps is not None`**, placed immediately outside `always_skip_nonfinite` (and
    `_consume_rejected_attempts`) and inside `MultiSteps` / `flora_multisteps`. When no group freezes, the compiled
    state tree is unchanged.
  - **Pure-`jnp.where` execution (single unsplit CUDA graph):** Computes `active_L = state.freeze_count < T_L` per
    frozen label, zeroes frozen-group incoming gradients via label-aware
    `_zero_frozen_groups(tree, labels, active_by_label)` before `always_skip_nonfinite` and `clip_by_global_norm`, runs
    `inner.update(...)`, zeroes frozen-group output deltas via `_zero_frozen_groups` (zeroing decoupled decay and
    `decay_after_step` on frozen leaves), and recursively preserves frozen state subtrees through
    `AlwaysSkipNonFiniteState.inner_state` and `_chain_with_clipping` tuples using `jnp.where` +
    `_preserved_state_leaf`:
    - `MultiTransformState`: preserves `inner_states[label]` per frozen `label`.
    - `ScheduleFreeState`: preserves per-leaf fields (`z`, `weight_sum`, `lr_max`, `scheduled_lr`) per leaf and recurses
      into `base_state` (detecting participating Schedule-Free leaves from `old_sf.z` where `not _is_aux_leaf(z_leaf)`
      and preserving all of `ScheduleFreeState` when every participating Schedule-Free group is frozen).
    - `AdapterState`: preserves flat `mu[i]` / `nu[i]` entries aligned with `plan.trainable`'s flattened labels (both
      paired `LoRA-Pro` factors and non-paired `"adamw"` leaves) and freezes `AdapterState.count` when all groups are
      frozen.
  - **Isolation boundary:** Frozen-group `NaN` gradient isolation operates at the `bundle.update` /
    `always_skip_nonfinite` layer; step-level `_unscale_gradients` still checks all unscaled gradients before calling
    `optimizer.update`.
  - **Clocks & state migration:** `FreezeGroupsState.freeze_count` increments by `_last_finite(next_inner)` (imported
    from `update_status.py`) under `step_counter="optimizer"` and by `1` under `step_counter="attempt"`.
    `_advance_schedule_clocks` (`builders.py`) increments `FreezeGroupsState.freeze_count` **and** recurses into
    `node.inner_state`. In `src/auxinax/finetune/state_migration.py`:
    - Recursive `_strip_freeze_groups_tree` unwraps nested `FreezeGroupsState` nodes (including inside `AveragingState`,
      `MultiStepsState`, and `_FloraSteps`) for `same_layout` comparison, while canonical path lookup drops only the
      `"attr:inner_state"` hop under `FreezeGroupsState` so `same_window`, `keep_averages` (`EMA`/`SWA`), and non-owned
      leaf lookups (`AlwaysSkipNonFiniteState`, `ScheduleFreeState`, `AdapterState`, `GlobalNormClipState`) stay
      invariant across freeze-rule additions/removals.
    - `_CounterOwner` adds `"freeze_schedule"` (mapping `"attr:freeze_count"` in 1-arg `_counter_owner(tokens)`,
      preserved only under `"continue_global_step"`, emitted in `_clock_behavior` only when `"freeze_schedule"` is
      observed so existing non-freeze migrations preserve the 4-key `report.clock_behavior` contract); newly added
      `FreezeGroupsState.freeze_count` under `"continue_global_step"` is seeded deterministically via
      `_extract_global_step_counter(old_state, step_counter=...)` when source clocks agree (otherwise initialized to
      `0`).
    - Clock transfer handles both `MultiTransformState <-> MultiTransformState` and bidirectional
      `_FactorizedAdamWState <-> MultiTransformState` transitions, and `ScheduleFreeState` per-leaf trees (`z`,
      `weight_sum`, `lr_max`, `scheduled_lr`) are registered in `_PARAM_FIELDS`.

### 2. Forced FP32 Scale Moments, All-Builder Routing, Flora/SAM Protection, and State Size Estimation

#### 2.1 Forced FP32 Moments Decoupled From `adamw8` `keep_fp32_tags`

- Define `group_forces_fp32_moments(group: CompiledGroup) -> bool` in `src/auxinax/finetune/state_estimation.py`:
  returns `True` strictly when `_group_matches_terms(group, QUANT_PARAM_TERMS)` is `True` (`"quant.scale"` or
  `"quant.zero_point"`).
- Keep `quantize_group_state(group, quantization)` returning `False` whenever `group_forces_fp32_moments(group)` or
  existing `quantization.keep_fp32_tags` matches.
- Override moment precision to `jnp.float32`—including `adamw8(..., fallback_dtype=jnp.float32)` and
  `estimate_adamw8_moment_leaves`—**only** when `group_forces_fp32_moments(group)` returns `True`. Existing non-QAT BF16
  plans, `_can_use_factorized_adamw`, and `adamw8` `keep_fp32_tags` (`bias`/`norm`/`embed`) using
  `fallback_dtype=jnp.bfloat16` stay unchanged.
- `_can_use_factorized_adamw` (`builders.py`) returns `False` whenever any group forces FP32 over non-FP32
  `precision.moment_dtype`, sets `freeze_after_steps`, or overrides `optimizer`.

#### 2.2 Uniform Builder Routing Across All Five Builder Families

(The factorized AdamW fast path `_build_factorized_adamw_transform` lives inside `_build_grouped_transform`.)

- **`_build_grouped_transform` (`adamw`, `adamw8`):** Passes forced `jnp.float32` `mu_dtype` (for `adamw`) or
  `quantize=False` + `fallback_dtype=jnp.float32` (for `adamw8`) when `group_forces_fp32_moments(group)` is `True`.
- **`_build_grouped_hybrid_transform` (`muon_adam`, `normuon_adam`, `aurora_adam`, `prism_adam`, `kron_adam`):** Accepts
  `group.optimizer == "adamw"` alongside `optimizer.name`. Constructs `"adamw"` groups with pre-overwrite `b1=adam_b1`
  (never matrix `beta1`), `b2=adam_b2`, `eps=adam_eps`,
  `nesterov=optimizer.nesterov if family_kwargs.get("adam_nesterov") is None else family_kwargs["adam_nesterov"]`,
  `use_magma=False`, `weight_decay=group.weight_decay_value`, and forced FP32 `mu_dtype` when applicable. Keep legacy
  `kron_adam` `method_config` compatible (recording `"adam_b1"` only when mixed `"adamw"` groups exist).
- **`_build_research_transform` (`dion`, `dion2`, `dion3`, `soap`, `shampoo`, `adafactor`, `lora_fa`, `lora_pro`):**
  - Allows `group.optimizer == "adamw"` alongside `optimizer.name` (`builders.py:309`).
  - For `dion`, `dion2`, `dion3`, `soap`, `shampoo`, and `adafactor`: builds plain FP32 `adamw` (`b1=optimizer.b1`,
    `b2=optimizer.b2`, `eps=optimizer.eps`) directly for `"adamw"` groups (bypassing `partition_convolutions` when
    `convolution_spec is not None`).
  - For `LoRAFAConfig` and `LoRAProConfig`: `adapter_transform` (`adapter_optim.py`) already allocates FP32 moments
    unconditionally, runs plain AdamW on non-paired leaves, and scales by `group.effective_lr`; keep its signature and
    add compile-time validation rejecting paired adapter factors placed in an `"adamw"` group or `LoRA-Pro` pairs whose
    factors have mismatched `freeze_after_steps` (`ValueError`).
- **`_build_projected_transform` (`galore_adamw`, `apollo_adamw`):** Applies forced FP32 moments on `"adamw"` fallback
  groups.
- **`_build_grouped_schedule_free_transform` (`schedule_free_adam`):**
  - Uses single-outer `schedule_free(..., averaging_mask=..., project_fn=project_params_fn)` wrapping the unified
    clipped `_multi_transform` `base_optimizer`.
  - `averaging_mask` is a boolean PyTree (`None` at frozen leaves): `True` for
    `group.optimizer == "schedule_free_adam"`, `False` for `"adamw"` groups (including `"quant.scale"` /
    `"quant.zero_point"`).
  - Non-participating `"adamw"` groups are permitted alongside `"schedule_free_adam"` in
    `_build_grouped_schedule_free_transform`, capturing `adam_b1` before `_resolve_method` zeroes `b1` (defaulting
    `0.0 -> 0.9`, covering both `schedule_free_adam_from_plan` and `compile_optimizer(method=ScheduleFreeConfig())`),
    using `b1=adam_b1` on `"adamw"` groups vs `b1=optimizer.b1` on `"schedule_free_adam"` groups, and applying forced
    FP32 `mu_dtype` whenever `group_forces_fp32_moments(group)` is `True`.
  - When `ScheduleFree+` `use_adamc` is enabled, restrict `inner_weight_decay = 0.0`, `_single_adamc_weight_decay`, and
    `_decay_mask_from_labels` strictly to `group.optimizer == "schedule_free_adam"` (keeping explicit
    `group.weight_decay_value` on `"adamw"` groups); inside `schedule_free`, `averaging_mask=False` leaves store `None`
    across all four per-leaf `ScheduleFreeState` trees (`z`, `weight_sum`, `lr_max`, `scheduled_lr`—masking
    `effective_lr_tree` to `None` so `init_fn` and `update_fn` share identical PyTreeDef), skip Schedule-Free reductions
    (including `_sum_abs_tree(updates, state.z)` under `polyak=True`), `polyak_lr` scaling, `adamc_decay_updates`, and
    `_sf_interpolate_y`, pass `base_updates` directly to output, and return current $y_t$ verbatim in
    `schedule_free_eval_params`.

#### 2.3 Flora Sketch Exclusion, SAM Scale Protection, and Shared Traced State Estimation

- **Flora (`src/auxinax/finetune/flora.py`, `config.py`, `builders.py`, `step.py`):**
  - Add optional `exclude_mask: Any | None = None` (`None` at frozen positions, `bool` at active leaves) to
    `init_buffer`, `_map_project`, `accumulate`, `reconstruct`, and `flora_multisteps`, updating all existing PyTree
    traversals in `flora.py` to use `is_leaf=lambda x: x is None` with `None` pass-through guards. Upgrade
    `flora_multisteps` to `optax.GradientTransformationExtraArgs` (`inner = optax.with_extra_args_support(inner)`,
    forwarding `**extra_args` into `inner.update` and `jax.eval_shape`).
  - `compile_optimizer` builds lightweight `flora_exclude_mask` (marking active `QUANT_PARAM_TERMS` leaves `True`),
    stores it on `OptimizerBundle.flora_exclude_mask` (zero frozen arrays), and threads it into `flora_multisteps`.
  - `init_accumulation_state(..., bundle=None, exclude_mask=None)` raises `ValueError` if both `bundle` and
    `exclude_mask` are passed, otherwise forwards `bundle.flora_exclude_mask` or `exclude_mask` to `flora.init_buffer`,
    and `make_accumulating_loss_bundle_update_step` threads `optimizer.flora_exclude_mask` through `accumulate`,
    `reconstruct`, and window resets.
- **SAM / ASAM (`config.py`, `step.py`):** Add `perturb_quant_params: bool = False` to `SAMConfig` and `ASAMConfig`
  (serialized in `to_dict()` / `from_dict()` with default `False`). Update `_perturb_label` to return `False` whenever
  `not config.perturb_quant_params` and group terms intersect `QUANT_PARAM_TERMS`.
- **Shared traced state estimation (`builders.py`, `diagnostics.py`):**
  - Remove the early `base_tx.init` trace at `builders.py:722-728` and delete the now-dead
    `_estimate_galore_state_bytes` and `_estimate_apollo_state_bytes` helpers. Update `estimate_optimizer_state`
    (`builders.py:1605`) for per-group `group_forces_fp32_moments(group)`.
  - Extract one shared `_uses_traced_state_estimate(...)` helper returning `True` for `_TRACED_STATE_FAMILIES` (which
    already includes `galore_adamw` and `apollo_adamw`), `kron_adam`, Flora, `convolution_spec`, mixed group optimizers,
    forced-FP32 overrides over non-FP32 `precision.moment_dtype`, or `freeze_after_steps is not None`.
  - Compute traced `state_estimate` once on the final wrapped `tx.init` via
    `tree_state_nbytes(jax.eval_shape(tx.init, normalized.trainable))` (`src/auxinax/optim/adam8.py`, avoiding
    `AttributeError` on `AveragingState.ema_mask` booleans and summing `QuantizedBlocks`).
  - In `diagnostics.py:estimate_optimizer_state_memory`: if `bundle.optimizer_config.name == "kron_adam"` and caller
    passes an explicit conflicting `preconditioner_dtype`
    (`preconditioner_dtype is not None and jnp.dtype(preconditioner_dtype) != jnp.dtype(bundle.precision_config.preconditioner_dtype)`),
    use analytic `_estimate_kron_leaves` on plain unmixed/unfrozen/non-Flora `kron_adam` and raise `ValueError`
    otherwise.
  - Unify all inline `state_policies` dicts (`builders.py:675-682, 701-704, 729, 804-807`) into `_state_policies`
    (`builders.py`) so every optimizer family reports `"adamw_fp32_moments"` when
    `group_forces_fp32_moments(group) and group.optimizer == "adamw"` overrides a non-FP32 `precision.moment_dtype`,
    `adamw8`, or a non-`"adamw"` optimizer family (do not add a separate unbacked `"moment_dtype"` column to
    `OptimizerReport.group_table`). In `diagnostics.py`, add `"attr:freeze_count"` to `_is_counter_path` and honor
    `group_forces_fp32_moments` in `_estimate_moment_leaves`.

### 3. Wrapped Equinox Layer Discovery and Standalone Zero-Import Guards

#### 3.1 Duck-Typed `.weight`-Wrapper Discovery and Sibling Exclusion

- Define exact zero-import wrapper detection `_is_weight_wrapper(node, parent_key)` in
  `src/auxinax/optim/dimension_numbers.py`: returns `True` when `node` is a registered PyTree node (not an array and
  `not isinstance(node, (list, dict, tuple))`) whose one-level PyTree child keys (`ks`, obtained via
  `jax.tree_util.tree_flatten_with_path(node, is_leaf=lambda x: x is not node)` checking `len(path) == 1`) include
  `GetAttrKey("weight")` (whether `.weight` is an array or `None`) and satisfy **either**:
  - `ks == {GetAttrKey("weight"), GetAttrKey("quantizer")}` (matches `lignax.FakeQuantized` at any attribute name such
    as `.weight`, `.w1`, `.in_proj_weight`, dict/list entry, or root), OR
  - `parent_key in (GetAttrKey("weight"), DictKey("weight")) and not callable(node)` (matches custom non-Lignax wrapper
    dataclasses in `.weight` slots while never matching callable `eqx.Module` layers such as `eqx.nn.Linear`,
    `LoRALinear`, or `Block`).
- Define three small shared helpers in `dimension_numbers.py`:
  - `_unwrap_weight_path(weight_obj)`: loops `while _is_weight_wrapper(cur, GetAttrKey("weight"))` to unwrap direct
    arrays or arbitrarily nested `.weight`-wrapping PyTree containers, returning `(inner, target_path)` when the
    terminal `.weight` is an array (`not _is_aux_leaf(cur) and hasattr(cur, "ndim")`) and `None` otherwise (including
    scale-only `weight=None` wrappers).
  - `_assign_layer_weight_spec(layer, make_spec)`: resolves `unwrapped = _unwrap_weight_path(layer.weight)`, computes
    `target_spec = None if unwrapped is None else make_spec(unwrapped[0])` (so `Conv` layers read `inner.ndim` rather
    than `layer.weight.ndim`), and maps `target_spec` strictly at `target_path` while preserving `_is_aux_leaf` (`None`
    and `optax.MaskedNode`) and assigning `None` to all active sibling leaves.
  - `_map_default_matrix_leaf(params, leaf_fn, *, excluded_value=None, node_handler=None)`: recursively traverses
    `params` via one-level flattening, preserving `_is_aux_leaf` (`None` and `optax.MaskedNode`) verbatim at every
    position (including `wrapper.weight is None` and `None`/`MaskedNode` sibling fields), checking `node_handler(node)`
    before `_is_weight_wrapper(node, parent_key)`, applying `leaf_fn` strictly to active array `.weight` children, and
    emitting `excluded_value` strictly on active non-aux leaves inside excluded sibling subtrees while traversing
    composite modules normally.
- Reuse `_map_default_matrix_leaf` and `_assign_layer_weight_spec` across all four default matrix/convolution/Hyperball/
  Dion partitioners:
  - `_get_dimension_numbers(None, params)` (`dimension_numbers.py`, `excluded_value=None`)
  - `_default_rank2_hyperball_mask(params)` (`hyperball.py`, `excluded_value=False`)
  - `labels(p)` (`dion.py`, `excluded_value="adam"`)
  - `equinox_convolution_spec` (`convolution.py`), replacing its outer `jax.tree.map` with
    `_map_default_matrix_leaf(model, ..., excluded_value=None, node_handler=_module_spec)` where `_module_spec` uses
    `_assign_layer_weight_spec` to assign `MatrixDimensionNumbers(1, 0)` to `eqx.nn.Linear` and `ConvLayout`
    (`mode="fourier"` or `"flatten"`) to `eqx.nn.{Conv, ConvTranspose}` (returning `None` for non-layer nodes), while
    `_make_equinox_matrix_spec` (`dimension_numbers.py`) also delegates directly to `_assign_layer_weight_spec`.

#### 3.2 Centralized `_require_trainable_tree` and Passive `"quant.frozen"` Guard

- Add two small helpers in `src/auxinax/utils.py`:
  - `_check_lignax_frozen_leaves(tree: Any, caller: str) -> None`: performs one dictionary lookup
    `lignax_mod = sys.modules.get("lignax")`. If absent or lacking `roles`, returns immediately. Otherwise skips tree
    copying if no `optax.MaskedNode` is present (replacing `MaskedNode` with `None` only when needed), flattens
    `clean_tree` and `lignax_mod.roles(clean_tree)` with `is_leaf=lambda x: x is None`, and raises `ValueError` naming
    path, role (`"quant.frozen"`), and remediation (`lignax.trainable_mask` / `equinox.partition`) if any active leaf
    has role `"quant.frozen"`. Active `"quant.scale"` and `"quant.zero_point"` leaves are not blocked by this check.
  - `_require_trainable_tree(tree: Any, caller: str, *, check_lignax: bool = True) -> None`: walks active non-aux leaves
    (`is_leaf=_is_aux_leaf`), raises `TypeError` naming `caller`, `keystr(path)`,
    `getattr(leaf, "dtype", type(leaf).__name__)`, and partitioning remediation for any Python `bool`/`int` or array
    leaf with `not jnp.issubdtype(leaf.dtype, jnp.inexact)`, and then calls `_check_lignax_frozen_leaves(tree, caller)`
    when `check_lignax` is `True`.
- **Placement (once per transform `init`, never inside `_zeros_like_tree`):**
  - Call `_require_trainable_tree(params, caller=...)` at line 1 of `init` / `init_fn` (before `resolve_dim_nums` or
    state allocation, matching `_reject_complex_tree`) in every standalone optimizer and wrapper boundary (all stateful
    standalone optimizers plus stateless `cautious_preconditioner`): `scale_by_adam` (`optim/adam.py`), `scale_by_muon`
    (`optim/muon.py`), `scale_by_normuon` (`optim/normuon.py`), `scale_by_trasmuon` (`optim/trasmuon.py`),
    `scale_by_rmnp` (`optim/rmnp.py`), `scale_by_aurora` (`optim/aurora.py`), `scale_by_prism` (`optim/prism.py`),
    `scale_by_adam8`, `apply_hyperball`, `dion`/`dion2`/`dion3`, `scale_by_kron`, `soap`, `shampoo`, `galore_adamw`,
    `apollo_adamw`, `adafactor`, `scale_by_pion`, `soda`, `cautious_preconditioner` (`optim/cautious.py`), and
    `schedule_free`.
  - In `apply_updates` and `apply_updates_prefix`, switch `jax.tree.map` to `jax.tree_util.tree_map_with_path` and
    validate each active `(p, u)` pair (`not _is_aux_leaf(u) and not _is_aux_leaf(p)`) inside the shared
    `_apply_update_leaf` helper before `jnp.asarray(p)` (`TypeError` with `caller`, `keystr(path)`, and
    `getattr(p, "dtype", type(p).__name__)`), leaving frozen `None`/`MaskedNode`-updated integer leaves and non-array
    frozen subtrees in QLoRA prefix updates untouched.
  - In `validation.py:validate_plan`, include `_path_to_string(path)` and `getattr(leaf, "dtype", type(leaf).__name__)`
    in its existing `ValueError` on non-inexact trainable leaves and call
    `_check_lignax_frozen_leaves(plan.trainable, caller="validate_plan")`.

### 4. Feasibility Projection Across Custom Loops, Steps, `EMA`/`SWA`, and `Schedule-Free`

#### 4.1 Shared `_apply_validated_projection`, `project_params_fn`, and `OptimizerBundle.apply_updates`

- Add `_apply_validated_projection(project_fn, candidate, *, caller) -> Any` in `src/auxinax/utils.py` (shared across
  `OptimizerBundle.apply_updates`, `averaging.py`, and `schedulefree.py` without violating the base import firewall):
  - Calls `projected = project_fn(candidate)` and validates at trace time that PyTreeDef, active non-aux
    (`not _is_aux_leaf`) leaf positions, shapes, and leaf dtypes match `candidate` (`ValueError` on mismatch).
  - Applies fused elementwise `jnp.where(jnp.isfinite(raw_leaf), proj_leaf, raw_leaf)` per active non-aux array leaf
    (skipping `_is_aux_leaf`, i.e., `None` and `optax.MaskedNode`) so saturating projections (e.g., `jnp.clip`) can
    never mask `+/-inf` or `NaN` overflows into finite boundary commits—with **zero** extra global reduction kernel and
    **zero** `(raw_candidate, candidate_master)` FP32 HBM double-buffering.
- Add `project_params_fn: Callable[[Any], Any] | None = None` to `compile_optimizer` (forwarded via `**kwargs` in
  `optimizer_from_plan`) and store it on `OptimizerBundle.project_params_fn` (idempotent `Trainable -> Trainable`, never
  retaining `plan.frozen`). Record `"has_project_params_fn": self.project_params_fn is not None` in `bundle.manifest()`.
- Add a single canonical method
  `OptimizerBundle.apply_updates(self, params, updates, *, key=None, stochastic: bool | None = None) -> Any` in
  `config.py`:
  - Resolves
    `use_stochastic = (self.precision_config.parameter_rounding == "stochastic") if stochastic is None else stochastic`
    (never calling `jax.lax.axis_index` so it works outside `shard_map`), computes
    `candidate = auxinax.apply_updates(params, updates, key=key, stochastic=use_stochastic)`, and applies
    `_apply_validated_projection(self.project_params_fn, candidate, caller="OptimizerBundle.apply_updates")` when
    `self.project_params_fn is not None` and `"schedule_free" not in self.eval_views`.
  - Confirm `bundle.eval_params(params, state, view="optimizer")` returns `params` verbatim.
- No separate step-only `post_update_fn` or `post_update_model_fn` parameters are added to `step.py`.

#### 4.2 `EMA` and `SWA` Averaging Integration

- Add optional `project_params_fn: Callable[[Any], Any] | None = None` to `_build_averaging`, `wrap_with_averaging`
  (leaving `init_fn` unprojected), and `make_averaging_eval_fn` (`src/auxinax/finetune/averaging.py`).
- Inside `wrap_with_averaging`'s `update_fn`, detect active Schedule-Free via
  `schedule_free_active = any(isinstance(node, ScheduleFreeState) for node in _wrapped_states(inner_state))`, compute
  `projected_next_params = _apply_validated_projection(project_params_fn, next_params, caller="wrap_with_averaging")` at
  most once when `project_params_fn is not None and not schedule_free_active` and at least one enabled average uses
  `source_view in {None, "optimizer"}`, and pass `projected_next_params` (instead of `next_params`) into
  `_averaging_source_params` only for enabled averages (skipping `_averaging_source_params` on disabled averages,
  avoiding double-projection on `Schedule-Free`, and leaving `source_view == "schedule_free_eval"` uncorrupted).
- Inside `make_averaging_eval_fn`, apply `_apply_validated_projection` to resolved `"ema"` and `"swa"` views so
  `bundle.eval_params` and `bind_evaluation_view` return feasible parameters without requiring `plan.frozen`.

#### 4.3 `Schedule-Free` Coupled Projection

- Add optional `averaging_mask: Any | Callable[[optax.Params], Any] | None = None` and
  `project_fn: Callable[[Any], Any] | None = None` to `schedule_free`, and optional `project_fn` to
  `schedule_free_eval_params` (`src/auxinax/schedules/schedulefree.py`), switching all internal tree traversals and
  `is None` / `is not None` leaf guards to `_is_aux_leaf`.
- Before invoking `project_fn` inside `schedule_free`'s `update_fn`, assemble one unmasked candidate tree: `z_next` (in
  `state_dtype`) on participating leaves and `(params + base_updates).astype(params.dtype)` on non-participating leaves.
  Apply `_apply_validated_projection(project_fn, candidate_tree, caller="schedule_free")` once so coupled bounds (such
  as `lignax.clip_latent`) see live `(weight, raw_scale_{t+1})` values together while preserving `+/-inf` overflows
  elementwise. Write projected participating leaves back to `z_next` before `_sf_interpolate_y` (preserving the convex
  feasible set without $1/\beta_1$ extrapolation drift), and emit non-participating output deltas in FP32 before
  casting:
  `(projected_leaf.astype(jnp.float32) - params.astype(jnp.float32)).astype(jnp.result_type(base_updates, jnp.float32))`.
- In `schedule_free_eval_params(state, params, *, project_fn=None)`: validate `isinstance(state, ScheduleFreeState)` (or
  `hasattr(state, "b1") and hasattr(state, "z") and state.b1 is not None`, avoiding crashes when `z` is `None` on a
  single non-participating leaf), reconstruct $x_t$ on `zi is not None` leaves, cast leaves to `yi.dtype`, apply
  `_apply_validated_projection` when `project_fn is not None`, and restore `zi is None` leaves to `yi` verbatim.

#### 4.4 Step Commit Execution Order and 14-Builder Classification

- In `src/auxinax/finetune/step.py`, `_apply_parameter_updates` retains `partition_axes` key folding into `sr_key` and
  delegates to `optimizer.apply_updates(...)`. All 14 parameter-updating step builders route updates through
  `optimizer.apply_updates`:
  - **6 `_commit_update` guarded builders** (`make_loss_scaled_master_update_step`,
    `make_plan_loss_scaled_master_update_step`, `make_stateful_loss_scaled_master_update_step`,
    `make_finetune_update_step`, `make_stateful_sam_step`, `make_finetune_sam_step`): project FP32 `master_params`
    before `_cast_tree_like`; existing `_tree_all_finite((candidate_visible, candidate_master))` automatically catches
    both pre- and post-projection overflows via `_apply_validated_projection`'s elementwise `isfinite` preservation.
  - **1 external-accumulation guarded builder** (`make_accumulating_loss_bundle_update_step`): calls
    `optimizer.apply_updates(weights, updates, stochastic=False)`, checks
    `cand_finite = _agree_across_axes(_tree_all_finite(candidate), optimizer)`, and rolls back `(weights, state)` via
    `_select_tree` (folding `cand_finite` into `update_applied` and `info.all_finite`, plus checking
    `bundle.new_model_state` finiteness per microbatch).
  - **7 unguarded direct builders** (`_direct_update_step` -> `make_update_step`, `make_plan_update_step`; inline
    `make_master_update_step` -> `make_master_update_step`, `make_plan_master_update_step`; `_direct_loss_bundle_step`
    -> `make_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`; inline `make_sam_step`): call
    `optimizer.apply_updates(..., stochastic=False)` without finiteness rollback (matching their existing contract).
  - *(The 15th builder, `make_skip_attempt_step`, performs no parameter updates.)*
- Elementwise `project_params_fn` runs unconditionally (zero `jax.lax.cond`, zero `_run_if` `while_loop` splits, letting
  XLA CSE fuse `wrap_with_averaging` and `bundle.apply_updates` on a single CUDA graph).

### 5. `RNGStreams.quantization` and Window-Atomic `model_state` Aggregation

#### 5.1 `RNGStreams.quantization`

- Extend `RNGStreams` (`src/auxinax/finetune/config.py`, registered PyTree dataclass in `_FIELD_SCHEMA_DATACLASSES`)
  with a required 4th field `quantization: Any` for `3.0.0`.
- In `init_rng_streams(seed)`: keep `forward, sam, stochastic_rounding = jax.random.split(root, 3)` unchanged so
  existing streams remain bit-identical, and derive `quantization = jax.random.fold_in(root, 0x5155414E)` (`0x5155414E`
  is ASCII `"QUAN"`).
- Append `quantization_key: Any | None = None` as the final defaulted field of `StatefulStepInfo` and
  `StatefulSAMStepInfo`.
- Add `pass_quantization_key: bool = False` to `make_stateful_loss_scaled_master_update_step`,
  `make_finetune_update_step`, `make_stateful_sam_step`, and `make_finetune_sam_step`:
  - Do **not** use `inspect.signature` reflection (which rejects valid `jax.checkpoint` / C-wrapped callables); let
    Python raise its native `TypeError` on the first traced call of `loss_fn(..., quantization_key=quant_key)` if
    unsupported. Keep explicit runtime guards raising `ValueError` when `pass_quantization_key=True` and `rng is None`,
    and `TypeError` if the caller also supplies `"quantization_key"` in `**kwargs`.
  - When `pass_quantization_key=True`: split `(candidate_rng, quant_key) = _next_quantization_key(candidate_rng)`, pass
    `quantization_key=quant_key` by keyword to `loss_fn`, replay the identical `quant_key` across SAM Pass 1 and Pass 2,
    expose it on step info, and advance `rng.quantization` in `_commit_rng` on every finite committed microbatch
    (`committed == True`, matching `rng.forward`). When `pass_quantization_key=False`, `rng.quantization` stays
    unchanged. Auxinax never pre-folds `jax.lax.axis_index` into `quantization_key` so weight quantization draws stay
    identical across data- and tensor-parallel replicas unless the loss explicitly folds a shard axis.

#### 5.2 Window-Atomic `model_state` Aggregation and `make_leaf_state_aggregator`

- **Reuse `FineTuneStepState.accumulation` with zero-duplicate-config DX:**

  - `AccumulationState` (`config.py`) already carries `pending_model_state`, `pending_model_state_valid`,
    `microsteps_in_window`, and `all_finite`, and `FineTuneStepState.counters` carries `successful_update`.
  - Add optional
    `state_policy: Literal["frozen", "microbatch_sequential", "optimizer_step_aggregate", "external"] | None = None` to
    `init_finetune_step_state`. When `state_policy in (None, "optimizer_step_aggregate")`, `_window_accumulation_state`
    populates `pending_model_state = model_state` (buffer-shared, `pending_model_state_valid = jnp.asarray(False)`)
    whenever `accumulation.steps > 1 and model_state is not None`—so idiomatic `init_finetune_step_state` +
    `make_finetune_update_step(..., state_policy="optimizer_step_aggregate")` works without repeating `state_policy`,
    while callers with large frozen `model_state` can pass `state_policy="frozen"` (or `"microbatch_sequential"` /
    `"external"`) to keep `pending_model_state = None`. Raise `ValueError` in `make_finetune_update_step` if
    `accumulation.steps > 1 and state_policy == "optimizer_step_aggregate" and step_state.model_state is not None and step_state.accumulation.pending_model_state is None`.
  - Keep unpacked `make_stateful_loss_scaled_master_update_step`'s 6-input / 7-output signature intact; fail fast at
    build time (`ValueError`) only when `accumulation.steps > 1` is combined with
    `state_policy="optimizer_step_aggregate"`, directing callers to `make_finetune_update_step`.
  - Add explicit `freeze_model_state_after_steps: int | None = None` (`Integral`, rejecting `bool`, `>= 0`) to
    `make_finetune_update_step` and `make_finetune_sam_step`, applying to both `"optimizer_step_aggregate"` and
    `"microbatch_sequential"` via `_select_tree(successful_update < freeze_model_state_after_steps, merged, old_state)`.

- **Window-atomic commit and non-destructive finiteness rules:**

  - In `_check_state_policy` (`step.py`, covering all 4 stateful step builders), raise `ValueError` if
    `model_state_aggregator is not None` and `state_policy != "optimizer_step_aggregate"`.
  - Add internal `manage_model_state: bool = True` to both `_make_stateful_master_step` and `_make_sam_core`. Both
    `make_finetune_update_step` and `make_finetune_sam_step` pass `manage_model_state=False` and share one internal
    model-state / `freeze_model_state_after_steps` commit helper alongside `_advance_step_state` (preserving
    `_make_sam_core`'s pure `*args, **kwargs` forwarding to `loss_fn` and checking Pass-1 `proposed_model_state`
    finiteness only).
  - Separate `grad_committed = jnp.logical_and(grads_finite, commit.accepted)` from combined `info.all_finite`, gating
    `_commit_rng` and `_advance_step_state` / `_advance_step_counters(committed=grad_committed)` on `grad_committed` so
    `counters.loss_scale_growth_step` stays in lockstep with `loss_scale_state.growth_tracker` and RNG streams do not
    replay on observer-only `NaN`.
  - Check `proposed_finite` **only when `state_policy in ("microbatch_sequential", "optimizer_step_aggregate")`** and
    `proposed_model_state is not None` (never touching `"frozen"`/`"external"` callers, never injecting synthetic `NaN`s
    into finite gradients, and keeping raw `grads_finite` for `_updated_loss_scale_state`). On normal forward/backward
    overflows (`grads_finite == False` / `status.window_discarded`), both parameters and `pending_model_state` roll back
    together; on observer-only non-finite `proposed_model_state` (`proposed_finite == False` while
    `grads_finite == True`), track
    `window_model_state_finite = jnp.logical_and(step_state.accumulation.all_finite, proposed_finite)` so the poisoned
    window rolls back `pending_model_state` and reports
    `info.all_finite = jnp.logical_and(grad_committed, window_model_state_finite)` through window completion. On window
    boundaries, reset `pending_model_state_valid = jnp.asarray(False)`, `all_finite = jnp.asarray(True)`, and
    `microsteps_in_window = jnp.asarray(0, dtype=jnp.int32)`.
  - For `accumulation.steps == 1` (`pending_model_state is None`), `_LeafStateAggregator` bypasses `reduce_window` and
    calls `commit_step(model_state, proposed)` directly. For `accumulation.steps > 1`:
    - `_LeafStateAggregator` uses `window_count = step_state.accumulation.microsteps_in_window + 1` (`1..k`, never the
      reset `status.microsteps_in_window`), seeds microbatch 1 (`pending_model_state_valid == False`) with `proposed`
      (preserving `model_state` on `"keep"` leaves), calls `reduce_window(pending_model_state, proposed, window_count)`
      on microbatches `2..k`, and calls `commit_step(model_state, next_pending)` on boundary commit.
    - Plain user-supplied binary `ModelStateAggregator(old, new)` callables seed from `model_state` on microbatch 1
      (`base = _select_tree(pending_model_state_valid, pending_model_state, model_state); next_pending = agg(base, proposed)`)
      and **replace** `model_state = next_pending` on boundary commit (avoiding double-counting `old_model_state` on
      additive hooks while keeping rollback atomic).

- **Two-stage `make_leaf_state_aggregator` (`src/auxinax/finetune/step.py`):**

  ```python docs-test:skip
  def make_leaf_state_aggregator(
      default: LeafStateReduction = "latest",
      *,
      rules: (
          Mapping[str | Callable[[tuple[Any, ...], Any], bool], LeafStateReduction]
          | Sequence[
              tuple[str | Callable[[tuple[Any, ...], Any], bool], LeafStateReduction]
          ]
      ) = (),
  ) -> ModelStateAggregator: ...
  ```

  - Returns internal frozen callable class `_LeafStateAggregator` implementing
    `__call__(self, old, new) -> self.commit_step(old, new)` (satisfying `ModelStateAggregator`) plus explicit
    `reduce_window(pending, proposed, window_count)` and `commit_step(old_state, window_value)` methods.
  - Each leaf resolves to a `(window_reduce, step_update)` pair:
    - Intra-window `window_reduce`: `"mean"` (unbiased online mean `pending + (proposed - pending) / window_count` in
      FP32, cast back with sharding preserved), `"max"`, `"min"`, `"latest"`, `"keep"`.
    - Inter-step `step_update`: `"replace"`, `"max"`, `"min"`, `"keep"`, or `("ema", decay)` (in FP32:
      `(decay_f32 * old_leaf.astype(jnp.float32) + (1.0 - decay_f32) * window_value.astype(jnp.float32)).astype(old_leaf.dtype)`
      with `with_reference_sharding`, validated `0.0 <= decay < 1.0`, rejecting `bool` / non-finite, applied once per
      committed window).
    - Public type aliases: `WindowStateReduction = Literal["mean", "max", "min", "latest", "keep"]`,
      `StepStateReduction = Literal["replace", "max", "min", "keep"] | tuple[Literal["ema"], float]`, and
      `LeafStateReduction = Literal["latest", "mean", "max", "window_max", "min", "window_min", "keep"] | tuple[Literal["ema"], float] | tuple[WindowStateReduction, StepStateReduction]`
      with shorthands `"latest"` -> `("latest", "replace")`, `"mean"` -> `("mean", "replace")`, `"max"` ->
      `("max", "max")`, `"window_max"` -> `("max", "replace")`, `"min"` -> `("min", "min")`, `"window_min"` ->
      `("min", "replace")`, `"keep"` -> `("keep", "keep")`, `("ema", decay)` -> `("mean", ("ema", decay))`, or an
      explicit 2-tuple `(window_reduce, step_update)`.
  - Reuses `validation._path_to_string(path)` (`GetAttrKey`, `DictKey`, `SequenceKey`, `FlattenedIndexKey`) with
    segment-aware `*` / `**` globs (splitting pattern and path on `"."`, raising `ValueError` on empty pattern, empty
    segments like `"a..b"`, or non-`str`/non-callable rule keys; `"**"` matches 0+ segments and other segments match via
    `fnmatch.fnmatchcase`), first-match-wins precedence, `None` preservation, and `with_reference_sharding`. Raises
    `ValueError` at construction time on invalid names/arities/`decay`, raises `ValueError` (path + dtype) if `"mean"`
    or `("ema", decay)` encounters a non-inexact leaf, and fails fast (`ValueError`) in
    `make_accumulating_loss_bundle_update_step` if any rule uses `step_update != "replace"` (calling
    `aggregator.reduce_window(pending, new_state, next_microsteps)` otherwise). Plain user-supplied binary
    `ModelStateAggregator` callables remain supported.

### 6. Public API and Checkpoint Schema Summary

| Surface                                                                     | Change in Spec `01`                                                                                                                                                                                                                                                                          | `SCHEMA_VERSION` / `2.x` Compatibility                                                                                       |
| :-------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| `auxinax.finetune.__all__` (`tests/compat/public_api_v3.json`)              | Add 2 sorted exports: `LeafStateReduction`, `make_leaf_state_aggregator`                                                                                                                                                                                                                     | Additive `3.0.0` surface (`public_api_v2.json` unchanged)                                                                    |
| `OptimizerBundle` (`config.py`)                                             | Add `project_params_fn`, `flora_exclude_mask`, `apply_updates(params, updates, *, key=None, stochastic=None)`, manifest `"has_project_params_fn": bool`                                                                                                                                      | `SCHEMA_VERSION = 1`; absent `"has_project_params_fn"` defaults to `False` in `_compatibility_view`                          |
| `GroupRule` / `CompiledGroup` (`config.py`)                                 | Add `freeze_after_steps`, `freeze_after_fraction` (`GroupRule`); `freeze_after_steps` (`CompiledGroup`, emitted uniformly in `group_table`)                                                                                                                                                  | `SCHEMA_VERSION = 1`; absent `"freeze_after_steps"` normalizes to `None` on legacy `2.x` `group_table` rows                  |
| `SAMConfig` / `ASAMConfig` (`config.py`)                                    | Add `perturb_quant_params: bool = False`                                                                                                                                                                                                                                                     | Defaults to `False` in `from_dict()` when absent                                                                             |
| `RNGStreams` (`config.py`)                                                  | Add required 4th field `quantization: Any` (`fold_in(root, 0x5155414E)`)                                                                                                                                                                                                                     | Strict `match_tree_schema` rejects legacy 3-field `RNGStreams` payloads; `forward`/`sam`/`stochastic_rounding` bit-identical |
| `StatefulStepInfo` / `StatefulSAMStepInfo` (`step.py`)                      | Append `quantization_key` (optional, default `None`)                                                                                                                                                                                                                                         | Defaulted final field                                                                                                        |
| `schedule_free` / `schedule_free_eval_params` (`schedules/schedulefree.py`) | Add optional `averaging_mask`, `project_fn`                                                                                                                                                                                                                                                  | Default-preserving when omitted                                                                                              |
| `transforms.__all__` (`finetune/transforms.py`)                             | Add `FreezeGroupsState`, `freeze_groups` (internal to `finetune.transforms`)                                                                                                                                                                                                                 | Only inserted into `opt_state` when a group sets `freeze_after_steps`                                                        |
| Step builders (`step.py`)                                                   | Add `pass_quantization_key: bool = False` (4 stateful builders), `freeze_model_state_after_steps` (optional `int` on `make_finetune_update_step`, `make_finetune_sam_step`), `state_policy` (optional on `init_finetune_step_state`), `bundle` / `exclude_mask` on `init_accumulation_state` | All existing positional signatures unchanged                                                                                 |

## Alternatives Considered

### Alternative A: Monolithic Spec Combining Core Plumbing (`01`), User-Facing QAT Controls (`02`), and Storage Codecs (`03`)

- **Pros**: Places every quantization and low-precision change across `auxinax.optim`, `auxinax.finetune`, and
  `auxinax.integrations` in one document and avoids cross-spec coordination.
- **Cons**: Couples deterministic CPU-verifiable compiler and step fixes to target-GPU-gated storage codecs (`Companded`
  and `Split`), stalling Meristax QAT and QLoRA integration on unrelated kernel work.
- **Reason for Rejection**: Splitting into three subsystem specs (`01` zero-import core plumbing, `02` all four
  user-facing QAT controls plus `integrations/lignax.py`, `03` storage refactor and GPU-gated codecs) keeps Spec `01`
  independently verifiable on CPU and lets all user-facing QAT controls be qualified together against live Lignax models
  in Spec `02`.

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
  `clip_by_global_norm`—paired with `_unwrap_freeze_groups` in `state_migration.py`—eliminates gradient pollution,
  preserves a single unsplit CUDA graph across all groups, and keeps stage migrations intact.

### Alternative D: Outer `optax.multi_transform` Partitioning Around `schedule_free`

- **Pros**: Reuses `schedule_free` without adding `averaging_mask`.
- **Cons**: Outer `optax.multi_transform` masks sibling `raw_scale` leaves to `optax.MaskedNode` inside the
  Schedule-Free branch (breaking coupled `lignax.clip_latent`), strips `GradientTransformationExtraArgs` (breaking
  `ScheduleFree+` `polyak=True`), breaks `learning_rate_tree` and `_decay_mask_from_labels`, and forces synthetic
  wrapper special-casing across five modules.
- **Reason for Rejection**: Extending single-outer `schedule_free` with `averaging_mask` and `project_fn` keeps live
  `(weight, raw_scale)` pairs unmasked for projection, preserves `polyak=True` and `learning_rate_tree`, allocates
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
  Gaussian-prior distortion (`CEWT`); replaced by four zero-per-parameter-state QAT controls built on Spec `01`'s hooks
  and delivered in companion Spec `02`.

### Alternative H: Importing `lignax` Directly Inside Base `auxinax.optim` and `auxinax.finetune`

- **Pros**: Allows direct `isinstance(node, lignax.FakeQuantized)` and `lignax.roles(params)` checks without duck typing
  or passive `sys.modules` lookups.
- **Cons**: Violates Auxinax's base import firewall (`import auxinax` depends strictly on `jax` and `optax`), pulls
  `ml_dtypes` and `lignax` into non-quantized installs, and blocks `auxinax` installation before `lignax` is on PyPI.
- **Reason for Rejection**: Duck-typed `.weight`-wrapper detection, string role/tag routing, and passive
  `sys.modules.get("lignax")` lookups preserve the base import firewall with one dictionary lookup per optimizer `init`
  when `lignax` is unloaded.

### Alternative I: Deriving Quantization Keys via `fold_in(forward_key, ...)` Instead of a Dedicated `RNGStreams.quantization` Field

- **Pros**: Preserves the 3-field `RNGStreams` checkpoint schema and avoids carrying an extra PRNG key on non-quantized
  runs.
- **Cons**: Couples quantization randomness to the `forward` stream (which serves dropout and data augmentation, and
  diverges from SAM's `sam` stream semantics), prevents independent checkpointing or replay of quantization draws when
  non-quantized forward RNG changes, and breaks cross-library ownership shared with Lignax `resolve(..., key=...)` and
  future Lignax Design 03 NVFP4 custom-VJP rounding.
- **Reason for Rejection**: Because Auxinax `3.0.0` is unreleased, adding `RNGStreams.quantization` (derived via
  `fold_in(root, 0x5155414E)` so existing `forward`/`sam`/`stochastic_rounding` draws stay bit-identical) establishes a
  dedicated, checkpointed stream with uniform SAM Pass 1/Pass 2 replay and only 8 bytes of state overhead.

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
  leave a small residual on $x_t$ clamped by `schedule_free_eval_params(..., project_fn=...)`.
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
  `sys.modules`. All code and `ty` annotations pass across both `test-minimum` (`jax==0.11.1`, `optax==0.2.8`) and
  current CI resolutions.
- **Multi-Device Sharding & Checkpoint Integrity:** `FreezeGroupsState`, `averaging_mask`-partitioned
  `ScheduleFreeState`, `AccumulationState.pending_model_state`, `_LeafStateAggregator`, and `RNGStreams.quantization`
  preserve arbitrary explicit mesh shardings (verified on a 4-device CPU mesh: `with_reference_sharding`, compiled
  `jax.jit(tx.init)` placement, typed PRNG logical shard indexing in `array_storage.py`).
  `OptimizerReport.group_table(verbose=False)` remains strictly JSON-primitive, and `2.x` optimizer-manifest
  compatibility and warm-start detection remain intact.
- **Memory Isolation:** `OptimizerBundle` never retains references to `plan.frozen`. `project_params_fn` operates
  strictly on `Trainable -> Trainable`, `flora_exclude_mask` holds only `bool` / `None` leaves, and elementwise
  `jnp.isfinite` preservation inside `_apply_validated_projection` avoids keeping a duplicate full-model FP32
  `raw_candidate` tree alive during step commits.

______________________________________________________________________

## Additional Resources

- [src/auxinax/EGM.md](../../src/auxinax/EGM.md), [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md),
  [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md), and
  [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) — Package contracts and verification suites.
- [docs/stability.md](../stability.md) and [docs/finetuning/compatibility.md](../finetuning/compatibility.md) — Auxinax
  `3.x` public API surface, checkpoint contract, and supported runtime matrix.
- Upstream Lignax `v0.1.0` core design (`lignax` `docs/designs/01-core-spine.md`) — `FakeQuantized`, `LearnedQuantizer`,
  `StaticQuantizer`, `QArray`, `roles`, `clip_latent`, and `round_to` semantics.
- Reference papers:
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving low-bit quantization through learnable offsets and better initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Nagel et al., *Overcoming Oscillations in Quantization-Aware Training*, ICML 2022
    ([arXiv:2203.11086](https://arxiv.org/abs/2203.11086)).
  - Chen et al., *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models*, ACL 2025
    ([arXiv:2407.11062](https://arxiv.org/abs/2407.11062)).
  - Liu et al., *ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization*, 2025
    ([arXiv:2502.02631](https://arxiv.org/abs/2502.02631)).
  - Jordan et al., *Muon: An optimizer for hidden layers in neural networks*, 2024
    ([kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/)).

## Future Improvements

- **Companion Spec `02` (`02-lignax-integration-and-qat.md`):** Consumes Spec `01`'s `project_params_fn`,
  `"quant.latent"` routing, and `freeze_groups` hooks, and introduces `decoupled_drift_tx` alongside lazy
  `auxinax.integrations.lignax` (`make_trainable_clip_latent`, `partition_for_qat`, `qat_proximal_dampening`,
  `qat_group_rules`, `qat_scale_only_adamw` / `E2E-QP`, cautious QAT wiring, `LignaxQSpecCodec`, and SPMD QAT
  health/`grid_flip_fraction` diagnostics).
- **Companion Spec `03` (`03-low-precision-storage-and-codecs.md`):** Consolidates existing BF16 moment branches behind
  projector-capable `_LeafStorageSpec`, public immutable `StateCodec` / `EncodedStateLeaf`, innermost-axis `Companded`
  8-bit EMA moments, and non-QAT BF16 `Split` (`bf16+int8`) residuals behind target-GPU memory and convergence gates.
- **Lignax Design 03 & Backlog Readiness:** `RNGStreams.quantization` and window-atomic two-stage
  `make_leaf_state_aggregator` support future Lignax `"noise"` QAT rounding, NVFP4 backward stochastic rounding / random
  Hadamard transforms, and delayed FP8 `amax` windows (if delayed scaling clears its `>= 5%` GPU step-time gate) without
  changing the step-builder signatures defined here.

______________________________________________________________________

## Detailed Implementation Plan

### Incremental Implementation Order and Checkpoints

Implement the changes in five dependency-ordered slices so the repository remains buildable, type-checked, and testable
at every checkpoint:

1. **Checkpoint 1 — Base Utilities, Standalone Guards, and `.weight`-Wrapper Discovery (Items 1–4, 21–23):**
   - Files: `src/auxinax/utils.py`,
     `src/auxinax/optim/{dimension_numbers,convolution,adam,muon,normuon,trasmuon,rmnp,aurora,prism,adam8,hyperball,dion,psgd,soap,shampoo,galore,apollo,adafactor,pion,soda,cautious}.py`,
     `tests/compat/test_public_imports.py`,
     `tests/{test_utils,test_convolution,test_dimension_numbers,test_standalone_quant_guards}.py`.
   - Gate:
     `uv run pytest tests/compat/test_public_imports.py tests/test_utils.py tests/test_convolution.py tests/test_dimension_numbers.py tests/test_standalone_quant_guards.py -q && uv run ty check`.
1. **Checkpoint 2 — Independent Transform Primitives (`Schedule-Free`, `freeze_groups`, Flora, Averaging; Items 5,
   11–12, 14, 24):**
   - Files: `src/auxinax/schedules/schedulefree.py`, `src/auxinax/finetune/{transforms,flora,averaging}.py`,
     `tests/test_schedulefree.py`.
   - Gate:
     `uv run pytest tests/test_schedulefree.py tests/finetune/test_flora.py tests/finetune/test_averaging.py -q && uv run ty check`.
1. **Checkpoint 3 — Config (Non-`RNGStreams`), Fingerprinting, Routing, Estimation, Adapters, Compiler, Diagnostics,
   Serialization, and State Migration (Items 6–10, 13, 15, 17–19, 25, 29 \[`test_state_migration.py`\]):**
   - Files:
     `src/auxinax/finetune/{_fingerprint,config,validation,groups,state_estimation,adapter_optim,builders,diagnostics,serialization,state_migration}.py`
     (all Item 7 `config.py` changes except `RNGStreams.quantization`),
     `tests/finetune/{test_quant_routing,test_state_memory_diagnostics,test_state_migration}.py`.
   - Gate:
     `uv run pytest tests/finetune/test_quant_routing.py tests/finetune/test_plan_validation.py tests/finetune/test_state_memory_diagnostics.py tests/finetune/test_serialization.py tests/finetune/test_state_migration.py tests/test_research_profiles.py -q && uv run ty check`.
1. **Checkpoint 4 — Training Steps, `RNGStreams.quantization`, Projected Updates, Window-Atomic `model_state`,
   Serialization Tests, and Public API Snapshot (Items 7 \[`RNGStreams.quantization`\], 16, 20, 26–29
   \[`test_serialization.py`, `test_array_storage.py`, `test_multidevice_cpu.py`\]):**
   - Files: `src/auxinax/finetune/{config,step,__init__}.py` (`config.py`: `RNGStreams.quantization` only),
     `tests/compat/public_api_v3.json`,
     `tests/finetune/{helpers,test_projection_and_eval_views,test_stateful_step,test_stateful_sam_step,test_serialization,test_performance_paths,test_array_storage}.py`,
     `tests/{test_optimizer_performance,test_multidevice_cpu}.py`.
   - Gate:
     `uv run pytest tests/compat/test_public_imports.py tests/finetune/test_projection_and_eval_views.py tests/finetune/test_stateful_step.py tests/finetune/test_stateful_sam_step.py tests/finetune/test_serialization.py tests/finetune/test_sam_step.py tests/finetune/test_master_params_step.py tests/finetune/test_precision_modes.py tests/test_optimizer_performance.py tests/finetune/test_performance_paths.py -q && uv run ty check`
     and
     `XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py -q`.
1. **Checkpoint 5 — Documentation & `EGM.md` Synchronization and Full Release Matrix (Item 30):**
   - Files: `src/auxinax/EGM.md`, `src/auxinax/optim/EGM.md`, `src/auxinax/schedules/EGM.md`,
     `src/auxinax/finetune/EGM.md`, `docs/finetuning/configuration.md`, `docs/finetuning/training_steps.md`,
     `docs/finetuning/precision.md`, `docs/finetuning/sam.md`, `docs/finetuning/state_and_checkpoints.md`,
     `docs/finetuning/compatibility.md`, `docs/stability.md`.
   - Gate: Full Verification Plan below.

### Target Files to Create/Modify

#### 1. [`src/auxinax/utils.py`](../../src/auxinax/utils.py) (Modify)

- **Type / Scope**: Base Utilities (Zero Optional Dependencies)
- **Rationale**: Houses shared active-leaf trainability checks, passive `"quant.frozen"` detection, and validated
  overflow-preserving projection without adding optional imports to `import auxinax`.
- **Proposed Changes**:
  - Add `_check_lignax_frozen_leaves(tree: Any, caller: str) -> None`: looks up `lignax_mod = sys.modules.get("lignax")`
    (returning immediately if absent or lacking `roles`), skips copying `tree` when no `optax.MaskedNode` is present
    (replacing `MaskedNode` with `None` only when needed), flattens `clean_tree` and `lignax_mod.roles(clean_tree)` with
    `is_leaf=lambda x: x is None`, and raises `ValueError` naming `caller`, `jax.tree_util.keystr(path)`, role
    `"quant.frozen"`, and remediation
    (`"Partition frozen leaves (e.g., via lignax.trainable_mask or equinox.partition) before optimizer initialization."`)
    if any active leaf has role `"quant.frozen"`. Active `"quant.scale"` and `"quant.zero_point"` leaves are not blocked
    by this `lignax.roles` check.
  - Add `_require_trainable_tree(tree: Any, caller: str, *, check_lignax: bool = True) -> None` (mirroring
    `_reject_complex_tree` in `utils.py:23`): walks `jax.tree_util.tree_flatten_with_path(tree, is_leaf=_is_aux_leaf)`,
    skips `None` and `optax.MaskedNode`, raises `TypeError` naming `caller`, `keystr(path)`,
    `getattr(leaf, "dtype", type(leaf).__name__)`, and partitioning remediation for any Python `bool`/`int` or array
    leaf satisfying `hasattr(leaf, "dtype") and not jnp.issubdtype(leaf.dtype, jnp.inexact)`, and calls
    `_check_lignax_frozen_leaves(tree, caller)` when `check_lignax` is `True`. Do **not** call this helper inside
    `_zeros_like_tree`.
  - Add `_apply_validated_projection(project_fn: Callable[[Any], Any], candidate: Any, *, caller: str) -> Any`: runs
    `projected = project_fn(candidate)`, validates at trace time that PyTreeDef, active non-aux (`not _is_aux_leaf`)
    leaf positions, shapes, and leaf dtypes match `candidate` (`ValueError` on mismatch), and returns
    `jnp.where(jnp.isfinite(raw_leaf), proj_leaf, raw_leaf)` per active non-aux array leaf (skipping `_is_aux_leaf`,
    i.e., `None` and `optax.MaskedNode`) so saturating projections (e.g., `jnp.clip`) cannot mask `+/-inf` or `NaN`
    overflows.
  - In `apply_updates` and `apply_updates_prefix`, switch `jax.tree.map` (`utils.py:797, 846`) to
    `jax.tree_util.tree_map_with_path` and place the active `(p, u)` non-inexact / non-array `TypeError` guard (checking
    `not _is_aux_leaf(u) and not _is_aux_leaf(p)` before `jnp.asarray(p)` and formatting `caller`,
    `jax.tree_util.keystr(path)`, and `getattr(p, "dtype", type(p).__name__)`) inside the existing shared
    `_apply_update_leaf` helper (`utils.py:742`), leaving frozen `None`/`MaskedNode`-updated integer leaves and
    non-array subtrees in QLoRA prefix updates untouched.

#### 2. [`src/auxinax/optim/dimension_numbers.py`](../../src/auxinax/optim/dimension_numbers.py) (Modify)

- **Type / Scope**: Matrix Dimension Routing & Equinox Discovery
- **Rationale**: Unwraps `.weight`-wrapping PyTree containers for Equinox matrix specs and provides shared recursive
  sibling-exclusion and layer-spec assignment helpers reused across default matrix, convolution, `Hyperball`, and `Dion`
  routing without importing `lignax`.
- **Proposed Changes**:
  - Add `_is_weight_wrapper(node: Any, parent_key: Any) -> bool` implementing the exact Section 3.1 predicate using
    one-level child extraction via `jax.tree_util.tree_flatten_with_path(node, is_leaf=lambda x: x is not node)`
    (checking `len(path) == 1`).
  - Add loop-based `_unwrap_weight_path(weight_obj: Any) -> tuple[Any, tuple[Any, ...]] | None`: loops
    `while _is_weight_wrapper(cur, GetAttrKey("weight"))` to support direct arrays and arbitrarily nested
    `.weight`-wrapping PyTree containers, returning `(cur, tuple(path))` when `not _is_aux_leaf(cur)` and
    `hasattr(cur, "ndim")`, and `None` otherwise (including `FakeQuantized(weight=None)`).
  - Add shared `_assign_layer_weight_spec(layer: Any, make_spec: Callable[[Any], Any]) -> Any`: resolves
    `unwrapped = _unwrap_weight_path(layer.weight)`, computes `None if unwrapped is None else make_spec(unwrapped[0])`
    (so `Conv` layers read `inner.ndim` rather than `layer.weight.ndim`), and maps `target_spec` strictly at
    `target_path` via `jax.tree_util.tree_map_with_path(..., is_leaf=_is_aux_leaf)` while preserving `_is_aux_leaf`
    (`None` and `optax.MaskedNode`) and assigning `None` to all active sibling leaves.
  - Add `_map_default_matrix_leaf(params, leaf_fn, *, excluded_value=None, node_handler=None)`: recursively traverses
    `params` via one-level flattening (`is_leaf=lambda x: x is not node`), preserving `_is_aux_leaf` (`None` and
    `optax.MaskedNode`) verbatim at every position (including `wrapper.weight is None` and `None`/`MaskedNode` sibling
    fields), calling `node_handler(node)` before checking `_is_weight_wrapper(node, parent_key)`, applying `leaf_fn`
    strictly to active array `.weight` children (recursing if `.weight` is itself a container), and emitting
    `excluded_value` strictly on active non-aux leaves inside excluded sibling subtrees while traversing composite
    modules (`eqx.nn.Linear`, `LoRALinear`, `Block`) normally.
  - Update `_get_dimension_numbers(None, params)` to delegate to
    `_map_default_matrix_leaf(params, lambda x: MatrixDimensionNumbers() if x.ndim == 2 else None, excluded_value=None)`.
  - Update `_make_equinox_matrix_spec` to delegate `eqx.nn.Linear` and `conv_types` layers to
    `_assign_layer_weight_spec(layer, ...)` (computing `reduction_axis=tuple(range(1, inner.ndim))` from the unwrapped
    `inner` array).

#### 3. [`src/auxinax/optim/convolution.py`](../../src/auxinax/optim/convolution.py) (Modify)

- **Type / Scope**: Convolution Layout Discovery
- **Rationale**: Lets `equinox_convolution_spec` assign `MatrixDimensionNumbers(1, 0)` to wrapped `eqx.nn.Linear` and
  `ConvLayout` (`mode="fourier"` or `"flatten"`) to wrapped `eqx.nn.{Conv, ConvTranspose}` kernels, and excludes 2D
  sibling quantizer leaves inside custom modules without duplicating PyTree traversal or importing `lignax`.
- **Proposed Changes**:
  - Replace the outer `jax.tree.map(spec, model, ...)` in `equinox_convolution_spec` (`convolution.py:135`) with
    `_map_default_matrix_leaf(model, lambda x: MatrixDimensionNumbers() if x.ndim == 2 else None, excluded_value=None, node_handler=_module_spec)`
    imported from `dimension_numbers.py`, where `_module_spec(node)` returns `None` for non-layer nodes and delegates
    `eqx.nn.{Linear, Conv, ConvTranspose}` to `_assign_layer_weight_spec` (assigning `MatrixDimensionNumbers(1, 0)` for
    `Linear` or `ConvLayout` for `Conv`/`ConvTranspose` when `selected != "delegate"`).

#### 4. [`src/auxinax/optim/adam.py`](../../src/auxinax/optim/adam.py), [`src/auxinax/optim/muon.py`](../../src/auxinax/optim/muon.py), [`src/auxinax/optim/normuon.py`](../../src/auxinax/optim/normuon.py), [`src/auxinax/optim/trasmuon.py`](../../src/auxinax/optim/trasmuon.py), [`src/auxinax/optim/rmnp.py`](../../src/auxinax/optim/rmnp.py), [`src/auxinax/optim/aurora.py`](../../src/auxinax/optim/aurora.py), [`src/auxinax/optim/prism.py`](../../src/auxinax/optim/prism.py), [`src/auxinax/optim/adam8.py`](../../src/auxinax/optim/adam8.py), [`src/auxinax/optim/hyperball.py`](../../src/auxinax/optim/hyperball.py), [`src/auxinax/optim/dion.py`](../../src/auxinax/optim/dion.py), [`src/auxinax/optim/psgd.py`](../../src/auxinax/optim/psgd.py), [`src/auxinax/optim/soap.py`](../../src/auxinax/optim/soap.py), [`src/auxinax/optim/shampoo.py`](../../src/auxinax/optim/shampoo.py), [`src/auxinax/optim/galore.py`](../../src/auxinax/optim/galore.py), [`src/auxinax/optim/apollo.py`](../../src/auxinax/optim/apollo.py), [`src/auxinax/optim/adafactor.py`](../../src/auxinax/optim/adafactor.py), [`src/auxinax/optim/pion.py`](../../src/auxinax/optim/pion.py), [`src/auxinax/optim/soda.py`](../../src/auxinax/optim/soda.py), and [`src/auxinax/optim/cautious.py`](../../src/auxinax/optim/cautious.py) (Modify)

- **Type / Scope**: Standalone Optimizers and Wrappers (`init` Guard & Wrapper-Sibling Exclusion)
- **Rationale**: Adds one line-1 `_require_trainable_tree` call at the `init` boundary of every standalone optimizer and
  wrapper (all stateful standalone optimizers plus stateless `cautious_preconditioner`, leaving `_matrix_runtime.py`
  untouched as a pure allocator) and updates default `Hyperball` and `Dion` partitioners to share
  `_map_default_matrix_leaf`.
- **Proposed Changes**:
  - Call `_require_trainable_tree(params, caller=...)` at line 1 of `init` / `init_fn` (before `resolve_dim_nums` or
    state allocation) in `scale_by_adam` (`adam.py`), `scale_by_muon` (`muon.py`), `scale_by_normuon` (`normuon.py`),
    `scale_by_trasmuon` (`trasmuon.py`), `scale_by_rmnp` (`rmnp.py`), `scale_by_aurora` (`aurora.py`), `scale_by_prism`
    (`prism.py`), `scale_by_adam8`, `apply_hyperball`, `dion`/`dion2`/`dion3`, `scale_by_kron`, `soap`, `shampoo`,
    `galore_adamw`, `apollo_adamw`, `adafactor`, `scale_by_pion`, `soda`, and `cautious_preconditioner`.
  - In `hyperball.py:_default_rank2_hyperball_mask(params)`: delegate to
    `_map_default_matrix_leaf(params, lambda x: bool(x.ndim >= 2), excluded_value=False)`.
  - In `dion.py:labels(p)`: delegate to
    `_map_default_matrix_leaf(p, lambda x: "matrix" if (x.ndim == 2 or (variant != 1 and x.ndim > 2)) else "adam", excluded_value="adam")`.

#### 5. [`src/auxinax/schedules/schedulefree.py`](../../src/auxinax/schedules/schedulefree.py) (Modify)

- **Type / Scope**: Single-Outer Schedule-Free Wrapper and Evaluation Helper
- **Rationale**: Avoids outer `optax.multi_transform` partitioning, keeps coupled `(weight, raw_scale)` pairs unmasked
  for `project_fn`, preserves `ScheduleFree+` (`polyak=True`, `use_adamc=True`) and `learning_rate_tree`, and projects
  `z_next` and evaluated $x_t$ without $1/\beta_1$ drift.
- **Proposed Changes**:
  - Add optional keyword arguments `averaging_mask: Any | Callable[[optax.Params], Any] | None = None` and
    `project_fn: Callable[[Any], Any] | None = None` to `schedule_free`, and
    `project_fn: Callable[[Any], Any] | None = None` to `schedule_free_eval_params`.
  - Call `_require_trainable_tree(params, caller="schedule_free")` at line 1 of `init_fn`, and switch all internal tree
    traversals and `x is None` / `x is not None` leaf guards across `schedulefree.py` (including `schedulefree.py:372`
    and helpers `229-615`) to `_is_aux_leaf` so `optax.MaskedNode` is skipped uniformly without `AttributeError`.
  - On `averaging_mask=False` (non-participating) leaves:
    - Store `None` across all four per-leaf `ScheduleFreeState` trees (`z`, `weight_sum`, `lr_max`, `scheduled_lr`),
      masking `effective_lr_tree` to `None` wherever `_is_aux_leaf(z_leaf)` before storing into
      `ScheduleFreeState.scheduled_lr` (`schedulefree.py:625`) so `init_fn` and `update_fn` share identical PyTreeDef
      under `jax.lax.scan` and `donate_argnums`.
    - Pass `state.z` into `_sum_abs_tree(updates, state.z)` (`schedulefree.py:418`) so `grad_l1_ema` skips
      non-participating leaves alongside `weight_sum` and `ip_term`; skip `polyak_lr` scaling, `adamc_decay_updates`,
      and `_sf_interpolate_y`, passing `base_updates` directly to output.
  - When `project_fn` is provided, build one unmasked candidate tree (`z_next` in `state_dtype` on participating leaves,
    `(params + base_updates).astype(params.dtype)` on non-participating leaves), run
    `_apply_validated_projection(project_fn, candidate_tree, caller="schedule_free")` (from `utils.py`, preserving
    non-finite inputs elementwise), write projected participating leaves to `z_next` before `_sf_interpolate_y`, and
    emit non-participating deltas subtracted in FP32 before casting:
    `(projected_leaf.astype(jnp.float32) - params.astype(jnp.float32)).astype(jnp.result_type(base_updates, jnp.float32))`.
  - In `schedule_free_eval_params`: validate `isinstance(state, ScheduleFreeState)` (or
    `hasattr(state, "b1") and hasattr(state, "z") and state.b1 is not None`), reconstruct $x_t$ on `zi is not None`
    leaves, cast leaves to `yi.dtype`, apply `_apply_validated_projection` when `project_fn is not None`, and restore
    `zi is None` leaves to `yi` verbatim afterward.

#### 6. [`src/auxinax/finetune/_fingerprint.py`](../../src/auxinax/finetune/_fingerprint.py) (Modify)

- **Type / Scope**: Plan Fingerprinting
- **Rationale**: Prevents `plan_fingerprint` from raising `TypeError` on third-party PyTree static metadata carrying
  `enum.Enum` fields.
- **Proposed Changes**:
  - Add an `isinstance(value, enum.Enum)` branch in `encode_static` returning
    `["enum", _type_name(type(value)), encode(value.value)]` (using the existing inner closure `encode` to preserve the
    `depth > 64` cycle guard).

#### 7. [`src/auxinax/finetune/config.py`](../../src/auxinax/finetune/config.py) (Modify)

- **Type / Scope**: Fine-Tuning Configuration, State, Report, and Bundle Schemas
- **Rationale**: Defines freeze-horizon fields, `SAMConfig.perturb_quant_params`, 4-field `RNGStreams`,
  `OptimizerBundle.project_params_fn` / `flora_exclude_mask` / `apply_updates`, and manifest metadata while preserving
  `SCHEMA_VERSION = 1` and `2.x` optimizer-manifest and warm-start compatibility.
- **Proposed Changes**:
  - Add `freeze_after_steps: int | None = None` (`Integral`, rejecting `bool`, `>= 0`) and
    `freeze_after_fraction: float | None = None` (`Real`, rejecting `bool`, finite in `[0.0, 1.0]`, mutually exclusive
    with `freeze_after_steps`) to `GroupRule`, validated in `GroupRule.__post_init__`.
  - Add `freeze_after_steps: int | None = None` to `CompiledGroup`.
  - Add `perturb_quant_params: bool = False` to `SAMConfig` and `ASAMConfig` (serialized in `to_dict()` / `from_dict()`
    with default `False` when absent).
  - Add required 4th field `quantization: Any` to `RNGStreams` (landed in Checkpoint 4 alongside `step.py` so Checkpoint
    3 stays buildable and type-checked).
  - Add `project_params_fn: Callable[[Any], Any] | None = None` and `flora_exclude_mask: Any | None = None` to
    `OptimizerBundle` (neither retains `plan.frozen`; record
    `"has_project_params_fn": self.project_params_fn is not None` in `bundle.manifest()`).
  - Add `OptimizerBundle.apply_updates(self, params, updates, *, key=None, stochastic: bool | None = None) -> Any`
    resolving `stochastic` from `self.precision_config.parameter_rounding == "stochastic"` when `None`, calling
    `auxinax.apply_updates`, and applying `_apply_validated_projection` when `self.project_params_fn is not None` and
    `"schedule_free" not in self.eval_views` (never calling `jax.lax.axis_index`). Keep
    `eval_params(..., view="optimizer")` returning `params` verbatim.
  - Include `"freeze_after_steps": group.freeze_after_steps` uniformly in every row of
    `OptimizerReport.group_table(verbose=False)` and `(verbose=True)`.

#### 8. [`src/auxinax/finetune/validation.py`](../../src/auxinax/finetune/validation.py) (Modify)

- **Type / Scope**: Fine-Tuning Plan Validation
- **Rationale**: Reports path and dtype on non-inexact trainable leaves, rejects active `"quant.frozen"` leaves at
  plan-validation time, and prevents plans from merging quantizer scales and latent weights under one group label.
- **Proposed Changes**:
  - Update the non-inexact leaf `ValueError` in `validate_plan` to include `_path_to_string(path)` and
    `getattr(leaf, "dtype", type(leaf).__name__)`, and call
    `_check_lignax_frozen_leaves(plan.trainable, caller="validate_plan")` from `auxinax.utils`.
  - In `validate_plan`, after `_normalize_group`, reject any `PlanGroup` matching both `QUANT_PARAM_TERMS` and
    `QUANT_LATENT_TERMS` (`ValueError`).

#### 9. [`src/auxinax/finetune/groups.py`](../../src/auxinax/finetune/groups.py) (Modify)

- **Type / Scope**: Parameter-Group Rule Compilation
- **Rationale**: Implements specificity-gated quantizer-parameter defaults (`optimizer="adamw"`,
  `weight_decay_value=0.0`), `"quant.latent"` term recognition, and per-group freeze-horizon resolution.
- **Proposed Changes**:
  - Define `QUANT_PARAM_TERMS`, `QUANT_LATENT_TERMS`, case-insensitive `_group_matches_terms`, and
    `_is_quantizer_specific_rule` (lowercasing `rule.tags`/`rule.roles` while comparing `rule.label == group.label`
    case-sensitively, keeping `matches_rule` case-sensitive).
  - Extend `compile_groups(groups, optimizer, rules=(), *, total_updates: int | None = None)`:
    - Default `QUANT_PARAM_TERMS` groups to `optimizer="adamw"` and `weight_decay_value=0.0`, excluding broad rules from
      `optimizer`/`weight_decay` resolution (recording a broad rule in `matched_rule_names` on a quantizer group only if
      `rule.lr_multiplier != 1.0 or rule.freeze_after_steps is not None or rule.freeze_after_fraction is not None`)
      while applying quantizer-specific rules with priority conflict checks and preserving
      `group.weight_decay is False`.
    - Resolve highest-priority `freeze_after_steps` / `freeze_after_fraction` into `CompiledGroup.freeze_after_steps`.
      Raise `ValueError` when a *matched* rule specifies `freeze_after_fraction` with `total_updates is None`, or when
      same-priority rules conflict after fraction resolution (`int(round(fraction * total_updates))`).
  - Keep `preview_groups(groups: tuple[CompiledGroup, ...])` signature unchanged and include
    `"freeze_after_steps": group.freeze_after_steps` in each output dict.

#### 10. [`src/auxinax/finetune/state_estimation.py`](../../src/auxinax/finetune/state_estimation.py) (Modify)

- **Type / Scope**: Static Optimizer-State Estimation
- **Rationale**: Defines the exact forced-FP32 quantizer predicate without regressing `adamw8` `fallback_dtype` on
  existing `keep_fp32_tags` (`bias`/`norm`/`embed`).
- **Proposed Changes**:
  - Add `group_forces_fp32_moments(group: CompiledGroup) -> bool` returning `True` strictly when
    `_group_matches_terms(group, QUANT_PARAM_TERMS)` is `True`.
  - Update `quantize_group_state(group, quantization)` to return `False` when `group_forces_fp32_moments(group)` returns
    `True` (alongside existing `keep_fp32_tags`), and update `estimate_adamw8_moment_leaves` to use `jnp.float32` only
    when `group_forces_fp32_moments(group)` returns `True` (preserving `quantization.fallback_dtype` on existing
    `keep_fp32_tags`).

#### 11. [`src/auxinax/finetune/transforms.py`](../../src/auxinax/finetune/transforms.py) (Modify)

- **Type / Scope**: Fine-Tuning Gradient Transform Wrappers
- **Rationale**: Provides single-layer, pure-`jnp.where` outer `freeze_groups` with pre-pipeline gradient zeroing and
  recursive state preservation across all compiled optimizer topologies.
- **Proposed Changes**:
  - Add label-aware `_zero_frozen_groups(tree, labels, active_by_label)` (preserving `None` leaves and labels without a
    freeze horizon, zeroing frozen leaves via `jnp.where(active, leaf, zeros_like_preserving_sharding(leaf))`) and
    import `_last_finite` from `update_status.py`.
  - Add `FreezeGroupsState(NamedTuple)` (`freeze_count: jax.Array`, `inner_state: optax.OptState`) and
    `freeze_groups(inner, *, labels, group_freeze_steps, step_counter="optimizer") -> optax.GradientTransformationExtraArgs`:
    - Zeroes frozen-group incoming gradients via `_zero_frozen_groups` before `inner.update(...)` (isolating
      frozen-group gradients from `clip_by_global_norm` and `bundle.update`-layer `always_skip_nonfinite`).
    - Zeroes frozen-group output deltas via `_zero_frozen_groups` and recursively preserves frozen state subtrees
      through `AlwaysSkipNonFiniteState.inner_state` and `_chain_with_clipping` tuples into
      `MultiTransformState.inner_states[label]`, `ScheduleFreeState` (`z`, `weight_sum`, `lr_max`, `scheduled_lr`, plus
      recursive `base_state`, detecting participating Schedule-Free leaves from `old_sf.z` via
      `not _is_aux_leaf(z_leaf)` and preserving all of `ScheduleFreeState` when every participating Schedule-Free group
      freezes), and `AdapterState` (`mu[i]`/`nu[i]` aligned with flattened `labels`, plus `count` when all groups
      freeze) via `jnp.where` + `_preserved_state_leaf`.
    - Increments `freeze_count` by `_last_finite(next_inner)` when `step_counter == "optimizer"` and by `1` when
      `step_counter == "attempt"`.
  - Export `FreezeGroupsState` and `freeze_groups` in `transforms.__all__`.

#### 12. [`src/auxinax/finetune/flora.py`](../../src/auxinax/finetune/flora.py) (Modify)

- **Type / Scope**: Flora Low-Rank Gradient Accumulation
- **Rationale**: Prevents Flora from sketching 2D blockwise `"quant.scale"` tensors, supports `None` frozen leaves
  consistently, and forwards `**extra_args` for `ScheduleFree+`.
- **Proposed Changes**:
  - Add optional `exclude_mask: Any | None = None` to `init_buffer`, `_map_project`, `accumulate`, `reconstruct`, and
    `flora_multisteps`; leaves where `exclude_mask` is `True` bypass `_eligible` sketching and allocate dense FP32
    accumulators (`jnp.result_type(p, jnp.float32)`).
  - Update all existing PyTree traversals in `flora.py` (`init_buffer`, `_map_project`, `accumulate`, `next_window`,
    `flora_multisteps`) to pass `is_leaf=lambda x: x is None` with explicit `None` pass-through guards.
  - Upgrade `flora_multisteps` to return `optax.GradientTransformationExtraArgs`
    (`inner = optax.with_extra_args_support(inner)`, forwarding `**extra_args` into `inner.update` and
    `jax.eval_shape`).

#### 13. [`src/auxinax/finetune/adapter_optim.py`](../../src/auxinax/finetune/adapter_optim.py) (Modify)

- **Type / Scope**: Paired Adapter Optimizers (`LoRA-FA`, `LoRA-Pro`)
- **Rationale**: Keeps `adapter_transform`'s existing signature, FP32 moments, non-paired AdamW, and
  `group.effective_lr` path intact while rejecting invalid mixed-group or mismatched-freeze adapter pairs at compile
  time.
- **Proposed Changes**:
  - Add compile-time checks inside `adapter_transform` raising `ValueError` if any non-`None` paired adapter factor
    (`labels[ib]` for `LoRA-FA`, where factor `a` is frozen with `labels[ia] is None`; both `labels[ia]` and
    `labels[ib]` for `LoRA-Pro`) belongs to a group with `group.optimizer == "adamw"`, or if the two factors `(ia, ib)`
    of a `LoRA-Pro` pair have different `freeze_after_steps` values.

#### 14. [`src/auxinax/finetune/averaging.py`](../../src/auxinax/finetune/averaging.py) (Modify)

- **Type / Scope**: `EMA` and `SWA` Parameter Averaging
- **Rationale**: Accumulates projected iterates into `EMA`/`SWA` for both `source_view is None` and
  `source_view == "optimizer"` without double-projecting `Schedule-Free`, corrupting `source_view="schedule_free_eval"`,
  or tracing redundant projections on disabled averages.
- **Proposed Changes**:
  - Add optional `project_params_fn: Callable[[Any], Any] | None = None` to `_build_averaging`, `wrap_with_averaging`
    (leaving `init_fn` unprojected), and `make_averaging_eval_fn`.
  - In `wrap_with_averaging`'s `update_fn`:
    - Detect active Schedule-Free via
      `schedule_free_active = any(isinstance(node, ScheduleFreeState) for node in _wrapped_states(inner_state))`
      (reusing `_wrapped_states` from `update_status.py`).
    - Compute
      `projected_next_params = _apply_validated_projection(project_params_fn, next_params, caller="wrap_with_averaging")`
      at most once iff `project_params_fn is not None and not schedule_free_active` and at least one enabled average
      uses `source_view in {None, "optimizer"}`.
    - Call `_averaging_source_params` only for enabled averages (`ema.enabled` / `swa.enabled`), passing
      `projected_next_params` instead of `next_params` when `source_view in {None, "optimizer"}` and
      `projected_next_params` was computed.
  - In `make_averaging_eval_fn`, apply `_apply_validated_projection` to resolved `"ema"` and `"swa"` views.

#### 15. [`src/auxinax/finetune/builders.py`](../../src/auxinax/finetune/builders.py) (Modify)

- **Type / Scope**: Fine-Tuning Optimizer Compiler
- **Rationale**: Wires forced-FP32 scale moments, mixed `"adamw"` routing, outer `freeze_groups`, single-outer
  `schedule_free`, Flora exclusion, `project_params_fn`, unified `_state_policies`, and shared traced state estimation
  across all 18 optimizer families while deleting dead GaLore/APOLLO estimators.
- **Proposed Changes**:
  - Update `_advance_schedule_clocks` so encountering `FreezeGroupsState` increments `node.freeze_count` **and**
    recurses into `node.inner_state`.
  - Add optional `project_params_fn: Callable[[Any], Any] | None = None` to `compile_optimizer` (forwarded via
    `**kwargs` in `optimizer_from_plan`), storing `project_params_fn` and boolean/`None` `flora_exclude_mask` on
    `OptimizerBundle`. Pass `total_updates=schedule.total_updates` into `compile_groups`.
  - Update all five builder families:
    - `_build_grouped_transform` (`adamw`, `adamw8`): force `mu_dtype=jnp.float32` (for `adamw`) or `quantize=False` +
      `fallback_dtype=jnp.float32` (for `adamw8`) when `group_forces_fp32_moments(group)` returns `True`; disable
      `_can_use_factorized_adamw` when any group forces FP32 over non-FP32 `precision.moment_dtype`, sets
      `freeze_after_steps`, or overrides `optimizer`.
    - `_build_grouped_hybrid_transform` (`muon_adam`, `normuon_adam`, `aurora_adam`, `prism_adam`, `kron_adam`): accept
      `group.optimizer == "adamw"` using pre-overwrite `adam_b1`, `adam_b2`, `adam_eps`,
      `nesterov=optimizer.nesterov if family_kwargs.get("adam_nesterov") is None else family_kwargs["adam_nesterov"]`,
      `use_magma=False`, and forced FP32 moments; keep legacy `kron_adam` `method_config` compatible (recording
      `"adam_b1"` only when mixed `"adamw"` groups exist).
    - `_build_research_transform` (`dion`, `dion2`, `dion3`, `soap`, `shampoo`, `adafactor`, `lora_fa`, `lora_pro`):
      accept `group.optimizer == "adamw"` alongside `optimizer.name` (`builders.py:309`), constructing plain FP32
      `adamw(...)` directly (skipping `partition_convolutions` when `convolution_spec is not None`) for non-adapter
      families.
    - `_build_projected_transform` (`galore_adamw`, `apollo_adamw`): pass forced FP32 moments on `"adamw"` groups.
    - `_build_grouped_schedule_free_transform` (`schedule_free_adam`): permit
      `group.optimizer in ("schedule_free_adam", "adamw")` (`builders.py:1756`), capture `adam_b1` before
      `_resolve_method` zeroes `b1` (defaulting `0.0 -> 0.9`), pass `b1=adam_b1` on `"adamw"` groups vs
      `b1=optimizer.b1` on `"schedule_free_adam"` groups, pass
      `mu_dtype=jnp.float32 if group_forces_fp32_moments(group) else precision.moment_dtype` on every group, restrict
      `inner_weight_decay=0.0` (under `use_adamc_enabled`), `_single_adamc_weight_decay`, and `_decay_mask_from_labels`
      to `group.optimizer == "schedule_free_adam"`, build boolean `averaging_mask`, and pass `averaging_mask` +
      `project_fn=project_params_fn` into single-outer `schedule_free`.
  - In `_with_guard_and_accumulation`: wrap `(always_skip_nonfinite [+ _consume_rejected_attempts])` in
    `freeze_groups(...)` when any group sets `freeze_after_steps`, and pass `exclude_mask=flora_exclude_mask` to
    `flora_multisteps`. Forward `project_params_fn` into `_build_averaging` and `_schedule_free_eval_params`.
  - Update `estimate_optimizer_state` (`builders.py:1605`) for per-group `group_forces_fp32_moments(group)`. Remove the
    early `base_tx.init` trace (`builders.py:722-728`) and delete dead `_estimate_galore_state_bytes` and
    `_estimate_apollo_state_bytes`. Extract shared
    `_uses_traced_state_estimate(*, optimizer: OptimizerConfig, groups: tuple[CompiledGroup, ...], precision: PrecisionConfig, accumulation: AccumulationConfig, has_convolution_spec: bool) -> bool`
    (called with `has_convolution_spec=convolution_spec is not None`; covering `_TRACED_STATE_FAMILIES`, `kron_adam`,
    Flora, `has_convolution_spec`, mixed optimizers, forced-FP32 over non-FP32 `precision.moment_dtype`, and
    `freeze_after_steps`) and trace final wrapped `tx.init` once with `tree_state_nbytes` (`adam8.py`).
  - Unify all four inline `state_policies` dicts (`builders.py:675-682, 701-704, 729, 804-807`) into
    `_state_policies(groups, precision, state_quantization, *, optimizer, method=None, projected_labels=frozenset(), has_convolution_spec=False)`:
    emit `"adamw_fp32_moments"` whenever `group_forces_fp32_moments(group) and group.optimizer == "adamw"` overrides a
    non-FP32 `precision.moment_dtype`, `state_quantization.enabled`, or non-`"adamw"` `optimizer.name`; preserve exact
    per-family policies on all other groups (using `group.optimizer` rather than hardcoded `optimizer.name` on
    `_RESEARCH_FAMILIES`).

#### 16. [`src/auxinax/finetune/step.py`](../../src/auxinax/finetune/step.py) (Modify)

- **Type / Scope**: Training Steps, PRNG Streams, Projected Updates, and Window-Atomic Model-State Aggregation
- **Rationale**: Implements `RNGStreams.quantization`, routes all 14 parameter-updating step builders through
  `OptimizerBundle.apply_updates`, threads `flora_exclude_mask` on `LossBundle` steps, adds two-stage
  `make_leaf_state_aggregator` + `freeze_model_state_after_steps` reusing `FineTuneStepState.accumulation`, and protects
  quantizer parameters in SAM.
- **Proposed Changes**:
  - **`RNGStreams.quantization`:** Derive `quantization = jax.random.fold_in(root, 0x5155414E)` (ASCII `"QUAN"`) in
    `init_rng_streams(seed)` without altering `forward`/`sam`/`stochastic_rounding`. Append
    `quantization_key: Any | None = None` to `StatefulStepInfo` and `StatefulSAMStepInfo`. Add
    `pass_quantization_key: bool = False` to `make_stateful_loss_scaled_master_update_step`,
    `make_finetune_update_step`, `make_stateful_sam_step`, and `make_finetune_sam_step` (no `inspect.signature`
    reflection; raise `ValueError` if `rng is None` and `TypeError` if `"quantization_key"` is in `**kwargs`), replay
    identically across SAM Pass 1 and Pass 2, and advance `rng.quantization` on finite committed microbatches in
    `_commit_rng`.
  - **Unified projected updates across all 14 parameter-updating builders:**
    - `_apply_parameter_updates` retains `partition_axes` key folding and delegates to `optimizer.apply_updates(...)`.
    - 6 `_commit_update` guarded builders (`make_loss_scaled_master_update_step`,
      `make_plan_loss_scaled_master_update_step`, `make_stateful_loss_scaled_master_update_step`,
      `make_finetune_update_step`, `make_stateful_sam_step`, `make_finetune_sam_step`): rely on
      `_apply_validated_projection`'s elementwise `isfinite` preservation plus existing
      `_tree_all_finite((candidate_visible, candidate_master))`.
    - `make_accumulating_loss_bundle_update_step`: call `optimizer.apply_updates(weights, updates, stochastic=False)`
      inside `apply_finite`, compute `cand_finite = _agree_across_axes(_tree_all_finite(candidate), optimizer)`, roll
      back `(weights, state)` via `_select_tree`, propagate `cand_finite` out of `apply_finite` and inner `_run_if` so
      `attempt_update = jnp.logical_and(finite, cand_finite)` folds cleanly into `update_applied`, `info.all_finite`,
      and `"attempt"` schedule clocks even when `nonfinite="none"`, and include `bundle.new_model_state` in
      `step.py:890` finiteness.
    - 7 unguarded direct builders (`_direct_update_step` -> `make_update_step`/`make_plan_update_step`, inline
      `make_master_update_step:336` -> `make_master_update_step`/`make_plan_master_update_step`,
      `_direct_loss_bundle_step` -> `make_loss_bundle_update_step`/`make_plan_loss_bundle_update_step`, and inline
      `make_sam_step:1098`): call `optimizer.apply_updates(..., stochastic=False)` without finiteness rollback.
  - **Window-atomic `model_state` & two-stage `make_leaf_state_aggregator`:**
    - Define `WindowStateReduction = Literal["mean", "max", "min", "latest", "keep"]`,
      `StepStateReduction = Literal["replace", "max", "min", "keep"] | tuple[Literal["ema"], float]`, and
      `LeafStateReduction = Literal["latest", "mean", "max", "window_max", "min", "window_min", "keep"] | tuple[Literal["ema"], float] | tuple[WindowStateReduction, StepStateReduction]`.
    - Add internal frozen `_LeafStateAggregator` (implementing `__call__(old, new)`,
      `reduce_window(pending, proposed, window_count)`, `commit_step(old_state, window_value)`) and
      `make_leaf_state_aggregator(default="latest", *, rules=())` accepting `Mapping | Sequence`, reusing
      `validation._path_to_string(path)` with segment-aware `*` / `**` globs (`"."`-split, `ValueError` on empty
      pattern, empty segments like `"a..b"`, or invalid key types; `"**"` matches 0+ segments, other segments use
      `fnmatch.fnmatchcase`), FP32 EMA
      `(decay_f32 * old_leaf.astype(jnp.float32) + (1.0 - decay_f32) * window_value.astype(jnp.float32)).astype(old_leaf.dtype)`,
      validating reduction names/arities/`decay` (`ValueError`), rejecting non-inexact leaves under `"mean"`/
      `("ema", decay)` (`ValueError` with path + dtype), and preserving `with_reference_sharding`.
    - In `_check_state_policy` (`step.py:2356`), raise `ValueError` when `model_state_aggregator is not None` and
      `state_policy != "optimizer_step_aggregate"`. Fail fast (`ValueError`) in
      `make_stateful_loss_scaled_master_update_step` on `accumulation.steps > 1` + `"optimizer_step_aggregate"`, and in
      `make_accumulating_loss_bundle_update_step` if `_LeafStateAggregator` configures any `step_update != "replace"`
      (otherwise invoking `aggregator.reduce_window(pending, new_state, next_microsteps)`).
    - Add optional
      `state_policy: Literal["frozen", "microbatch_sequential", "optimizer_step_aggregate", "external"] | None = None`
      to `init_finetune_step_state` (templating buffer-shared `pending_model_state = model_state`,
      `pending_model_state_valid = jnp.asarray(False)` in `_window_accumulation_state` when
      `accumulation.steps > 1 and model_state is not None and state_policy in (None, "optimizer_step_aggregate")`, and
      leaving `pending_model_state = None` when `state_policy` is explicitly `"frozen"`/`"microbatch_sequential"`/
      `"external"`). Raise `ValueError` in `make_finetune_update_step` if `pending_model_state is None` under
      `accumulation.steps > 1` + `"optimizer_step_aggregate"` with non-`None` `model_state`.
    - Add `freeze_model_state_after_steps: int | None = None` (`Integral`, rejecting `bool`, `>= 0`) to
      `make_finetune_update_step` and `make_finetune_sam_step` (applying to `"optimizer_step_aggregate"` and
      `"microbatch_sequential"`).
    - Add internal `manage_model_state: bool = True` to both `_make_stateful_master_step` and `_make_sam_core`; both
      `make_finetune_update_step` and `make_finetune_sam_step` pass `manage_model_state=False` and share one internal
      model-state / `freeze_model_state_after_steps` commit helper alongside `_advance_step_state` (preserving
      `_make_sam_core`'s pure `*args, **kwargs` forwarding to `loss_fn` and checking Pass-1 `proposed_model_state`
      finiteness only).
    - Separate `grad_committed = jnp.logical_and(grads_finite, commit.accepted)` from combined `info.all_finite`, gating
      `_commit_rng` and `_advance_step_state` / `_advance_step_counters(committed=grad_committed)` on `grad_committed`
      (keeping `counters.loss_scale_growth_step` in lockstep with `loss_scale_state.growth_tracker`). Check
      `proposed_finite` only under `"microbatch_sequential"` / `"optimizer_step_aggregate"`, tracking
      `window_model_state_finite = jnp.logical_and(step_state.accumulation.all_finite, proposed_finite)` so a poisoned
      window rolls back `pending_model_state` and reports
      `info.all_finite = jnp.logical_and(grad_committed, window_model_state_finite)` through window completion without
      synthesizing `NaN` gradients or halving dynamic loss scale.
    - When `accumulation.steps == 1` (`pending_model_state is None`), bypass `reduce_window` and call
      `aggregator.commit_step(model_state, proposed)` directly. When `accumulation.steps > 1`: for
      `_LeafStateAggregator`, compute `window_count = step_state.accumulation.microsteps_in_window + 1` (`1..k`, never
      the reset `status.microsteps_in_window`), seed microbatch 1 (`pending_model_state_valid == False`) with `proposed`
      (preserving `model_state` on `"keep"` leaves), call `reduce_window(pending_model_state, proposed, window_count)`
      on microbatches `2..k`, and call `commit_step(model_state, next_pending)` on boundary commit; for plain binary
      `ModelStateAggregator(old, new)`, seed via
      `base = _select_tree(pending_model_state_valid, pending_model_state, model_state); next_pending = agg(base, proposed)`
      and replace `model_state = next_pending` on boundary commit.
  - **Flora exclusion & SAM protection:**
    - Add optional `bundle: OptimizerBundle | None = None` and `exclude_mask: Any | None = None` to
      `init_accumulation_state` (raising `ValueError` if both are passed; forwarding `bundle.flora_exclude_mask` or
      `exclude_mask` to `flora.init_buffer`), and thread `optimizer.flora_exclude_mask` into all three Flora sites in
      `make_accumulating_loss_bundle_update_step`: `_accumulate_loss_bundle_state` -> `flora.accumulate`
      (`step.py:1586`), `flora.reconstruct` (`step.py:923`), and
      `init_accumulation_state(trainable, accumulation, bundle=optimizer)` (`step.py:956`).
    - Update `_perturb_label` to exclude `QUANT_PARAM_TERMS` groups whenever `not config.perturb_quant_params`.
  - Export `LeafStateReduction` and `make_leaf_state_aggregator` in `step.__all__`.

#### 17. [`src/auxinax/finetune/diagnostics.py`](../../src/auxinax/finetune/diagnostics.py) (Modify)

- **Type / Scope**: Optimizer-State Memory Diagnostics
- **Rationale**: Keeps `estimate_optimizer_state_memory` and `optimizer_state_memory_summary` synchronized with
  `bundle.report.estimated_state_bytes` and `FreezeGroupsState.freeze_count`.
- **Proposed Changes**:
  - Replace the local `traced` check in `estimate_optimizer_state_memory` with `_uses_traced_state_estimate` imported
    from `builders.py`, called with
    `optimizer=bundle.optimizer_config, groups=bundle.report.groups, precision=bundle.precision_config, accumulation=bundle.accumulation_config, has_convolution_spec="convolution_routes" in bundle.method_config`.
  - When `bundle.optimizer_config.name == "kron_adam"` and caller passes an explicit conflicting `preconditioner_dtype`
    (`preconditioner_dtype is not None and jnp.dtype(preconditioner_dtype) != jnp.dtype(bundle.precision_config.preconditioner_dtype)`),
    use analytic `_estimate_kron_leaves` for plain unmixed/unfrozen/non-Flora/no-convolution `kron_adam` and raise
    `ValueError` otherwise.
  - Add `"attr:freeze_count"` to `_is_counter_path` (`diagnostics.py:748`) so `FreezeGroupsState.freeze_count`
    categorizes as `"counter"` rather than `"other"`, and honor `group_forces_fp32_moments` inside analytic
    `_estimate_moment_leaves` (`diagnostics.py:536`) for parity with `builders.py:estimate_optimizer_state`.

#### 18. [`src/auxinax/finetune/serialization.py`](../../src/auxinax/finetune/serialization.py) (Modify)

- **Type / Scope**: Optimizer-State Manifests and Restore Validation
- **Rationale**: Preserves `2.x` optimizer-manifest compatibility while validating `"has_project_params_fn"`,
  `"freeze_after_steps"`, and mixed-`"adamw"` `kron_adam` manifests without mutating caller manifests in place.
- **Proposed Changes**:
  - Normalize saved `group_table` by constructing copies
    (`[{**row, "freeze_after_steps": row.get("freeze_after_steps", None)} if isinstance(row, Mapping) else row for row in group_table]`
    when `isinstance(group_table, Sequence) and not isinstance(group_table, (str, bytes))`) instead of mutating live
    `checkpoint.manifest` dicts in place before comparing against `bundle.report.group_table()`.
  - Handle `"has_project_params_fn"` via an optional compatibility defaults mapping
    (`_OPTIONAL_COMPATIBILITY_DEFAULTS = {"has_project_params_fn": False}`) outside `_COMPATIBILITY_FIELDS`'s
    required-key loop in `_compatibility_view` (defaulting `False` when absent on legacy `2.x` manifests rather than
    raising missing-field errors), and compare `"has_project_params_fn"` in `_validate_manifest_compatibility`.
  - In `_compatibility_view` for `method.get("method") == "kron"`, preserve
    `view["optimizer_config"]["b1"] = method["adam_b1"]` when `"adam_b1"` is present while keeping the legacy
    `b1 -> beta` mapping when absent.

#### 19. [`src/auxinax/finetune/state_migration.py`](../../src/auxinax/finetune/state_migration.py) (Modify)

- **Type / Scope**: Staged Optimizer-State Transfer and Reconfiguration
- **Rationale**: Keeps `reconfigure_optimizer` and `transfer_optimizer_state` preserving moments, clocks,
  `ScheduleFreeState` per-leaf trees, and `EMA`/`SWA` buffers across stage transitions that add, remove, or modify
  `freeze_after_steps` or `averaging_mask`.
- **Proposed Changes**:
  - Add recursive `_strip_freeze_groups_tree(tree)` (unwrapping any nested `FreezeGroupsState` node anywhere in `tree`,
    including inside `AveragingState`, `MultiStepsState`, and `_FloraSteps`) for `same_layout` comparison, plus
    canonical path indexing that drops only the `"attr:inner_state"` hop immediately under a `FreezeGroupsState` node
    when matching `new` non-owned leaves (`AlwaysSkipNonFiniteState`, `ScheduleFreeState` scalars, `AdapterState.count`,
    `GlobalNormClipState.count`) against `old`.
  - Extend `_CounterOwner` with `"freeze_schedule"`, mapping `"attr:freeze_count"` -> `"freeze_schedule"` in 1-arg
    `_counter_owner(tokens)` (preserving `test_state_migration.py:119`), setting
    `_preserve_counter("freeze_schedule", policy)` to `policy == "continue_global_step"`, and emitting
    `"freeze_schedule"` in `_clock_behavior` only when `"freeze_schedule" in outcomes` (preserving the 4-key
    `report.clock_behavior` contract on existing non-freeze migrations and avoiding collision with
    `StateTransferReport.counter_policy["schedule"]`).
  - Add deterministic `_extract_global_step_counter(old_state, step_counter=new_bundle.schedule_config.step_counter)` to
    seed newly added `FreezeGroupsState.freeze_count` under `"continue_global_step"` when `old_state` had no
    `FreezeGroupsState`: collects schedule clocks (`ScaleByScheduleState.count`, `_FactorizedAdamWState.count`) when
    `step_counter == "attempt"`, or optimizer step counters (`ScaleByAdamState.count`, `MuonState.count`,
    `ScheduleFreeState.step_count`, `AdapterState.count`, `_FactorizedAdamWState.count`, falling back to
    `ScaleByScheduleState.count` if none exist) when `step_counter == "optimizer"`; seeds `freeze_count` iff all
    collected clocks share one unique `int` value, otherwise initializes fresh to `0` (`"reset"`).
  - Support bidirectional `_FactorizedAdamWState <-> MultiTransformState` clock transfer alongside canonical
    `MultiTransformState <-> MultiTransformState` `"attr:inner_states"` lookup:
    - `_FactorizedAdamWState -> MultiTransformState`: when `old` has no `"attr:inner_states"`, map `new`'s
      `ScaleByScheduleState.count` to `old`'s `_FactorizedAdamWState.count` and `new`'s `ScaleByAdamState.count` to
      `old`'s `_FactorizedAdamWState.inner_state.count`.
    - `MultiTransformState -> _FactorizedAdamWState`: when `group is None` on `new`'s
      `_FactorizedAdamWState.{count, inner_state.count}` and `old` uses `MultiTransformState`, verify all source groups
      in `old` share one identical `ScaleByScheduleState.count` (for `count`) or `ScaleByAdamState.count` (for
      `inner_state.count`), migrating it if consistent and adding affected groups to `restart_groups` if
      `ScaleByAdamState.count` disagrees.
  - Register `"attr:z"`, `"attr:weight_sum"`, `"attr:lr_max"`, and `"attr:scheduled_lr"` in `_PARAM_FIELDS` so
    `ScheduleFreeState` per-leaf trees transfer across non-`same_layout` migrations.

#### 20. [`src/auxinax/finetune/__init__.py`](../../src/auxinax/finetune/__init__.py) and [`tests/compat/public_api_v3.json`](../../tests/compat/public_api_v3.json) (Modify)

- **Type / Scope**: Public Fine-Tuning Namespace and API Snapshot
- **Rationale**: Exposes the two new public fine-tuning symbols and updates the `3.x` public API baseline checked by
  `tests/compat/test_public_imports.py`.
- **Proposed Changes**:
  - Re-export `LeafStateReduction` and `make_leaf_state_aggregator` in `src/auxinax/finetune/__init__.py` (`__all__`).
  - Add those 2 sorted entries under `"auxinax.finetune"` in `tests/compat/public_api_v3.json` (leaving
    `tests/compat/public_api_v2.json` untouched).

#### 21. [`tests/compat/test_public_imports.py`](../../tests/compat/test_public_imports.py) (Modify)

- **Type / Scope**: Base Import Firewall Regression Test
- **Rationale**: Enforces that `import auxinax` never loads `lignax` eagerly even when installed in the environment.
- **Proposed Changes**:
  - Add `"lignax"` to the `optional` module set checked by `test_base_import_leaves_optional_modules_unloaded`.

#### 22. [`tests/test_convolution.py`](../../tests/test_convolution.py) and [`tests/test_dimension_numbers.py`](../../tests/test_dimension_numbers.py) (Modify)

- **Type / Scope**: Wrapped Equinox Layer Discovery and Sibling Exclusion Unit Tests
- **Rationale**: Verifies `_is_weight_wrapper`, `_unwrap_weight_path`, `_assign_layer_weight_spec`,
  `_map_default_matrix_leaf`, `equinox_convolution_spec`, `get_equinox_prism_spec`, `get_equinox_aurora_spec`,
  `_default_rank2_hyperball_mask`, and `dion` default routing without importing `lignax`.
- **Proposed Changes**:
  - Add parametrized tests for wrapped `eqx.nn.{Linear, Conv1d, Conv2d, ConvTranspose2d}`, custom modules holding
    wrappers under `.weight` and non-`.weight` fields (`.w1`), scale-only `weight=None` wrappers with 2D `raw_scale`
    siblings (verifying `dion` `optax.partition` and `hyperball` preserve `None` / `MaskedNode` without structure
    mismatch), and composite callable modules (`LoRALinear`, `Block` with nested `eqx.nn.Linear`), asserting exact spec
    assignment on weights, exclusion of wrapper siblings across `_get_dimension_numbers`, `apply_hyperball`, and `dion`,
    and normal selection of composite-module sibling weights.

#### 23. [`tests/test_utils.py`](../../tests/test_utils.py) and `tests/test_standalone_quant_guards.py` (Modify / Create)

- **Type / Scope**: Standalone `_require_trainable_tree` and `_apply_validated_projection` Unit Tests
- **Rationale**: Verifies fail-fast rejection across every standalone optimizer/wrapper `init` boundary (all stateful
  standalone optimizers plus stateless `cautious_preconditioner`), QLoRA `apply_updates_prefix` safety, passive
  `"quant.frozen"` detection, and fused elementwise `isfinite` preservation in `_apply_validated_projection`.
- **Proposed Changes**:
  - In `tests/test_utils.py`: test `apply_updates` (rejecting active `int8`/`uint8`/`int32`/`bool_` with path and
    dtype), `apply_updates_prefix` (frozen `None`-updated integer leaves and non-array subtrees pass while updated
    integer leaves fail), and `_apply_validated_projection` (structure/shape/dtype `ValueError`, `optax.MaskedNode`
    pass-through, and `jnp.clip` preserving `+/-inf`).
  - Create `tests/test_standalone_quant_guards.py`: parametrize across every standalone optimizer/wrapper `init`
    boundary (`adamw`, `adamw8`, `adafactor`, `muon`, `normuon`, `trasmuon`, `pion`, `prism`, `aurora`, `rmnp`, `kron`,
    `dion`, `dion2`, `dion3`, `soap`, `shampoo`, `galore_adamw`, `apollo_adamw`, `apply_hyperball`, `soda_adam`,
    `cautious_preconditioner`, `schedule_free`) for non-inexact rejection; inject a synthetic `"lignax"` stub via
    `monkeypatch.setitem(sys.modules, ...)` to verify active `"quant.frozen"` rejection (including inside
    `optax.multi_transform` with `MaskedNode`), confirm `"quant.scale"` / `"quant.zero_point"` overrides are not blocked
    by `lignax.roles`, and confirm `"lignax" not in sys.modules` when unimported.

#### 24. [`tests/test_schedulefree.py`](../../tests/test_schedulefree.py) (Modify)

- **Type / Scope**: Single-Outer Schedule-Free `averaging_mask` and Coupled Projection Tests
- **Rationale**: Verifies non-participating leaves (`z`/`weight_sum`/`lr_max`/`scheduled_lr` as `None`), PyTreeDef
  invariance under `jax.lax.scan`, unmasked coupled projection, `ScheduleFree+` (`polyak=True`, `use_adamc=True`), and
  `schedule_free_eval_params`.
- **Proposed Changes**:
  - Add tests verifying `averaging_mask=False` leaves store `None` across per-leaf `ScheduleFreeState` fields across
    both `init_fn` and `update_fn` (inside `jax.lax.scan`), exclude non-participating gradients from `_sum_abs_tree` /
    `grad_l1_ema`, bypass `polyak_lr` / `adamc_decay_updates`, pass `base_updates` directly through, handle
    `optax.MaskedNode`, preserve `learning_rate_tree`, keep coupled `(weight, raw_scale)` live inside `project_fn` with
    zero $1/\beta_1$ extrapolation drift and preserved `+/-inf` overflows, and return $x_t$ on participating leaves and
    current $y_t$ on non-participating leaves (including single-leaf `z is None` trees) in `schedule_free_eval_params`.

#### 25. `tests/finetune/test_quant_routing.py` and [`tests/finetune/test_state_memory_diagnostics.py`](../../tests/finetune/test_state_memory_diagnostics.py) (Create / Modify)

- **Type / Scope**: Fine-Tuning QAT Routing, `freeze_groups`, Flora, and State-Memory Diagnostics Tests
- **Rationale**: Verifies CUJ 1 across all 18 optimizer families and keeps `test_state_memory_diagnostics.py` aligned
  with traced plain `kron_adam` estimation.
- **Proposed Changes**:
  - In `tests/finetune/test_quant_routing.py`:
    - Test specificity-gated `compile_groups` precedence (broad `role="backbone"` rule ignored for scale
      `optimizer`/`weight_decay`; broad-rule `matched_rule_names` predicate; explicit `tag="quant.scale"` / exact
      case-sensitive `label` honored; `group.weight_decay=False` preserved; mixed `quant.scale` + `quant.latent` and
      active `"quant.frozen"` rejected by `validate_plan`; `bool` rejected for `freeze_after_steps`/
      `freeze_after_fraction`; fraction conflict detection after resolution; `preview_groups` unchanged signature with
      `"freeze_after_steps"`).
    - Test non-QAT BF16 embeddings remain BF16, `_can_use_factorized_adamw` stays enabled without quantizer groups, and
      `adamw8` `keep_fp32_tags` preserves `fallback_dtype=jnp.bfloat16` on `bias`/`norm`/`embed` while forcing FP32 on
      `"quant.scale"`.
    - Parametrize across all 18 optimizer families with 2D `(out, 1)` and `(out, in // 32)` `"quant.scale"` /
      `"quant.zero_point"` groups (pairing BF16 `moment_dtype` with BF16-capable builders and FP32 with FP32-only
      research builders, plus `adamw8`), asserting:
      - routed `"adamw"`, zero weight decay, FP32 moments, and `adam_b1` / `adam_nesterov` resolution;
      - accurate `group_table()` `optimizer`, `state_policy` (`"adamw_fp32_moments"` across all 18 families), and
        `freeze_after_steps` values;
      - `bundle.report.estimated_state_bytes == estimate_optimizer_state_memory(...).total_bytes == tree_state_nbytes(bundle.init(...))`
        on traced bundles and `FreezeGroupsState.freeze_count` categorized as `"counter"`.
    - Test outer `freeze_groups` (`freeze_after_steps=0` with no dtype promotion, `freeze_after_fraction`,
      `step_counter="optimizer"` vs `"attempt"` clock synchronization with inner `ScaleByScheduleState`, frozen-group
      gradients excluded from `clip_by_global_norm`, `bundle.update`-layer `NaN` isolation, `ScheduleFreeState` per-leaf
      - `base_state` freeze, `AdapterState` paired + non-paired freeze and compile-time `LoRA-FA`/`LoRA-Pro`
        validation).
    - Test Flora exclusion on `flora_multisteps` (including `ScheduleFree+` `**extra_args` and `None` frozen leaves) and
      `enum.Enum` static metadata in `plan_fingerprint`.
  - In `tests/finetune/test_state_memory_diagnostics.py`:
    - Update `test_state_memory_estimate_predicts_kron_preconditioner_factors_before_init` (`L155-L156`) to assert
      `estimate.warnings == ()` and `estimate.total_bytes == measured.total_bytes`, and update
      `test_state_estimates_match_state_that_is_not_two_moments_per_parameter` (`L169`) to
      `(axft.hybrid_kron_adam_from_plan, True)`.
    - Keep `test_state_memory_estimate_honors_kron_preconditioner_dtype` exercising the analytic `preconditioner_dtype`
      override branch, and add a `ValueError` test for conflicting `preconditioner_dtype` on mixed/frozen/Flora
      `kron_adam`.

#### 26. `tests/finetune/test_projection_and_eval_views.py` (Create)

- **Type / Scope**: `OptimizerBundle.apply_updates`, Projection, `LossBundle` Flora, and Evaluation View Tests
- **Rationale**: Verifies CUJ 2 across custom loops, all 14 parameter-updating step builders, `EMA`, `SWA`,
  `Schedule-Free`, master params, `LossBundle` Flora exclusion, and overflow preservation.
- **Proposed Changes**:
  - Test `bundle.apply_updates` in custom JAX loops (including default `stochastic=None` honoring
    `precision_config.parameter_rounding`) and across all 14 parameter-updating step builders, verifying projection
    enforcement on all 14 builders, trace-time structure/shape/dtype `ValueError`, and pre-projection `+/-inf` rollback
    across all 7 guarded builders (6 `_commit_update` + `make_accumulating_loss_bundle_update_step`, including
    `cand_finite` rollback under `gradient_policy.nonfinite="none"`).
  - Test `make_accumulating_loss_bundle_update_step` Flora exclusion across `init_accumulation_state(bundle=...)`,
    `accumulate`, `reconstruct`, and window resets.
  - Test `bundle.project_params_fn` with `EMA`, `SWA` (including `source_view is None`, `source_view="optimizer"`,
    `source_view="schedule_free_eval"`, and `EMA`/`SWA` wrapping `Schedule-Free` with no double-projection),
    `Schedule-Free`, and `bind_evaluation_view`: assert `bundle.eval_params` returns feasible parameters without
    `plan.frozen`, `view="optimizer"` returns `params` verbatim, and `OptimizerBundle` retains zero references to
    `plan.frozen`.
  - Test master-param projection order (FP32 projection *before* BF16 cast-back) and non-finite rejection rollback.

#### 27. [`tests/test_optimizer_performance.py`](../../tests/test_optimizer_performance.py) and [`tests/finetune/test_performance_paths.py`](../../tests/finetune/test_performance_paths.py) (Modify)

- **Type / Scope**: CUDA-Graph and Traced Jaxpr Regression Tests
- **Rationale**: Verifies zero top-level `jax.lax.cond` primitives and zero `while_loop` graph splits on
  `accumulation.steps == 1` projected steps and frozen groups.
- **Proposed Changes**:
  - Extend `_conds_outside_loops` assertions to cover `freeze_groups`, single-outer `averaging_mask` Schedule-Free,
    `bundle.project_params_fn` / `bundle.apply_updates`, and two-stage `_LeafStateAggregator` +
    `freeze_model_state_after_steps`, and assert zero `while` primitives in traced jaxpr for `accumulation.steps == 1`
    projected steps and `freeze_groups`.

#### 28. [`tests/finetune/helpers.py`](../../tests/finetune/helpers.py), [`tests/finetune/test_stateful_step.py`](../../tests/finetune/test_stateful_step.py), and [`tests/finetune/test_stateful_sam_step.py`](../../tests/finetune/test_stateful_sam_step.py) (Modify)

- **Type / Scope**: Stateful Step, SAM, PRNG, and Window-Atomic `model_state` Tests
- **Rationale**: Extends shared RNG assertions to `"quantization"` and verifies CUJ 3, CUJ 4, and SAM quantizer
  protection.
- **Proposed Changes**:
  - In `tests/finetune/helpers.py`: add `"quantization"` to `assert_rng_equal`.
  - In `tests/finetune/test_stateful_step.py`:
    - Test `RNGStreams.quantization` (bit-identical `forward`/`sam`/`stochastic_rounding` draws vs 3-stream reference,
      native `TypeError` on unsupported `loss_fn` signature, `jax.checkpoint`-wrapped `loss_fn` compatibility,
      `rng is None` `ValueError`, duplicate `quantization_key` kwarg `TypeError`, and `rng.quantization` advancement on
      finite committed microbatches).
    - Test window-atomic `model_state` rollback on overflowing microbatch 4 of 4 (injecting `NaN` loss/gradient and
      observer-only `NaN` `proposed_model_state` on microbatch 2 or 4 inside `jax.lax.scan` and `donate_argnums`),
      verifying dynamic loss scale is not halved and `counters.loss_scale_growth_step` stays in lockstep with
      `loss_scale_state.growth_tracker` on observer-only `NaN`, a poisoned window reports `info.all_finite == False` at
      boundary, and `state_policy="frozen"` ignores `proposed_model_state`.
    - Test `init_finetune_step_state` default `state_policy=None` vs explicit `state_policy="frozen"` opt-out, plain
      binary `ModelStateAggregator` window seeding and replace-at-commit without double-counting, two-stage
      `make_leaf_state_aggregator` (dict and sequence `rules`, `steps == 1` bypass, unbiased intra-window `"mean"`,
      `"window_max"`, single per-window `("ema", decay)`, `FlattenedIndexKey`, segment-aware `**`/`fnmatchcase` globs,
      non-inexact `ValueError`, `LossBundle` `step_update != "replace"` `ValueError`), `freeze_model_state_after_steps`,
      and fail-fast `ValueError` for `state_policy="frozen"` + aggregator and unpacked
      `make_stateful_loss_scaled_master_update_step` under `accumulation.steps > 1` + `optimizer_step_aggregate`.
  - In `tests/finetune/test_stateful_sam_step.py`:
    - Test `RNGStreams.quantization` identical replay across SAM Pass 1 and Pass 2, `freeze_model_state_after_steps`
      with `manage_model_state=False` (preserving `**kwargs` forwarding to `loss_fn`), Pass-1 `proposed_model_state`
      finiteness handling, and `SAMConfig.perturb_quant_params=False` vs `True`.

#### 29. [`tests/finetune/test_serialization.py`](../../tests/finetune/test_serialization.py), [`tests/finetune/test_state_migration.py`](../../tests/finetune/test_state_migration.py), [`tests/finetune/test_array_storage.py`](../../tests/finetune/test_array_storage.py), and [`tests/test_multidevice_cpu.py`](../../tests/test_multidevice_cpu.py) (Modify)

- **Type / Scope**: Checkpoint, State Migration, and 4-Device Sharding Tests
- **Rationale**: Verifies strict checkpoint restore, `2.x` manifest normalization, multi-device sharding preservation,
  and coordinate-dependent staged state transfer across all new state types.
- **Proposed Changes**:
  - In `test_serialization.py` (Checkpoint 4): verify pickle checkpoint round-trip for 4-field `RNGStreams`,
    `FreezeGroupsState`, single-outer `averaging_mask` Schedule-Free, `SAMConfig.perturb_quant_params`,
    `"has_project_params_fn"` mismatch rejection, and mixed-`"adamw"` `kron_adam` (confirming legacy `2.x` warm-start,
    legacy `group_table` without `"freeze_after_steps"` without mutating `checkpoint.manifest`, and legacy `kron_adam`
    restore pass, and a 3-field `RNGStreams` payload is rejected).
  - In `test_state_migration.py` (Checkpoint 3): test `reconfigure_optimizer` and `transfer_optimizer_state`
    adding/removing `freeze_after_steps` (including inside `AveragingState` / `MultiSteps`, bidirectional
    `_FactorizedAdamWState <-> MultiTransformState`, conditional `"freeze_schedule"` in `report.clock_behavior`,
    `"continue_global_step"` seeding vs `"continue_optimizer_step_with_new_schedule"` reset of
    `FreezeGroupsState.freeze_count`, and preserved `mu`/`nu` moments, `EMA`/`SWA` buffers, and
    `AlwaysSkipNonFiniteState` counters) and single-outer `averaging_mask` Schedule-Free (including non-`same_layout`
    transfer of `ScheduleFreeState.z`) with at least two same-shaped parameters receiving distinct gradients on the next
    step after transfer.
  - In `test_array_storage.py` and `test_multidevice_cpu.py` (Checkpoint 4): run 4-device CPU mesh sharding tests for
    `RNGStreams.quantization` and `FineTuneStepState` array checkpoint save/load (verifying bit-identical next-step
    draws and updates, plus invariant `pending_model_state` template), `jax.jit(bundle.init)` explicit-mesh placement of
    `FreezeGroupsState` / Schedule-Free scale groups, and `_LeafStateAggregator` sharding preservation.

#### 30. [`src/auxinax/EGM.md`](../../src/auxinax/EGM.md), [`src/auxinax/optim/EGM.md`](../../src/auxinax/optim/EGM.md), [`src/auxinax/schedules/EGM.md`](../../src/auxinax/schedules/EGM.md), [`src/auxinax/finetune/EGM.md`](../../src/auxinax/finetune/EGM.md), `docs/finetuning/` (6 pages below), and [`docs/stability.md`](../stability.md) (Modify)

- **Type / Scope**: Package Maps and User Documentation
- **Rationale**: Keeps tracked package contracts and executable docs synchronized with public APIs per repository
  policy.
- **Proposed Changes**:
  - Update [`src/auxinax/EGM.md`](../../src/auxinax/EGM.md),
    [`src/auxinax/optim/EGM.md`](../../src/auxinax/optim/EGM.md),
    [`src/auxinax/schedules/EGM.md`](../../src/auxinax/schedules/EGM.md), and
    [`src/auxinax/finetune/EGM.md`](../../src/auxinax/finetune/EGM.md) in their existing style after checks pass.
  - Update [`docs/finetuning/configuration.md`](../finetuning/configuration.md),
    [`docs/finetuning/training_steps.md`](../finetuning/training_steps.md),
    [`docs/finetuning/precision.md`](../finetuning/precision.md), [`docs/finetuning/sam.md`](../finetuning/sam.md),
    [`docs/finetuning/state_and_checkpoints.md`](../finetuning/state_and_checkpoints.md),
    [`docs/finetuning/compatibility.md`](../finetuning/compatibility.md), and [`docs/stability.md`](../stability.md) to
    reflect `RNGStreams.quantization`, two-stage `make_leaf_state_aggregator`, `freeze_model_state_after_steps`,
    `init_finetune_step_state(..., state_policy=...)`, `OptimizerBundle.project_params_fn` / `apply_updates`,
    `freeze_after_steps` / `freeze_after_fraction`, `SAMConfig.perturb_quant_params`, and quantizer-group routing rules.

### Verification Plan

- **Minimal Base-Dependency Install Check (No Optional Extras):**
  - `uv run --no-project --isolated --with-editable . python -c "import auxinax"`
- **Base Import Firewall (Fresh Process With Extras Including `lignax` Installed):**
  - `uv run pytest tests/compat/test_public_imports.py -q` (verifying `public_api_v3.json` exact match and unloaded
    optional modules in the dev venv).
  - In a separate venv with editable `lignax` installed
    (`uv pip install --python <venv>/bin/python -e . -e ../lignax --group dev`), run
    `<venv>/bin/pytest tests/compat/test_public_imports.py -q` to verify `"lignax"`, `"equinox"`, `"meristax"`,
    `"auxinax.finetune"`, and `"auxinax.integrations"` remain absent from `sys.modules` after `import auxinax`.
- **Focused Unit & Compiler Regression Suites:**
  - `uv run pytest tests/test_utils.py tests/test_standalone_quant_guards.py tests/test_convolution.py tests/test_dimension_numbers.py tests/test_schedulefree.py -q`
  - `uv run pytest tests/finetune/test_quant_routing.py tests/finetune/test_projection_and_eval_views.py tests/finetune/test_stateful_step.py tests/finetune/test_stateful_sam_step.py tests/finetune/test_sam_step.py tests/finetune/test_master_params_step.py tests/finetune/test_precision_modes.py tests/finetune/test_serialization.py tests/finetune/test_state_migration.py -q`
- **CUDA-Graph & XLA Traced Control-Flow Guard:**
  - `uv run pytest tests/test_optimizer_performance.py tests/finetune/test_performance_paths.py -q` (asserting zero
    top-level `jax.lax.cond` primitives and zero `while` splits on `accumulation.steps == 1` projected steps and
    `freeze_groups`).
- **4-Device CPU Mesh Sharding & Array Checkpoint Suite:**
  - `XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py tests/finetune/test_sharding_preservation.py -q`
- **Full Test Suite:**
  - `uv run pytest`
- **Static Analysis, Formatting, and Executable Docs:**
  - `uv run ruff check . && uv run ruff format --check . && uv run ty check`
  - `uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests`
  - `uv run pytest tests/test_docs_snippets.py -q`
- **Minimum Supported Dependency Matrix (`test-minimum` Parity):**
  - Verify in an isolated venv pinned to `jax==0.11.1` and `optax==0.2.8` (`uv run ty check --python <venv>/bin/python`
    and
    `XLA_FLAGS=--xla_force_host_platform_device_count=4 <venv>/bin/pytest tests/compat tests/finetune/test_quant_routing.py tests/finetune/test_projection_and_eval_views.py tests/finetune/test_array_storage.py -q`).

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
