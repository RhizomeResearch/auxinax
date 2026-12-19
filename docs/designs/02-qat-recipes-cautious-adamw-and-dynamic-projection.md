# QAT Recipes, Cautious AdamW, and Dynamic Feasibility Projection

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-13

______________________________________________________________________

## Overview

Auxinax Spec `01` ([01-quantization-routing-and-steps.md](01-quantization-routing-and-steps.md)) shipped the
zero-optional-dependency foundation for quantized fine-tuning: automatic `"quant.scale"` and `"quant.zero_point"`
routing to zero-decay FP32 AdamW, outer `freeze_groups`, wrapped-weight discovery, standalone trainability guards,
`OptimizerBundle.project_params_fn`, `RNGStreams.quantization`, and window-atomic `make_leaf_state_aggregator`.

This specification (`02-qat-recipes-cautious-adamw-and-dynamic-projection.md`, referred to as Spec `02`) defines the
user-facing Quantization-Aware Training (QAT), QLoRA, and EfficientQAT end-to-end quantization-parameter (`E2E-QP`)
layer on top of Spec `01`. It replaces the earlier placeholder title `02-lignax-integration-and-qat.md` because
`auxinax.integrations.lignax` and `LignaxQSpecCodec` are deferred to Spec `03`. Published wheel metadata and
`import auxinax` stay dependent on `jax` and `optax` only, while all quantization arithmetic lives in `lignax`.

Spec `02` serves two audiences:

- **Tier 1 (Engineers using Meristax with `auxinax.finetune`):** Paper-based QAT and `E2E-QP` presets, declarative
  `GroupRule.forbidden` compile-time guards, Cautious AdamW (`C-AdamW`) preserving single-tree factorized AdamW state,
  dynamic `frozen`-threaded feasibility projection without XLA constant embedding, checkpoint support for 0-child
  registered PyTrees, and quantized-backbone closure warnings on plan-closing step helpers.
- **Tier 2 (Researchers using pure JAX or Equinox with Lignax and `auxinax.optim` / `auxinax.schedules`):** Standalone
  workflows pairing `lignax` primitives directly with `auxinax.adamw`, masked `cautious_preconditioner`,
  `optax.multi_transform`, and `auxinax.apply_updates`, qualified through executable documentation tests without
  duplicating `lignax` inside Auxinax.

### Cross-Library Ownership and Glossary

| Term / Symbol                                                                                                                                 | Owner                | Role                                                                                                                                                                                                                                          |
| :-------------------------------------------------------------------------------------------------------------------------------------------- | :------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `QArray`                                                                                                                                      | `lignax`             | Frozen quantized tensor (`values`, `scale`, optional `zero_point`/`global_scale`). Every child carries role `"quant.frozen"`.                                                                                                                 |
| `FakeQuantized`                                                                                                                               | `lignax`             | QAT weight wrapper holding trainable `weight` (role `"latent_weight"`, Meristax tag `"quant.latent"`) and a quantizer node.                                                                                                                   |
| `LearnedQuantizer`                                                                                                                            | `lignax`             | Trainable LSQ/LSQ+ quantizer (`base_scale` frozen, `raw_scale` role `"quant.scale"`, optional `raw_zero_point` role `"quant.zero_point"`).                                                                                                    |
| `StaticQuantizer` / `DynamicQuantizer`                                                                                                        | `lignax`             | Frozen calibrated quantizer / stateless dynamic quantizer (0 array children, holding a `QSpec` with callable `estimator`).                                                                                                                    |
| `clip_latent` / `quantizer_health` / `quantized_codes` / `grid_flip_fraction` / `partition` / `combine` / `decay_mask(..., decay_latent=...)` | `lignax` (`>=0.3.0`) | Pure-JAX quantization arithmetic: partitioned latent/scale clamping, SPMD-safe health metrics, pre-/post-step quantization-bin flip fraction, trainable partitioning, and latent-decay masking.                                               |
| `FineTunePlan` / `quant_scales_trainable_spec`                                                                                                | `meristax`           | Partitioned `(trainable, frozen)` fine-tuning plan emitting `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, and `"quant.frozen"`.                                                                                                    |
| `prepare_fixed_codes` / `_FixedCodes`                                                                                                         | `meristax`           | Wraps `QArray` with trainable FP32 `scale` and optional straight-through-rounded `zero_point` for EfficientQAT `E2E-QP`.                                                                                                                      |
| `ParetoQ` / `LSQ` / `LSQ+` / `E2E-QP`                                                                                                         | Literature           | Zero latent weight decay (`arXiv:2502.02631`); learned step size (`arXiv:1902.08153`, `arXiv:2004.09576`); fixed-code scale-only tuning (`arXiv:2407.11062`).                                                                                 |
| `Cautious` (`C-AdamW`, `C-SOAP`)                                                                                                              | Literature           | Pre-decay sign-agreement masking with `size / max(accepted, 1)` rescaling (`arXiv:2411.16085`); `cautious_preconditioner`'s masking rule (reused by `C-AdamW` and `C-SOAP`) is verified against HeavyBall in `tests/reference/cautious.json`. |

## The Problem

The following five failure modes describe the original QAT, QLoRA and `E2E-QP` design before the safeguards in this
specification. The [implementation contracts](#implementation-contracts) describe the current behavior.

1. **Unary `project_params_fn` closures embed gigabytes of frozen blockwise scales as XLA constants and fail under
   `shard_map`:** In partitioned QAT plans, `LearnedQuantizer.base_scale` and
   `StaticQuantizer.{scale, zero_point, global_scale}` live in `plan.frozen`. Spec `01`'s
   `OptimizerBundle.project_params_fn` accepts only a unary `(Trainable) -> Trainable` function, forcing callers to
   capture concrete frozen scale arrays inside a Python closure. While per-channel scales on a 7B model cost ~4 MB,
   full-model blockwise FP32 QAT scales (`Block(32)` / `Block(16)`, 4 B/scale) cost **875 MB–1.75 GB** on 7B (~219 MB
   for 1-byte E8M0 microscaling on 7B `Block(32)`) and **8.75–17.5 GB** on 70B. Closing over those arrays embeds them as
   compile-time XLA constants in every JIT-compiled step (even though `make_finetune_update_step` and
   `make_finetune_sam_step` already pass `plan.frozen` dynamically as the third positional argument, index 2), fails
   under `shard_map` due to global-vs-local shard shape mismatches, pins `OptimizerBundle` to the capture device/mesh,
   and leaves stale scales after checkpoint restore or `reconfigure_optimizer`.

1. **Missing zero-optional-dependency QAT / `E2E-QP` recipes, single-term rule matching, and missing compile-time
   `E2E-QP` latent-weight guards:**

   - `auxinax.finetune.recipes` ships no presets for ParetoQ zero latent decay, LSQ/LSQ+ scale learning-rate scaling,
     cooldown scale freezing, or EfficientQAT `E2E-QP`.
   - `GroupRule` matches only a single exact `tag` or `role`, whereas Meristax tags latent weights `"quant.latent"`
     (with structural roles like `"attention.qkv"`) and standalone plans use `"latent_weight"` or `role="quant.scale"`
     with empty `tags`. Emitting separate named rules for aliases or optional `"quant.zero_point"` groups triggers
     unnecessary `unmatched_rule_warnings` on symmetric QAT and risks squaring `lr_multiplier`.
   - `OptimizerConfig.eps` defaults to `1e-6`. Lignax's `learned(grad_scale="lsq")` divides scale gradients by
     $\sqrt{N \cdot Q_P}$, where $N$ counts values sharing one scale. For a signed INT4 grid with $Q_P = 7$ on a
     `(4096, 4096)` weight, the divisor is about 10,837 per tensor, 169 per output channel or 15 per block of 32. With
     one scale per tensor, a gradient of `1e-2` becomes about `9.2e-7`. In this example the default epsilon roughly
     halves the first Adam step. The QAT recipes use `eps=1e-8`.
   - For `E2E-QP`, `GroupRule(..., required=True)` verifies that a `"quant.scale"` group exists, but `GroupRule` has no
     dual `forbidden=True` guard to reject an accidentally trainable `"quant.latent"` / `"latent_weight"` group (+56 GB
     of FP32 AdamW moments on 7B) during `compile_optimizer`.

1. **Cautious AdamW integration.** Adding cautious masking to every AdamW direction creates four risks.

   - **Quantizer-scale distortion under factorized AdamW.** The factorized path runs one `scale_by_adam` across groups
     with different moment storage. Applying cautious masking to `"quant.scale"` and `"quant.zero_point"` leaves turns
     1-element per-tensor scales into an all-or-nothing `0/1` step-drop gate on sign disagreement and couples
     independent per-channel/blockwise scales through a shared per-tensor `size / max(accepted, 1)` amplification
     factor.
   - **Strict manifest mismatch detection:** Adding `caution` to `OptimizerConfig.to_dict()` requires strict
     compatibility validation so checkpoints saved with `caution=True` vs. `False` cannot be silently mixed on restore.
   - **Wrapper signature and `axis_name` mismatches.** Check wrapper signature parity in
     `tests/compat/test_optimizer_signatures.py`. Forward `axis_name` only for Magma. Cautious masking uses
     `partition_axis_names` to count accepted coordinates across parameter shards.
   - **Unsupported optimizer families:** Wiring `caution` into matrix-orthogonalized or low-rank families breaks
     orthogonality/error-feedback invariants, and wiring `partition_axis_names` into GSPMD-only `soap` raises
     `NameError: unbound axis name` under `auto_axes`.

1. **Silent XLA constant embedding when plan-closing step helpers receive quantized `plan.frozen`:** Plan-closing step
   builders that wrap `_plan_loss` (including `make_plan_update_step` and its wrapper `make_meristax_update_step`) close
   over `plan.frozen`, silently embedding frozen `QArray`, `StaticQuantizer`, `LearnedQuantizer`, and `_FixedCodes`
   payloads into compiled HLO constants. Dtype-only integer detection produces false positives on dense float
   `FourierFTLinear` (`int32` frequency indices) and misses FP8/FP4 `QArray` payloads and FP32 `base_scale` buffers.

1. **Array checkpoint crash on 0-child registered PyTrees such as `lignax.DynamicQuantizer`:** `describe_tree` in
   `finetune/_checkpoint_tree.py` detects registered PyTree dataclasses with `definition.num_nodes > 1` instead of
   `definition.node_data() is not None`. Because `lignax.DynamicQuantizer` is a registered PyTree dataclass with zero
   dynamic children (`num_nodes == 1`), `describe_tree` falls into the plain-dataclass branch, walks `QSpec.estimator`
   (`builtins.function`), and crashes `save_array_state_checkpoint` with `TypeError`.

## Goals

- **Zero base-import and wheel-dependency regression:** `import auxinax` and published wheel metadata
  (`[project.dependencies]` and `[project.optional-dependencies]`) remain dependent on `jax` and `optax` only.
  Fresh-process import tests with `[dependency-groups].dev` (`lignax>=0.3.0,<0.4.0`) installed must verify that
  `"lignax"`, `"equinox"`, `"meristax"`, `"auxinax.finetune"`, and `"auxinax.integrations"` stay absent from
  `sys.modules` after `import auxinax`.
- **Zero-constant, fail-closed dynamic `frozen` projection:** Preserve unary `(Trainable) -> Trainable` projection while
  adding opt-in `(Trainable, Frozen) -> Trainable` projection (`project_params_takes_frozen=True`, unifying
  `schedule_free` and `schedule_free_eval_params` to `project_params_fn` / `project_params_takes_frozen`) across
  composite steps, `EMA`/`SWA`, `Schedule-Free`, and evaluation views—with zero closed-over frozen scale arrays,
  preserved 3-arg `EvalFn` compatibility when `project_params_takes_frozen=False`, fail-fast error on omitted `frozen`,
  and build-time rejection on the 12 non-composite step builders.
- **Paper-based zero-optional-dependency QAT and `E2E-QP` presets:** Ship multi-term and forbidden group rules
  (`GroupRule.terms_any` with all-quantizer specificity protection, `GroupRule.forbidden`) plus `qat_group_rules`,
  `qat_adamw` (`eps=1e-8`), `qat_scale_only_adamw` (`eps=1e-8`, requiring `"quant.scale"` and forbidding trainable
  latent weights at compile time), and optional `eps: float = 1e-6` on `lora_adamw` in `auxinax.finetune`.
- **Checkpoint-safe `C-AdamW`.** Support `caution` and `partition_axis_names` on `auxinax.adamw` and `auxinax.adamw8`.
  Allow `OptimizerConfig.caution` for these two optimizers. Exempt quantizer parameters with a per-leaf mask so QAT can
  use the factorized state. Maintain strict `SCHEMA_VERSION = 1` checkpoint validation and wrapper signature parity.
- **Quantized-plan warnings, 0-child PyTree checkpointing, and synchronized docs/specs:** Emit a zero-import
  `lignax`-container `UserWarning` on all plan-closing step builders when `plan.frozen` holds quantized arrays, support
  0-child registered PyTrees (`lignax.DynamicQuantizer`, `eqx.nn.Identity`, static-only `eqx.Module` leaves) in array
  checkpoints via unified `"registered_pytree"` encoding, reconcile
  [01-quantization-routing-and-steps.md](01-quantization-routing-and-steps.md) and [SITEMAP.md](SITEMAP.md), update
  `tests/compat/public_api_v3.json`, and qualify Tier-1 (`meristax` + `auxinax.finetune`) and Tier-2 (`lignax` +
  `auxinax.optim`) executable docs.

## Non-Goals

- **`auxinax.integrations.lignax`, PEP 562 lazy `auxinax.integrations`, `[project.optional-dependencies].lignax`, and
  `LignaxQSpecCodec`:** Deferred to Spec `03` (`03-low-precision-storage-and-codecs.md`) alongside `StateCodec`, where
  Auxinax imports `lignax` directly.
- **Duplicate Meristax step aliases and standalone plan validators:** `make_meristax_finetune_step`,
  `make_meristax_sam_step`, `validate_quant_scale_only_plan` (replaced by declarative `GroupRule.forbidden`),
  `make_scale_floor_projector` (scale positivity belongs in the model wrapper or a caller-supplied projector), and
  post-update `cautious_acceptance_metrics(grads, updates)` are excluded.
- **Unpublished QAT heuristics and broad multi-family cautious wiring:** `decoupled_drift_tx`, `qat_proximal_dampening`,
  unscaled cautious QAT masking, `OptimizerConfig.caution` outside the AdamW family, and `partition_axis_names` on
  GSPMD-only `soap` are excluded.
- **Cross-library internal coupling and future stages:** Auxinax stays unaware of Meristax `_FixedCodes`; Tier-2
  standalone JAX/Equinox workflows target `auxinax.optim` / `auxinax.schedules` (not hand-synthesizing
  `FineTunePlanProtocol`); and stateful Nagel et al. iterative weight freezing, direct latent-free grid parameter
  updates, and delayed FP8 scaling remain out of scope.
- **Upstream `lignax` and `meristax` internals:** Spec `02` specifies only the external interface contracts Auxinax
  relies on from upstream `lignax (>=0.3.0)` and `meristax`; internal implementation of those upstream changes belongs
  in their respective repositories.

## Open Questions

None. Resolved architectural decisions are documented in [Technical Plan (Architecture)](#technical-plan-architecture)
and [Alternatives Considered](#alternatives-considered).

## Critical User Journeys (CUJs)

### CUJ 1: Dynamic `frozen`-Threaded Feasibility Projection Across QAT, `EMA`/`SWA`, `Schedule-Free`, and `bind_evaluation_view`

- **Given**: A Meristax QAT `FineTunePlan` with `FakeQuantized` weights whose blockwise `LearnedQuantizer` or
  `StaticQuantizer` scales live in `plan.frozen`. The engineer compiles
  `compile_optimizer(plan, recipe=qat_adamw(total_steps=1000), project_params_fn=lignax.clip_latent, project_params_takes_frozen=True)`
  with optional `EMAConfig(enabled=True)`, `ScheduleFreeConfig()` (alone or paired with `EMA`/`SWA`), or
  `bf16_mixed_precision()` FP32 masters.
- **When**: The engineer runs `make_finetune_update_step(loss_fn, bundle)` (or `make_finetune_sam_step`) under
  `eqx.filter_jit` or under `jax.jit(..., donate_argnums=(0, 1))`—partitioning Equinox/Meristax `plan.frozen` via
  `frozen_arrays, frozen_static = eqx.partition(plan.frozen, eqx.is_array)` when donating because `plan.frozen` holds
  static leaves and `eqx.filter_jit` rejects `donate_argnums`—saves and restores an array checkpoint, evaluates via
  `bind_evaluation_view(bundle, plan, trainable, checkpoint)` or
  `bundle.eval_params(trainable, opt_state, view="ema", frozen=plan.frozen)`, and inspects `traced.consts` and
  `bundle.manifest()`.
- **Then**:
  - Zero frozen scale arrays or `QArray` payloads appear in compiled XLA constants (`traced.consts`); `plan.frozen`
    passes as a dynamic JIT argument, produces matching updates across 1-device and 4-device CPU GSPMD / `shard_map`
    meshes, and preserves FP32 `master_params` dtypes during projection.
  - Non-Schedule-Free / non-averaging bundles accept `frozen=` on `bundle.update` and `bundle.update_with_status`
    without leaking it into inner transforms, while `Schedule-Free + EMA/SWA` projects both live updates and
    `"schedule_free_eval"` / `"ema"` / `"swa"` evaluation views using dynamic `frozen`.
  - Calling `bundle.apply_updates`, `bundle.update` (when averaging or Schedule-Free is active), or
    `bundle.eval_params(..., view="ema" | "swa" | "schedule_free")` without `frozen=` raises `ValueError` immediately
    (distinguishing omitted `frozen` from explicit `frozen=None`), while `eval_params(..., view="optimizer")` returns
    `params` verbatim without requiring `frozen`.
  - Passing `bundle` with `project_params_takes_frozen=True` to any of the 12 non-composite step builders raises
    `ValueError` at build time naming `make_finetune_update_step` / `make_finetune_sam_step`. Calling
    `reconfigure_optimizer` or `transfer_optimizer_state` when `project_params_fn` is dropped or
    `project_params_takes_frozen` changes emits a `UserWarning` attributed to the caller's frame.
  - `bundle.manifest()` records `"project_params_takes_frozen": True` as informational metadata; strict restore of
    unary-closure QAT checkpoints into dynamic-`frozen` bundles succeeds when `"has_project_params_fn"` matches.

### CUJ 2: Zero-Optional-Dependency QAT Recipe Composition (`GroupRule.terms_any`, `qat_group_rules`, `qat_adamw`)

- **Given**: A Tier-1 Meristax QAT plan (symmetric LSQ or asymmetric LSQ+, tagging latent weights `"quant.latent"` under
  structural roles like `"attention.qkv"` / `"head"`) or a QLoRA + learned-scales plan (zero `"quant.latent"` groups).
- **When**: The engineer compiles
  `qat_adamw(total_steps=1000, scale_lr_multiplier=0.5, freeze_scales_after_fraction=0.8)`, or builds
  `recipe = head_backbone_adamw(..., eps=1e-8)` and compiles
  `compile_optimizer(plan, recipe=recipe, group_rules=(*recipe.group_rules, *qat_group_rules(...)))`, and inspects
  `bundle.report.group_table()` and `bundle.report.warnings`.
- **Then**:
  - `"quant.latent"` (and `"latent_weight"`) groups receive `weight_decay=0.0` at `priority=1` without conflicting with
    `head_backbone_adamw`'s `priority=0` head rule, while unquantized float head and embedding weights retain their
    configured weight decay.
  - `"quant.scale"` and `"quant.zero_point"` groups share a single `terms_any=("quant.scale", "quant.zero_point")` rule
    for freeze horizons and shared LR multipliers (generating zero `unmatched_rule_warnings` on symmetric QAT plans
    lacking `"quant.zero_point"`), use `eps=1e-8` by default in `qat_adamw`, and preserve Spec `01`'s specificity gate
    so mixed broad rules (`terms_any=("backbone", "quant.scale")`) cannot override quantizer decay or optimizer
    defaults.
  - Setting `latent_weight_decay=None` on QLoRA + learned-scales plans omits the latent rule with zero unmatched-rule
    warnings.

### CUJ 3: EfficientQAT `E2E-QP` Recipe and Automatic Compile-Time Latent Guard

- **Given**: A converted Meristax integer-quantized model prepared with `meristax.quantize.prepare_fixed_codes(q_model)`
  and
  `meristax.finetune.prepare_finetune(model, trainable=meristax.finetune.quant_scales_trainable_spec(train_norm=True, train_bias=True))`,
  alongside a misconfigured QAT plan that left `"quant.latent"` trainable (for example, a fake-quantized backbone or
  head weight).
- **When**: The engineer runs `compile_optimizer(plan, recipe=qat_scale_only_adamw(total_steps=500))` on each plan.
- **Then**:
  - On the valid `quant_scales_trainable_spec(train_norm=True, train_bias=True)` plan, `qat_scale_only_adamw` compiles
    FP32-moment, zero-decay, non-cautious AdamW with `eps=1e-8` without requiring separate pre-flight validator calls or
    repeating `allow_*` flags, matching both Meristax tag-based plans and role-only plans
    (`role="quant.scale", tags=()`).
  - On the misconfigured plan containing any active trainable `"quant.latent"` or `"latent_weight"` group,
    `compile_optimizer` raises `ValueError` via `GroupRule(terms_any=("quant.latent", "latent_weight"), forbidden=True)`
    naming the offending group labels before allocating any optimizer state.

### CUJ 4: `C-AdamW` With Factorized QAT State, `shard_map` Parity, and Strict Checkpoint Validation

- **Given**: A standalone researcher calling `auxinax.adamw(1e-4, caution=True, partition_axis_names="tp")` (or
  `cautious_preconditioner(scale_by_adam(...), mask=...)`) inside `shard_map`, and a Tier-1 engineer compiling a QAT
  `FineTunePlan` with `qat_adamw(total_steps=1000, caution=True)`, `adamw_from_plan(plan, caution=True)` or
  `adamw8_from_plan(plan, caution=True)` under `GradientPolicy(axis_name="tp")` and data-parallel
  `GradientPolicy(axis_name="dp", replicated_axis_names="dp")`, alongside a `3.0.0` grouped AdamW checkpoint.
- **When**: Both run updates on 1-device and 4-device CPU meshes, attempt invalid configurations (standalone
  `adamw(caution=True, axis_name="tp")`, `caution=True` with `use_magma=True`, complex parameters or complex
  `moment_dtype`, or methods outside the AdamW family), and restore matching vs. mismatched `caution` checkpoints
  strictly.
- **Then**:
  - Standalone `adamw(..., caution=True)` wraps `scale_by_adam` in `cautious_preconditioner` prior to decoupled weight
    decay, matches dense and 4-device `shard_map` updates within `tests/test_multidevice_cpu.py` tolerances (with
    matching FP32 acceptance counts) via `partition_axis_names`, leaves `scale_by_adam` and `optim/soap.py` untouched,
    and satisfies wrapper signature parity (without double-masking `adamw_hyperball`).
  - Factorized QAT `C-AdamW` plans can mix FP32, BF16 and encoded moments. Both the factorized path and the partitioned
    path used with `freeze_after_steps` exempt `"quant.scale"` and `"quant.zero_point"` from caution. Compare updates
    against a single-device reference using the same moment storage under both `GradientPolicy(axis_name="tp")` and
    `GradientPolicy(axis_name="dp", replicated_axis_names="dp")`.
  - Invalid configurations fail fast with `ValueError` at construction/compile time (pointing SOAP users to
    `SOAPConfig(caution=True)`). Strict restore accepts matching `caution` values and rejects `caution=True` vs. `False`
    mismatches (with Spec `03` removing pre-PyPI `2.x` manifest backfill shims under the clean `SCHEMA_VERSION = 1`
    baseline).

### CUJ 5: Quantized Closure Warning, 0-Child PyTree Checkpointing, and Tier-2 Standalone Workflow

- **Given**: (a) A quantized Meristax plan (INT4/FP8/FP4 QLoRA, FP32-scale QAT, or `_FixedCodes` `E2E-QP`) vs. an
  unquantized dense `FourierFTLinear` plan (`int32` `frequency_indices` in `plan.frozen`); (b) a model/state tree
  containing 0-child `lignax.DynamicQuantizer`, `eqx.nn.Identity`, or a custom non-dataclass 0-child
  `register_pytree_node` class; and (c) a Tier-2 pure-JAX researcher combining `lignax.partition`,
  `lignax.decay_mask(..., decay_latent=False)`, `auxinax.adamw`, `lignax.clip_latent(trainable, frozen)`, and
  `lignax.quantized_codes` -> `lignax.grid_flip_fraction`.
- **When**: The caller builds a plan-closing step (`make_meristax_update_step` or any `make_plan_*_step` / plan-bound
  SAM builder), saves and restores array checkpoints, and runs a donated standalone Tier-2 training step.
- **Then**:
  - Plan-closing step builders emit a `UserWarning` attributed to the caller's frame naming `make_finetune_update_step`
    (with its `init_finetune_step_state` / `loss_fn` / `step(trainable, step_state, plan.frozen, ...)` signature) on all
    `lignax`-backed quantized `plan.frozen` payloads with zero eager imports and zero false warnings on dense
    `FourierFTLinear` or non-`lignax` weight wrappers.
  - `save_array_state_checkpoint` and `load_array_state_checkpoint` round-trip `lignax.DynamicQuantizer`,
    `eqx.nn.Identity`, and custom non-dataclass 0-child registered PyTrees without `TypeError` under strict
    `SCHEMA_VERSION = 1` schema matching.
  - Standalone Tier-2 updates clip latent weights and compute bin-flip fractions without `donate_argnums` errors, while
    `import auxinax` keeps `lignax`, `meristax`, and `equinox` unloaded.

## Technical Plan (Architecture)

### Implementation Contracts

The per-directory `EGM.md` contracts document the module signatures, private helpers, error types, and invariants
implementing this specification; this document focuses on cross-cutting architecture and behavioral contracts:

- [src/auxinax/EGM.md](../../src/auxinax/EGM.md): `ProjectParamsFn`, `_UNSET`, `_validate_projection_mode`,
  `_apply_validated_projection` (unary and 2-argument dynamic `frozen`), and `_AUXINAX_SKIP_FILE_PREFIXES`.
- [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md): masked `cautious_preconditioner` with update-time complex
  guards and standalone `adamw(..., caution=..., partition_axis_names=...)`.
- [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md): `schedule_free` and `schedule_free_eval_params`
  unified `project_params_fn`, `project_params_takes_frozen`, and `"frozen"` extra-arg isolation.
- [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md): `GroupRule.terms_any` / `forbidden`,
  `qat_group_rules` / `qat_adamw` / `qat_scale_only_adamw`, `lora_adamw(..., eps=...)`, `OptimizerConfig.caution`
  (`C-AdamW` with factorized QAT state preservation), dynamic `frozen` projection across `OptimizerBundle` / `EMA` /
  `SWA` / `Schedule-Free` / `bind_evaluation_view` / composite steps, 12-builder guard, zero-import `lignax` closure
  warning, stage-migration projection warnings, strict `SCHEMA_VERSION = 1` manifest validation, and 0-child registered
  PyTree checkpointing.
- [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md): `make_meristax_update_step` inheriting
  `make_plan_update_step`'s dynamic-projection guard and quantized-closure warning.

### System Overview and Data Flow

Spec `02` extends Spec `01` across five areas inside `auxinax` while keeping `import auxinax` and wheel dependencies
free of `lignax`, `meristax`, and `equinox` (the diagram below depicts the primary training and evaluation data flow
across areas 1–3; areas 4 and 5 cover step-closure warnings and array-checkpoint schema encoding):

```text
                       lignax >= 0.3.0 (external contract)
                       [clip_latent(model, frozen=None), quantizer_health,
                        quantized_codes, grid_flip_fraction, partition/combine,
                        decay_mask(..., decay_latent=...)]
                                               |
                                               | passed by caller as project_params_fn
                                               v
  meristax FineTunePlan                  auxinax.finetune (zero optional deps)
  [trainable, frozen, labels,  ------->  - recipes.py: qat_group_rules, qat_adamw,
   group_specs, identities]                qat_scale_only_adamw (eps=1e-8)
                                         - groups.py: GroupRule.terms_any +
                                           GroupRule.forbidden + all(...) specificity
                                         - builders.py: compile_optimizer(
                                             ..., project_params_fn=...,
                                             project_params_takes_frozen=True)
                                               |
                                               v
                                         OptimizerBundle
                                         +------------------------------------------+
                                         | tx:                                      |
                                         |   wrap_with_averaging (EMA/SWA)          |
                                         |     -> accumulate / flora_multisteps     |
                                         |     -> freeze_groups                     |
                                         |     -> always_skip_nonfinite             |
                                         |     -> schedule_free (if enabled)        |
                                         |     -> factorized C-AdamW (masked) /     |
                                         |        multi_transform                   |
                                         |        [C-AdamW on non-quant leaves;     |
                                         |         uncautious FP32 AdamW on scales] |
                                         | project_params_fn + takes_frozen flag    |
                                         +------------------------------------------+
                                               |
                 +-----------------------------+-----------------------------+
                 |                                                           |
                 v                                                           v
   make_finetune_update_step /                                  bind_evaluation_view /
   make_finetune_sam_step                                       bundle.eval_params(..., frozen=...)
   (dynamic arg, index 2: plan.frozen)                          (projects EMA/SWA/Schedule-Free
     -> OptimizerBundle.update                                   views with dynamic frozen;
        [pop/gate frozen extra_arg]                              view="optimizer" returns params)
     -> OptimizerBundle.apply_updates
        [_apply_validated_projection(candidate, frozen)]
```

### 1. Fail-Closed Dynamic `frozen` Projection Seam

See [src/auxinax/EGM.md](../../src/auxinax/EGM.md), [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md),
[src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md), and
[src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md) for module-level signatures, validators, and
error contracts.

To eliminate closed-over FP32 blockwise scale XLA constants (0.88–17.5 GB across 7B–70B models; see Problem #1) and
enable `shard_map` without breaking Spec `01`'s unary `project_params_fn: (Trainable) -> Trainable` contract, Spec `02`
adds an explicit, opt-in 2-argument projection mode governed by `project_params_takes_frozen: bool = False` across
`compile_optimizer`, `OptimizerBundle`, `schedule_free`, `schedule_free_eval_params`, `wrap_with_averaging`, and
`make_averaging_eval_fn`:

- **Fail-closed mode & sentinel contract:** Shared `_validate_projection_mode` enforces `bool`
  `project_params_takes_frozen` (`TypeError`), callable `project_params_fn` (`TypeError`), and non-`None`
  `project_params_fn` when `project_params_takes_frozen=True` (`ValueError`). A private `_UNSET` sentinel distinguishes
  omitted `frozen` (raising `ValueError` immediately) from valid explicit `frozen=None` on all-trainable plans, while
  preserving all Spec `01` trace-time structure/shape/dtype and runtime `isfinite` overflow checks.
- **Unified naming & extra-arg isolation:** Spec `01`'s unreleased `project_fn` on `schedule_free` and
  `schedule_free_eval_params` is renamed to `project_params_fn` alongside `project_params_takes_frozen=False`.
  `OptimizerBundle.update` (and `update_with_status`), `wrap_with_averaging`, and `schedule_free` pop `"frozen"` locally
  and forward it only to active consumers (`EMA`/`SWA` or `Schedule-Free`), never leaking `"frozen"` into inner base
  transforms. `eval_params(..., view="optimizer")` returns `params` verbatim before invoking `eval_fn`, custom 3-arg
  `EvalFn` callbacks stay backward-compatible when `project_params_takes_frozen=False`, and `bind_evaluation_view`
  forwards `frozen=plan.frozen`.
- **Composite step plumbing & 12-builder guard:** `make_finetune_update_step` and `make_finetune_sam_step` extract
  dynamic `frozen` from positional index 2 and thread it into `optimizer.update` / `optimizer.apply_updates`. On
  Equinox/Meristax models where `plan.frozen` contains static leaves (and `eqx.filter_jit` disallows `donate_argnums`),
  callers donating `(trainable, step_state)` partition
  `frozen_arrays, frozen_static = eqx.partition(plan.frozen, eqx.is_array)` outside
  `jax.jit(..., donate_argnums=(0, 1))` and recombine inside the step wrapper so only dynamic frozen arrays cross the
  JIT boundary. All 12 non-composite parameter-updating step builders (and delegating `make_meristax_update_step`)
  reject `project_params_takes_frozen=True` at build time (`ValueError` ahead of any warnings).
- **Manifest & stage-migration behavior:** `bundle.manifest()` records `"project_params_takes_frozen"` as informational
  metadata (unary-closure QAT checkpoints resume under dynamic-`frozen` projection while `"has_project_params_fn"`
  guards omitted projection). After strict checks pass, `reconfigure_optimizer` and `transfer_optimizer_state` emit a
  caller-attributed `UserWarning` when projection is dropped or switches unary/dynamic mode without changing report
  schemas.
- **Enabling quantization after warmup.** Finish the accumulation window, recalibrate the current model, prepare it and
  rebuild the plan. Match optimizer slots by logical identity, role, shape and representation. Use the same
  [paired adapter contract](01-quantization-routing-and-steps.md#13-per-group-freeze-horizon-schema-outer-freeze_groups-and-state-migration)
  when a group moves within a chain. A new quantizer group starts at zero moments and age zero even when its learning
  rate joins a schedule already in progress. Reset all moments sharing a bias-correction counter that must restart.
  Compare both effective AdamW betas before reusing moments. A changed fallback momentum in a Schedule-Free or Kron plan
  invalidates the affected AdamW moments and correction counter. Preserve independent compatible iterates and factors.
  An independently retained AdamW group also keeps its stochastic rounding stream. Switching decay on or off must not
  reset its moments or shift its learning-rate clock. Ignore the schedule transform's final chain index while keeping
  any nested matrix and AdamW partitions distinct. Kron groups share one first-fit flag and momentum clock. Keep the
  flag with the factors on relabeling. Restart the group if it mixes fresh and inherited factors or changes update rule.
  Preserve the key for a one-to-one transfer. Use separate destination keys on splits and merges. Fold the new plan
  fingerprint into fresh group keys to avoid replaying a retained group's stream when a new label sorts before it. Test
  the next update, including groups that have yet to advance, in `tests/finetune/test_state_migration.py`. Under
  `continue_global_step`, use agreeing active schedule clocks. When switching from attempts to applied steps use
  agreeing algorithm counts instead. Inspect `report.clock_behavior` and `report.mismatch_reasons` for fallback resets.
  Check the first active update against fresh AdamW at that step's learning rate, and compare a resumed run with
  uninterrupted training. See Meristax's `examples/finetuning/quantized_recovery.py` for an executable transition.

### 2. Cautious AdamW (`C-AdamW`) and Strict Checkpoint Validation

See [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md) and
[src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for transform signatures, masking rules, and
serialization contracts.

Standalone and plan-based `adamw` and `adamw8` implement Liang et al.'s `C-AdamW` (`arXiv:2411.16085`) with HeavyBall
`signbit` parity (`tests/reference/cautious.json`). The 8-bit variant uses the same masking rule with blockwise moment
storage.

- **Masked `cautious_preconditioner` & standalone `adamw`:** `cautious_preconditioner` gains optional `mask: MaskOrFn`
  (static `False`/`None`/`MaskedNode` skips masking with zero collectives; traced 0-D `jnp.bool_` selects via
  `jnp.where`) and update-time complex guards on both `updates` and `direction`. `adamw` adds keyword-only
  `caution: bool = False` and `partition_axis_names: AxisName | None = None`, wrapping `scale_by_adam` before decoupled
  weight decay (keeping `ScaleByAdamState` unchanged), rejecting `use_magma=True`, `axis_name is not None`, and complex
  `mu_dtype` when `caution=True`, and rejecting `partition_axis_names` when `caution=False`. Wrapper signature parity
  excludes `partition_axis_names` on `adamw_hyperball` and `{caution, partition_axis_names}` on `soda_adam` and
  `schedule_free_adam`.
- **Plan-compiled `C-AdamW` and factorized QAT state.** `OptimizerConfig.caution=True` is exposed on `adamw_from_plan`,
  `adamw8_from_plan` and `qat_adamw`. It requires real trainable leaves, real `precision.moment_dtype` and
  `use_magma=False`. SOAP uses `SOAPConfig(caution=True)`. The factorized path masks `cautious_preconditioner` per leaf.
  The partitioned path enables it per group. Both exclude `QUANT_PARAM_TERMS` (`"quant.scale"`, `"quant.zero_point"`)
  regardless of [moment storage](03-low-precision-storage-and-codecs.md).
- **Strict checkpoint validation:** `"caution"` is persisted in `OptimizerConfig.to_dict()` and validated strictly by
  `_compatibility_view` under `SCHEMA_VERSION = 1` (rejecting `caution=True` vs. `False` mismatches; the pre-PyPI `2.x`
  missing-key backfill shim was subsequently removed in Spec `03`).

### 3. `GroupRule.terms_any`, `GroupRule.forbidden`, and QAT / `E2E-QP` Recipes

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for rule validation, matching precedence, and
recipe signatures.

- **Declarative multi-term & forbidden rules:** `GroupRule` adds `terms_any: tuple[str, ...] = ()` (case-insensitive
  matching mutually exclusive with `role`/`tag`; quantizer-specific iff every term is in `QUANT_PARAM_TERMS`),
  `forbidden: bool = False` (rejects active matching groups at compile time, mutually exclusive with `required=True` and
  all modifiers, excluded from empty-group `matched_rule_names` and `unmatched_rule_warnings`), and finite positive
  non-`bool` `lr_multiplier` validation.
- **Zero-optional-dependency recipes:**
  - `lora_adamw` gains optional `eps: float = 1e-6` (allowing `eps=1e-8` for QLoRA + learned scales).
  - `qat_group_rules()` emits only the `priority=1` ParetoQ latent-decay rule
    (`terms_any=("quant.latent", "latent_weight")`, omitted when `latent_weight_decay=None`). A non-unit learning-rate
    multiplier or a freeze horizon adds a rule for the affected parameters. Equal multipliers share one
    `terms_any=("quant.scale", "quant.zero_point")` rule, so symmetric QAT with a learned scale needs no zero point.
    Different multipliers produce separate rules, omitting any unit multiplier without a freeze horizon. A separate
    zero-point rule warns if the plan contains no such group. See the
    [recipe tests](../../tests/finetune/test_recipes.py).
  - `qat_adamw(...)` pairs `OptimizerConfig(base_lr=1e-4, weight_decay=0.05, eps=1e-8, caution=caution)` with
    `warmup_cosine` and `qat_group_rules(...)`.
  - `qat_scale_only_adamw(...)` configures FP32-moment, zero-decay, non-cautious AdamW (`base_lr=5e-5, eps=1e-8`) with
    `required=True` on `"quant.scale"` and `forbidden=True` on `("quant.latent", "latent_weight")` for EfficientQAT
    `E2E-QP`.

### 4. Container-Aware Zero-Import Quantized Closure Warning

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) and
[src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md) for detection and warning contracts.

`_plan_loss` inspects `getattr(plan, "frozen", None)` via a zero-import single-pass PyTree check matching nodes whose
`type(node).__module__` is `"lignax"` (or `"lignax.*"`) that hold at least one concrete array leaf. When true, all
plan-closing step builders (including `make_meristax_update_step`) emit a caller-attributed `UserWarning` recommending
`make_finetune_update_step` / `make_finetune_sam_step` with dynamic `plan.frozen`—avoiding false positives on 0-array
`DynamicQuantizer`, dense `FourierFTLinear` `int32` indices, duck-typed plans without `.frozen`, and non-`lignax`
wrappers.

### 5. 0-Child Registered PyTree Checkpointing Fix

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for array-checkpoint schema contracts.

`describe_tree` unifies registered-PyTree encoding ahead of the dataclass branch whenever
`definition.node_data() is not None` (outside `_FIELD_SCHEMA_DATACLASSES`), handling 0-child registered PyTrees
(`lignax.DynamicQuantizer`, `eqx.nn.Identity`, custom non-dataclass PyTrees) without walking non-serializable static
fields like `QSpec.estimator`, and `restore_tree` reconstructs via `definition.unflatten(...)` using the caller-supplied
local template. (The pre-PyPI `2.x` zero-array `"dataclass"` schema shim originally added here was subsequently removed
under Spec `03`'s clean `3.0.0` `SCHEMA_VERSION = 1` baseline.)

### 5.1 A float-to-QAT boundary

Finish a committed accumulation window before rebuilding the model and plan. Refit learned quantizers on the current
weights. Transfer compatible buffer identities, shapes and quantizer roles. A new quantizer starts with zeros in both
Adam moments and a bias-correction count of zero. If another leaf shares this counter, reset its Adam moments as well.
Report affected IDs and warnings. Separate groups can retain compatible history. The accepted-update schedule and freeze
horizon can still continue with `counter_policy="continue_global_step"`.

For a first nonzero scalar gradient at age `t`, divide the Adam step by its fresh magnitude. Ignoring epsilon and decay
the ratio is `(1-β₁)/(1-β₁ᵗ) × sqrt((1-β₂ᵗ)/(1-β₂))`. With β₁ = 0.9 and β₂ = 0.999 it is 0.9804 at `t = 101` and
approaches 3.1623. In the same units the fresh Nesterov step is `1 + β₁/(1 + β₁)`, or 1.4737, and the long-delay limit
is 6.0083. The [integration test](../../tests/integrations/test_meristax_plan.py) checks both fresh corrections with
nonzero epsilon, a tiny zero-point gradient, zero decay, an overflow before freezing and a resumed hard conversion. See
[Adam](https://arxiv.org/abs/1412.6980) and the [implemented Nesterov correction](../../src/auxinax/optim/adam.py).

### 6. Public API and Checkpoint Schema Summary

| Surface                                                                           | Change in Spec `02`                                                                                                                                                                   | `SCHEMA_VERSION` / `3.0.0` Baseline                                                                                                                                                                |
| :-------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auxinax.finetune.__all__` (`tests/compat/public_api_v3.json`)                    | Add 3 sorted exports: `qat_adamw`, `qat_group_rules`, `qat_scale_only_adamw`; add optional `eps: float = 1e-6` on `lora_adamw`                                                        | Additive `3.0.0` surface (`public_api_v2.json` kept for API diffing)                                                                                                                               |
| `utils.py`                                                                        | Add `ProjectParamsFn`, `_UNSET`, `_validate_projection_mode`, `_AUXINAX_SKIP_FILE_PREFIXES`, and 2-arg support in `_apply_validated_projection`                                       | Internal helpers & shared type alias                                                                                                                                                               |
| `optim/cautious.py`, `optim/adam.py`                                              | Add optional `mask` and update-time complex guards on `cautious_preconditioner`; add keyword-only `caution` and `partition_axis_names` on `adamw`                                     | Unchanged `ScaleByAdamState` layout; signature exclusions updated for `adamw_hyperball`, `soda_adam`, `schedule_free_adam`                                                                         |
| `schedules/schedulefree.py`                                                       | Rename unreleased `project_fn` -> `project_params_fn`, add `project_params_takes_frozen: bool = False`, and thread dynamic `frozen` in `schedule_free` / `schedule_free_eval_params`  | Default-preserving when omitted                                                                                                                                                                    |
| `finetune/config.py`, `finetune/groups.py`, `finetune/serialization.py`           | Add `EvalFn` protocols, `OptimizerConfig.caution`, `GroupRule.terms_any` / `forbidden`, `OptimizerBundle.project_params_takes_frozen` + `frozen` gating                               | `SCHEMA_VERSION = 1`; strict `_compatibility_view` (pre-PyPI `2.x` backfill shims removed in Spec `03`); informational `"project_params_takes_frozen"`                                             |
| `finetune/averaging.py`, `finetune/builders.py`, `finetune/evaluation.py`         | Thread dynamic `frozen` across averaging / `Schedule-Free` / `bind_evaluation_view`; add `adamw_from_plan(..., caution=...)`; preserve factorized QAT `C-AdamW` via masked caution    | Backward-compatible with custom 3-argument `EvalFn` implementations when `project_params_takes_frozen=False`                                                                                       |
| `finetune/step.py`, `finetune/state_migration.py`, `finetune/_checkpoint_tree.py` | Dynamic `frozen` composite steps, build-time guard on 12 non-composite builders, zero-import `lignax` & reconfiguration warnings, unified 0-child `"registered_pytree"` checkpointing | Byte-identical `>=1`-child PyTree & plain-dataclass schemas; unified `"registered_pytree"` restore (pre-PyPI `2.x` zero-array `"dataclass"` shim removed in Spec `03`); migration report unchanged |
| `pyproject.toml`                                                                  | Pin `"lignax>=0.3.0,<0.4.0"` in PEP 735 `[dependency-groups].dev` only                                                                                                                | `[project.dependencies]` and `[project.optional-dependencies]` unchanged (`jax` + `optax` base only)                                                                                               |

## Alternatives Considered

### Alternative A: Decoupled Proximal Bin-Center Dampening (`decoupled_drift_tx` + `qat_proximal_dampening`)

- **Pros**: Keeps oscillation dampening inside the optimizer chain with a single 4-byte scalar clock and zero
  per-parameter state, independent of user loss definitions.
- **Cons**: Requires adding a new compiler hook across all five builder families in `finetune/builders.py`, coordinating
  clock advancement under `ScheduleConfig(step_counter="attempt")` (a schedule policy that counts rejected nonfinite
  attempts), handling `Schedule-Free` $y_t$ extrapolation drift, and updating `finetune/state_migration.py` and
  checkpoint manifests—all for an unpublished optimizer variant with no reference implementation. Nagel et al. (ICML
  2022, `arXiv:2203.11086`) formulate oscillation dampening as an additive loss penalty
  $\lambda \|w - \operatorname{sg}(q(w))\|_2^2$, which composes with every optimizer, `Schedule-Free`, SAM, and
  `reconfigure_optimizer` with zero compiler plumbing.
- **Reason for Rejection**: Spec `02` restricts new optimizer mechanics to literature-established methods (and
  trace-verified preconditioners such as `cautious_preconditioner`), avoiding invasive compiler hooks for unreferenced
  heuristics.

### Alternative B: Unscaled Cautious QAT Masking (Dropping `size / max(accepted, 1)` Rescaling)

- **Pros**: Prevents per-tensor amplification spikes when a layer's gradient/momentum agreement drops sharply during
  low-bit STE training.
- **Cons**: Dropping Liang et al.'s (`arXiv:2411.16085`) `size / max(accepted, 1)` rescaling factor is an unpublished
  variant with no reference trace, diverges from `cautious_preconditioner`'s pinned HeavyBall masking rule in
  `tests/reference/cautious.json`, and shrinks effective step sizes unpredictably across layers.
- **Reason for Rejection**: Unreferenced custom masking variants are excluded in favor of standard `C-AdamW`
  (`arXiv:2411.16085`) and `C-SOAP` built on `cautious_preconditioner`.

### Alternative C: Broad `OptimizerConfig.caution` Across All Direction-Before-Decay Families (and `partition_axis_names` on `soap`)

- **Pros**: Exposes one uniform `caution=True` toggle across `muon_adam`, `normuon_adam`, `aurora_adam`, `prism_adam`,
  `kron_adam`, `dion*`, `schedule_free_adam`, `adafactor`, `adamw8`, `soap`, and `adamw`.
- **Cons**: Elementwise sign masking after polar orthogonalization destroys semi-orthogonality ($U^\top U \neq I$) in
  `muon`, `normuon`, `aurora`, and `prism` and breaks error-feedback invariants in `dion*`; it is a mathematical no-op
  on default `schedule_free_adam` (`b1=0.0`) and `adafactor` (`momentum=None`); it collides with existing
  `SOAPConfig.caution` and `adamw_hyperball.caution`; and `soap` already reduces globally under GSPMD `auto_axes` (see
  Section 2).
- **Reason for Rejection**: Only `C-AdamW` and existing `C-SOAP` correspond to Liang et al.'s evaluated cautious
  optimizers built on `cautious_preconditioner`'s HeavyBall-verified masking primitive, and `soap` requires no
  `partition_axis_names`.

### Alternative D: Post-Update `cautious_acceptance_metrics(grads, updates)` Diagnostic

- **Pros**: Offers a stateless post-step diagnostic on `(grads, updates)` without changing optimizer state or step
  signatures.
- **Cons**: Parameter deltas `updates` returned by `adamw` / `bundle.update` equal
  $-\alpha_t (\tilde{d}_t + \lambda \theta_t)$. When `weight_decay > 0`, masked-out zeros ($\tilde{d}_t = 0$) receive
  nonzero $-\alpha_t \lambda \theta_t$ entries (~50% descent-aligned); even when `weight_decay == 0.0`, IEEE-754
  multiplies rejected `+0.0` by `-lr` into `-0.0` (`signbit(-0.0) == True`), making rejected positive-gradient entries
  indistinguishable from accepted `(g=+0.0, d=+0.0)` entries; and under `accumulation.steps > 1`,
  `cautious_preconditioner` masks against internal window-accumulated gradients unavailable to external callers.
- **Reason for Rejection**: Shipping a diagnostic that reports inaccurate acceptance fractions on decayed or
  zero-gradient updates misleads debugging rather than aiding it.

### Alternative E: Mirroring Partitioned `clip_latent`, `quantizer_health`, and `grid_flip_fraction` in `auxinax.integrations.lignax` With Closed-Over Scales and Outer `axis_name` Collectives

- **Pros**: Keeps Spec `01`'s unary `project_params_fn: (Trainable) -> Trainable` signature unchanged and avoids an
  upstream `lignax` patch release for partitioned splicing.
- **Cons**: Calling whole-tree `lignax.clip_latent` or `lignax.quantizer_health` on partitioned `plan.trainable` raises
  `PartitionedNodeError` on frozen `QArray`, partial-FT `FakeQuantized(weight=None)`, and scale-only nodes; mirroring
  Lignax private node attributes across three Auxinax helpers creates cross-repo fragility; wrapping
  `lignax.quantizer_health`'s pre-divided fractions with outer `psum`/`pmean`/`pmin` overcounts replicated scales under
  Megatron Tensor Parallelism `shard_map` and loses per-leaf denominator weighting; and capturing concrete blockwise
  frozen scales in a closure embeds up to 17.5 GB of XLA constants (Problem #1) while breaking `shard_map`.
- **Reason for Rejection**: Quantization arithmetic (`clip_latent`, `quantizer_health`, `quantized_codes`,
  `grid_flip_fraction`, `partition`/`combine`) belongs once in upstream `lignax (>=0.3.0)`, while Auxinax threads
  dynamic `frozen` through `project_params_fn` with zero XLA constant embedding.

### Alternative F: Adding `make_meristax_finetune_step` and `make_meristax_sam_step` Wrappers in `auxinax.integrations.meristax`

- **Pros**: Mirrors existing `make_meristax_update_step` naming inside `auxinax.integrations.meristax`.
- **Cons**: `auxinax.finetune.make_finetune_update_step` and `make_finetune_sam_step` already pass `plan.frozen`
  dynamically (Problem #1) without closing over it and recombine via `_partitioned_loss`. Adding pass-through aliases
  expands the `3.x` stable API without adding features and misleads callers if they accept `plan` at build time yet
  still require `plan.frozen` at call time.
- **Reason for Rejection**: Dropping duplicate step aliases keeps the library surface smaller without losing capability,
  while emitting a `UserWarning` in `_plan_loss` / `make_meristax_update_step` addresses the silent quantized-closure
  hazard.

### Alternative G: Using `optax.set_to_zero()` on `"quant.frozen"` for Tier-2 Standalone JAX/Optax Users

- **Pros**: Standard Optax idiom for freezing parameter subsets inside `optax.multi_transform`.
- **Cons**: `optax.set_to_zero()` returns concrete zero arrays matching each leaf's dtype (including integer
  `QArray.values`), which fail `auxinax.apply_updates`'s non-inexact leaf check (`TypeError`), allocate unnecessary
  full-model zero buffers, and cannot run behind `jax.grad` on unpartitioned integer `QArray` payloads.
- **Reason for Rejection**: Rejected due to JAX autodiff and `apply_updates` dtype constraints: pure-JAX
  `lignax.partition` / `combine` over `lignax.trainable_mask` (or `optax.masked` emitting `optax.MaskedNode` on
  float-only `FakeQuantized` trees) avoids both `jax.grad` and `apply_updates` errors.

### Alternative H: Keeping `LignaxQSpecCodec` and Lazy `auxinax.integrations.lignax` in Spec `02`

- **Pros**: Ships the `[project.optional-dependencies].lignax` extra and `auxinax.integrations.lignax` module in Spec
  `02` before Spec `03`.
- **Cons**: `LignaxQSpecCodec` depends on `StateCodec` / `EncodedStateLeaf` (the low-precision state-codec interfaces
  deferred to Spec `03`), and once partitioned `clip_latent` / `quantizer_health` / `grid_flip_fraction` live in
  `lignax >= 0.3.0`, `auxinax.integrations.lignax` has no remaining runtime code in Spec `02`.
- **Reason for Rejection**: Deferring `LignaxQSpecCodec`, lazy PEP 562 `auxinax.integrations`, and
  `[project.optional-dependencies].lignax` to Spec `03` removes cross-spec dependency churn and keeps Spec `02` wheel
  metadata dependent on `jax` and `optax` only.

### Alternative I: Auto-Detecting `project_params_takes_frozen` via `inspect.signature` or Defaulting `frozen=None`

- **Pros**: Lets callers write `compile_optimizer(plan, project_params_fn=lignax.clip_latent)` without setting
  `project_params_takes_frozen=True`.
- **Cons**: `inspect.signature` fails or misclassifies `jax.checkpoint`-wrapped, C-wrapped, or variadic (`*args`)
  callables, and `lignax.clip_latent(model, frozen=None)` has an optional `frozen=None` default—if detection silently
  falls back to unary calls or if `apply_updates` defaults `frozen=None`, callers can silently run unclipped QAT or hit
  downstream `PartitionedNodeError` failures.
- **Reason for Rejection**: An explicit `project_params_takes_frozen: bool = False` flag paired with a private `_UNSET`
  sentinel matches Spec `01`'s `pass_quantization_key` (explicit opt-in boolean for extra step arguments) and fails
  immediately whenever `frozen` is omitted.

### Alternative J: Standalone `validate_quant_scale_only_plan` Pre-Flight Validator

- **Pros**: Allows callers to pre-check allowed non-scale trainable subsets (`allow_head`, `allow_norm`, `allow_bias`)
  explicitly before compilation.
- **Cons**: Duplicates Meristax's `quant_scales_trainable_spec(train_head, train_norm, train_bias)` selection contract
  in Auxinax's locked `3.x` public API, requires reading undocumented Meristax-only `ParamIdentity.tags`/`leaf_role`
  attributes absent from `FineTunePlanProtocol` to work around Meristax's group-level tag intersection (which drops
  leaf-specific `"norm"`/`"bias"` tags on merged `block_00_no_decay` groups), and is not invoked by
  `compile_optimizer(plan, recipe=qat_scale_only_adamw(...))`—leaving the +56 GB latent-weight failure mode opt-in.
- **Reason for Rejection**: Declarative `GroupRule.forbidden: bool = False` in `compile_groups` protects every
  `compile_optimizer(plan, recipe=qat_scale_only_adamw(...))` call with zero Meristax-internal coupling, zero repeated
  allow flags, and one fewer public function.

### Alternative K: Domain-Neutral `project_params_takes_context` / `project_context` on Top-Level `schedule_free*`

- **Pros**: Keeps `auxinax.schedules` vocabulary (`schedule_free`, `schedule_free_eval_params`, re-exported from
  `import auxinax`) free of `auxinax.finetune`'s `(trainable, frozen)` partition terminology, allowing generic
  non-partitioned callers (for example, dynamic trust-region radii) to pass `project_context=...` while
  `auxinax.finetune` bridges `frozen` \<-> `project_context` internally.
- **Cons**: Splits naming between Tier-2 standalone
  `schedule_free(..., project_params_fn=lignax.clip_latent, project_params_takes_context=True)` and Tier-1
  `compile_optimizer(..., project_params_fn=lignax.clip_latent, project_params_takes_frozen=True)`, forcing users and
  docs to translate `"frozen"` into `"project_context"` across wrappers and adding internal key-translation code in
  `averaging.py` and `builders.py`.
- **Reason for Rejection**: Because Auxinax `3.0.0` is unreleased and partitioned `(trainable, frozen)` projection is
  the primary caller contract for both Tier-1 and Tier-2 `lignax.clip_latent(model, frozen)` workflows, Spec `02`
  prioritizes one consistent parameter pair (`project_params_fn`, `project_params_takes_frozen`) across `schedules` and
  `finetune`, backed by a single shared `_validate_projection_mode` helper in `utils.py`.

### Alternative L: Per-Group `eps` Overrides Across `GroupRule` / `CompiledGroup` / `scale_by_adam`

- **Pros**: Lets `"quant.scale"` groups use `eps=1e-8` while keeping `eps=1e-6` on backbone weights without changing
  optimizer-wide `eps`.
- **Cons**: Requires adding `eps` fields to `GroupRule`, `CompiledGroup`, checkpoint manifest serialization,
  `_FactorizedAdamWState` per-leaf epsilon tables, and `scale_by_adam`, expanding state-migration and serialization
  surface for a setting where `eps=1e-8` (the standard AdamW default in `auxinax.adamw` and PyTorch) already works on
  both backbone weights and learned scales.
- **Reason for Rejection**: Using optimizer-wide `eps=1e-8` on `qat_adamw` / `qat_scale_only_adamw` and exposing
  backward-compatible `eps: float = 1e-6` on `lora_adamw` (matching `head_backbone_adamw`) solves LSQ scale-gradient
  damping with zero compiler or checkpoint schema changes.

## Risks & Limits

- **Non-serializable `project_params_fn` closures:** Recording `"has_project_params_fn"` in `bundle.manifest()` catches
  omitting `project_params_fn` on strict restore, and `"project_params_takes_frozen"` is recorded for inspection, but
  callers remain responsible for passing an equivalent projector configuration (such as matching `lignax.clip_latent`
  margin parameters) on resume.
- **Checkpoint trust boundary:** Matching Spec `01`, operators must load array and pickle checkpoints only from trusted
  sources and supply only trusted `project_params_fn` callables.
- **HeavyBall `signbit(+0.0)` behavior under QAT `ste_clipped`:** Keeping `optim/cautious.py`'s signbit masking rule
  unchanged preserves `tests/reference/cautious.json` HeavyBall parity, where exact `grad == +0.0` matches positive
  directions and masks out negative directions. Operators enabling `C-AdamW` under `ste_clipped` QAT must pair it with
  `project_params_fn=lignax.clip_latent` (or accept outward drift on positive-momentum saturated weights if projection
  is omitted).
- **Scope boundary of `qat_scale_only:forbid_latent` on converted `_FixedCodes` models:** `qat_scale_only:forbid_latent`
  catches accidentally trainable `FakeQuantized` latent weights (`"quant.latent"` / `"latent_weight"`). Converted
  `_FixedCodes` models carry zero latent tags, so if an operator mistakenly selects `mode="full"` or `mode="partial"`
  instead of `meristax.finetune.quant_scales_trainable_spec(...)`, unquantized float layers (`embed_tokens`, `lm_head`,
  skipped layers) remain trainable with `weight_decay=0.0`; operators must still select scale-only trainability via
  `quant_scales_trainable_spec(...)` and verify trainable groups in `bundle.report.group_table()`.
- **Meristax `_FixedCodes` parameter-space negative-scale drift:** Because `lignax.clip_latent` ignores `_FixedCodes`, a
  straight-through lower bound in `_FixedCodes.dequantize()` keeps forward dequantization positive but does not stop
  unconstrained AdamW updates from driving stored `_FixedCodes.scale` negative in parameter space. Operators running
  long `E2E-QP` schedules must rely on Meristax's clamp-on-freeze / positive reparameterization or supply a scale-floor
  `project_params_fn`.
- **Per-microstep HBM bandwidth under `accumulation.steps = k > 1`:** `make_finetune_update_step` runs `apply_updates`
  and `project_params_fn` unconditionally on every microstep (even on the `k - 1` zero-update microsteps) so `trainable`
  avoids copying into a `while_loop` carry and preserves buffer donation and unsplit single-step graphs. On 70B
  `Block(16)` FP32-scale QAT (`17.5 GB` frozen scales), this adds `k - 1` elementwise scale passes per optimizer step;
  when HBM-bound, operators should reduce `k` or use 1-byte E8M0 / coarser block scales.
- **Cross-repo testing** uses the development dependency `lignax>=0.3.0,<0.4.0` and a compatible Meristax. Before wheel
  publication, use the [adjacent source checkouts](../getting-started.md#installation). Base imports stay independent of
  these packages.
- **Donation safety for `grid_flip_fraction`:** Calling `grid_flip_fraction` on full `(before, after)` parameter trees
  across a `donate_argnums=(0, 1)` step triggers `RuntimeError: Array has been deleted`; operators must snapshot compact
  `lignax.quantized_codes(trainable, frozen=plan.frozen)` pre-step on periodic logging steps.
- **Fresh moments on EfficientQAT Stage-1 QAT -> Stage-2 `E2E-QP` transition:** Transitioning from EfficientQAT Stage-1
  QAT (`LearnedQuantizer.raw_scale`) to Stage-2 `E2E-QP` (`_FixedCodes.scale`) changes scale parameterization; operators
  must initialize fresh `OptimizerBundle.init` moments rather than transferring moments via `reconfigure_optimizer`.

______________________________________________________________________

## Non-Functional Requirements

- **Zero Base-Import & Wheel-Dependency Regression:** `import auxinax` must load `jax` and `optax` only, to be verified
  both by `uv run --no-project --isolated --with-editable . python -c "import auxinax"` and in a fresh subprocess with
  `[dependency-groups].dev` (`lignax>=0.3.0,<0.4.0`, `meristax`, `equinox`) installed asserting none of `lignax`,
  `meristax`, `equinox`, `auxinax.finetune`, or `auxinax.integrations` enter `sys.modules`.
- **CUDA-Graph, Tracer-Carry, & Memory Isolation:** Zero top-level `jax.lax.cond` primitives may be introduced in traced
  update or projection paths (to be verified by `tests/test_optimizer_performance.py`). `make_finetune_update_step` and
  `make_finetune_sam_step` with `project_params_takes_frozen=True` must embed zero frozen `QArray` or blockwise scale
  arrays in compiled `traced.consts` (to be verified via `eqx.filter_make_jaxpr` / `jax.make_jaxpr` and `weakref`
  checks). Under `ScheduleFreeConfig` + `accumulation.steps > 1` (and `flora_multisteps`) with `has_collectives=False`
  (no named `shard_map`/`pmap` collectives, so `at_window_boundary` runs via `jax.closure_convert` / `_run_if`) and
  `project_params_takes_frozen=True`, dynamic `frozen` trees containing integer `QArray`, asymmetric
  `StaticQuantizer.zero_point`, and `float8_e8m0fnu` leaves must trace and execute without XLA constant embedding or
  `closure_convert` errors.
- **SPMD & Multi-Device Determinism:** Dynamic `frozen` projection and `C-AdamW` (`partition_axis_names` /
  `resolve_partition_axes()`) must produce matching updates (within `tests/test_multidevice_cpu.py` floating-point
  tolerances, with identical integer acceptance counts) across 1-device, 4-device global GSPMD
  (`XLA_FLAGS=--xla_force_host_platform_device_count=4`), and manual `shard_map` CPU meshes, and factorized vs.
  `multi_transform` QAT `C-AdamW` must produce matching updates.
- **Checkpoint Integrity & CI Bounds:** `3.0.0` `SCHEMA_VERSION = 1` manifests and array checkpoints (including
  `lignax.DynamicQuantizer`, `eqx.nn.Identity`, and static-only `eqx.Module` leaves via unified `"registered_pytree"`
  encoding, with informational `"project_params_takes_frozen"` and strict `_compatibility_view` after Spec `03` removed
  pre-PyPI `2.x` backfill shims) must restore cleanly under strict compatibility checks;
  `tests/compat/test_optimizer_signatures.py` and `tests/compat/test_public_imports.py` (checking
  `tests/compat/public_api_v3.json`) must pass; and all code must pass `ty check`, `ruff`, `mdformat`,
  `tests/test_docs_snippets.py`, `tests/test_examples.py`, and CI's `test-minimum` (`jax==0.11.2`, `optax==0.2.8`).

## Additional Resources

- [Spec 01: Quantization-Aware Parameter Routing, Wrapped-Layer Discovery, and Step Hooks](01-quantization-routing-and-steps.md)
- [Public Stability Policy](../reference/stability.md) and
  [Fine-tuning and checkpoint compatibility](../reference/compatibility.md)
- [Adam and cautious updates](../reference/adam.md#cautious-updates) and
  [Pinned HeavyBall Cautious Trace](../../tests/reference/cautious.json)
- [Optimizer references and implementation differences](../research/references.md),
  [preconditioned optimizers](../reference/preconditioned.md) and
  [reference trace generation](../../tests/reference/README.md) cover the non-Adam families, including PSGD.
- Grounding literature:
  - Esser et al., *Learned Step Size Quantization (LSQ)* (ICLR 2020,
    [arXiv:1902.08153](https://arxiv.org/abs/1902.08153))
  - Bhalgat et al., *LSQ+: Improving Low-Bit Quantization Through Learnable Offsets and Better Initialization* (CVPRW
    2020, [arXiv:2004.09576](https://arxiv.org/abs/2004.09576))
  - Nagel et al., *Overcoming Oscillations in Quantization-Aware Training* (ICML 2022,
    [arXiv:2203.11086](https://arxiv.org/abs/2203.11086))
  - Liang et al., *Cautious Optimizers: Improving Training with One Line of Code*
    ([arXiv:2411.16085](https://arxiv.org/abs/2411.16085))
  - Chen et al., *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models* (ACL 2025,
    [arXiv:2407.11062](https://arxiv.org/abs/2407.11062))
  - Liu et al., *ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization* (2025,
    [arXiv:2502.02631](https://arxiv.org/abs/2502.02631))

## Future Improvements

- **Spec `03` ([03-low-precision-storage-and-codecs.md](03-low-precision-storage-and-codecs.md), Implemented):**
  Consolidated leaf storage (`src/auxinax/_storage.py`), public immutable `StateCodec` / `EncodedStateLeaf`,
  logical-axis `CompandedCodec` 8-bit EMA moments, `SplitCodec`, zero-gather `Blockwise8Codec`, non-QAT BF16 `Split`
  (`bf16+int8`) master residuals, PEP 562 lazy `auxinax.integrations`, and `LignaxQSpecCodec(spec)`.
- **Direct discrete updates.** [Direct quantized training](https://arxiv.org/abs/2412.04787) and
  [the authors' code](https://github.com/KYuuto1006/DQT) use stochastic rounding to train on low-bit grids. A projection
  of a floating QAT parameter still has a latent value. Reconsider storing only codes once there is a stable contract
  for scale changes, saturation and restart. For sub-step updates measure transition probabilities against the
  neighboring grid distances. Compare learning curves, restart on a changed mesh and peak bytes with BF16 stochastic
  updates and FP32 latent QAT at matched compute.
- **Conditional `update_applied` gating for multi-microstep projection:** If profiling on large-`k` blockwise-FP32 QAT
  workloads shows significant HBM overhead from unconditional per-microstep projection, explore gating
  `project_params_fn` on `update_applied` without copying donated `trainable` buffers.
- **Optional Tier-2 `FineTunePlanProtocol` builder:** If demand emerges for running `auxinax.finetune` recipes directly
  on pure-JAX/Lignax trees without Meristax, add a `lignax_finetune_plan` adapter in `auxinax.integrations.lignax`
  alongside Spec `03`.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
