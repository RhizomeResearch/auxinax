# QAT Recipes, Cautious AdamW, and Dynamic Feasibility Projection

- **Author:** clementpoiret
- **Status:** Draft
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
  `GroupRule.forbidden` compile-time guards, `adamw`-scoped Cautious AdamW (`C-AdamW`) preserving single-tree factorized
  AdamW state, dynamic `frozen`-threaded feasibility projection without XLA constant embedding, checkpoint support for
  0-child registered PyTrees, and quantized-backbone closure warnings on plan-closing step helpers.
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
| `clip_latent` / `quantizer_health` / `quantized_codes` / `grid_flip_fraction` / `partition` / `combine` / `decay_mask(..., decay_latent=...)` | `lignax` (`>=0.1.2`) | Pure-JAX quantization arithmetic: partitioned latent/scale clamping, SPMD-safe health metrics, pre-/post-step quantization-bin flip fraction, trainable partitioning, and latent-decay masking.                                               |
| `FineTunePlan` / `quant_scales_trainable_spec`                                                                                                | `meristax`           | Partitioned `(trainable, frozen)` fine-tuning plan emitting `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, and `"quant.frozen"`.                                                                                                    |
| `prepare_fixed_codes` / `_FixedCodes`                                                                                                         | `meristax`           | Wraps `QArray` with trainable FP32 `scale` and optional straight-through-rounded `zero_point` for EfficientQAT `E2E-QP`.                                                                                                                      |
| `ParetoQ` / `LSQ` / `LSQ+` / `E2E-QP`                                                                                                         | Literature           | Zero latent weight decay (`arXiv:2502.02631`); learned step size (`arXiv:1902.08153`, `arXiv:2004.09576`); fixed-code scale-only tuning (`arXiv:2407.11062`).                                                                                 |
| `Cautious` (`C-AdamW`, `C-SOAP`)                                                                                                              | Literature           | Pre-decay sign-agreement masking with `size / max(accepted, 1)` rescaling (`arXiv:2411.16085`); `cautious_preconditioner`'s masking rule (reused by `C-AdamW` and `C-SOAP`) is verified against HeavyBall in `tests/reference/cautious.json`. |

## The Problem

Five concrete gaps remain when running QAT, QLoRA, and `E2E-QP` workloads on Auxinax after Spec `01`:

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
   - `OptimizerConfig.eps` defaults to `1e-6`. Under `LearnedQuantizer(grad_scale="lsq")` on a `(4096, 4096)` INT4
     layer, LSQ divides `raw_scale` gradients by $\sqrt{N \cdot Q_P} \approx 10^4$, pushing $\sqrt{\hat{v}_t}$ into the
     $\lesssim 10^{-6}$ regime (damping scale updates by 2x–10x when unscaled scale gradients are
     $\sim 10^{-2}$–$10^{-3}$).
   - For `E2E-QP`, `GroupRule(..., required=True)` verifies that a `"quant.scale"` group exists, but `GroupRule` has no
     dual `forbidden=True` guard to reject an accidentally trainable `"quant.latent"` / `"latent_weight"` group (+56 GB
     of FP32 AdamW moments on 7B) during `compile_optimizer`.

1. **No standalone or plan-compiled `C-AdamW`, with four integration failure modes if wired directly:** Auxinax already
   ships `cautious_preconditioner` and `SOAPConfig(caution=True)`, but Liang et al.'s primary optimizer (`C-AdamW`) is
   missing from `auxinax.adamw` and `auxinax.finetune`. Wiring it directly triggers four failure modes:

   - **Quantizer-scale distortion under factorized AdamW:** Auxinax's factorized AdamW path (`_FactorizedAdamWState`,
     running one shared tree-wide `scale_by_adam` across homogeneous FP32-moment AdamW groups instead of per-group
     `optax.multi_transform`) applies one unmasked preconditioner over every leaf. Applying cautious masking to
     `"quant.scale"` and `"quant.zero_point"` leaves turns 1-element per-tensor scales into an all-or-nothing `0/1`
     step-drop gate on sign disagreement and couples independent per-channel/blockwise scales through a shared
     per-tensor `size / max(accepted, 1)` amplification factor.
   - **Strict `2.x` checkpoint breakage:** Adding `caution` to `OptimizerConfig.to_dict()` without a compatibility
     backfill fails strict restore of every `2.x` checkpoint.
   - **Wrapper signature and `axis_name` mismatches:** Adding `caution` and `partition_axis_names` to `adamw` breaks
     `tests/compat/test_optimizer_signatures.py` (which enforces wrapper-to-base signature parity) on `adamw_hyperball`,
     `soda_adam`, and `schedule_free_adam`, while `_adamw_for_group` currently forwards `gradient_policy.axis_name`
     (which serves Magma only and is ignored when `use_magma=False`) unconditionally into `adamw`.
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
  Fresh-process import tests with `[dependency-groups].dev` (`lignax>=0.1.2,<0.2.0`) installed must verify that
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
- **`adamw`-scoped, checkpoint-safe `C-AdamW`:** Add optional per-leaf masking to `cautious_preconditioner` so
  FP32-moment QAT `C-AdamW` retains single-tree factorized AdamW state while excluding quantizer parameters; expose
  `caution` and `partition_axis_names` on `auxinax.adamw` (leaving `scale_by_adam` and `optim/soap.py` unchanged) and
  `OptimizerConfig.caution` restricted to `adamw`; maintain `2.x` strict checkpoint restore and wrapper signature
  parity.
- **Quantized-plan warnings, `2.x`-compatible 0-child PyTree checkpointing, and synchronized docs/specs:** Emit a
  zero-import `lignax`-container `UserWarning` on all plan-closing step builders when `plan.frozen` holds quantized
  arrays, support 0-child registered PyTrees in array checkpoints without breaking `2.x` strict restore of
  `eqx.nn.Identity` / static-only `eqx.Module` leaves, reconcile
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
  unscaled cautious QAT masking, `OptimizerConfig.caution` on non-`adamw` families, and `partition_axis_names` on
  GSPMD-only `soap` are excluded.
- **Cross-library internal coupling and future stages:** Auxinax stays unaware of Meristax `_FixedCodes`; Tier-2
  standalone JAX/Equinox workflows target `auxinax.optim` / `auxinax.schedules` (not hand-synthesizing
  `FineTunePlanProtocol`); and stateful Nagel et al. iterative weight freezing, direct latent-free grid parameter
  updates, and delayed FP8 scaling remain out of scope.
- **Upstream `lignax` and `meristax` internals:** Spec `02` specifies only the external interface contracts Auxinax
  relies on from upstream `lignax (>=0.1.2)` and `meristax`; internal implementation of those upstream changes belongs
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
- **When**: The engineer runs `jax.jit(make_finetune_update_step(loss_fn, bundle), donate_argnums=(0, 1))` (or
  `make_finetune_sam_step`), saves and restores an array checkpoint, evaluates via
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
  - `bundle.manifest()` records `"project_params_takes_frozen": True` as informational metadata; strict restore of `2.x`
    and unary-closure QAT checkpoints succeeds when `"has_project_params_fn"` matches.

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

### CUJ 4: `adamw`-Scoped `C-AdamW` With Factorized QAT State, `shard_map` Parity, and `2.x` Checkpoint Compatibility

- **Given**: A standalone researcher calling `auxinax.adamw(1e-4, caution=True, partition_axis_names="tp")` (or
  `cautious_preconditioner(scale_by_adam(...), mask=...)`) inside `shard_map`, and a Tier-1 engineer compiling a QAT
  `FineTunePlan` with `qat_adamw(total_steps=1000, caution=True)` or `adamw_from_plan(plan, caution=True)` under
  `GradientPolicy(axis_name="tp")` and data-parallel `GradientPolicy(axis_name="dp", replicated_axis_names="dp")`,
  alongside an existing `2.x` grouped AdamW checkpoint.
- **When**: Both run updates on 1-device and 4-device CPU meshes, attempt invalid configurations (standalone
  `adamw(caution=True, axis_name="tp")`, `caution=True` with `use_magma=True`, complex parameters or complex
  `moment_dtype`, `adamw8`, or non-`adamw` methods), and restore the `2.x` checkpoint strictly.
- **Then**:
  - Standalone `adamw(..., caution=True)` wraps `scale_by_adam` in `cautious_preconditioner` prior to decoupled weight
    decay, matches dense and 4-device `shard_map` updates within `tests/test_multidevice_cpu.py` tolerances (with
    identical integer acceptance counts) via `partition_axis_names`, leaves `scale_by_adam` and `optim/soap.py`
    untouched, and satisfies wrapper signature parity (without double-masking `adamw_hyperball`).
  - Default FP32-moment QAT `C-AdamW` plans retain single-tree factorized AdamW state while leaving `"quant.scale"` and
    `"quant.zero_point"` updates uncautious; multi-group QAT `C-AdamW` plans (e.g., BF16 moments or
    `freeze_after_steps`) match single-device reference updates and factorized QAT `C-AdamW` updates under both
    `GradientPolicy(axis_name="tp")` and `GradientPolicy(axis_name="dp", replicated_axis_names="dp")`.
  - Invalid configurations fail fast with `ValueError` at construction/compile time (pointing SOAP users to
    `SOAPConfig(caution=True)`). Strict restore of `2.x` checkpoints succeeds with `caution=False`.

### CUJ 5: Quantized Closure Warning, 0-Child PyTree Checkpointing, and Tier-2 Standalone Workflow

- **Given**: (a) A quantized Meristax plan (INT4/FP8/FP4 QLoRA, FP32-scale QAT, or `_FixedCodes` `E2E-QP`) vs. an
  unquantized dense `FourierFTLinear` plan (`int32` `frequency_indices` in `plan.frozen`); (b) a model/state tree
  containing 0-child `lignax.DynamicQuantizer`, `eqx.nn.Identity`, or a custom non-dataclass 0-child
  `register_pytree_node` class alongside a `2.x` checkpoint containing `eqx.nn.Identity`; and (c) a Tier-2 pure-JAX
  researcher combining `lignax.partition`, `lignax.decay_mask(..., decay_latent=False)`, `auxinax.adamw`,
  `lignax.clip_latent(trainable, frozen)`, and `lignax.quantized_codes` -> `lignax.grid_flip_fraction`.
- **When**: The caller builds a plan-closing step (`make_meristax_update_step` or any `make_plan_*_step` / plan-bound
  SAM builder), saves and restores array checkpoints, and runs a donated standalone Tier-2 training step.
- **Then**:
  - Plan-closing step builders emit a `UserWarning` attributed to the caller's frame naming `make_finetune_update_step`
    (with its `init_finetune_step_state` / `loss_fn` / `step(trainable, step_state, plan.frozen, ...)` signature) on all
    `lignax`-backed quantized `plan.frozen` payloads with zero eager imports and zero false warnings on dense
    `FourierFTLinear` or non-`lignax` weight wrappers.
  - `save_array_state_checkpoint` and `load_array_state_checkpoint` round-trip `lignax.DynamicQuantizer`,
    `eqx.nn.Identity`, and custom non-dataclass 0-child registered PyTrees without `TypeError`, and restore `2.x`
    checkpoints containing `eqx.nn.Identity` under strict schema matching.
  - Standalone Tier-2 updates clip latent weights and compute bin-flip fractions without `donate_argnums` errors, while
    `import auxinax` keeps `lignax`, `meristax`, and `equinox` unloaded.

## Technical Plan (Architecture)

### System Overview and Data Flow

Spec `02` extends Spec `01` across five areas inside `auxinax` while keeping `import auxinax` and wheel dependencies
free of `lignax`, `meristax`, and `equinox` (the diagram below depicts the primary training and evaluation data flow
across areas 1–3; areas 4 and 5 cover step-closure warnings and array-checkpoint schema encoding):

```text
                       lignax >= 0.1.2 (external contract)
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

To eliminate closed-over FP32 blockwise scale XLA constants (0.88–17.5 GB across 7B–70B models; see Problem #1) and
enable `shard_map` without breaking Spec `01`'s unary `project_params_fn: (Trainable) -> Trainable` contract, Spec `02`
adds an explicit, opt-in 2-argument projection mode governed by `project_params_takes_frozen: bool = False`. A single
shared validator (`_validate_projection_mode` in `utils.py`) enforces `type(project_params_takes_frozen) is bool`
(`TypeError`) and rejects `project_params_takes_frozen=True` when `project_params_fn is None` (`ValueError`) across all
six entry points (`compile_optimizer`, `OptimizerBundle`, `schedule_free`, `schedule_free_eval_params`,
`wrap_with_averaging`, and `make_averaging_eval_fn`).

#### 1.1 Projection Validator, Typing, and Sentinel Contract (`utils.py`)

- Define shared `ProjectParamsFn = Callable[[Any], Any] | Callable[[Any, Any], Any]`, private `_UNSET = object()`,
  `_validate_projection_mode`, and package-root `_AUXINAX_SKIP_FILE_PREFIXES` (trailing `os.sep` over deduplicated
  `abspath`/`realpath` so Python 3.12+ `warnings.warn(..., skip_file_prefixes=...)` attributes warnings from both
  `auxinax.finetune` and `auxinax.integrations` directly to external callers).
- Extend `_apply_validated_projection(project_fn, candidate, *, caller, frozen=_UNSET, takes_frozen=False)` so
  `takes_frozen=False` calls `project_fn(candidate)` and `takes_frozen=True` raises `ValueError` naming `caller` when
  `frozen is _UNSET` (distinguishing omitted `frozen` from valid explicit `frozen=None` on all-trainable plans) or
  invokes `project_fn(candidate, frozen)` positionally while preserving all Spec `01` trace-time structural, shape,
  dtype, runtime finiteness, and sharding checks.

#### 1.2 `OptimizerBundle` Update Gating, Evaluation Typing, and Manifest Metadata (`finetune/config.py`, `finetune/builders.py`)

- Define `_UnaryEvalFn`, `_FrozenEvalFn`, and `EvalFn = _UnaryEvalFn | _FrozenEvalFn` in `finetune/config.py` (imported
  by `finetune/averaging.py`, keeping the `averaging.py -> config.py` import graph acyclic) so `OptimizerBundle.eval_fn`
  passes `ty check` without `Callable[..., Any]` while keeping custom 3-argument `EvalFn` implementations
  backward-compatible when `project_params_takes_frozen=False`.
- Add `project_params_takes_frozen: bool = False` to `compile_optimizer` and `OptimizerBundle` (enforcing
  `_validate_projection_mode` in both).
- Record `"project_params_takes_frozen": self.project_params_takes_frozen` in `OptimizerBundle.manifest()` as
  **informational metadata** (omitted from `_OPTIONAL_COMPATIBILITY_DEFAULTS` strict gating in
  `finetune/serialization.py`): because `project_params_takes_frozen` changes only how `frozen` is passed rather than
  optimizer state layout or projection math, unary-closure QAT checkpoints resume under dynamic-`frozen`
  `lignax.clip_latent` while `"has_project_params_fn"` continues guarding omitted projection.
- **`OptimizerBundle.update` (and delegating `update_with_status`):** Always pop `"frozen"` at entry. Forward it to
  `self.tx.update` **only** when `self.project_params_takes_frozen` is `True` and averaging (`ema`/`swa`) or
  `"schedule_free"` is active (raising `ValueError` if omitted), and discard it otherwise—preventing unexpected extra
  arguments from reaching non-averaging / non-Schedule-Free inner transforms while letting custom loops pass `frozen=`
  uniformly.
- **`OptimizerBundle.apply_updates` and `OptimizerBundle.eval_params`:**
  - `apply_updates(..., *, frozen=_UNSET)` threads `frozen` and `takes_frozen=self.project_params_takes_frozen` into
    `_apply_validated_projection` when `project_params_fn` is set and `"schedule_free" not in self.eval_views` (and
    ignores `frozen` when Schedule-Free already projected during `update`).
  - `eval_params(..., *, view=None, frozen=_UNSET)` resolves `resolved_view` and returns `params` verbatim when
    `resolved_view == "optimizer"` **before** invoking `self.eval_fn` (never requiring `frozen` for the live optimizer
    view). For all other views, it forwards `frozen=frozen` into `self.eval_fn` only when
    `self.project_params_takes_frozen` is `True`.

#### 1.3 `EMA`/`SWA`, `Schedule-Free`, and `bind_evaluation_view` Threading (`schedules/schedulefree.py`, `finetune/averaging.py`, `finetune/evaluation.py`, `finetune/builders.py`)

- **`schedules/schedulefree.py`:** Rename Spec `01`'s unreleased `3.0.0` `project_fn` parameter to `project_params_fn`
  on `schedule_free` and `schedule_free_eval_params`, add `project_params_takes_frozen: bool = False` (validated at
  entry via `_validate_projection_mode`), consume `"frozen"` locally in `schedule_free` (never leaking it to
  `base_optimizer.update`), and accept keyword-only `frozen=_UNSET` on `schedule_free_eval_params` (ignored when
  `project_params_fn is None`).
- **`finetune/averaging.py` and `finetune/builders.py`:** Add `project_params_takes_frozen: bool = False` across
  `_build_averaging`, `wrap_with_averaging`, `make_averaging_eval_fn`, and `_schedule_free_eval_params` (validating at
  entry before any disabled-averaging early return). `wrap_with_averaging` pops `"frozen"`, checks for
  `ScheduleFreeState` before calling `tx.update` (forwarding `frozen` only when Schedule-Free and
  `project_params_takes_frozen` are both active, raising `ValueError` if omitted), skips duplicate projection on
  `next_params` when Schedule-Free already projected, and threads `frozen` into `_averaging_source_params` ->
  `source_eval_fn` and `make_averaging_eval_fn`'s `"ema"` / `"swa"` / delegated views strictly when
  `project_params_takes_frozen=True`.
- **`finetune/evaluation.py`:** `bind_evaluation_view` calls
  `bundle.eval_params(trainable, state, view=view, frozen=plan.frozen)`.

#### 1.4 Step Builders and Stage-Migration Safeguards (`finetune/step.py`, `finetune/state_migration.py`)

- **Composite step plumbing (`make_finetune_update_step`, `make_finetune_sam_step`):** Gate dynamic `frozen` extraction
  with internal `takes_frozen_arg=True` on the two composite builders (extracting `frozen` from the leading positional
  loss arg while keeping `*args` intact for `_partitioned_loss`, leaving unpacked builders where index 0 is batch data
  unaffected) and pass `frozen=frozen` into `_commit_update` -> `optimizer.update` (when `project_params_takes_frozen`)
  and `_apply_parameter_updates` -> `optimizer.apply_updates`.
- **Fail-fast build-time guard on the 12 non-composite parameter-updating step builders:** `_require_unary_projection`
  raises `ValueError` at build time whenever `optimizer.project_params_takes_frozen` is `True` across all 12
  non-composite builders (`make_update_step`, `make_plan_update_step`, `make_master_update_step`,
  `make_plan_master_update_step`, `make_loss_scaled_master_update_step`, `make_plan_loss_scaled_master_update_step`,
  `make_stateful_loss_scaled_master_update_step`, `make_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`,
  `make_accumulating_loss_bundle_update_step`, `make_sam_step`, `make_stateful_sam_step`), naming
  `make_finetune_update_step` and `make_finetune_sam_step`. Every plan-closing builder runs `_require_unary_projection`
  ahead of both `_check_direct_precision` and `_plan_loss` so no warning precedes the `ValueError`.
- **Stage-migration warning (`finetune/state_migration.py`):** After compilation and all strict compatibility checks
  succeed in `reconfigure_optimizer`, emit
  `warnings.warn(..., UserWarning, skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES)` whenever
  `old_bundle.project_params_fn is not None` and `new_bundle.project_params_fn is None`, or when both set
  `project_params_fn` and `old_bundle.project_params_takes_frozen != new_bundle.project_params_takes_frozen`. Both
  `reconfigure_optimizer` and delegating `transfer_optimizer_state` attribute the warning directly to the external
  caller without altering `OptimizerMigrationReport` or `StateTransferReport.exact`.

### 2. `adamw`-Scoped Cautious AdamW (`C-AdamW`) and `2.x` Checkpoint Compatibility

Spec `02` wires Liang et al.'s (`arXiv:2411.16085`) `C-AdamW` across standalone `auxinax.adamw` and `auxinax.finetune`
plain AdamW plans while preserving HeavyBall `signbit` parity in `optim/cautious.py` and leaving `scale_by_adam` and
`optim/soap.py` untouched.

#### 2.1 Standalone `auxinax.adamw` and Masked `cautious_preconditioner` (`optim/adam.py`, `optim/cautious.py`)

- **Masked `cautious_preconditioner` (`optim/cautious.py`):**
  - Add optional `mask: MaskOrFn = None` to `cautious_preconditioner(inner, *, partition_axis_names=None, mask=None)`,
    where `AxisName = str | tuple[str, ...]` (matching `utils.py`).
  - When `mask is None` (default), mask all active leaves via the existing unmasked path. When `mask is not None`, raise
    `ValueError` if a callable `mask` is invoked with `params is None`, resolve `mask` via `_resolve_mask`, and map each
    mask leaf over its matching prefix subtree:
    - `None` / `optax.MaskedNode` or static boolean `False` (including a callable `mask(params)` returning root `None`)
      returns `direction` verbatim at trace time with zero masking ops and zero `dist_reduce` collectives.
    - Static boolean `True` applies `_cautious_direction` across the subtree.
    - Traced 0-D boolean `jax.Array` selects between `_cautious_direction` and raw `direction` via `jnp.where` (leaving
      `None`/`MaskedNode` direction leaves untouched).
    - Any other mask leaf raises `ValueError`.
  - Reject complex `updates` and complex `direction` inside `update` alongside the existing `init` guard (because
    `jnp.signbit` is undefined on complex dtypes, catching e.g. `scale_by_adam(mu_dtype=jnp.complex64)` on real params).
  - Keep `jnp.signbit(gradient) == jnp.signbit(direction)` and `size / jnp.maximum(accepted, 1)` unchanged to preserve
    `tests/reference/cautious.json` HeavyBall parity. Under QAT's `ste_clipped` estimator (which zeroes gradients
    outside the quantization clipping range, emitting `+0.0`), positive momentum passes while negative momentum is
    masked out (see [Risks & Limits](#risks--limits)).
- **Standalone `adamw` (`optim/adam.py`):**
  - Keep `scale_by_adam` unchanged so `ScaleByAdamState`, Magma logic, and direct
    `cautious_preconditioner(scale_by_adam(...))` compositions remain intact.
  - Extend `adamw(...)` with keyword-only `caution: bool = False` (`TypeError` if not `bool`) and
    `partition_axis_names: AxisName | None = None`:
    - When `caution=True`: reject `use_magma=True` (`ValueError`: Magma applies momentum-aligned blockwise masking with
      fused pre-Magma weight decay and has no cautious reference composition), reject `axis_name is not None`
      (`ValueError`: `adamw`'s `axis_name` serves Magma only and is otherwise ignored; `shard_map` callers must pass
      `partition_axis_names`), and reject complex `mu_dtype` (`ValueError`). Wrap `scale_by_adam(...)` in
      `cautious_preconditioner(..., partition_axis_names=partition_axis_names)` prior to decoupled weight decay and
      learning-rate scaling. Because `cautious_preconditioner` owns no state, `ScaleByAdamState` layout and
      `state_migration.py` compatibility remain unchanged from standard `adamw`.
    - When `caution=False`: reject `partition_axis_names is not None` (`ValueError`) so unused sharding axes are never
      silently ignored.
- **Wrapper signature parity (`tests/compat/test_optimizer_signatures.py`) and `optim/soap.py`:**
  - Exclude `{"partition_axis_names"}` on `adamw_hyperball` (its existing tangent-space `caution` and `axis_name` route
    exclusively to `apply_hyperball`, never enabling inner `adamw` caution), and exclude
    `{"caution", "partition_axis_names"}` on `soda_adam` (matching its existing `_MAGMA` exclusion) and
    `schedule_free_adam` (replaces momentum with default `b1=0.0`, where cautious masking is a no-op).
  - Leave `optim/soap.py` unchanged: `soap` runs under `@auto_partition_matrix_update` (`jax.sharding.auto_axes`) over
    global GSPMD arrays where `jnp.sum(keep)` already reduces globally and `lax.psum` without a `shard_map` axis binding
    raises `NameError: unbound axis name`.

#### 2.2 Plan-Compiled `C-AdamW` (`finetune/config.py`, `finetune/builders.py`, `finetune/serialization.py`)

- Add `caution: bool = False` to `OptimizerConfig` (serialized in `to_dict()`, defaulted to `False` in `from_dict()`).
  In `OptimizerConfig.__post_init__`, validate `type(self.caution) is bool` (`TypeError`),
  `not (self.caution and self.use_magma)` (`ValueError`), and `not (self.caution and self.name != "adamw")`
  (`ValueError`, pointing SOAP users to `SOAPConfig(caution=True)`). Because `compile_optimizer` rewrites
  `optimizer.name` via `dataclasses.replace` for non-`"adamw"` methods and `state_quantization.enabled`
  (`"adamw" -> "adamw8"`), `__post_init__` rejects `OptimizerConfig(caution=True)` across all 17 non-`"adamw"` families.
- In `compile_optimizer`:
  - Reject complex trainable plans whenever `family != "adamw" or optimizer.caution`, and reject complex
    `precision.moment_dtype` (`ValueError`) whenever `optimizer.caution` is `True`.
  - **Preserving factorized AdamW (`_FactorizedAdamWState`) with quantizer-parameter exclusion:** All
    `QUANT_PARAM_TERMS` (`{"quant.scale", "quant.zero_point"}`) groups are unconditionally excluded from cautious
    masking—scalar per-tensor scales would otherwise suffer `0/1` step drops on sign disagreement, and
    per-channel/blockwise scales would couple independent channel/block steps through one shared
    `size / max(accepted, 1)` factor.
    - Keep `_can_use_factorized_adamw` unchanged (returning `True` for FP32-moment QAT `C-AdamW` plans without
      `freeze_after_steps`), avoiding $O(G \times L)$ `MultiTransformState` skeleton overhead ($G$ groups, $L$ leaves)
      on multi-layer layer-wise learning-rate decay (LLRD) models and keeping `StateTransferReport.same_layout` intact
      for `EMA`/`SWA` preservation when toggling `caution` across stages. `_build_factorized_adamw_transform` wraps
      `scale_by_adam` in `cautious_preconditioner` with `partition_axis_names=gradient_policy.resolve_partition_axes()`
      and a static boolean `caution_mask` excluding `group_forces_fp32_moments` groups (with `None` labels preserved as
      `None`).
    - On the `multi_transform` path (used when `precision.moment_dtype != float32` or `freeze_after_steps` is set),
      `_adamw_for_group` enables `caution` and `partition_axis_names` only on non-quantizer groups and forwards
      `axis_name` only when `optimizer.use_magma` is `True`.
  - Expose `caution: bool = False` on `adamw_from_plan` and `qat_adamw`.
- **`2.x` Checkpoint Compatibility (`finetune/config.py`, `finetune/serialization.py`):**
  - Define `_OPTIMIZER_FIELDS_ADDED_IN_3_0 = {"caution": False}` next to `OptimizerConfig` in `finetune/config.py`
    (matching `_PRECISION_FIELDS_ADDED_IN_1_3` and `_SCHEDULE_FIELDS_ADDED_AFTER_1_4`), import it in
    `finetune/serialization.py`, and backfill missing keys into `view["optimizer_config"]` inside `_compatibility_view`
    prior to the `kron` `"b1"` normalization block. Strict restore of `2.x` checkpoints succeeds when `caution=False`
    and rejects mismatched `caution=True` vs. `False`.

### 3. `GroupRule.terms_any`, `GroupRule.forbidden`, and QAT / `E2E-QP` Recipes

Spec `01` already defines `QUANT_PARAM_TERMS = frozenset({"quant.scale", "quant.zero_point"})` and
`QUANT_LATENT_TERMS = frozenset({"quant.latent", "latent_weight"})` in `finetune/groups.py`.

#### 3.1 Multi-Term Matching, Forbidden Guards, and Input Validation (`finetune/config.py`, `finetune/groups.py`)

- Add two fields to `GroupRule` (in-memory rule config only, not serialized in checkpoint manifests):
  - `terms_any: tuple[str, ...] = ()`: must be a `tuple` (`TypeError`) of non-empty, non-whitespace strings
    (`ValueError`), mutually exclusive with scalar `role` and `tag` (`ValueError`).
  - `forbidden: bool = False`: must be `bool` (`TypeError`), mutually exclusive with `required=True` and all six
    non-default modifier fields (`lr_multiplier != 1.0`, `weight_decay`, `weight_decay_value`, `optimizer`,
    `freeze_after_steps`, `freeze_after_fraction`) (`ValueError`); `name` and `priority` remain allowed.
  - Tighten `GroupRule.__post_init__` to reject `bool`, non-`Real`, `nan`, `inf`, and non-positive values on
    `lr_multiplier` (`ValueError`).
- Update `matches_rule` (`finetune/groups.py`) to match `rule.terms_any` case-insensitively against a group's role and
  tags, and tighten `_is_quantizer_specific_rule` to return `True` for `terms_any` **if and only if** every term is in
  `QUANT_PARAM_TERMS`—preventing mixed rules like `terms_any=("backbone", "quant.scale")` from overriding quantizer
  defaults while recognizing `terms_any=("quant.scale", "quant.zero_point")`.
- **Automatic compile-time `forbidden` enforcement in `compile_groups`:** Alongside the existing `rule.required` check,
  if a forbidden rule matches any active group (`group.leaf_count > 0`), raise `ValueError` naming the rule and matched
  group labels. Exclude forbidden rules from per-group `matched` (so empty groups under `allow_empty_groups=True` never
  record forbidden names in `CompiledGroup.matched_rule_names`), and skip forbidden rules in `unmatched_rule_warnings`.

#### 3.2 Zero-Optional-Dependency QAT and `E2E-QP` Recipes (`finetune/recipes.py`)

All three new helpers live in `finetune/recipes.py` (re-exported in `auxinax.finetune.__all__`), staying
plan-independent and consistent with existing recipes (`full_ft_adamw`, `head_backbone_adamw`, `lora_adamw`,
`bitfit_adamw`). In `compile_groups`, higher integer `GroupRule.priority` overrides lower priority while equal
priorities raise a conflict `ValueError`; Auxinax's built-in `no_decay_rules` uses `priority=1` so zero-decay overrides
take precedence over `priority=0` backbone/head rules. To support QLoRA + learned-scale composition cleanly,
`lora_adamw` also gains a backward-compatible keyword-only `eps: float = 1e-6` parameter matching `head_backbone_adamw`.

1. **`qat_group_rules(...) -> tuple[GroupRule, ...]`:**
   - Signature:
     `qat_group_rules(*, latent_weight_decay: float | None = 0.0, scale_lr_multiplier: float = 1.0, zero_point_lr_multiplier: float | None = None, freeze_scales_after_steps: int | None = None, freeze_scales_after_fraction: float | None = None, priority: int = 1) -> tuple[GroupRule, ...]`.
   - Validates all numeric and integer arguments at entry (rejecting `bool`, non-finite, out-of-range, and mutually
     exclusive freeze-horizon values with `ValueError` regardless of which rules are conditionally emitted).
   - **Latent decay rule (ParetoQ, `arXiv:2502.02631`):** When `latent_weight_decay is not None`, emits
     `GroupRule(terms_any=("quant.latent", "latent_weight"), weight_decay_value=float(latent_weight_decay), priority=priority, name="qat:latent_decay")`.
     Default `priority=1` matches `no_decay_rules(priority=1)`, avoiding conflicts with `head_backbone_adamw`'s
     `priority=0` head rule. Passing `latent_weight_decay=None` omits the rule for QLoRA + learned-scales plans.
   - **Scale and zero-point LR / cooldown freeze rules (LSQ / LSQ+, `arXiv:1902.08153`, `arXiv:2004.09576`):**
     - When effective zero-point LR equals `scale_lr_multiplier`: if `scale_lr_multiplier != 1.0` or a freeze horizon is
       set, emits one joint rule
       `GroupRule(terms_any=("quant.scale", "quant.zero_point"), ..., priority=priority, name="qat:quant_params")`,
       producing zero `unmatched_rule_warnings` on symmetric QAT plans lacking `"quant.zero_point"` and omitting no-op
       rules on static-scale QAT.
     - When effective zero-point LR differs from `scale_lr_multiplier`: emits separate `terms_any=("quant.scale",)`
       (`name="qat:quant.scale"`, `priority=priority`) and/or `terms_any=("quant.zero_point",)`
       (`name="qat:quant.zero_point"`, `priority=priority`) rules only for the side(s) whose multiplier `!= 1.0` or when
       a freeze horizon is set.
1. **`qat_adamw(...) -> FineTuneOptimizerRecipe`:**
   - Signature:
     `qat_adamw(*, total_steps: int | None = None, base_lr: float = 1e-4, weight_decay: float = 0.05, eps: float = 1e-8, caution: bool = False, latent_weight_decay: float | None = 0.0, scale_lr_multiplier: float = 1.0, zero_point_lr_multiplier: float | None = None, freeze_scales_after_steps: int | None = None, freeze_scales_after_fraction: float | None = None) -> FineTuneOptimizerRecipe`.
   - Validates all numeric/integer inputs at entry (`ValueError`, rejecting `bool`) and `type(caution) is bool`
     (`TypeError`), defaults `eps=1e-8` (avoiding Adam denominator damping when LSQ's $1/\sqrt{N \cdot Q_P}$ scaling
     pushes $\sqrt{\hat{v}_t} \lesssim 10^{-6}$), and uses
     `ScheduleConfig(kind="warmup_cosine", total_steps=total_steps)`. Callers combining extra rules pass
     `group_rules=(*recipe.group_rules, ...)` or compose `qat_group_rules(priority=...)` with
     `head_backbone_adamw(..., eps=1e-8)` or `lora_adamw(..., eps=1e-8)`.
1. **`qat_scale_only_adamw(...) -> FineTuneOptimizerRecipe` (`EfficientQAT E2E-QP`, `arXiv:2407.11062`):**
   - Signature:
     `qat_scale_only_adamw(*, total_steps: int | None = None, base_lr: float = 5e-5, eps: float = 1e-8, zero_point_lr_multiplier: float | None = None) -> FineTuneOptimizerRecipe`.
   - Validates all numeric/integer inputs at entry (`ValueError`, rejecting `bool`), defaults `eps=1e-8`, and returns
     `FineTuneOptimizerRecipe` with `OptimizerConfig(base_lr=base_lr, weight_decay=0.0, eps=eps, caution=False)`
     (`caution` fixed to `False`), `ScheduleConfig(kind="warmup_cosine", total_steps=total_steps)`,
     `PrecisionConfig(moment_dtype=jnp.float32)`, and two default structural rules (plus an optional
     `GroupRule(terms_any=("quant.zero_point",), lr_multiplier=float(zero_point_lr_multiplier), priority=1, name="qat_scale_only:quant.zero_point")`
     when `zero_point_lr_multiplier not in (None, 1.0)` for `prepare_fixed_codes(..., train_zero_points=True)`):
     - `GroupRule(terms_any=("quant.scale",), required=True, name="qat_scale_only:quant.scale")` (matches both tag-based
       Meristax plans and role-only plans);
     - `GroupRule(terms_any=("quant.latent", "latent_weight"), forbidden=True, name="qat_scale_only:forbid_latent")`
       (rejects trainable `FakeQuantized` latent weights at compile time while allowing valid
       `quant_scales_trainable_spec(train_head=..., train_norm=..., train_bias=...)` plans; note unquantized float
       layers on converted `_FixedCodes` models carry no latent tag and must still be excluded via
       `quant_scales_trainable_spec`).

### 4. Container-Aware Zero-Import Quantized Closure Warning (`finetune/step.py`)

- Add a private zero-import helper `_frozen_has_quantized_payload(frozen: Any) -> bool` in `finetune/step.py` using
  JAX's built-in single-pass `jax.tree_util.tree_leaves(frozen, is_leaf=_is_lignax_node)` (matching
  `serialization.py:_contains_state_type`), where `_is_lignax_node(node)` checks whether `type(node).__module__` is
  `"lignax"` or starts with `"lignax."`. It returns `True` if and only if any matched `lignax` node contains at least
  one concrete array leaf (`shape` and `dtype` attributes). This matches `lignax.QArray` (INT4/NF4/FP8/FP4),
  `StaticQuantizer`, `LearnedQuantizer`, frozen `FakeQuantized`, and Meristax `_FixedCodes` (through its `base: QArray`
  child, keeping Auxinax unaware of `_FixedCodes`) while skipping 0-array `DynamicQuantizer()`, dense
  `FourierFTLinear.frequency_indices` (`int32`), and non-`lignax` weight wrappers.
- Inside `_plan_loss(plan, loss_fn)` (keeping its existing 2-argument signature across all 7 `finetune/step.py` callers
  and delegating `integrations/meristax.py:make_meristax_update_step`), inspect `getattr(plan, "frozen", None)` and emit
  `warnings.warn(..., UserWarning, skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES)` only when
  `_frozen_has_quantized_payload` returns `True`. The warning advises switching to `make_finetune_update_step` /
  `make_finetune_sam_step` (naming `init_finetune_step_state(bundle, plan.trainable)`,
  `loss_fn(model, model_state, key, *batch) -> (loss, model_state)`, `step(trainable, step_state, plan.frozen, *batch)`,
  and `donate_argnums=(0, 1)`).
- Every plan-closing builder runs `_require_unary_projection(optimizer, caller)` ahead of both `_check_direct_precision`
  and `_plan_loss` so `ValueError` never emits a preceding `UserWarning`.

### 5. 0-Child Registered PyTree Checkpointing Fix and `2.x` Restore Compatibility (`finetune/_checkpoint_tree.py`)

- **Unified registered-PyTree branch in `describe_tree`:** Hoist a single registered-PyTree check directly ahead of the
  dataclass branch for non-type nodes outside `_FIELD_SCHEMA_DATACLASSES`: when `definition.node_data() is not None`
  (matching `encode_static` in `finetune/_fingerprint.py`), emit
  `{"kind": "registered_pytree", "type": _type_name(node), "children": [...]}`. This handles both 0-child and
  multi-child registered PyTrees—dataclass (`lignax.DynamicQuantizer`, `eqx.nn.Identity`) and non-dataclass
  (`register_pytree_node` classes)—in one branch, preventing `TypeError` on `QSpec.estimator` (`builtins.function`)
  while keeping schemas for multi-child PyTrees, plain dataclasses, and `_FIELD_SCHEMA_DATACLASSES` (`RNGStreams`,
  `StepCounters`) byte-identical.
- **Symmetric `2.x` restore compatibility in `match_tree_schema` and `restore_tree`:**
  - Because `2.x` serialized 0-child registered PyTree dataclasses such as `eqx.nn.Identity()` and static-only
    `eqx.Module` leaves as zero-array-leaf `"dataclass"` schemas, `match_tree_schema` checks a symmetric compatibility
    helper before the strict key-set comparison so a well-formed zero-array-leaf `"dataclass"` schema matches a 0-child
    `"registered_pytree"` schema of the same `"type"` in either argument order (`serialization.py` and
    `array_storage.py` pass `(actual, expected)` in opposite orders).
  - In `restore_tree`, when `kind == "dataclass"` targets a 0-child registered PyTree `template` outside
    `_FIELD_SCHEMA_DATACLASSES`, reconstruct via `definition.unflatten([])` directly rather than
    `dataclasses.replace(template, ...)` (avoiding failures on Equinox modules with custom `__init__` signatures or
    `init=False` fields). All reconstruction stays strictly bound to the caller-supplied local `template` without
    dynamically importing classes from checkpoint metadata.

### 6. Public API and Checkpoint Schema Summary

| Surface                                                                           | Change in Spec `02`                                                                                                                                                                        | `SCHEMA_VERSION` / `2.x` Compatibility                                                                                             |
| :-------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- |
| `auxinax.finetune.__all__` (`tests/compat/public_api_v3.json`)                    | Add 3 sorted exports: `qat_adamw`, `qat_group_rules`, `qat_scale_only_adamw`; add optional `eps: float = 1e-6` on `lora_adamw`                                                             | Additive `3.0.0` surface (`public_api_v2.json` unchanged)                                                                          |
| `utils.py`                                                                        | Add `ProjectParamsFn`, `_UNSET`, `_validate_projection_mode`, `_AUXINAX_SKIP_FILE_PREFIXES`, and 2-arg support in `_apply_validated_projection`                                            | Internal helpers & shared type alias                                                                                               |
| `optim/cautious.py`, `optim/adam.py`                                              | Add optional `mask` and update-time complex guards on `cautious_preconditioner`; add keyword-only `caution` and `partition_axis_names` on `adamw`                                          | Unchanged `ScaleByAdamState` layout; signature exclusions updated for `adamw_hyperball`, `soda_adam`, `schedule_free_adam`         |
| `schedules/schedulefree.py`                                                       | Rename unreleased `project_fn` -> `project_params_fn`, add `project_params_takes_frozen: bool = False`, and thread dynamic `frozen` in `schedule_free` / `schedule_free_eval_params`       | Default-preserving when omitted                                                                                                    |
| `finetune/config.py`, `finetune/groups.py`, `finetune/serialization.py`           | Add `EvalFn` protocols, `OptimizerConfig.caution` + `_OPTIMIZER_FIELDS_ADDED_IN_3_0`, `GroupRule.terms_any` / `forbidden`, `OptimizerBundle.project_params_takes_frozen` + `frozen` gating | `SCHEMA_VERSION = 1`; missing-key `2.x` backfill before `kron` `"b1"` normalization; informational `"project_params_takes_frozen"` |
| `finetune/averaging.py`, `finetune/builders.py`, `finetune/evaluation.py`         | Thread dynamic `frozen` across averaging / `Schedule-Free` / `bind_evaluation_view`; add `adamw_from_plan(..., caution=...)`; preserve factorized QAT `C-AdamW` via masked caution         | Backward-compatible with custom 3-argument `EvalFn` implementations when `project_params_takes_frozen=False`                       |
| `finetune/step.py`, `finetune/state_migration.py`, `finetune/_checkpoint_tree.py` | Dynamic `frozen` composite steps, build-time guard on 12 non-composite builders, zero-import `lignax` & reconfiguration warnings, unified 0-child PyTree checkpointing & `2.x` restore     | Byte-identical `>=1`-child PyTree & plain-dataclass schemas; symmetric `2.x` 0-child PyTree restore; migration report unchanged    |
| `pyproject.toml`                                                                  | Pin `"lignax>=0.1.2,<0.2.0"` in PEP 735 `[dependency-groups].dev` only (Phase 5)                                                                                                           | `[project.dependencies]` and `[project.optional-dependencies]` unchanged (`jax` + `optax` base only)                               |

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
  Section 2.1).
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
  `grid_flip_fraction`, `partition`/`combine`) belongs once in upstream `lignax (>=0.1.2)`, while Auxinax threads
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
  `lignax >= 0.1.2`, `auxinax.integrations.lignax` has no remaining runtime code in Spec `02`.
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
- **HeavyBall `signbit(+0.0)` behavior under QAT `ste_clipped`:** Keeping `optim/cautious.py` unchanged preserves
  `tests/reference/cautious.json` HeavyBall parity, where exact `grad == +0.0` matches positive directions and masks out
  negative directions. Operators enabling `C-AdamW` under `ste_clipped` QAT must pair it with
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
- **Cross-repo `lignax 0.1.2` and `meristax` release sequencing:** Pinning `"lignax>=0.1.2,<0.2.0"` in
  `[dependency-groups].dev` requires publishing `lignax 0.1.2` to PyPI first because CI resolves gitignored `uv.lock`
  fresh against PyPI, and `E2E-QP` scale positivity relies on the companion `meristax` `_FixedCodes` positivity-floor
  update. Core zero-optional-dependency Auxinax code does not import either package at runtime, so Auxinax unit suites
  can be developed independently prior to updating the dev pin.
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
  `[dependency-groups].dev` (`lignax>=0.1.2,<0.2.0`, `meristax`, `equinox`) installed asserting none of `lignax`,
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
- **Backward Compatibility & CI Bounds:** Existing `2.x` and Spec `01` manifests and array checkpoints (including
  `eqx.nn.Identity` and static-only `eqx.Module` leaves) must restore under strict compatibility checks
  (`_OPTIMIZER_FIELDS_ADDED_IN_3_0 = {"caution": False}`, informational `"project_params_takes_frozen"`, symmetric
  `match_tree_schema` / `restore_tree` 0-child PyTree compatibility); `tests/compat/test_optimizer_signatures.py` and
  `tests/compat/test_public_imports.py` (checking `tests/compat/public_api_v3.json`) must pass; and all code must pass
  `ty check`, `ruff`, `mdformat`, `tests/test_docs_snippets.py`, and CI's `test-minimum` (`jax==0.11.1`,
  `optax==0.2.8`).

## Additional Resources

- [Spec 01: Quantization-Aware Parameter Routing, Wrapped-Layer Discovery, and Step Hooks](01-quantization-routing-and-steps.md)
- [Public Stability Policy](../stability.md) and [2.x Checkpoint Compatibility Guide](../finetuning/compatibility.md)
- [Adam and Cautious Optimizers Guide](../optimizers/adam.md) and
  [Pinned HeavyBall Cautious Trace](../../tests/reference/cautious.json)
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

- **Spec `03` (`03-low-precision-storage-and-codecs.md`):** Introduce `_LeafStorageSpec`, public immutable `StateCodec`
  / `EncodedStateLeaf`, innermost-axis `Companded` 8-bit EMA moments, non-QAT BF16 `Split` (`bf16+int8`) parameter
  residuals, PEP 562 lazy `auxinax.integrations`, `[project.optional-dependencies].lignax`, and
  `LignaxQSpecCodec(spec)`.
- **Direct latent-free grid parameter updates:** Plug `lignax.grids(model)` + `lignax.round_to` into Spec `03`'s
  `_LeafStorageSpec` projector slot once upstream `lignax` ships `grids()`.
- **Conditional `update_applied` gating for multi-microstep projection:** If profiling on large-`k` blockwise-FP32 QAT
  workloads shows significant HBM overhead from unconditional per-microstep projection, explore gating
  `project_params_fn` on `update_applied` without copying donated `trainable` buffers.
- **Optional Tier-2 `FineTunePlanProtocol` builder:** If demand emerges for running `auxinax.finetune` recipes directly
  on pure-JAX/Lignax trees without Meristax, add a `lignax_finetune_plan` adapter in `auxinax.integrations.lignax`
  alongside Spec `03`.

______________________________________________________________________

## Detailed Implementation Plan

Core zero-optional-dependency Auxinax deliverables (`C-AdamW`, `GroupRule.terms_any` / `GroupRule.forbidden`, QAT /
`E2E-QP` recipes, dynamic `frozen` projection, quantized-closure warnings, and 0-child registered-PyTree checkpointing)
can be implemented and unit-tested independently of upstream releases (Phases 1–4). Updating `[dependency-groups].dev`
to add `"lignax>=0.1.2,<0.2.0"` waits on publishing `lignax 0.1.2`; PyPI-resolved CI qualification waits on publishing
both `lignax 0.1.2` and the companion `meristax 3.0.0` release containing the `_FixedCodes` positivity floor (already
matched by `[dependency-groups].dev`'s `"meristax>=3.0.0,<4.0.0"` constraint). Phase 5 cross-repo integration tests and
`0.1.2`-dependent executable docs snippets can be qualified locally beforehand against editable checkouts in an isolated
virtual environment.

### External Interface Contracts (Upstream Prerequisites)

Auxinax Spec `02` relies on two external contracts owned and specified in their respective repositories (neither
`lignax` nor `meristax` is imported by base `auxinax` or `auxinax.finetune` runtime code):

1. **Upstream `lignax >= 0.1.2` (`<0.2.0` for `meristax` compatibility):**
   - `clip_latent(model, frozen=None, *, learned_margin_steps=0.5, return_metrics=False)` accepting `frozen` as the
     second positional-or-keyword parameter, preserving `model`'s exact `PyTreeDef` (`None` slots remain `None`) and
     input leaf dtypes (including FP32 `master_params` inside `compute_dtype="bfloat16"` `FakeQuantized`), skipping
     `QArray` and all-`None` skeletons, clamping scale-only nodes, and raising `PartitionedNodeError` if an active
     `FakeQuantized` with `weight is not None` still lacks a scale after splicing `frozen`.
   - Partition-safe `quantizer_health(model, frozen=None, *, partition_axes=None)`, deterministic
     `quantized_codes(model, frozen=None)`, streaming 2-point
     `grid_flip_fraction(before, after, frozen=None, *, partition_axes=None)` (accepting full/partitioned trees or
     pre-extracted code dicts for `donate_argnums` safety), pure-JAX `partition`/`combine`, and
     `decay_mask(model, *, min_ndim=2, decay_latent=True)` for Tier-1 integration tests and Tier-1/Tier-2 executable
     docs snippets.
1. **Upstream `meristax >= 3.0.0` (`<4.0.0`, companion unreleased `3.0.0` `_FixedCodes` positivity floor):**
   - Positive lower-bound clamping in `_FixedCodes.dequantize()` (with non-zero recovery gradient below the floor) and
     hard lower-bound clamping in `_FixedCodes.freeze()` so `E2E-QP` scale tuning never produces non-positive
     dequantization scales.

### Incremental Phasing & Checkpoints

Execute the 18 target items in five independently verifiable phases, keeping all coupled callers and callees within the
same phase so each phase builds, passes `ruff` / `ty check`, and passes its checkpoint tests. Isolating Phase 5 prevents
breaking `uv run pytest` and `tests/test_docs_snippets.py` while `[dependency-groups].dev` resolves `meristax`'s
transitive `lignax < 0.1.2` (because `tests/test_docs_snippets.py` gates `docs-test:requires=lignax` on
`find_spec("lignax") is not None` without version checks):

| Phase   | Included Items                       | Scope                                                                                                                                                                                                                                  | Phase Checkpoint                                                                                                                                                                                                                                         |
| :------ | :----------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Phase 1 | Items 1–3, 17                        | Shared projection/warning helpers (`utils.py`), masked `cautious_preconditioner`, standalone `C-AdamW`                                                                                                                                 | Focused `test_optimizer_signatures.py`, `test_adam.py`, 4-device `test_multidevice_cpu.py`, `ruff`, `ty check`                                                                                                                                           |
| Phase 2 | Items 5a, 6–7, 10a, 13–15, 17        | `OptimizerConfig.caution`, `GroupRule.terms_any`/`forbidden`, QAT/`E2E-QP` recipes, plan-compiled QAT `C-AdamW`, `2.x` manifest backfill & 0-child registered-PyTree checkpointing, `public_api_v3.json`                               | Focused `tests/compat`, `test_groups.py`, `test_recipes.py`, `test_quant_routing.py`, `test_serialization.py`, 4-device `test_multidevice_cpu.py` & `test_array_storage.py`, `ruff`, `ty check`                                                          |
| Phase 3 | Items 4, 5b, 8–9, 10b, 11–12, 17     | Atomic dynamic-`frozen` projection (`schedule_free` / `schedule_free_eval_params`, `EvalFn`, `OptimizerBundle`, `averaging.py`, `builders.py`, `evaluation.py`, `step.py`), quantized-closure & reconfiguration warnings               | Focused `test_schedulefree.py`, `test_projection_and_eval_views.py`, `test_stateful_step.py`, `test_stateful_sam_step.py`, `test_serialization.py`, `test_state_migration.py`, `test_optimizer_performance.py`, base import firewall, `ruff`, `ty check` |
| Phase 4 | Item 18 (Phase 4)                    | Spec `01` reconciliation, per-directory `EGM.md` contracts, and core user docs updates (excluding `lignax >= 0.1.2` executable snippets)                                                                                               | `ruff format --check .`, `mdformat --check --wrap 120`, `uv run pytest tests/test_docs_snippets.py -q`, `uv run pytest`                                                                                                                                  |
| Phase 5 | Items 16, 17 (Phase 5), 18 (Phase 5) | `pyproject.toml` `[dependency-groups].dev` pin (`"lignax>=0.1.2,<0.2.0"`), Tier-1 `lignax >= 0.1.2` / `meristax >= 3.0.0` integration tests, `0.1.2`-dependent executable docs snippets, Spec `02` & `SITEMAP.md` `Implemented` status | Isolated local-checkout venv (`LIGNAX_DIR` / `MERISTAX_DIR`), post-publish `test_public_imports.py` + `test_meristax_integration.py` + `tests/integrations` + `test_docs_snippets.py`, minimum-bounds CI parity                                          |

### Target Files to Modify in `auxinax`

#### 1. [src/auxinax/utils.py](../../src/auxinax/utils.py) (Modify — Phase 1)

- **Type / Scope:** Shared projection validator, warning-frame prefix constant, and type alias.
- **Proposed Changes:**
  - Add `import os`.
  - Define `ProjectParamsFn = Callable[[Any], Any] | Callable[[Any, Any], Any]` and private `_UNSET = object()`.
  - Define
    `_AUXINAX_SKIP_FILE_PREFIXES = tuple(dict.fromkeys((os.path.dirname(os.path.abspath(__file__)) + os.sep, os.path.dirname(os.path.realpath(__file__)) + os.sep)))`
    resolving to the `src/auxinax/` package root so `warnings.warn(..., skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES)`
    skips both `src/auxinax/finetune/*` and `src/auxinax/integrations/meristax.py`, handles symlinked editable
    checkouts, and avoids matching sibling `auxinax*` directories.
  - Define
    `_validate_projection_mode(project_params_fn: ProjectParamsFn | None, project_params_takes_frozen: bool, *, caller: str) -> None`
    raising `TypeError` if `type(project_params_takes_frozen) is not bool` and `ValueError` if
    `project_params_takes_frozen and project_params_fn is None`.
  - Extend
    `_apply_validated_projection(project_fn: ProjectParamsFn, candidate: Any, *, caller: str, frozen: Any = _UNSET, takes_frozen: bool = False) -> Any`:
    - When `takes_frozen` is `True`: raise `ValueError` naming `caller` if `frozen is _UNSET`; otherwise invoke
      `cast(Callable[[Any, Any], Any], project_fn)(candidate, frozen)` positionally.
    - When `takes_frozen` is `False`: invoke `cast(Callable[[Any], Any], project_fn)(candidate)`.
    - Preserve all Spec `01` trace-time structural, shape, dtype, runtime finiteness, and sharding checks.
- **Rationale:** Centralizes fail-closed projection validation, external-frame warning attribution, and callable
  annotations compatible with `ty check` across `config.py`, `averaging.py`, `builders.py`, `schedulefree.py`,
  `step.py`, and `state_migration.py`.

#### 2. [src/auxinax/optim/cautious.py](../../src/auxinax/optim/cautious.py) (Modify — Phase 1)

- **Type / Scope:** Cautious preconditioner wrapper.
- **Proposed Changes:**
  - Add `import numpy as np` and import `MaskOrFn`, `_is_mask_callable`, and `_resolve_mask` from `auxinax.utils`.
  - Add optional keyword-only `mask: MaskOrFn = None` to
    `cautious_preconditioner(inner, *, partition_axis_names=None, mask=None)`.
  - Inside the update function returned by `cautious_preconditioner`:
    - Call `_reject_complex_tree(updates, "Cautious preconditioning")` and
      `_reject_complex_tree(direction, "Cautious preconditioning")` before masking.
    - When `mask is None`: run the existing unmasked
      `jax.tree.map(lambda g, d: _cautious_direction(g, d, partition_axis_names), updates, direction, is_leaf=_is_aux_leaf)`
      path.
    - When `mask is not None`: if `_is_mask_callable(mask) and params is None`, raise `ValueError`; resolve
      `resolved_mask = _resolve_mask(mask, params)` (a callable `mask(params)` returning root `None` skips the entire
      tree under the `None` leaf rule below); map a two-level
      `jax.tree.map(..., resolved_mask, updates, direction, is_leaf=_is_aux_leaf)` where each mask leaf `m` governs its
      `(g_sub, d_sub)` prefix subtree:
      - `_is_aux_leaf(m)` (`None` / `optax.MaskedNode`) or (`isinstance(m, (bool, np.bool_))` and `not bool(m)`): return
        `d_sub` verbatim at trace time with zero ops and zero `dist_reduce` collectives.
      - `isinstance(m, (bool, np.bool_))` and `bool(m)`: map `_cautious_direction(g, d, partition_axis_names)` over
        `(g_sub, d_sub)` with `is_leaf=_is_aux_leaf`.
      - `isinstance(m, jax.Array)` with `m.ndim == 0 and m.dtype == jnp.bool_`: map
        `lambda g, d: d if _is_aux_leaf(d) else jnp.where(m, _cautious_direction(g, d, partition_axis_names), d)` over
        `(g_sub, d_sub)` with `is_leaf=_is_aux_leaf`.
      - Otherwise: raise `ValueError`.
    - Preserve `jnp.signbit(updates) == jnp.signbit(direction)` and `size / jnp.maximum(accepted, 1)`.
- **Rationale:** Enables single-tree `_FactorizedAdamWState` QAT `C-AdamW` without `MultiTransformState` expansion,
  supports Tier-2 standalone scale exclusion, fails fast before `jnp.signbit` (which is undefined on complex dtypes),
  and preserves `tests/reference/cautious.json` HeavyBall parity.

#### 3. [src/auxinax/optim/adam.py](../../src/auxinax/optim/adam.py) (Modify — Phase 1)

- **Type / Scope:** Standalone `adamw` optimizer (`scale_by_adam` unchanged).
- **Proposed Changes:** Import `AxisName` from `auxinax.utils` and `cautious_preconditioner` from
  `auxinax.optim.cautious`. Add keyword-only `caution: bool = False` and `partition_axis_names: AxisName | None = None`
  to `adamw`. Validate `type(caution) is bool` (`TypeError`). When `caution=True`, reject `use_magma=True`,
  `axis_name is not None`, and complex `mu_dtype`
  (`mu_dtype is not None and jnp.issubdtype(jnp.dtype(utils.canonicalize_dtype(mu_dtype)), jnp.complexfloating)`) with
  `ValueError`, and wrap `scale_by_adam(...)` in
  `cautious_preconditioner(..., partition_axis_names=partition_axis_names)` prior to `optax.add_decayed_weights` and
  `optax.scale_by_learning_rate`. When `caution=False`, reject `partition_axis_names is not None` (`ValueError`).
- **Rationale:** Delivers standalone `C-AdamW` (`arXiv:2411.16085`) reusing `cautious_preconditioner` with an unchanged
  `ScaleByAdamState` layout and explicit `shard_map` axis validation.

#### 4. [src/auxinax/schedules/schedulefree.py](../../src/auxinax/schedules/schedulefree.py) (Modify — Phase 3)

- **Type / Scope:** Schedule-Free optimizer wrapper and evaluation-parameter resolver.
- **Proposed Changes:**
  - Import `ProjectParamsFn`, `_UNSET`, and `_validate_projection_mode` from `auxinax.utils`.
  - Rename Spec `01`'s unreleased `project_fn` parameter to `project_params_fn: ProjectParamsFn | None = None` on
    `schedule_free` and `schedule_free_eval_params`.
  - Add keyword-only `project_params_takes_frozen: bool = False` to `schedule_free`, validate at entry via
    `_validate_projection_mode(project_params_fn, project_params_takes_frozen, caller="schedule_free")`, add `"frozen"`
    to `wrapper_extra_arg_names`, and pass
    `frozen=extra_args.get("frozen", _UNSET), takes_frozen=project_params_takes_frozen` to `_apply_validated_projection`
    inside the update function returned by `schedule_free`.
  - Update `schedule_free_eval_params` to signature
    `schedule_free_eval_params(state, params, *, project_params_fn: ProjectParamsFn | None = None, project_params_takes_frozen: bool = False, frozen: Any = _UNSET)`,
    validating at entry via `_validate_projection_mode`, forwarding `frozen` and
    `takes_frozen=project_params_takes_frozen` to `_apply_validated_projection` when `project_params_fn is not None`,
    and ignoring `frozen` when `project_params_fn is None`.
- **Rationale:** Unifies projection parameter naming across `auxinax.schedules` and `auxinax.finetune` and threads
  dynamic `frozen` into Schedule-Free without leaking `"frozen"` into `base_optimizer.update`.

#### 5. [src/auxinax/finetune/config.py](../../src/auxinax/finetune/config.py) (Modify — Phase 2 & Phase 3)

- **Type / Scope:** Fine-tuning configuration dataclasses, `EvalFn` protocols, `2.x` backfill constant, and
  `OptimizerBundle`.
- **Proposed Changes:**
  - **Phase 2 (`OptimizerConfig` and `GroupRule`):**
    - **`OptimizerConfig`:** Add `caution: bool = False` (serialize in `to_dict`, default `False` in `from_dict`). In
      `__post_init__`, validate `type(self.caution) is bool` (`TypeError`), `not (self.caution and self.use_magma)`
      (`ValueError`), and `not (self.caution and self.name != "adamw")` (`ValueError`, naming `SOAPConfig(caution=True)`
      when `name == "soap"`). Define `_OPTIMIZER_FIELDS_ADDED_IN_3_0 = {"caution": False}` next to `OptimizerConfig`.
    - **`GroupRule`:** Add `terms_any: tuple[str, ...] = ()` and `forbidden: bool = False`. In `__post_init__`:
      - Validate `isinstance(self.terms_any, tuple)` (`TypeError`), non-blank string elements
        (`isinstance(t, str) and bool(t.strip())`, `ValueError`), and mutual exclusion of non-empty `terms_any` with
        `role is not None` or `tag is not None` (`ValueError`).
      - Validate `type(self.forbidden) is bool` (`TypeError`); when `forbidden=True`, reject `required=True` and any
        non-default modifier field (`lr_multiplier != 1.0`, `weight_decay is not None`,
        `weight_decay_value is not None`, `optimizer is not None`, `freeze_after_steps is not None`,
        `freeze_after_fraction is not None`) with `ValueError` (`name` and `priority` remain allowed).
      - Validate `lr_multiplier` is a finite positive non-`bool` `Real` (`ValueError`).
  - **Phase 3 (`EvalFn` protocols and `OptimizerBundle`):**
    - Import `Protocol` from `typing` and `ProjectParamsFn`, `_UNSET`, and `_validate_projection_mode` from
      `auxinax.utils`.
    - **Evaluation protocols:** Define `_UnaryEvalFn` (`(params: Any, state: optax.OptState | None, view: str) -> Any`),
      `_FrozenEvalFn` (`(params: Any, state: optax.OptState | None, view: str, *, frozen: Any = ...) -> Any`), and
      `EvalFn = _UnaryEvalFn | _FrozenEvalFn` in `config.py`.
    - **`OptimizerBundle`:**
      - Widen `project_params_fn: ProjectParamsFn | None = None` and `eval_fn: EvalFn | None = None`; add
        `project_params_takes_frozen: bool = False` and add `__post_init__` calling
        `_validate_projection_mode(self.project_params_fn, self.project_params_takes_frozen, caller="OptimizerBundle")`.
      - Emit informational `"project_params_takes_frozen": self.project_params_takes_frozen` in `manifest()`.
      - In `OptimizerBundle.update` (covering `update_with_status` via delegation): pop
        `frozen = extra_args.pop("frozen", _UNSET)`; compute
        `needs_frozen = self.project_params_takes_frozen and (self.ema_config.enabled or self.swa_config.enabled or "schedule_free" in self.eval_views)`
        (without importing from `averaging.py`); if `needs_frozen`, raise `ValueError` when `frozen is _UNSET`, else set
        `extra_args["frozen"] = frozen`; otherwise discard `frozen`.
      - In `OptimizerBundle.apply_updates(..., *, key=None, stochastic=None, frozen: Any = _UNSET)`: inside
        `if self.project_params_fn is not None and "schedule_free" not in self.eval_views:`, pass
        `frozen=frozen, takes_frozen=self.project_params_takes_frozen` to `_apply_validated_projection`; ignore `frozen`
        when `"schedule_free" in self.eval_views`.
      - In `OptimizerBundle.eval_params(..., *, view: str | None = None, frozen: Any = _UNSET)`: resolve
        `resolved_view = self.default_eval_view if view is None else view`, and check
        `if resolved_view == "optimizer": return params` **ahead of** `if self.eval_fn is not None:`. When
        `self.eval_fn is not None`, call
        `cast(_FrozenEvalFn, self.eval_fn)(params, state, resolved_view, frozen=frozen)` if
        `self.project_params_takes_frozen` is `True`, else call
        `cast(_UnaryEvalFn, self.eval_fn)(params, state, resolved_view)`.
- **Rationale:** Fails fast on invalid configuration values at construction, places the `2.x` backfill constant next to
  `OptimizerConfig`, keeps the `averaging.py -> config.py` import graph acyclic, passes `ty check`, and keeps custom
  3-argument `EvalFn` implementations backward-compatible.

#### 6. [src/auxinax/finetune/groups.py](../../src/auxinax/finetune/groups.py) (Modify — Phase 2)

- **Type / Scope:** Parameter-group rule matcher, specificity gate, and forbidden-group enforcement.
- **Proposed Changes:**
  - Extend `matches_rule` so non-empty `rule.terms_any` calls
    `_group_matches_terms(group, frozenset(t.lower() for t in rule.terms_any))` (pre-lowercasing terms because
    `_group_matches_terms` expects lowercase entries).
  - Update `_is_quantizer_specific_rule` to return `True` for `terms_any` if and only if
    `bool(rule.terms_any) and all(t.lower() in QUANT_PARAM_TERMS for t in rule.terms_any)`.
  - In `compile_groups`: raise `ValueError` naming the rule and matched group labels whenever a forbidden rule matches
    any active group (`group.leaf_count > 0`); exclude forbidden rules (`not rule.forbidden`) from `matched` in the
    per-group compilation loop (so empty groups do not record forbidden names in `CompiledGroup.matched_rule_names`);
    and skip forbidden rules in `unmatched_rule_warnings`.
- **Rationale:** Enables single-rule alias matching (`("quant.latent", "latent_weight")`,
  `("quant.scale", "quant.zero_point")`) and compile-time rejection of forbidden trainable groups without
  Meristax-internal coupling.

#### 7. [src/auxinax/finetune/recipes.py](../../src/auxinax/finetune/recipes.py) (Modify — Phase 2)

- **Type / Scope:** Fine-tuning optimizer recipes and numeric entry validators.
- **Proposed Changes:**
  - Add `from numbers import Integral, Real` and append `"qat_adamw"`, `"qat_group_rules"`, and `"qat_scale_only_adamw"`
    in sorted order to `recipes.py:__all__`.
  - **Shared non-`bool` entry validators:** Extend existing `_check_positive_finite` and `_check_non_negative_finite` to
    reject `bool` and non-`Real` values (`isinstance(value, bool) or not isinstance(value, Real)` -> `ValueError`), and
    add private `_check_positive_int` (`total_steps > 0`), `_check_int` (`priority`), and `_check_freeze_horizon`
    (`freeze_scales_after_steps >= 0`, `freeze_scales_after_fraction in [0.0, 1.0]`, mutually exclusive — all rejecting
    `bool` with `ValueError`).
  - **`lora_adamw`:** Add backward-compatible keyword-only `eps: float = 1e-6` forwarded to
    `OptimizerConfig(..., eps=eps)` (matching `head_backbone_adamw`).
  - **`qat_group_rules(*, latent_weight_decay: float | None = 0.0, scale_lr_multiplier: float = 1.0, zero_point_lr_multiplier: float | None = None, freeze_scales_after_steps: int | None = None, freeze_scales_after_fraction: float | None = None, priority: int = 1) -> tuple[GroupRule, ...]`:**
    - Validate all inputs at entry (`latent_weight_decay >= 0`, `scale_lr_multiplier > 0`,
      `zero_point_lr_multiplier > 0`, freeze-horizon bounds/mutual exclusion, integer `priority` — all `ValueError`).
    - When `latent_weight_decay is not None`, emit
      `GroupRule(terms_any=("quant.latent", "latent_weight"), weight_decay_value=float(latent_weight_decay), priority=priority, name="qat:latent_decay")`.
    - Let `zp_lr = scale_lr_multiplier if zero_point_lr_multiplier is None else zero_point_lr_multiplier` and
      `has_freeze = freeze_scales_after_steps is not None or freeze_scales_after_fraction is not None`.
    - If `float(zp_lr) == float(scale_lr_multiplier)`: emit one joint rule
      `GroupRule(terms_any=("quant.scale", "quant.zero_point"), lr_multiplier=float(scale_lr_multiplier), freeze_after_steps=freeze_scales_after_steps, freeze_after_fraction=freeze_scales_after_fraction, priority=priority, name="qat:quant_params")`
      when `float(scale_lr_multiplier) != 1.0 or has_freeze` (otherwise emit no scale/zero-point rule).
    - Else (`float(zp_lr) != float(scale_lr_multiplier)`): emit
      `GroupRule(terms_any=("quant.scale",), lr_multiplier=float(scale_lr_multiplier), freeze_after_steps=freeze_scales_after_steps, freeze_after_fraction=freeze_scales_after_fraction, priority=priority, name="qat:quant.scale")`
      when `float(scale_lr_multiplier) != 1.0 or has_freeze`, and emit
      `GroupRule(terms_any=("quant.zero_point",), lr_multiplier=float(zp_lr), freeze_after_steps=freeze_scales_after_steps, freeze_after_fraction=freeze_scales_after_fraction, priority=priority, name="qat:quant.zero_point")`
      when `float(zp_lr) != 1.0 or has_freeze`.
  - **`qat_adamw(*, total_steps: int | None = None, base_lr: float = 1e-4, weight_decay: float = 0.05, eps: float = 1e-8, caution: bool = False, latent_weight_decay: float | None = 0.0, scale_lr_multiplier: float = 1.0, zero_point_lr_multiplier: float | None = None, freeze_scales_after_steps: int | None = None, freeze_scales_after_fraction: float | None = None) -> FineTuneOptimizerRecipe`:**
    - Validate numeric inputs at entry (`total_steps > 0`, `base_lr > 0`, `weight_decay >= 0`, `eps >= 0` matching
      `OptimizerConfig`, plus `qat_group_rules` validation — all `ValueError`) and validate `type(caution) is bool`
      (`TypeError`).
    - Return
      `FineTuneOptimizerRecipe(optimizer=OptimizerConfig(base_lr=float(base_lr), weight_decay=float(weight_decay), eps=float(eps), caution=caution), schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps), group_rules=qat_group_rules(...))`.
  - **`qat_scale_only_adamw(*, total_steps: int | None = None, base_lr: float = 5e-5, eps: float = 1e-8, zero_point_lr_multiplier: float | None = None) -> FineTuneOptimizerRecipe`:**
    - Validate numeric inputs at entry (`total_steps > 0`, `base_lr > 0`, `eps >= 0`, optional
      `zero_point_lr_multiplier > 0` — all `ValueError`).
    - Return `FineTuneOptimizerRecipe` with
      `OptimizerConfig(base_lr=float(base_lr), weight_decay=0.0, eps=float(eps), caution=False)`,
      `ScheduleConfig(kind="warmup_cosine", total_steps=total_steps)`, `PrecisionConfig(moment_dtype=jnp.float32)`, and
      `group_rules` containing
      `GroupRule(terms_any=("quant.scale",), required=True, name="qat_scale_only:quant.scale")`,
      `GroupRule(terms_any=("quant.latent", "latent_weight"), forbidden=True, name="qat_scale_only:forbid_latent")`,
      plus optional
      `GroupRule(terms_any=("quant.zero_point",), lr_multiplier=float(zero_point_lr_multiplier), priority=1, name="qat_scale_only:quant.zero_point")`
      when `zero_point_lr_multiplier is not None and float(zero_point_lr_multiplier) != 1.0`.
- **Rationale:** Provides zero-optional-dependency ParetoQ, LSQ/LSQ+, cooldown scale freeze, and fail-closed
  EfficientQAT `E2E-QP` defaults consistent with existing `recipes.py` factories (without extra recipe-specific hook
  parameters), and lets QLoRA + learned-scale plans pass `lora_adamw(..., eps=1e-8)`.

#### 8. [src/auxinax/finetune/averaging.py](../../src/auxinax/finetune/averaging.py) (Modify — Phase 3)

- **Type / Scope:** EMA/SWA parameter averaging wrapper and eval resolver.
- **Proposed Changes:**
  - Import `cast` from `typing`, import `EvalFn`, `_FrozenEvalFn`, and `_UnaryEvalFn` from `.config` (removing the local
    `EvalFn` alias), and import `ProjectParamsFn`, `_UNSET`, and `_validate_projection_mode` from `auxinax.utils`.
  - Widen `project_params_fn` annotation to `ProjectParamsFn | None` and add `project_params_takes_frozen: bool = False`
    to `_build_averaging`, `wrap_with_averaging`, and `make_averaging_eval_fn`.
  - Validate via `_validate_projection_mode(project_params_fn, project_params_takes_frozen, caller=...)` at entry to
    `wrap_with_averaging` (ahead of the `if not averaging_enabled(ema, swa): return tx` early return) and
    `make_averaging_eval_fn`.
  - Inside the update function returned by `wrap_with_averaging`:
    - Pop `frozen = extra_args.pop("frozen", _UNSET)`.
    - Inspect `_wrapped_states(state.inner_state)` for `ScheduleFreeState` *before* calling `tx.update`.
    - When `schedule_free_active and project_params_takes_frozen`: raise `ValueError` if `frozen is _UNSET`, else
      forward `frozen=frozen` into `tx.update`.
    - When `needs_projected_next` (`not schedule_free_active`): pass
      `frozen=frozen, takes_frozen=project_params_takes_frozen` into `_apply_validated_projection`.
    - Pass `frozen=frozen, project_params_takes_frozen=project_params_takes_frozen` into both EMA and SWA
      `_averaging_source_params` call sites.
  - Update `_averaging_source_params` to accept keyword-only `frozen: Any = _UNSET` and
    `project_params_takes_frozen: bool = False`, invoking
    `cast(_FrozenEvalFn, source_eval_fn)(params, inner_state, "schedule_free", frozen=frozen)` when
    `project_params_takes_frozen` is `True` and
    `cast(_UnaryEvalFn, source_eval_fn)(params, inner_state, "schedule_free")` when `False`.
  - Update the inner `eval_fn` returned by `make_averaging_eval_fn` to signature
    `(params: Any, state: optax.OptState | None, view: str, *, frozen: Any = _UNSET) -> Any`: pass
    `frozen=frozen, takes_frozen=project_params_takes_frozen` to `_apply_validated_projection` for `"ema"` and `"swa"`,
    and forward `frozen=frozen` via `cast(_FrozenEvalFn, inner_eval_fn)` only when `project_params_takes_frozen` is
    `True` (else call 3-argument `cast(_UnaryEvalFn, inner_eval_fn)`).
- **Rationale:** Keeps `EMA`, `SWA`, and `Schedule-Free + EMA/SWA` projected with dynamic `frozen` while passing
  `ty check` and preserving custom 3-argument `EvalFn` implementations when `project_params_takes_frozen=False`.

#### 9. [src/auxinax/finetune/evaluation.py](../../src/auxinax/finetune/evaluation.py) (Modify — Phase 3)

- **Type / Scope:** Checkpoint-bound evaluation view binder.
- **Proposed Changes:** Update `bind_evaluation_view` to call
  `bundle.eval_params(trainable, state, view=view, frozen=plan.frozen)`.
- **Rationale:** Resolves `"ema"`, `"swa"`, and `"schedule_free"` views with dynamic `frozen` when
  `project_params_takes_frozen=True`.

#### 10. [src/auxinax/finetune/builders.py](../../src/auxinax/finetune/builders.py) (Modify — Phase 2 & Phase 3)

- **Type / Scope:** Plan optimizer compiler.
- **Proposed Changes:**
  - **Phase 2 (Plan-compiled QAT `C-AdamW`):**
    - Import `cautious_preconditioner` from `auxinax.optim.cautious`.
    - Widen
      `_validate_complex_plan_compatibility(trainable: Any, *, family: str, caution: bool = False, moment_dtype: Any | None = None) -> None`
      (and its `compile_optimizer` call site) to reject complex trainable leaves when `family != "adamw" or caution` and
      reject complex `moment_dtype`
      (`moment_dtype is not None and jnp.issubdtype(jnp.dtype(moment_dtype), jnp.complexfloating)`) when `caution` is
      `True` (`ValueError`).
    - Leave `_can_use_factorized_adamw` unchanged. Inside `_build_factorized_adamw_transform`, when `optimizer.caution`
      is `True`, build
      `quant_param_labels = {group.source_label for group in groups if group_forces_fp32_moments(group)}` and
      `caution_mask = jax.tree.map(lambda label: None if label is None else (str(label) not in quant_param_labels), labels, is_leaf=lambda x: x is None)`
      (mirroring `flora_exclude_mask`), and wrap `scale_by_adam(...)` in
      `cautious_preconditioner(..., partition_axis_names=gradient_policy.resolve_partition_axes(), mask=caution_mask)`.
    - Inside `_adamw_for_group`, bind `group_caution = optimizer.caution and not group_forces_fp32_moments(group)`, then
      pass `caution=group_caution`,
      `partition_axis_names=gradient_policy.resolve_partition_axes() if group_caution else None`, and
      `axis_name=_optimizer_axis_name(gradient_policy.axis_name) if optimizer.use_magma else None`.
    - Add `caution: bool = False` to `adamw_from_plan` and forward `caution=caution` into `OptimizerConfig(...)` (so
      extracting `caution` out of `**kwargs` does not drop it).
  - **Phase 3 (Dynamic `frozen` projection wiring):**
    - Import `ProjectParamsFn`, `_UNSET`, and `_validate_projection_mode` from `auxinax.utils`.
    - Widen `project_params_fn` annotation to `ProjectParamsFn | None`, add `project_params_takes_frozen: bool = False`
      on `compile_optimizer`, validate at entry via
      `_validate_projection_mode(project_params_fn, project_params_takes_frozen, caller="compile_optimizer")`, and
      forward both arguments (`project_params_fn`, `project_params_takes_frozen`) to
      `_build_grouped_schedule_free_transform`, `_build_averaging`, `partial(_schedule_free_eval_params, ...)`, and
      `OptimizerBundle`.
    - Update `_build_grouped_schedule_free_transform` to widen `project_params_fn: ProjectParamsFn | None = None`,
      accept `project_params_takes_frozen: bool = False`, rename its `schedule_free(..., project_fn=...)` call to
      `project_params_fn=project_params_fn`, and forward `project_params_takes_frozen=project_params_takes_frozen`.
    - Update
      `_schedule_free_eval_params(params, state, view, *, project_params_fn: ProjectParamsFn | None = None, project_params_takes_frozen: bool = False, frozen: Any = _UNSET)`
      to rename `project_fn=` to `project_params_fn=` and forward
      `project_params_fn=project_params_fn, project_params_takes_frozen=project_params_takes_frozen, frozen=frozen` into
      `schedule_free_eval_params`.
- **Rationale:** Wires dynamic `frozen` projection and quantizer-safe `C-AdamW` while retaining `_FactorizedAdamWState`
  on FP32-moment QAT plans, failing fast on complex `moment_dtype` before `jnp.signbit`, and avoiding
  `_adamw_for_group`'s `axis_name` collision under `GradientPolicy(axis_name=...)`.

#### 11. [src/auxinax/finetune/step.py](../../src/auxinax/finetune/step.py) (Modify — Phase 3)

- **Type / Scope:** Training step builders and plan-loss wrappers.
- **Proposed Changes:**
  - Import `_AUXINAX_SKIP_FILE_PREFIXES` and `_UNSET` from `auxinax.utils`.
  - Add `_require_unary_projection(optimizer: OptimizerBundle, caller: str) -> None` raising `ValueError` (naming
    `make_finetune_update_step` and `make_finetune_sam_step`) whenever `optimizer.project_params_takes_frozen` is
    `True`. Run `_require_unary_projection` at entry to all 12 non-composite parameter-updating builders
    (`make_update_step`, `make_plan_update_step`, `make_master_update_step`, `make_plan_master_update_step`,
    `make_loss_scaled_master_update_step`, `make_plan_loss_scaled_master_update_step`,
    `make_stateful_loss_scaled_master_update_step`, `make_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`,
    `make_accumulating_loss_bundle_update_step`, `make_sam_step`, and `make_stateful_sam_step`) before `_plan_loss`,
    `_check_direct_precision`, or accumulation checks so no `UserWarning` precedes the `ValueError`.
  - Add internal `takes_frozen_arg: bool = False` to `_make_stateful_master_step` and `_make_sam_core` (set `True` only
    by `make_finetune_update_step` and `make_finetune_sam_step`). Inside the inner `step` function, extract
    `frozen = args[0] if takes_frozen_arg else _UNSET` (ahead of `*batch_args`) while keeping `*args` intact when
    calling `scaled_value_and_grad` / `value_and_grad` (because `_partitioned_loss` expects `frozen` as its leading
    positional argument after `(trainable, state, key)`). Add keyword-only `frozen: Any = _UNSET` to `_commit_update`
    and `_apply_parameter_updates`, passing `frozen=frozen` into `optimizer.apply_updates(...)`, and into
    `optimizer.update(..., frozen=frozen)` when `optimizer.project_params_takes_frozen` is `True`.
  - Add zero-import `_is_lignax_node(node)`
    (`mod = type(node).__module__; return mod == "lignax" or mod.startswith("lignax.")`) and single-pass
    `_frozen_has_quantized_payload(frozen)` returning `False` when `frozen is None` and otherwise checking whether any
    leaf `node` of `jax.tree_util.tree_leaves(frozen, is_leaf=_is_lignax_node)` satisfies `_is_lignax_node(node)` and
    has at least one concrete array leaf (`hasattr(leaf, "shape") and hasattr(leaf, "dtype")`) in
    `jax.tree_util.tree_leaves(node)`.
  - Inside `_plan_loss(plan, loss_fn)` (keeping its 2-argument signature across all 7 `step.py` callers and
    `make_meristax_update_step`, which delegates to it), check
    `if _frozen_has_quantized_payload(getattr(plan, "frozen", None)):` and call
    `warnings.warn(..., UserWarning, skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES)` naming `make_finetune_update_step`
    / `make_finetune_sam_step`, `init_finetune_step_state(bundle, plan.trainable)`,
    `loss_fn(model, model_state, key, *batch) -> (loss, model_state)`,
    `step(trainable, step_state, plan.frozen, *batch)`, and `donate_argnums=(0, 1)`.
- **Rationale:** Prevents positional batch arguments from being bound as `frozen` on non-composite step builders, fails
  fast without preceding warnings on incompatible builders, uses JAX's native PyTree traversal with zero manual
  recursion, handles duck-typed plans without `.frozen`, and attributes quantized-closure warnings directly to external
  user call sites without modifying `integrations/meristax.py`.

#### 12. [src/auxinax/finetune/state_migration.py](../../src/auxinax/finetune/state_migration.py) (Modify — Phase 3)

- **Type / Scope:** Stage-to-stage optimizer reconfiguration.
- **Proposed Changes:** Add `import warnings` and import `_AUXINAX_SKIP_FILE_PREFIXES` from `auxinax.utils`. In
  `reconfigure_optimizer`, *after* `if new_bundle is None: new_bundle = compile_optimizer(...)` and *after* all strict
  `ValueError` compatibility checks (`_validate_counter_paths`, incompatible shared parameters, incompatible shared
  optimizer-state leaves), emit `warnings.warn(..., UserWarning, skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES)` when
  `old_bundle.project_params_fn is not None and new_bundle.project_params_fn is None` or when both set
  `project_params_fn` and `old_bundle.project_params_takes_frozen != new_bundle.project_params_takes_frozen`.
- **Rationale:** Alerts callers when projection drops or changes mode without emitting spurious warnings on failed
  migrations, with external-frame attribution for both `reconfigure_optimizer` and `transfer_optimizer_state` (which
  delegates to it) and zero `OptimizerMigrationReport` schema edits.

#### 13. [src/auxinax/finetune/serialization.py](../../src/auxinax/finetune/serialization.py) (Modify — Phase 2)

- **Type / Scope:** Optimizer-state checkpoint manifest compatibility.
- **Proposed Changes:** Import `_OPTIMIZER_FIELDS_ADDED_IN_3_0` from `auxinax.finetune.config` and backfill missing keys
  into `view["optimizer_config"]` inside `_compatibility_view` using non-mutating dict unpacking
  (`view["optimizer_config"] = {**_OPTIMIZER_FIELDS_ADDED_IN_3_0, **view["optimizer_config"]}`, matching
  `_PRECISION_FIELDS_ADDED_IN_1_3` and `_SCHEDULE_FIELDS_ADDED_AFTER_1_4`) prior to `kron` `"b1"` normalization
  (preserving any saved `caution=True` without mutating `checkpoint.manifest` in place). Leave
  `"project_params_takes_frozen"` out of `_OPTIONAL_COMPATIBILITY_DEFAULTS`.
- **Rationale:** Preserves `2.x` strict checkpoint restoration and read-only manifest immutability while letting
  unary-closure QAT checkpoints resume under dynamic-`frozen` projection (with `"has_project_params_fn"` guarding
  omitted projection).

#### 14. [src/auxinax/finetune/\_checkpoint_tree.py](../../src/auxinax/finetune/_checkpoint_tree.py) (Modify — Phase 2)

- **Type / Scope:** Array checkpoint PyTree schema encoder, matcher, and restorer.
- **Proposed Changes:**
  - In `describe_tree`: hoist a single registered-PyTree check ahead of
    `if dataclasses.is_dataclass(node) and not isinstance(node, type):`: when
    `not isinstance(node, type) and _type_name(node) not in _FIELD_SCHEMA_DATACLASSES`, call
    `flattened, definition = jax.tree_util.tree_flatten(node)` and, if `definition.node_data() is not None`, return
    `{"kind": "registered_pytree", "type": _type_name(node), "children": [visit(child, depth + 1) for child in flattened]}`
    (removing the old `definition.num_nodes > 1` branch inside the dataclass block).
  - In `match_tree_schema`: *before* `if actual.keys() != expected.keys():`, call a helper
    `_matches_zero_array_dataclass_pair(actual, expected) -> bool` allowing a zero-array-leaf
    `{"kind": "dataclass", "type": T, "fields": [...], "children": [...]}` schema to match
    `{"kind": "registered_pytree", "type": T, "children": []}` in either argument order. Validate:
    - The `"registered_pytree"` side has exact keys `{"kind", "type", "children"}`, `isinstance(node["type"], str)`, and
      `node["children"] == []`.
    - The `"dataclass"` side has exact keys `{"kind", "type", "fields", "children"}`, matching `"type"`, and passes a
      recursive validator `_is_valid_zero_array_schema(node, depth=0) -> bool` (starting at `depth=0` on the matched
      `"dataclass"` node; if `False`, fall through to `match_tree_schema`'s `ValueError`):
      - Reject if `depth > 64`, `not isinstance(node, dict)`, or `node.get("kind")` is not in
        `{"none", "scalar", "dict", "namedtuple", "tuple", "list", "pytree", "registered_pytree", "dataclass"}`
        (explicitly rejecting `"array"` and unknown kinds).
      - Enforce exact key sets and field types per kind: `"none"` (`{"kind"}`); `"scalar"` (`{"kind", "type", "value"}`,
        `"type"` in `{"bool", "int", "float", "str"}`, exact Python type match `type(value) is <mapped type>` rejecting
        `bool` for `"int"`, and `math.isfinite(value)` when `"type" == "float"`); `"dict"`
        (`{"kind", "keys", "children"}`, `keys` a `list` of `str`/`int`, `children` a `list` of equal length);
        `"namedtuple"` / `"dataclass"` (`{"kind", "type", "fields", "children"}`, `isinstance(node["type"], str)`,
        `fields` a `list` of `str`, `children` a `list` of equal length); `"tuple"` / `"list"` (`{"kind", "children"}`,
        `isinstance(children, list)`); `"pytree"` / `"registered_pytree"` (`{"kind", "type", "children"}`,
        `isinstance(node["type"], str)`, `isinstance(children, list)`).
      - Recurse on every child in `children` with `depth + 1`.
  - In `restore_tree`: when `kind == "dataclass"` and `_type_name(template) not in _FIELD_SCHEMA_DATACLASSES`, flatten
    `template_leaves, definition = jax.tree_util.tree_flatten(template)` and return `definition.unflatten([])` when
    `definition.node_data() is not None and not template_leaves` rather than calling
    `dataclasses.replace(template, ...)`.
- **Rationale:** Fixes `TypeError: unsupported checkpoint node: builtins.function` on 0-child registered PyTrees
  (`lignax.DynamicQuantizer`, `eqx.nn.Identity`, custom non-dataclass PyTrees) in one encoder branch while preserving
  `2.x` strict restore of `eqx.nn.Identity` and custom-`__init__` stateless `eqx.Module` leaves without weakening
  untrusted schema validation.

#### 15. [src/auxinax/finetune/__init__.py](../../src/auxinax/finetune/__init__.py) & [tests/compat/public_api_v3.json](../../tests/compat/public_api_v3.json) (Modify — Phase 2)

- **Type / Scope:** Public `auxinax.finetune` exports and `3.x` API snapshot.
- **Proposed Changes:** Re-export `qat_adamw`, `qat_group_rules`, and `qat_scale_only_adamw` in
  `src/auxinax/finetune/__init__.py` (`__all__`) and record the 3 sorted additions in `tests/compat/public_api_v3.json`.
- **Rationale:** Maintains the locked `3.x` public API contract enforced by `tests/compat/test_public_imports.py`.

#### 16. [pyproject.toml](../../pyproject.toml) (Modify — Phase 5)

- **Type / Scope:** PEP 735 development dependency group (wheel metadata unchanged).
- **Proposed Changes:** Add `"lignax>=0.1.2,<0.2.0"` to `[dependency-groups].dev` once `lignax 0.1.2` is published to
  PyPI (`"meristax>=3.0.0,<4.0.0"` is already present); leave `[project.dependencies]` and
  `[project.optional-dependencies]` untouched.
- **Rationale:** Invalidates `.gitlab-ci.yml`'s `pyproject.toml` cache key and ensures CI and local dev environments
  resolve `lignax>=0.1.2` for docs and integration tests without altering wheel metadata.

#### 17. Compatibility, Unit, Multi-Device, Performance, and Integration Tests (Modify — Phases 1–3 & 5)

- **Phase 1 tests:**
  - [tests/compat/test_optimizer_signatures.py](../../tests/compat/test_optimizer_signatures.py): Exclude
    `{"partition_axis_names"}` on `adamw_hyperball` and `{"caution", "partition_axis_names"}` on `soda_adam` and
    `schedule_free_adam`.
  - [tests/test_adam.py](../../tests/test_adam.py):
    - `cautious_preconditioner(..., mask=...)`: default `mask=None` unmasked path, prefix subtrees, `None`/`MaskedNode`
      leaves, callable `mask(params)` returning root `None`, static `(bool, np.bool_)` `False` zero-collective skip, 0-D
      `jnp.bool_` traced mask, callable `mask` + `params is None` rejection, non-boolean/non-scalar mask rejection, and
      complex `updates`/`direction` rejection.
    - `adamw(..., caution=True)`: parity with `tests/reference/cautious.json` masking primitive; rejection of
      `use_magma=True`, `axis_name is not None` when `caution=True`, `partition_axis_names is not None` when
      `caution=False`, and complex `mu_dtype`; `adamw_hyperball` single-masking parity.
  - [tests/test_multidevice_cpu.py](../../tests/test_multidevice_cpu.py): 4-device CPU `shard_map` parity for standalone
    `adamw(..., caution=True, partition_axis_names=...)`.
- **Phase 2 tests:**
  - [tests/finetune/test_groups.py](../../tests/finetune/test_groups.py):
    - `GroupRule.terms_any`: mixed-case matching, mutual exclusion with `role`/`tag`, and `all(...)` quantizer
      specificity.
    - `GroupRule.forbidden`: rejecting active matching groups, excluding forbidden names from empty-group
      `matched_rule_names`, skipping `unmatched_rule_warnings`, and rejecting `required=True` and all 6 modifier fields.
    - `GroupRule.lr_multiplier`: finite non-`bool` validation.
  - [tests/finetune/test_recipes.py](../../tests/finetune/test_recipes.py) &
    [tests/finetune/test_quant_routing.py](../../tests/finetune/test_quant_routing.py):
    - `qat_group_rules`: entry non-`bool` validation, ParetoQ `priority=1` with `head_backbone_adamw`, exact rule names,
      zero unmatched-rule warnings (including suppressing no-op rules in the distinct-multiplier branch when a
      multiplier is `1.0`), and `latent_weight_decay=None`.
    - `qat_adamw` and `lora_adamw`: `eps=1e-8`, `caution=True` retaining `_FactorizedAdamWState` with scales excluded
      from caution and `multi_transform` parity, complex `precision.moment_dtype` rejection on `compile_optimizer`, and
      `lora_adamw(..., eps=1e-8)`.
    - `qat_scale_only_adamw`: `eps=1e-8`, compile-time rejection of trainable `QUANT_LATENT_TERMS`, acceptance of
      role-only, tag-based, and `train_norm=True, train_bias=True` plans, and optional `zero_point_lr_multiplier` rule.
  - [tests/test_multidevice_cpu.py](../../tests/test_multidevice_cpu.py): 4-device CPU `shard_map` parity for
    plan-compiled QAT `C-AdamW` under `GradientPolicy(axis_name="tp")` and
    `GradientPolicy(axis_name="dp", replicated_axis_names="dp")`.
  - [tests/finetune/test_serialization.py](../../tests/finetune/test_serialization.py) &
    [tests/finetune/test_array_storage.py](../../tests/finetune/test_array_storage.py):
    - `2.x` manifest strict restore with `_OPTIMIZER_FIELDS_ADDED_IN_3_0` (preserving saved `caution=True`, rejecting
      mismatched `caution`, and confirming `checkpoint.manifest` is not mutated in place).
    - `lignax.DynamicQuantizer` / `eqx.nn.Identity` / custom non-dataclass 0-child registered PyTree array-checkpoint
      round-trips, plus symmetric `2.x` `"dataclass"` \<-> `"registered_pytree"` strict restore (including
      malformed-schema rejection) for `eqx.nn.Identity` and custom-`__init__` stateless `eqx.Module` leaves.
- **Phase 3 tests:**
  - [tests/test_schedulefree.py](../../tests/test_schedulefree.py): Update `project_fn=` calls to `project_params_fn=`,
    and verify `project_params_takes_frozen=True`, `frozen` extra-arg isolation, `_UNSET` rejection, and
    `schedule_free_eval_params(..., frozen=...)` (including ignoring `frozen` when `project_params_fn is None`).
  - [tests/finetune/test_projection_and_eval_views.py](../../tests/finetune/test_projection_and_eval_views.py):
    - Update the line-494 `project_fn` comment to `project_params_fn`.
    - Dynamic `frozen` projection across `EMA`/`SWA`, `Schedule-Free`, `Schedule-Free + EMA/SWA`,
      `Schedule-Free + accumulation.steps > 1` / `flora_multisteps` with `has_collectives=False` (using synthetic
      pure-JAX integer, zero-point, and `float8_e8m0fnu` frozen-leaf fixtures), and `bf16_mixed_precision()` FP32
      masters.
    - `bind_evaluation_view`, custom 3-argument `EvalFn` backward compatibility when
      `project_params_takes_frozen=False`, `eval_params(..., view="optimizer")` without `frozen`,
      `OptimizerBundle.update_with_status`, and `_UNSET` vs. explicit `frozen=None` using dedicated local test fixtures
      in `test_projection_and_eval_views.py` (leaving `tests/finetune/helpers.py` untouched).
  - [tests/finetune/test_stateful_step.py](../../tests/finetune/test_stateful_step.py),
    [tests/finetune/test_stateful_sam_step.py](../../tests/finetune/test_stateful_sam_step.py), &
    [tests/test_optimizer_performance.py](../../tests/test_optimizer_performance.py):
    - Dynamic `frozen` projection through `make_finetune_update_step` and `make_finetune_sam_step`, zero `traced.consts`
      frozen-scale capture, and zero top-level `jax.lax.cond`.
    - Build-time `ValueError` (with zero preceding precision or quantized-closure `UserWarning`) on all 12 non-composite
      step builders.
    - Zero-import `lignax`-container `UserWarning` (checking external-frame attribution via
      `_AUXINAX_SKIP_FILE_PREFIXES`) across all 7 `_plan_loss` callers and `make_meristax_update_step`, with zero
      warning on `FourierFTLinear` `int32` indices, duck-typed plans without `.frozen`, or non-`lignax` weight wrappers.
  - [tests/finetune/test_serialization.py](../../tests/finetune/test_serialization.py) &
    [tests/finetune/test_state_migration.py](../../tests/finetune/test_state_migration.py):
    - Unary-to-dynamic projector resume with informational `"project_params_takes_frozen"` in `test_serialization.py`.
    - `same_layout=True` EMA/SWA preservation when toggling `caution` across factorized QAT stages,
      `reconfigure_optimizer` / `transfer_optimizer_state` `UserWarning` with external-frame attribution, and zero
      spurious warning when strict compatibility checks raise `ValueError`.
- **Phase 5 tests (qualified against local `lignax >= 0.1.2` / `meristax >= 3.0.0` checkouts and after PyPI publish):**
  - [tests/integrations/test_meristax_plan.py](../../tests/integrations/test_meristax_plan.py) &
    [tests/test_meristax_integration.py](../../tests/test_meristax_integration.py):
    - Tier-1 ParetoQ/LSQ+ QAT (`project_params_fn=lignax.clip_latent, project_params_takes_frozen=True`, `weakref` +
      `traced.consts` zero-capture check, `donate_argnums=(0, 1)` + `quantized_codes` -> `grid_flip_fraction`).
    - `E2E-QP` (`prepare_fixed_codes` + `quant_scales_trainable_spec(train_norm=True, train_bias=True)` +
      `qat_scale_only_adamw`).
    - QLoRA (`lora_adamw(..., eps=1e-8)` + `qat_group_rules(latent_weight_decay=None)` + `make_finetune_update_step`
      zero `traced.consts` capture).
    - `make_meristax_update_step` quantized `UserWarning`.

#### 18. Documentation, Spec Reconciliation, and Per-Directory `EGM.md` Contracts (Modify — Phases 4 & 5)

- **Spec `01` reconciliation (Phase 4, with author approval):**
  - [docs/designs/01-quantization-routing-and-steps.md](01-quantization-routing-and-steps.md): Update superseded Spec
    `01` interface descriptions (`CUJ 2`, `Sections 4.1–4.3`, `Memory Isolation`, and `schedule_free` /
    `schedule_free_eval_params` `project_fn` -> `project_params_fn` in `Implementation Contracts`,
    `System Overview and Data Flow`, `Section 2.2`, `Section 4.3`, `Section 6`, `Alternative D`, and `Risks & Limits`)
    and reconcile stale Spec `02` forward references (`Overview`, `Non-Goals`, `Alternatives A & G`, and
    `Future Improvements`).
- **Core user docs (Phase 4 — excluding `lignax >= 0.1.2` executable snippets):**
  - [docs/schedules.md](../schedules.md): Rename `schedule_free` / `schedule_free_eval_params` `project_fn` ->
    `project_params_fn` and document `project_params_takes_frozen` / `frozen`.
  - [docs/optimizers/index.md](../optimizers/index.md) & [docs/optimizers/adam.md](../optimizers/adam.md): Document
    `adamw(..., caution=True, partition_axis_names=...)`, masked `cautious_preconditioner`, and update complex-number /
    `partition_axis_names` capability tables.
  - [docs/finetuning/configuration.md](../finetuning/configuration.md): Update the `GroupRule` fields table
    (`terms_any`, `forbidden`, finite non-`bool` `lr_multiplier`) and quantizer-specific routing specificity (`all(...)`
    over `QUANT_PARAM_TERMS`).
  - [docs/finetuning/optimizers.md](../finetuning/optimizers.md): Document plan-compiled `C-AdamW`
    (`OptimizerConfig.caution`, `adamw_from_plan`), `qat_group_rules`, `qat_adamw` (`eps=1e-8`), `qat_scale_only_adamw`
    (`GroupRule.forbidden`, fresh-moment Stage-2 initialization), and `lora_adamw(..., eps=1e-8)` /
    `head_backbone_adamw(..., eps=1e-8)` composition with `qat_group_rules`.
  - [docs/finetuning/averaging.md](../finetuning/averaging.md): Document `project_params_takes_frozen=True`,
    `eval_params(..., frozen=...)`, `bind_evaluation_view` passing `plan.frozen`, and custom 3-argument `EvalFn`
    compatibility.
  - [docs/finetuning/training_steps.md](../finetuning/training_steps.md): Document dynamic `frozen` projection in
    `make_finetune_update_step` / `make_finetune_sam_step`, build-time rejection on the 12 non-composite builders, and
    the quantized-payload `UserWarning` emitted by plan-closing step builders (`make_plan_*`,
    `make_meristax_update_step`).
  - [docs/finetuning/compatibility.md](../finetuning/compatibility.md) &
    [docs/finetuning/state_and_checkpoints.md](../finetuning/state_and_checkpoints.md): Document `2.x` manifest backfill
    defaulting `OptimizerConfig.caution` to `False`, informational `"project_params_takes_frozen"`, 0-child registered
    PyTree encoding and symmetric `2.x` restore compatibility, and `reconfigure_optimizer` / `transfer_optimizer_state`
    projection warnings.
  - [docs/low-precision.md](../low-precision.md): Document Tier-1/Tier-2 QAT, QLoRA, and `E2E-QP` guidance (including
    donation-safe `quantized_codes` -> `grid_flip_fraction` and fresh-moment Stage-2 `E2E-QP` initialization).
- **Per-directory `EGM.md` contracts (Phase 4):** Sync [src/auxinax/EGM.md](../../src/auxinax/EGM.md),
  [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md),
  [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md),
  [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md), and
  [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md) after tests pass.
- **Phase 5 executable Lignax/Meristax docs snippets & status completion:**
  - Add `docs-test:requires=lignax` (Tier-2) and `docs-test:requires=lignax,meristax,equinox` (Tier-1) executable
    snippets calling `lignax >= 0.1.2` APIs in [docs/low-precision.md](../low-precision.md),
    [docs/finetuning/optimizers.md](../finetuning/optimizers.md), and
    [docs/finetuning/training_steps.md](../finetuning/training_steps.md) once `lignax 0.1.2` is available.
  - Update Spec `02`'s `- **Status:** Draft` header and [docs/designs/SITEMAP.md](SITEMAP.md) from `Draft` to
    `Implemented` upon full completion of Phase 5 (with author approval).

### Verification Plan

- **Phase 1–3 focused unit suites:**

  ```bash
  uv run pytest tests/compat tests/test_adam.py tests/test_schedulefree.py \
      tests/test_optimizer_performance.py \
      tests/finetune/test_groups.py tests/finetune/test_recipes.py \
      tests/finetune/test_projection_and_eval_views.py \
      tests/finetune/test_quant_routing.py tests/finetune/test_serialization.py \
      tests/finetune/test_state_migration.py tests/finetune/test_stateful_step.py \
      tests/finetune/test_stateful_sam_step.py -q
  ```

- **4-device SPMD, sharding, and array-checkpoint suite:**

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
      tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py \
      tests/finetune/test_projection_and_eval_views.py -q
  ```

- **Base import firewall (minimal wheel dependencies) and `3.x` public API check:**

  ```bash
  uv run --no-project --isolated --with-editable . python -c "import auxinax"
  uv run pytest tests/compat/test_public_imports.py -q
  ```

- **Lint, format, type check (Phases 1–5), Markdown formatting, and executable docs (Phases 4–5):**

  ```bash
  uv run ruff check . && uv run ruff format --check . && uv run ty check
  uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
  uv run pytest tests/test_docs_snippets.py -q
  ```

- **Phase 5 cross-repo qualification against local `lignax` and `meristax` checkouts (isolated venv):**

  ```bash
  LIGNAX_DIR="${LIGNAX_DIR:-../lignax}"
  MERISTAX_DIR="${MERISTAX_DIR:-../meristax}"
  uv venv --clear /tmp/auxinax-cross-repo
  uv pip install --python /tmp/auxinax-cross-repo/bin/python -e . -e "$LIGNAX_DIR" -e "$MERISTAX_DIR" --group dev
  /tmp/auxinax-cross-repo/bin/python -m pytest \
      tests/compat/test_public_imports.py tests/test_meristax_integration.py \
      tests/integrations tests/test_docs_snippets.py -q
  ```

- **Full local test suite:**

  ```bash
  uv run pytest
  ```

- **Minimum-bounds CI parity (`jax==0.11.1`, `optax==0.2.8`, `equinox==0.13.6`, matching `.gitlab-ci.yml`
  `test-minimum`):**

  ```bash
  uv venv --clear /tmp/auxinax-min-bounds
  uv pip install --python /tmp/auxinax-min-bounds/bin/python -e . --group dev \
      "jax==0.11.1" "jaxlib==0.11.1" "optax==0.2.8" "equinox==0.13.6"
  XLA_FLAGS=--xla_force_host_platform_device_count=4 /tmp/auxinax-min-bounds/bin/python -m pytest -q
  uv run ty check --python /tmp/auxinax-min-bounds/bin/python
  ```

______________________________________________________________________

*Drafted with EGM*
