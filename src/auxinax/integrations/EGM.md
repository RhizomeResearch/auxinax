# `auxinax.integrations`

## Overview

Optional third-party integration adapters connecting external fine-tuning plan objects to `auxinax.finetune` optimizer
compilation and step-building primitives without adding hard third-party dependencies to Auxinax's base import path.

## Interface

- Submodules (`[__init__.py:__all__]`):
  - `meristax` (`[__init__.py:meristax]`): Structural adapter helpers for Meristax-compatible fine-tuning plans.
- Meristax Plan Adapters (`[meristax.py:__all__]`):
  - `adapter_method_from_plan(plan, method)` returns a `LoRAFAConfig` or `LoRAProConfig` for `compile_optimizer`. It
    combines the current model, reads each adapter's forward scale and matches its factors to logical IDs in
    `plan.identities` (`[meristax.py:adapter_method_from_plan]`).
  - `from_meristax_plan(plan: Any, **kwargs: Any) -> OptimizerBundle` (`[meristax.py:from_meristax_plan]`): Validates
    structural plan attributes and compiles an `auxinax.finetune.OptimizerBundle` via `compile_optimizer`.
  - `adamw_from_meristax_plan(plan: Any, **kwargs: Any) -> OptimizerBundle` (`[meristax.py:adamw_from_meristax_plan]`):
    Validates structural plan attributes and compiles a grouped AdamW `OptimizerBundle` via `adamw_from_plan`.
  - `make_meristax_update_step(plan: Any, loss_fn: Any, optimizer: OptimizerBundle, **kwargs: Any)`
    (`[meristax.py:make_meristax_update_step]`): Validates structural plan attributes plus `combine` support and
    delegates to `make_plan_update_step`.
  - `transition_lpft_stage(plan: Any, **kwargs: Any) -> OptimizerBundle` (`[meristax.py:transition_lpft_stage]`):
    Compiles a fresh `OptimizerBundle` for a prepared linear-probe-to-fine-tuning (LP-FT) stage via
    `from_meristax_plan`.

## Invariants

- Structural plan validation (`[meristax.py:_validate_meristax_like_plan]`): Plans passed to the adapters must expose
  `trainable`, `frozen`, `labels`, `group_specs`, and `identities` attributes; missing attributes raise `TypeError`
  listing their names.
- Combinable plan requirement and quantized/projection safeguards (`[meristax.py:_require_combine]`,
  `[meristax.py:make_meristax_update_step]`): `plan` passed to `make_meristax_update_step` must additionally expose a
  `combine` attribute (`hasattr(plan, "combine")`), raising `TypeError` if absent. Because it delegates to
  `make_plan_update_step`, it rejects `project_params_takes_frozen=True` bundles with `ValueError` (ahead of any
  warnings) and emits a quantized-closure `UserWarning` (attributed to the external caller) when `plan.frozen` holds
  `lignax`-backed quantized arrays, directing callers to `auxinax.finetune.make_finetune_update_step` /
  `make_finetune_sam_step`.
- Adapter discovery also calls `plan.combine(plan.trainable)`. For LoRA-FA it requires a common gradient correction
  policy and Gram ridge across the discovered modules. A module with a custom VJP and `gradient_mode="corrected_v3"`
  supplies corrected gradients. The raw-gradient path assigns the correction to the optimizer.

## Side Effects

- Importing this namespace loads `auxinax.finetune`. Structural plan compilation and step construction work without
  importing Meristax. Calling `adapter_method_from_plan` imports `meristax.finetune` for module discovery.

## Verification

- Run: `uv run pytest tests/integrations tests/test_meristax_integration.py`
