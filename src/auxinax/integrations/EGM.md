# `auxinax.integrations`

## Overview

Optional third-party integration adapters connecting external fine-tuning plan objects to `auxinax.finetune` optimizer
compilation and step-building primitives without adding hard third-party dependencies to Auxinax's base import path.

## Interface

- Submodules (`[__init__.py:__all__]`):
  - `meristax` (`[__init__.py:meristax]`): Structural adapter helpers for Meristax-compatible fine-tuning plans.
- Meristax Plan Adapters (`[meristax.py:__all__]`):
  - `adapter_method_from_plan` discovers stable factor IDs, scale and LoRA-FA gradient correction ownership from
    Meristax modules. The helper imports Meristax when called.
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

- Structural plan validation (`[meristax.py:_validate_meristax_like_plan]`): `plan` passed to `from_meristax_plan`,
  `adamw_from_meristax_plan`, `make_meristax_update_step`, or `transition_lpft_stage` must expose `trainable`, `frozen`,
  `labels`, `group_specs`, and `identities` attributes; missing attributes raise `TypeError` listing their names.
- Combinable plan requirement (`[meristax.py:_require_combine]`): `plan` passed to `make_meristax_update_step` must
  additionally expose a `combine` attribute (`hasattr(plan, "combine")`), raising `TypeError` if absent.
- Optional-dependency isolation (`[meristax.py:__all__]`): `meristax.py` uses structural duck-typing (`typing.Any`) and
  imports Auxinax types from `auxinax.finetune` (`OptimizerBundle`, `adamw_from_plan`, `compile_optimizer`,
  `make_plan_update_step`), never importing `meristax` or `equinox` at module import time.

## Side Effects

- None (`[meristax.py:__all__]`).

## Verification

- Run: `uv run pytest tests/integrations tests/test_meristax_integration.py`
