# Training and checkpoint compatibility

This page is for code and checkpoints written against earlier releases: what to call now, which checkpoint reader to
use, and what a 2.x run can carry into 3.0. New projects can skip it and start from the
[overview](../concepts/training.md).

Auxinax accepts a structural training plan: `trainable`, `frozen`, `labels`, `group_specs`, and `identities`
([plans](../concepts/plans.md)). The trees must align, and trainable leaves need stable logical IDs. Compilation does
not import Meristax; plan-aware update helpers additionally require `combine(trainable)`. Meristax is an optional
integration dependency. The declared development range in `pyproject.toml` is an API range, not a claim that every
release in it has been tested. Record the exact Python, Meristax, Equinox, JAX, jaxlib, Optax, and Auxinax versions used
for each training run.

## Moving to the current training APIs

Use `auxinax.training.adamw_from_plan` or `compile_optimizer` for grouped plans. `GroupRule(required=True)` rejects a
missing required selector; inspect `plan.report.parameters` and `bundle.report.policy_table()` to confirm the selected
logical IDs and effective learning rates and decay. The training AdamW default is `eps=1e-6`. Schedule previews use the
first applied update at index `0` and the final planned update at `total_steps - 1`.

Choose an evaluation view explicitly. Ordinary training parameters use `view="optimizer"`; `ema`, `swa`, and
`schedule_free` require their corresponding state. `bind_evaluation_view` associates the view with the model checkpoint,
optimizer checkpoint, model-state snapshot, and applied-update count. Changing the view changes the evaluated parameter
set. For accumulation, `bundle.update_with_status` distinguishes accumulating microsteps, applied updates, and discarded
windows. Record a batch without training targets with `make_skip_attempt_step` instead of an update. See
[configuration](../how-to/configuration.md), [training steps](../how-to/training-steps.md) and
[averaging](../how-to/averaging.md) for the supported policies.

## Choosing a checkpoint reader

The logical checkpoint format is `auxinax.training.optimizer_state`. The array format is `auxinax.training.array_state`.
Both use version 1. Readers reject the former namespace even when the version number matches. Recover model tensors in
their original environment and initialize a new training state if your checkpoint predates these formats.

`make_state_checkpoint` packages the optimizer state and manifest; `restore_state_checkpoint` checks the schema, plan
fingerprint, effective group table, optimizer settings, model identity, and declared state components. Recent
checkpoints include a `state_schema` description. When restoring an older logical checkpoint without that description,
supply a freshly built `template` to check its tree. The trusted-local pickle helper requires `trusted=True` to load; it
is not a reader for untrusted input.

`save_array_state_checkpoint` and `load_array_state_checkpoint` use the array format. Loading requires a template
rebuilt from the same compiled plan, explicit allocation limits, and the matching model identity. The reader checks
shard coverage and checksums, requires the original process count, and restores onto the template's placement. It does
not read pickle files or arbitrary Equinox model checkpoints. See
[state and checkpoints](../how-to/state-and-checkpoints.md) for the complete save and restore example.

An older training application may have stored `(model, optimizer_state, random_key)` directly with Equinox rather than
using an Auxinax training checkpoint. Its own reader, model template, configuration, and dependency lock define that
format. Retain that pinned reader for historical resume or export. Do not pass its raw optimizer state to
`restore_state_checkpoint` or treat a freshly initialized optimizer as a resumed run. New training runs can use the
current training checkpoint APIs without changing historical artifacts. If conversion is needed later, qualify it
against actual saved artifacts and compare the next update and random state before relying on it.

## Identifying older runs

Optimizer checkpoints with `rollfast` module paths require the original 1.x environment. Recover model tensors there and
initialize a fresh Auxinax optimizer. Current manifests use `auxinax_revision` and the Meristax integration lives under
`auxinax.integrations.meristax`. Prefer the structural plan builders when no model-specific helper is required.

## Starting from 2.x weights

Use the original checkout to recover model or adapter tensors from an earlier development run. Initialize a fresh 3.0
optimizer, master parameters or split residuals, counters, random streams and controller. Reproducing the next update of
an older run requires its original environment.

## Restoring a 3.0 run

Within Auxinax 3.0, keep the model and optimizer checkpoints together and rebuild the bundle with the same plan,
precision policy, `StateQuantizationConfig` codec, schedule, group settings, and `model_checkpoint_id`:

- **Encoded codec states (`"encoded_state_leaf"`):** Array and logical checkpoints persist `codec_id`, `role`,
  `logical_shape`, and JSON-canonical codec `metadata()` with type-strict equality (`1 != True`), and serialize
  `ml_dtypes` sub-byte/FP8 buffers cleanly. Restoring a checkpoint encoded with one codec (for example `CompandedCodec`)
  into a template compiled with another codec (`SplitCodec` or `Blockwise8Codec`) fails strict validation; use
  `reconfigure_optimizer(..., strict=False)` to reset mismatched moments intentionally.
- **Split master weights (`master_params="split"`):** `make_state_checkpoint` and `make_step_state_checkpoint` require
  `master_params` (the `int8` residuals) under `master_params="split"` and `"always"`, and require `rng` whenever
  `parameter_rounding="stochastic"`.
- **Dynamic projection metadata:** `"has_project_params_fn"` is checked strictly on restore while
  `"project_params_takes_frozen"` is recorded as informational metadata, so unary-closure QAT checkpoints resume cleanly
  under dynamic-`frozen` projection.
- Registered PyTrees outside the field schemas for `RNGStreams` and `StepCounters` encode their child names and nested
  structures, including empty nodes. Use a matching local template. Earlier development checkpoints that flattened
  nonempty registered subtrees can fail this check.

A 3.0 composite step checkpoint can include `adalora_state`. To restore a factor-level controller, initialize the
template with the same rank groups and factor shapes; see [state and checkpoints](../how-to/state-and-checkpoints.md).
