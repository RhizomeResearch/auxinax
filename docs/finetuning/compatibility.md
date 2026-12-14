# Fine-Tuning Compatibility and Migration

This page is for code and checkpoints written against earlier releases: what to call now, which checkpoint reader to
use, and what a 2.x run can carry into 3.0. New projects can skip it and start from the [overview](index.md).

Auxinax accepts a structural fine-tuning plan: `trainable`, `frozen`, `labels`, `group_specs`, and `identities`
([plans](plans.md)). The trees must align, and trainable leaves need stable logical IDs. Compilation does not import
Meristax; plan-aware update helpers additionally require `combine(trainable)`. Meristax is an optional integration
dependency. The declared development range in `pyproject.toml` is an API range, not a claim that every release in it has
been tested. Record the exact Python, Meristax, Equinox, JAX, jaxlib, Optax, and Auxinax versions used for each training
run.

## Moving to the current fine-tuning APIs

Use `auxinax.finetune.adamw_from_plan` or `compile_optimizer` for grouped plans. `GroupRule(required=True)` rejects a
missing required selector; inspect `plan.report.parameters` and `bundle.report.policy_table()` to confirm the selected
logical IDs and effective learning rates and decay. The fine-tuning AdamW default is `eps=1e-6`. Schedule previews use
the first applied update at index `0` and the final planned update at `total_steps - 1`.

Choose an evaluation view explicitly. Ordinary training parameters use `view="optimizer"`; `ema`, `swa`, and
`schedule_free` require their corresponding state. `bind_evaluation_view` associates the view with the model checkpoint,
optimizer checkpoint, model-state snapshot, and applied-update count. Changing the view changes the evaluated parameter
set. For accumulation, `bundle.update_with_status` distinguishes accumulating microsteps, applied updates, and discarded
windows. Record a batch without training targets with `make_skip_attempt_step` instead of an update. See
[configuration](configuration.md), [training steps](training_steps.md) and [averaging](averaging.md) for the supported
policies.

## Choosing a checkpoint reader

The `auxinax.finetune` logical checkpoint uses schema version 1. `make_state_checkpoint` packages the optimizer state
and manifest; `restore_state_checkpoint` checks the schema, plan fingerprint, effective group table, optimizer settings,
model identity, and declared state components. Recent checkpoints include a `state_schema` description. When restoring
an older logical checkpoint without that description, supply a freshly built `template` to check its tree. The
trusted-local pickle helper requires `trusted=True` to load; it is not a reader for untrusted input.

`save_array_state_checkpoint` and `load_array_state_checkpoint` use a separate version 1 array format. Loading requires
a template rebuilt from the same compiled plan, explicit allocation limits, and the matching model identity. The reader
checks shard coverage and checksums, requires the original process count, and restores onto the template's placement. It
does not read pickle files or arbitrary Equinox model checkpoints. See [state and checkpoints](state_and_checkpoints.md)
for the complete save and restore example.

An older training application may have stored `(model, optimizer_state, random_key)` directly with Equinox rather than
using an Auxinax fine-tuning checkpoint. Its own reader, model template, configuration, and dependency lock define that
format. Retain that pinned reader for historical resume or export. Do not pass its raw optimizer state to
`restore_state_checkpoint` or treat a freshly initialized optimizer as a resumed run. New training runs can use the
current fine-tuning checkpoint APIs without changing historical artifacts. If conversion is needed later, qualify it
against actual saved artifacts and compare the next update and random state before relying on it.

## Resuming a 2.x run

Keep the original model and optimizer checkpoints together. Rebuild the 3.0 bundle with the same plan, precision policy,
schedule, group settings and model checkpoint ID. Load with a template and strict validation. The logical and array
formats remain at version 1: absent `has_project_params_fn` defaults to `False`, absent `freeze_after_steps` normalizes
to `None` on legacy 2.x manifests, absent `OptimizerConfig.caution` backfills to `False` (without mutating the loaded
manifest in place), `"project_params_takes_frozen"` is recorded as informational metadata (so unary-closure QAT
checkpoints resume cleanly under dynamic-`frozen` projection when `has_project_params_fn` matches), and 2.x
zero-array-leaf `"dataclass"` schemas for 0-child registered PyTrees such as `eqx.nn.Identity` or static-only
`eqx.Module` leaves restore symmetrically against 3.0 `"registered_pytree"` schemas. Checkpoint compatibility also
depends on the update equations and saved settings. A 2.x checkpoint that stores `RNGStreams`, as every step-state
checkpoint does, holds five streams where 3.0 has four (`forward`, `sam`, `stochastic_rounding`, `quantization`) and
fails the schema check: resume it from the optimizer state with new streams, or finish on 2.x.

| 2.x state                                          | 3.0 behavior                                                                                                                                                                                                                                                                                                                                                                                           |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Grouped AdamW, AdamW8, PSGD/Kron                   | Compatible state can resume. A local CPU replay loaded actual 2.x array checkpoints and reproduced the next update bit for bit with the same parameters, gradient and settings. Kron's historical generic first-moment coefficient maps to its method beta. The restore template still checks factor shapes and dtypes.                                                                                |
| Runs with Magma enabled                            | Use the original runtime for bitwise replay. The 3.0 cosine preserves the direction of tiny gradients, and explicitly mapped shards now draw from replica zero's complete key.                                                                                                                                                                                                                         |
| GaLore, APOLLO, APOLLO-Mini                        | Use the saved model weights and initialize a fresh optimizer in 3.0. The projected Adam step size, decay and profile semantics changed. The reader diagnoses the incompatible equation version before reconstructing arrays.                                                                                                                                                                           |
| Grouped Muon, Aurora, PRISM and Schedule-Free Adam | 2.x omitted the fallback first-moment coefficient or the complete averaging settings from its manifest. For exact continuation, use the original environment. The 3.0 reader reports a weights-only warm start for those older manifests. Schedule-Free on an AdamW recipe also compiles without the recipe's `b1` and decay in 3.0, and the prebuilt Schedule-Free optimizers changed their cooldown. |
| External AdaLoRA allocation and raw Optax states   | Keep the original application reader for exact continuation. Per-rank EMAs cannot reconstruct the new per-weight sensitivity and uncertainty history. Pion and RMNP also changed matrix defaults.                                                                                                                                                                                                      |

For a weights-only warm start, restore the model or adapter tensors with their producer, then initialize the 3.0 bundle,
masters, counters, RNG streams and controller as a new training run. A 3.0 composite step checkpoint can include
`adalora_state`. To restore a factor-level controller, initialize the template with the same rank groups and factor
shapes; see [state and checkpoints](state_and_checkpoints.md).
