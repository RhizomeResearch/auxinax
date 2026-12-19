# Optimizer state and checkpoints

To resume a fine-tuning run you need the model and the optimizer state that belongs to it. Meristax saves the model;
Auxinax saves the optimizer state together with a manifest of the configuration that produced it, and on restore it
refuses state that does not match the bundle you rebuilt. This page covers the save and resume workflow, what restore
checks, the storage formats, and how to carry state across a change of training stage.

## Save and resume a run

The examples use a tiny randomly initialized Vision Transformer with a LoRA adapter so that they run offline. Train only
the adapter for ten updates. Keep the classifier frozen with `train_head=False`. Meristax stores changes to a trained
head as additive deltas, which can introduce rounding error on reload. For an exact restart with a trainable head, save
its visible weights separately.

```python docs-test:requires=meristax,equinox
import hashlib
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.finetune as axft
import meristax.finetune as mxft
import meristax.vision.models as mxvm


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


model_config = {
    "img_size": 16,
    "in_channels": 3,
    "dim": 32,
    "patch_size": 8,
    "num_heads": 2,
    "depths": [2],
    "num_classes": 4,
}
model = mxvm.VisionTransformer(**model_config, key=jr.key(0))
labels = jnp.arange(16) % 4
images = jr.normal(jr.key(1), (16, 3, 16, 16)) + labels[:, None, None, None]


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


lora_spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)


def build(adapted_model):
    plan = mxft.prepare_finetune(adapted_model, trainable=lora_spec)
    optim = axft.compile_optimizer(
        plan, recipe=axft.lora_adamw(total_steps=20, base_lr=3e-3)
    )
    return plan, optim, eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))


plan, optim, step = build(
    mxft.apply_lora(model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.key(2))
)
trainable, opt_state = plan.trainable, optim.init(plan.trainable)
for _ in range(10):
    trainable, opt_state, loss = step(trainable, opt_state, images, labels)

adapter_dir = Path("adapter")
mxft.save_delta(
    plan.combine(trainable),
    adapter_dir,
    base_model=model,
    spec=lora_spec,
    method="lora",
    metadata={"successful_update": 10},
)
model_id = file_sha256(adapter_dir / "adapter_config.json")

checkpoint = axft.make_state_checkpoint(
    optim,
    opt_state,
    model_checkpoint_id=model_id,
    counters={"successful_update": 10},
    metadata={"epoch": 1},
)
```

`model_checkpoint_id` identifies the saved model. Meristax records the base checkpoint and each weight shard's SHA-256
in the adapter manifest and checks them on load. Auxinax compares the identifier you provide against the one it saved.
Keep each checkpoint directory immutable while reading it. Recompute the digest from the directory you actually load and
read the successful-update count from that same artifact.

```python docs-test:requires=meristax,equinox
delta = mxft.load_finetune_bundle(adapter_dir)
resumed_id = file_sha256(adapter_dir / "adapter_config.json")
resumed_updates = delta.metadata["user_metadata"]["successful_update"]
resumed_plan, resumed_optim, resumed_step = build(mxft.load_delta(model, delta))
resumed_state = axft.restore_state_checkpoint(
    resumed_optim,
    checkpoint,
    model_checkpoint_id=resumed_id,
    applied_updates=resumed_updates,
)

assert eqx.tree_equal(trainable, resumed_plan.trainable)
assert eqx.tree_equal(opt_state, resumed_state)
continued = step(trainable, opt_state, images, labels)
resumed = resumed_step(resumed_plan.trainable, resumed_state, images, labels)
assert eqx.tree_equal(continued, resumed, rtol=1e-5, atol=1e-7)
```

The loss is evaluated before the update. Compare the returned parameters and optimizer state as well to catch incorrect
moments.

`checkpoint` is an in-memory `axft.OptimizerStateCheckpoint`; [storage backends](#storage-backends) write it to disk.
Meristax model and delta serialization is separate: save the model or fine-tuning bundle with Meristax, and save the
optimizer state alongside it with the same training-step metadata. The model and the optimizer state must come from the
same update, otherwise the moments describe different weights.

`make_state_checkpoint(bundle, state, *, model_checkpoint_id, ...)` takes the optional components of a run as keywords:

| Argument                | Store it when                                                                                                            |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `master_params`         | The precision policy keeps masters. Required for `master_params in {"always", "split"}`; warns if omitted under `"auto"` |
| `loss_scale`            | The policy scales the loss (required then)                                                                               |
| `rng`                   | `parameter_rounding="stochastic"` (required then), or the loss uses random keys                                          |
| `counters`              | You want restore to check the update count; a mapping, `StepCounters`, or any NamedTuple/dataclass                       |
| `accumulation`          | A [weighted accumulation window](#weighted-accumulation-windows) is open                                                 |
| `model_state`           | The model has mutable state                                                                                              |
| `adalora_state`         | An AdaLoRA controller is running                                                                                         |
| `base_model_value_hash` | You want restore to check a digest of the training model's values                                                        |
| `metadata`              | Anything else JSON-serializable, such as the epoch                                                                       |

A checkpoint whose precision policy keeps master parameters should store them: rebuilding masters from the rounded model
weights loses the residual updates that only the masters held. With the composite steps, save the whole
[`FineTuneStepState`](#composite-step-state) in one call instead of passing components one by one.

## What restore checks

`restore_state_checkpoint(bundle, checkpoint, *, model_checkpoint_id, strict=True, template=None, base_model_value_hash=None, applied_updates=None)`
returns the optimizer state after comparing the checkpoint's manifest with the bundle you pass. A mismatch raises
`axft.OptimizerStateRestoreError`, a `ValueError`, before the state is used:

```python docs-test:requires=meristax,equinox
other_optim = axft.compile_optimizer(
    resumed_plan, recipe=axft.lora_adamw(total_steps=20, base_lr=1e-3)
)
for bundle, arguments in (
    (resumed_optim, {"model_checkpoint_id": "another-model"}),
    (other_optim, {"model_checkpoint_id": resumed_id}),
    (resumed_optim, {"model_checkpoint_id": resumed_id, "applied_updates": 3}),
):
    try:
        axft.restore_state_checkpoint(bundle, checkpoint, **arguments)
    except axft.OptimizerStateRestoreError as error:
        print(str(error)[:62])
```

```text
optimizer-state checkpoint model checkpoint mismatch: expected
optimizer-state checkpoint compatibility mismatch for 'optimizer
optimizer-state checkpoint applied update mismatch.
```

| Check                                                                                                                                                                                                                                                                                                     | Applies                    |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| Format tag (`"auxinax.finetune.optimizer_state"`) and `axft.SCHEMA_VERSION` (1); unsupported format tags raise `OptimizerStateRestoreError`                                                                                                                                                               | Always                     |
| Every component the manifest lists is present, and the update-equation version matches                                                                                                                                                                                                                    | Always                     |
| The state's tree, shapes and dtypes match the recorded `state_schema`, and `template=` when given                                                                                                                                                                                                         | Always                     |
| Plan fingerprint and its format version ([fingerprint format v1](#fingerprint-format-v1))                                                                                                                                                                                                                 | `strict=True`              |
| `model_checkpoint_id`                                                                                                                                                                                                                                                                                     | `strict=True`              |
| Optimizer, schedule, gradient-policy, accumulation, precision, sharding, offload, quantization, method, EMA and SWA configs, `has_project_params_fn`, and the evaluation views (`project_params_takes_frozen` is informational so unary-closure QAT checkpoints resume under dynamic-`frozen` projection) | `strict=True`              |
| The effective group table (including `freeze_after_steps`), the logical-ID table and the model-state structure                                                                                                                                                                                            | `strict=True`              |
| The external accumulation window's config                                                                                                                                                                                                                                                                 | `strict=True`              |
| Schedule-Free state is present when the bundle needs it                                                                                                                                                                                                                                                   | `strict=True`              |
| `base_model_value_hash` equals the recorded digest                                                                                                                                                                                                                                                        | `strict=True`, when passed |
| `applied_updates` equals the recorded `counters["successful_update"]`                                                                                                                                                                                                                                     | `strict=True`, when passed |

Pass the training model's identity and successful-update count from an independently restored model artifact, not from
the optimizer checkpoint itself. An evaluated EMA or SWA model is a distinct artifact from the training model.

These checks detect incompatibility and accidental damage. The fingerprint and the model checkpoint ID do not
authenticate a checkpoint or its origin; apply source admission and access controls separately. Keep `strict=True`:
`strict=False` skips the manifest comparison and is for inspecting a checkpoint, not for resuming from one.

`axft.state_manifest(bundle)` returns the bundle's `manifest()`, the configuration record that restore compares.
`make_state_checkpoint` adds the model checkpoint ID, the optional base hash, the counters, the list of stored
components and the `state_schema`. Compare `axft.state_manifest(optim)` with `checkpoint.manifest` to see why a restore
fails.

Restoration checks child names inside registered PyTrees as well as array shapes. A pending metric renamed from
`accuracy` to `loss` or a change to an encoded moment's role invalidates the schema. Draft checkpoints that flattened
nonempty registered subtrees can fail this check. Resume them with the matching checkout. Exported method and codec
descriptors are independent of the live optimizer.

For evaluation, retain the matching model-state snapshot and successful-update count in the checkpoint. Pass the loaded
checkpoint to `axft.bind_evaluation_view` with an explicit view and both artifact IDs; the returned model, model state
and view metadata can then travel together to validation or export. [EMA, SWA and evaluation views](averaging.md) has an
example.

## Storage backends

The logical checkpoint is backend-neutral: a JSON-serializable manifest plus PyTrees of arrays.

| Backend                        | Functions                                                    | Use it for                                  |
| ------------------------------ | ------------------------------------------------------------ | ------------------------------------------- |
| In memory                      | `make_state_checkpoint`, `restore_state_checkpoint`          | Your own array checkpoint library           |
| Array files (non-executable)   | `save_array_state_checkpoint`, `load_array_state_checkpoint` | Runs you resume, shared filesystems, meshes |
| Pickle (executes code on load) | `save_state_checkpoint`, `load_state_checkpoint`             | Trusted local files in scripts and tests    |

### Array checkpoints

The array format stores only metadata and numeric array bytes, so loading it cannot run code. The reader needs explicit
size limits and a template: a checkpoint built from the freshly compiled bundle, which supplies the Python container
types, static fields and target placement.

```python docs-test:requires=meristax,equinox
limits = axft.ArrayCheckpointLimits(
    max_manifest_bytes=2_000_000,
    max_arrays=10_000,
    max_shards=20_000,
    max_array_bytes=100_000_000,
    max_total_bytes=1_000_000_000,
)
axft.save_array_state_checkpoint("optimizer.axarr", checkpoint, limits=limits)

template = axft.make_state_checkpoint(
    resumed_optim,
    resumed_optim.init(resumed_plan.trainable),
    model_checkpoint_id=resumed_id,
    counters={"successful_update": 0},
)
loaded = axft.load_array_state_checkpoint(
    "optimizer.axarr",
    resumed_optim,
    template=template,
    model_checkpoint_id=resumed_id,
    applied_updates=resumed_updates,
    limits=limits,
)
assert eqx.tree_equal(opt_state, loaded.state)
print(loaded.counters, loaded.metadata)
```

```text
{'successful_update': 10} {'epoch': 1}
```

`load_array_state_checkpoint(path, bundle, *, template, model_checkpoint_id, limits, base_model_value_hash=None, applied_updates=None)`
returns an `OptimizerStateCheckpoint`; its `state` is the optimizer state. The template must list the same optional
components as the saved checkpoint, which is why it passes `counters` here. All five fields of
`axft.ArrayCheckpointLimits` are required positive integers; a file that exceeds one is rejected with
`OptimizerStateRestoreError`.

Before returning state, the reader validates everything [restore checks](#what-restore-checks), plus the component tree,
leaf shapes and dtypes, shard coverage, file lengths and SHA-256 checksums. File checksums do not replace a signed or
otherwise authenticated artifact inventory.

The format is versioned separately from the logical checkpoint schema. It writes uncompressed NumPy arrays with pickle
disabled and supports BF16, complex arrays and typed PRNG keys without numeric conversion. Checkpoint metadata must be
JSON serializable. The reader requires a checkpoint with a recorded `state_schema` and does not load pickle files.

**Generations.** The path you pass is a small index file; array data lives in a sibling directory of immutable
generations. A writer creates a new generation and atomically replaces the index after every participant has written and
synced its shards. A failed write leaves the previous completed generation readable. Incomplete generations are never
loaded; administrators can remove them after excluding concurrent writers and readers. Old generations remain available
until separately retired. Run only one writer per path at a time.

**Several processes.** All participating JAX processes call save and load in the same order, and a restore needs the
same process count as the save. Each distinct shard is written once, by the process that holds its primary replica. A
shared POSIX filesystem is required because a process may read shards written by another. Per-process values, such as
separate RNG streams, fill an array shared across processes only when every process stored identical bytes.

[`examples/finetuning/array_checkpoint.py`](../../examples/finetuning/array_checkpoint.py) is a complete script.

### Templates and placement

Each restored array takes the placement of its template leaf, which may differ from the saved layout. On restore, every
piece a device needs is assembled from the stored shards that overlap it, after checking that they tile the array
exactly once, so a different mesh, partition, replication or single-device placement is supported.

To restore without allocating a template state, use `jax.ShapeDtypeStruct` leaves. `jax.eval_shape` produces them:

```python docs-test:requires=meristax,equinox
abstract_state = jax.eval_shape(resumed_optim.init, resumed_plan.trainable)
abstract_template = axft.make_state_checkpoint(
    resumed_optim,
    abstract_state,
    model_checkpoint_id=resumed_id,
    counters={"successful_update": 0},
)
loaded = axft.load_array_state_checkpoint(
    "optimizer.axarr",
    resumed_optim,
    template=abstract_template,
    model_checkpoint_id=resumed_id,
    applied_updates=resumed_updates,
    limits=limits,
)
```

For a mesh, give each leaf its target sharding, for example
`jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)` mapped over the abstract state and a matching tree of
shardings. The target dtype identifies the PRNG algorithm for typed keys, including when a saved key batch moves to a
different partition. A shape-only checkpoint is a template only; it cannot be saved.

`optim.init` keeps parameter sharding when called eagerly. On an explicit mesh, call `jax.jit(optim.init)(trainable)`
inside `with jax.set_mesh(mesh):`. Adafactor partitions each statistic along the parameter axes it indexes; matrix
preconditioners, projected moments and Flora buffers derive their layouts the same way. On automatic mesh axes the
compiler chooses intermediate layouts; supply `out_shardings` when you need a specific output layout there.

A concrete template from `bundle.init(sharded_params)` may contain uncommitted scalar counters on a single device. The
loader preserves their ability to move onto the mesh when JIT compiles the next update. An explicitly placed template
leaf restores to its requested sharding. [Multi-device training](distributed.md#state-placement-and-resume) covers
sharded resume.

### Trusted pickle files

The pickle helpers save and restore in one call each. Loading a pickle may execute code, so the reader refuses to run
unless you pass `trusted=True` as an explicit acknowledgement that the file is trusted and local:

```python docs-test:requires=meristax,equinox
axft.save_state_checkpoint(
    "optimizer.axopt", optim, opt_state, model_checkpoint_id=model_id
)
resumed_state = axft.load_state_checkpoint(
    "optimizer.axopt", resumed_optim, trusted=True, model_checkpoint_id=resumed_id
)
```

`save_state_checkpoint(path, bundle, state, *, model_checkpoint_id, ...)` takes the same optional components as
`make_state_checkpoint` and writes through a temporary file before replacing its destination.
`load_state_checkpoint(path, bundle=None, *, trusted=False, model_checkpoint_id=None, strict=True)` returns the
validated optimizer state when you pass a bundle, and the raw `OptimizerStateCheckpoint` without one.

## Composite step state

With `make_finetune_update_step` or `make_finetune_sam_step`, save the visible parameters separately from the
[`FineTuneStepState`](training-steps.md#step-state). The step state holds optimizer state, optional master parameters,
accumulation, mutable model state, loss scale, RNG streams, counters and any AdaLoRA controller state. Keep the matching
frozen parameters too. Here `plan.combine` includes them in the saved model.

This tiny model fits in one `model.safetensors` file. Its header records the digest of `config.json`, including the
update count stored in `provenance`. Hash the entire weight file. For sharded models, use a manifest covering the
configuration and every shard.

```python docs-test:requires=meristax,equinox
from meristax.serialization import inspect_checkpoint, load_weights, save_model


def stateful_loss(model, model_state, key, images, labels):
    return loss_fn(model, images, labels), model_state


def build_full(model):
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
    optim = axft.compile_optimizer(
        plan, recipe=axft.full_ft_adamw(total_steps=20, base_lr=3e-3)
    )
    step = eqx.filter_jit(axft.make_finetune_update_step(stateful_loss, optim))
    return plan, optim, step


full_plan, full_optim, finetune_step = build_full(model)
trainable, step_state = (
    full_plan.trainable,
    axft.init_finetune_step_state(full_optim, full_plan.trainable, rng_seed=0),
)
for _ in range(5):
    trainable, step_state, info = finetune_step(
        trainable, step_state, full_plan.frozen, images, labels
    )

model_dir = save_model(
    Path("full-model"),
    full_plan.combine(trainable),
    model_config,
    provenance={"successful_update": int(step_state.counters.successful_update)},
)
step_checkpoint = axft.make_step_state_checkpoint(
    full_optim,
    step_state,
    model_checkpoint_id=file_sha256(model_dir / "model.safetensors"),
)
axft.save_array_state_checkpoint("step_state.axarr", step_checkpoint, limits=limits)
```

Reload the training model with inference mode disabled, rebuild its plan, and restore the matching step state.

```python docs-test:requires=meristax,equinox
weights_id = file_sha256(model_dir / "model.safetensors")
updates = inspect_checkpoint(model_dir).provenance["successful_update"]
loaded_model = load_weights(
    model,
    path=model_dir,
    inference_mode=False,
    expected_sha256=weights_id,
    expected_model_config=model_config,
)
loaded_plan, loaded_optim, loaded_step = build_full(loaded_model)
step_template = axft.make_step_state_checkpoint(
    loaded_optim,
    axft.init_finetune_step_state(loaded_optim, loaded_plan.trainable),
    model_checkpoint_id=weights_id,
)
loaded = axft.load_array_state_checkpoint(
    "step_state.axarr",
    loaded_optim,
    template=step_template,
    model_checkpoint_id=weights_id,
    applied_updates=updates,
    limits=limits,
)
resumed_step_state = axft.step_state_from_checkpoint(loaded)
assert eqx.tree_equal(trainable, loaded_plan.trainable)
assert eqx.tree_equal(step_state, resumed_step_state)

continued, continued_state, _ = finetune_step(
    trainable, step_state, full_plan.frozen, images, labels
)
resumed, resumed_step_state, _ = loaded_step(
    loaded_plan.trainable, resumed_step_state, loaded_plan.frozen, images, labels
)
assert eqx.tree_equal(continued, resumed)
assert eqx.tree_equal(continued_state, resumed_step_state)
print(int(resumed_step_state.counters.successful_update))
```

```text
6
```

The example checks exact equality of parameters and step state after the next update. Build the template from a fresh
step state with the same optional components: pass `model_state=` when the run has one, and include the same AdaLoRA
controller tree. Restoring these components preserves all four `RNGStreams` (`forward`, `sam`, `stochastic_rounding`,
and `quantization`), including stochastic parameter rounding ([precision policies](precision.md)) and stochastic
quantization draws ([training steps](training-steps.md#step-state)).

Averaging, projection and Schedule-Free state is held inside the optimizer state and travels with it.
`step_state_from_checkpoint` raises `OptimizerStateRestoreError` for a checkpoint that was not made from a step state.

For a partial window, restore the accumulation record with the optimizer. Its `microsteps_in_window` must equal the
dense or Flora optimizer's `mini_step` and lie between zero and `accumulation.steps - 1`. Rebuilding with a fresh record
would lose pending observations such as the largest activation seen so far. The host checks these values when rebuilding
a step state from supplied components, creating a step checkpoint, saving arrays and restoring strictly. A restore
template can start at zero. The check applies to the saved values after loading.

Finish the window before changing how model state is aggregated. A closed composite window must have
`pending_model_state_valid=False`. Open windows can lack an observation after a failed first microbatch or under a
policy that does not aggregate. The checkpoint stores the buffers and flags. Recreate the same policy when resuming.
Passing `state_policy="optimizer_step_aggregate"` to `init_finetune_step_state` also checks that a finite open window
has a pending observation when the model has state.

`RNGStreams`, `StepCounters`, and `FineTuneStepState` are registered PyTrees. The array checkpoint schema describes
`RNGStreams` and `StepCounters` field by field. Other registered PyTrees—including 0-child registered PyTrees such as
`lignax.DynamicQuantizer`, `eqx.nn.Identity`, and custom non-dataclass PyTree nodes—encode as `"registered_pytree"`
without descending into non-serializable static fields (such as callable estimators), and restore through the
caller-supplied template.

## Weighted accumulation windows

`make_accumulating_loss_bundle_update_step` keeps its window in an `AccumulationState` outside the optimizer
([loss bundles](training-steps.md#loss-bundles)). When you save between microbatches, pass that state as
`accumulation=`. Initialize the restore template with the same `AccumulationConfig`, loss layout and observer reduction.
Use a representative microbatch to infer the layout without running a training step.

```python docs-test:requires=meristax,equinox
window = axft.AccumulationConfig(steps=4)


def bundle_loss(trainable, images, labels):
    logits = jax.vmap(
        lambda image: full_plan.combine(trainable)(image, inference=True)
    )(images)
    per_example = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    return axft.LossBundle(
        loss_sum=per_example.sum(),
        normalizer=jnp.asarray(per_example.shape[0], jnp.float32),
        metrics_sums={"correct": (jnp.argmax(logits, axis=-1) == labels).sum()},
        metric_normalizers={"correct": jnp.asarray(labels.size)},
        new_model_state=None,
    )


window_step = eqx.filter_jit(
    axft.make_accumulating_loss_bundle_update_step(
        bundle_loss, full_optim, accumulation=window
    )
)
trainable, opt_state = full_plan.trainable, full_optim.init(full_plan.trainable)
layout = eqx.filter_eval_shape(bundle_loss, trainable, images[:4], labels[:4])
window_state = axft.init_accumulation_state(trainable, window, loss_template=layout)
for index in range(2):  # stop halfway through a window of four
    microbatch = (images[4 * index : 4 * index + 4], labels[4 * index : 4 * index + 4])
    trainable, opt_state, window_state, _ = window_step(
        trainable, opt_state, window_state, *microbatch
    )

open_window = axft.make_state_checkpoint(
    full_optim, opt_state, model_checkpoint_id="mid-window", accumulation=window_state
)
axft.save_array_state_checkpoint("window.axarr", open_window, limits=limits)

window_template = axft.make_state_checkpoint(
    full_optim,
    full_optim.init(full_plan.trainable),
    model_checkpoint_id="mid-window",
    accumulation=axft.init_accumulation_state(
        full_plan.trainable, window, loss_template=layout
    ),
)
loaded = axft.load_array_state_checkpoint(
    "window.axarr",
    full_optim,
    template=window_template,
    model_checkpoint_id="mid-window",
    limits=limits,
)
print(int(loaded.accumulation.microsteps_in_window))
```

```text
2
```

The external window has its own step count, normalizer policy, accumulation dtype and optional Flora settings. The
manifest records them as `external_accumulation_config`, and strict restore checks them against the template even though
the inner optimizer uses one accumulation step. An older window without recorded settings can resume from an empty
boundary using a freshly initialized template. A pending window without recorded settings cannot be verified, so it
needs a checkpoint from before the window began.

A window that the optimizer itself accumulates (`accumulation_steps=k` on the bundle) lives in the optimizer state and
needs nothing extra. Real-valued dense windows retain the Optax `MultiStepsState` layout, including partial windows.

For a complex-parameter checkpoint with a legacy real accumulation buffer or a complex Adam second moment, load with the
matching original template. At a completed window, cast the restored optimizer state to the current initialized leaf
dtypes with `optax.tree.cast_like(restored_state, optim.init(params))`, then write a fresh checkpoint. The
squared-magnitude moment is real. A legacy partial window may already have lost the imaginary part of its gradients.
Finish that window in the original environment or replay it from its start.

## Changing training stages

When the trainable set or the optimizer changes mid-run, for example from a linear probe to full fine-tuning, a strict
restore would reject the old state because the plan changed. `axft.reconfigure_optimizer` compiles the new bundle and
moves over the state that still applies:

```python docs-test:requires=meristax,equinox
lpft = mxft.lpft(stage2_labels=mxft.LLRDConfig(decay=0.75))

stage1 = lpft.prepare_stage1(model)  # head only
stage1_optim = axft.compile_optimizer(
    stage1.plan, recipe=axft.linear_probe_adamw(total_steps=5, base_lr=1e-2)
)
stage1_step = eqx.filter_jit(
    axft.make_plan_update_step(stage1.plan, loss_fn, stage1_optim)
)
head, stage1_state = stage1.plan.trainable, stage1_optim.init(stage1.plan.trainable)
for _ in range(5):
    head, stage1_state, loss = stage1_step(head, stage1_state, images, labels)

stage2 = lpft.prepare_stage2(
    base_model=model, stage1_model=stage1.plan.combine(head)
)  # everything
stage2_optim, stage2_state, report = axft.reconfigure_optimizer(
    old_plan=stage1.plan,
    old_bundle=stage1_optim,
    old_state=stage1_state,
    new_plan=stage2.plan,
    new_recipe=axft.full_ft_adamw(total_steps=5, base_lr=1e-3),
)
print(report.preserved_param_leaves, len(report.initialized_param_leaves))
print(report.schedule_counter_behavior)

stage2_step = eqx.filter_jit(
    axft.make_plan_update_step(stage2.plan, loss_fn, stage2_optim)
)
trainable, stage2_state, loss = stage2_step(
    stage2.plan.trainable, stage2_state, images, labels
)
```

```text
('logical/head.bias', 'logical/head.weight') 31
all known clocks reset; stage schedule restarts at zero
```

The head keeps its Adam moments, the 31 newly trainable leaves start from fresh state, and the stage-two schedule starts
at zero.

`reconfigure_optimizer(*, old_plan, old_bundle, old_state, new_plan, new_recipe=None, new_bundle=None, state_policy="preserve_shared", counter_policy="restart_schedule", strict=True, **compile_kwargs)`
returns `(bundle, state, report)`. Pass either `new_recipe` and extra `compile_optimizer` keywords, or a `new_bundle`
you compiled yourself. It matches parameter state by logical ID, optimizer family and buffer role, and transfers a
projection or preconditioner together with its associated moments. With `strict=True` it raises `ValueError` for shared
parameters or state leaves whose shape or dtype changed, and for a counter in the state that it cannot classify. Once
strict checks pass, both `reconfigure_optimizer` and `transfer_optimizer_state` emit a `UserWarning` (attributed to the
caller's frame) if `project_params_fn` is dropped or if `project_params_takes_frozen` changes between stages. When
transitioning from Stage-1 QAT (`LearnedQuantizer.raw_scale`) to Stage-2 EfficientQAT `E2E-QP` (`_FixedCodes.scale`),
scale parameterization changes—initialize fresh optimizer moments with `new_bundle.init` rather than transferring
moments.

| `state_policy`                | Effect                                                                               |
| ----------------------------- | ------------------------------------------------------------------------------------ |
| `"preserve_shared"` (default) | Keep state for parameters present in both plans, even when their group label changed |
| `"preserve_exact_group"`      | Keep it only when the parameter also keeps the same group label                      |
| `"reset_all"`                 | Initialize everything; shared parameters are listed in `reset_param_leaves`          |

| `counter_policy`                              | Optimizer and schedule counts | Finite-guard, accumulation and averaging clocks |
| --------------------------------------------- | ----------------------------- | ----------------------------------------------- |
| `"restart_schedule"` (default)                | Reset                         | Reset                                           |
| `"continue_optimizer_step_with_new_schedule"` | Preserved                     | Reset                                           |
| `"continue_global_step"`                      | Preserved                     | Preserved                                       |

The three values form the `axft.CounterPolicy` type. The optimizer count drives both the learning-rate schedule and
Adam's bias correction. Choose `counter_policy="continue_global_step"` to resume compatible optimizer and schedule
counts; under `"continue_optimizer_step_with_new_schedule"` the new schedule is evaluated at the continued count, not at
zero. When source groups merge, their counts must agree to transfer the grouped state.

When a Schedule-Free iterate transfers, keep its interpolation coefficient with it. Otherwise evaluation can jump at the
stage boundary even before the next update. The Polyak norm average follows its bias correction counter. Reset both
together when restarting that clock.

In a mixed Schedule-Free run, check `bundle.method_config["adam_b1"]` for the effective first momentum of plain AdamW
groups, including quantizers. Even with the same Schedule-Free inner momentum, different AdamW betas are incompatible on
strict resume. An explicit stage transfer resets affected AdamW moments and their shared bias-correction clock.
Compatible Schedule-Free iterates or independent Kron factors can still transfer.

Kron keeps a single first-fit flag and momentum count per group. Renaming a group preserves its fitted scale and random
stream. A split or merge can retain compatible factors, but only a one-to-one transfer carries the source key. When the
plan changes, fresh streams incorporate the destination plan fingerprint so an inserted group can safely take a retained
group's old index. Adding unfitted weights to a fitted Kron group restarts that group. Put new weights in a separate
group to keep the existing fit. Check `report.reset_param_leaves` after a change.

The [Kron update rule](../reference/preconditioned.md#preconditioner-modes) is part of the checkpoint. Strict restore
rejects a different rule even when the factor shapes agree. Switching rules through `transfer_optimizer_state` restarts
the Kron factors, first moments and momentum count. The learning rate can still follow the continued schedule.
Compatible AdamW groups retain their moments and rounding stream on a one-to-one transfer. Turning weight decay on or
off also preserves those moments. With a continuing counter policy, their learning rate follows the same schedule
position.

APOLLO checkpoints retain the typed projection key when redraws are enabled and at least one matrix is projected. Verify
a resumed update at the next refresh. An explicit regrouping may change which leaf receives each draw.

The report is an `axft.OptimizerMigrationReport`.

| Field                                                                                                     | Content                                                                                                                                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `state_policy`, `counter_policy`, `schema_version`                                                        | The policies that were applied                                                                                                                                                                                                                                                                              |
| `old_fingerprint`, `new_fingerprint`                                                                      | The two bundles' plan fingerprints                                                                                                                                                                                                                                                                          |
| `preserved_param_leaves`, `initialized_param_leaves`, `dropped_param_leaves`                              | Parameters in both plans, only in the new one, only in the old one                                                                                                                                                                                                                                          |
| `changed_group_leaves`                                                                                    | Shared parameters whose group label changed                                                                                                                                                                                                                                                                 |
| `reset_param_leaves`                                                                                      | Shared parameters whose optimizer state was reinitialized                                                                                                                                                                                                                                                   |
| `preserved_state_leaves`, `initialized_state_leaves`, `dropped_state_leaves`, `incompatible_state_leaves` | Which state buffers the new stage inherited, initialized, lost, or could not take                                                                                                                                                                                                                           |
| `old_state_bytes`, `new_state_bytes`                                                                      | State sizes before and after                                                                                                                                                                                                                                                                                |
| `schedule_counter_behavior`                                                                               | One sentence describing what happened to the clocks                                                                                                                                                                                                                                                         |
| `clock_behavior`                                                                                          | `preserved`, `reset` or `mixed` (across groups) for each of `optimizer_algorithm_schedule`, `finite_guard`, `accumulation` and `averaging` (plus `freeze_schedule` when a freeze horizon is present, preserved only under `"continue_global_step"`); for clocks absent from the target, the selected policy |

`report.to_dict()` is JSON-friendly. `axft.transfer_optimizer_state` takes the same arguments and returns the report as
an `axft.StateTransferReport` keyed by logical ID: `exact`, `preserved_ids`, `converted_ids`, `reset_ids`,
`dropped_ids`, `new_ids`, `counter_policy` (a mapping), `source_state_bytes`, `target_state_bytes`, `warnings` and
`schema_version`. `report.to_state_transfer_report()` converts one into the other.
[`examples/finetuning/meristax_lpft_transition.py`](../../examples/finetuning/meristax_lpft_transition.py) is a complete
script.

## Fingerprint format v1

The plan fingerprint is a deterministic structural identity of the plan. Manifests contain
`plan_fingerprint_version: 1`; the logical checkpoint schema and the array format are also at version 1. It replaced an
unversioned, textual PyTree fingerprint in Rollfast 1.2.1, when the package was still published under that name. Strict
restore rejects missing or unsupported fingerprint versions; such checkpoints must be regenerated. There is no automatic
migration: do not rewrite supplied manifests, copy a fingerprint into a reconstructed bundle, or bypass strict
validation to admit old checkpoints.

The fingerprint is the hexadecimal SHA-256 of UTF-8 JSON with sorted object keys, compact separators, ASCII escaping,
and nonfinite floats forbidden. Its payload includes:

- the fingerprint version;
- typed PyTree nodes with their module and qualified type names, auxiliary metadata, and ordered children;
- typed leaf paths, shapes and dtypes;
- labels, logical IDs and aliases;
- layout and sharding metadata;
- normalized groups and lineage.

Raw parameter values are excluded. The same structural encoding is used for the logical-ID table and model-state
structure hashes.

Static metadata uses tagged representations for `None`, booleans, integers, strings, finite floats (hexadecimal), plain
NumPy dtypes (name and dtype string), `enum.Enum` values (type name and encoded value), named types, tuples/lists,
sets/frozensets, dictionaries, dataclass types and named fields, and registered PyTrees with supported auxiliary data
and leaves. Dictionary entries and unordered collections are sorted by their encoded JSON. Registered empty metadata
such as Equinox's missing-field sentinel needs no special integration import. Static arrays, opaque objects, unsupported
values, and cyclic or excessively deep metadata are refused rather than represented using `repr`.

Named functions and canonical function wrappers use module and qualified-name references that must resolve to the actual
callable in an already-loaded module. Unwrapped functions must have no closure. Plain `functools.partial` values include
the callable, positional arguments, and keyword arguments. Lambdas, local functions, bound methods, unresolved wrappers,
and opaque callable instances are unsupported. Dataclass or registered PyTree configuration objects are represented by
their supported fields. A different activation or partial argument therefore changes the fingerprint.

This identity is independent of process addresses, hash seeds, and checkout locations when rebuilding the same named
code and metadata. It assumes matching application and dependency code: symbolic function and type names are not hashes
of executable code. It does not authenticate code or checkpoint provenance. Unsupported metadata raises `TypeError`;
nonfinite static floats raise `ValueError`.

## Checkpoints from other versions

- **Rollfast 1.x.** Auxinax does not restore checkpoints written by Rollfast 1.x, the package's name before 2.0.0. Their
  format tags do not match `"auxinax.finetune.optimizer_state"`, so loaders reject them with
  `OptimizerStateRestoreError` (`unsupported optimizer-state format`). Finish or restore those runs with Rollfast 1.x.
- **Auxinax 2.x.** See [starting from 2.x weights](../reference/compatibility.md#starting-from-2x-weights).
- **Checkpoints without `state_schema`.** Logical checkpoints that use fingerprint format v1 but record no
  `state_schema` remain loadable through the trusted pickle path. Pass `template=` to `restore_state_checkpoint` to
  qualify such a checkpoint's tree. The array reader does not load them.
- **Required compatibility fields.** Under the clean 3.0 `SCHEMA_VERSION = 1` baseline, strict restore requires every
  canonical compatibility field in the manifest (`optimizer`, `schedule`, `gradient_policy`, `accumulation`,
  `precision`, `sharding`, `state_offload`, `state_quantization`, `method_config`, `ema`, `swa`, `eval_params_kind`,
  `eval_views`, `default_eval_view`, and `has_project_params_fn`); manifests missing any field raise
  `OptimizerStateRestoreError`. Start a fresh 3.0 optimizer state from the saved model weights when moving from
  pre-release checkpoints.

## Related pages

- [Training steps](training-steps.md): the step state that a composite checkpoint stores.
- [Precision policies](precision.md): masters, loss scale and rounding streams.
- [EMA, SWA and evaluation views](averaging.md): binding a checkpoint to an evaluation view.
- [Fine-tuning compatibility](../reference/compatibility.md): choosing a reader and migrating from an application-owned
  format.
- [Multi-device training](distributed.md): state placement and sharded resume.
- [Memory and diagnostics](memory.md): state-size estimates and host offload.
