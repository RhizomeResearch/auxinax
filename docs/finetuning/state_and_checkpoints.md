# Optimizer State And Checkpoints

For reader selection and migration from an application-owned checkpoint format, see
[fine-tuning compatibility](compatibility.md).

Auxinax optimizer checkpoints are backend-neutral: the logical object contains a serializable manifest and the optimizer
state PyTree. Use your preferred array checkpoint backend, or the pickle helpers only for trusted local files in scripts
and tests.

```python
checkpoint = axft.make_state_checkpoint(
    optim,
    opt_state,
    model_checkpoint_id="model-step-100",
    metadata={"step": step},
)
restored_state = axft.restore_state_checkpoint(
    optim,
    checkpoint,
    model_checkpoint_id="model-step-100",
)
```

Strict restore compares the plan fingerprint in the checkpoint manifest against the current optimizer bundle. A mismatch
fails before the state is used, but the fingerprint and model checkpoint ID do not authenticate a checkpoint:

```python
restored_state = axft.restore_state_checkpoint(
    optim,
    checkpoint,
    model_checkpoint_id="model-step-100",
    strict=True,
)
```

## Fingerprint format v1

Auxinax 1.2.1 replaces the previous unversioned, textual PyTree fingerprint with a deterministic structural identity.
New manifests contain `plan_fingerprint_version: 1`; the logical checkpoint schema and array format remain at version 1.
Strict restore rejects missing or unsupported fingerprint versions. Already-written optimizer checkpoints must be
regenerated using the corrected release. There is no automatic migration: do not rewrite supplied manifests, copy a
fingerprint into a reconstructed bundle, or bypass strict validation to admit old checkpoints.

The fingerprint is the hexadecimal SHA-256 of UTF-8 JSON with sorted object keys, compact separators, ASCII escaping,
and nonfinite floats forbidden. Its payload includes the fingerprint version; typed PyTree nodes with their module and
qualified type names, auxiliary metadata, and ordered children; typed leaf paths; shapes/dtypes; labels; logical IDs and
aliases; layout and sharding metadata; normalized groups; and lineage. Raw parameter values are excluded. The same
structural encoding is used for the logical-ID table and model-state structure hashes.

Static metadata uses tagged representations for `None`, booleans, integers, strings, finite floats (hexadecimal), plain
NumPy dtypes (name and dtype string), named types, tuples/lists, sets/frozensets, dictionaries, dataclass types and
named fields, and registered PyTrees with supported auxiliary data and leaves. Dictionary entries and unordered
collections are sorted by their encoded JSON. Registered empty metadata such as Equinox's missing-field sentinel needs
no special integration import. Static arrays, opaque objects, unsupported values, and cyclic or excessively deep
metadata are refused rather than represented using `repr`.

Named functions and canonical function wrappers use module and qualified-name references that must resolve to the actual
callable in an already-loaded module. Unwrapped functions must have no closure. Plain `functools.partial` values include
the callable, positional arguments, and keyword arguments. Lambdas, local functions, bound methods, unresolved wrappers,
and opaque callable instances are unsupported. Dataclass or registered PyTree configuration objects are represented by
their supported fields. A different activation or partial argument therefore changes the fingerprint.

This identity is independent of process addresses, hash seeds, and checkout locations when rebuilding the same named
code and metadata. It assumes matching application and dependency code: symbolic function/type names are not hashes of
executable code. It does not authenticate code or checkpoint provenance. Unsupported metadata raises `TypeError`;
nonfinite static floats raise `ValueError`.

The local helpers use pickle, which may execute code while loading. Pass `trusted=True` only as an explicit
acknowledgement that the file is trusted and local:

```python
axft.save_state_checkpoint(
    "optimizer.axopt",
    optim,
    opt_state,
    model_checkpoint_id="model-step-100",
)
opt_state = axft.load_state_checkpoint(
    "optimizer.axopt",
    optim,
    trusted=True,
    model_checkpoint_id="model-step-100",
)
```

For a non-executable checkpoint on a shared POSIX filesystem, use the array helpers. Supply explicit limits and rebuild
a trusted template from the same compiled plan and expected component structures. All participating JAX processes call
save and load in the same order. The template supplies Python container types, static fields and target placement; the
file supplies only metadata and numeric array bytes. See
[`examples/finetuning/array_checkpoint.py`](../../examples/finetuning/array_checkpoint.py) for a runnable example.

Each restored array takes the placement of its template leaf, which may differ from the saved layout. `optim.init` keeps
parameter sharding when called eagerly. On an explicit mesh, call `jax.jit(optim.init)(trainable)` inside
`with jax.set_mesh(mesh):`. Adafactor partitions each statistic along the parameter axes it indexes. Matrix
preconditioners, projected moments and Flora buffers derive their layouts the same way. On automatic mesh axes the
compiler chooses intermediate layouts. Supply `out_shardings` when you need a specific output layout there.

Use `jax.ShapeDtypeStruct` leaves to restore without allocating a template state. The target dtype identifies the PRNG
algorithm for typed keys, including when moving a saved key batch to a different partition.

```python
abstract_state = jax.tree.map(
    lambda leaf, sharding: jax.ShapeDtypeStruct(
        leaf.shape, leaf.dtype, sharding=sharding
    ),
    jax.eval_shape(optim.init, trainable),
    state_shardings,
)
```

```python
limits = axft.ArrayCheckpointLimits(
    max_manifest_bytes=2_000_000,
    max_arrays=10_000,
    max_shards=20_000,
    max_array_bytes=100_000_000,
    max_total_bytes=1_000_000_000,
)
checkpoint = axft.make_state_checkpoint(
    optim,
    opt_state,
    model_checkpoint_id=training_model_id,
    base_model_value_hash=training_model_digest,
    counters={"successful_update": applied_updates},
)
axft.save_array_state_checkpoint("optimizer.axarr", checkpoint, limits=limits)

# After restoring the matching training model, compile its plan again and
# construct a template with matching optional component structures.
template = axft.make_state_checkpoint(
    optim,
    optim.init(trainable),
    model_checkpoint_id=training_model_id,
    base_model_value_hash=training_model_digest,
    counters={"successful_update": 0},
)
checkpoint = axft.load_array_state_checkpoint(
    "optimizer.axarr",
    optim,
    template=template,
    model_checkpoint_id=training_model_id,
    base_model_value_hash=training_model_digest,
    applied_updates=applied_updates,
    limits=limits,
)
opt_state = checkpoint.state
```

The reader validates the plan fingerprint, effective group table, optimizer configuration, expected model identity,
component tree, leaf shape and dtype, shard coverage, file lengths and SHA-256 checksums before returning state. These
checks detect incompatibility and accidental damage; they do not authenticate the checkpoint's origin. Apply source
admission and access controls separately. Pass the training model's identity and successful-update count from an
independently restored model artifact. An evaluated EMA or SWA model is a distinct artifact.

The array format is versioned separately from the logical optimizer checkpoint schema. It writes uncompressed NumPy
arrays with pickle disabled and supports bf16, complex arrays and typed PRNG keys without numeric conversion. The reader
requires finite caller-selected limits. Checkpoint metadata must be JSON serializable. It restores onto the same process
count. Each distinct shard is written once, by the process that holds its primary replica. On restore, every piece a
device needs is assembled from the stored shards that overlap it, after checking that they tile the array exactly once,
so a different mesh, partition, replication or single-device placement is supported. Per-process values, such as
separate RNG streams, fill an array shared across processes only when every process stored identical bytes. A shared
POSIX filesystem is required for multiple processes because a process may read shards written by another. Run only one
writer per path at a time.

A concrete template from `bundle.init(sharded_params)` may contain uncommitted scalar counters on a single device. The
loader preserves their ability to move onto the mesh when JIT compiles the next update. An explicitly placed template
leaf restores to its requested sharding.

Writers create immutable generations and atomically replace a small index after every participant has written and synced
its shards. A failed write leaves the previous completed generation readable. Incomplete generations are never loaded;
administrators can remove them after excluding concurrent writers and readers. Old generations remain available until
separately retired. File checksums do not replace a signed or otherwise authenticated artifact inventory.

Logical checkpoints using fingerprint format v1 but without `state_schema` remain loadable through the trusted path.
Pass `template=` to `restore_state_checkpoint` when qualifying such a checkpoint's tree. The array reader requires a
checkpoint produced with the new structural schema and does not load pickle files. The pickle helper now also writes
through a temporary file before replacing its destination, but its read path still executes pickle and requires
`trusted=True`.

Auxinax does not restore checkpoints written by Rollfast 1.x, the package's name before 2.0.0. Their format tags and
recorded module paths name `rollfast`, and every loader raises `OptimizerStateRestoreError` saying the checkpoint was
written by Rollfast 1.x. Finish or restore those runs with Rollfast 1.x.

Meristax model/delta serialization remains separate. Save the Meristax model or fine-tuning bundle with Meristax, and
save the Auxinax optimizer state alongside it with the same training step metadata.

For evaluation, retain the matching model-state snapshot and successful-update count in the checkpoint. Pass the loaded
checkpoint to `bind_evaluation_view` with an explicit view and both artifact IDs; the returned model, model state and
view metadata can then travel together to validation or export. See [Fine-Tuning Averaging](averaging.md) for an
example.

## Weighted accumulation windows

Pass the `AccumulationState` returned by `make_accumulating_loss_bundle_update_step` as `accumulation=` when saving
between microbatches. Initialize the restore template with the same `AccumulationConfig`. The external window has its
own step count, normalizer policy, accumulation dtype and optional Flora settings. Strict restore checks those settings
even though the inner optimizer uses one accumulation step. An older window without recorded settings can resume from an
empty boundary using a freshly initialized template. A pending legacy window needs a checkpoint from before the window
began.

## Changing training stages

`reconfigure_optimizer` matches parameter state by logical ID, optimizer family and buffer role. It transfers a
projection or preconditioner together with its associated moments. A changed group label is eligible under
`preserve_shared`. Use `preserve_exact_group` to require the same label. The migration report lists which buffers the
new stage inherited and which it initialized. Its `reset_param_leaves` identifies shared parameters whose optimizer
state was reinitialized. Choose `counter_policy="continue_global_step"` to resume compatible optimizer and schedule
counts. When source groups merge, their counts must agree to transfer the grouped state. The report's `clock_behavior`
records whether each kind of clock was preserved, reset or mixed across groups. For clocks absent from the target it
shows the selected policy.

## Composite step state

`make_step_state_checkpoint` packages a `FineTuneStepState` from `make_finetune_update_step` or
`make_finetune_sam_step`: the optimizer state, master parameters, accumulation record, model state, loss scale, RNG
streams, counters and optional AdaLoRA controller state. Include the same controller tree in the restore template.
Restoring these components preserves the stochastic-rounding stream used by `parameter_rounding="stochastic"`. Averaging
and projection state held inside the optimizer travels with it. Store separately any application-owned EMA, SWA,
projection or Schedule-Free fields on the step state.

```python
checkpoint = axft.make_step_state_checkpoint(
    optim,
    step_state,
    model_checkpoint_id=training_model_id,
)
axft.save_array_state_checkpoint("optimizer.axarr", checkpoint, limits=limits)

template = axft.make_step_state_checkpoint(
    optim,
    axft.init_finetune_step_state(optim, trainable, model_state=model_state),
    model_checkpoint_id=training_model_id,
)
loaded = axft.load_array_state_checkpoint(
    "optimizer.axarr",
    optim,
    template=template,
    model_checkpoint_id=training_model_id,
    applied_updates=applied_updates,
    limits=limits,
)
step_state = axft.step_state_from_checkpoint(loaded)
```

A checkpoint whose precision policy keeps master parameters should store them: rebuilding masters from the rounded model
weights loses the residual updates that only the masters held. `make_state_checkpoint` warns when they are omitted and
raises for `master_params="always"`. With `parameter_rounding="stochastic"`, it requires the RNG streams.

`RNGStreams`, `StepCounters`, and `FineTuneStepState` are registered PyTrees. The array checkpoint schema describes
`RNGStreams` and `StepCounters` field by field. Manifests written before the `parameter_rounding`, `min_loss_scale`, and
`max_loss_scale` precision fields existed compare as if they held the defaults.
