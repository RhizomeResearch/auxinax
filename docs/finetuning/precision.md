# Low-Precision Fine-Tuning

Training with BF16 or FP16 parameters halves the memory of the model, but a low-precision weight cannot absorb an update
much smaller than its own spacing: with round-to-nearest the update is lost. `axft.PrecisionConfig` decides where
updates accumulate so that they are not. This page covers the three presets, the step that honors them, loss scaling for
FP16, and how to diagnose a run that stalls. For stochastic rounding outside a fine-tuning plan, see
[low precision](../low-precision.md).

## BF16 parameters with float32 masters

The standard setup keeps a float32 "master" copy of every trainable parameter. Updates accumulate in the masters, and
the BF16 parameters the model computes with are a rounded view of them. Auxinax never casts your model: build one plan
from the float32 model and one from its BF16 copy, compile on the BF16 plan, and pass the float32 weights as the
masters.

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.finetune as axft
import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=4,
    key=jr.key(0),
)
labels = jnp.arange(16) % 4
images = jr.normal(jr.key(1), (16, 3, 16, 16)) + labels[:, None, None, None]


def to_bf16(tree):
    return jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


spec = mxft.TrainableSpec(mode="full")
fp32_plan = mxft.prepare_finetune(model, trainable=spec)
plan = mxft.prepare_finetune(to_bf16(model), trainable=spec)


def loss_fn(model, model_state, key, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(
        images.astype(jnp.bfloat16)
    )
    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits.astype(jnp.float32), labels
    ).mean()
    return loss, model_state


def train(optim, steps=20):
    masters = (
        {"master_params": fp32_plan.trainable}
        if optim.report.precision.master_params
        else {}
    )
    state = axft.init_finetune_step_state(optim, plan.trainable, rng_seed=0, **masters)
    step = eqx.filter_jit(axft.make_finetune_update_step(loss_fn, optim))
    trainable, losses = plan.trainable, []
    for _ in range(steps):
        trainable, state, info = step(trainable, state, plan.frozen, images, labels)
        losses.append(float(info.value))
    return trainable, state, losses


optim = axft.adamw_from_plan(
    plan, total_steps=20, base_lr=3e-3, precision=axft.bf16_mixed_precision()
)
print(optim.report.precision)

trainable, state, losses = train(optim)
print(
    f"loss {losses[0]:.3f} -> {losses[-1]:.3f}",
    {str(leaf.dtype) for leaf in jax.tree.leaves(trainable)},
)
assert losses[-1] < losses[0]
```

```text
master_mixed_precision: params=bfloat16 masters=float32 cast_back=nearest moments=float32 loss_scale=none
```

`make_finetune_update_step` is the step to use with any precision policy. It carries the masters, loss scale, RNG
streams and counters in one `axft.FineTuneStepState`, and its loss function takes and returns the model state and a
forward key: `loss_fn(model, model_state, key, *args) -> (loss, new_model_state)`. [Training steps](training_steps.md)
describes it in full.

Every compiled bundle resolves the policy against the plan and reports the result in `optim.report.precision` (an
`axft.PrecisionReport`), which the manifest records as `resolved_precision`. Read it before training: it names the mode
you actually got.

## Switch to master-free stochastic rounding

When the four bytes per parameter of the masters matter, drop them and round each update stochastically instead. The
only change is the preset:

```python docs-test:requires=meristax,equinox
master_free = axft.adamw_from_plan(
    plan, total_steps=20, base_lr=3e-3, precision=axft.bf16_master_free_precision()
)
print(master_free.report.precision)

_, master_free_state, losses = train(master_free)
print(
    f"loss {losses[0]:.3f} -> {losses[-1]:.3f}", master_free_state.master_params is None
)
assert losses[-1] < losses[0]
```

```text
master_free_stochastic: params=bfloat16 masters=none parameter_rounding=stochastic moments=bfloat16 (stochastic rounding) loss_scale=none
```

The rounding keys come from a checkpointed RNG stream in the step state that advances only with applied updates, so a
resumed run continues exactly. `axft.fp16_mixed_precision()` is the third preset: FP16 parameters with float32 masters
and dynamic [loss scaling](#loss-scaling).

## BF16 parameters with 24-bit split masters and companded moments

Use `axft.bf16_split_master_precision()` to keep updates smaller than one BF16 spacing while storing three bytes per
parameter. During training, the forward pass reads BF16. The optimizer reconstructs each weight in FP32 using a one-byte
signed residual from `FineTuneStepState.master_params`. FP32 and wider leaves have no residual. The 24 bits describe
storage. The residual is quantized, so an arbitrary FP32 weight can change on an encode/decode round trip.

At ordinary magnitudes, one residual code spans about `1/254` of a BF16 spacing. Nearest rounding loses updates below
half a code. For a long low-learning-rate tail, consider `stochastic_rounding=True` and checkpoint the RNG state. Use
full masters when you need the exact FP32 value between steps. A zero update preserves both halves, including during a
group freeze. A projection supplied to the optimizer still applies to every accepted candidate and may change an
otherwise frozen coordinate.

With `axft.StateQuantizationConfig(enabled=True, codec="companded")`, each eligible AdamW moment costs roughly 1.0625
bytes per element. A fully eligible BF16 parameter and its two moments then occupy **5.125 bytes** versus 14 with
separate FP32 masters and FP32 moments. Budget separately for ineligible leaves, scales on partial blocks, counters,
averages and transient buffers.

```python docs-test:requires=meristax,equinox
import auxinax as ax

# Preserve the information in the initial FP32 weights up to residual rounding.
split_visible, split_residuals = axft.split_bf16_params(
    fp32_plan.trainable, template=plan.trainable
)
split_optim = axft.adamw_from_plan(
    plan,
    total_steps=20,
    base_lr=3e-3,
    precision=axft.bf16_split_master_precision(stochastic_rounding=False),
    state_quantization=axft.StateQuantizationConfig(
        enabled=True,
        codec=ax.CompandedCodec(group_size=32, min_size=256),
    ),
)
print(split_optim.report.precision)

split_state = axft.init_finetune_step_state(
    split_optim,
    split_visible,
    master_params=split_residuals,
    rng_seed=0,
)
split_step = eqx.filter_jit(axft.make_finetune_update_step(loss_fn, split_optim))
trainable_s = split_visible
split_losses = []
for _ in range(20):
    trainable_s, split_state, info_s = split_step(
        trainable_s, split_state, plan.frozen, images, labels
    )
    split_losses.append(float(info_s.value))

# Reconstruct 24-bit weights for export/eval and inspect codec + split residual health.
weights_24 = axft.reconstruct_split_params(trainable_s, split_state.master_params)
health = axft.codec_state_health(
    split_state.optimizer_state, master_residuals=split_state.master_params
)
print(
    f"split+companded loss {split_losses[0]:.3f} -> {split_losses[-1]:.3f}",
    f"sat={float(health['split_residual_saturation_fraction']):.3f}",
)
assert split_losses[-1] < split_losses[0]
assert int(health["nonfinite_scale_count"]) == 0
```

Pass `stochastic_rounding=True` to `bf16_split_master_precision` when training with tiny learning-rate tails where
sub-24-bit updates benefit from unbiased stochastic residual rounding. Note that `master_params="split"` is rejected on
BF16 QAT latent weights (`FakeQuantized` / `"quant.latent"` tags—keep QAT latent weights in FP32) and on
`ScheduleFreeConfig`, while QLoRA setups (frozen quantized base + BF16 LoRA adapters) are fully supported.

### Loading real vision datasets

In production fine-tuning, replace the synthetic `(images, labels)` tensors above with batches streamed from your
dataset loader and cast input batches to BF16 on device. The helper below shows the batch-iterator pattern runnable on
NumPy/JAX arrays, followed by drop-in loaders for HuggingFace `datasets` (e.g., CIFAR-10 / Fashion-MNIST / Food-101 /
ImageNet) and Google `grain` (see also the local CIFAR-10 / Fashion-MNIST benchmark setup in
[benchmark notes](../../benchmarks/finetuning/README.md#cifar-10-convolution-comparisons)):

```python docs-test:requires=meristax,equinox
import numpy as np


def iter_array_batches(x_np, y_np, *, batch_size, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x_np))
    for start in range(0, len(order) - batch_size + 1, batch_size):
        idx = order[start : start + batch_size]
        yield (
            jnp.asarray(x_np[idx], dtype=jnp.bfloat16),
            jnp.asarray(y_np[idx], dtype=jnp.int32),
        )


x_host = np.asarray(images, dtype=np.float32)
y_host = np.asarray(labels, dtype=np.int32)
for batch_x, batch_y in iter_array_batches(x_host, y_host, batch_size=8, seed=0):
    trainable_s, split_state, info_s = split_step(
        trainable_s, split_state, plan.frozen, batch_x, batch_y
    )
assert bool(info_s.update_applied)
```

```python docs-test:skip
# Example 1: HuggingFace `datasets` (e.g., CIFAR-10 or ImageNet-1k) with CHW normalization.
from datasets import load_dataset
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess_one(image):
    arr = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    return (arr.transpose(2, 0, 1) - MEAN) / STD  # CHW for Meristax ViTs


def preprocess_hf(batch):
    imgs = np.stack([preprocess_one(im) for im in batch["img"]])
    return {"image": imgs, "label": np.asarray(batch["label"], dtype=np.int32)}


raw_ds = load_dataset("uoft-cs/cifar10", split="train")
hf_ds = raw_ds.with_transform(preprocess_hf)
for batch in hf_ds.shuffle(seed=0).iter(batch_size=64, drop_last_batch=True):
    imgs = jnp.asarray(batch["image"], dtype=jnp.bfloat16)
    lbls = jnp.asarray(batch["label"], dtype=jnp.int32)
    trainable_s, split_state, info_s = split_step(
        trainable_s, split_state, plan.frozen, imgs, lbls
    )

# Example 2: Google `grain` deterministic multi-worker loader (per-example MapTransform + Batch).
import grain.python as grain


class PreprocessImage(grain.MapTransform):
    def map(self, record):
        return {
            "image": preprocess_one(record["img"]),
            "label": np.int32(record["label"]),
        }


sampler = grain.IndexSampler(
    num_records=len(raw_ds),
    shuffle=True,
    seed=0,
    num_epochs=1,
    shard_options=grain.NoSharding(),
)
loader = grain.DataLoader(
    data_source=raw_ds,
    sampler=sampler,
    operations=[PreprocessImage(), grain.Batch(batch_size=64, drop_remainder=True)],
    worker_count=4,
)
for batch in loader:
    imgs = jnp.asarray(batch["image"], dtype=jnp.bfloat16)
    lbls = jnp.asarray(batch["label"], dtype=jnp.int32)
    trainable_s, split_state, info_s = split_step(
        trainable_s, split_state, plan.frozen, imgs, lbls
    )
```

## Modes

| `report.precision.mode`  | Trainable storage    | Where updates accumulate                                                                 | Extra bytes per parameter (masters + AdamW moments) | Preset                                                                    |
| ------------------------ | -------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------- |
| `full_precision`         | float32 or wider     | The parameters                                                                           | 0 + 8 = 8 B (12 B total)                            | `PrecisionConfig()`                                                       |
| `master_mixed_precision` | BF16/FP16 model copy | Float32 masters, cast back to the model dtype with round-to-nearest                      | 4 + 8 = 12 B (14 B total)                           | `bf16_mixed_precision()`, `fp16_mixed_precision()`                        |
| `master_split_bf16`      | BF16                 | 24-bit `(bf16, int8)` split weights (1 B `int8` residuals; optional stochastic rounding) | 1 + 2.125 = 3.125 B (~5.125 B total with companded) | `bf16_split_master_precision()` + `StateQuantizationConfig(enabled=True)` |
| `master_free_stochastic` | BF16                 | The BF16 parameters, through stochastic rounding of each float32 update sum              | 0 + 2.125 = 2.125 B (~4.125 B total with companded) | `bf16_master_free_precision()`                                            |
| `master_free_nearest`    | BF16/FP16            | The parameters with round-to-nearest; updates below half a spacing vanish                | 0 + 8 = 8 B (10 B total)                            | `PrecisionConfig(master_params="never")`                                  |

With float32 masters, the cast-back does not need stochastic rounding: the masters keep every residual update, and the
model copy is only a rounded view of them, so `cast_back` supports only `"nearest"`. Stochastic rounding replaces the
masters when their four bytes per parameter matter. It rounds each parameter up or down with probabilities that make the
stored value correct in expectation, so updates smaller than the BF16 spacing still move the parameters on average. It
applies to BF16 parameters only; FP16 parameters need masters and loss scaling. `master_free_nearest` is reported with a
warning because small updates are lost; it suits short runs whose updates stay well above the BF16 spacing.

`master_params="auto"` creates masters when any trainable leaf is BF16 or FP16. A master leaf never has less precision
than its model leaf, and complex leaves keep complex masters. Groups matching `"quant.scale"` or `"quant.zero_point"`
always store optimizer moments in float32 (reported as `"adamw_fp32_moments"` in `group_table()`) even when
`PrecisionConfig(moment_dtype=jnp.bfloat16)` or `bf16_master_free_precision()` is used. When a bundle carries a
`project_params_fn` ([feasibility projection](training_steps.md#feasibility-projection)), guarded master steps project
FP32 masters before casting down to the visible parameters and preserve nonfinite overflows elementwise so saturating
projections never hide an overflow from rollback.

SOAP, Shampoo, GaLore, APOLLO, LoRA-FA and LoRA-Pro return FP32 parameter deltas for BF16 and FP16 gradients. A
learning-rate-scaled update can be smaller than the smallest representable FP16 value. Pass the delta directly to the
master update or to `auxinax.apply_updates` so parameter rounding happens once. An FP32 delta uses four bytes per
element if the training step materializes it separately.

## Steps that honor the policy

Use the composite steps, which carry masters, loss scale, RNG streams, and counters in one `FineTuneStepState` PyTree
and therefore run under `jax.jit` and `jax.lax.scan`. Auxinax never casts the model: partition the float32 model as
`fp32_plan`, then its BF16 copy as `plan`. Compile the bundle on `plan`, because `master_params="auto"` resolves against
the dtypes of the plan it compiles, and pass the float32 partition as the masters:

```python docs-test:requires=meristax,equinox
optim = axft.adamw_from_plan(
    plan, total_steps=20, precision=axft.bf16_mixed_precision()
)
state = axft.init_finetune_step_state(
    optim,
    plan.trainable,
    master_params=fp32_plan.trainable,  # The original float32 weights, before the cast.
    rng_seed=0,
)
step = eqx.filter_jit(axft.make_finetune_update_step(loss_fn, optim))
trainable, state, info = step(plan.trainable, state, plan.frozen, images, labels)
print(bool(info.update_applied), bool(info.grads_finite))
```

`loss_fn(model, model_state, key, *args)` returns `(loss, new_model_state)`. Without `master_params`, the state builds
masters by upcasting `plan.trainable`, which keeps the rounding already applied to the weights; nothing is lost when the
published weights are BF16. The masters must have the model parameters' structure and shapes, and at least their
precision. Pass them only when `optim.report.precision.master_params` is true: a policy that keeps no masters rejects
them.

| Helper                                                                           | Masters | Loss scaling | Stochastic parameter rounding | Notes                                                 |
| -------------------------------------------------------------------------------- | ------- | ------------ | ----------------------------- | ----------------------------------------------------- |
| `make_finetune_update_step`                                                      | Yes     | Yes          | Yes                           | Supports gradient accumulation                        |
| `make_finetune_sam_step`                                                         | Yes     | Yes          | Yes                           | Requires `accumulation_steps=1`                       |
| `make_stateful_loss_scaled_master_update_step`                                   | Yes     | Yes          | Yes                           | Separate state arguments                              |
| `make_loss_scaled_master_update_step`                                            | Yes     | Yes          | Rejected: carries no RNG      | Pure-loss variant                                     |
| `make_master_update_step`, `make_plan_master_update_step`                        | Yes     | No           | Rejected: carries no RNG      | Uses the configured finite guard                      |
| `make_stateful_sam_step`                                                         | No      | No           | Yes                           | Updates the supplied parameters                       |
| `make_update_step`, `make_plan_update_step`, `make_sam_step`, `LossBundle` steps | No      | No           | Rejected                      | Warn when the bundle keeps masters or scales the loss |

The helpers that take masters and loss-scale state as separate arguments return `None` for masters when the policy keeps
none. When the policy keeps masters or scales the loss, pass those states from the first call: a `None` argument is
filled in on that call, which changes the argument structure, retraces a jitted step, and no longer matches a checkpoint
template built before training. `init_finetune_step_state` creates every component up front, so the composite steps keep
one structure from the start.

A rejected parameter update preserves the parameters, masters and optimizer moments. A failed optimizer attempt can
still advance an attempt-based schedule. A finite microbatch may advance the forward stream before its window closes.
Only an applied update advances the rounding stream. `StatefulStepInfo.grads_finite` covers the primary objective and
gradients separately from `update_applied`, so a finite gradient whose update leaves the model dtype's range shows as a
rejected update.

## Loss scaling

FP16 gradients need loss scaling to stay above the FP16 subnormal range. `loss_scale="static"` multiplies the loss by
`static_loss_scale`. `loss_scale="dynamic"` starts there, multiplies the scale by `backoff_factor` after a nonfinite
primary loss or unscaled gradient, and by `growth_factor` after `growth_interval` consecutive successful steps; with
accumulation, each microbatch call is a step. The scale stays within `[min_loss_scale, max_loss_scale]`. A candidate
update that overflows while the loss and gradients are finite leaves the scale unchanged. An observer-only failure
allows the optimizer to commit, so the scale can still grow on schedule.

## Gradient accumulation

With `accumulation_steps > 1`, call `make_finetune_update_step` once per microbatch. The optimizer state owns the
gradients. `FineTuneStepState.accumulation` tracks the position and any pending observer state. A nonfinite loss or
gradient discards its whole window at the boundary; this relies on the bundle's finite guard, so accumulation requires
`GradientPolicy(nonfinite="skip")`, the default. Use `info.update_applied` to identify a successful update and
`counters.successful_update` to count them. `counters.schedule_step` follows the selected clock and `counters.microstep`
counts calls.

The finite guard checks the primary objective as well as its gradients. After a discarded FP16 window, replay all of its
microbatches at the backed-off loss scale to recover that training data. Preserve the inputs, randomness, and any model
state needed for an identical replay. With the composite step, a false `info.update_applied` and a zero
`state.accumulation.microsteps_in_window` identify a discarded window. A positive position means the window is still
pending.

Dense accumulation performs its arithmetic in at least FP32 and passes the result to the inner transform without
rounding it to the incoming gradient dtype. `AccumulationConfig.accumulate_dtype` sets the buffer storage dtype;
`PrecisionConfig.accumulation_dtype` must match it. The microbatch sums of `make_sam_step` and the `LossBundle` steps
also accumulate in this dtype, so BF16 losses and gradients do not stall: a BF16 running sum of ones stops growing at
256\.

## Distributed training

The finite-update guard agrees over the same parameter partitions as global-norm clipping, even when clipping is
disabled. A nonfinite shard rejects the update for its whole parameter partition group. Independent replicas can make
separate decisions when their local gradients have not been synchronized.

For both master-free BF16 parameters and split-master residuals, stochastic rounding uses the
[same partition axes](../distributed.md#partitioned-parameters) as the finite-update guard. With
`axis_name=("data", "model")` and `replicated_axis_names="data"`, it folds only the model index into the rounding key.
Explicit `partition_axis_names="model"` gives the same draws. Start replicas from the same RNG state and synchronize
their gradients to keep their parameters identical.

## Checkpoints

Save a composite state with `make_step_state_checkpoint` and rebuild it with `step_state_from_checkpoint`; see
[optimizer state and checkpoints](state_and_checkpoints.md#composite-step-state). The checkpoint stores the masters,
loss scale, rounding stream, and counters, so a resumed run continues exactly. `make_state_checkpoint` warns when the
policy keeps masters but the checkpoint omits them, and requires the RNG streams for stochastic parameter rounding.

## Field semantics

| Field                          | Effect                                                                                                                                    |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `expected_model_compute_dtype` | Recorded metadata. Auxinax never casts the model; the trainable tree's dtypes define the model copy.                                      |
| `gradient_dtype`               | Gradients are cast to this dtype after unscaling, before the optimizer.                                                                   |
| `accumulation_dtype`           | Must equal `AccumulationConfig.accumulate_dtype`.                                                                                         |
| `master_params`                | `"auto"`, `"always"`, `"never"`, or `"split"` (`int8` residuals on BF16 leaves, `None` on `>= float32`).                                  |
| `master_param_dtype`           | At least float32 when masters are kept (must be `float32` under `"split"`).                                                               |
| `moment_dtype`                 | Moment storage (overridden to FP32 on `"quant.scale"` / `"quant.zero_point"` groups; inherited by codecs whose `fallback_dtype is None`). |
| `preconditioner_dtype`         | Kron real factors support FP32 or BF16. Complex factors use complex64. Other optimizers require the default FP32 setting.                 |
| `update_compute_dtype`         | Float32 only; Auxinax optimizers compute updates in float32.                                                                              |
| `cast_back`                    | `"nearest"` (`report.precision.cast_back` reports `"split_bf16_int8"` under `master_params="split"`).                                     |
| `parameter_rounding`           | `"nearest"` or `"stochastic"`; `"stochastic"` requires `master_params in {"never", "split"}` and BF16 parameters.                         |

Builders accept a full `precision=PrecisionConfig(...)`. Their `moment_dtype` and `preconditioner_dtype` arguments are
shorthands for the same fields and must agree with `precision` when both are given.

## Diagnostics

- `optimizer_state_memory_summary(optim, state, master_params=state.master_params)` and
  `estimate_optimizer_state_memory(plan, optim, include_master_params=True)` count masters (including `1 B/elem` split
  `int8` residuals) under `"master_params"`.
- `low_precision_update_metrics(params, updates, storage_dtype=None, master_residuals=None)` returns parameter and
  update RMS, their ratio, and `below_half_spacing_fraction` (using 24-bit split spacing when `master_residuals` is
  supplied). It is JIT-compatible.
- `codec_state_health(state, master_residuals=None, partition_axes=None)` reports non-finite value/scale counts,
  zero/floor-clamped scale fractions, all-zero group fraction, and `split_residual_saturation_fraction` (`|r| == 127`)
  when `master_residuals` is supplied.

[`examples/finetuning/low_precision.py`](../../examples/finetuning/low_precision.py) compares the BF16 modes on a small
problem and resumes a run from a step-state checkpoint.

## Troubleshooting

| Symptom                                                                   | Cause and fix                                                                                                                   |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| BF16 loss plateaus early                                                  | The report says `master_free_nearest`. Keep masters or use `bf16_master_free_precision()`; check `below_half_spacing_fraction`. |
| `parameter_rounding='stochastic' ... carries no RNG`                      | The helper has no RNG streams. Use `make_finetune_update_step` or another RNG-aware step.                                       |
| `FineTuneStepState.master_params is None but ... keeps master parameters` | Build the state with `init_finetune_step_state` instead of replacing its masters with `None`.                                   |
| `the precision policy keeps no master parameters`                         | The policy updates the parameters directly. Pass masters only when `report.precision.master_params` is true.                    |
| Warning that the checkpoint omits master parameters                       | Use `make_step_state_checkpoint`, pass `master_params`, or set `master_params="never"` for direct loops.                        |
| `accumulation requires GradientPolicy(nonfinite='skip')`                  | The composite steps discard nonfinite windows through the finite guard.                                                         |
| `PrecisionConfig.accumulation_dtype must match`                           | Set the accumulation dtype on `AccumulationConfig`, and the same value on `PrecisionConfig`.                                    |
| FP16 loss scale stays at `min_loss_scale`                                 | Gradients overflow even unscaled. Lower the learning rate, clip gradients, or train in BF16.                                    |

## Related pages

- [Low precision](../low-precision.md): stochastic rounding with the core `ax.apply_updates`, outside a plan.
- [Training steps](training_steps.md): every step factory and the `FineTuneStepState` fields.
- [Memory and diagnostics](memory.md): measuring masters, moments and preconditioners.
- [Optimizer state and checkpoints](state_and_checkpoints.md#composite-step-state): saving the whole step state.
