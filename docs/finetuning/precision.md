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

## Modes

| `report.precision.mode`  | Trainable storage    | Where updates accumulate                                                    | Extra bytes per parameter | Preset                                             |
| ------------------------ | -------------------- | --------------------------------------------------------------------------- | ------------------------- | -------------------------------------------------- |
| `full_precision`         | float32 or wider     | The parameters                                                              | 0                         | `PrecisionConfig()`                                |
| `master_mixed_precision` | BF16/FP16 model copy | Float32 masters, cast back to the model dtype with round-to-nearest         | 4                         | `bf16_mixed_precision()`, `fp16_mixed_precision()` |
| `master_free_stochastic` | BF16                 | The BF16 parameters, through stochastic rounding of each float32 update sum | 0                         | `bf16_master_free_precision()`                     |
| `master_free_nearest`    | BF16/FP16            | The parameters with round-to-nearest; updates below half a spacing vanish   | 0                         | `PrecisionConfig(master_params="never")`           |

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

A rejected update leaves parameters, masters, optimizer state, and model state unchanged, and does not advance the
forward or stochastic-rounding RNG streams. `StatefulStepInfo.grads_finite` covers the primary objective and gradients
separately from `update_applied`, so a finite gradient whose update leaves the model dtype's range shows as a rejected
update.

## Loss scaling

FP16 gradients need loss scaling to stay above the FP16 subnormal range. `loss_scale="static"` multiplies the loss by
`static_loss_scale`. `loss_scale="dynamic"` starts there, multiplies the scale by `backoff_factor` after a gradient
overflow, and by `growth_factor` after `growth_interval` consecutive successful steps; with accumulation, each
microbatch call is a step. The scale stays within `[min_loss_scale, max_loss_scale]`. Only gradient overflow lowers the
scale: a rejected update from finite gradients is not a scaling problem, so it leaves the scale unchanged.

## Gradient accumulation

With `accumulation_steps > 1`, call `make_finetune_update_step` once per microbatch. The optimizer state owns the
window, so `FineTuneStepState.accumulation` tracks only its position. A nonfinite microbatch discards its whole window
at the boundary; this relies on the bundle's finite guard, so accumulation requires `GradientPolicy(nonfinite="skip")`,
the default. `counters.successful_update`, `counters.schedule_step`, and `info.update_applied` count applied updates;
`counters.microstep` counts calls.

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

Stochastic rounding folds the parameter partition index into the RNG key. Parameter shards draw independent noise, and
replicas share the draw so replicated parameters stay identical. [Multi-device training](../distributed.md) covers axis
names and sharding policies.

## Checkpoints

Save a composite state with `make_step_state_checkpoint` and rebuild it with `step_state_from_checkpoint`; see
[optimizer state and checkpoints](state_and_checkpoints.md#composite-step-state). The checkpoint stores the masters,
loss scale, rounding stream, and counters, so a resumed run continues exactly. `make_state_checkpoint` warns when the
policy keeps masters but the checkpoint omits them, and requires the RNG streams for stochastic parameter rounding.

## Field semantics

| Field                          | Effect                                                                                                                                                                     |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `expected_model_compute_dtype` | Recorded metadata. Auxinax never casts the model; the trainable tree's dtypes define the model copy.                                                                       |
| `gradient_dtype`               | Gradients are cast to this dtype after unscaling, before the optimizer.                                                                                                    |
| `accumulation_dtype`           | Must equal `AccumulationConfig.accumulate_dtype`.                                                                                                                          |
| `master_params`                | `"auto"`, `"always"`, or `"never"`.                                                                                                                                        |
| `master_param_dtype`           | At least float32 when masters are kept.                                                                                                                                    |
| `moment_dtype`                 | Moment storage (overridden to FP32 on `"quant.scale"` / `"quant.zero_point"` groups). `report.precision.moment_rounding` states whether BF16 moments round stochastically. |
| `preconditioner_dtype`         | Kron preconditioner storage; other optimizers reject a non-float32 value.                                                                                                  |
| `update_compute_dtype`         | Float32 only; Auxinax optimizers compute updates in float32.                                                                                                               |
| `cast_back`                    | `"nearest"` only.                                                                                                                                                          |
| `parameter_rounding`           | `"nearest"` or `"stochastic"`; `"stochastic"` requires `master_params="never"` and BF16 parameters.                                                                        |

Builders accept a full `precision=PrecisionConfig(...)`. Their `moment_dtype` and `preconditioner_dtype` arguments are
shorthands for the same fields and must agree with `precision` when both are given.

## Diagnostics

- `optimizer_state_memory_summary(optim, state, master_params=state.master_params)` and
  `estimate_optimizer_state_memory(plan, optim, include_master_params=True)` count masters under `"master_params"`.
- `low_precision_update_metrics(params, updates, storage_dtype=None)` returns parameter and update RMS, their ratio, and
  `below_half_spacing_fraction`: the fraction of nonzero updates that round-to-nearest storage would discard. It is
  JIT-compatible.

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
