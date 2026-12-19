# Training steps

A step factory turns a loss function and an optimizer bundle into a function that performs one update: compute the loss
and its gradients, run the optimizer, apply the result. This page lists the factories, the loss contract each one
expects, and what the returned step takes and returns. All of them return pure functions that you compile with
`eqx.filter_jit` or `jax.jit`.

| You need                                                                                                          | Use                                                                         |
| ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| A plain float32 fine-tune                                                                                         | [`make_plan_update_step`](#the-standard-step)                               |
| The same, with a loss that takes the trainable tree instead of the combined model                                 | [`make_update_step`](#the-standard-step)                                    |
| Your own loop around the optimizer                                                                                | [`optim.update` or `optim.update_with_status`](#writing-your-own-loop)      |
| BF16/FP16 with master parameters, loss scaling or stochastic rounding; model state; RNG; one checkpointable state | [`make_finetune_update_step`](#the-composite-step) with `FineTuneStepState` |
| Several losses or metrics with their own normalizers, or exact weighted accumulation                              | [Loss-bundle steps](#loss-bundles)                                          |
| Sharpness-aware minimization                                                                                      | [SAM and ASAM](sam.md)                                                      |
| To record a batch that has no training targets                                                                    | [`make_skip_attempt_step`](#skipping-a-batch)                               |

## The standard step

`axft.make_plan_update_step(plan, loss_fn, optim)` is the step for an ordinary fine-tune. The examples use a tiny
randomly initialized Vision Transformer so that they run offline on CPU.

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax as ax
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


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
optim = axft.compile_optimizer(
    plan, recipe=axft.full_ft_adamw(total_steps=20, base_lr=3e-3)
)

step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
trainable, opt_state = plan.trainable, optim.init(plan.trainable)
losses = []
for _ in range(20):
    trainable, opt_state, loss = step(trainable, opt_state, images, labels)
    losses.append(float(loss))
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < losses[0]

finetuned = plan.combine(trainable)
```

```text
loss 1.371 -> 0.737
```

| Factory                                                                  | Loss contract                                       |
| ------------------------------------------------------------------------ | --------------------------------------------------- |
| `axft.make_plan_update_step(plan, loss_fn, optimizer, *, has_aux=False)` | `loss_fn(plan.combine(trainable), *args, **kwargs)` |
| `axft.make_update_step(loss_fn, optimizer, *, has_aux=False)`            | `loss_fn(trainable, *args, **kwargs)`               |

Both return `step(trainable, opt_state, *args, **kwargs) -> (trainable, opt_state, value)`. The step differentiates the
loss with respect to `trainable`, calls `optimizer.update`, and applies the updates with round-to-nearest. With
`has_aux=True` the loss returns `(loss, aux)` and the step returns that pair as `value`. `make_update_step` suits plans
without a `combine` method and losses that rebuild the model themselves.

These steps update the parameters you pass directly. They keep no master parameters and apply no loss scaling, and they
warn when the bundle's precision policy asks for either; use the [composite step](#the-composite-step) for low-precision
training. With `accumulation_steps=k`, each call is one microbatch and the returned parameters change on every `k`-th
call ([accumulation](configuration.md#gradient-accumulation)).

For a real loss on [complex parameters](../concepts/optimizer-routing.md#complex-parameters), the step conjugates JAX's
cotangents once before optimization. A custom differentiation hook should return the same cotangents as
`jax.value_and_grad`. Auxiliary values, observations and model state pass through unchanged.

## Writing your own loop

A bundle is an Optax transformation with a report attached. Apply updates with `optim.apply_updates` (which resolves
default stochastic rounding from `precision_config` and runs `project_params_fn` when configured) or
`ax.apply_updates(..., stochastic=False)` for plain round-to-nearest ([low precision](../concepts/low-precision.md)).
Use `optim.update_with_status` instead of `optim.update` when the loop needs to distinguish an open window, an applied
update and a rejection. Commit the candidate parameters only when `status.update_applied` is true. Projection or
stochastic rounding can change a weight even with a zero delta.

```python docs-test:requires=meristax,equinox
accumulating = axft.adamw_from_plan(
    plan, total_steps=5, base_lr=3e-3, accumulation_steps=4
)


@eqx.filter_jit
def micro_step(trainable, opt_state, images, labels):
    loss, grads = jax.value_and_grad(
        lambda t: loss_fn(plan.combine(t), images, labels)
    )(trainable)
    updates, opt_state, status = accumulating.update_with_status(
        grads, opt_state, trainable
    )
    trainable = jax.lax.cond(
        status.update_applied,
        lambda p: accumulating.apply_updates(p, updates, stochastic=False),
        lambda p: p,
        trainable,
    )
    return trainable, opt_state, loss, status


trainable, opt_state = plan.trainable, accumulating.init(plan.trainable)
applied_updates = 0
for index in range(8):  # two windows of four microbatches
    batch = slice(4 * (index % 4), 4 * (index % 4) + 4)
    microbatch = images[batch] * (
        jnp.nan if index == 5 else 1.0
    )  # poison one microbatch of the second window
    trainable, opt_state, loss, status = micro_step(
        trainable, opt_state, microbatch, labels[batch]
    )
    applied_updates += int(status.update_applied)
    if not status.accumulating:
        print(index, "applied" if status.update_applied else "discarded")
print(applied_updates)
```

```text
3 applied
7 discarded
1
```

`update_with_status(grads, state, params)` returns `(updates, next_state, status)`; `update` keeps the two-value Optax
result. `status` is an `axft.UpdateStatus` of JAX scalars, of which exactly one of the first three is true:

| Field                  | True (or value) when                                                                                |
| ---------------------- | --------------------------------------------------------------------------------------------------- |
| `accumulating`         | The call added a microbatch to an open accumulation window                                          |
| `update_applied`       | The optimizer applied an update                                                                     |
| `window_discarded`     | The update, or the completed window, was rejected as nonfinite                                      |
| `microsteps_in_window` | Number of microbatches in the open window after this call (0 without accumulation or at a boundary) |

A completed but discarded window does not advance the optimizer's moments, weight decay, or EMA/SWA averages, and under
the default [schedule clock](configuration.md#schedule-clocks-and-skipped-attempts) it does not advance the schedule
either. Optax's `MultiSteps.gradient_step` counts completed windows, including discarded ones, so count training
progress with `status.update_applied`, as above. A legitimate all-zero gradient still applies AdamW weight decay, so do
not run an update for a batch that has no valid training targets; [skip it](#skipping-a-batch).

## The composite step

`axft.make_finetune_update_step` is the step to use when training is more than "float32 parameters and a loss": BF16 or
FP16 parameters with master parameters, loss scaling or stochastic rounding ([precision policies](precision.md)), a
model with mutable state, a loss that needs random keys, or a run whose whole state must be checkpointed and resumed
exactly. Everything that changes during training lives in one `axft.FineTuneStepState`, a PyTree, so the step runs under
`jax.jit` and `jax.lax.scan`:

```python docs-test:requires=meristax,equinox
def stateful_loss(model, model_state, key, images, labels):
    del key  # a stochastic forward would use it
    return loss_fn(model, images, labels), model_state


finetune_step = axft.make_finetune_update_step(stateful_loss, optim)


@eqx.filter_jit
def run(trainable, step_state, frozen):
    def body(carry, _):
        trainable, step_state, info = finetune_step(*carry, frozen, images, labels)
        return (trainable, step_state), info.value

    return jax.lax.scan(body, (trainable, step_state), length=10)


step_state = axft.init_finetune_step_state(optim, plan.trainable, rng_seed=0)
(trainable, step_state), losses = run(plan.trainable, step_state, plan.frozen)
print(
    f"loss {float(losses[0]):.3f} -> {float(losses[-1]):.3f}",
    int(step_state.counters.successful_update),
)
```

```text
loss 1.371 -> 0.901 10
```

Both composite steps require `plan.frozen` as the third argument, including for full fine-tuning. They reconstruct the
model from the two complementary trees before calling the loss. Pass the frozen tree through the outermost JIT as shown
above and exclude it from donation. Closing over a large backbone can embed gigabytes of constants.

To choose how the model state evolves, pass the policies explicitly when constructing the step.

```python docs-test:requires=meristax,equinox
configured_step = axft.make_finetune_update_step(
    stateful_loss,
    optim,
    state_policy="frozen",
    has_aux=False,
    model_state_aggregator=None,
    freeze_model_state_after_steps=None,
    pass_quantization_key=False,
)
assert int(step_state.counters.successful_update) == 10
```

- **Loss:** `loss_fn(model, model_state, forward_key, *args, **kwargs) -> (value, new_model_state)` (or accepting
  keyword `quantization_key=` when `pass_quantization_key=True`). `value` is the loss, or `(loss, aux)` with
  `has_aux=True`. Return the incoming `model_state` when the model has none. `forward_key` is a fresh key split from
  `step_state.rng.forward` on every call.
- **Step:** `step(trainable, step_state, frozen, *args, **kwargs) -> (trainable, step_state, info)`, where `trainable`
  is the tree the model computes with (the BF16 copy when there are masters) and `info` is an `axft.StatefulStepInfo`.

The step honors the bundle's precision policy and `project_params_fn`. With `accumulation_steps > 1` each call is one
microbatch, the optimizer state owns the gradient window, `step_state.accumulation` buffers pending `model_state`
atomically across microbatches, and a nonfinite microbatch discards its window; this requires
`GradientPolicy(nonfinite="skip")`, the default. [`make_finetune_sam_step`](sam.md) is the SAM counterpart and uses the
same state.

### Step state

`axft.init_finetune_step_state(bundle, trainable, *, model_state=None, master_params=None, rng_seed=0, state_policy=None, ...)`
builds the state. For [exact resume](state-and-checkpoints.md#composite-step-state) restore all fields together. If you
supply a partially accumulated `optimizer_state`, pass its matching `accumulation` record too. When
`accumulation.steps > 1` and `model_state is not None`, leaving `state_policy=None` (or passing
`"optimizer_step_aggregate"`) allocates a distinct zeroed `pending_model_state` template inside
`step_state.accumulation` so `donate_argnums` and window-atomic aggregation work out of the box; pass
`state_policy="frozen"` (or `"microbatch_sequential"` / `"external"`) to keep `pending_model_state=None` when your
frozen `model_state` is large.

| `FineTuneStepState` field | Content                                                                                      | Default from `init_finetune_step_state`                           |
| ------------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `optimizer_state`         | The bundle's Optax state                                                                     | `bundle.init` on the masters when they exist, else on `trainable` |
| `model_state`             | Mutable model state such as BatchNorm statistics                                             | `None`                                                            |
| `master_params`           | Float32 masters (`"auto"` / `"always"`), `int8` residuals (`"split"`), or `None` (`"never"`) | `axft.make_master_params(trainable, bundle.precision_config)`     |
| `accumulation`            | Window position, validity and any pending model state. The optimizer state holds gradients   | Empty window                                                      |
| `loss_scale`              | `axft.LossScaleState(loss_scale, growth_tracker)`, or `None` without loss scaling            | `axft.init_loss_scale_state(bundle.precision_config)`             |
| `counters`                | `axft.StepCounters`                                                                          | `axft.init_step_counters()`, all zero                             |
| `rng`                     | `axft.RNGStreams`                                                                            | `axft.init_rng_streams(rng_seed)`                                 |
| `adalora_state`           | The AdaLoRA controller's rank state, carried unchanged by the step                           | `None`                                                            |

When the policy keeps masters, pass `master_params` built from the original float32 weights; otherwise the masters are
upcast from the already rounded `trainable`. Supplied masters are rejected when the policy keeps none.

| `StepCounters` field        | Counts                                                                                  |
| --------------------------- | --------------------------------------------------------------------------------------- |
| `microstep`                 | Calls to the step, including skipped attempts                                           |
| `attempted_update`          | Calls that were not mid-window: applied, rejected or skipped                            |
| `successful_update`         | Applied updates                                                                         |
| `schedule_step`             | The schedule clock: applied updates by default, attempts under `step_counter="attempt"` |
| `rank_step`, `average_step` | Applied updates                                                                         |
| `loss_scale_growth_step`    | Committed calls under dynamic loss scaling, otherwise 0                                 |

`axft.init_rng_streams(seed)` creates the four named streams of `axft.RNGStreams`: `forward` (the loss's `forward_key`),
`sam` (SAM steps), `stochastic_rounding` (master-free BF16 updates), and `quantization` (derived via
`fold_in(root, 0x5155414E)` so the first three streams stay unchanged). `forward` advances on committed calls,
`stochastic_rounding` advances on applied updates, and `quantization` advances on committed calls when
`pass_quantization_key=True` (otherwise it stays untouched). Auxinax never pre-folds `jax.lax.axis_index` into
`quantization_key`, so stochastic weight quantization draws stay identical across replicas unless your loss explicitly
folds an axis.

| `StatefulStepInfo` field | Meaning                                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------------------ |
| `value`                  | What the loss returned: the loss, or `(loss, aux)`                                                     |
| `proposed_model_state`   | The model state the loss returned, whether or not it was committed                                     |
| `all_finite`             | The gradients, committed model state, and candidate update were finite and the call was committed      |
| `forward_key`            | The key the loss received                                                                              |
| `grads_finite`           | The loss and its gradients were finite; false for a nonfinite batch or gradient overflow               |
| `update_applied`         | The optimizer applied an update, even if its delta was zero                                            |
| `quantization_key`       | The per-microbatch quantization key passed to `loss_fn` when `pass_quantization_key=True`, else `None` |

### Model state

`state_policy` decides what happens to the model state that the loss returns. The loss always receives a structural copy
of the current state, so a forward that consumes its state container cannot damage the committed one. Passing
`model_state_aggregator` with any policy other than `"optimizer_step_aggregate"` raises `ValueError`.

| `state_policy`               | After a committed call, `step_state.model_state` is                                                           |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `"frozen"` (default)         | Unchanged. The returned state is only reported in `info.proposed_model_state`                                 |
| `"microbatch_sequential"`    | The state the loss returned; under accumulation every finite microbatch commits its state                     |
| `"optimizer_step_aggregate"` | Aggregated atomically across the window and committed at the boundary via `model_state_aggregator` (required) |
| `"external"`                 | Unchanged; you commit `info.proposed_model_state` yourself                                                    |

Composite steps reserve FP32 pending buffers for BF16 and FP16 observers across accumulation windows. The committed
state retains its original dtype. Build restore templates with the same initialization policy. When aggregating a
stateful model over multiple microbatches, return a model state on every call. Returning `None` at a boundary would
leave observations from one window in the next. Stateless losses can still return `None`.

For heterogeneous model state (for example running averages alongside peak `amax` observers), build a two-stage per-leaf
aggregator with `axft.make_leaf_state_aggregator(default="latest", *, rules=())`. Rules match dotted PyTree paths using
segment-aware `*` and `**` globs or `(path, leaf) -> bool` predicates (first-match-wins) and map each leaf to a
`(window_reduce, step_update)` pair—using shorthands `"latest"`, `"mean"` (unbiased FP32 online window mean), `"max"`,
`"window_max"` (intra-window max, replaced each step), `"min"`, `"window_min"`, `"keep"`, `("ema", decay)` (window mean
followed by one FP32 EMA update per committed window), or an explicit `(window_reduce, step_update)` tuple. Both
gradient overflows and observer-only nonfinite `proposed_model_state` roll back the pending window without mutating
`step_state.model_state` (and observer-only `NaN` does not halve dynamic loss scale). Pass
`freeze_model_state_after_steps=T` to freeze `model_state` updates once `counters.successful_update >= T`:

```python docs-test:requires=meristax,equinox
agg = axft.make_leaf_state_aggregator(
    default="latest",
    rules={"**.amax": "window_max", "**.running_*": ("ema", 0.9)},
)


def qat_stateful_loss(
    model, model_state, forward_key, images, labels, *, quantization_key
):
    del forward_key
    noise = jax.random.normal(quantization_key, ()) * 1e-4
    loss = loss_fn(model, images, labels) + 0.0 * noise
    proposed = {
        "layer": {
            "amax": jnp.max(jnp.abs(images)),
            "running_mean": jnp.mean(images),
        }
    }
    return loss, proposed


acc_optim = axft.adamw_from_plan(
    plan, total_steps=4, base_lr=3e-3, accumulation_steps=2
)
agg_step = eqx.filter_jit(
    axft.make_finetune_update_step(
        qat_stateful_loss,
        acc_optim,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg,
        freeze_model_state_after_steps=1,
        pass_quantization_key=True,
    )
)
init_ms = {"layer": {"amax": jnp.asarray(0.0), "running_mean": jnp.asarray(0.0)}}
agg_state = axft.init_finetune_step_state(
    acc_optim, plan.trainable, model_state=init_ms, rng_seed=42
)
agg_trainable = plan.trainable
for idx in range(2):
    batch = slice(8 * idx, 8 * idx + 8)
    agg_trainable, agg_state, agg_info = agg_step(
        agg_trainable, agg_state, plan.frozen, images[batch], labels[batch]
    )
assert bool(agg_info.update_applied) and agg_info.quantization_key is not None
assert float(agg_state.model_state["layer"]["amax"]) > 0.0
```

Plain binary `axft.ModelStateAggregator` hooks (`Callable[[old_state, new_state], state]`) remain supported and commit
window-atomically without double-counting `old_state`. [Query models and stateful updates](query-models.md) has another
stateful example.

## Feasibility projection

To keep parameters inside a feasible set on every commit (for example clamping QAT latent weights to quantizer bounds
and scales above `eps`), bind an idempotent `project_params_fn` on `compile_optimizer`:

- **Unary vs. dynamic `frozen` projection:** By default (`project_params_takes_frozen=False`), `project_params_fn` takes
  `(trainable) -> trainable`. For partitioned QAT plans whose quantizer scales live in `plan.frozen`, pass a
  two-argument projector such as `lignax.clip_latent` with `project_params_takes_frozen=True` so `plan.frozen` stays a
  dynamic JIT argument instead of embedding gigabytes of frozen blockwise scales as XLA constants.
- **Single surface across loops and steps:**
  `optim.apply_updates(params, updates, *, key=None, stochastic=None, frozen=...)` applies updates and runs
  `project_params_fn`. All 14 parameter-updating step factories support unary projection, while dynamic
  `project_params_takes_frozen=True` requires `make_finetune_update_step` or `make_finetune_sam_step` (the 12
  non-composite builders raise `ValueError` at build time rather than binding batch data as `frozen`). In custom loops,
  pass `frozen=plan.frozen` to `optim.update` / `optim.update_with_status` and `optim.apply_updates` (omitting `frozen`
  raises `ValueError` whenever projection needs it; explicit `frozen=None` is accepted on all-trainable trees).
- **Quantized-closure warning on plan-closing helpers:** Passing a plan whose `plan.frozen` carries quantized `lignax`
  arrays (`QArray`, `StaticQuantizer`, `LearnedQuantizer`, frozen `FakeQuantized`, or Meristax `_FixedCodes`) to any
  plan-closing builder (`make_plan_*`, `make_meristax_update_step`, `make_sam_step`, `make_stateful_sam_step`) emits a
  `UserWarning` recommending `make_finetune_update_step` / `make_finetune_sam_step` with `plan.frozen` passed
  dynamically.
- **Trace-time validation and overflow safety:** Changing PyTree structure, `None`/`MaskedNode` positions, shapes, or
  dtypes raises `ValueError`. Pre-projection `+/-inf` or `NaN` values are preserved elementwise so saturating
  projections such as `jnp.clip` never mask an overflow into a finite commit on guarded steps. On master-parameter runs,
  projection runs in FP32 before casting down to visible weights.
- **No `plan.frozen` retention:** `OptimizerBundle` never retains `plan.frozen`, and EMA, SWA, and Schedule-Free
  evaluation views stay feasible automatically
  ([averaging](averaging.md#feasibility-projection-with-ema-swa-and-schedule-free)).

```python docs-test:requires=meristax,equinox
def clamp_params(tree):
    return jax.tree.map(
        lambda leaf: None if leaf is None else jnp.clip(leaf, -0.5, 0.5),
        tree,
        is_leaf=lambda leaf: leaf is None,
    )


projected = axft.compile_optimizer(
    plan,
    recipe=axft.full_ft_adamw(total_steps=5, base_lr=3e-3),
    project_params_fn=clamp_params,
)
proj_step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, projected))
proj_trainable, proj_opt_state = plan.trainable, projected.init(plan.trainable)
proj_trainable, proj_opt_state, _ = proj_step(
    proj_trainable, proj_opt_state, images, labels
)
assert all(
    float(jnp.max(jnp.abs(leaf))) <= 0.5 for leaf in jax.tree.leaves(proj_trainable)
)
```

With dynamic `frozen` projection (`project_params_takes_frozen=True`) and `make_finetune_update_step`:

```python docs-test:requires=lignax,meristax,equinox
import lignax
import meristax.quantize as mxq

dyn_spec = lignax.QSpec(
    encoding=lignax.Encoding(
        format=lignax.IntFormat(bits=4, signed=True),
        scales=(
            lignax.ScaleLevel(
                granularity=lignax.Block(axis=-1, size=16),
                scale_dtype="float32",
                symmetric=False,
            ),
        ),
    ),
    range=lignax.Learned(init="minmax", grad_scale="lsq"),
    rounding="nearest",
)
dyn_qat_model = lignax.prepare(
    model, mxq.weight_plan(model, dyn_spec, min_in_features=16)
)
dyn_plan = mxft.prepare_finetune(
    dyn_qat_model, trainable=mxft.TrainableSpec(mode="full")
)
dyn_optim = axft.compile_optimizer(
    dyn_plan,
    recipe=axft.qat_adamw(total_steps=4, base_lr=1e-3),
    project_params_fn=lignax.clip_latent,
    project_params_takes_frozen=True,
)


def dyn_loss(m, model_state, forward_key, batch_x, batch_y):
    del forward_key
    logits = jax.vmap(
        lambda x: mxq.call_resolved(m, lambda mod: mod(x, inference=True))
    )(batch_x)
    return (
        optax.softmax_cross_entropy_with_integer_labels(logits, batch_y).mean(),
        model_state,
    )


dyn_step = eqx.filter_jit(axft.make_finetune_update_step(dyn_loss, dyn_optim))
dyn_state = axft.init_finetune_step_state(dyn_optim, dyn_plan.trainable, rng_seed=0)
dyn_trainable, dyn_state, dyn_info = dyn_step(
    dyn_plan.trainable, dyn_state, dyn_plan.frozen, images, labels
)
assert bool(dyn_info.update_applied) and jnp.isfinite(dyn_info.value)
```

## When an update is rejected

With the default `GradientPolicy(nonfinite="skip")`, a nonfinite loss or gradient rejects the attempt instead of
corrupting the run. The composite step also rejects a finite gradient whose update would make a parameter nonfinite.

```python docs-test:requires=meristax,equinox
finetune_jit = eqx.filter_jit(finetune_step)
before = step_state
poisoned = images.at[0].set(jnp.nan)
rejected_trainable, step_state, info = finetune_jit(
    trainable, step_state, plan.frozen, poisoned, labels
)

print(bool(info.grads_finite), bool(info.all_finite), bool(info.update_applied))
print(
    int(step_state.counters.attempted_update),
    int(step_state.counters.successful_update),
)
assert all(
    bool(jnp.array_equal(a, b))
    for a, b in zip(jax.tree.leaves(trainable), jax.tree.leaves(rejected_trainable))
)
assert bool(jnp.array_equal(step_state.rng.forward, before.rng.forward))
```

```text
False False False
11 10
```

In this single-microbatch step the rejected attempt leaves parameters, masters, optimizer moments, model state and the
forward and rounding streams unchanged. The microstep and attempted-update counters advance. The schedule consumes a
slot only under the [attempt clock](configuration.md#schedule-clocks-and-skipped-attempts). A nonfinite primary loss or
unscaled gradient lowers a dynamic loss scale. If only a proposed observer value is invalid, the optimizer can still
apply the update while the observer keeps its previous value. Check both `info.all_finite` and `info.update_applied`.

| Where you look                               | What a rejection looks like                                                                                       |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `make_plan_update_step`, `make_update_step`  | The returned parameters equal the inputs; these steps return no flag                                              |
| `optim.update_with_status`                   | `status.window_discarded` is true and the updates are zeros                                                       |
| `make_finetune_update_step`                  | `info.update_applied` and `info.all_finite` are false; `info.grads_finite` covers the loss and unscaled gradients |
| Loss-bundle accumulation                     | `info.update_applied` is false at the window boundary                                                             |
| The guard state (`AlwaysSkipNonFiniteState`) | Counts rejections by the optimizer's guard. A joint rollback restores the previous guard counters.                |

For example, a single-microbatch composite step with a nonfinite loss restores the previous guard state. A nonfinite
accumulated gradient discarded by the guard at the window boundary increments `total_nonfinite`. For composite steps,
inspect `info.update_applied` together with the change in `counters.attempted_update` to distinguish a rejected attempt
from a microbatch still accumulating.

With `nonfinite="none"` the optimizer has no guard: `optim.update` and the standard steps apply every update, a
nonfinite one included, and stopping on a nonfinite loss is up to your loop
([gradient policy](configuration.md#gradient-policy)). The composite steps check gradients themselves and still reject
the attempt.

## Skipping a batch

When a batch has no training targets, do not call the update step, even if the loss would be zero: weight decay would
still be applied. `axft.make_skip_attempt_step(optimizer)` returns `skip(step_state) -> step_state`, which computes
nothing and advances only `counters.microstep` and `counters.attempted_update` (and the schedule, under the attempt
clock). It requires `accumulation_steps=1`.
[Schedule clocks and skipped attempts](configuration.md#schedule-clocks-and-skipped-attempts) has a runnable example.

## Loss bundles

A mean loss hides its denominator. When examples are masked, or when losses and metrics are normalized by different
counts (examples, tokens, pixels), return sums and normalizers instead and let the step divide. `axft.LossBundle` is
that contract. We use `"highest"` matmul precision in this example because the comparison below uses two batch shapes.
On GPUs, reduced-precision products can perturb small gradients enough to change the first AdamW update.

```python docs-test:requires=meristax,equinox
valid = (jnp.arange(16) < 13).astype(jnp.float32)  # the last three examples are padding


@jax.default_matmul_precision("highest")
def bundle_loss(model, images, labels, valid):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    per_example = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    correct = jnp.argmax(logits, axis=-1) == labels
    return axft.LossBundle(
        loss_sum=jnp.sum(per_example * valid),
        normalizer=jnp.sum(valid),
        metrics_sums={"accuracy": jnp.sum(correct * valid)},
        metric_normalizers={"accuracy": jnp.sum(valid)},
        new_model_state=None,
    )


bundle_step = eqx.filter_jit(
    axft.make_plan_loss_bundle_update_step(plan, bundle_loss, optim)
)
full_trainable, _, result = bundle_step(
    plan.trainable, optim.init(plan.trainable), images, labels, valid
)
print(
    f"loss {float(result.loss_sum):.3f} accuracy {float(result.metrics_sums['accuracy']):.3f}"
)
```

```text
loss 1.371 accuracy 0.385
```

| `LossBundle` field   | Content                                                                  |
| -------------------- | ------------------------------------------------------------------------ |
| `loss_sum`           | The summed loss; the only value that is differentiated                   |
| `normalizer`         | The count that turns `loss_sum` into a mean; gradients are divided by it |
| `metrics_sums`       | Named metric sums                                                        |
| `metric_normalizers` | One normalizer per metric, under the same keys                           |
| `new_model_state`    | The model state after the forward, or `None`                             |
| `aux_sums`           | Named auxiliary-loss sums, reported like metrics (default `{}`)          |
| `aux_normalizers`    | One normalizer per auxiliary sum (default `{}`)                          |

| Factory                                                                                                            | Loss receives             |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------- |
| `axft.make_plan_loss_bundle_update_step(plan, loss_fn, optimizer, *, microbatch_axis=None, microbatch_count=None)` | `plan.combine(trainable)` |
| `axft.make_loss_bundle_update_step(loss_fn, optimizer, *, microbatch_axis=None, microbatch_count=None)`            | `trainable`               |

Both return `step(trainable, opt_state, *args, **kwargs) -> (trainable, opt_state, bundle)`. The returned bundle is
normalized: `loss_sum` and every metric and auxiliary sum are divided by their own normalizers, and the normalizers are
set to 1. The steps apply updates directly with round-to-nearest, like the standard step.

Compile the optimizer with `accumulation_steps=1` for every loss-bundle step. Averaging already-normalized microbatches
would give a short batch the same weight as a full one. For one update over several calls, use the
[weighted window](#accumulating-across-calls).

With `microbatch_axis=0`, the step evaluates the loss once per slice along that axis inside one compiled call, sums the
bundles and gradient numerators in the bundle's accumulation dtype, and applies one update. That bounds activation
memory without an accumulation window. Every array argument whose size along the axis equals the microbatch count is
sliced; other arguments are passed whole. Pass `microbatch_count` when the count cannot be inferred because the sizes
disagree. Use a nonnegative axis and a positive count. The step promotes small integer counts to at least 32 bits and
floating totals to at least the accumulation dtype before addition. Choose a sufficiently wide dtype in the loss itself
for reductions within a slice.

To include an auxiliary loss, add its weighted term to `loss_sum` in your loss and report it through `aux_sums`.

### Accumulating across calls

`axft.make_accumulating_loss_bundle_update_step(loss_fn, optimizer, *, accumulation, model_state_aggregator=None)` keeps
the window between calls. It sums gradient numerators and normalizers over `accumulation.steps` calls and divides once,
so each valid example has the same weight as in the full batch. Floating-point reduction order can still change the last
digits of an update.

```python docs-test:requires=meristax,equinox
window = axft.AccumulationConfig(steps=4)


def trainable_bundle_loss(trainable, images, labels, valid):
    return bundle_loss(plan.combine(trainable), images, labels, valid)


window_step = eqx.filter_jit(
    axft.make_accumulating_loss_bundle_update_step(
        trainable_bundle_loss, optim, accumulation=window
    )
)
trainable, opt_state = plan.trainable, optim.init(plan.trainable)
template = eqx.filter_eval_shape(
    trainable_bundle_loss, trainable, images[:4], labels[:4], valid[:4]
)
window_state = axft.init_accumulation_state(trainable, window, loss_template=template)
for index in range(4):  # valid counts per microbatch: 4, 4, 4, 1
    batch = slice(4 * index, 4 * index + 4)
    trainable, opt_state, window_state, info = window_step(
        trainable, opt_state, window_state, images[batch], labels[batch], valid[batch]
    )
    print(index, bool(info.update_applied), int(window_state.microsteps_in_window))

difference = max(
    float(jnp.max(jnp.abs(a - b)))
    for a, b in zip(jax.tree.leaves(trainable), jax.tree.leaves(full_trainable))
)
assert difference < 1e-5
```

```text
0 False 1
1 False 2
2 False 3
3 True 0
```

The loss receives the trainable tree; call `plan.combine` yourself. The optimizer bundle must be compiled with
`accumulation_steps=1`, and `accumulation.steps` must be at least 2: the window belongs to the step, not to the
optimizer. `accumulation` may enable [Flora](configuration.md#flora-compressed-accumulation). The step is
`step(trainable, opt_state, accumulation_state, *args, **kwargs) -> (trainable, opt_state, accumulation_state, info)`.

- `axft.init_accumulation_state` returns an empty `axft.AccumulationState`. Supply `loss_template` before `lax.scan` or
  checkpoint restore so metric, auxiliary and observer buffers exist before the first call. The initializer uses only
  keys, shapes and dtypes. Pass the step's `model_state_aggregator` here too when averaging low-precision observers.
  With plain JAX trees, use `jax.eval_shape`. Without a template the first call may change the state structure.
- Pass `bundle=optim` (or an explicit `exclude_mask`) when using Flora so `"quant.scale"` / `"quant.zero_point"` leaves
  accumulate densely in FP32. Its fields are the window's `grad_numerator`, `loss_sum`, `normalizer`, `metric_sums`,
  `metric_normalizers`, `aux_sums`, `aux_normalizers`, `microsteps_in_window`, `all_finite`, `pending_model_state`,
  `pending_model_state_valid`, and the static `config`. The step checks that `config` matches its own.
- `info` is an `axft.AccumulatingLossBundleInfo`: `loss_bundle` is the normalized bundle of the window so far,
  `update_applied` is true on the call that applied an update, and `all_finite` says whether every microbatch (including
  `new_model_state`) and the projected boundary update were finite.
- A nonfinite microbatch contributes zero gradients and marks the window. At the boundary, a marked window, a zero
  normalizer, or a nonfinite projected candidate update rolls back `(weights, opt_state)` and starts a new window.
- The step does not commit model state. `info.loss_bundle.new_model_state` holds the latest state the loss returned in
  the window, or the intra-window aggregation produced by `model_state_aggregator` (including
  `make_leaf_state_aggregator` configs whose `step_update` is `"replace"`, such as `"mean"` or `"window_max"`).

Save an open window by passing the `AccumulationState` to the checkpoint
([weighted accumulation windows](state-and-checkpoints.md#weighted-accumulation-windows)).

## Lower-level master and loss-scaled steps

`make_finetune_update_step` is built from smaller steps that take each piece of state as a separate argument. Use them
when you manage that state yourself; otherwise prefer the composite step.
[Precision policies](precision.md#steps-that-honor-the-policy) lists which parts of a policy each one honors.

| Factory (all in `axft`)                                                                                                                                                     | Step call                                                              | Step returns                                                          |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `make_master_update_step(loss_fn, optimizer, *, has_aux=False)`                                                                                                             | `(trainable, masters, opt_state, *args)`                               | `(trainable, masters, opt_state, value)`                              |
| `make_plan_master_update_step(plan, loss_fn, optimizer, *, has_aux=False)`                                                                                                  | same                                                                   | same                                                                  |
| `make_loss_scaled_master_update_step(loss_fn, optimizer, *, has_aux=False)`                                                                                                 | `(trainable, masters, opt_state, loss_scale, *args)`                   | `(trainable, masters, opt_state, loss_scale, value, all_finite)`      |
| `make_plan_loss_scaled_master_update_step(plan, loss_fn, optimizer, *, has_aux=False)`                                                                                      | same                                                                   | same                                                                  |
| `make_stateful_loss_scaled_master_update_step(plan, loss_fn, optimizer, *, state_policy="frozen", has_aux=False, model_state_aggregator=None, pass_quantization_key=False)` | `(trainable, masters, opt_state, model_state, loss_scale, rng, *args)` | `(trainable, masters, opt_state, model_state, loss_scale, rng, info)` |

The `plan` variants call the loss with `plan.combine(trainable)`; the stateful one uses the composite step's loss
contract and returns the same `StatefulStepInfo` (use `make_finetune_update_step` when combining
`accumulation.steps > 1` with `state_policy="optimizer_step_aggregate"`, which
`make_stateful_loss_scaled_master_update_step` rejects with `ValueError`).
`axft.make_master_params(trainable, precision)` returns the masters, or `None` when the policy keeps none, and
`axft.init_loss_scale_state(precision)` returns an `axft.LossScaleState`, or `None` without loss scaling. Pass both from
the first call: a `None` argument is filled in on that call, which changes the argument structure and retraces a jitted
step. The steps without an `rng` argument reject `parameter_rounding="stochastic"`, and the master steps add no
finite-value handling beyond the bundle's own guard.

```python docs-test:requires=meristax,equinox
def to_bf16(tree):
    return jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def bf16_loss(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(
        images.astype(jnp.bfloat16)
    )
    return optax.softmax_cross_entropy_with_integer_labels(
        logits.astype(jnp.float32), labels
    ).mean()


bf16_plan = mxft.prepare_finetune(
    to_bf16(model), trainable=mxft.TrainableSpec(mode="full")
)
bf16_optim = axft.adamw_from_plan(
    bf16_plan, total_steps=20, base_lr=3e-3, precision=axft.bf16_mixed_precision()
)

master_step = eqx.filter_jit(
    axft.make_plan_master_update_step(bf16_plan, bf16_loss, bf16_optim)
)
visible, masters = (
    bf16_plan.trainable,
    plan.trainable,
)  # the float32 weights are the masters
master_state = bf16_optim.init(masters)
for _ in range(5):
    visible, masters, master_state, loss = master_step(
        visible, masters, master_state, images, labels
    )
print(
    {str(leaf.dtype) for leaf in jax.tree.leaves(visible)},
    {str(leaf.dtype) for leaf in jax.tree.leaves(masters)},
)
```

```text
{'bfloat16'} {'float32'}
```

## Related pages

- [Groups, schedules and gradient policy](configuration.md): clipping, the nonfinite guard, accumulation, clocks.
- [Precision policies](precision.md): masters, loss scaling and stochastic rounding.
- [SAM and ASAM](sam.md) and [EMA, SWA and evaluation views](averaging.md).
- [Optimizer state and checkpoints](state-and-checkpoints.md): saving optimizer state or a whole `FineTuneStepState`.
- [Query models and stateful updates](query-models.md): a stateful step with several loss denominators.
