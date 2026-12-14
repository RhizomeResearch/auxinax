# EMA, SWA and evaluation views

An exponential moving average (EMA) and a stochastic weight average (SWA) are averages of the parameters over training,
evaluated in place of the last iterate. Auxinax keeps both on the optimizer side: Meristax still owns the model tree and
the frozen/trainable partition, and Auxinax maintains extra parameter copies inside the optimizer state. You read them
back as named *evaluation views*. Use this page when you want to validate, export or checkpoint something other than the
raw training parameters.

## Add EMA and SWA to a bundle

Every builder, and `compile_optimizer`, takes `ema=axft.EMAConfig(...)` and `swa=axft.SWAConfig(...)`. Both configs
default to `enabled=False`, so set `enabled=True`. The training step does not change:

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


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def fit(plan, optim, steps=10):
    step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    for _ in range(steps):
        trainable, opt_state, _ = step(trainable, opt_state, images, labels)
    return trainable, opt_state


plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
optim = axft.adamw_from_plan(
    plan,
    total_steps=10,
    base_lr=3e-3,
    ema=axft.EMAConfig(enabled=True, decay=0.9),
    swa=axft.SWAConfig(enabled=True, start_fraction=0.5),
)
trainable, opt_state = fit(plan, optim)

print(optim.eval_views, optim.default_eval_view)
for view in optim.eval_views:
    eval_model = plan.combine(optim.eval_params(trainable, opt_state, view=view))
    assert float(loss_fn(eval_model, images, labels)) < float(
        loss_fn(model, images, labels)
    )
```

```text
('optimizer', 'ema', 'swa') ema
```

`optim.eval_params(trainable, opt_state, view=...)` returns a tree shaped like `trainable`; `plan.combine` turns it into
a model. The default decay is `0.9999`; the toy run uses `0.9` so that ten updates move the average.

## Evaluation views

| View              | Returns                                                           | Present when                |
| ----------------- | ----------------------------------------------------------------- | --------------------------- |
| `"optimizer"`     | The training parameters you passed in                             | Always                      |
| `"ema"`           | The exponential moving average                                    | `EMAConfig(enabled=True)`   |
| `"swa"`           | The uniform average since the SWA start                           | `SWAConfig(enabled=True)`   |
| `"schedule_free"` | The Schedule-Free evaluation point ([schedules](../schedules.md)) | The bundle is Schedule-Free |

`optim.eval_views` lists the views of a bundle. `optim.default_eval_view`, used when `view` is omitted, is `"ema"` when
EMA is enabled, otherwise `"swa"` when SWA is enabled, otherwise the bundle's own default (`"schedule_free"` or
`"optimizer"`). Three rules follow from how the averages are stored:

- **A view exists only after its first average.** `"ema"` and `"swa"` raise `ValueError` until one average has been
  recorded, and so does a view the bundle does not have. Because the default view is an averaged one, pass
  `view="optimizer"` when you want the training parameters.
- **Averaged views are resolved on the host.** Call `eval_params(..., view="ema")` outside `jax.jit`; inside a traced
  function it raises `TypeError`. The updates themselves stay JIT-compatible, and `view="optimizer"` works anywhere.
- **Averaged leaves come back in `state_dtype`**, FP32 by default, also when the training parameters are BF16.

```python docs-test:requires=meristax,equinox
try:
    optim.eval_params(plan.trainable, optim.init(plan.trainable), view="swa")
except ValueError as error:
    print(error)
```

```text
SWA evaluation view has no recorded averages yet.
```

## When averages advance

The optimizer state of an averaging bundle is an `axft.AveragingState`, which wraps the ordinary state:

```python docs-test:requires=meristax,equinox
print(int(opt_state.step), int(opt_state.ema_count), int(opt_state.swa_count))
```

```text
10 10 6
```

- **Only applied updates count.** `step` advances when an optimizer update is applied. With gradient accumulation the
  withheld microsteps do not touch the averages, and neither does an update the nonfinite guard rejects.
- **SWA starts late.** With `start_fraction=0.5` and ten updates, the first average is recorded at update 5, hence six
  averages above. The fraction is measured against the schedule's `total_updates`, which equals `total_steps` unless the
  schedule holds each value for `steps_per_interval` updates ([configuration](configuration.md)); `start_step` and
  `frequency` also count updates. Set `start_step` to choose the update directly. A schedule without a length, such as
  `"constant"` with no `total_steps`, starts SWA at the first update unless `start_step` is set.
- **EMA starts at the initial parameters** and records every `update_every` updates from `start_step` on. With
  `debias=True` it starts at zero instead and the view divides by `1 - decay ** ema_count`.
- **Apply updates through the bundle.** The wrappers reconstruct the updated parameters from the update with
  round-to-nearest. `make_plan_update_step` and all other parameter-updating step helpers call `optim.apply_updates`; in
  a hand-written loop call `optim.apply_updates(trainable, updates, stochastic=False)` so projected and rounded values
  agree with the averages, and always pass the current parameters to `optim.update`.

## Average only some groups

`EMAConfig(include_tags=..., exclude_tags=...)` restricts the EMA to plan groups. A tag matches a group when it equals
the group's label, its role or one of its tags, ignoring case. A group is averaged when it matches an included tag (or
no tag is included) and matches no excluded tag:

```python docs-test:requires=meristax,equinox
head_optim = axft.adamw_from_plan(
    plan,
    total_steps=10,
    base_lr=3e-3,
    ema=axft.EMAConfig(
        enabled=True, decay=0.9, include_tags=("head",), exclude_tags=("bias",)
    ),
)
head_trainable, head_state = fit(plan, head_optim)
head_view = head_optim.eval_params(head_trainable, head_state, view="ema")

assert not jnp.array_equal(
    head_view.head.weight, head_trainable.head.weight
)  # averaged
assert jnp.array_equal(
    head_view.head.bias, head_trainable.head.bias
)  # excluded: current value
assert jnp.array_equal(
    head_view.norm.weight, head_trainable.norm.weight
)  # not included: current value
```

Leaves outside the selection return the current training parameters, so the view always has the structure of the
training tree. SWA has no tag filter.

## Compare with Schedule-Free

A Schedule-Free bundle has its own averaged view and needs no config:

```python docs-test:requires=meristax,equinox
sf = axft.schedule_free_adam_from_plan(plan, total_steps=10, base_lr=3e-3)
sf_trainable, sf_state = fit(plan, sf)
sf_model = plan.combine(
    sf.eval_params(sf_trainable, sf_state)
)  # default view: "schedule_free"

sf_ema = axft.schedule_free_adam_from_plan(
    plan, total_steps=10, ema=axft.EMAConfig(enabled=True)
)
print(sf.eval_views, sf_ema.eval_views, sf_ema.ema_config.source_view)
```

```text
('optimizer', 'schedule_free') ('optimizer', 'schedule_free', 'ema') schedule_free_eval
```

EMA and SWA can be stacked on top, and `source_view` (an `axft.AveragingSourceView`) says which sequence they average.
Left at `None`, it resolves to `"schedule_free_eval"` on a Schedule-Free bundle, so the EMA follows the Schedule-Free
evaluation point, and to `"optimizer"` everywhere else. Pass `source_view="optimizer"` to average the training iterate
of a Schedule-Free bundle. `"schedule_free_eval"` on any other bundle raises `ValueError`.

## Feasibility projection with EMA, SWA and Schedule-Free

When you pass an idempotent `project_params_fn` to `compile_optimizer` (for example clamping latent QAT weights and
positive scales—see [training steps](training_steps.md#feasibility-projection)), every evaluation view stays feasible:

- **Unary mode (`project_params_takes_frozen=False`, default):** `project_params_fn` has signature
  `(Trainable) -> Trainable` and requires no `plan.frozen`. Custom 3-argument `EvalFn(params, state, view)` callbacks
  remain backward-compatible.
- **Dynamic `frozen` mode (`project_params_takes_frozen=True`):** `project_params_fn` has signature
  `(Trainable, Frozen) -> Trainable` (for example `lignax.clip_latent`), eliminating closed-over frozen scale arrays
  from XLA constants. Pass `frozen=plan.frozen` to
  `optim.eval_params(trainable, opt_state, view=..., frozen=plan.frozen)` for `"ema"`, `"swa"`, and `"schedule_free"`
  views (omitting `frozen` raises `ValueError`; `"optimizer"` always returns `params` verbatim without requiring
  `frozen`). `axft.bind_evaluation_view` passes `frozen=plan.frozen` automatically.
- **EMA and SWA** project the updated iterate at most once per step before averaging (when `source_view` is `None` or
  `"optimizer"` and Schedule-Free is inactive) and project resolved `"ema"` and `"swa"` views in `eval_params` and
  `bind_evaluation_view`.
- **Schedule-Free** projects an unmasked candidate tree (`z_next` on Schedule-Free leaves together with non-averaging
  `"adamw"` leaves such as `"quant.scale"`) once before `y` interpolation, avoiding `1 / b1` extrapolation drift while
  keeping coupled `(weight, scale)` constraints in sync. Non-averaging `"adamw"` leaves stay on standard AdamW and
  return current `params` in `view="schedule_free"`.

```python docs-test:requires=meristax,equinox
def clamp_weights(tree):
    return jax.tree.map(
        lambda x: None if x is None else jnp.clip(x, -0.5, 0.5),
        tree,
        is_leaf=lambda x: x is None,
    )


proj_optim = axft.compile_optimizer(
    plan,
    recipe=axft.full_ft_adamw(total_steps=6, base_lr=3e-3),
    ema=axft.EMAConfig(enabled=True, decay=0.9),
    project_params_fn=clamp_weights,
)
proj_trainable, proj_state = fit(plan, proj_optim, steps=6)
ema_view = proj_optim.eval_params(proj_trainable, proj_state, view="ema")
assert all(float(jnp.max(jnp.abs(leaf))) <= 0.5 for leaf in jax.tree.leaves(ema_view))
```

## Bind a view to a checkpoint

When an evaluated or exported model comes from a checkpoint, record which view it is. `axft.bind_evaluation_view`
restores the optimizer state from an `OptimizerStateCheckpoint`, selects one view and returns it with its provenance:

```python docs-test:requires=meristax,equinox
model_checkpoint_id = "vit-update-10"  # your identifier for the saved model parameters
checkpoint = axft.make_state_checkpoint(
    optim,
    opt_state,
    model_checkpoint_id=model_checkpoint_id,
    counters={"successful_update": 10},
)

evaluated = axft.bind_evaluation_view(
    optim,
    plan,
    trainable,
    checkpoint,
    view="swa",
    model_checkpoint_id=model_checkpoint_id,
    optimizer_checkpoint_id="optimizer-update-10",
    applied_updates=10,
)
print(evaluated.view, evaluated.applied_updates, evaluated.average_updates)
```

```text
swa 10 6
```

`view` has no default here: name it, and use `"optimizer"` for the ordinary training parameters even when EMA or SWA is
enabled. You load `plan` and `trainable` from the artifact that `model_checkpoint_id` names; Auxinax checks the rest:

- the checkpoint was written for that `model_checkpoint_id` and this bundle (`OptimizerStateRestoreError` otherwise);
- `applied_updates` equals the checkpoint's `successful_update` counter, when it stored one, and the averaging step,
  when EMA or SWA is enabled;
- the view is one of `optim.eval_views`, and a plan with mutable model state has a model-state snapshot in the
  checkpoint (pass `model_state=` to `make_state_checkpoint`).

The result is an `axft.EvaluationView`. Validate and export `evaluated.model` together with `evaluated.model_state`, and
keep the result with the evaluated artifact, so that a different view of the same checkpoint has a distinct identity:

| Field                                            | Content                                                                           |
| ------------------------------------------------ | --------------------------------------------------------------------------------- |
| `model`                                          | The selected trainable leaves combined with the plan's frozen leaves              |
| `model_state`                                    | The model-state snapshot stored in the checkpoint, or `None`                      |
| `trainable`                                      | The selected trainable tree                                                       |
| `view`                                           | The requested view                                                                |
| `model_checkpoint_id`, `optimizer_checkpoint_id` | The two identifiers you passed                                                    |
| `optimizer_fingerprint`                          | `optim.report.fingerprint`                                                        |
| `applied_updates`                                | The applied-update position                                                       |
| `average_updates`                                | Number of averages recorded in an `"ema"` or `"swa"` view; `None` for other views |

[State and checkpoints](state_and_checkpoints.md) covers writing, storing and restoring the checkpoint itself.

## What is not averaged

The averages cover trainable parameters only. Model state, such as BatchNorm running statistics, is not averaged: an
averaged view pairs averaged weights with whatever state you supply. Meristax records this as
`mxft.StatePolicy(averaging="recalibrate")`, its default; recalibrate the statistics for an averaged view yourself
before evaluating. Frozen leaves are not copied either: `plan.combine` supplies them.

## Configuration reference

| `EMAConfig` field | Default       | Meaning                                                                              |
| ----------------- | ------------- | ------------------------------------------------------------------------------------ |
| `enabled`         | `False`       | Maintain the average and expose `view="ema"`                                         |
| `decay`           | `0.9999`      | `ema = decay * ema + (1 - decay) * params` at each recorded update; `0 <= decay < 1` |
| `update_every`    | `1`           | Record every this many applied updates, counted from `start_step`                    |
| `start_step`      | `0`           | Applied-update count from which the EMA records                                      |
| `source_view`     | `None`        | `"optimizer"` or `"schedule_free_eval"`; `None` picks the bundle's default           |
| `debias`          | `False`       | Start from zero and divide the view by `1 - decay ** count`                          |
| `state_dtype`     | `jnp.float32` | Storage dtype of the average                                                         |
| `include_tags`    | `()`          | Average only groups matching one of these tags; empty means all groups               |
| `exclude_tags`    | `()`          | Never average groups matching one of these tags                                      |

| `SWAConfig` field | Default       | Meaning                                                                    |
| ----------------- | ------------- | -------------------------------------------------------------------------- |
| `enabled`         | `False`       | Maintain the average and expose `view="swa"`                               |
| `start_step`      | `None`        | Applied-update count of the first average; overrides `start_fraction`      |
| `start_fraction`  | `0.75`        | Start at `int(total_updates * start_fraction)` when `start_step` is `None` |
| `frequency`       | `1`           | Record every this many applied updates after the start                     |
| `averaging`       | `"uniform"`   | Equal-weight running mean; the only value                                  |
| `source_view`     | `None`        | As for EMA                                                                 |
| `state_dtype`     | `jnp.float32` | Storage dtype of the average                                               |

`axft.AveragingState` has the fields `inner_state` (the wrapped optimizer state), `step` (applied updates),
`ema_params`, `ema_mask` (the tag selection, or `None`), `ema_count`, `swa_params` and `swa_count`. A recipe can carry
both configs (`FineTuneOptimizerRecipe.ema` and `.swa`); an explicit `ema=` or `swa=` argument replaces the recipe's.

## Related pages

- [Training steps](training_steps.md): which steps apply updates, and `update_with_status`.
- [State and checkpoints](state_and_checkpoints.md): saving the state that holds the averages.
- [Schedules](../schedules.md): Schedule-Free optimizers and their evaluation sequence.
- [Memory and diagnostics](memory.md): each enabled average stores one more copy of the trainable parameters.
- Script: [`examples/finetuning/meristax_ema.py`](../../examples/finetuning/meristax_ema.py).
