# SAM and ASAM

Sharpness-aware minimization (SAM) measures each gradient at a perturbed point: it moves the parameters a distance `rho`
along the normalized gradient, takes the gradient there, and gives that gradient to the optimizer at the original
parameters. ASAM, its adaptive variant, scales the move by each parameter's magnitude. Either way an update costs two
forward-backward passes. `auxinax.finetune` provides both as step factories around any compiled bundle; this page shows
the standard step, then ASAM, microbatches, models with mutable state and precision policies.

## A SAM step

Compile the optimizer as usual, then build the step with `axft.make_sam_step` in place of `make_plan_update_step`:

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


plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
base = axft.compile_optimizer(
    plan, recipe=axft.full_ft_adamw(total_steps=10, base_lr=3e-3)
)

sam = axft.SAMConfig(rho=0.05)
sam_step = eqx.filter_jit(
    axft.make_sam_step(plan=plan, base_optimizer=base, config=sam, loss_fn=loss_fn)
)

trainable, opt_state = plan.trainable, base.init(plan.trainable)
history = []
for _ in range(10):
    trainable, opt_state, info = sam_step(trainable, opt_state, images, labels)
    history.append(float(info.loss))
assert history[-1] < history[0] and float(info.perturbed_loss) > float(info.loss)
print(
    f"perturbation norm {float(info.perturbation_norm):.3f}"
)  # 0.050, the configured rho
```

The step calls `loss_fn(plan.combine(trainable), *args)` twice and returns `(trainable, opt_state, info)`. The returned
parameters descend from the unperturbed ones; the perturbation exists only inside the step. Updates are applied with
round-to-nearest. `info` is a `SAMStepInfo`:

| Field                  | Content                                                                           |
| ---------------------- | --------------------------------------------------------------------------------- |
| `loss`                 | Loss at the current parameters (first pass)                                       |
| `perturbed_loss`       | Loss at the perturbed parameters (second pass)                                    |
| `aux`, `perturbed_aux` | With `has_aux=True`, the second element of each pass's `(loss, aux)`; else `None` |
| `grad_norm`            | Global L2 norm of the first-pass gradient                                         |
| `perturbation_norm`    | Global L2 norm of the perturbation; `rho` for SAM, up to `eps`                    |

A pretrained backbone, a LoRA plan or another optimizer family changes only `plan` and `base`. The perturbation
primitive itself, for loops that do not use a plan, is `ax.sam_perturbation` ([wrappers](../optimizers/wrappers.md)).

## Switch to ASAM

Pass an `axft.ASAMConfig` instead. ASAM multiplies the ascent direction of each parameter `w` by `(abs(w) + eta) ** 2`
and normalizes it by the norm of `(abs(w) + eta) * grad`, so the perturbation follows the scale of the weights:

```python docs-test:requires=meristax,equinox
asam = axft.ASAMConfig(rho=0.5, eta=0.01)
asam_step = eqx.filter_jit(
    axft.make_sam_step(plan=plan, base_optimizer=base, config=asam, loss_fn=loss_fn)
)
_, _, asam_info = asam_step(plan.trainable, base.init(plan.trainable), images, labels)
assert float(asam_info.perturbed_loss) > float(asam_info.loss)
```

`rho` does not mean the same distance in the two methods (the defaults are `0.05` and `0.5`): sweep `rho` and `eta` for
the task. [ASAM paper](https://proceedings.mlr.press/v139/kwon21b.html) and
[reference ascent step](https://github.com/shi27feng/ASAM/blob/f156a680171db16d551c0d85cba2514fa3bff6a2/asam.py)
(archived source).

## Choose what is perturbed

Two masks control the perturbation.

The **inclusion mask** comes from the config. `perturb_bias` and `perturb_norm` default to `True` for SAM and `False`
for ASAM, while `perturb_quant_params` defaults to `False` for both so ascent perturbations do not push learned
`"quant.scale"` or `"quant.zero_point"` leaves out of their feasible domain on Pass 2. The test is made per plan group,
not per leaf: a group is left out when `"bias"` / `"norm"` appears in its label, its role or one of its tags, or when
its exact lowercased role or tags match `"quant.scale"` or `"quant.zero_point"` (unless `perturb_quant_params=True`). On
a Meristax plan the biases of a block share a `*_no_decay` group with its normalization parameters, and that group's
role is `norm`, so `perturb_norm` decides for both. `axft.sam_cost_report(plan, config)` reports the bytes that are
included, which is the quickest way to see the effect:

```python docs-test:requires=meristax,equinox
for config in (
    sam,
    asam,
    axft.ASAMConfig(perturb_bias=True),
    axft.ASAMConfig(perturb_bias=True, perturb_norm=True),
):
    report = axft.sam_cost_report(plan, config)
    print(
        report["method"],
        report["forward_backward_evaluations"],
        report["perturbation_bytes"],
    )
```

```text
SAM 2 128400
ASAM 2 124800
ASAM 2 124816
ASAM 2 128400
```

The report also carries `rho`, `adaptive`, `eta` and `norm`. It is static: it reads the plan, not a trained state.

The **adaptive mask** is the `adaptive_mask=` argument of the step factories, a PyTree of booleans shaped like
`plan.trainable`. It selects which included leaves use the `abs(w) + eta` scale; an included leaf with a false entry
uses a scale of one. Without it every included leaf is scaled. To reproduce the ASAM authors' rule, which perturbs
weights adaptively and biases plainly, include every group and mark only the weights adaptive:

```python docs-test:requires=meristax,equinox
weights = jax.tree.map(lambda leaf: leaf.ndim > 1, plan.trainable)
authors_step = eqx.filter_jit(
    axft.make_sam_step(
        plan=plan,
        base_optimizer=base,
        config=axft.ASAMConfig(rho=0.5, eta=0.01, perturb_bias=True, perturb_norm=True),
        adaptive_mask=weights,
        loss_fn=loss_fn,
    )
)
_, _, authors_info = authors_step(
    plan.trainable, base.init(plan.trainable), images, labels
)
```

Whether normalization parameters belong in the perturbation depends on the model; where the plan groups them apart from
the biases, `perturb_norm=False` keeps them out. `adaptive_mask` with a `SAMConfig` raises `ValueError` on the first
call.

## Accumulate microbatches

The base optimizer must be compiled with `accumulation_steps=1`; the factories raise `ValueError` otherwise. To split a
batch that does not fit in memory, give the batch arguments a leading microbatch axis and pass `microbatch_axis`. Each
pass then loops over the microbatches at fixed parameters, and the reduced loss and gradient feed the perturbation and
the single optimizer update:

```python docs-test:requires=meristax,equinox
micro_step = eqx.filter_jit(
    axft.make_sam_step(
        plan=plan, base_optimizer=base, config=sam, loss_fn=loss_fn, microbatch_axis=0
    )
)
micro_images, micro_labels = images.reshape(4, 4, 3, 16, 16), labels.reshape(4, 4)
_, _, micro_info = micro_step(
    plan.trainable, base.init(plan.trainable), micro_images, micro_labels
)
print(
    f"{float(micro_info.loss):.4f} {history[0]:.4f}"
)  # four microbatches of 4 match one batch of 16
```

| Argument               | Default  | Meaning                                                                                                                                                                |
| ---------------------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `microbatch_axis`      | `None`   | Axis of the step's array arguments to split; `None` runs each pass on the whole batch                                                                                  |
| `microbatch_count`     | `None`   | Number of microbatches. Inferred from the arrays' size along the axis, which must agree. Arrays whose size differs from the count are passed whole to every microbatch |
| `microbatch_reduction` | `"mean"` | `"mean"` divides the summed loss and gradients by the count; `"sum"` keeps the sums                                                                                    |

Sums accumulate in the bundle's accumulation dtype ([precision policies](precision.md)).

## Stateful models

`axft.make_stateful_sam_step` handles models with mutable state, such as BatchNorm statistics in an `eqx.nn.State`, and
models that need a PRNG key. Its loss is `loss_fn(model, model_state, key, *args) -> (loss, new_model_state)` and its
step is `step(trainable, opt_state, model_state, rng, *args) -> (trainable, opt_state, model_state, rng, info)`, with
`rng` from `axft.init_rng_streams(seed)`:

```python docs-test:requires=meristax,equinox
class BatchNormNet(eqx.Module):
    fc: eqx.nn.Linear
    norm: eqx.nn.BatchNorm
    head: eqx.nn.Linear

    def __init__(self, key):
        fc_key, head_key = jr.split(key)
        self.fc = eqx.nn.Linear(8, 16, key=fc_key)
        self.norm = eqx.nn.BatchNorm(16, axis_name="batch", mode="batch")
        self.head = eqx.nn.Linear(16, 4, key=head_key)

    def __call__(self, x, state):
        x, state = self.norm(jax.nn.relu(self.fc(x)), state)
        return self.head(x), state


net, net_state = eqx.nn.make_with_state(BatchNormNet)(jr.key(2))
state_plan = mxft.prepare_finetune(
    net,
    trainable=mxft.TrainableSpec(mode="full"),
    model_state=net_state,
    state_policy=mxft.StatePolicy(
        training="microbatch_sequential", sam_second_pass="discard"
    ),
)


def stateful_loss(model, state, key, features, labels):
    logits, state = jax.vmap(
        model, in_axes=(0, None), out_axes=(0, None), axis_name="batch"
    )(features, state)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean(), state


state_base = axft.adamw_from_plan(state_plan, total_steps=10, base_lr=1e-2)
stateful_step = eqx.filter_jit(
    axft.make_stateful_sam_step(
        plan=state_plan,
        base_optimizer=state_base,
        config=sam,
        loss_fn=stateful_loss,
        state_policy=state_plan.state_policy.training,
    )
)

features = jr.normal(jr.key(3), (16, 8))
st_trainable, st_opt_state = state_plan.trainable, state_base.init(state_plan.trainable)
model_state, rng = state_plan.model_state, axft.init_rng_streams(0)
for _ in range(3):
    st_trainable, st_opt_state, model_state, rng, st_info = stateful_step(
        st_trainable, st_opt_state, model_state, rng, features, labels
    )
assert bool(st_info.update_applied) and int(st_info.failed_pass) == 0
```

How the two passes treat state and randomness:

- Both passes start from the same incoming `model_state` and receive the same `key`, drawn from the `sam` stream, so
  dropout masks and other sampling are identical at the two points. Pass `pass_quantization_key=True` to also draw one
  `quantization_key` from `rng.quantization` and replay it identically across Pass 1 and Pass 2 via the keyword argument
  `quantization_key=...` on `loss_fn`.
- The state returned by the first pass is committed only when both passes and the resulting update (and Pass-1 model
  state) are finite. The state returned by the second, perturbed pass is always discarded; it is available as
  `info.perturbed_model_state`.
- `info` is a `StatefulSAMStepInfo`: the `SAMStepInfo` fields plus `proposed_model_state`, `perturbed_model_state`,
  `all_finite`, `failed_pass` (0 for none, 1 or 2 for the pass that was nonfinite), `sam_key`, `update_applied` and
  `quantization_key` (`None` unless `pass_quantization_key=True`).
- A nonfinite pass leaves parameters, optimizer state, model state and RNG streams unchanged. On
  `make_finetune_sam_step`, pass `freeze_model_state_after_steps=T` to keep `model_state` frozen once
  `counters.successful_update >= T`.

`state_policy` names what happens to the first-pass state. Meristax records the intended semantics in
`mxft.StatePolicy`, stored as `plan.state_policy`; Auxinax does not read it, so pass its `training` field as above.

| `state_policy`                      | Committed model state                                                                                                                                                               |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"microbatch_sequential"` (default) | The first pass's state                                                                                                                                                              |
| `"frozen"`, `"external"`            | None: the incoming state is returned, and the first pass's state stays in `info.proposed_model_state`                                                                               |
| `"optimizer_step_aggregate"`        | Aggregated via `model_state_aggregator` (`make_leaf_state_aggregator` or a binary `(old_state, proposed_state) -> state` hook); without it the factory raises `NotImplementedError` |

With `has_aux=True` the loss returns `((loss, aux), new_model_state)`.

## Precision policies

`make_sam_step` and `make_stateful_sam_step` update the parameters you pass. When the bundle's
[precision policy](precision.md) keeps FP32 master parameters or scales the loss, they warn, because they neither
maintain masters nor scale the loss; `make_sam_step` also rejects stochastic parameter rounding, which
`make_stateful_sam_step` supports through `rng.stochastic_rounding`. `axft.make_finetune_sam_step` honors the whole
policy. It takes the stateful loss signature and carries everything else in a `FineTuneStepState`
([training steps](training_steps.md)):

```python docs-test:requires=meristax,equinox
def keyed_loss(model, model_state, key, images, labels):
    return loss_fn(model, images, labels), model_state


finetune_sam_step = eqx.filter_jit(
    axft.make_finetune_sam_step(
        plan=plan, base_optimizer=base, config=sam, loss_fn=keyed_loss
    )
)
visible, step_state = (
    plan.trainable,
    axft.init_finetune_step_state(base, plan.trainable),
)
for _ in range(3):
    visible, step_state, ft_info = finetune_sam_step(
        visible, step_state, plan.frozen, images, labels
    )
print(int(step_state.counters.successful_update))  # 3
```

With master parameters the perturbation is computed from, and added to, the masters; both passes evaluate the model at
the visible dtype and share one loss scale, and a nonfinite pass rejects the update and lowers a dynamic loss scale.

## Configuration reference

| Field                                                        | `SAMConfig`   | `ASAMConfig`  | Meaning                                                                                             |
| ------------------------------------------------------------ | ------------- | ------------- | --------------------------------------------------------------------------------------------------- |
| `rho`                                                        | `0.05`        | `0.5`         | Size of the perturbation; must be positive                                                          |
| `eta`                                                        | not a field   | `0.01`        | Added to `abs(w)` in the adaptive scale; non-negative                                               |
| `norm`                                                       | `"global_l2"` | `"global_l2"` | One L2 norm over all included leaves; the only value                                                |
| `eps`                                                        | `1e-12`       | `1e-12`       | Added to the norm before dividing                                                                   |
| `perturb_bias`, `perturb_norm`                               | `True`        | `False`       | Include groups whose label, role or tags contain `"bias"` / `"norm"`                                |
| `perturb_quant_params`                                       | `False`       | `False`       | Include groups matching `"quant.scale"` / `"quant.zero_point"` in SAM/ASAM ascent perturbations     |
| `axis_name`, `partition_axis_names`, `replicated_axis_names` | `None`        | `None`        | Mapped axes over which parameter shards are summed into the norm ([distributed](../distributed.md)) |

| Factory                       | Loss signature                                                       | Step signature                                                                                          |
| ----------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `axft.make_sam_step`          | `loss_fn(model, *args) -> loss`                                      | `step(trainable, opt_state, *args) -> (trainable, opt_state, info)`                                     |
| `axft.make_stateful_sam_step` | `loss_fn(model, model_state, key, *args) -> (loss, new_model_state)` | `step(trainable, opt_state, model_state, rng, *args) -> (trainable, opt_state, model_state, rng, info)` |
| `axft.make_finetune_sam_step` | Same as stateful                                                     | `step(visible_params, step_state, frozen, *args) -> (visible_params, step_state, info)`                 |

All three take `plan=`, `base_optimizer=`, `config=` (default: SAM with `rho=0.05`), `adaptive_mask=`, `loss_fn=` and
`has_aux=False` as keywords. The microbatch arguments belong to `make_sam_step`; `state_policy=`,
`model_state_aggregator=` and `pass_quantization_key=` to the other two, and `freeze_model_state_after_steps=` to
`make_finetune_sam_step`.

## Pitfalls

- **The ASAM defaults skip groups, not leaves.** A group that mixes biases with other leaves is skipped or kept as a
  whole, depending on its label, role and tags. Check `perturbation_bytes`.

## Related pages

- [Training steps](training_steps.md): the other step factories, `FineTuneStepState` and stateful models without SAM.
- [Precision policies](precision.md): master parameters, loss scaling and which step honors what.
- [Wrappers](../optimizers/wrappers.md): `ax.sam_perturbation` for hand-written loops.
- Scripts: [`meristax_sam.py`](../../examples/finetuning/meristax_sam.py) and
  [`meristax_asam.py`](../../examples/finetuning/meristax_asam.py).
