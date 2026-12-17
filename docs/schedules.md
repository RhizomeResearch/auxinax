# Schedules

A learning-rate schedule is a function from the update count to a learning rate. Auxinax builds four kinds, all plain
`optax.Schedule` functions that you pass as `learning_rate=` to any Auxinax or Optax optimizer. It also provides
[Schedule-Free optimizers](#schedule-free-optimizers), which average iterates instead of relying on a tuned decay. This
page covers the core API; fine-tuning plans configure the same schedules through
[`axft.ScheduleConfig`](finetuning/configuration.md).

## Use a schedule

Build the schedule, evaluate it at a few counts to check its shape, then hand it to an optimizer. The first update uses
count `0`, so a run of `total_steps` updates reads counts `0` to `total_steps - 1`.

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

schedule = ax.wsd_schedule(
    peak_lr=1e-2, total_steps=200, warmup_fraction=0.1, decay_fraction=0.2
)
print([round(float(schedule(count)), 4) for count in (0, 10, 20, 100, 160, 180, 199)])
```

```text
[0.0005, 0.0052, 0.01, 0.01, 0.01, 0.0049, 0.0]
```

```python
w_key, x_key, noise_key = jr.split(jr.key(0), 3)
inputs = jr.normal(x_key, (256, 4))
clean_targets = inputs @ jr.normal(w_key, (8, 4)).T
targets = clean_targets + jr.normal(noise_key, (256, 8))
params = {"w": jnp.zeros((8, 4)), "b": jnp.zeros((8,))}


def loss_fn(params, inputs, targets):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def fit(optimizer, steps=200):
    @jax.jit
    def step(params, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(params, inputs, targets)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return ax.apply_updates(params, updates, stochastic=False), opt_state, loss

    fitted, opt_state = params, optimizer.init(params)
    for _ in range(steps):
        fitted, opt_state, loss = step(fitted, opt_state)
    return float(loss)


start = float(loss_fn(params, inputs, targets))
final = fit(ax.adamw(learning_rate=schedule, weight_decay=1e-4))
print(f"{start:.3f} -> {final:.3f}")
assert final < start
```

## Warmup-stable-decay

`ax.wsd_schedule(peak_lr, total_steps, ...)` ramps up to `peak_lr`, holds it, then decays to `final_lr_ratio * peak_lr`.
Size the two ramps with fractions of `total_steps` or with explicit step counts, and pick a shape for each:

```python
by_steps = ax.wsd_schedule(
    1.0, total_steps=10, warmup_steps=3, decay_steps=4, final_lr_ratio=0.1
)
print([round(float(by_steps(count)), 3) for count in range(10)])

by_fraction = ax.wsd_schedule(
    1e-2, total_steps=200, decay_fraction=0.5, decay_shape="cosine", final_lr_ratio=0.01
)
assert jnp.isclose(by_fraction(199), 1e-4)
```

```text
[0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0, 0.7, 0.4, 0.1]
```

Each shape maps a ramp's progress `p` in `[0, 1]` to a fraction. Warmup returns `peak_lr * shape(p)`; decay moves from
the peak to the floor by `shape(p)`.

| Shape           | `shape(p)`                      | Extra keyword argument                                 |
| --------------- | ------------------------------- | ------------------------------------------------------ |
| `"linear"`      | `p`                             |                                                        |
| `"cosine"`      | `(1 - cos(pi * p)) / 2`         |                                                        |
| `"power"`       | `p ** power`                    | `warmup_power=1.0`, `decay_power=1.0` (positive)       |
| `"exponential"` | `expm1(rate * p) / expm1(rate)` | `exponential_rate=5.0` (nonzero, shared by both ramps) |

| Argument          | Default    | Meaning                                                                     |
| ----------------- | ---------- | --------------------------------------------------------------------------- |
| `peak_lr`         | required   | Learning rate of the stable phase.                                          |
| `total_steps`     | required   | Number of updates in the run. Must be positive.                             |
| `warmup_fraction` | `0.1`      | `warmup_steps = int(total_steps * warmup_fraction)`.                        |
| `decay_fraction`  | `0.1`      | `decay_steps = int(total_steps * decay_fraction)`.                          |
| `warmup_shape`    | `"linear"` | Shape of the warmup ramp.                                                   |
| `decay_shape`     | `"linear"` | Shape of the decay ramp.                                                    |
| `final_lr_ratio`  | `0.0`      | Floor relative to `peak_lr`, in `[0, 1]`.                                   |
| `warmup_steps`    | `None`     | Keyword-only. Explicit count; overrides `warmup_fraction`.                  |
| `decay_steps`     | `None`     | Keyword-only. Explicit count; overrides `decay_fraction`.                   |
| `end_lr_ratio`    | `None`     | Keyword-only alias of `final_lr_ratio`. If both are set they must be equal. |

`warmup_steps + decay_steps` must not exceed `total_steps`.

### Slot arithmetic

A slot is one count. The example above (`warmup_steps=3`, `decay_steps=4`, ten updates) shows every rule:

| Counts                                           | Phase  | Value                                                                                                                                                    |
| ------------------------------------------------ | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0` to `warmup_steps`                            | Warmup | `warmup_steps + 1` slots at progress `(count + 1) / (warmup_steps + 1)`. Count `warmup_steps` is at the peak.                                            |
| in between                                       | Stable | `peak_lr`.                                                                                                                                               |
| `total_steps - decay_steps` to `total_steps - 1` | Decay  | `decay_steps` slots at progress `(count - (total_steps - decay_steps)) / (decay_steps - 1)`. The first is still at the peak; the last returns the floor. |
| `total_steps` and later                          | After  | The floor when there is a decay phase, otherwise `peak_lr`.                                                                                              |

So a ramp of `w` slots that reaches the peak at count `w - 1` needs `warmup_steps=w - 1`, and `decay_steps=d` gives
`d - 1` slots below the peak; ask for `d + 1` if the first decay slot must already be below it. With `decay_steps=1` the
single decay slot, count `total_steps - 1`, returns the floor. With `warmup_steps=0` count `0` is at the peak.

## Power decay

`ax.power_decay_schedule(peak_lr, total_steps, power, ...)` has no stable phase. After an optional warmup it moves from
the peak to the floor `final_lr_ratio * peak_lr` by the factor `(1 - progress) ** power`, where `progress` runs from 0
at count `warmup_steps` to 1 at count `total_steps - 1`. `power=1.0` is a linear decay.

```python
power_decay = ax.power_decay_schedule(
    1.0, total_steps=10, power=2.0, warmup_fraction=0.2
)
print([round(float(power_decay(count)), 3) for count in range(10)])
```

```text
[0.333, 0.667, 1.0, 0.735, 0.51, 0.327, 0.184, 0.082, 0.02, 0.0]
```

`power` is required and positive. The other arguments are `warmup_fraction=0.0` (warmup slots are counted as for WSD),
`warmup_shape="linear"`, `final_lr_ratio=0.0`, `warmup_power=1.0` and `exponential_rate=5.0`, with the same meaning as
above. This schedule takes no explicit step counts.

## Cosine annealing

`ax.cosine_annealing_schedule(peak_lr, t_max, ...)` evaluates the closed form of PyTorch's `CosineAnnealingLR`. With `i`
the number of slots since warmup ended:

```text
lr(i) = end_lr + (peak_lr - end_lr) * (1 + cos(pi * i / t_max)) / 2,   end_lr = end_lr_ratio * peak_lr
```

The floor is reached at slot `t_max`, not before: a run of exactly `t_max` updates ends at
`(1 + cos(pi * (t_max - 1) / t_max)) / 2` of the way from the floor to the peak. After `t_max`, `after_end="clamp"`
holds the floor and `after_end="cycle"` keeps following the cosine back up, as PyTorch does.

```python
clamped = ax.cosine_annealing_schedule(1.0, t_max=8)
cycling = ax.cosine_annealing_schedule(1.0, t_max=8, after_end="cycle")
print([round(float(clamped(count)), 3) for count in (0, 4, 7, 8, 12)])
print([round(float(cycling(count)), 3) for count in (0, 4, 7, 8, 12)])
```

```text
[1.0, 0.5, 0.038, 0.0, 0.0]
[1.0, 0.5, 0.038, 0.0, 0.5]
```

| Argument       | Default   | Meaning                                                                                        |
| -------------- | --------- | ---------------------------------------------------------------------------------------------- |
| `peak_lr`      | required  | Learning rate at the first slot after warmup (PyTorch's base learning rate).                   |
| `t_max`        | required  | Slots from the peak to the floor (PyTorch's `T_max`). Must be positive.                        |
| `end_lr_ratio` | `0.0`     | Keyword-only. Floor relative to `peak_lr` (PyTorch's `eta_min / base_lr`).                     |
| `warmup_steps` | `0`       | Keyword-only. Linear warmup slots at `peak_lr * (count + 1) / warmup_steps` before the cosine. |
| `after_end`    | `"clamp"` | Keyword-only. `"clamp"` or `"cycle"`.                                                          |

The last warmup slot and the first cosine slot are both at the peak. PyTorch computes the same values recursively, so
its floats can differ from this closed form in the last bits. Auxinax evaluates the equivalent
`sin(pi * (1 - i / t_max) / 2) ** 2` in `float32`, which stays accurate in the last slots, where the factor is small.

## Step once per epoch

`ax.interval_schedule(schedule, steps_per_interval)` holds a schedule for `steps_per_interval` updates: it returns
`schedule(count // steps_per_interval)`. The wrapped schedule then counts intervals, so its `t_max`, `total_steps` and
`warmup_steps` are numbers of epochs. This matches a PyTorch scheduler stepped once per epoch.

```python
steps_per_epoch = 3
per_epoch = ax.interval_schedule(
    ax.cosine_annealing_schedule(1.0, t_max=4), steps_per_epoch
)
print([round(float(per_epoch(count)), 3) for count in range(9)])
```

```text
[1.0, 1.0, 1.0, 0.854, 0.854, 0.854, 0.5, 0.5, 0.5]
```

`steps_per_interval` must be a positive integer; `1` returns the schedule unchanged. With a short last epoch, pass the
number of batches the loader yields per epoch, `ceil(examples / batch_size)`.

## Schedule-Free optimizers

A Schedule-Free optimizer keeps two parameter sequences. The one you hold and differentiate is the training sequence.
The other is a weighted average of the base optimizer's iterates, and it is the one to validate and export. The
optimizer state stores the base iterate `z`; the training parameters are the interpolation `y = b1 * x + (1 - b1) * z`,
and `ax.schedule_free_eval_params(opt_state, params)` solves that for the average `x`.

Train as usual, then read the averaged sequence. Gradients here come from minibatches of four examples:

```python
optimizer = ax.schedule_free_adam(learning_rate=0.3, total_steps=100)
opt_state = optimizer.init(params)


@jax.jit
def train_step(params, opt_state, step):
    batch = jr.choice(jr.fold_in(jr.key(1), step), inputs.shape[0], (4,), replace=False)
    grads = jax.grad(loss_fn)(params, inputs[batch], targets[batch])
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return ax.apply_updates(params, updates, stochastic=False), opt_state


train_params = params
for step in range(100):
    train_params, opt_state = train_step(train_params, opt_state, step)

eval_params = ax.schedule_free_eval_params(opt_state, train_params)
train_loss = float(loss_fn(train_params, inputs, targets))
eval_loss = float(loss_fn(eval_params, inputs, targets))
print(f"training sequence: {train_loss:.3f}")
print(f"averaged sequence: {eval_loss:.3f}")
assert max(train_loss, eval_loss) < start and train_loss != eval_loss
```

```text
training sequence: 1.095
averaged sequence: 1.069
```

The two sequences are different points. With noisy gradients the training sequence keeps moving around the average, as
it does here; early in a run the average can also lag behind. Keep training on `train_params` and never feed
`eval_params` back into `update`.

### Prebuilt optimizers

Each prebuilt optimizer takes a peak `learning_rate` and `total_steps`, and builds an internal linear
warmup-stable-decay schedule for the step size, with `warmup_fraction=0.1` and `decay_fraction=0.1`. Its cooldown is the
one analysed for Schedule-Free in [Schedulers for Schedule-free](https://arxiv.org/abs/2511.07767):
`(total_steps - count) / decay_steps` of the peak, which is `1 / decay_steps` at the last count instead of zero, so the
last gradient still moves the parameters. The base optimizers run without their own momentum; `sf_b1` (default `0.9`)
takes that role.

| Optimizer                 | Base update                                                                  | Other leaves                                       |
| ------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------- |
| `ax.schedule_free_adam`   | AdamW with `b1=0.0`, `b2=0.999`                                              |                                                    |
| `ax.schedule_free_prism`  | PRISM on matrices, `prism_b1=0.0`                                            | AdamW fallback, optionally at `adam_learning_rate` |
| `ax.schedule_free_aurora` | Aurora on matrices, `aurora_b1=0.0`; `riemannian=True` for Riemannian Aurora | AdamW fallback, optionally at `adam_learning_rate` |
| `ax.schedule_free_kron`   | PSGD Kron with whitened gradients and no momentum                            |                                                    |

The remaining arguments are those of the base optimizer ([choosing an optimizer](optimizers/index.md)), except Magma and
the momentum arguments that Schedule-Free replaces (`nesterov`, `bias_correction`, `momentum_accumulator`,
`adam_nesterov`). All four train the same way:

```python
for build in (
    ax.schedule_free_adam,
    ax.schedule_free_prism,
    ax.schedule_free_aurora,
    ax.schedule_free_kron,
):
    final = fit(build(learning_rate=3e-2, total_steps=50), steps=50)
    print(f"{build.__name__}: {start:.3f} -> {final:.3f}")
    assert final < start
```

### Wrap your own optimizer

`ax.schedule_free(base_optimizer, learning_rate, ...)` wraps any Optax transformation. The base optimizer must already
apply its own learning rate, because its output is the step for `z`. The `learning_rate` you pass to the wrapper, a
scalar or a schedule, only sets the averaging weights, so give both the same schedule:

```python
import optax

sgd_schedule = ax.wsd_schedule(0.1, total_steps=100)
generic = ax.schedule_free(
    optax.sgd(sgd_schedule), learning_rate=sgd_schedule, weighting_mode="practical"
)
generic_state = generic.init(params)
updates, generic_state = generic.update(
    jax.grad(loss_fn)(params, inputs, targets), generic_state, params
)
assert jax.tree.structure(updates) == jax.tree.structure(params)
```

`learning_rate` may also be a function `(count, params) -> tree` returning one scalar per averaged leaf. The PRISM and
Aurora wrappers use that to weight matrix and fallback leaves by their own rates. A leaf may have rate `None` only if it
is excluded from averaging.

For heterogeneous parameter trees (such as QAT models whose quantizer scales should stay on plain AdamW while weights
use Schedule-Free averaging), `ax.schedule_free` also accepts `averaging_mask=` (a boolean tree or callable marking
which leaves participate in Schedule-Free averaging; non-participating leaves store `None` in `ScheduleFreeState` and
pass `base_optimizer` updates through verbatim) and `project_params_fn=` (an idempotent feasibility projection applied
once to the combined `(z_next, non_participating_next)` tree before `y` interpolation, also accepted by
`ax.schedule_free_eval_params`). Set `project_params_takes_frozen=True` to bind a two-argument projector
`(params, frozen) -> params` (for example `lignax.clip_latent`); `update(..., frozen=...)` consumes `frozen` locally
without forwarding it to `base_optimizer`, and `ax.schedule_free_eval_params(..., frozen=...)` passes the same dynamic
`frozen` tree (raising `ValueError` if `frozen` is omitted when `project_params_takes_frozen=True`).

### Averaging weights

Step `t` enters the average with weight `c_t = w_t / (w_1 + ... + w_t)`. `weighting_mode` chooses `w_t` from the
learning rate `lr_t` of that step. It accepts an `ax.WeightingMode` member or its string value.

| `ax.WeightingMode` | Value           | `w_t`                                                                                         |
| ------------------ | --------------- | --------------------------------------------------------------------------------------------- |
| `THEORETICAL`      | `"theoretical"` | `1`: a uniform average, `c_t = 1 / t`.                                                        |
| `PRACTICAL`        | `"practical"`   | `lr_t ** weight_lr_power`, by default `lr_t ** 2`. Default of the prebuilt optimizers.        |
| `SCHEDULET`        | `"schedulet"`   | `lr_t`. Default of `ax.schedule_free`.                                                        |
| `POWER`            | `"power"`       | As `PRACTICAL`, with `lr_t` replaced by the largest learning rate seen so far (`use_lr_max`). |

Every mode multiplies `w_t` by `t ** r` (`r=0.0` by default, so no effect).

### ScheduleFree+

`schedule_free_plus=True` on a prebuilt optimizer switches on three components, each of which you can also set on its
own:

| Component         | Flag            | What it does                                                                                                       |
| ----------------- | --------------- | ------------------------------------------------------------------------------------------------------------------ |
| Polyak step size  | `polyak`        | Scales every step by `max(0, loss - polyak_f_star + correction)` over a running average of the gradient's L1 norm. |
| AdamC decay       | `use_adamc`     | Moves `weight_decay` out of the base optimizer and applies `-lr_t ** 2 * weight_decay * params` to `z` instead.    |
| Peak-rate weights | `sf_use_lr_max` | Computes the averaging weights from the largest learning rate seen so far.                                         |

It also changes the Adam defaults to `b1=0.9`, `b2=0.95` (`adam_b1`, `adam_b2` for the PRISM and Aurora fallbacks). It
does not enable interpolation annealing, averaging warmup or step weighting: set `sf_b1_anneal_steps`, `sf_c_warmup` and
`sf_r` yourself. With Polyak steps, pass the current loss to `update` as `loss=`, `function_value=` or `value=`:

```python
plus = ax.schedule_free_adam(
    learning_rate=0.5, total_steps=100, schedule_free_plus=True
)
plus_state = plus.init(params)


@jax.jit
def plus_step(params, opt_state):
    loss, grads = jax.value_and_grad(loss_fn)(params, inputs, clean_targets)
    updates, opt_state = plus.update(grads, opt_state, params, loss=loss)
    return ax.apply_updates(params, updates, stochastic=False), opt_state, loss


plus_params = params
for _ in range(100):
    plus_params, plus_state, loss = plus_step(plus_params, plus_state)
plus_start = float(loss_fn(params, inputs, clean_targets))
plus_final = float(
    loss_fn(
        ax.schedule_free_eval_params(plus_state, plus_params), inputs, clean_targets
    )
)
print(f"ScheduleFree+: {plus_start:.3f} -> {plus_final:.3f}")
assert plus_final < plus_start
```

`correction` is the inner product of the gradient with `z - params`, multiplied by the ratio of the next interpolation
coefficient to the current one when annealing. Only participating leaves contribute. Supply a scalar loss. When the
running gradient norm is exactly zero, Auxinax sets the Polyak multiplier to zero so AdamC decay and the averaging
weights stay finite. For positive norms the multiplier follows the [paper](https://arxiv.org/abs/2605.19095) with a
denominator floor. With a very small norm and a large positive loss gap, check that the resulting learning rate and its
powers fit in FP32. The generic wrapper exposes `polyak_eps` for adjusting the floor.

The
[authors' implementation](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamc_schedulefree_plus_paper.py)
uses a base multiplier of 1 and starts interpolation annealing at step zero. Auxinax follows its clock. For nonzero
`polyak_beta`, Auxinax follows Algorithm 1 and carries the raw exponential moving average between steps. The linked
implementation carries the bias-corrected value. The default `polyak_beta=0` makes these equivalent. See the
[mixed optimizer example](finetuning/research_profiles.md#schedulefree-with-learned-quantizers) for plan defaults.

### Schedule-Free arguments

The prebuilt optimizers prefix some wrapper arguments with `sf_`. Defaults are those of `ax.schedule_free`; where a
prebuilt optimizer differs, its default follows in parentheses.

| `ax.schedule_free`            | Prebuilt name                   | Default                   | Meaning                                                                                          |
| ----------------------------- | ------------------------------- | ------------------------- | ------------------------------------------------------------------------------------------------ |
| `b1`                          | `sf_b1`                         | `0.9`                     | Interpolation in `(0, 1]`. Zero would make the average unrecoverable from the training weights.  |
| `weighting_mode`              | `weighting_mode`                | `SCHEDULET` (`PRACTICAL`) | See [averaging weights](#averaging-weights).                                                     |
| `state_dtype`                 | `state_dtype`                   | `None`                    | Dtype of `z`. `None` keeps each parameter's dtype; BF16 `z` is rounded stochastically.           |
| `key`                         | `key`                           | `None`                    | PRNG key for that rounding. `None` uses a fixed seed.                                            |
| `r`                           | `sf_r`                          | `0.0`                     | Exponent of the step weighting `t ** r`.                                                         |
| `c_warmup`                    | `sf_c_warmup`                   | `0`                       | For this many first steps the average follows `z` (`c_t = 1`) and accumulates no weight.         |
| `weight_lr_power`             | `sf_weight_lr_power`            | `2.0`                     | Exponent for `PRACTICAL` and `POWER`.                                                            |
| `use_lr_max`                  | `sf_use_lr_max`                 | `False` (`None`)          | Weight by the running maximum learning rate. `None` follows `schedule_free_plus`.                |
| `b1_anneal_steps`             | `sf_b1_anneal_steps`            | `0`                       | Steps over which the interpolation moves from `b1` to `b1_max`. `0` keeps `b1` fixed.            |
| `b1_max`                      | `sf_b1_max`                     | `0.965`                   | End of that annealing. `None` means `b1`.                                                        |
| `polyak`                      | `polyak`                        | `False` (`None`)          | Polyak step size. `None` follows `schedule_free_plus`.                                           |
| `polyak_beta`                 | `polyak_beta`                   | `0.0`                     | Decay of the gradient-magnitude average, in `[0, 1)`.                                            |
| `polyak_f_star`               | `polyak_f_star`                 | `0.0`                     | Objective value subtracted from the loss.                                                        |
| `polyak_eps`                  | not exposed                     | `1e-30`                   | Floor of the Polyak denominator.                                                                 |
| `polyak_axis_name`            | `polyak_axis_name`              | `None`                    | Named axis to reduce Polyak statistics over ([multi-device training](distributed.md)).           |
| `lr_max_init`                 | not exposed                     | `1e-8`                    | Initial running maximum. `ax.schedule_free_adam` passes its `eps`.                               |
| `adamc_weight_decay`          | `weight_decay` with `use_adamc` | `0.0`                     | AdamC decay coefficient.                                                                         |
| `adamc_weight_decay_mask`     | `weight_decay_mask`             | `None`                    | Tree or function selecting the leaves that decay.                                                |
| `averaging_mask`              | not exposed                     | `None`                    | Tree or function selecting leaves that participate in Schedule-Free averaging.                   |
| `project_params_fn`           | not exposed                     | `None`                    | Idempotent feasibility projector `(params) -> params` or `(params, frozen) -> params`.           |
| `project_params_takes_frozen` | not exposed                     | `False`                   | When `True`, require dynamic `frozen=` on `update` / `schedule_free_eval_params` for projection. |

### Schedule-Free pitfalls

- **Evaluating the training sequence.** Validate and export `ax.schedule_free_eval_params(opt_state, params)`. To resume
  a run, save the training parameters and the optimizer state instead; the average is recomputed from them.
- **`update` needs `params`.** `optimizer.update(grads, opt_state)` raises `ValueError`.
- **`total_steps` is the real length of the run.** The internal schedule places its warmup and cooldown from it. Past
  `total_steps` the step size stays at the last cooldown value, `learning_rate / decay_steps`.
- **Wrapped state.** `ax.schedule_free_eval_params` needs the Schedule-Free state itself. Inside `optax.chain`, pass
  that element of the chain's state.
- **Complex parameters** are rejected at `init` and `update`.

The methods are described in *The Road Less Scheduled* (arXiv:2405.15682), *Schedulers for Schedule-free*
(arXiv:2511.07767, the weighting modes) and *ScheduleFree+* (arXiv:2605.19095); [references](optimizers/references.md)
has the citations.

## Related pages

- [Fine-tuning optimizers](finetuning/optimizers.md): `axft.ScheduleFreeConfig` applies Schedule-Free AdamW to the
  groups of a plan.
- [Fine-tuning configuration](finetuning/configuration.md): `axft.ScheduleConfig` wraps these schedules per plan, with
  schedule clocks and `steps_per_interval`.
- [Choosing an optimizer](optimizers/index.md) and [getting started](getting-started.md).
- [`examples/schedule_free_eval.py`](../examples/schedule_free_eval.py): a minimal Schedule-Free script.
