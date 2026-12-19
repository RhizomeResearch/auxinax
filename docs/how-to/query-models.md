# Query models and stateful updates

Query-based segmentation models add three things to an ordinary fine-tune: a schedule-like controller (attention-mask
annealing), stochastic forwards (point sampling, mask removal), and mutable normalization state. This page shows how to
wire them to the composite step so that a rejected update, a skipped batch and a resumed run all behave consistently. It
applies to any model with mutable state or a stochastic forward.

## The standard stateful step

Use `axft.make_finetune_update_step` with `state_policy="microbatch_sequential"`, a physical batch, and
`accumulation_steps=1`. The model library supplies the model state; the step state carries it together with the counters
and RNG streams. The example uses a small BatchNorm network in place of a query model, so that it runs offline in
seconds:

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.finetune as axft
import meristax.finetune as mxft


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


net, net_state = eqx.nn.make_with_state(BatchNormNet)(jr.key(0))
plan = mxft.prepare_finetune(
    net, trainable=mxft.TrainableSpec(mode="full"), model_state=net_state
)
optim = axft.adamw_from_plan(plan, total_steps=20, base_lr=1e-2)

labels = jnp.arange(16) % 4
inputs = jr.normal(jr.key(1), (16, 8)) + labels[:, None]


def loss_fn(model, model_state, forward_key, inputs, labels, position):
    mask_key, _ = jr.split(
        forward_key
    )  # fixed order; a second stochastic operation takes the other key
    keep_probability = jnp.minimum(
        1.0, 0.5 + 0.25 * position
    )  # annealed with the update count
    keep = jr.bernoulli(mask_key, keep_probability, inputs.shape)
    logits, model_state = jax.vmap(
        model, in_axes=(0, None), out_axes=(0, None), axis_name="batch"
    )(inputs * keep, model_state)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits, labels
    ).mean(), model_state


step = eqx.filter_jit(
    axft.make_finetune_update_step(loss_fn, optim, state_policy="microbatch_sequential")
)
trainable = plan.trainable
step_state = axft.init_finetune_step_state(
    optim, trainable, model_state=plan.model_state, rng_seed=0
)

for attempt in range(4):
    before = step_state
    position = step_state.counters.successful_update  # read before the update
    batch = (
        inputs * jnp.nan if attempt == 1 else inputs
    )  # the second attempt is nonfinite
    trainable, step_state, info = step(
        trainable, step_state, plan.frozen, batch, labels, position
    )
    state_changed = any(
        not bool(jnp.array_equal(old, new))
        for old, new in zip(
            jax.tree.leaves(before.model_state), jax.tree.leaves(step_state.model_state)
        )
    )
    print(int(position), bool(info.update_applied), state_changed)
```

```text
0 True True
1 False False
1 True True
2 True True
```

The rejected attempt leaves the parameters, the normalization state, the annealing position and the forward key where
they were, so the next attempt repeats it with the same position. [Training steps](training-steps.md#the-composite-step)
documents the step, its state and the `info` it returns.

## Inspecting the plan

Query-based segmentation plans can select learned queries, lateral layers, decoder blocks, prediction heads, and encoder
blocks at the same time. Compile the model library's plan directly, then check it before training:

- `plan.report.parameters` lists each selected logical ID, physical path, label, and recorded depth. Compare those rows
  with `bundle.report.policy_table()` and `bundle.report.group_table()`
  ([groups and rules](configuration.md#how-a-plan-becomes-parameter-groups)).
- In a frozen-encoder plan, confirm that no encoder leaf is trainable and that the optimizer state contains no encoder
  moments.
- When the recipe requests layer-wise rates, use the plan's depth metadata and inspect the resolved effective rate for
  every encoder depth.

Generic model buffers and mutable normalization state belong to the model, not the optimizer.

## Annealing position and RNG

For attention-mask annealing, derive the controller position from `step_state.counters.successful_update` **before** the
next update, as the example does. The first update has position zero. Pass that position to the loss function, where the
model library builds its mask state. A rejected update leaves the position unchanged, so the next attempt uses the same
annealing position.

Split the loss function's `forward_key` for point sampling and mask removal in a fixed order, and save the resulting
`RNGStreams` with the optimizer state to reproduce the next stochastic forward. If these operations use separate
caller-owned keys, checkpoint those keys too.

Prepare assignments and sampled-point context from the same forward whose predictions enter the differentiated loss.
Meristax's `meristax.vision.query_training.prepare_query_loss` and `query_segmentation_loss` can run together inside
that loss callback; preparation stops differentiation through matching and point selection and does not require a second
model forward. Keep images, targets, and incoming model state as explicit compiled-step arguments. If a forward is
intentionally recomputed, replay its keys, mask state, sampling context, and incoming normalization state.

## Loss denominators

Start with a physical batch and `accumulation_steps=1`, and declare whether each loss term is normalized by valid
examples, points, pixels, or another explicit denominator.

- Query classification, mask BCE, and Dice can have different denominators. Sum each component's numerators and
  denominators across the physical batch before dividing and applying its coefficient. Averaging per-image scalar losses
  gives different weighting.
- A weighted sum of these ratios cannot generally use one `LossBundle.normalizer` for exact accumulation
  ([loss bundles](training-steps.md#loss-bundles)).
- With Meristax's query-training utilities, use `meristax.vision.query_training.reduce_query_losses` on the vmapped
  results. Its named-axis reduction combines loss statistics; the caller still owns parameter-gradient aggregation.
- An invalid active target or prediction produces an invalid result and a nonfinite total. Return that total, so that
  the update helper rejects the attempt instead of turning it into a zero-loss update.
- If the whole batch has no supervision, do not call the update step, even when the loss library returns zero. This
  leaves optimizer state, schedule position, model state, and RNG unchanged. To record the attempt, use the
  [skip step](training-steps.md#skipping-a-batch).
- If accumulation is needed later, qualify each loss denominator and the normalization-state evolution at the chosen
  physical and effective batch sizes.

## Validity-aware BatchNorm

Exclude entirely ignored and padded examples from batch-dependent normalization. Remove them before the forward, or use
the model library's explicit normalization-validity argument; setting their loss weight to zero is insufficient.

For PMT's validity-aware BatchNorm route, pass `example_valid=targets.supervised` per image when wholly unlabelled
images should not participate, and supply finite padded image inputs. A supervised example with an empty target set
still supplies no-object classification loss.

## Model-state policy

For mutable normalization, pass the state supplied by the model library to `init_finetune_step_state` and use
`state_policy="microbatch_sequential"` with `make_finetune_update_step`. Return the proposed normalization state with
the loss and let the update helper commit it once:

| Outcome of the step | Model state                      | Parameters | Forward key      |
| ------------------- | -------------------------------- | ---------- | ---------------- |
| Successful          | The proposed forward state       | Updated    | Advances         |
| Nonfinite           | Discarded; the old state is kept | Unchanged  | Does not advance |

[Training steps](training-steps.md#model-state) lists the other policies.

## Checkpointing

Save the complete step state: optimizer state, any master parameters or loss scale, accumulation state, model state,
counters, and RNG. `axft.make_step_state_checkpoint` does this in one call
([composite step state](state-and-checkpoints.md#composite-step-state)).

- The optimizer checkpoint must identify the matching model-parameter artifact.
- On restore, rebuild the same plan and bundle, load the model artifact and matching checkpoint, and resume from the
  saved successful-update count.
- The array reader's trusted restore template must have the same optional component structure as the saved step,
  including master parameters if the step helper has materialized them.
- For evaluation, call `bind_evaluation_view` with an explicit `optimizer` or `ema` view and the matching model-state
  snapshot; the selected parameter view does not create a different normalization-state snapshot
  ([EMA, SWA and evaluation views](averaging.md)).

## Related pages

- [Training steps](training-steps.md): the composite step, counters, RNG streams and loss bundles.
- [Optimizer state and checkpoints](state-and-checkpoints.md): save and restore examples.
- [EMA, SWA and evaluation views](averaging.md): evaluation views.
- [Plans and the plan contract](../concepts/plans.md): what a plan records for each parameter.
