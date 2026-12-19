# Adapter fine-tuning

Adapter methods freeze the pretrained weights and train a small low-rank correction beside them. Meristax owns the model
side: it wraps the layers, decides which leaves train and labels them. Auxinax owns the optimizer side: it turns those
labels into groups and applies the method's update rule. This page starts with LoRA and AdamW, then shows what changes
for LoRA+, LoRA-Pro, LoRA-FA, AdaLoRA, Schedule-Free LoRA and DoRA.

## LoRA with AdamW

LoRA (low-rank adaptation) adds a trainable product `B @ A` to each selected frozen weight. `mxft.apply_lora` wraps the
attention projections, a PEFT plan marks the factors and the head trainable, and the `axft.lora_adamw` recipe compiles
AdamW with a warmup-cosine schedule and no weight decay. Its default `base_lr` is `2e-4`; the toy run below raises it:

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


def fit(plan, optim, steps=20):
    step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    losses = []
    for _ in range(steps):
        trainable, opt_state, loss = step(trainable, opt_state, images, labels)
        losses.append(float(loss))
    return trainable, opt_state, losses


lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.key(2))
plan = mxft.prepare_finetune(
    lora_model, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
)

recipe = axft.lora_adamw(total_steps=20, base_lr=3e-3)
optim = axft.compile_optimizer(plan, recipe=recipe)
trainable, opt_state, losses = fit(plan, optim)
assert losses[-1] < losses[0]

for row in optim.report.group_table():
    print(
        f"{row['label']:14s} lr={row['effective_lr']:.1e} wd={row['weight_decay']} params={row['params']}"
    )
merged = mxft.merge_peft(
    plan.combine(trainable)
)  # fold B @ A into the base weights for deployment
```

```text
head_decay     lr=3.0e-03 wd=0.0 params=128
head_no_decay  lr=3.0e-03 wd=0.0 params=4
lora_A_decay   lr=3.0e-03 wd=0.0 params=512
lora_B_decay   lr=3.0e-03 wd=0.0 params=1024
```

The variants below reuse `model`, `loss_fn`, `fit` and, where they can, `plan` and `recipe`. A pretrained backbone such
as `mxvm.dinov2_vits14_reg(pretrained=True)` goes through the same calls
([installing Meristax](../getting-started.md#installation), [tutorial](../tutorials/lora.md)).

## Switch to LoRA+

LoRA+ trains `B` at a higher learning rate than `A`. Pass the ratio to the recipe (or to `axft.adamw_from_plan`,
`adamw8_from_plan` or `schedule_free_adam_from_plan`); nothing else changes:

```python docs-test:requires=meristax,equinox
plus = axft.compile_optimizer(
    plan, recipe=axft.lora_adamw(total_steps=20, base_lr=3e-3, lora_b_lr_ratio=16.0)
)
print({row["label"]: row["effective_lr"] for row in plus.report.group_table()})
# {'head_decay': 0.003, 'head_no_decay': 0.003, 'lora_A_decay': 0.003, 'lora_B_decay': 0.048}
```

A group counts as `B` when its label starts with `lora_B`, or its tags include `lora.factor_B` or `lora_b`. Meristax
labels LoRA factors `lora_A_*` and `lora_B_*`, also under layer-wise decay (`lora_B_block_00_decay`), so the rule needs
no configuration, and the ratio multiplies whatever rate the plan already gave the group. `lora_b_lr_ratio` keeps the
`A` rate fixed. To fix another rate, or to give the factors their own weight decay, pass
`lora_plus=axft.LoRAPlusConfig(...)` to `compile_optimizer` instead:

```python docs-test:requires=meristax,equinox
anchored = axft.compile_optimizer(
    plan,
    recipe=recipe,
    lora_plus=axft.LoRAPlusConfig(ratio_B_over_A=16.0, anchor="geometric_mean"),
)
for row in anchored.report.group_table(verbose=True):
    print(
        f"{row['label']:14s} lr={row['effective_lr']:.2e} rules={row['matched_rules']}"
    )
```

```text
head_decay     lr=3.00e-03 rules=()
head_no_decay  lr=3.00e-03 rules=()
lora_A_decay   lr=7.50e-04 rules=('lora_plus',)
lora_B_decay   lr=1.20e-02 rules=('lora_plus',)
```

| `LoRAPlusConfig` field | Default | Meaning                                                                                             |
| ---------------------- | ------- | --------------------------------------------------------------------------------------------------- |
| `ratio_B_over_A`       | `16.0`  | Learning rate of `B` groups divided by that of `A` groups                                           |
| `anchor`               | `"A"`   | Rate left at the recipe's value: `"A"`, `"B"`, or `"geometric_mean"` (`A / sqrt(r)`, `B * sqrt(r)`) |
| `weight_decay_A`       | `0.0`   | Weight decay of `A` groups (label prefix `lora_A`, or tag `lora.factor_A` / `lora_a`)               |
| `weight_decay_B`       | `0.0`   | Weight decay of `B` groups                                                                          |

The config becomes one `GroupRule` named `lora_plus` per factor group, visible in `matched_rules` and recorded in
`optim.manifest()["method_config"]["lora_plus"]`. Those rules replace the recipe's `weight_decay` on the factor groups
with `weight_decay_A` and `weight_decay_B`; a decay set by your own [group rules](configuration.md) wins over them, and
groups the plan marks no-decay stay at zero. Use one policy: `lora_plus=` with a recipe that sets `lora_b_lr_ratio`
raises `ValueError`. [LoRA+ paper](https://arxiv.org/abs/2402.12354).

## Switch to LoRA-Pro or LoRA-FA

Both methods read the two factors of each adapter together. `adapter_method_from_plan` identifies the pairs in a
Meristax plan and returns the `method=` object.

```python docs-test:requires=meristax,equinox
from auxinax.integrations.meristax import adapter_method_from_plan

pro = axft.compile_optimizer(
    plan, recipe=recipe, method=adapter_method_from_plan(plan, "lora_pro")
)
_, _, pro_losses = fit(plan, pro)

fa_model = mxft.apply_lora_fa(
    model, mxft.LoRAFAConfig(rank=4, alpha=8.0), key=jr.key(2)
)
fa_plan = mxft.prepare_finetune(
    fa_model, trainable=mxft.TrainableSpec(mode="peft", method_name="lora_fa")
)
fa_method = adapter_method_from_plan(fa_plan, "lora_fa")
fa = axft.compile_optimizer(fa_plan, recipe=recipe, method=fa_method)
_, _, fa_losses = fit(fa_plan, fa)
assert pro_losses[-1] < pro_losses[0] and fa_losses[-1] < fa_losses[0]

print(fa_method.pairs[0], fa_method.gradient_input)
print(
    {
        name: b.report.estimated_state_bytes
        for name, b in {"lora": optim, "lora_pro": pro, "lora_fa": fa}.items()
    }
)
```

```text
AdapterPair(a='blocks.0.blocks.0.attn.qkv.frozen_A', b='blocks.0.blocks.0.attn.qkv.lora_fa_B', scale=2.0) corrected
{'lora': 13344, 'lora_pro': 66610, 'lora_fa': 9266}
```

- **LoRA-Pro** trains `A` and `B`. It runs Adam on the dense-equivalent gradient of each adapted weight and maps the
  result back to the factors through a rank-space Sylvester equation, so it keeps two dense FP32 moments per adapted
  weight, shaped output by input. A fresh optimizer uses the initialization formula for zero `B` and the coupled
  adjustment for an already trained `B`. The two factors may have different labels and learning rates. Both must stay on
  LoRA-Pro and share a freeze horizon.
- **LoRA-FA** freezes `A` and trains only `B`. Use `mxft.apply_lora_fa` and keep `B` on LoRA-FA. With
  `gradient_input="raw"` the optimizer corrects the gradient using the Gram matrix of `A` and the forward scale.
  Meristax's default custom gradient applies that correction in the model and reports `"corrected"` to avoid applying it
  twice.

The two sit at opposite ends of the memory range. For one rank-8 adapter on a 512 by 768 weight, the CPU benchmark in
[research profiles](../research/profiles.md) measured 49,422 bytes for LoRA-FA, 122,910 bytes for LoRA with AdamW and
3,186,702 bytes for LoRA-Pro (optimizer state, finite guard and FP32 masters of the BF16 factors). The two dense
LoRA-Pro moments account for 3,145,728 bytes.

The [LoRA-Pro paper](https://arxiv.org/abs/2407.18242) and
[authors' update](https://github.com/mrflogs/LoRA-Pro/blob/fe2602725b21f6b1c689462d73553f3e50b3d565/DeepSpeed-0.15.1/deepspeed/runtime/zero/stage_1_and_2.py#L1828-L1895)
describe the coupled adjustment. The [LoRA-FA paper](https://arxiv.org/abs/2308.03303) and
[PEFT implementation](https://github.com/huggingface/peft/blob/173dca9bd48a9252f56030a3e0e8763608b93b86/src/peft/optimizers/lorafa.py#L159-L222)
describe the frozen-factor update. For both methods, Auxinax uses the
[JAX](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.pinv.html) FP32 pseudoinverse convention for
rank-by-rank Gram matrices, as does Meristax for LoRA-FA. The relative cutoff is `10 * rank * eps32`.
[PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.linalg.pinv.html) defaults to `rank * eps32`. Near
singularity, the JAX cutoff can discard a direction that PyTorch retains.

| Object                                            | Fields (defaults)                                                                                                                                              |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `axft.AdapterPair(a, b, scale)`                   | Logical IDs of `A` (rank by input) and `B` (output by rank), and the multiplier of `B @ A` in the forward pass (finite, nonzero). A factor belongs to one pair |
| `axft.LoRAProConfig(pairs, ridge)`                | `pairs`: tuple of `AdapterPair`; `ridge=1e-8`: added to the factor Gram matrices before inversion                                                              |
| `axft.LoRAFAConfig(pairs, gradient_input, ridge)` | `gradient_input="raw"` or `"corrected"`; `ridge=1e-8`. Here `a` names the frozen factor                                                                        |

For a plan that does not come from Meristax, build the pairs by hand from the plan's logical IDs
([fine-tuning plans](../concepts/plans.md)). Both methods require FP32 moments and an optimizer-step schedule.
Compilation rejects Magma, Nesterov and nonzero `eps_root`. Without a recipe
(`compile_optimizer(plan, method=..., total_steps=N)`) the schedule is constant, global clipping is off, weight decay is
zero, and the learning rate is `5e-4` for LoRA-Pro and `1e-3` for LoRA-FA.

### Use AdamW for a head or learned quantizers

By default, an unpaired leaf such as a head shares the adapter update count and uses the PEFT Adam convention. It adds
epsilon to the uncorrected root of the second moment and applies weight decay after the adaptive step. Select
`optimizer="adamw"` for standard AdamW with its own bias correction, epsilon on the corrected root and decay on the
original parameter.

```python docs-test:requires=meristax,equinox
mixed = axft.compile_optimizer(
    plan,
    recipe=recipe,
    method=adapter_method_from_plan(plan, "lora_pro"),
    group_rules=(*recipe.group_rules, axft.GroupRule(role="head", optimizer="adamw")),
)
rows = mixed.report.group_table()
assert {row["optimizer"] for row in rows if row["role"] == "head"} == {"adamw"}
```

Trainable `quant.scale` and `quant.zero_point` groups default to AdamW with FP32 moments and zero decay. Prepare
quantized weights before attaching adapters. For learned quantizers, wrap the result of `lignax.prepare`. For fixed
integer codes, wrap the result of `lignax.convert`, then call `meristax.quantize.prepare_fixed_codes`. In either case,
set `train_quant_scales=True` in the PEFT `TrainableSpec`. Use the
[QAT group rules](optimizers.md#qat-cautious-adamw-and-e2e-qp-recipes) to tune their rates or freeze them independently.

When [changing stages](state-and-checkpoints.md#changing-training-stages), `counter_policy="continue_global_step"` keeps
compatible adapter moments and counts. A new quantizer group starts with zero moments and its first Adam bias
correction. Its learning-rate schedule and any new freeze horizon start at the continued step. If active source clocks
disagree and no unique step can be inferred, the affected new clocks restart at zero. Inspect `report.mismatch_reasons`
from `reconfigure_optimizer` or `report.warnings` from `transfer_optimizer_state`.

## AdaLoRA

AdaLoRA starts every adapter at a maximum rank and prunes ranks during training under a shrinking global budget.
Meristax provides the adapter (`mxft.apply_adalora`, an SVD-like triplet `P`, `singular`, `Q` of fixed shape) and
applies rank masks; Auxinax provides the controller (`axft.AdaLoRAController`, built with
`axft.make_adalora_controller`) that scores ranks and decides the masks. Shapes never change, so the compiled step and
the optimizer state stay valid. The optimizer is ordinary AdamW:

```python docs-test:requires=meristax,equinox
total_steps = 12
ada_model = mxft.apply_adalora(
    model, mxft.AdaLoRAConfig(rank=4, alpha=8.0), key=jr.key(2)
)
ada_plan = mxft.prepare_finetune(
    ada_model, trainable=mxft.TrainableSpec(mode="peft", method_name="adalora")
)
ada_optim = axft.adamw_from_plan(
    ada_plan, total_steps=total_steps, base_lr=1e-2, weight_decay=0.0
)

controller = axft.make_adalora_controller(
    mxft.lora_rank_groups(
        ada_model
    ),  # {"blocks.0.blocks.0.attn.qkv": 4, ...}: adapter path -> maximum rank
    total_steps=total_steps,
    config=axft.AdaLoRAControllerConfig(
        target_budget=8, t_init=2, t_final=4, allocation_interval=2
    ),
)


def triplets(tree):
    return {
        mxft.path_to_str(path): axft.AdaLoRATriplet(module.P, module.singular, module.Q)
        for path, module in mxft.iter_adalora_modules(tree)
    }


def adalora_loss(trainable, images, labels):
    adapted = ada_plan.combine(trainable)
    penalty = mxft.adalora_orthogonality_loss(adapted)
    return (
        loss_fn(adapted, images, labels)
        + controller.config.orthogonal_reg_weight * penalty
    )


@eqx.filter_jit
def adalora_step(trainable, opt_state, rank_state, images, labels):
    grads = eqx.filter_grad(adalora_loss)(trainable, images, labels)
    updates, opt_state, status = ada_optim.update_with_status(
        grads, opt_state, trainable
    )
    trainable = ax.apply_updates(trainable, updates, stochastic=False)
    rank_state = controller.update(
        rank_state, triplets(trainable), triplets(grads), applied=status.update_applied
    )
    return trainable, opt_state, rank_state


ada_trainable, ada_opt_state = ada_plan.trainable, ada_optim.init(ada_plan.trainable)
rank_state = controller.init(triplets(ada_trainable))
for _ in range(total_steps):
    ada_trainable, ada_opt_state, rank_state = adalora_step(
        ada_trainable, ada_opt_state, rank_state, images, labels
    )
    if (
        rank_state.mask_due
    ):  # host-side: zero the pruned singular values, keep every shape
        masked = mxft.apply_lora_rank_pattern(
            ada_plan.combine(ada_trainable), controller.rank_pattern(rank_state)
        )
        ada_trainable = eqx.filter(masked, ada_plan.trainable_mask)

pattern = controller.rank_pattern(
    rank_state
)  # adapter path -> boolean mask over its ranks
final_model = mxft.apply_lora_rank_pattern(
    ada_plan.combine(ada_trainable), pattern, final=True
)
print(
    controller.rank_report(rank_state)[0]
)  # {'group': 'blocks.0.blocks.0.attn.proj', 'rank': ..., 'max_rank': 4}
assert sum(row["rank"] for row in controller.rank_report(rank_state)) <= 8
```

- `controller.init(factors)` returns an `AdaLoRAFactorState` with one sensitivity and one uncertainty average per weight
  of every triplet. `controller.update(state, factors, grads, applied=...)` takes the post-update factors and the
  gradients that produced the update; pass `applied` from `update_with_status` so that skipped or rejected updates do
  not count ([training steps](training-steps.md)).
- `final=True` installs a persistent mask at the end. `controller.rank_report(state)` lists the active rank per adapter
  and `controller.report()` the schedule and config. To resume, store `rank_state` in the checkpoint
  ([state and checkpoints](state-and-checkpoints.md)).
- The orthogonality penalty is yours to add, and Meristax computes it: `mxft.adalora_orthogonality_loss(model)` sums the
  squared Frobenius norms of `P.T @ P - I` and `Q @ Q.T - I` over the adapters, as in the paper's equation. The authors'
  code averages the unsquared norms instead, so its coefficients do not transfer. The config's `orthogonal_reg_weight`
  is recorded, never applied.

| `AdaLoRAControllerConfig` field        | Default        | Meaning                                                                                     |
| -------------------------------------- | -------------- | ------------------------------------------------------------------------------------------- |
| `initial_budget`                       | `None`         | Total active ranks at the start; `None` means every rank                                    |
| `target_budget`                        | `8`            | Total active ranks at the end, summed over all adapters                                     |
| `t_init`                               | `0`            | Applied updates before the budget starts its cubic decay                                    |
| `t_final`                              | `0`            | Applied updates at the end with the budget held at `target_budget`                          |
| `allocation_interval`                  | `1`            | Applied updates between two mask allocations                                                |
| `min_rank`                             | `0`            | Ranks every adapter keeps, whatever its scores                                              |
| `beta_sensitivity`, `beta_uncertainty` | `0.85`, `0.85` | Decay of the two importance averages                                                        |
| `orthogonal_reg_weight`                | `0.5`          | Coefficient reported for the orthogonality penalty                                          |
| `score_eps`                            | `1e-8`         | Added to the uncertainty before it multiplies the sensitivity (score-array controller only) |
| `final_support_frozen`                 | `True`         | Allocate once on entering the final window, then keep that mask                             |
| `tie_break`                            | `"logical_id"` | Recorded in reports; the only value                                                         |

The clock counts applied updates. Importance stops changing at `total_steps - t_final`. After `t_init`, a mask is due
whenever the count is a multiple of `allocation_interval`, and on every update past that boundary; with five updates,
interval ten and `t_final=0`, training ends before any mask is due, so set a final window or align the last update with
the interval. Ties at the cutoff can leave fewer active ranks than the budget. Initializing from factors requires
`initial_budget=None` (or the full rank), `min_rank=0`, `final_support_frozen=True` and
`t_init + t_final < total_steps`.

For a custom importance rule, call `controller.init()` without factors. The state is then a compact `AdaLoRAState`, and
`controller.update(state, scores, applied=...)` takes a `(group_count, max_rank)` array of your own scores in
`controller.group_names` order. `axft.adalora_triplet_importance(P, singular, Q, grad_P, grad_singular, grad_Q)`
computes the paper's per-rank score for one adapter, and
`axft.allocate_rank_mask(scores, max_ranks=..., budget=..., min_rank=1)` is the allocation rule on its own.
[AdaLoRA paper](https://arxiv.org/abs/2303.10512);
[`examples/finetuning/meristax_adalora.py`](../../examples/finetuning/meristax_adalora.py) is a standalone script.

## Schedule-Free LoRA

Schedule-Free Adam trains one sequence of parameters and evaluates an average of it. `schedule_free_adam_from_plan`
requires `total_steps`, defaults to a warmup-stable-decay schedule and zero weight decay, and accepts the LoRA+ ratio.
Train on the optimizer's working point and evaluate the averaged one:

```python docs-test:requires=meristax,equinox
sf = axft.schedule_free_adam_from_plan(
    plan, total_steps=20, base_lr=3e-3, lora_b_lr_ratio=16.0
)
sf_trainable, sf_state, _ = fit(plan, sf)

eval_model = plan.combine(
    sf.eval_params(sf_trainable, sf_state)
)  # default view: "schedule_free"
assert (
    sf.eval_views == ("optimizer", "schedule_free")
    and float(loss_fn(eval_model, images, labels)) < losses[0]
)
```

Validate, export and merge the `eval_params` result; keep `sf_trainable` and `sf_state` to continue training.
[Evaluation views](averaging.md) explains views and [schedules](schedules.md) the method.
[Schedule-Free paper](https://arxiv.org/abs/2405.15682).

## DoRA

DoRA splits each adapted weight into a direction, updated by LoRA factors, and a trainable per-row magnitude. All of
that lives in the Meristax wrapper, so on the Auxinax side DoRA is AdamW with one more group:

```python docs-test:requires=meristax,equinox
dora_model = mxft.apply_dora(model, mxft.DoRAConfig(rank=4, alpha=8.0), key=jr.key(2))
dora_plan = mxft.prepare_finetune(
    dora_model, trainable=mxft.TrainableSpec(mode="peft", method_name="dora")
)
dora = axft.compile_optimizer(dora_plan, recipe=recipe)
dora_trainable, _, dora_losses = fit(dora_plan, dora)
assert dora_losses[-1] < dora_losses[0]
print([row["label"] for row in dora.report.group_table()])
# ['dora_magnitude_no_decay', 'head_decay', 'head_no_decay', 'lora_A_decay', 'lora_B_decay']
```

The magnitude group is never decayed. The factors keep the labels `lora_A_*` and `lora_B_*`, so `lora_b_lr_ratio` and
`LoRAPlusConfig` apply unchanged. `DoRAConfig(norm_gradient="full")`, the default, differentiates through the row norm;
`"detached"` reproduces the authors' `dora_simple` switch. With nonzero training dropout Meristax applies dropout to the
low-rank projection only, which differs from the NVlabs layer. The replay against the reference, at zero dropout, is
described in [research profiles](../research/profiles.md). [DoRA paper](https://arxiv.org/abs/2402.09353).

## Which one

| Method             | What changes from LoRA + AdamW                                           | Extra optimizer state                              | Try it when                                                                  |
| ------------------ | ------------------------------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------------------------- |
| LoRA + AdamW       | Baseline: `mxft.apply_lora`, `axft.lora_adamw`                           | Two moments per factor                             | Always first                                                                 |
| LoRA+              | `lora_b_lr_ratio=` or `lora_plus=`                                       | None                                               | `A` and `B` should train at different rates                                  |
| LoRA-FA            | `mxft.apply_lora_fa`, `method=adapter_method_from_plan(plan, "lora_fa")` | Less: `A` has no moments                           | Optimizer state must be smaller than LoRA's                                  |
| LoRA-Pro           | `method=adapter_method_from_plan(plan, "lora_pro")`                      | Two dense output-by-input FP32 moments per adapter | Full-size moments fit and you want Adam statistics on the full weight update |
| AdaLoRA            | `mxft.apply_adalora`, a controller, a host-side mask                     | Two controller averages per factor element         | A fixed total rank should be distributed across layers during training       |
| Schedule-Free LoRA | `axft.schedule_free_adam_from_plan`; evaluate `eval_params`              | The Schedule-Free iterate                          | You want Schedule-Free's averaged evaluation point for the adapter           |
| DoRA               | `mxft.apply_dora`                                                        | Moments of the magnitude vectors                   | You want a trainable per-row magnitude beside the low-rank direction         |

## Related pages

- [Choosing an optimizer](optimizers.md): recipes, builders and the other `method=` configs.
- [Memory and diagnostics](memory.md): estimate and measure the state of each variant on your plan.
- [Research profiles](../research/profiles.md): equations, pinned upstream code and reference traces.
- [Fine-tuning plans](../concepts/plans.md): logical IDs and `auxinax.integrations.meristax`.
