# Training with Auxinax

`auxinax.training` turns a description of *what* to train into an optimizer and a training step. You describe the model
side once as a plan: which parameters train, how they are grouped, which groups decay. Auxinax compiles that plan into a
grouped Optax optimizer with a schedule, gradient clipping, a report you can read before training, and checkpoints that
refuse to resume against the wrong model.

It is built to work with [Meristax](https://github.com/RhizomeResearch/meristax), which produces the plans. The two
libraries split the work and never import each other:

|          | Meristax (`meristax.training`, `mxt`)                                 | Auxinax (`auxinax.training`, `axt`)                                     |
| -------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Decides  | What trains: heads, blocks, LoRA and other PEFT wrappers, LLRD depths | How it trains: optimizer, learning rates, schedule, clipping, precision |
| Produces | A `TrainingPlan`: trainable and frozen trees, labels, group specs     | An `OptimizerBundle` and a jittable step function                       |
| Saves    | Model weights and deltas                                              | Optimizer state, tied to a plan fingerprint                             |

Any object with the same fields works as a plan, so your own Equinox code can use Auxinax without Meristax
([plans](plans.md)). [Getting started](../getting-started.md#installation) covers installation.

## Start from scratch or adapt a checkpoint

For a new model, initialize the parameters, select `TrainableSpec(mode="full")` and choose a schedule for the number of
updates you intend to commit. The [training example](../../examples/training/meristax_from_scratch.py) fits a randomly
initialized regressor, checks its update count, and evaluates on held-out examples.

For transfer learning, load a backbone and replace the head or insert adapters **before** preparing the plan. A
[linear probe](../../examples/training/meristax_linear_probe.py) trains the head. The
[LoRA tutorial](../tutorials/lora.md) trains adapter factors and demonstrates checkpoint recovery. When a stage changes
which leaves train, rebuild the plan and use [state migration](../how-to/state-and-checkpoints.md).

## The three objects

A training run has a plan, an optimizer bundle compiled from it, and a step built from both:

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.training as axt
import meristax.training as mxt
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


# 1. The plan (Meristax): train everything, with layer-wise learning-rate decay.
plan = mxt.prepare_training(
    model,
    trainable=mxt.TrainableSpec(mode="full"),
    labels=mxt.LLRDConfig(decay=0.75),
)

# 2. The optimizer bundle (Auxinax): one AdamW group per plan label.
optim = axt.compile_optimizer(
    plan,
    recipe=axt.OptimizerRecipe(
        optimizer=axt.OptimizerConfig(base_lr=3e-3),
        schedule=axt.ScheduleConfig(total_steps=20),
    ),
)
print(optim.report)

# 3. The step: loss_fn receives plan.combine(trainable), the full model.
step = eqx.filter_jit(axt.make_plan_update_step(plan, loss_fn, optim))

trainable, opt_state = plan.trainable, optim.init(plan.trainable)
for _ in range(20):
    trainable, opt_state, loss = step(trainable, opt_state, images, labels)
trained = plan.combine(trainable)
```

The report shows every group with the learning rate and weight decay it will actually get, so a wrong multiplier or a
decayed bias is visible before the first step:

```text
groups:
  block_00_decay: opt=adamw lr=0.00225 wd=0.05 params=12288
  block_00_no_decay: opt=adamw lr=0.00225 wd=0 params=416
  block_01_decay: opt=adamw lr=0.003 wd=0.05 params=12288
  ...
  head_decay: opt=adamw lr=0.003 wd=0.05 params=128
```

`plan.trainable` holds only the arrays being optimized; frozen leaves are `None`, so they get no optimizer state. The
model in these guides is tiny and randomly initialized so every example runs offline on CPU. A pretrained backbone such
as `mxvm.dinov2_vits14_reg(pretrained=True)` goes through the same three steps.

## Standard workflows

Each common fine-tuning method is a Meristax plan plus an Auxinax recipe. A recipe is a set of defaults (AdamW, warmup
then cosine decay, gradient clipping at 1.0, a learning rate suited to the method) that you can override field by field:

| Workflow                         | Plan (Meristax)                                                              | Recipe (Auxinax)                                        |
| -------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------- |
| Linear probe                     | `TrainableSpec(mode="head")`                                                 | `axt.linear_probe_adamw(total_steps=...)`               |
| Full fine-tuning with LLRD       | `TrainableSpec(mode="full")`, `labels=LLRDConfig(decay=0.75)`                | `axt.full_ft_adamw(total_steps=...)`                    |
| Last blocks only                 | `mxt.partial_ft_last_k_blocks(model, k=...)`                                 | `axt.partial_ft_adamw(total_steps=...)`                 |
| LoRA                             | `mxt.apply_lora(...)`, then `TrainableSpec(mode="peft", method_name="lora")` | `axt.lora_adamw(total_steps=...)`                       |
| Bias-only (BitFit)               | `mxt.bitfit_trainable_spec()`                                                | `axt.bitfit_adamw(total_steps=...)`                     |
| Separate head and backbone rates | any plan with a head                                                         | `axt.head_backbone_adamw(backbone_lr=..., head_lr=...)` |

The loop does not change between them:

```python docs-test:requires=meristax,equinox
def train(plan, optim, steps=20):
    step = eqx.filter_jit(axt.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    losses = []
    for _ in range(steps):
        trainable, opt_state, loss = step(trainable, opt_state, images, labels)
        losses.append(float(loss))
    return trainable, opt_state, losses


lora_model = mxt.apply_lora(model, mxt.LoRAConfig(rank=4, alpha=8.0), key=jr.key(2))
workflows = {
    "linear probe": (
        mxt.prepare_training(model, trainable=mxt.TrainableSpec(mode="head")),
        axt.linear_probe_adamw(total_steps=20, base_lr=1e-2),
    ),
    "full + LLRD": (plan, axt.full_ft_adamw(total_steps=20, base_lr=3e-3)),
    "last block": (
        mxt.partial_ft_last_k_blocks(model, k=1),
        axt.partial_ft_adamw(total_steps=20, base_lr=3e-3),
    ),
    "LoRA": (
        mxt.prepare_training(
            lora_model, trainable=mxt.TrainableSpec(mode="peft", method_name="lora")
        ),
        axt.lora_adamw(total_steps=20, base_lr=1e-2),
    ),
    "BitFit": (
        mxt.prepare_training(model, trainable=mxt.bitfit_trainable_spec()),
        axt.bitfit_adamw(total_steps=20, base_lr=1e-2),
    ),
}
for name, (workflow_plan, recipe) in workflows.items():
    workflow_optim = axt.compile_optimizer(workflow_plan, recipe=recipe)
    _, _, losses = train(workflow_plan, workflow_optim)
    print(
        f"{name:14s} trains {workflow_optim.report.trainable_params:6d} params, loss {losses[0]:.3f} -> {losses[-1]:.3f}"
    )
    assert losses[-1] < losses[0]
```

[Choosing and switching optimizers](../how-to/optimizers.md) lists every recipe with its defaults. The single-optimizer
builders (`axt.adamw_from_plan(plan, total_steps=..., base_lr=...)` and friends) take the same options as keyword
arguments if you prefer not to use a recipe.

## Switching to a research method

The optimizer family is one argument, `method=`, holding a typed config. The recipe's learning rate, schedule, clipping
and per-group rates carry over, so the comparison against AdamW changes only the update rule:

```python docs-test:requires=meristax,equinox
recipe = axt.full_ft_adamw(total_steps=20, base_lr=3e-3)
methods = {
    "AdamW": None,
    "Muon": axt.MuonConfig(),
    "NorMuon": axt.NorMuonConfig(),
    "SOAP": axt.SOAPConfig(),
    "PSGD Kron": axt.KronConfig(),
    "Dion": axt.DionConfig(),
    "Schedule-Free": axt.ScheduleFreeConfig(),
}
for name, method in methods.items():
    candidate = axt.compile_optimizer(plan, recipe=recipe, method=method)
    _, _, losses = train(plan, candidate)
    print(f"{name:14s} loss {losses[0]:.3f} -> {losses[-1]:.3f}")
```

Adapter-specific methods work the same way on a LoRA plan: LoRA+ is `lora_plus=axt.LoRAPlusConfig(...)`, and LoRA-Pro
and LoRA-FA are `method=` configs bound to the plan's adapters ([adapter fine-tuning](../how-to/adapters.md)).

Three things to know before comparing methods:

- These are research optimizers. [Research profiles](../research/profiles.md) records, per method, the reference
  implementation it was checked against and where it deviates; the [stability policy](../reference/stability.md) says
  what that maturity label does and does not promise. Tune the learning rate per method.
- A recipe's betas, epsilon and schedule apply to whichever method you select. Schedule-Free AdamW is the exception: it
  keeps the recipe's warmup, then holds the peak learning rate, and runs without AdamW's `b1`
  ([why](../how-to/optimizers.md#defaults-without-a-recipe)).
- Without a recipe, `compile_optimizer(plan, method=..., total_steps=...)` uses the method's own defaults: a constant
  schedule, no gradient clipping and a family-specific learning rate. Pass a recipe, or `schedule=` and
  `gradient_policy=`, to keep the comparison controlled.

## What the bundle gives you

`compile_optimizer` and every `*_from_plan` builder return an `axt.OptimizerBundle`:

| Member                                              | Use                                                                                           |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `optim.init(trainable)`                             | Create optimizer state for the trainable tree                                                 |
| `optim.update(grads, opt_state, trainable)`         | The Optax update, for a hand-written loop                                                     |
| `optim.update_with_status(...)`                     | The same, plus an `UpdateStatus` saying whether the update was applied, skipped or rejected   |
| `optim.apply_updates(trainable, updates, ...)`      | Apply parameter updates honoring `precision_config` rounding and `project_params_fn`          |
| `optim.eval_params(trainable, opt_state, view=...)` | Parameters to evaluate: the trained ones, or an EMA, SWA or Schedule-Free average             |
| `optim.report`                                      | Groups, effective rates, state-size estimate, warnings; `report.group_table()` for rows       |
| `optim.manifest()`                                  | A JSON-ready record of the resolved optimizer, schedule, clipping and precision, for run logs |
| `optim.tx`                                          | The underlying Optax transformation                                                           |

## Guides

Start with the [tutorial](../tutorials/lora.md): a LoRA fine-tune from plan to resumed checkpoint, then the same run on
other methods.

| Topic                         | Guide                                                                                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Plans                         | [Plans and the plan contract](plans.md): what Auxinax reads, validation, writing a plan without Meristax                                         |
| Optimizers                    | [Choosing and switching optimizers](../how-to/optimizers.md): builders, recipes, every `method=` config                                          |
| Adapters                      | [Adapter fine-tuning](../how-to/adapters.md): LoRA+, LoRA-FA, LoRA-Pro, AdaLoRA, DoRA                                                            |
| Rates, schedules, clipping    | [Groups, schedules and gradient policy](../how-to/configuration.md): group rules, quantization routing, freeze horizons, schedules, accumulation |
| The training step             | [Training steps](../how-to/training-steps.md): step factories, feasibility projection, quantization RNG, per-leaf model-state aggregation        |
| Generalization                | [SAM and ASAM](../how-to/sam.md), [EMA, SWA and evaluation views](../how-to/averaging.md)                                                        |
| BF16 and FP16                 | [Precision policies](../how-to/precision.md): master parameters, loss scaling, stochastic rounding                                               |
| Saving and resuming           | [Optimizer state and checkpoints](../how-to/state-and-checkpoints.md): checkpoints, stage transitions such as LP-FT                              |
| Memory                        | [Memory and diagnostics](../how-to/memory.md): estimates before training, 8-bit state, host offload                                              |
| Segmentation and query models | [Query models and stateful updates](../how-to/query-models.md)                                                                                   |
| Evidence                      | [Research profiles](../research/profiles.md): equations, pinned upstream code and known deviations per method                                    |
| Upgrading                     | [Compatibility and migration](../reference/compatibility.md): moving to the current APIs, loading weights from 2.x                               |

Runnable scripts for these workflows are in [`examples/training/`](../../examples/README.md). Meristax documents the
model side of each method (selectors, PEFT wrappers, heads, deltas) in its own training guides.
