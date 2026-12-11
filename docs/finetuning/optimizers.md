# Choosing and Switching Optimizers

This page covers how a plan becomes an optimizer: the recipes for standard fine-tuning, the `method=` argument that
swaps the update rule, and what each method needs or forbids. Read it when you want to pick defaults for a run or
compare a research optimizer against AdamW on the same plan.

The examples share this setup, the tiny model from the [overview](index.md):

```python docs-test:requires=meristax,equinox
import dataclasses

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


def train(plan, optim, steps=10):
    step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    losses = []
    for _ in range(steps):
        trainable, opt_state, loss = step(trainable, opt_state, images, labels)
        losses.append(float(loss))
    return losses


plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)
```

## Start from a recipe

A recipe (`axft.FineTuneOptimizerRecipe`) bundles an optimizer config, a schedule, a gradient policy and group rules.
Every built-in recipe uses AdamW with linear warmup then cosine decay and clips gradients at a global norm of 1.0; they
differ in learning rate and weight decay:

| Recipe                                                               | `base_lr`     | `weight_decay`       | Use for                                     |
| -------------------------------------------------------------------- | ------------- | -------------------- | ------------------------------------------- |
| `linear_probe_adamw(total_steps=...)`                                | `1e-3`        | `0.0`                | Head-only training                          |
| `full_ft_adamw(total_steps=...)`                                     | `5e-4`        | `0.05`               | Full fine-tuning, usually with an LLRD plan |
| `partial_ft_adamw(total_steps=...)`                                  | `2e-4`        | `0.05`               | Last blocks or other partial plans          |
| `lora_adamw(total_steps=..., lora_b_lr_ratio=None)`                  | `2e-4`        | `0.0`                | LoRA, or LoRA+ with a ratio                 |
| `adapters_adamw(total_steps=...)`                                    | `1e-3`        | `0.01`               | Bottleneck adapters                         |
| `prompts_adamw(total_steps=...)`                                     | `1e-3`        | `0.0`                | Prompt and prefix tuning                    |
| `bitfit_adamw(total_steps=...)`                                      | `1e-3`        | `0.0`                | Bias-only training                          |
| `head_backbone_adamw(backbone_lr=..., head_lr=..., total_steps=...)` | `backbone_lr` | `0.05` (head `0.01`) | Different rates for head and backbone       |

Each takes `base_lr=` and `weight_decay=` to change those two. `compile_optimizer` accepts the recipe and any field you
want to replace; an explicit argument always wins over the recipe's:

```python docs-test:requires=meristax,equinox
recipe = axft.full_ft_adamw(total_steps=10, base_lr=3e-3)

optim = axft.compile_optimizer(plan, recipe=recipe)
print(
    optim.optimizer_config.name,
    optim.schedule_config.kind,
    optim.gradient_policy.clip_global_norm,
)

no_clip = axft.compile_optimizer(
    plan,
    recipe=recipe,
    gradient_policy=axft.GradientPolicy(clip_global_norm=None),
    optimizer=dataclasses.replace(recipe.optimizer, b2=0.95),
)
```

The fields are `optimizer`, `schedule`, `gradient_policy`, `accumulation`, `precision`, `ema`, `swa`, `group_rules`,
`method`, `lora_plus` and `sharding`. [Groups, schedules and gradient policy](configuration.md) documents the schedule,
clipping, accumulation and group-rule objects.

## Or call a builder

The `*_from_plan` builders are the same compiler with the options spelled out as keyword arguments. They suit scripts
that set a handful of values and never reuse them:

```python docs-test:requires=meristax,equinox
optim = axft.adamw_from_plan(
    plan,
    total_steps=10,
    base_lr=3e-3,
    schedule="warmup_cosine",
    weight_decay=0.05,
    clip_global_norm=1.0,
)
print(f"AdamW builder: loss {train(plan, optim)[-1]:.3f}")
```

Shared arguments:

| Argument                       | Default           | Meaning                                                                              |
| ------------------------------ | ----------------- | ------------------------------------------------------------------------------------ |
| `total_steps`                  | `None`            | Schedule length in updates; required by every schedule except `"constant"`           |
| `base_lr`                      | `5e-4`            | Peak learning rate before group multipliers                                          |
| `schedule`                     | `"warmup_cosine"` | A kind name or an `axft.ScheduleConfig`                                              |
| `weight_decay`                 | `0.05`            | Decoupled decay for groups the plan decays; no-decay groups always get 0             |
| `clip_global_norm`             | `1.0`             | Global-norm clipping; `None` disables it                                             |
| `accumulation_steps`           | `1`               | Microbatches per applied update                                                      |
| `accumulation`                 | `None`            | A full `axft.AccumulationConfig`; `accumulation_steps` is shorthand for its `steps`  |
| `moment_dtype`                 | `None` (float32)  | Storage dtype of the moments                                                         |
| `group_rules`                  | `()`              | `axft.GroupRule` overrides                                                           |
| `ema`, `swa`                   | `None`            | Averaged evaluation views ([averaging](averaging.md))                                |
| `gradient_policy`, `precision` | `None`            | Nonfinite handling and collective axes; BF16/FP16 policy ([precision](precision.md)) |
| `axis_name`                    | `None`            | Mesh axis for partitioned parameters ([multi-device training](../distributed.md))    |

| Builder                        | Equivalent `method=` | Extra arguments                                                                    |
| ------------------------------ | -------------------- | ---------------------------------------------------------------------------------- |
| `adamw_from_plan`              | none                 | `b1`, `b2`, `eps=1e-6`, `lora_b_lr_ratio`, `sharding`, any `OptimizerConfig` field |
| `adamw8_from_plan`             | none (8-bit state)   | `state_quantization` ([memory](memory.md))                                         |
| `schedule_free_adam_from_plan` | `ScheduleFreeConfig` | requires `total_steps`; `schedule="wsd"`, `weight_decay=0.0`, the `sf_*` options   |
| `muon_adam_from_plan`          | `MuonConfig`         | `muon=axft.MuonConfig(...)`, `adam_b1`, `adam_b2`, `adam_eps`                      |
| `hybrid_aurora_adam_from_plan` | `AuroraConfig`       | `b1`, `polar_ns_iters`                                                             |
| `hybrid_prism_adam_from_plan`  | `PrismConfig`        | `b1`, `ns_iters`                                                                   |
| `hybrid_kron_adam_from_plan`   | `KronConfig`         | `b1`, `preconditioner_update_probability`, `preconditioner_dtype`                  |
| `galore_adamw_from_plan`       | `GaLoreConfig`       | `galore=axft.GaLoreConfig(rank=...)` (required)                                    |
| `apollo_adamw_from_plan`       | `APOLLOConfig`       | `apollo=axft.APOLLOConfig(...)`                                                    |

`axft.optimizer_from_plan` is an alias of `compile_optimizer`.

AdamW on a plan defaults to `eps=1e-6`. Optax and PyTorch default to `1e-8`; pass `eps=1e-8` when you are reproducing a
run from either.

## Switch method with `method=`

Pass a typed config as `method=` to change the update rule. With a recipe, everything else stays as the recipe set it:
learning rate, schedule, clipping, accumulation, and the per-group multipliers from the plan.

```python docs-test:requires=meristax,equinox
methods = {
    "Muon": axft.MuonConfig(),
    "NorMuon": axft.NorMuonConfig(),
    "Aurora": axft.AuroraConfig(),
    "PRISM": axft.PrismConfig(),
    "PSGD Kron": axft.KronConfig(),
    "SOAP": axft.SOAPConfig(),
    "Shampoo": axft.ShampooConfig(),
    "Dion": axft.DionConfig(),
    "Dion2": axft.Dion2Config(),
    "Dion3": axft.Dion3Config(),
    "Adafactor": axft.AdafactorConfig(),
    "GaLore": axft.GaLoreConfig(rank=4, min_matrix_size=64),
    "APOLLO": axft.APOLLOConfig(rank=4),
    "Schedule-Free": axft.ScheduleFreeConfig(),
}
compiled = {
    name: axft.compile_optimizer(plan, recipe=recipe, method=method)
    for name, method in methods.items()
}
print({name: candidate.optimizer_config.name for name, candidate in compiled.items()})

baseline = train(plan, axft.compile_optimizer(plan, recipe=recipe))
print(f"{'AdamW':14s} loss {baseline[0]:.3f} -> {baseline[-1]:.3f}")
for name in ("Muon", "NorMuon", "SOAP", "Schedule-Free"):
    losses = train(plan, compiled[name])
    print(f"{name:14s} loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < losses[0]
```

What each config selects:

| `method=`            | Update rule                                                                      | Leaves it manages                  | Core guide                                                   |
| -------------------- | -------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------ |
| `MuonConfig`         | Momentum orthogonalized with Newton-Schulz iterations                            | Matrices; AdamW for the rest       | [Muon family](../optimizers/muon.md)                         |
| `NorMuonConfig`      | Muon followed by per-neuron second-moment normalization                          | Matrices; AdamW for the rest       | [Muon family](../optimizers/muon.md)                         |
| `AuroraConfig`       | Leverage-balanced polar updates for rectangular matrices                         | Matrices; Adam for the rest        | [Spectral optimizers](../optimizers/spectral.md)             |
| `PrismConfig`        | Anisotropic spectral shaping                                                     | Matrices; Adam for the rest        | [Spectral optimizers](../optimizers/spectral.md)             |
| `KronConfig`         | PSGD with Kronecker-factored preconditioners                                     | Every trainable leaf               | [Preconditioned optimizers](../optimizers/preconditioned.md) |
| `SOAPConfig`         | Adam in the eigenbasis of Shampoo statistics                                     | Every trainable leaf               | [Preconditioned optimizers](../optimizers/preconditioned.md) |
| `ShampooConfig`      | Blocked tensor Shampoo (`profile="scalable"` or `"paper"`)                       | Every trainable leaf               | [Preconditioned optimizers](../optimizers/preconditioned.md) |
| `DionConfig`         | Low-rank orthonormal updates by power iteration with error feedback              | Matrices; AdamW for the rest       | [Low-rank optimizers](../optimizers/low_rank.md)             |
| `Dion2Config`        | Orthogonalizes the fraction of rows or columns with the largest L1 norm          | Matrices; AdamW for the rest       | [Low-rank optimizers](../optimizers/low_rank.md)             |
| `Dion3Config`        | Fractional row updates with restarted Gram Newton–Schulz and per-neuron variance | Matrices; AdamW for the rest       | [Low-rank optimizers](../optimizers/low_rank.md)             |
| `AdafactorConfig`    | Factored second moments with a relative step size                                | Every trainable leaf               | [Adam family](../optimizers/adam.md)                         |
| `GaLoreConfig`       | AdamW moments kept in a low-rank projection of large matrix gradients            | Large matrices; AdamW for the rest | [Low-rank optimizers](../optimizers/low_rank.md)             |
| `APOLLOConfig`       | AdamW-like scaling estimated in a random low-rank projection                     | Matrices; AdamW for the rest       | [Low-rank optimizers](../optimizers/low_rank.md)             |
| `ScheduleFreeConfig` | Schedule-Free AdamW: trains one sequence, evaluates its average                  | Every trainable leaf               | [Schedules](../schedules.md#schedule-free-optimizers)        |
| `LoRAFAConfig`       | LoRA with a frozen `A` factor; only `B` trains                                   | Adapter pairs                      | [Adapter fine-tuning](adapters.md)                           |
| `LoRAProConfig`      | LoRA with gradients corrected toward the full fine-tuning step                   | Adapter pairs                      | [Adapter fine-tuning](adapters.md)                           |

Each config's fields mirror the arguments of the core optimizer with the same name; the core guide explains them. Set
them on the config: `axft.MuonConfig(ns_iters=6, nesterov=False)`, `axft.SOAPConfig(precondition_frequency=20)`.

With Schedule-Free, evaluate `optim.eval_params(trainable, opt_state)`, not the trainable tree. The other methods return
the trained parameters from the same call, so evaluation code written this way survives a method change.

### Defaults without a recipe

`compile_optimizer(plan, method=..., total_steps=...)` with no recipe does not fall back to the AdamW recipe defaults.
It uses a constant learning rate, no gradient clipping, and optimizer defaults taken from the method's reference
implementation:

| `method=`                                                                                                    | `base_lr` | `weight_decay` | `b1`, `b2`     | `eps`  | Schedule             |
| ------------------------------------------------------------------------------------------------------------ | --------- | -------------- | -------------- | ------ | -------------------- |
| `SOAPConfig`                                                                                                 | `3e-3`    | `0.01`         | `0.95`, `0.95` | `1e-8` | constant             |
| `DionConfig`, `Dion2Config`, `Dion3Config`                                                                   | `1e-2`    | `0.01`         | `0.9`, `0.95`  | `1e-8` | constant             |
| `AdafactorConfig`                                                                                            | `1e-2`    | `0`            | not used       | own    | `adafactor_relative` |
| `ScheduleFreeConfig`                                                                                         | `2.5e-3`  | `0.0`          | `0.0`, `0.999` | `1e-8` | constant             |
| `GaLoreConfig`, `LoRAFAConfig`                                                                               | `1e-3`    | `0.0`          | `0.9`, `0.999` | `1e-6` | constant             |
| `APOLLOConfig`                                                                                               | `1e-3`    | from config    | `0.9`, `0.999` | `1e-6` | constant             |
| `MuonConfig`, `NorMuonConfig`, `AuroraConfig`, `PrismConfig`, `KronConfig`, `ShampooConfig`, `LoRAProConfig` | `5e-4`    | `0.0`          | `0.9`, `0.999` | `1e-8` | constant             |

`ScheduleFreeConfig(schedule_free_plus=True)` changes its `b1`, `b2` to `0.9`, `0.95`.

With a recipe, the recipe's optimizer settings and schedule replace this table for every method, including the ones
designed around different settings. Schedule-Free is the exception, because two AdamW settings contradict it:

- **Momentum.** Schedule-Free's momentum is the interpolation coefficient `sf_b1`. The `b1` of an AdamW recipe would add
  a second, inner momentum, so `ScheduleFreeConfig()` compiles with `b1=0.0`, as in the
  [paper](https://arxiv.org/abs/2405.15682) and the authors' optimizer. `ScheduleFreeConfig(schedule_free_plus=True)`
  keeps the recipe's `b1`, as ScheduleFree+ has an inner first moment.
- **Decay.** The averaged iterate replaces the decay phase, while warmup is still needed. The recipe's schedule keeps
  its warmup and then holds the peak (`end_lr_ratio=1.0`).

The recipe's learning rate, `b2`, `eps`, weight decay and clipping still apply. The authors report that learning rates
1x to 10x larger than with a schedule work well, so tune it again. To choose these settings yourself, pass
`schedule=axft.ScheduleConfig(...)`, which is used as given, or
`optimizer=axft.OptimizerConfig(name="schedule_free_adam", b1=...)`, whose `b1` is the inner momentum.

```python docs-test:requires=meristax,equinox
bare = axft.compile_optimizer(plan, method=axft.SOAPConfig(), total_steps=10)
print(
    bare.optimizer_config.base_lr,
    bare.schedule_config.kind,
    bare.gradient_policy.clip_global_norm,
)

controlled = axft.compile_optimizer(
    plan,
    method=axft.SOAPConfig(),
    optimizer=axft.OptimizerConfig(
        base_lr=3e-3, b1=0.95, b2=0.95, eps=1e-8, weight_decay=0.01
    ),
    schedule=axft.ScheduleConfig(kind="warmup_cosine", total_steps=10),
    gradient_policy=axft.GradientPolicy(clip_global_norm=1.0),
)
```

The named builders (`muon_adam_from_plan`, `hybrid_kron_adam_from_plan`, ...) are the exception: they keep the shared
builder defaults in the table above, including warmup-cosine and clipping.

### What each method requires

| Constraint                                                                 | Applies to                                                                                                                                    |
| -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Moments must be FP32 (`precision.moment_dtype`)                            | SOAP, Shampoo, Dion, Dion2, Dion3, Adafactor, LoRA-FA, LoRA-Pro                                                                               |
| Mixed `GroupRule(optimizer=...)` allows only the method and `"adamw"`      | Every method except AdamW (`"adamw8"` also allowed when 8-bit state is enabled); paired LoRA-FA/LoRA-Pro factors stay on their adapter method |
| `OptimizerConfig` `nesterov`, `eps_root` and `use_magma` must stay default | SOAP, Shampoo, Dion, Dion2, Dion3, Adafactor, LoRA-FA, LoRA-Pro                                                                               |
| No Magma                                                                   | The above, plus Muon, NorMuon, Aurora, PRISM, Kron, Schedule-Free                                                                             |
| `ScheduleConfig(step_counter="optimizer")` only                            | SOAP, Shampoo, Dion, Dion2, Dion3, Adafactor, LoRA-FA, LoRA-Pro, GaLore, APOLLO, Schedule-Free                                                |
| Real-valued parameters only                                                | Every method except AdamW and the matrix hybrids (Muon, NorMuon, Aurora, PRISM, Kron)                                                         |
| 8-bit state (`state_quantization`)                                         | AdamW only                                                                                                                                    |

A violated constraint raises when the bundle is compiled, not during training.

Every compiler family accepts `"adamw"` groups alongside its native optimizer (quantizer-parameter groups tagged
`"quant.scale"` or `"quant.zero_point"` route to zero-decay FP32 AdamW automatically; paired `LoRA-FA` and `LoRA-Pro`
adapter factors cannot be routed to `"adamw"`). Assign any other group you want on plain AdamW with a rule, and read the
result in the report:

```python docs-test:requires=meristax,equinox
mixed = axft.compile_optimizer(
    plan,
    recipe=recipe,
    method=axft.GaLoreConfig(rank=4, min_matrix_size=64),
    group_rules=(axft.GroupRule(role="head", optimizer="adamw", name="head_on_adamw"),),
)
print({row["label"]: row["optimizer"] for row in mixed.report.group_table()})
```

## Read what you compiled

Three places describe the compiled optimizer:

```python docs-test:requires=meristax,equinox
muon = axft.compile_optimizer(plan, recipe=recipe, method=axft.MuonConfig())

print(muon.report.warnings)  # maturity notes and unmatched group rules
print(muon.method_config["profile_fidelity"], muon.method_config["reference_validated"])
print(
    muon.manifest()["optimizer"]["name"]
)  # the full resolved configuration, JSON-ready
```

`report.warnings` carries the method's maturity note; Muon, Aurora, PRISM and Kron are marked experimental for
pretrained fine-tuning. `method_config` records the resolved method settings, the reference algorithm and known
deviations. [Research profiles](research_profiles.md) has the same information with equations and pinned upstream
revisions, and [memory and diagnostics](memory.md) measures the state each method allocates.

## Convolutional models

Matrix methods need to know how to read a convolution kernel as matrices. On a plan built from an Equinox model, pass
`convolution_spec="fourier"`, `"flatten"` or `"delegate"`, or a tree of layouts you built yourself:

```python docs-test:requires=meristax,equinox
conv_model = mxvm.ConvNeXt(
    depths=[1, 1, 1, 1], dims=[8, 16, 32, 64], num_classes=4, key=jr.key(3)
)
conv_plan = mxft.prepare_finetune(conv_model, trainable=mxft.TrainableSpec(mode="full"))
conv_images = jr.normal(jr.key(4), (4, 3, 64, 64))
conv_labels = jnp.arange(4)

muon_c = axft.compile_optimizer(
    conv_plan,
    recipe=axft.full_ft_adamw(total_steps=5, base_lr=3e-3),
    method=axft.MuonConfig(),
    convolution_spec="fourier",
)
conv_step = eqx.filter_jit(axft.make_plan_update_step(conv_plan, loss_fn, muon_c))
conv_trainable, conv_state, conv_loss = conv_step(
    conv_plan.trainable, muon_c.init(conv_plan.trainable), conv_images, conv_labels
)
routes = muon_c.method_config["convolution_routes"]
print(
    len(routes), "leaves routed;", sorted({route["mode"] for route in routes.values()})
)
```

`"fourier"` orthogonalizes spatial kernels in the frequency domain (Muon, NorMuon and original PRISM); `"flatten"`
reshapes each group to a matrix and works with every matrix method; `"delegate"` leaves spatial kernels to the fallback.
The chosen route of every leaf is recorded in `method_config["convolution_routes"]` and in checkpoints.
`convolution_spec` is accepted with `MuonConfig`, `NorMuonConfig`, `PrismConfig`, `AuroraConfig`, the Dion configs,
`GaLoreConfig` and `APOLLOConfig`. [Convolution kernels](../optimizers/convolutions.md) explains the layouts and when
each mode is appropriate.

## Magma

Magma masks whole-tensor updates at random and scales the kept ones by how well gradient and momentum agree. On a plan
it applies to AdamW groups. Turn it on through the optimizer config:

```python docs-test:requires=meristax,equinox
magma = axft.adamw_from_plan(
    plan, total_steps=10, base_lr=3e-3, use_magma=True, magma_p=0.5, magma_tau=2.0
)
print(f"Magma: loss {train(plan, magma)[-1]:.3f}")
```

With a GaLore or APOLLO method, Magma applies only to groups a rule assigns to plain AdamW; the projected groups keep
their own update. The compiler derives a separate random stream for each group from `key=`.
[Adam family](../optimizers/adam.md) describes the algorithm and its parameters.

## Related pages

- [Adapter fine-tuning](adapters.md): LoRA+, LoRA-FA, LoRA-Pro and AdaLoRA.
- [Groups, schedules and gradient policy](configuration.md): everything a recipe contains besides the method.
- [Choosing an optimizer](../optimizers/index.md): the same optimizers as plain Optax transformations.
- [Research profiles](research_profiles.md): reference implementations, equations and deviations.
