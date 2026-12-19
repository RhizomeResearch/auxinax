# Tutorial: LoRA Fine-Tuning from Plan to Resumed Checkpoint

This tutorial fine-tunes a Vision Transformer with LoRA, end to end: build the plan with Meristax, compile it with
Auxinax, train, evaluate, save, and resume. The last sections rerun the same plan with LoRA+, LoRA-Pro, Muon and
Schedule-Free AdamW, changing one argument each time.

Everything runs offline on CPU. Compilation time depends on the host. The model is a tiny randomly initialized ViT and
the data is synthetic; swap in a pretrained backbone (for example `mxvm.dinov2_vits14_reg(pretrained=True)`) and your
own data loader, and the rest of the code stays as written. [Getting started](../getting-started.md#installation) covers
installation.

## 1. Model, data and loss

Meristax models process one unbatched example, so the loss maps the model over the batch with `jax.vmap`. The model has
no dropout, so it is called with `inference=True`; with dropout, pass `inference=False` and one PRNG key per example.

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


def predict(model, images):
    return jax.vmap(lambda image: model(image, inference=True))(images)


def loss_fn(model, images, labels):
    return optax.softmax_cross_entropy_with_integer_labels(
        predict(model, images), labels
    ).mean()


def accuracy(model, images, labels):
    return float(jnp.mean(jnp.argmax(predict(model, images), axis=-1) == labels))
```

## 2. Describe the fine-tuning as a plan

Wrap the attention projections with LoRA, then ask Meristax for a plan that trains the adapters and the classification
head. The plan's report says how much of the model trains:

```python docs-test:requires=meristax,equinox
lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.key(2))
lora_spec = mxft.TrainableSpec(mode="peft", method_name="lora")
plan = mxft.prepare_finetune(lora_model, trainable=lora_spec)

print(f"{plan.report.trainable_params} of {plan.report.total_params} parameters train")
print(sorted(plan.group_specs))
```

```text
1668 of 33636 parameters train
['head_decay', 'head_no_decay', 'lora_A_decay', 'lora_B_decay']
```

Each label is one optimizer group. `plan.trainable` holds the arrays to optimize, with `None` wherever a leaf is frozen;
`plan.combine(trainable)` rebuilds the full model.

## 3. Compile the optimizer

`axft.lora_adamw` is the recipe for LoRA: AdamW with no weight decay, linear warmup then cosine decay, and gradient
clipping at a global norm of 1.0. `compile_optimizer` validates the plan and builds one AdamW branch per group:

```python docs-test:requires=meristax,equinox
total_steps = 40
recipe = axft.lora_adamw(total_steps=total_steps, base_lr=1e-2)
optim = axft.compile_optimizer(plan, recipe=recipe)

for row in optim.report.group_table():
    print(
        f"{row['label']:14s} {row['optimizer']}  lr={row['effective_lr']:.1e}  wd={row['weight_decay']}  params={row['params']}"
    )
```

```text
head_decay     adamw  lr=1.0e-02  wd=0.0  params=128
head_no_decay  adamw  lr=1.0e-02  wd=0.0  params=4
lora_A_decay   adamw  lr=1.0e-02  wd=0.0  params=512
lora_B_decay   adamw  lr=1.0e-02  wd=0.0  params=1024
```

Read this table before every run. It shows the rate and decay each group really gets after the plan's multipliers and
any [group rules](../how-to/configuration.md) are applied. `optim.manifest()` returns the full resolved configuration as
a dictionary for your experiment log.

## 4. Train

`make_plan_update_step` builds the step. It calls `loss_fn(plan.combine(trainable), *args)`, differentiates with respect
to the trainable tree only, and applies the update:

```python docs-test:requires=meristax,equinox
def train(plan, optim, steps=total_steps):
    step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    losses = []
    for _ in range(steps):
        trainable, opt_state, loss = step(trainable, opt_state, images, labels)
        losses.append(float(loss))
    return trainable, opt_state, losses


trainable, opt_state, losses = train(plan, optim)
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < losses[0]
```

The step skips an update whose gradients are not finite instead of writing NaNs into the weights; to see when that
happens, or to use BF16 parameters, gradient accumulation or model state, see
[training steps](../how-to/training-steps.md).

## 5. Evaluate and merge

`optim.eval_params` returns the parameters to evaluate. For AdamW these are the trained ones; with EMA, SWA or
Schedule-Free they are an average, so calling it everywhere keeps evaluation code correct when you change method. Use
`mxft.merge_peft` to fold the adapters into plain layers. Compare logits at full FP32 matmul precision because merging
changes the order of the products. Then check the predicted classes on these examples at deployment precision.

```python docs-test:requires=meristax,equinox
finetuned = plan.combine(optim.eval_params(trainable, opt_state))
print(
    f"accuracy {accuracy(lora_model, images, labels):.2f} -> {accuracy(finetuned, images, labels):.2f}"
)

with jax.default_matmul_precision("highest"):
    deployed = mxft.merge_peft(finetuned)
    assert jnp.allclose(
        predict(deployed, images), predict(finetuned, images), atol=1e-4
    )

assert jnp.array_equal(
    predict(deployed, images).argmax(-1), predict(finetuned, images).argmax(-1)
)
```

## 6. Save and resume

Model weights and optimizer state are saved separately. Meristax writes the small adapter delta; Auxinax packages the
optimizer state with a manifest. `model_checkpoint_id` is an identifier you choose for the weights this optimizer state
belongs to, and restoring fails unless it matches, so moments are never paired with the wrong weights. The example
hashes the adapter manifest, which records the digest of every weight shard.

```python docs-test:requires=meristax,equinox
import hashlib
from pathlib import Path

adapter_dir = Path("adapter")
mxft.save_delta(finetuned, adapter_dir, base_model=model, spec=lora_spec, method="lora")
model_checkpoint_id = (
    "sha256:"
    + hashlib.sha256((adapter_dir / "adapter_config.json").read_bytes()).hexdigest()
)

checkpoint = axft.make_state_checkpoint(
    optim,
    opt_state,
    model_checkpoint_id=model_checkpoint_id,
    metadata={"step": total_steps},
)
```

To resume, reload the model, rebuild the same plan and optimizer, and restore. Restore compares the plan fingerprint,
group table and optimizer configuration with the checkpoint and raises `axft.OptimizerStateRestoreError` on any
difference:

```python docs-test:requires=meristax,equinox
resumed_model = mxft.load_delta(model, adapter_dir)
resumed_plan = mxft.prepare_finetune(resumed_model, trainable=lora_spec)
resumed_optim = axft.compile_optimizer(resumed_plan, recipe=recipe)
resumed_state = axft.restore_state_checkpoint(
    resumed_optim, checkpoint, model_checkpoint_id=model_checkpoint_id
)

step = eqx.filter_jit(axft.make_plan_update_step(resumed_plan, loss_fn, resumed_optim))
_, _, resumed_loss = step(resumed_plan.trainable, resumed_state, images, labels)
print(f"resumed at loss {float(resumed_loss):.3f}")
```

The checkpoint object is backend-neutral. [Optimizer state and checkpoints](../how-to/state-and-checkpoints.md) covers
writing it to disk, including a non-executable array format for shared filesystems.

## 7. Switch method

The plan and the loop stay fixed. Each line below changes one argument of `compile_optimizer`:

```python docs-test:requires=meristax,equinox
from auxinax.integrations.meristax import adapter_method_from_plan

variants = {
    "LoRA (AdamW)": {},
    # LoRA+: train the B factor at a higher rate than A.
    "LoRA+": {"lora_plus": axft.LoRAPlusConfig(ratio_B_over_A=16.0)},
    # LoRA-Pro: correct the adapter gradients so the low-rank step tracks the full fine-tuning step.
    "LoRA-Pro": {"method": adapter_method_from_plan(plan, "lora_pro")},
    # Muon: orthogonalized momentum on matrix leaves, AdamW on the rest.
    "Muon": {"method": axft.MuonConfig()},
    # Schedule-Free AdamW: trains one sequence and evaluates its running average.
    "Schedule-Free": {"method": axft.ScheduleFreeConfig()},
}
for name, overrides in variants.items():
    variant = axft.compile_optimizer(plan, recipe=recipe, **overrides)
    variant_trainable, variant_state, losses = train(plan, variant)
    variant_model = plan.combine(variant.eval_params(variant_trainable, variant_state))
    print(
        f"{name:14s} loss {losses[0]:.3f} -> {losses[-1]:.3f}  accuracy {accuracy(variant_model, images, labels):.2f}"
    )
```

The recipe's learning rate, schedule and clipping apply to every variant, which is what you want for a first comparison.
Schedule-Free keeps the warmup and holds the peak learning rate instead of decaying
([defaults with and without a recipe](../how-to/optimizers.md#defaults-without-a-recipe)). It is not a tuned comparison:
each method has its own good learning-rate range, and sixteen synthetic images say nothing about which is better on your
task. The report of each bundle shows what changed, for example the raised `lora_B` rate under LoRA+:

```python docs-test:requires=meristax,equinox
lora_plus = axft.compile_optimizer(
    plan, recipe=recipe, lora_plus=axft.LoRAPlusConfig(ratio_B_over_A=16.0)
)
print({row["label"]: row["effective_lr"] for row in lora_plus.report.group_table()})
```

[Adapter fine-tuning](../how-to/adapters.md) explains LoRA+, LoRA-FA, LoRA-Pro and AdaLoRA, and
[choosing and switching optimizers](../how-to/optimizers.md) lists every `method=` config with its defaults and
restrictions.

## 8. Add training features

Each of these is one more argument to the same `compile_optimizer` call, or a different step factory:

| Feature                                     | Change                                                                                      | Guide                                                                 |
| ------------------------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Different rates for some groups             | `group_rules=(axft.GroupRule(role="head", lr_multiplier=10.0),)`                            | [Groups, schedules and gradient policy](../how-to/configuration.md)   |
| Gradient accumulation                       | `accumulation=axft.AccumulationConfig(steps=4)`                                             | [Groups, schedules and gradient policy](../how-to/configuration.md)   |
| EMA or SWA weights for evaluation           | `ema=axft.EMAConfig(enabled=True, decay=0.999)`                                             | [EMA, SWA and evaluation views](../how-to/averaging.md)               |
| BF16 parameters with FP32 master copies     | `precision=axft.bf16_mixed_precision()` and `axft.make_finetune_update_step`                | [Precision policies](../how-to/precision.md)                          |
| Sharpness-aware minimization                | `axft.make_sam_step(plan=plan, base_optimizer=optim, config=axft.SAMConfig(), loss_fn=...)` | [SAM and ASAM](../how-to/sam.md)                                      |
| 8-bit optimizer state                       | `state_quantization=axft.StateQuantizationConfig(enabled=True)`                             | [Memory and diagnostics](../how-to/memory.md)                         |
| Linear probe, then full fine-tuning (LP-FT) | `axft.reconfigure_optimizer(...)` between stages                                            | [Optimizer state and checkpoints](../how-to/state-and-checkpoints.md) |

For example, EMA and accumulation on the LoRA run:

```python docs-test:requires=meristax,equinox
featured = axft.compile_optimizer(
    plan,
    recipe=recipe,
    accumulation=axft.AccumulationConfig(steps=2),
    ema=axft.EMAConfig(enabled=True, decay=0.9),
)
featured_trainable, featured_state, _ = train(plan, featured)
print(featured.eval_views)
ema_model = plan.combine(
    featured.eval_params(featured_trainable, featured_state, view="ema")
)
print(f"EMA accuracy {accuracy(ema_model, images, labels):.2f}")
```
