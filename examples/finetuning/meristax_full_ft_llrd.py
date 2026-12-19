"""Compile grouped AdamW for full Meristax fine-tuning with LLRD."""

import jax
import jax.numpy as jnp
import meristax.finetune as mxft
import meristax.vision.models as mxvm
import optax

import auxinax.finetune as axft

key = jax.random.key(0)
model = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=key,
)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(
        mode="full",
        freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
    ),
    labels=mxft.LLRDConfig(decay=0.75),
)

optim = axft.adamw_from_plan(
    plan,
    total_steps=20_000,
    base_lr=5e-4,
    weight_decay=0.05,
    clip_global_norm=1.0,
    accumulation_steps=4,
)
opt_state = optim.init(plan.trainable)


def loss_fn(trainable, x, y, forward_key):
    model = plan.combine(trainable)
    keys = jax.random.split(forward_key, x.shape[0])
    logits = jax.vmap(lambda image, k: model(image, key=k, inference=False))(x, keys)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


x = jax.random.normal(jax.random.key(2), (4, 2, 3, 16, 16))
y = jnp.arange(8).reshape(4, 2)
trainable = plan.trainable
for index, key in enumerate(jax.random.split(jax.random.key(3), 4)):
    loss, grads = jax.value_and_grad(loss_fn)(trainable, x[index], y[index], key)
    updates, opt_state, status = optim.update_with_status(grads, opt_state, trainable)
    assert bool(jnp.isfinite(loss))
    assert bool(status.accumulating) == (index < 3)
    assert bool(status.update_applied) == (index == 3)
    if status.update_applied:
        trainable = optim.apply_updates(trainable, updates)
model = plan.combine(trainable)

print(loss, optim.report.group_table())
