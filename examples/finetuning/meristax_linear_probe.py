"""Compile Auxinax AdamW for a Meristax linear-probe plan."""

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
    trainable=mxft.TrainableSpec(mode="head"),
)

recipe = axft.linear_probe_adamw(total_steps=2_000)
optim = axft.compile_optimizer(plan, recipe=recipe)
opt_state = optim.init(plan.trainable)


def loss_fn(trainable, x, y, forward_key):
    model = plan.combine(trainable)
    keys = jax.random.split(forward_key, x.shape[0])
    logits = jax.vmap(lambda image, k: model(image, key=k, inference=False))(x, keys)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


x = jax.random.normal(jax.random.key(2), (2, 3, 16, 16))
y = jnp.array([0, 1], dtype=jnp.int32)
loss, grads = jax.value_and_grad(loss_fn)(plan.trainable, x, y, jax.random.key(3))
updates, opt_state, status = optim.update_with_status(grads, opt_state, plan.trainable)
assert bool(status.update_applied) and bool(jnp.isfinite(loss))
trainable = optim.apply_updates(plan.trainable, updates)

print(loss, plan.combine(trainable))
