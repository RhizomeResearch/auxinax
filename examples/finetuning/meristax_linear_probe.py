"""Compile Auxinax AdamW for an Meristax linear-probe plan."""

import jax
import jax.numpy as jnp
import meristax.finetune as mxft
import meristax.vision.models as mxvm
import optax

import auxinax.finetune as axft
from auxinax import apply_updates

key = jax.random.PRNGKey(0)
model = mxvm.vit_tiny_patch16_224(num_classes=10, key=key)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="head"),
)

recipe = axft.linear_probe_adamw(total_steps=2_000)
optim = axft.compile_optimizer(plan, recipe=recipe)
opt_state = optim.init(plan.trainable)


def loss_fn(trainable, x, y):
    model = plan.combine(trainable)
    logits = jax.vmap(lambda image: model(image, key=key, inference=False))(x)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


x = jnp.ones((2, 3, 224, 224), dtype=jnp.float32)
y = jnp.array([0, 1], dtype=jnp.int32)
loss, grads = jax.value_and_grad(loss_fn)(plan.trainable, x, y)
updates, opt_state = optim.update(grads, opt_state, plan.trainable)
trainable = apply_updates(plan.trainable, updates, stochastic=False)

print(loss, plan.combine(trainable))
