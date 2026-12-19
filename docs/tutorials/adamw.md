# Train a regressor with warmup and clipping

Fit a linear model to a noisy regression problem using the base Auxinax installation. This tutorial uses 96 rows to
train and reserves 32 for validation. A deterministic seed makes the split and targets reproducible.

## Keep the validation rows separate

```python
import jax
import jax.numpy as jnp
import optax

import auxinax as ax

x_key, noise_key = jax.random.split(jax.random.key(42))
x = jax.random.normal(x_key, (128, 4))
y = x @ jnp.array([2.0, -1.0, 0.5, 0.0]) + 0.1 * jax.random.normal(noise_key, (128,))
params = {"weight": jnp.zeros(4), "bias": jnp.zeros(())}


def objective(params, inputs, targets):
    return jnp.mean((inputs @ params["weight"] + params["bias"] - targets) ** 2)


before = objective(params, x[96:], y[96:])
```

## Warm up over eight updates

Choose the schedule length in optimizer updates. Exclude the bias from weight decay. Put global norm clipping ahead of
AdamW so a gradient spike is bounded before it reaches either moment.

```python
rate = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=0.1, warmup_steps=8, decay_steps=96
)
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    ax.adamw(
        rate, weight_decay=1e-3, weight_decay_mask={"weight": True, "bias": False}
    ),
)
state = optimizer.init(params)


@jax.jit
def update(params, state, inputs, targets):
    grads = jax.grad(objective)(params, inputs, targets)
    delta, state = optimizer.update(grads, state, params)
    return ax.apply_updates(params, delta, stochastic=False), state


for _ in range(96):
    params, state = update(params, state, x[:96], y[:96])
```

## Check held-out error

```python
after = objective(params, x[96:], y[96:])
assert 0 <= after < before
print(f"Validation MSE {float(before):.4f} → {float(after):.4f}")
```

The held-out mean squared error should decrease. The exact value depends on the backend. A training run with
accumulation also needs a decision about when to advance the schedule. Continue with
[update clocks](../how-to/configuration.md#schedule-clocks-and-skipped-attempts) and
[checkpointing](../how-to/state-and-checkpoints.md).
