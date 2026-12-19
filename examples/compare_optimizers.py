"""Measure validation error and logical state bytes at equal update counts."""

import jax
import jax.numpy as jnp

import auxinax as ax


def compare(seed: int = 0):
    data_key, target_key = jax.random.split(jax.random.key(seed))
    inputs = jax.random.normal(data_key, (128, 64))
    targets = inputs @ jax.random.normal(target_key, (64, 64)) / 8 + 0.1
    initial = {"w": jnp.zeros((64, 64)), "b": jnp.zeros(64)}

    def loss(params, x, y):
        return jnp.mean((x @ params["w"] + params["b"] - y) ** 2)

    def fit(optimizer):
        @jax.jit
        def step(params, state):
            grads = jax.grad(loss)(params, inputs[:96], targets[:96])
            updates, state = optimizer.update(grads, state, params)
            return ax.apply_updates(params, updates, stochastic=False), state

        params = initial
        state = optimizer.init(params)
        for _ in range(16):
            params, state = step(params, state)
        size = sum(leaf.nbytes for leaf in jax.tree.leaves(state))
        error = loss(params, inputs[96:], targets[96:])
        assert jnp.isfinite(error)
        assert jnp.any(params["b"] != 0) and jnp.any(params["w"] != 0)
        return float(error), size

    settings = {"learning_rate": 1e-2, "weight_decay": 0.0}
    scores = {
        "AdamW": fit(ax.adamw(**settings)),
        "Muon": fit(ax.muon(**settings, adam_nesterov=False)),
        "AdamW8": fit(ax.adamw8(**settings)),
    }
    assert scores["AdamW8"][1] < scores["AdamW"][1]
    return scores


if __name__ == "__main__":
    for method, (mse, nbytes) in compare().items():
        print(f"{method:8s} validation MSE {mse:.4f}, state {nbytes} bytes")
