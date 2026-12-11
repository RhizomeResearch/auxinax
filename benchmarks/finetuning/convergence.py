"""Exercise first-order and matrix optimizers on a deterministic quadratic."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import auxinax
from _common import emit, metadata
from auxinax import apply_updates


def _loss(params):
    return jnp.mean((params["w"] - 0.125) ** 2)


def _run(tx, params, *, steps: int):
    state = tx.init(params)
    value_and_grad = jax.value_and_grad(_loss)
    initial = _loss(params)

    def step(_, carry):
        params, state = carry
        _, grads = value_and_grad(params)
        delta, state = tx.update(grads, state, params)
        return apply_updates(params, delta, stochastic=False), state

    params, _ = jax.lax.fori_loop(0, steps, step, (params, state))
    return {
        "initial_loss": float(initial),
        "final_loss": float(_loss(params)),
        "final_param_mean": float(jnp.mean(params["w"])),
    }


def main() -> None:
    steps = 25
    params = {"w": jnp.ones((8192,), dtype=jnp.float32)}
    matrix = {"w": jax.random.normal(jax.random.key(42), (16, 24))}
    adamw = auxinax.adamw(learning_rate=1e-2, weight_decay=0.0)
    adamw8 = auxinax.adamw8(
        learning_rate=1e-2,
        weight_decay=0.0,
        block_size=2048,
        min_size=4096,
        stochastic_rounding=False,
    )
    emit(
        {
            "metadata": metadata(warmup_steps=0, measured_steps=steps),
            "scenarios": {
                "adamw": _run(adamw, params, steps=steps),
                "adamw8": _run(adamw8, params, steps=steps),
                "soap": _run(auxinax.soap(0.01, weight_decay=0.0), matrix, steps=steps),
                "shampoo": _run(
                    auxinax.shampoo(0.01, merge_dims=False), matrix, steps=steps
                ),
            },
            "notes": [
                "AdamW and AdamW8 share a constant vector. SOAP and Shampoo share a seeded 16 by 24 matrix.",
            ],
        }
    )


if __name__ == "__main__":
    main()
