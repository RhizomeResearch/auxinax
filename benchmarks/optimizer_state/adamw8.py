"""Compare FP32 AdamW state bytes with Companded, Split, and Blockwise8 codecs."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp

import auxinax
from auxinax.optim.codecs import tree_state_nbytes


def main() -> None:
    params = {
        "w0": jnp.ones((4096, 64), dtype=jnp.float32),
        "w1": jnp.ones((4096, 64), dtype=jnp.float32) * 0.5,
        "bias": jnp.ones((1024,), dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.ones_like, params)
    optimizers = {
        "fp32": auxinax.adamw(learning_rate=1e-3, weight_decay=0.01),
        "companded": auxinax.adamw(
            learning_rate=1e-3,
            weight_decay=0.01,
            mu_dtype=auxinax.CompandedCodec(group_size=32, min_size=4096),
        ),
        "split": auxinax.adamw(
            learning_rate=1e-3,
            weight_decay=0.01,
            mu_dtype=auxinax.SplitCodec(stochastic_rounding=False, min_size=4096),
        ),
        "adamw8": auxinax.adamw8(
            learning_rate=1e-3,
            weight_decay=0.01,
            block_size=2048,
            min_size=4096,
            stochastic_rounding=False,
        ),
    }

    states = {name: tx.init(params) for name, tx in optimizers.items()}
    print(
        {
            f"{name}_state_bytes": tree_state_nbytes(state)
            for name, state in states.items()
        }
    )

    steps = {
        name: jax.jit(lambda s, p, tx=tx: tx.update(grads, s, p))
        for name, tx in optimizers.items()
    }
    for name, step in steps.items():
        updates, states[name] = step(states[name], params)
        jax.block_until_ready(jax.tree.leaves(updates)[0])

    for name, step in steps.items():
        started = time.perf_counter()
        updates, next_state = step(states[name], params)
        jax.block_until_ready(jax.tree.leaves(updates)[0])
        elapsed = time.perf_counter() - started
        print({f"{name}_step_seconds": elapsed})
        del next_state


if __name__ == "__main__":
    main()
