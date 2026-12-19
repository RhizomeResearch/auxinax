"""Fit a randomly initialized regressor using a full training plan."""

import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.training as mxt

import auxinax.training as axt


def objective(model, model_state, key, inputs, targets):
    del key
    predictions = jax.vmap(model)(inputs)
    return jnp.mean((predictions - targets) ** 2), model_state


def main():
    model_key, data_key = jax.random.split(jax.random.key(42))
    model = eqx.nn.Linear(3, 1, key=model_key)
    inputs = jax.random.normal(data_key, (96, 3))
    targets = inputs @ jnp.array([[1.0], [-0.5], [0.25]]) + 0.1
    train = (inputs[:64], targets[:64])
    validation = (inputs[64:], targets[64:])
    before, _ = objective(model, None, None, *validation)

    plan = mxt.prepare_training(model, trainable=mxt.TrainableSpec(mode="full"))
    optimizer = axt.adamw_from_plan(
        plan, total_steps=32, base_lr=0.05, schedule="constant", weight_decay=0.0
    )
    params = plan.trainable
    state = axt.init_train_state(optimizer, params, rng_seed=7)
    step = eqx.filter_jit(axt.make_train_step(objective, optimizer))
    for _ in range(32):
        params, state, info = step(params, state, plan.frozen, *train)

    assert bool(info.update_applied) and int(state.counters.successful_update) == 32
    trained = plan.combine(optimizer.eval_params(params, state.optimizer_state))
    after, _ = objective(trained, None, None, *validation)
    assert 0 <= after < before
    print(f"Validation MSE {float(before):.4f} -> {float(after):.4f}")


if __name__ == "__main__":
    main()
