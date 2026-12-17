"""Direct projected AdamW contracts shared by GaLore and APOLLO."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax.optim.apollo import ScaleByAPOLLOState, apollo_adamw, apollo_state_nbytes
from auxinax.optim.codecs import SplitCodec, tree_state_nbytes
from auxinax.optim.galore import (
    ScaleByGaLoreState,
    galore_adamw,
    projected_state_nbytes,
)


@pytest.fixture(params=["galore", "apollo"])
def projected(request):
    if request.param == "galore":
        return partial(galore_adamw, learning_rate=0.1, rank=1, min_matrix_size=1)
    return partial(apollo_adamw, learning_rate=0.1, rank=1)


@pytest.mark.parametrize("weight_decay", [0.1, lambda count: jnp.asarray(0.0)])
def test_configured_weight_decay_requires_params(projected, weight_decay):
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    tx = projected(weight_decay=weight_decay)
    with pytest.raises(ValueError, match=rf"params.*{projected.func.__name__}"):
        tx.update(jax.tree.map(jnp.ones_like, params), tx.init(params))


def test_static_zero_weight_decay_allows_missing_params(projected):
    params = {"w": jnp.zeros((2, 2)), "b": jnp.zeros(1)}
    # The dense fallback's raw square overflows, its weighted second moment fits.
    grads = {"w": jnp.ones((2, 2)), "b": jnp.array([2.0**66], jnp.bfloat16)}
    tx = projected(weight_decay=0.0)
    state = tx.init(params)
    for update in (tx.update, jax.jit(tx.update)):
        updates, _ = update(grads, state)
        assert updates["w"].shape == params["w"].shape
        np.testing.assert_allclose(updates["b"], [-0.1], rtol=5e-7)


@pytest.mark.parametrize(
    "storage", [jnp.float16, SplitCodec(min_size=4096, fallback_dtype=jnp.float16)]
)
def test_projected_adam_discards_unscaled_momentum_in_dense_fallback(
    projected, storage
):
    tx = projected(weight_decay=0.0, mu_dtype=storage, eps=1e-6)
    step = jax.jit(tx.update)
    grad = jnp.full((2,), 0.0013)
    _, state = step(grad, tx.init(grad))
    assert state.leaves.mu[0] > 0 and state.leaves.nu[0] == 0
    delta, _ = step(grad.at[0].set(0), state)
    rate = 0.1 * np.sqrt(1 - 0.999**2) / (1 - 0.9**2)
    fresh = -rate * (0.1 * 0.0013) / (np.sqrt(0.001 * 0.0013**2) + 1e-6)
    np.testing.assert_allclose(delta, [0, fresh], rtol=2e-6)


def test_zero_gradient_decay_uses_params_for_all_leaf_paths(projected):
    params = {"w": jnp.full((2, 2), 2.0), "b": jnp.full((2,), 3.0)}
    tx = projected(weight_decay=0.2)
    updates, _ = tx.update(
        jax.tree.map(jnp.zeros_like, params), tx.init(params), params
    )
    for name, param in params.items():
        np.testing.assert_allclose(updates[name], -0.02 * param, rtol=2e-7)


@pytest.mark.parametrize("traced", [False, True])
def test_weight_decay_mask_preserves_unselected_values(projected, traced):
    params = {"w": jnp.array([[2.0, -1.0], [-4.0, 3.0]]), "b": jnp.full((2,), 3.0)}
    grads = jax.tree.map(jnp.zeros_like, params)

    def mask(tree):
        if traced:
            return {"w": tree["w"] > 0, "b": jnp.any(tree["b"] < 0)}
        return {"w": True, "b": False}

    tx = projected(weight_decay=0.2, weight_decay_mask=mask)
    state = tx.init(params)
    updates, _ = tx.update(grads, state, params)
    jit_updates, _ = jax.jit(tx.update)(grads, state, params)
    decayed = np.diag([2.0, 3.0]) if traced else params["w"]
    np.testing.assert_allclose(updates["w"], -0.02 * decayed, rtol=2e-7)
    np.testing.assert_array_equal(updates["b"], 0)
    assert jax.tree.all(jax.tree.map(jnp.array_equal, updates, jit_updates))


def test_scheduled_weight_decay_matches_eager_under_jit(projected):
    params = {
        "w": jnp.ones((2, 2), dtype=jnp.float32),
        "b": jnp.ones((2,), dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.ones_like, params)
    schedule = lambda count: jnp.where(count == 0, 0.1, 0.0)
    options = (
        {"disable_norm_growth_limiter": True} if projected.func is apollo_adamw else {}
    )
    tx = projected(weight_decay=schedule, **options)
    eager_state = tx.init(params)
    jit_state = tx.init(params)
    jit_update = jax.jit(tx.update)
    for step, decay in enumerate((0.1, 0.0), start=1):
        eager_updates, eager_state = tx.update(grads, eager_state, params)
        jit_updates, jit_state = jit_update(grads, jit_state, params)
        assert jax.tree.all(jax.tree.map(jnp.allclose, eager_updates, jit_updates))
        # Unit gradients yield m = 1 - b1**t and v = 1 - b2**t.
        delta = -0.1 / (1 + 1e-6 / np.sqrt(1 - 0.999**step))
        expected = (1 + delta) * (1 - 0.1 * decay) - 1
        np.testing.assert_allclose(jit_updates["b"], expected, rtol=5e-7)


def test_rejects_invalid_projected_state_before_initialization(projected):
    with pytest.raises(ValueError, match="floating dtype"):
        projected(mu_dtype=jnp.int8)
    with pytest.raises(ValueError, match="b2"):
        projected(b2=1.0)
    with pytest.raises(ValueError, match="scale"):
        projected(scale=float("nan"))


@pytest.mark.parametrize("storage", [jnp.bfloat16, SplitCodec()])
def test_projected_and_fallback_memory_estimates_match_storage(projected, storage):
    params = (jnp.zeros((4, 9)), jnp.zeros((9, 4)), jnp.zeros(9))
    state = projected(mu_dtype=storage).init(params)
    estimate = (
        partial(projected_state_nbytes, min_matrix_size=1)
        if projected.func is galore_adamw
        else apollo_state_nbytes
    )
    for param, leaf in zip(params, state.leaves, strict=True):
        assert estimate(param.shape, rank=1, moment_dtype=storage) == tree_state_nbytes(
            leaf
        )


def test_apollo_limits_a_large_gradient_in_the_projection_null_space():
    tx = apollo_adamw(0.1, rank=1)
    first = jnp.array([[1.0, 0.0], [1.0, 0.0]], jnp.bfloat16)
    state = tx.init(first)
    assert isinstance(state, ScaleByAPOLLOState)
    state = state._replace(
        leaves=replace(state.leaves, projection=jnp.array([[1.0, 0.0]]))
    )
    update = jax.jit(tx.update)
    _, state = update(first, state)
    # The projected gradient is zero, but Adam still has momentum. The huge
    # full-space gradient must saturate the Fira limiter without forming inf/inf.
    second = jnp.flip(first, axis=1) * 2.0**110
    delta, state = update(second, state)
    previous = np.sqrt(2) * 0.1 / (np.sqrt(0.001) + 1e-6) / (1 + 1e-8)
    limit = (previous + 1e-8) * 1.01
    step = 0.1 * np.sqrt(1 - 0.999**2) / (1 - 0.9**2)
    expected = -step * limit / np.sqrt(2)
    np.testing.assert_allclose(delta, [[0, expected], [0, expected]], rtol=5e-7)
    assert isinstance(state, ScaleByAPOLLOState)
    np.testing.assert_allclose(state.leaves.prev_update_norm, limit, rtol=5e-7)


@pytest.mark.parametrize("storage", [jnp.float32, jnp.bfloat16, SplitCodec()])
def test_galore_reset_restarts_projected_bias_correction_only(storage):
    b1, b2, eps = 0.5, 0.75, 1e-4
    tx = galore_adamw(
        lambda count: 0.1 / (count + 1),
        rank=1,
        min_matrix_size=1,
        update_interval=2,
        state_on_basis_refresh="reset",
        b1=b1,
        b2=b2,
        eps=eps,
        mu_dtype=storage,
    )
    state = tx.init((jnp.zeros((2, 2)), jnp.zeros(1)))
    update = jax.jit(tx.update)
    first = second = 0.0
    for i, g in enumerate((2.0, -1.0, -4.0), start=1):
        (matrix, dense), state = update(
            (jnp.diag(jnp.array([g, 0.0])), jnp.array([g])), state
        )
        first = b1 * first + (1 - b1) * g
        second = b2 * second + (1 - b2) * g**2
        step = 0.1 / i * np.sqrt(1 - b2**i) / (1 - b1**i)
        np.testing.assert_allclose(
            dense, -step * first / (np.sqrt(second) + eps), rtol=5e-7
        )
        if i == 3:
            # At refresh, zero moments receive the first gradient in the new basis.
            expected = -(0.1 / i) * g / (abs(g) + eps / np.sqrt(1 - b2))
            np.testing.assert_allclose(matrix, np.diag([expected, 0.0]), rtol=5e-7)
    assert isinstance(state, ScaleByGaLoreState) and state.count == 3
