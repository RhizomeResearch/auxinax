from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax.optim.dimension_numbers import MatrixDimensionNumbers
from auxinax.optim.pion import ScaleByPionState, pion, scale_by_pion


@pytest.mark.parametrize("alternating", [False, True])
@pytest.mark.parametrize(("b2", "magnitude"), [(None, 2.0**120), (0.99, 2.0**64)])
def test_rotation_matches_quadratic_exponential_at_large_finite_scales(
    alternating, b2, magnitude
):
    weight = jnp.eye(2, dtype=jnp.bfloat16)
    grad = jnp.array([[0, magnitude], [0, 0]], dtype=jnp.bfloat16)
    tx = scale_by_pion(learning_rate=0.03, b1=0.0, b2=b2, alternating=alternating)
    delta, state = jax.jit(tx.update)(grad, tx.init(weight), weight)

    # At identity both skew generators coincide. Their common magnitude
    # cancels under RMS normalization, including second-moment scaling.
    step = (0.03 * 0.2 * 2) / np.sqrt(2.0)
    x = np.array([[0, -1], [1, 0]]) * (step if alternating else step / 2)
    rotation = np.eye(2) + x + 0.5 * (x @ x)
    expected = rotation if alternating else rotation @ rotation
    assert delta.dtype == jnp.float32
    np.testing.assert_allclose(delta, expected - np.eye(2), atol=6e-8, rtol=2e-6)
    assert state.m_in.shape == (1, 2, 2)
    if b2 is not None:
        np.testing.assert_allclose(
            state.v_in[0, 0, 1], (1 - b2) * magnitude**2, rtol=1e-6
        )


def test_pion_ignores_stale_rotation_after_variance_underflow():
    weight = jnp.eye(2)
    grad = jnp.array([[0, 0.0013], [0, 0]])
    tx = scale_by_pion(learning_rate=0.03, b2=0.999, mu_dtype=jnp.float16)
    step = jax.jit(tx.update)
    _, state = step(grad, tx.init(weight), weight)
    assert state.m_in[0, 0, 1] > 0 and state.v_in[0, 0, 1] == 0
    delta, _ = step(jnp.zeros_like(grad), state, weight)
    np.testing.assert_array_equal(delta, 0)


def test_scale_by_pion_schedule_uses_current_count_before_increment():
    params = {"w": jnp.eye(3, dtype=jnp.float32)}
    grads = {"w": jnp.arange(9, dtype=jnp.float32).reshape(3, 3) / 10.0}
    tx = scale_by_pion(
        learning_rate=lambda count: jnp.where(count == 0, 0.0, 1.0),
        b1=0.0,
        b2=0.0,
    )
    state = tx.init(params)

    first_updates, state = tx.update(grads, state, params)
    second_updates, state = tx.update(grads, state, params)
    first_updates = cast(dict[str, jax.Array], first_updates)
    second_updates = cast(dict[str, jax.Array], second_updates)

    assert jnp.allclose(first_updates["w"], jnp.zeros_like(params["w"]))
    assert not jnp.allclose(second_updates["w"], jnp.zeros_like(params["w"]))


def test_scale_by_pion_heavy_ball_momentum_accumulator():
    params = {"w": jnp.eye(4, dtype=jnp.float32)}
    grad = jnp.arange(16, dtype=jnp.float32).reshape(4, 4) / 10.0
    grads = {"w": grad}
    tx = scale_by_pion(
        learning_rate=0.01,
        b1=0.5,
        b2=0.0,
        momentum_accumulator="heavy_ball",
    )
    _, state = tx.update(grads, tx.init(params), params)
    state = cast(ScaleByPionState, state)
    m_in = cast(dict[str, jax.Array], state.m_in)
    expected = grad - grad.T

    assert jnp.allclose(m_in["w"][0], expected)


def test_scale_by_pion_bf16_state():
    params = {"w": jnp.eye(4, dtype=jnp.float32)}
    grads = {"w": jnp.arange(16, dtype=jnp.float32).reshape(4, 4) / 10.0}
    tx = scale_by_pion(
        learning_rate=0.01,
        b1=0.0,
        b2=0.0,
        mu_dtype=jnp.bfloat16,
    )
    _, state = tx.update(grads, tx.init(params), params)
    state = cast(ScaleByPionState, state)
    m_in = cast(dict[str, jax.Array], state.m_in)
    v_in = cast(dict[str, jax.Array], state.v_in)
    m_out = cast(dict[str, jax.Array], state.m_out)
    v_out = cast(dict[str, jax.Array], state.v_out)

    assert m_in["w"].dtype == jnp.bfloat16
    assert v_in["w"].dtype == jnp.bfloat16
    assert m_out["w"].dtype == jnp.bfloat16
    assert v_out["w"].dtype == jnp.bfloat16


def test_scale_by_pion_rejects_direct_fallback_leaves():
    params = {
        "w": jnp.eye(4, dtype=jnp.float32),
        "b": jnp.ones((4,), dtype=jnp.float32),
    }
    grads = jax.tree.map(lambda x: jnp.ones_like(x) * 0.1, params)
    tx = scale_by_pion(learning_rate=0.01)

    with pytest.raises(ValueError, match="public `pion` wrapper"):
        tx.update(grads, tx.init(params), params)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"b1": -0.1},
        {"b1": 1.0},
        {"b2": -0.1},
        {"b2": 1.0},
        {"eps": 0.0},
        {"rms_constant": 0.0},
    ],
)
def test_scale_by_pion_rejects_invalid_static_parameters(kwargs):
    with pytest.raises(ValueError):
        scale_by_pion(learning_rate=0.01, **kwargs)


def test_pion_partitions_vectors_to_adam():
    params = {
        "w": jnp.eye(4, dtype=jnp.float32),
        "b": jnp.ones((4,), dtype=jnp.float32),
    }
    grads = jax.tree.map(lambda x: jnp.ones_like(x) * 0.1, params)
    tx = pion(learning_rate=0.01)
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = cast(dict[str, jax.Array], updates)
    assert updates["w"].shape == (4, 4)
    assert updates["b"].shape == (4,)
    assert jnp.all(jnp.isfinite(updates["w"]))
    assert jnp.all(jnp.isfinite(updates["b"]))


def test_rounded_moments_preserve_orthogonality_to_truncation_error():
    weight = jnp.eye(5)
    tx = pion(learning_rate=0.03, b2=0.991, mu_dtype=jnp.bfloat16)
    state = tx.init(weight)
    update = jax.jit(tx.update)
    for i in range(3):
        grad = jax.random.normal(jax.random.key(42 + i), weight.shape)
        delta, state = update(grad, state, weight)
        moved = np.asarray(weight + delta, dtype=np.float64)
        # Errors of a skew generator's quadratic exponential are fourth order.
        np.testing.assert_allclose(moved.T @ moved, np.eye(5), atol=5e-7, rtol=0)


def test_pion_custom_dimension_numbers_for_conv_kernel():
    params = {"kernel": jnp.ones((8, 3, 3, 4), dtype=jnp.float32)}
    grads = {"kernel": jnp.ones_like(params["kernel"]) * 0.01}
    specs = {
        "kernel": MatrixDimensionNumbers(
            reduction_axis=(1, 2, 3),
            output_axis=0,
        )
    }
    tx = pion(learning_rate=0.01, pion_weight_dimension_numbers=specs)
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = cast(dict[str, jax.Array], updates)
    assert updates["kernel"].shape == params["kernel"].shape


def test_alternating_pion_avoids_cancellation_near_repeated_singular_values():
    # The bilateral actions are almost opposite for this symmetric gradient.
    # A single right rotation must still move W and preserve its spectrum.
    weight = jnp.diag(jnp.array([1.0, 1.0001], jnp.float32))
    grad = jnp.array([[0.0, 1.0], [1.0, 0.0]], jnp.float32)
    lr = 1e-3
    tx = pion(learning_rate=lr, alternating=True)
    delta, _ = jax.jit(tx.update)(grad, tx.init(weight), weight)
    moved = np.asarray(weight + delta, np.float64)
    np.testing.assert_allclose(
        np.linalg.norm(delta), 0.2 * lr * np.sqrt(grad.size), rtol=2e-6
    )
    np.testing.assert_allclose(
        np.linalg.svd(moved, compute_uv=False), [1.0001, 1.0], rtol=2e-7
    )
