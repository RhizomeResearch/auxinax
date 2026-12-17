from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax import apply_updates
from auxinax.optim.dimension_numbers import MatrixDimensionNumbers
from auxinax.optim.trasmuon import ScaleByTrasMuonState, scale_by_trasmuon, trasmuon


def test_scale_by_trasmuon_calibrates_matrix_update_norm():
    params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    grads = {"w": jnp.arange(16, dtype=jnp.float32).reshape(4, 4) + 1.0}
    tx = scale_by_trasmuon(
        beta1=0.0,
        beta2=0.0,
        clip_beta=0.0,
        rms_constant=1.0,
        ns_iters=2,
    )
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = cast(dict[str, jax.Array], updates)

    assert isinstance(state, ScaleByTrasMuonState)
    # Small matrices skip column damping and allocate only the row statistics.
    assert state.clip_ema["w"] is None and state.energy_rms["w"] is None
    np.testing.assert_allclose(jnp.linalg.norm(updates["w"]), 4.0, rtol=1e-5)


@pytest.mark.parametrize("magnitude", [1.0, 2.0**100])
def test_trasmuon_uses_unscaled_energy_ratio_only_after_warmup(magnitude):
    # With one extreme outlier the lower median of squared column norms
    # stays at four, including when the largest energy exceeds FP32.
    g = jnp.ones((4, 8), jnp.float32).at[:, 0].set(4).at[:, 1].set(magnitude)
    tx = scale_by_trasmuon(
        beta1=0.0,
        beta2=0.0,
        clip_beta=0.0,
        clip_alpha=0.2,
        clip_min=0.0,
        trigger=3.0,
        warmup_steps=1,
        update_period=3,
        mix=0.0,
    )
    state = tx.init(g)
    update = jax.jit(tx.update)
    for count in (1, 2, 3):
        delta, state = update(g, state)
        assert jnp.all(jnp.isfinite(delta))
        expected = np.ones(8)
        if count == 3:
            expected[0] = 1 / (1 + 0.2 * np.log1p(16.0))
            if magnitude > 1:
                expected[1] = 1 / (1 + 0.2 * np.log1p(magnitude**2))
        np.testing.assert_allclose(state.clip_ema.ravel(), expected, rtol=2e-6)
        np.testing.assert_allclose(state.energy_rms, 1.0, rtol=2e-6)
        assert state.clip_average is None


def test_trasmuon_gate_history_uses_the_reference_denominator_at_tiny_rates():
    rates = [0.0, 1e-6, 1e-6, 2e-6, 1e-7]
    tx = scale_by_trasmuon(
        beta1=0.0,
        beta2=0.0,
        ns_iters=2,
        preconditioning="spectral",
        averaging_lr=jnp.asarray(rates).__getitem__,
    )
    grad = jnp.ones((4, 8), jnp.float32)
    state = tx.init(grad)
    update = jax.jit(tx.update)
    # With equal column energies no column is an outlier. Only averaging
    # changes the applied gate. Accumulate C_lr2 and S_lr2 as in TrasMuon.
    previous, numerator, denominator = 1.0, 0.0, 0.0
    for lr in rates:
        delta, state = update(grad, state)
        numerator += lr**2 * previous
        denominator += lr**2
        expected = numerator / (denominator + 1e-12) if denominator else 1.0
        previous = 0.7 + 0.3 * expected
        np.testing.assert_allclose(state.clip_average, expected, rtol=2e-6)
        np.testing.assert_allclose(delta, 0.2 * previous, rtol=2e-6)


def test_scale_by_trasmuon_heavy_ball_momentum_accumulator():
    params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"]) * 0.1}
    tx = scale_by_trasmuon(
        beta1=0.5,
        beta2=0.0,
        ns_iters=2,
        momentum_accumulator="heavy_ball",
    )
    state = tx.init(params)
    _, state = tx.update(grads, state, params)
    state = cast(ScaleByTrasMuonState, state)
    mu = cast(dict[str, jax.Array], state.mu)

    assert jnp.allclose(mu["w"], grads["w"])


def test_scale_by_trasmuon_rejects_direct_fallback_leaves():
    params = {
        "w": jnp.ones((2, 2), dtype=jnp.float32),
        "b": jnp.ones((2,), dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.ones_like, params)
    tx = scale_by_trasmuon(beta1=0.0, beta2=0.0, ns_iters=2)

    with pytest.raises(ValueError, match=r"scale_by_trasmuon.*matrix dimension specs"):
        tx.update(grads, tx.init(params), params)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beta1": -0.1},
        {"beta1": 1.0},
        {"beta2": -0.1},
        {"beta2": 1.0},
        {"eps": 0.0},
        {"ns_iters": 0},
        {"clip_alpha": -1.0},
        {"energy_beta": 1.0},
        {"clip_beta": -0.1},
        {"clip_min": 1.1},
        {"trigger": 0.0},
        {"update_period": 0},
        {"warmup_steps": -1},
        {"mix": 1.1},
        {"rms_constant": 0.0},
        {"update_period": 1.5},
        {"min_columns": 0},
    ],
)
def test_scale_by_trasmuon_rejects_invalid_clip_parameters(kwargs):
    with pytest.raises(ValueError):
        scale_by_trasmuon(**kwargs)


def test_scale_by_trasmuon_bf16_momentum_state():
    params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"]) * 0.1}
    tx = scale_by_trasmuon(
        beta1=0.0,
        beta2=0.0,
        ns_iters=2,
        mu_dtype=jnp.bfloat16,
    )
    _, state = tx.update(grads, tx.init(params), params)
    state = cast(ScaleByTrasMuonState, state)
    mu = cast(dict[str, jax.Array], state.mu)

    assert mu["w"].dtype == jnp.bfloat16


def test_trasmuon_partitions_vectors_to_adam():
    params = {
        "w": jnp.ones((4, 4), dtype=jnp.float32),
        "b": jnp.ones((4,), dtype=jnp.float32),
    }
    grads = jax.tree.map(lambda x: jnp.ones_like(x) * 0.1, params)
    tx = trasmuon(learning_rate=0.01, ns_iters=2)
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = cast(dict[str, jax.Array], updates)

    assert updates["w"].shape == (4, 4)
    assert updates["b"].shape == (4,)
    assert jnp.all(jnp.isfinite(updates["w"]))
    assert jnp.all(jnp.isfinite(updates["b"]))
    assert jnp.all(updates["w"] < 0.0)


def test_trasmuon_custom_dimension_numbers_for_conv_kernel():
    params = {"kernel": jnp.ones((8, 3, 3, 4), dtype=jnp.float32)}
    grads = {"kernel": jnp.ones_like(params["kernel"]) * 0.01}
    specs = {
        "kernel": MatrixDimensionNumbers(
            reduction_axis=(1, 2, 3),
            output_axis=0,
        )
    }
    tx = trasmuon(
        learning_rate=0.01,
        ns_iters=2,
        trasmuon_weight_dimension_numbers=specs,
    )
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = cast(dict[str, jax.Array], updates)

    assert updates["kernel"].shape == params["kernel"].shape
    assert jnp.all(jnp.isfinite(updates["kernel"]))


def test_trasmuon_applies_weight_decay_to_matrix_branch():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.zeros_like(params["w"])}
    tx = trasmuon(
        learning_rate=0.1,
        weight_decay=0.2,
        beta1=0.0,
        beta2=0.0,
        ns_iters=2,
    )
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    next_params = cast(
        dict[str, jax.Array], apply_updates(params, updates, stochastic=False)
    )

    assert jnp.all(next_params["w"] < params["w"])


def test_trasmuon_fallback_adam_inherits_weight_decay_by_default():
    params = {
        "w": jnp.ones((2, 2), dtype=jnp.float32),
        "b": jnp.ones((2,), dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.zeros_like, params)

    inherit_tx = trasmuon(
        learning_rate=1.0,
        weight_decay=0.2,
        beta1=0.0,
        beta2=0.0,
        ns_iters=2,
        weight_decay_mask={"w": False, "b": True},
    )
    override_tx = trasmuon(
        learning_rate=1.0,
        weight_decay=0.2,
        adam_weight_decay=0.0,
        beta1=0.0,
        beta2=0.0,
        ns_iters=2,
        weight_decay_mask={"w": False, "b": True},
    )

    inherit_updates, _ = inherit_tx.update(grads, inherit_tx.init(params), params)
    override_updates, _ = override_tx.update(grads, override_tx.init(params), params)
    inherit_updates = cast(dict[str, jax.Array], inherit_updates)
    override_updates = cast(dict[str, jax.Array], override_updates)

    assert jnp.allclose(inherit_updates["b"], -0.2 * params["b"])
    assert jnp.allclose(override_updates["b"], jnp.zeros_like(params["b"]))


def test_trasmuon_accepts_ordered_coeff_schedule():
    params = {"w": jnp.eye(4, dtype=jnp.float32)}
    grads = {"w": jnp.ones((4, 4), dtype=jnp.float32) * 0.1}
    coeffs = (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
    )
    tx = scale_by_trasmuon(
        beta1=0.0,
        beta2=0.0,
        ns_iters=2,
        ns_coeffs=coeffs,
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = cast(dict[str, jax.Array], updates)

    assert updates["w"].shape == params["w"].shape
    assert jnp.all(jnp.isfinite(updates["w"]))
