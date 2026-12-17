import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax.optim.adam import adamw
from auxinax.optim.aurora import aurora, scale_by_aurora
from auxinax.optim.magma import apply_magma_internal
from auxinax.optim.muon import muon
from auxinax.optim.prism import prism, scale_by_prism
from auxinax.optim.psgd import kron, scale_by_kron
from tests._typing import as_array_dict


@pytest.mark.parametrize(
    "make_tx, kwargs",
    [
        (adamw, {}),
        (muon, {}),
        (prism, {}),
        (aurora, {"polar_ns_iters": 2}),
        (kron, {"preconditioner_lr": 0.0, "preconditioner_init_scale": 1.0}),
    ],
)
def test_magma_scales_the_full_optimizer_update_including_decay(make_tx, kwargs):
    params = {"w": jnp.array([[1.0, -2.0], [3.0, 0.5]])}
    grad = {"w": jnp.array([[0.3, 0.1], [-0.5, 0.4]])}

    def first_update(use_magma):
        tx = make_tx(
            learning_rate=0.01,
            weight_decay=0.2,
            use_magma=use_magma,
            magma_p=1.0,
            **kwargs,
        )
        updates, _ = tx.update(grad, tx.init(params), params)
        return updates["w"]

    # On the first step, the updated first moment is collinear with the gradient.
    score = 0.9 * 0.5 + 0.1 / (1 + np.exp(-0.5))
    np.testing.assert_allclose(
        first_update(True), score * first_update(False), rtol=2e-5, atol=1e-8
    )


def test_magma_complex_leaves_use_real_hermitian_alignment():
    raw_gradients = {"w": jnp.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex64)}
    first_moments = {"w": jnp.array([2.0 - 1.0j, 1.0 + 0.5j], dtype=jnp.complex64)}
    base_updates = {"w": jnp.ones((2,), dtype=jnp.complex64)}
    magma_s = {"w": jnp.array(0.5, dtype=jnp.float32)}

    updates, next_s = apply_magma_internal(
        raw_gradients,
        first_moments,
        base_updates,
        magma_s,
        key=jnp.array([0, 0], dtype=jnp.uint32),
        p=1.0,
    )
    updates = as_array_dict(updates)
    next_s = as_array_dict(next_s)

    assert updates["w"].dtype == jnp.complex64
    assert next_s["w"].dtype == jnp.float32
    g, m = np.asarray(raw_gradients["w"]), np.asarray(first_moments["w"])
    cosine = np.vdot(g, m).real / (np.linalg.norm(g) * np.linalg.norm(m))
    score = 0.45 + 0.1 / (1 + np.exp(-cosine / 2))
    np.testing.assert_allclose(next_s["w"], score, atol=1e-7)
    np.testing.assert_allclose(updates["w"], score, atol=1e-7)


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg", "unsafe_rbg"])
def test_magma_draws_each_block_mask_from_its_own_key(impl):
    key = jax.random.key(42, impl=impl)
    leaves = tuple(jnp.ones((2,)) for _ in range(12))
    scores = tuple(jnp.float32(0.5) for _ in leaves)
    updates, _ = jax.jit(apply_magma_internal)(leaves, leaves, leaves, scores, key)
    expected = [jax.random.bernoulli(k) for k in jax.random.split(key, len(leaves))]
    np.testing.assert_array_equal(
        jnp.stack(updates) != 0, np.repeat(np.array(expected)[:, None], 2, axis=1)
    )


def test_magma_rejects_mismatched_input_trees():
    with pytest.raises(ValueError, match=r"first_moments.*raw_gradients"):
        apply_magma_internal(
            raw_gradients={"w": jnp.ones((2,), dtype=jnp.float32)},
            first_moments={
                "w": jnp.ones((2,), dtype=jnp.float32),
                "b": jnp.ones((2,), dtype=jnp.float32),
            },
            base_updates={"w": jnp.ones((2,), dtype=jnp.float32)},
            magma_s_prev={"w": jnp.array(0.5, dtype=jnp.float32)},
            key=jnp.array([0, 0], dtype=jnp.uint32),
        )


@pytest.mark.parametrize(
    "dtype, magnitude",
    [(jnp.float32, 1e-24), (jnp.bfloat16, 3e38), (jnp.float16, 1e-5)],
)
def test_magma_alignment_uses_the_direction_at_any_gradient_scale(dtype, magnitude):
    g = jnp.array([magnitude, -magnitude], dtype)
    for moment, cosine in ((-g, -1.0), (g, 1.0), (jnp.zeros_like(g), 0.0)):
        delta, score = jax.jit(apply_magma_internal)(
            g, moment, jnp.ones_like(g), jnp.float32(0.5), jax.random.key(42), p=1.0
        )
        expected = 0.45 + 0.1 / (1 + np.exp(-cosine / 2))
        np.testing.assert_allclose(score, expected, atol=1e-7)
        assert delta.dtype == dtype
        np.testing.assert_allclose(
            delta.astype(jnp.float32), expected, rtol=float(jnp.finfo(dtype).eps)
        )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_magma_adamw_accepts_low_precision_gradients_and_fp32_moments(dtype):
    p = jnp.array([[0.5, 1.0], [-0.75, 0.25]], dtype)
    g = jnp.array([[0.25, -0.5], [0.75, -1.0]], dtype)
    tx = adamw(
        0.01, use_magma=True, magma_p=1.0, mu_dtype=jnp.float32, weight_decay=0.1
    )
    step = jax.jit(tx.update)
    delta, state = step(g, tx.init(p), p)
    score = 0.45 + 0.1 / (1 + np.exp(-0.5))
    expected = (
        -0.01
        * score
        * (np.sign(np.asarray(g, np.float32)) + 0.1 * np.asarray(p, np.float32))
    )
    assert state[0].mu.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(delta, np.float32),
        expected,
        rtol=max(1e-5, float(jnp.finfo(dtype).eps)),
    )


def test_magma_alignment_gradient_matches_the_cosine_derivative():
    g = jnp.array([[1.0, -0.5], [0.2, 0.3]])
    m = jnp.array([[0.3, 0.5], [-0.6, 0.1]])

    def score(grad):
        return apply_magma_internal(
            grad, m, grad, jnp.float32(0.5), jax.random.key(1), p=1.0
        )[1]

    norm_g, norm_m = jnp.linalg.norm(g), jnp.linalg.norm(m)
    cosine = jnp.vdot(g, m) / (norm_g * norm_m)
    sigmoid = jax.nn.sigmoid(cosine / 2)
    expected = (
        0.05
        * sigmoid
        * (1 - sigmoid)
        * (m / (norm_g * norm_m) - cosine * g / norm_g**2)
    )
    np.testing.assert_allclose(jax.jit(jax.grad(score))(g), expected, atol=1e-8)


@pytest.mark.parametrize("make_tx", [scale_by_aurora, scale_by_prism, scale_by_kron])
def test_magma_enabled_transforms_validate_probability(make_tx):
    with pytest.raises(ValueError, match="magma_p"):
        make_tx(use_magma=True, magma_p=-0.1)


@pytest.mark.parametrize("tau", [0.0, float("nan"), float("inf")])
def test_magma_rejects_nonfinite_or_zero_temperature(tau):
    with pytest.raises(ValueError, match="magma_tau"):
        adamw(learning_rate=1e-3, use_magma=True, magma_tau=tau)
