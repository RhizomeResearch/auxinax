import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax as ax
from auxinax.optim._matrix_runtime import (
    _clip_per_tensor_rms,
    apply_matrix_post_shape_lookahead,
    prepare_matrix_runtime_step,
)


def test_matrix_runtime_aux_leaves_bypass_shared_state_paths():
    masked = optax.MaskedNode()
    params = {"w": jnp.ones((2, 2)), "masked": masked, "none": None}
    tx = ax.scale_by_prism(
        b1=0.9,
        nesterov=True,
        bias_correction=True,
        mu_dtype=jnp.bfloat16,
        raw_global_grad_clip=0.5,
        use_magma=True,
        weight_decay=0.1,
        weight_decay_mask={"w": True, "masked": True, "none": True},
        grad_clip_max_amps=(0.25, 0.5),
        key=jax.random.key(0),
    )
    updates, state = tx.update(params, tx.init(params), params)
    for tree in (updates, state.mu, state.magma_s):
        assert tree["none"] is None
        assert isinstance(tree["masked"], optax.MaskedNode)
    assert jnp.all(jnp.isfinite(updates["w"]))


def _momentum_step(grads, accumulator, *, shape=True):
    return prepare_matrix_runtime_step(
        grads,
        count=jnp.int32(0),
        mu=jax.tree.map(jnp.zeros_like, grads),
        key=jax.random.key(0),
        beta=0.5,
        nesterov=shape,
        shape_nesterov=shape,
        bias_correction=shape,
        momentum_accumulator=accumulator,
        mu_dtype=jnp.float32,
        use_magma=False,
    )


@pytest.mark.parametrize(
    "factory", [ax.scale_by_prism, ax.scale_by_aurora, ax.scale_by_kron]
)
def test_matrix_clipping_rejects_invalid_thresholds_at_construction(factory):
    with pytest.raises(ValueError, match="raw_global_grad_clip"):
        factory(raw_global_grad_clip=0.0)
    for bound in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="grad_clip_max_amps"):
            factory(grad_clip_max_amps=(bound, 10.0))


def test_matrix_runtime_rejects_invalid_momentum_accumulator():
    with pytest.raises(ValueError, match="momentum_accumulator"):
        _momentum_step(jnp.ones(2), "bad")


@pytest.mark.parametrize(
    "accumulator,mu,target", [("ema", 1.0, 8.0 / 3.0), ("heavy_ball", 2.0, 3.0)]
)
def test_bias_corrected_nesterov_uses_the_next_momentum_count(accumulator, mu, target):
    grads = {"w": jnp.full((2, 2), 2.0)}
    runtime = _momentum_step(grads, accumulator)
    np.testing.assert_allclose(runtime.mu_f32["w"], mu)
    np.testing.assert_allclose(runtime.target_for_shape["w"], target, rtol=2e-7)


def test_matrix_runtime_post_shape_lookahead_uses_effective_updates():
    grads = {"w": jnp.full((2, 2), 2.0)}
    looked_ahead = apply_matrix_post_shape_lookahead(
        {"w": jnp.full((2, 2), 10.0)},
        _momentum_step(grads, "ema", shape=False),
        beta=0.5,
        nesterov=True,
        shape_nesterov=False,
        momentum_accumulator="ema",
    )
    np.testing.assert_allclose(looked_ahead["w"], 6.0)


def test_scheduled_matrix_decay_uses_pre_increment_count_and_array_mask():
    params = {"w": jnp.ones((2, 2))}
    grads = jax.tree.map(jnp.zeros_like, params)
    tx = ax.scale_by_prism(
        b1=0.0,
        nesterov=False,
        weight_decay=lambda count: jnp.where(count == 0, 0.2, 0.9),
        weight_decay_mask={"w": jnp.eye(2, dtype=bool)},
        grad_clip_max_amps=None,
    )
    state = tx.init(params)
    with pytest.raises(ValueError, match=r"params.*weight_decay"):
        tx.update(grads, state)
    for rate in (0.2, 0.9):
        updates, state = tx.update(grads, state, params)
        np.testing.assert_allclose(updates["w"], np.eye(2) * rate)


def test_global_clip_precedes_momentum_and_includes_all_shards():
    tx = ax.scale_by_prism(
        b1=0.0, nesterov=False, raw_global_grad_clip=1.0, axis_name="model"
    )

    def step(g):
        _, state = tx.update(g, tx.init(g), g)
        return state.mu

    grads = jnp.array([[[3.0, 0.0]], [[0.0, 4.0]]])
    clipped = jax.jit(jax.vmap(step, axis_name="model"))(grads)
    np.testing.assert_allclose(clipped, grads / 5.0)


@pytest.mark.parametrize(
    "dtype, magnitude",
    [(jnp.float16, 512.0), (jnp.bfloat16, 2.0**110), (jnp.float32, 2.0**-100)],
)
def test_per_tensor_clip_bounds_rms_then_elements(dtype, magnitude):
    direction = jnp.array([3.0, 4.0], dtype=dtype) * magnitude
    bound = min(1.0, magnitude)
    actual = jax.jit(lambda u: _clip_per_tensor_rms(u, bound, bound))(direction)
    np.testing.assert_allclose(
        actual, np.minimum([3.0, 4.0] / np.sqrt(12.5), 1.0) * bound, rtol=2e-6
    )


@pytest.mark.parametrize(
    "factory, options",
    [
        (ax.prism, {"use_magma": True}),
        (ax.aurora_hyperball, {"caution": True, "fallback_weight_decay": True}),
        (
            ax.kron,
            {"preconditioner_update_probability": lambda i: jnp.where(i < 2, 1.0, 0.5)},
        ),
        (ax.soda_prism, {"total_steps": 40}),
        (
            ax.schedule_free_kron,
            {"total_steps": 40, "preconditioner_update_probability": 0.25},
        ),
    ],
)
def test_rejected_spike_preserves_partitions_decay_clocks_and_keys(factory, options):
    params = {"w": jnp.eye(2), "bias": jnp.ones(2)}
    tx = factory(
        0.1,
        raw_global_grad_clip=1.0,
        permissive_spike_protection="preconditioner_update_probability" in options,
        **options,
        **({} if factory is ax.soda_prism else {"weight_decay": 0.1}),
    )
    step = jax.jit(tx.update)
    small = jax.tree.map(lambda p: p * 0.1, params)
    accepted, state = step(small, tx.init(params), params)
    params = optax.apply_updates(params, accepted)
    # The matrix alone is below the threshold. Only the fallback branch spikes.
    for value in (10.0, jnp.nan, jnp.inf):
        spike = {**small, "bias": jnp.full((2,), value)}
        delta, after = step(spike, state, params)
        for leaf in jax.tree.leaves(delta):
            np.testing.assert_array_equal(leaf, 0.0)
        assert jax.tree.structure(state) == jax.tree.structure(after)
        for old, new in zip(
            jax.tree.leaves(state), jax.tree.leaves(after), strict=True
        ):
            assert jnp.array_equal(old, new)
