from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax.optim.psgd import (
    KronState,
    _batched_factor_seeds,
    _FactorSeeds,
    _norm_lower_bound_skh,
    _norm_lower_bound_spd,
    kron,
    precond_update_prob_schedule,
    scale_by_kron,
)
from tests._typing import as_array_dict


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
@pytest.mark.parametrize("kind", ["spd", "skh"])
def test_subspace_norm_estimates_match_spectral_reference(dtype, kind):
    matrix = jax.random.normal(jax.random.PRNGKey(7), (4, 4), dtype=dtype)
    matrix = matrix @ matrix.conj().T if kind == "spd" else matrix - matrix.conj().T
    estimate = _norm_lower_bound_spd if kind == "spd" else _norm_lower_bound_skh
    reference = float(jnp.linalg.norm(matrix, ord=2))

    def evaluate(matrix, key):
        return estimate(matrix, key, k=4, half_iters=3)

    for fn in (evaluate, jax.jit(evaluate)):
        actual = float(fn(matrix, jax.random.PRNGKey(2)))
        assert actual <= reference * (1 + 1e-6)
        assert actual == pytest.approx(reference, rel=1e-3)
        assert float(fn(jnp.zeros_like(matrix), jax.random.PRNGKey(2))) == 0.0


@pytest.mark.parametrize(
    ("mode", "impl"),
    [("Q0.5EQ1.5", None), ("EQ", None), ("Q0.5EQ1.5", "rbg"), ("QUAD", "unsafe_rbg")],
)
def test_batched_factor_seeds_equal_separate_draws(mode, impl):
    def expected_seeds(layer_key, Q, scanned):
        seeds = []
        for key, q in zip(jax.random.split(layer_key, len(Q)), Q, strict=True):
            if q.ndim - int(scanned) < 2:
                seeds.append(None)
                continue
            shape = (*q.shape[:-2], 32, q.shape[-1])
            dtype = jnp.complex64 if jnp.iscomplexobj(q) else jnp.float32
            geometry = None
            if mode != "EQ":
                key, geometry_key = jax.random.split(key)
                if mode != "QUAD":
                    geometry = jax.random.normal(geometry_key, shape, dtype)
            seeds.append(_FactorSeeds(jax.random.normal(key, shape, dtype), geometry))
        return seeds

    Qs = [
        [jnp.eye(4, dtype=jnp.float32), jnp.eye(3, dtype=jnp.float32)],
        None,
        [jnp.eye(5, dtype=jnp.float32), jnp.eye(3, dtype=jnp.float32)],
        [jnp.ones((5,), dtype=jnp.float32)],
        [jnp.eye(4, dtype=jnp.bfloat16), jnp.ones((3,), dtype=jnp.float32)],
        [jnp.ones((2, 3, 3), dtype=jnp.complex64), jnp.ones((2, 5))],
    ]
    scanned = [False] * (len(Qs) - 1) + [True]
    layer_keys = jax.random.split(jax.random.key(3, impl=impl), len(Qs))

    batched = _batched_factor_seeds(layer_keys, Qs, scanned, mode)

    for key, Q, seeds, scan in zip(layer_keys, Qs, batched, scanned, strict=True):
        if Q is None:
            assert seeds is None
            continue
        _assert_tree_exactly_equal(seeds, expected_seeds(key, Q, scan))


def _count_rng_ops(jaxpr):
    count = 0
    for eqn in jaxpr.eqns:
        count += eqn.primitive.name in ("random_bits", "random_split")
        for value in jax.tree.leaves(eqn.params, is_leaf=lambda v: hasattr(v, "jaxpr")):
            nested = getattr(value, "jaxpr", value)
            if hasattr(nested, "eqns"):
                count += _count_rng_ops(nested)
    return count


def test_kron_rng_program_is_shared_by_same_shape_layers():
    def rng_ops(leaf_count):
        params = {f"w{i}": jnp.ones((4, 3)) for i in range(leaf_count)}
        tx = scale_by_kron(preconditioner_update_probability=1.0)
        graph = jax.make_jaxpr(tx.update)(params, tx.init(params), params).jaxpr
        return _count_rng_ops(graph)

    assert rng_ops(8) == rng_ops(2) > 0


def _assert_tree_exactly_equal(actual, expected):
    actual_leaves, actual_structure = jax.tree.flatten(actual)
    expected_leaves, expected_structure = jax.tree.flatten(expected)

    assert actual_structure == expected_structure
    assert len(actual_leaves) == len(expected_leaves)
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
        assert jnp.array_equal(actual_leaf, expected_leaf)


@pytest.mark.parametrize(
    "dtype, magnitude",
    [(jnp.float16, 512.0), (jnp.bfloat16, 2.0**98), (jnp.float32, 2.0**-80)],
)
def test_lazy_kron_scale_uses_every_layer_before_narrowing(dtype, magnitude):
    # The dominant layer is not the first. Its fourth powers are outside the
    # input dtype's range in both directions.
    g = jnp.array([[1.0, -2.0], [3.0, 4.0], [-1.0, 1.0]], dtype=dtype) * magnitude
    damping = min(1e-9, magnitude)
    tx = scale_by_kron(
        scanned_layers=True, preconditioner_update_probability=0.0, damping=damping
    )
    delta, state = jax.jit(tx.update)(g, tx.init(g))
    grad = np.asarray(g, np.float64)
    fourth = np.max(np.mean(grad**4, axis=-1))
    scale = (fourth + damping**4) ** (-1 / 8)
    np.testing.assert_allclose(state.Qs_preconditioners[0], scale, rtol=2e-6)
    np.testing.assert_allclose(delta, grad * scale**2, rtol=3e-6)


@pytest.mark.parametrize("mode", ["Q0.5EQ1.5", "QUAD"])
def test_scanned_diagonal_kron_fits_each_complex_layer_and_clips_separately(mode):
    # Li's whitening update at Q=I uses each layer's real |g|², not a
    # depth-scaled target. Float32 epsilon noise affects only the last digits.
    g = jnp.array([[1 + 2j, 3 + 1j], [0.25j, -0.5]], dtype=jnp.complex64)
    tx = scale_by_kron(
        scanned_layers=True,
        lax_map_scanned_layers=True,
        preconditioner_update_probability=1.0,
        preconditioner_mode=mode,
        preconditioner_init_scale=1.0,
        preconditioner_lr=0.2,
        damping=0.0,
        grad_clip_max_amps=(1.0, 10.0),
    )
    delta, state = jax.jit(tx.update)(g, tx.init(g))
    grad = np.asarray(g, np.complex128)
    covariance = np.abs(grad) ** 2
    ell = np.max(covariance, axis=-1) + 1
    step = 0.2 * (covariance - 1) / ell[:, None]
    factors = (1 - step / 2) ** 2 if mode == "QUAD" else 1 - step
    preconditioned = grad * factors**2
    norms = np.sqrt(np.mean(np.abs(preconditioned) ** 2, axis=-1))
    expected = preconditioned / np.maximum(norms[:, None], 1)
    np.testing.assert_allclose(state.Ls_lipschitz[0], ell, rtol=2e-6)
    np.testing.assert_allclose(state.Qs_preconditioners[0], factors, rtol=2e-6)
    np.testing.assert_allclose(delta, expected, rtol=3e-6)


@pytest.mark.parametrize(
    "clip_mode,limit", [("global_rms", 0.1), ("per_tensor_rms", 10.0)]
)
def test_kron_rms_reduces_all_shards_and_global_skips_entry_clamp(clip_mode, limit):
    tx = scale_by_kron(
        b1=0,
        preconditioner_init_scale=1.0,
        preconditioner_update_probability=0.0,
        axis_name="devices",
        grad_clip_mode=clip_mode,
        grad_clip_max_amps=(1.0, limit),
    )

    def step(g):
        return tx.update(g, tx.init(g))[0]

    g = jnp.array([[0.0, 3.0], [4.0, 0.0]]) * 2.0**84
    updates = jax.jit(jax.vmap(step, axis_name="devices"))(g)
    np.testing.assert_allclose(updates, [[0.0, 1.2], [1.6, 0.0]], rtol=2e-6)


@pytest.mark.parametrize("mode,shape", [("Q0.5EQ1.5", (4, 2)), ("QUAD", (2, 9, 8))])
def test_scheduled_refits_preserve_dense_and_diagonal_bf16_factors(capsys, mode, shape):
    g = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
    tx = scale_by_kron(
        preconditioner_init_scale=np.float32(0.25),
        precond_dtype=jnp.bfloat16,
        preconditioner_mode=mode,
        scanned_layers=len(shape) == 3,
    )
    state = tx.init(g)
    assert capsys.readouterr().out == ""
    diagonal, dense = state.Qs_preconditioners
    np.testing.assert_array_equal(diagonal, np.full(shape[:-1], 0.5))
    expected = np.eye(shape[-1]) * 0.5
    np.testing.assert_array_equal(
        dense, np.broadcast_to(expected, (*shape[:-2], *expected.shape))
    )
    step = jax.jit(tx.update)
    for grad in (g, -0.25 * g):
        delta, state = step(grad, state)
        assert jnp.all(jnp.isfinite(delta))
        assert all(q.dtype == jnp.bfloat16 for q in state.Qs_preconditioners)
        if mode == "QUAD":
            dense = state.Qs_preconditioners[1]
            assert jnp.any(dense[..., 0, 1] != 0)
            np.testing.assert_array_equal(dense, dense.mT)


@pytest.mark.parametrize(
    "mode,clip",
    [("Q0.5EQ1.5", "per_tensor_rms"), ("EQ", "global_rms"), ("QUAD", "per_tensor_rms")],
)
@pytest.mark.parametrize(("damping", "first"), [(1e-9, 0.0), (0.0, 2.0**-120)])
def test_kron_clips_a_spike_after_small_gradients(mode, clip, damping, first):
    # The second signal exceeds FP32 even before squaring it. Compute the
    # limiting relative step in FP64, where the damping term is negligible.
    tx = scale_by_kron(
        b1=0,
        preconditioner_update_probability=lambda step: step > 1,
        preconditioner_mode=mode,
        grad_clip_mode=clip,
        damping=damping,
    )
    direction = np.array([1.0, -0.5, 0.25, 0.0], dtype=np.float64)
    g = jnp.asarray(direction * 2.0**120, jnp.float32)
    step = jax.jit(tx.update)
    _, state = step(jnp.full_like(g, first), tx.init(g))
    delta, updated = step(g, state)
    relative = direction**2
    gain = (1 - 0.05 * relative) ** 2 if mode == "QUAD" else 1 - 0.1 * relative
    projected = direction * gain**2
    expected = 2 * projected / np.sqrt(np.mean(projected**2))
    np.testing.assert_allclose(delta, expected, rtol=3e-6, atol=1e-7)
    np.testing.assert_allclose(
        updated.Qs_preconditioners[0], gain / np.sqrt(max(first, damping)), rtol=3e-6
    )
    assert updated.Ls_lipschitz[0] == np.finfo(np.float32).max


@pytest.mark.parametrize("mode", ["Q0.5EQ1.5", "QUAD", "EQ"])
def test_kron_whitening_is_invariant_to_powers_of_two_near_fp32_limits(mode):
    # With no additive damping the multiplicative noise and whitening
    # scale cancel. A scalar and a dense leaf exercise different contractions.
    tx = scale_by_kron(
        key=jax.random.key(9),
        preconditioner_mode=mode,
        preconditioner_update_probability=1.0,
        precond_update_precision="highest",
        precond_grads_precision="highest",
        damping=0.0,
        b1=0.0,
    )

    def step(multiplier):
        g = [multiplier, jnp.full((2, 2), multiplier)]
        return tx.update(g, tx.init(g))[0]

    values = jnp.array([1.0, 2.0**-120, 2.0**124, 2.0**127], jnp.float32)
    for result in jax.jit(jax.vmap(step))(values):
        assert jnp.linalg.norm(result[0]) > 0
        np.testing.assert_allclose(
            result, jnp.broadcast_to(result[0], result.shape), rtol=3e-6
        )


def test_kron_bounds_lazy_gain_before_the_first_projection():
    g = jnp.zeros(512, jnp.float32).at[0].set(2.0**-126)
    tx = scale_by_kron(
        b1=0, damping=0, preconditioner_update_probability=lambda n: n > 1
    )
    step = jax.jit(tx.update)
    delta, state = step(g, tx.init(g))
    np.testing.assert_array_equal(state.Qs_preconditioners[0], 2.0**63)
    np.testing.assert_array_equal(delta, np.eye(1, g.size)[0])
    # A full-scale second gradient saturates the bound, but the refit and
    # clipped direction remain representable after the relative step.
    delta, state = step(jnp.full_like(g, jnp.finfo(g.dtype).max), state)
    np.testing.assert_allclose(delta, 2.0, rtol=3e-6)
    np.testing.assert_allclose(state.Qs_preconditioners[0], 0.9 * 2.0**63, rtol=3e-6)
    assert state.Ls_lipschitz[0] == np.finfo(np.float32).max


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_inactive_raw_clip_preserves_kron_noise_and_factor_trajectory(dtype):
    gradient = jnp.array([[0.25, -2.0], [-1.0, 2.0]], dtype=dtype)

    def update(limit):
        tx = scale_by_kron(
            b1=0,
            preconditioner_init_scale=1.0,
            preconditioner_update_probability=1.0,
            raw_global_grad_clip=limit,
        )
        return jax.jit(tx.update)(gradient, tx.init(gradient), value=jnp.float32(0.3))

    _assert_tree_exactly_equal(update(100), update(None))


@pytest.mark.parametrize("damping", [0.0, 2.0**-80])
def test_kron_recovers_after_a_long_interval_without_signal(damping):
    tx = scale_by_kron(
        key=jax.random.key(9),
        b1=0,
        preconditioner_init_scale=1.0,
        preconditioner_update_probability=1.0,
        damping=damping,
    )
    spike = jnp.arange(1, 5, dtype=jnp.float32) * 2.0**66

    @jax.jit
    def run(state):
        def idle(_, s):
            return tx.update(jnp.zeros_like(spike), s)[1]

        return tx.update(spike, jax.lax.fori_loop(0, 512, idle, state))

    delta, state = run(tx.init(spike))
    for value in (delta, *state.Qs_preconditioners, *state.Ls_lipschitz):
        assert jnp.all(jnp.isfinite(value))
    assert jnp.all(delta > 0)
    np.testing.assert_allclose(jnp.mean(delta**2), 4.0, rtol=2e-6)


@pytest.mark.parametrize("grouped", [False, True])
def test_kron_balances_scanned_factors_independently(grouped):
    # A zero fit rate isolates the 1% balancing draw. Every pair starts
    # with product one, so balanced pairs have unit magnitude.
    g = jnp.zeros((1024, 2, 3), dtype=jnp.float32)
    grads = (g, jnp.zeros(4), g[:512]) if grouped else (g,)
    tx = scale_by_kron(
        key=jax.random.key(42),
        b1=0.0,
        scanned_layers=(True, False, True) if grouped else (True,),
        memory_save_mode="all_diag",
        preconditioner_update_probability=1.0,
        preconditioner_init_scale=1.0,
        preconditioner_lr=0.0,
    )
    state = tx.init(grads)
    factors = tuple(
        [2 * qs[0], 0.5 * qs[1]] if len(qs) == 2 else qs
        for qs in state.Qs_preconditioners
    )
    _, updated = jax.jit(tx.update)(grads, state._replace(Qs_preconditioners=factors))

    # The vector between the two scans consumes a draw, even though its
    # single factor cannot be rebalanced.
    step = jax.random.split(state.key)[0]
    refit = jax.random.split(step, 3)[2]
    refit = jax.random.split(jax.random.split(refit)[0])[0]
    key = jax.random.split(refit, 3)[1]
    count = 1024 + 1 + 512 if grouped else 1024
    chosen = jax.random.uniform(key, (count, 1), dtype=jnp.float32) < 0.01
    for i, mask in enumerate((chosen[:1024], chosen[1025:]) if grouped else (chosen,)):
        assert jnp.any(mask) and not jnp.all(mask)
        a, b = state.Qs_preconditioners[2 * i]
        left, right = updated.Qs_preconditioners[2 * i]
        np.testing.assert_array_equal(left, jnp.where(mask, a, 2 * a))
        np.testing.assert_array_equal(right, jnp.where(mask, b, 0.5 * b))
    if grouped:
        np.testing.assert_array_equal(updated.Qs_preconditioners[1][0], factors[1][0])


def test_kron_replicas_agree_on_refits_and_shared_normal_probes():
    # A conditional refit enters collectives. The predicate must be identical
    # across replicas even when other optimizer streams vary by process.
    def run(axis_name):
        tx = scale_by_kron(
            b1=0.0,
            preconditioner_update_probability=0.5,
            preconditioner_init_scale=1.0,
            axis_name=axis_name,
            preconditioner_mode="EQ",
            damping=0.05,
            key=jax.random.key(42),
        )
        g = jnp.arange(6, dtype=jnp.float32).reshape(2, 3) * 0.125

        def refit(key):
            state = tx.init(g)._replace(key=key)

            def step(s, _):
                delta, t = tx.update(g, s)
                return t, (delta, t.Qs_preconditioners[0])

            return jax.lax.scan(step, state, None, length=6)[1]

        return refit

    keys = jax.random.split(jax.random.key(1), 4)
    expected, factors = jax.jit(run(None))(keys[0])
    deltas, replicas = jax.jit(jax.vmap(run("replicas"), axis_name="replicas"))(keys)
    changed = np.any(np.diff(factors, axis=0) != 0, axis=(1, 2))
    assert changed.any() and not changed.all()
    for actual, reference in ((deltas, expected), (replicas, factors)):
        np.testing.assert_allclose(
            actual, np.broadcast_to(reference, actual.shape), rtol=2e-5, atol=1e-6
        )


def test_kron_refit_probability_holds_then_decays_to_the_floor():
    schedule = precond_update_prob_schedule(
        max_prob=0.75, min_prob=0.2, flat_start=10, decay=np.log(2.0)
    )
    np.testing.assert_allclose(
        jax.jit(schedule)(jnp.array([0, 10, 11, 12, 1000])),
        [0.75, 0.75, 0.375, 0.2, 0.2],
    )
    with pytest.raises(ValueError, match="min_prob"):
        precond_update_prob_schedule(min_prob=0.8, max_prob=0.7)


def test_kron_scheduled_decay_accepts_traced_prefix_and_array_masks():
    params = {"layer": {"x": jnp.ones((2, 2))}, "bias": jnp.array([-2.0, 3.0])}
    tx = kron(
        0.125,
        weight_decay=lambda t: 0.5 / (t + 1),
        weight_decay_mask=lambda p: {
            "layer": jnp.all(p["bias"] > 0),
            "bias": p["bias"] > 0,
        },
        preconditioner_init_scale=1.0,
        preconditioner_update_probability=0,
    )
    update = jax.jit(tx.update)
    state = tx.init(params)
    for t in range(2):
        delta, state = update(jax.tree.map(jnp.zeros_like, params), state, params)
        np.testing.assert_array_equal(delta["layer"]["x"], np.zeros((2, 2)))
        np.testing.assert_array_equal(delta["bias"], [0, -0.1875 / (t + 1)])


def test_scale_by_kron_magma_weight_decay_accepts_array_mask():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.zeros_like(params["w"])}
    mask = {"w": jnp.array([[True, False], [False, True]])}
    tx = scale_by_kron(
        b1=0.9,
        preconditioner_update_probability=0.0,
        grad_clip_max_amps=(1e9, 1e9),
        use_magma=True,
        magma_p=1.0,
        weight_decay=0.2,
        weight_decay_mask=mask,
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    assert jnp.all(updates["w"][mask["w"]] > 0)
    assert jnp.allclose(updates["w"][jnp.logical_not(mask["w"])], 0.0)


@pytest.mark.parametrize(
    "name,value,message",
    [
        ("preconditioner_mode", "typo", "preconditioner_mode"),
        ("preconditioner_lr", 1.0, "preconditioner_lr"),
        ("preconditioner_init_scale", 2.0**-64, "preconditioner_init_scale"),
        ("preconditioner_init_scale", 2.0**64, "preconditioner_init_scale"),
        ("max_skew_triangular", np.nan, "max_skew_triangular"),
        ("max_size_triangular", -1, "max_size_triangular"),
        ("precond_dtype", jnp.float16, "precond_dtype"),
        ("mu_dtype", jnp.int8, "moment storage"),
    ],
)
def test_kron_rejects_invalid_factor_configuration(name, value, message):
    with pytest.raises(ValueError, match=message):
        scale_by_kron(**{name: value})


def test_empty_kron_partition_keeps_the_same_loop_carry():
    tx = scale_by_kron()
    state = tx.init({})
    _, next_state = jax.jit(tx.update)({}, state)
    assert jax.tree.structure(next_state) == jax.tree.structure(state)


def test_kron_rejects_undefined_logical_tensors():
    with pytest.raises(ValueError, match="nonempty"):
        scale_by_kron().init(jnp.empty((2, 0)))
    with pytest.raises(ValueError, match="leading layer"):
        scale_by_kron(scanned_layers=True).init(jnp.array(1.0))


def test_scale_by_kron_requires_params_for_weight_decay():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.zeros_like(params["w"])}
    tx = scale_by_kron(
        b1=0.0,
        preconditioner_update_probability=0.0,
        grad_clip_max_amps=(1e9, 1e9),
        weight_decay=0.1,
    )

    with pytest.raises(ValueError, match=r"params.*scale_by_kron"):
        tx.update(grads, tx.init(params))


def test_scale_by_kron_rejects_negative_weight_decay():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.zeros_like(params["w"])}
    tx = scale_by_kron(
        b1=0.0,
        preconditioner_update_probability=0.0,
        grad_clip_max_amps=(1e9, 1e9),
        weight_decay=-0.1,
    )

    with pytest.raises(ValueError, match="nonnegative"):
        tx.update(grads, tx.init(params), params)


def test_scale_by_kron_handles_masked_first_leaf_when_updating_preconditioner():
    params = {
        "a": None,
        "w": jnp.ones((2, 2), dtype=jnp.float32),
    }
    grads = {
        "a": None,
        "w": jnp.ones_like(params["w"]),
    }
    tx = scale_by_kron(
        preconditioner_update_probability=1.0,
        grad_clip_max_amps=(1e9, 1e9),
    )

    updates, _ = tx.update(grads, tx.init(params), params)
    updates = cast(dict[str, object], updates)

    assert updates["a"] is None
    assert jnp.all(jnp.isfinite(cast(jax.Array, updates["w"])))


@pytest.mark.parametrize("jit_update", [False, True])
@pytest.mark.parametrize("use_optional_state", [False, True])
def test_scale_by_kron_strict_spike_skip_preserves_complete_state(
    jit_update, use_optional_state
):
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.full_like(params["w"], 4.0)}
    tx = scale_by_kron(
        b1=0.9,
        preconditioner_update_probability=1.0,
        raw_global_grad_clip=0.01,
        permissive_spike_protection=False,
        grad_clip_max_amps=(1e9, 1e9),
        track_lipschitz=use_optional_state,
        use_magma=use_optional_state,
        magma_p=1.0,
    )
    state0 = cast(KronState, tx.init(params))
    update = jax.jit(tx.update) if jit_update else tx.update
    updates, state1 = update(grads, state0, params)
    updates = as_array_dict(updates)
    state1 = cast(KronState, state1)

    assert jnp.array_equal(updates["w"], jnp.zeros_like(updates["w"]))
    _assert_tree_exactly_equal(state1, state0)


def test_scale_by_kron_accepted_first_step_commits_lazy_scale_state():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.full_like(params["w"], 4.0)}
    tx = scale_by_kron(
        b1=0.9,
        preconditioner_update_probability=0.0,
        raw_global_grad_clip=10.0,
        permissive_spike_protection=False,
        grad_clip_max_amps=(1e9, 1e9),
    )
    state0 = cast(KronState, tx.init(params))
    updates, state1 = tx.update(grads, state0, params)
    updates = as_array_dict(updates)
    state1 = cast(KronState, state1)

    assert jnp.all(jnp.isfinite(updates["w"]))
    assert not bool(state1.needs_scale_init)
    assert not jnp.array_equal(
        jax.tree.leaves(state1.Qs_preconditioners)[0],
        jax.tree.leaves(state0.Qs_preconditioners)[0],
    )


def test_scale_by_kron_permissive_early_spike_commits_state():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"])}
    tx = scale_by_kron(
        b1=0.9,
        preconditioner_update_probability=1.0,
        raw_global_grad_clip=0.01,
        permissive_spike_protection=True,
        grad_clip_max_amps=(1e9, 1e9),
    )
    state0 = cast(KronState, tx.init(params))
    updates, state1 = tx.update(grads, state0, params)
    updates = as_array_dict(updates)
    state1 = cast(KronState, state1)

    assert jnp.all(jnp.isfinite(updates["w"]))
    assert jnp.any(updates["w"] != 0)
    assert not bool(state1.needs_scale_init)
    assert int(state1.count) == int(state0.count) + 1


def test_scale_by_kron_magma_spike_skip_handles_masked_first_leaf():
    params = {
        "a": None,
        "w": jnp.ones((2, 2), dtype=jnp.float32),
    }
    grads = {
        "a": None,
        "w": jnp.ones_like(params["w"]),
    }
    tx = scale_by_kron(
        b1=0.9,
        preconditioner_update_probability=1.0,
        raw_global_grad_clip=0.01,
        permissive_spike_protection=False,
        grad_clip_max_amps=(1e9, 1e9),
        use_magma=True,
        magma_p=1.0,
    )

    state0 = cast(KronState, tx.init(params))
    updates, state = tx.update(grads, state0, params)
    updates = cast(dict[str, object], updates)
    state = cast(KronState, state)
    mu = cast(dict[str, object], state.mu)

    assert updates["a"] is None
    assert mu["a"] is None
    assert jnp.allclose(cast(jax.Array, updates["w"]), jnp.zeros((2, 2)))
    _assert_tree_exactly_equal(state, state0)
