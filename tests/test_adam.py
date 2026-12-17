import json
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from auxinax import (
    Blockwise8Codec,
    CompandedCodec,
    StateCodec,
    adamw8,
    adamw_hyperball,
    apply_hyperball,
    apply_updates,
    cautious_preconditioner,
)
from auxinax.optim.adam import ScaleByAdamState, adamw, scale_by_adam
from auxinax.optim.hyperball import _chain_hyperball
from tests._typing import as_array_dict


def _assert_tree_allclose(left, right, *, atol=1e-6):
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left),
        jax.tree.leaves(right),
        strict=True,
    ):
        assert jnp.allclose(left_leaf, right_leaf, atol=atol)


def test_first_adam_direction_is_independent_of_moment_storage():
    params = {"w": jnp.ones((2, 2))}
    grads = {"w": jnp.array([[0.1, -0.5], [0.0, 3.0]], dtype=jnp.float16)}
    g = np.asarray(grads["w"], np.float64)
    expected = g / (np.abs(g) + 1e-8)
    for tx in (
        scale_by_adam(),
        scale_by_adam(leaf_storage={"w": jnp.float32}),
        scale_by_adam(mu_dtype=CompandedCodec(min_size=1, group_size=2)),
    ):
        updates, _ = jax.jit(tx.update)(grads, tx.init(params), params)
        direction = as_array_dict(updates)["w"]
        assert direction.shape == (2, 2) and direction.dtype == jnp.float32
        np.testing.assert_allclose(direction, expected, rtol=2e-7)


@pytest.mark.parametrize("beta", [0.999, 1.0 - 1e-9])
def test_constant_gradient_cancels_both_adam_bias_factors(beta):
    gx = jnp.array([0.75, -1.5], jnp.float32)
    tx = scale_by_adam(b1=beta, b2=beta, eps=1e-4)
    state = tx.init(gx)
    update = jax.jit(tx.update)
    for _ in range(4):
        direction, state = update(gx, state)
        np.testing.assert_allclose(direction, gx / (jnp.abs(gx) + 1e-4), rtol=5e-7)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.complex64])
def test_adam_retains_representable_weighted_variance(dtype):
    g = jnp.asarray([2.0**66, -(2.0**65)], dtype)
    if dtype == jnp.complex64:
        g *= 0.6 + 0.8j
    tx = scale_by_adam()
    update, state = jax.jit(tx.update)(g, tx.init(g))
    reference = np.asarray(g, np.complex128)
    np.testing.assert_allclose(state.nu, 0.001 * np.abs(reference) ** 2, rtol=3e-7)
    np.testing.assert_allclose(update, reference / np.abs(reference), rtol=3e-7)


@pytest.mark.parametrize(
    ("storage", "small"),
    [
        pytest.param(CompandedCodec(min_size=1), 0.0013, id="companded"),
        pytest.param(Blockwise8Codec(block_size=32, min_size=1), 1e-4, id="blockwise"),
        pytest.param(jnp.float16, 0.0013, id="fp16"),
    ],
)
def test_adam_restarts_only_coordinates_that_lost_their_variance(storage, small):
    # The spike erases its neighbours' variance codes, but leaves momentum.
    tx = scale_by_adam(mu_dtype=storage)
    step = jax.jit(tx.update)
    zero = jnp.zeros(32)
    state = tx.init(zero)
    for spike in (0.0, 1.0):
        _, state = step(zero.at[:3].set(jnp.array([spike, small, small])), state)
    m, v = state.mu, state.nu
    if isinstance(storage, StateCodec):
        m, v = storage.decode_leaf(m, role="mu"), storage.decode_leaf(v, role="nu")
    assert m[1] > 0 and v[1] == 0
    direction, _ = step(zero.at[2].set(small), state)

    # Retain bias correction at the real step number and all fresh gradients.
    expected_m = np.array([0.09, 0, 0.1 * small]) / (1 - 0.9**3)
    expected_v = np.array([0.000999, 0, 0.001 * small**2]) / (1 - 0.999**3)
    np.testing.assert_allclose(
        direction[:3], expected_m / (np.sqrt(expected_v) + 1e-8), rtol=0.01
    )


def test_compressed_momentum_keeps_nonfinite_values_and_instant_variance_history():
    zero = jnp.zeros(1)
    tx = scale_by_adam(mu_dtype=jnp.float16)
    state = tx.init(zero)._replace(mu=jnp.asarray([jnp.nan], jnp.float16))
    direction, _ = tx.update(zero, state)
    assert jnp.isnan(direction[0])

    # With b2=0 a zero second moment records only the last gradient.
    tx = scale_by_adam(mu_dtype=jnp.float16, b2=0.0)
    state = tx.init(zero)
    for grad in (jnp.ones(1), zero, jnp.ones(1)):
        direction, state = tx.update(grad, state)
    expected = (0.9 * float(np.float16(0.9 * np.float16(0.1))) + 0.1) / (1 - 0.9**3)
    np.testing.assert_allclose(direction, expected, rtol=1e-6)


def test_scale_by_adam_matches_optax_direction():
    params = {"w": jnp.array([1.0, -2.0], dtype=jnp.float32)}
    grads = {"w": jnp.array([0.1, -0.2], dtype=jnp.float32)}
    auxinax_tx = scale_by_adam(b1=0.9, b2=0.999, eps=1e-8)
    optax_tx = optax.scale_by_adam(b1=0.9, b2=0.999, eps=1e-8)
    auxinax_state = auxinax_tx.init(params)
    optax_state = optax_tx.init(params)

    for _ in range(3):
        auxinax_updates, auxinax_state = auxinax_tx.update(
            grads,
            auxinax_state,
            params,
        )
        optax_updates, optax_state = optax_tx.update(grads, optax_state, params)
        _assert_tree_allclose(auxinax_updates, optax_updates)


@pytest.mark.parametrize("compressed", [False, True])
def test_adamw_multiplies_weight_decay_in_fp32(compressed):
    params = {
        "w": jnp.array([1e-4, 0.01, 1, 200], jnp.float16),
        "v": jnp.array([1e-4, 0.01, 1, 200], jnp.bfloat16),
        "b": jnp.ones((2, 2)),
    }
    grads = jax.tree.map(jnp.zeros_like, params)
    if compressed:
        tx = adamw8(
            learning_rate=0.01,
            min_size=1,
            block_size=4,
            weight_decay=lambda t: jnp.where(t == 0, 1e-4, 2e-4),
            weight_decay_mask={"w": True, "v": True, "b": False},
        )
    else:
        tx = adamw(learning_rate=0.01)
    for step in (tx.update, jax.jit(tx.update)):
        state = tx.init(params)
        for i in range(2 if compressed else 1):
            updates, state = step(grads, state, params)
            updates = as_array_dict(updates)
            for name, p in params.items():
                decay = 0 if compressed and name == "b" else (i + 1) * 1e-4
                expected = -0.01 * decay * np.asarray(p, dtype=np.float64)
                np.testing.assert_allclose(updates[name], expected, rtol=2e-7, atol=0)


@pytest.mark.parametrize("explicit_key", (False, True))
def test_adamw_reinit_after_donated_state_uses_fresh_key(explicit_key):
    params = {"w": jnp.asarray([1.0, -1.0])}
    grads = jax.tree.map(jnp.ones_like, params)
    kwargs = {"key": jax.random.PRNGKey(123)} if explicit_key else {}
    tx = adamw(learning_rate=1e-3, **kwargs)
    state1 = tx.init(params)

    def step(params, state):
        _, new_state = tx.update(grads, state, params)
        return new_state

    step = jax.jit(step, donate_argnums=(1,))
    state1_after = step(params, state1)
    jax.tree.map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else None,
        state1_after,
    )

    state2 = jax.device_put(tx.init(params))
    jax.tree.map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else None,
        state2,
    )


def test_adamw_matches_optax_masked_decoupled_weight_decay():
    params = {
        "w": jnp.array([1.0, -2.0], dtype=jnp.float32),
        "b": jnp.array([0.5], dtype=jnp.float32),
    }
    grads = {
        "w": jnp.array([0.1, -0.2], dtype=jnp.float32),
        "b": jnp.array([0.0], dtype=jnp.float32),
    }
    mask = {"w": True, "b": False}
    kwargs = {
        "learning_rate": 0.01,
        "b1": 0.9,
        "b2": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.1,
    }
    auxinax_tx = adamw(**kwargs, weight_decay_mask=mask)
    optax_tx = optax.adamw(**kwargs, mask=mask)
    auxinax_state = auxinax_tx.init(params)
    optax_state = optax_tx.init(params)

    for _ in range(3):
        auxinax_updates, auxinax_state = auxinax_tx.update(
            grads,
            auxinax_state,
            params,
        )
        optax_updates, optax_state = optax_tx.update(grads, optax_state, params)
        _assert_tree_allclose(auxinax_updates, optax_updates)
        params = apply_updates(params, auxinax_updates, stochastic=False)


def test_adamw_magma_applies_weight_decay_before_masking():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.zeros_like(params["w"])}
    tx = adamw(
        learning_rate=1.0,
        weight_decay=0.2,
        use_magma=True,
        magma_p=0.0,
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    assert jnp.allclose(updates["w"], jnp.zeros_like(updates["w"]))


def test_scale_by_adam_weight_decay_accepts_array_mask():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.zeros_like(params["w"])}
    mask = {"w": jnp.array([[True, False], [False, True]])}
    tx = scale_by_adam(
        b1=0.0,
        b2=0.0,
        weight_decay=0.2,
        weight_decay_mask=mask,
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    expected = jnp.array([[0.2, 0.0], [0.0, 0.2]], dtype=jnp.float32)
    assert jnp.allclose(updates["w"], expected)


def test_scale_by_adam_preserves_non_bf16_state_dtype():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"]) * 0.1}
    tx = scale_by_adam(mu_dtype=jnp.float16)
    _, state = tx.update(grads, tx.init(params), params)
    state = cast(ScaleByAdamState, state)
    mu = as_array_dict(state.mu)
    nu = as_array_dict(state.nu)

    assert mu["w"].dtype == jnp.float16
    assert nu["w"].dtype == jnp.float16


def test_scale_by_adam_preserves_complex_first_moment_and_real_second_moment():
    params = {"w": jnp.ones((2,), dtype=jnp.complex64)}
    grads = {"w": jnp.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex64)}
    tx = scale_by_adam(b1=0.0, b2=0.0, eps=1e-8)

    initial = cast(ScaleByAdamState, tx.init(params))
    assert as_array_dict(initial.nu)["w"].dtype == jnp.float32
    updates, state = tx.update(grads, initial, params)
    state = cast(ScaleByAdamState, state)
    updates = as_array_dict(updates)
    mu = as_array_dict(state.mu)
    nu = as_array_dict(state.nu)

    assert updates["w"].dtype == jnp.complex64
    assert mu["w"].dtype == jnp.complex64
    assert nu["w"].dtype == jnp.float32
    assert jnp.allclose(mu["w"], grads["w"])
    assert jnp.allclose(nu["w"], jnp.array([5.0, 25.0], dtype=jnp.float32))


def test_scale_by_adam_complex_ignores_real_bf16_state_dtype_for_first_moment():
    params = {"w": jnp.ones((2,), dtype=jnp.complex64)}
    grads = {"w": jnp.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex64)}
    tx = scale_by_adam(b1=0.0, b2=0.0, mu_dtype=jnp.bfloat16)

    _, state = tx.update(grads, tx.init(params), params)
    state = cast(ScaleByAdamState, state)
    mu = as_array_dict(state.mu)
    nu = as_array_dict(state.nu)

    assert mu["w"].dtype == jnp.complex64
    assert nu["w"].dtype == jnp.bfloat16


def test_scale_by_adam_complex_mu_dtype_keeps_second_moment_real():
    params = {"w": jnp.ones((2,), dtype=jnp.complex64)}
    grads = {"w": jnp.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex64)}
    tx = scale_by_adam(b1=0.0, b2=0.0, mu_dtype=jnp.complex64)

    _, state = tx.update(grads, tx.init(params), params)
    state = cast(ScaleByAdamState, state)
    mu = as_array_dict(state.mu)
    nu = as_array_dict(state.nu)

    assert mu["w"].dtype == jnp.complex64
    assert nu["w"].dtype == jnp.float32
    assert jnp.allclose(nu["w"], jnp.array([5.0, 25.0], dtype=jnp.float32))


def test_adamw_rejects_negative_weight_decay():
    with pytest.raises(ValueError, match="nonnegative"):
        adamw(learning_rate=0.01, weight_decay=-0.1)


def test_scale_by_adam_requires_params_for_weight_decay():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = jax.tree.map(jnp.zeros_like, params)
    tx = scale_by_adam(weight_decay=0.1)

    with pytest.raises(ValueError, match=r"params.*scale_by_adam"):
        tx.update(grads, tx.init(params))


def test_scale_by_adam_validates_magma_args():
    with pytest.raises(ValueError, match="magma_p"):
        scale_by_adam(use_magma=True, magma_p=1.1)
    with pytest.raises(ValueError, match="magma_tau"):
        scale_by_adam(use_magma=True, magma_tau=0.0)


def _fixed_direction_tx(direction):
    return optax.GradientTransformation(
        init=lambda params: (),
        update=lambda updates, state, params=None: (direction, state),
    )


def test_cautious_preconditioner_mask_modes_and_prefix_subtrees():
    ref = json.loads(
        (Path(__file__).parent / "reference" / "cautious.json").read_text()
    )
    step0 = ref["steps"][0]
    grad_vec = jnp.asarray(step0["grad"], dtype=jnp.float32)
    dir_vec = jnp.asarray(step0["direction"], dtype=jnp.float32)
    expected_vec = jnp.asarray(step0["result"], dtype=jnp.float32)

    params = {
        "active": {"w1": jnp.ones_like(grad_vec), "w2": jnp.ones_like(grad_vec)},
        "skip_bool": {"s": jnp.ones_like(grad_vec)},
        "skip_np": jnp.ones_like(grad_vec),
        "skip_none": jnp.ones_like(grad_vec),
        "skip_masked": jnp.ones_like(grad_vec),
        "aux": None,
    }
    grads = {
        "active": {"w1": grad_vec, "w2": grad_vec},
        "skip_bool": {"s": grad_vec},
        "skip_np": grad_vec,
        "skip_none": grad_vec,
        "skip_masked": grad_vec,
        "aux": None,
    }
    directions = {
        "active": {"w1": dir_vec, "w2": dir_vec},
        "skip_bool": {"s": dir_vec},
        "skip_np": dir_vec,
        "skip_none": dir_vec,
        "skip_masked": dir_vec,
        "aux": None,
    }
    mask = {
        "active": True,
        "skip_bool": False,
        "skip_np": np.bool_(False),
        "skip_none": None,
        "skip_masked": optax.MaskedNode(),
        "aux": None,
    }
    tx = cautious_preconditioner(_fixed_direction_tx(directions), mask=mask)
    out, _ = tx.update(grads, tx.init(params), params)
    out = cast(dict, out)
    np.testing.assert_allclose(out["active"]["w1"], expected_vec, atol=1e-6)
    np.testing.assert_allclose(out["active"]["w2"], expected_vec, atol=1e-6)
    np.testing.assert_array_equal(out["skip_bool"]["s"], dir_vec)
    np.testing.assert_array_equal(out["skip_np"], dir_vec)
    np.testing.assert_array_equal(out["skip_none"], dir_vec)
    np.testing.assert_array_equal(out["skip_masked"], dir_vec)
    assert out["aux"] is None

    # Default mask=None masks every active leaf.
    unmasked_tx = cautious_preconditioner(_fixed_direction_tx(directions))
    unmasked_out, _ = unmasked_tx.update(grads, unmasked_tx.init(params), params)
    unmasked_out = cast(dict, unmasked_out)
    np.testing.assert_allclose(unmasked_out["skip_bool"]["s"], expected_vec, atol=1e-6)
    assert unmasked_out["aux"] is None

    # Callable mask returning root None skips the entire tree without error.
    root_none_tx = cautious_preconditioner(
        _fixed_direction_tx(directions),
        mask=lambda p: None,
    )
    root_none_out, _ = root_none_tx.update(grads, root_none_tx.init(params), params)
    root_none_out = cast(dict, root_none_out)
    np.testing.assert_array_equal(root_none_out["active"]["w1"], dir_vec)


def test_cautious_preconditioner_static_false_emits_no_collectives():
    params = {"w": jnp.ones((4,), dtype=jnp.float32)}
    grads = {"w": jnp.array([1.0, -1.0, 2.0, -2.0], dtype=jnp.float32)}
    directions = {"w": jnp.array([1.0, 1.0, -1.0, -1.0], dtype=jnp.float32)}
    for flag in (False, np.bool_(False)):
        tx = cautious_preconditioner(
            _fixed_direction_tx(directions),
            partition_axis_names="unbound_tp_axis",
            mask={"w": flag},
        )
        state = tx.init(params)
        # If any dist_reduce collective ran, tracing outside shard_map would fail.
        jaxpr = jax.make_jaxpr(
            lambda g, _tx=tx, _st=state: _tx.update(g, _st, params)[0]
        )(grads)
        primitives = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
        assert "psum" not in primitives
        assert "pmean" not in primitives


def test_cautious_preconditioner_traced_0d_bool_mask_and_validation():
    ref = json.loads(
        (Path(__file__).parent / "reference" / "cautious.json").read_text()
    )
    grad_vec = jnp.asarray(ref["steps"][0]["grad"], dtype=jnp.float32)
    dir_vec = jnp.asarray(ref["steps"][0]["direction"], dtype=jnp.float32)
    expected_vec = jnp.asarray(ref["steps"][0]["result"], dtype=jnp.float32)

    params = {"w": jnp.ones_like(grad_vec), "aux": None}
    grads = {"w": grad_vec, "aux": None}
    directions = {"w": dir_vec, "aux": None}

    @jax.jit
    def run(flag):
        tx = cautious_preconditioner(
            _fixed_direction_tx(directions),
            mask=flag,
        )
        out, _ = tx.update(grads, tx.init(params), params)
        return out

    on = run(jnp.asarray(True))
    off = run(jnp.asarray(False))
    np.testing.assert_allclose(on["w"], expected_vec, atol=1e-6)
    np.testing.assert_array_equal(off["w"], dir_vec)
    assert on["aux"] is None and off["aux"] is None

    # Callable mask returning mixed static bool, traced 0-D bool, MaskedNode, and None
    # on nested tuples of length 2 and 3 under jit.
    tuple_params = (
        jnp.ones_like(grad_vec),
        (jnp.ones_like(grad_vec), jnp.ones_like(grad_vec)),
        (jnp.ones_like(grad_vec), jnp.ones_like(grad_vec)),
    )
    tuple_grads = (grad_vec, (grad_vec, grad_vec), (grad_vec, grad_vec))
    tuple_dirs = (dir_vec, (dir_vec, dir_vec), (dir_vec, dir_vec))

    @jax.jit
    def run_nested(flag):
        tx = cautious_preconditioner(
            _fixed_direction_tx(tuple_dirs),
            mask=lambda _p: (True, (flag, optax.MaskedNode()), None),
        )
        out, _ = tx.update(tuple_grads, tx.init(tuple_params), tuple_params)
        return out

    nested_on = run_nested(jnp.asarray(True))
    nested_off = run_nested(jnp.asarray(False))
    np.testing.assert_allclose(nested_on[0], expected_vec, atol=1e-6)
    np.testing.assert_allclose(nested_on[1][0], expected_vec, atol=1e-6)
    np.testing.assert_array_equal(nested_off[1][0], dir_vec)
    np.testing.assert_array_equal(nested_on[1][1], dir_vec)
    np.testing.assert_array_equal(nested_on[2][0], dir_vec)
    np.testing.assert_array_equal(nested_on[2][1], dir_vec)

    # Callable mask with params=None raises ValueError.
    callable_tx = cautious_preconditioner(
        _fixed_direction_tx(directions),
        mask=lambda p: {"w": True, "aux": None},
    )
    with pytest.raises(ValueError, match="callable mask requires"):
        callable_tx.update(grads, callable_tx.init(params), params=None)

    # Non-boolean / non-scalar mask leaves raise ValueError.
    for bad_mask in (
        {"w": 1, "aux": None},
        {"w": "yes", "aux": None},
        {"w": jnp.array([True]), "aux": None},
        {"w": jnp.array(1.0), "aux": None},
    ):
        bad_tx = cautious_preconditioner(_fixed_direction_tx(directions), mask=bad_mask)
        with pytest.raises(ValueError, match="mask leaves"):
            bad_tx.update(grads, bad_tx.init(params), params)

    # Complex updates and complex directions are rejected at update time.
    real_params = {"w": jnp.ones((2,), dtype=jnp.float32)}
    complex_grads = {"w": jnp.array([1.0 + 1.0j, 2.0 - 1.0j], dtype=jnp.complex64)}
    c_tx = cautious_preconditioner(scale_by_adam())
    with pytest.raises(ValueError, match="complex"):
        c_tx.update(complex_grads, c_tx.init(real_params), real_params)

    complex_dir_tx = cautious_preconditioner(scale_by_adam(mu_dtype=jnp.complex64))
    with pytest.raises(ValueError, match="complex"):
        complex_dir_tx.update(
            {"w": jnp.ones((2,), dtype=jnp.float32)},
            complex_dir_tx.init(real_params),
            real_params,
        )


def test_adamw_caution_matches_reference_and_validates_arguments():
    params = {"w": jnp.array([1.0, -2.0, 0.5, -0.5, 2.0, -1.0], dtype=jnp.float32)}
    grads_seq = [
        {"w": jnp.array([1.0, -3.0, 1.0, 2.0, -1.0, -1.0], dtype=jnp.float32)},
        {"w": jnp.array([-0.5, 2.0, 1.0, -1.0, -0.5, 3.0], dtype=jnp.float32)},
        {"w": jnp.array([0.0, -0.0, 0.2, -0.4, 1.5, -0.2], dtype=jnp.float32)},
    ]
    c_tx = adamw(
        learning_rate=0.05, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.1, caution=True
    )
    ref_tx = optax.chain(
        cautious_preconditioner(scale_by_adam(b1=0.9, b2=0.999, eps=1e-8)),
        optax.add_decayed_weights(0.1),
        optax.scale_by_learning_rate(0.05),
    )
    c_state = c_tx.init(params)
    ref_state = ref_tx.init(params)
    assert isinstance(c_state[0], ScaleByAdamState)
    for g in grads_seq:
        c_u, c_state = c_tx.update(g, c_state, params)
        r_u, ref_state = ref_tx.update(g, ref_state, params)
        _assert_tree_allclose(c_u, r_u, atol=1e-7)
        params = apply_updates(params, c_u, stochastic=False)

    with pytest.raises(TypeError, match="caution must be a bool"):
        adamw(learning_rate=1e-3, caution=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_magma"):
        adamw(learning_rate=1e-3, caution=True, use_magma=True)
    with pytest.raises(ValueError, match="partition_axis_names"):
        adamw(learning_rate=1e-3, caution=True, axis_name="tp")
    with pytest.raises(ValueError, match="partition_axis_names"):
        adamw(learning_rate=1e-3, caution=False, partition_axis_names="tp")
    with pytest.raises(ValueError, match="complex mu_dtype"):
        adamw(learning_rate=1e-3, caution=True, mu_dtype=jnp.complex64)
    with pytest.raises(ValueError, match="complex"):
        c_tx.init({"w": jnp.ones((2,), dtype=jnp.complex64)})


def test_adamw_hyperball_caution_applies_single_hyperball_mask():
    params = {
        "w": jnp.arange(1.0, 17.0, dtype=jnp.float32).reshape(4, 4),
        "b": jnp.array([1.0, -1.0, 2.0, -2.0], dtype=jnp.float32),
    }
    g1 = {
        "w": jnp.full((4, 4), 10.0, dtype=jnp.float32),
        "b": jnp.array([10.0, -10.0, 10.0, -10.0], dtype=jnp.float32),
    }
    g2 = {
        "w": jnp.array(
            [
                [-1.0, 1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0, -1.0],
            ],
            dtype=jnp.float32,
        ),
        "b": jnp.array([-1.0, -1.0, 1.0, 1.0], dtype=jnp.float32),
    }

    hb_tx = adamw_hyperball(learning_rate=0.05, caution=True)
    # Single tangent-space masking: uncautious scale_by_adam + cautious apply_hyperball.
    ref_tx = _chain_hyperball(
        True,
        scale_by_adam(),
        apply_hyperball(learning_rate=0.05, caution=True),
    )
    # Double-masking reference: cautious inner adam + cautious apply_hyperball
    # squares the size/accepted amplification on unnormalized fallback leaves.
    double_tx = _chain_hyperball(
        True,
        cautious_preconditioner(scale_by_adam()),
        apply_hyperball(learning_rate=0.05, caution=True),
    )
    s_hb = hb_tx.init(params)
    s_ref = ref_tx.init(params)
    s_dbl = double_tx.init(params)
    p_hb = p_ref = p_dbl = params
    for g in (g1, g2):
        u_hb, s_hb = hb_tx.update(g, s_hb, p_hb)
        u_ref, s_ref = ref_tx.update(g, s_ref, p_ref)
        u_dbl, s_dbl = double_tx.update(g, s_dbl, p_dbl)
        _assert_tree_allclose(u_hb, u_ref, atol=1e-7)
        p_hb = apply_updates(p_hb, u_hb, stochastic=False)
        p_ref = apply_updates(p_ref, u_ref, stochastic=False)
        p_dbl = apply_updates(p_dbl, u_dbl, stochastic=False)
    assert not jnp.allclose(as_array_dict(u_hb)["b"], as_array_dict(u_dbl)["b"])
