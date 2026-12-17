from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax
import auxinax.optim.hyperball as hyperball_module
from auxinax import apply_updates
from auxinax.optim.hyperball import (
    HyperballState,
    adamw_hyperball,
    apply_hyperball,
    aurora_hyperball,
    hyperball_riemannian_aurora,
    kron_hyperball,
    muon_hyperball,
    prism_hyperball,
    riemannian_aurora_hyperball,
    rmnp_hyperball,
    scale_by_hyperball,
)
from tests._typing import ArrayDict, as_array_dict


@jax.tree_util.register_pytree_node_class
class CallableTree:
    def __init__(self, w, b):
        self.w = w
        self.b = b

    def __call__(self, *_args, **_kwargs):
        raise AssertionError("callable PyTree masks must not be invoked")

    def tree_flatten(self):
        return (self.w, self.b), None

    @classmethod
    def tree_unflatten(cls, _aux_data, children):
        return cls(*children)


def _params() -> ArrayDict:
    return {
        "w": jnp.arange(1, 17, dtype=jnp.float32).reshape(4, 4),
        "b": jnp.ones((4,), dtype=jnp.float32),
    }


def _grads() -> ArrayDict:
    return {
        "w": jnp.ones((4, 4), dtype=jnp.float32) * 0.1,
        "b": jnp.ones((4,), dtype=jnp.float32) * 0.1,
    }


def _assert_shapes_and_matrix_norm(
    updates: object, params: ArrayDict
) -> tuple[ArrayDict, ArrayDict]:
    updates = as_array_dict(updates)
    next_params = as_array_dict(apply_updates(params, updates, stochastic=False))

    assert "w" in updates
    assert "b" in updates
    assert updates["w"].shape == (4, 4)
    assert updates["b"].shape == (4,)
    assert jnp.allclose(jnp.linalg.norm(next_params["w"]), jnp.linalg.norm(params["w"]))

    return updates, next_params


def test_apply_hyperball_default_mask_preserves_matrix_only():
    params = _params()
    directions = _grads()
    tx = apply_hyperball(learning_rate=0.01)

    state = tx.init(params)
    updates, state = tx.update(directions, state, params)
    updates, next_params = _assert_shapes_and_matrix_norm(updates, params)

    state = cast(HyperballState, state)
    assert int(state.count) == 1
    assert jnp.allclose(updates["b"], -0.01 * directions["b"])
    assert not jnp.allclose(
        jnp.linalg.norm(next_params["b"]), jnp.linalg.norm(params["b"])
    )


def test_apply_hyperball_fallback_weight_decay_is_opt_in():
    params = {"b": jnp.ones((4,), dtype=jnp.float32) * 2.0}
    directions = {"b": jnp.ones((4,), dtype=jnp.float32) * 0.25}
    tx = apply_hyperball(
        learning_rate=0.1,
        weight_decay=0.5,
        hyperball_mask={"b": False},
        fallback_weight_decay=True,
    )

    state = tx.init(params)
    updates, state = tx.update(directions, state, params)
    updates = as_array_dict(updates)

    assert jnp.allclose(updates["b"], -0.1 * (directions["b"] + 0.5 * params["b"]))


def test_apply_hyperball_accepts_callable_pytree_masks():
    params = CallableTree(
        w=jnp.arange(1, 17, dtype=jnp.float32).reshape(4, 4),
        b=jnp.ones((4,), dtype=jnp.float32),
    )
    directions = CallableTree(
        w=jnp.ones((4, 4), dtype=jnp.float32) * 0.1,
        b=jnp.ones((4,), dtype=jnp.float32) * 0.25,
    )
    mask = CallableTree(w=True, b=False)
    tx = apply_hyperball(
        learning_rate=0.01,
        weight_decay=0.5,
        weight_decay_mask=mask,
        hyperball_mask=mask,
        fallback_weight_decay=True,
    )

    state = tx.init(cast(Any, params))
    updates, _ = tx.update(cast(Any, directions), state, cast(Any, params))
    updates = cast(CallableTree, updates)

    assert updates.w.shape == (4, 4)
    assert updates.b.shape == (4,)
    assert jnp.allclose(updates.b, -0.01 * directions.b)


def test_apply_hyperball_caution_uses_extra_grad_args():
    params = {"w": jnp.arange(1, 17, dtype=jnp.float32).reshape(4, 4)}
    directions = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    raw_grads = {"w": -jnp.ones((4, 4), dtype=jnp.float32)}
    tx = apply_hyperball(
        learning_rate=0.01,
        hyperball_mask={"w": True},
        caution=True,
    )

    state = tx.init(params)
    updates, state = tx.update(directions, state, params, grad=raw_grads)
    updates = as_array_dict(updates)

    assert jnp.allclose(updates["w"], jnp.zeros_like(params["w"]))


def test_apply_hyperball_requires_params():
    params = _params()
    tx = apply_hyperball(learning_rate=0.01)
    state = tx.init(params)

    with pytest.raises(ValueError, match="params"):
        tx.update(_grads(), state)


def test_apply_hyperball_rejects_nonpositive_eps():
    with pytest.raises(ValueError, match="eps"):
        apply_hyperball(learning_rate=0.01, eps=0.0)


def test_apply_hyperball_rejects_negative_weight_decay():
    with pytest.raises(ValueError, match=r"weight_decay.*nonnegative"):
        apply_hyperball(learning_rate=0.01, weight_decay=-0.1)


def test_kron_hyperball_accepts_extra_grad_args():
    params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    grads = {"w": jnp.ones((4, 4), dtype=jnp.float32) * 0.1}
    tx = kron_hyperball(
        learning_rate=0.01,
        preconditioner_update_probability=1.0,
        caution=True,
    )

    state = tx.init(params)
    updates, state = tx.update(grads, state, params, grad=grads)
    updates = as_array_dict(updates)

    assert updates["w"].shape == (4, 4)


@pytest.mark.parametrize(
    ("optimizer_fn", "kwargs"),
    [
        (adamw_hyperball, {"learning_rate": 0.01}),
        (
            kron_hyperball,
            {"learning_rate": 0.01, "preconditioner_update_probability": 1.0},
        ),
        (
            muon_hyperball,
            {
                "learning_rate": 0.01,
                "ns_iters": 2,
                "momentum_accumulator": "heavy_ball",
                "use_magma": True,
                "magma_p": 1.0,
            },
        ),
        (
            rmnp_hyperball,
            {"learning_rate": 0.01, "momentum_accumulator": "heavy_ball"},
        ),
        (
            prism_hyperball,
            {
                "learning_rate": 0.01,
                "ns_iters": 2,
                "preconditioning": "spectral",
                "momentum_accumulator": "heavy_ball",
            },
        ),
        (
            aurora_hyperball,
            {
                "learning_rate": 0.01,
                "polar_ns_iters": 2,
                "momentum_accumulator": "heavy_ball",
            },
        ),
        (
            riemannian_aurora_hyperball,
            {
                "learning_rate": 0.01,
                "outer_steps": 1,
                "cg_steps": 2,
                "retraction_steps": 1,
                "polar_ns_iters": 2,
                "momentum_accumulator": "heavy_ball",
            },
        ),
    ],
)
def test_hyperball_optimizer_wrappers(optimizer_fn, kwargs):
    params = _params()
    grads = _grads()
    tx = optimizer_fn(**kwargs)

    state = tx.init(params)
    updates, state = tx.update(grads, state, params)

    _assert_shapes_and_matrix_norm(updates, params)


def test_public_aliases():
    assert scale_by_hyperball is apply_hyperball
    assert hyperball_riemannian_aurora is riemannian_aurora_hyperball
    assert auxinax.apply_hyperball is apply_hyperball
    assert auxinax.scale_by_hyperball is apply_hyperball
    assert auxinax.hyperball_riemannian_aurora is riemannian_aurora_hyperball


@pytest.mark.parametrize(
    "optimizer_fn, kwargs",
    [
        pytest.param(muon_hyperball, {"ns_iters": 2}, id="muon"),
        pytest.param(rmnp_hyperball, {}, id="rmnp"),
    ],
)
def test_hyperball_routes_vectors_to_adam_fallback(optimizer_fn, kwargs):
    params = _params()
    grads = _grads()
    tx = optimizer_fn(
        **kwargs,
        learning_rate=0.01,
        fallback_weight_decay=True,
        weight_decay=0.1,
    )

    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates, next_params = _assert_shapes_and_matrix_norm(updates, params)

    assert not jnp.allclose(
        jnp.linalg.norm(next_params["b"]), jnp.linalg.norm(params["b"])
    )
    assert jnp.all(jnp.isfinite(updates["b"]))


@pytest.mark.parametrize(
    "optimizer_fn, kwargs",
    [
        pytest.param(muon_hyperball, {"ns_iters": 2}, id="muon"),
        pytest.param(rmnp_hyperball, {}, id="rmnp"),
    ],
)
def test_partitioned_hyperball_wrappers_project_with_global_norms(optimizer_fn, kwargs):
    params = {"w": jnp.arange(1.0, 9.0).reshape(2, 2, 2)}
    grads = {"w": jnp.asarray([[[1.0, 2.0], [3.0, 1.0]], [[2.0, 1.0], [1.0, 4.0]]])}
    tx = optimizer_fn(learning_rate=0.01, axis_name="devices", **kwargs)
    unprojected = optimizer_fn(
        learning_rate=0.01, hyperball_mask={"w": False}, **kwargs
    )

    def update_on_shard(p, g):
        updates, _ = tx.update(g, tx.init(p), p)
        return updates

    def unprojected_on_shard(p, g):
        updates, _ = unprojected.update(g, unprojected.init(p), p)
        return updates

    updates = jax.jit(jax.vmap(update_on_shard, axis_name="devices"))(params, grads)
    delta = jax.vmap(unprojected_on_shard)(params, grads)["w"]
    # Project all shards together onto the initial global sphere.
    radius = np.linalg.norm(params["w"])
    candidate = np.asarray(params["w"]) + 0.01 * radius * np.asarray(
        delta
    ) / np.linalg.norm(delta)
    expected = candidate * radius / np.linalg.norm(candidate)
    np.testing.assert_allclose(
        params["w"] + updates["w"], expected, rtol=1e-6, atol=1e-6
    )


def test_muon_hyperball_forwards_magma_axis_and_key_to_partition_branches(
    monkeypatch,
):
    captured_muon = {}
    captured_adam = {}
    shape_calls = []
    key = jax.random.PRNGKey(7)
    key_muon, key_adam = jax.random.split(key, 2)

    def fake_scale_by_muon(**kwargs):
        captured_muon.update(kwargs)
        return optax.identity()

    def fake_scale_by_adam(**kwargs):
        captured_adam.update(kwargs)
        return optax.identity()

    def fake_scale_by_shape(**kwargs):
        shape_calls.append(kwargs)
        return optax.identity()

    monkeypatch.setattr(
        hyperball_module.optax_muon, "scale_by_muon", fake_scale_by_muon
    )
    monkeypatch.setattr(
        hyperball_module.optax_muon, "scale_by_shape", fake_scale_by_shape
    )
    monkeypatch.setattr(hyperball_module, "scale_by_adam", fake_scale_by_adam)

    hyperball_module.muon_hyperball(
        learning_rate=0.01,
        ns_iters=2,
        consistent_rms=0.2,
        use_magma=True,
        magma_p=0.75,
        magma_tau=1.5,
        axis_name="devices",
        key=key,
    )

    assert captured_muon["use_magma"] is True
    assert captured_muon["shape_updates"] is True
    assert captured_muon["consistent_rms"] == 0.2
    assert captured_muon["magma_p"] == 0.75
    assert captured_muon["magma_tau"] == 1.5
    assert captured_muon["axis_name"] == "devices"
    assert jnp.array_equal(captured_muon["key"], key_muon)
    assert shape_calls == []
    assert captured_adam["use_magma"] is True
    assert captured_adam["magma_p"] == 0.75
    assert captured_adam["magma_tau"] == 1.5
    assert captured_adam["axis_name"] == "devices"
    assert jnp.array_equal(captured_adam["key"], key_adam)


@pytest.mark.parametrize(
    "optimizer_fn, kwargs",
    [
        pytest.param(prism_hyperball, {"ns_iters": 2}, id="prism"),
        pytest.param(aurora_hyperball, {"polar_ns_iters": 2}, id="aurora"),
    ],
)
@pytest.mark.parametrize("nesterov", [False, True], ids=["adam", "nadam"])
def test_hyperball_adam_fallback_matches_optax(optimizer_fn, kwargs, nesterov):
    params = _params()
    tx = optimizer_fn(learning_rate=0.01, nesterov=nesterov, **kwargs)
    reference = optax.adam(learning_rate=0.01, nesterov=nesterov)
    state = tx.init(params)
    reference_state = reference.init(params["b"])
    update = jax.jit(tx.update)

    for grad in (
        jnp.asarray([0.1, -0.2, 0.3, -0.4]),
        jnp.asarray([-0.3, 0.1, 0.2, 0.5]),
    ):
        grads = {"w": _grads()["w"], "b": grad}
        updates, state = update(grads, state, params)
        expected, reference_state = reference.update(grad, reference_state, params["b"])
        np.testing.assert_allclose(updates["b"], expected, rtol=1e-5, atol=1e-7)
        params = apply_updates(params, updates, stochastic=False)


def test_muon_hyperball_keeps_external_shape_scaling_without_magma(monkeypatch):
    captured_muon = {}
    shape_calls = []

    def fake_scale_by_muon(**kwargs):
        captured_muon.update(kwargs)
        return optax.identity()

    def fake_scale_by_shape(**kwargs):
        shape_calls.append(kwargs)
        return optax.identity()

    monkeypatch.setattr(
        hyperball_module.optax_muon, "scale_by_muon", fake_scale_by_muon
    )
    monkeypatch.setattr(
        hyperball_module.optax_muon, "scale_by_shape", fake_scale_by_shape
    )

    hyperball_module.muon_hyperball(
        learning_rate=0.01,
        ns_iters=2,
        consistent_rms=0.2,
        use_magma=False,
    )

    assert captured_muon["shape_updates"] is False
    assert captured_muon["consistent_rms"] == 0.2
    assert len(shape_calls) == 1
    assert shape_calls[0]["consistent_rms"] == 0.2


def test_stacked_layout_matches_independent_matrix_updates():
    w = jnp.arange(1.0, 49.0).reshape(2, 3, 2, 4)
    u = jnp.cos(w)
    spec = auxinax.MatrixDimensionNumbers(reduction_axis=1, output_axis=-1)
    tx = apply_hyperball(0.07, weight_dimension_numbers=spec)
    state = jax.jit(tx.init)(w)
    delta, _ = jax.jit(tx.update)(u, state, w)
    expected = np.empty_like(w)
    for i, k in np.ndindex(2, 2):
        p = np.asarray(w[i, :, k, :], dtype=np.float64)
        g = np.asarray(u[i, :, k, :], dtype=np.float64)
        radius = np.linalg.norm(p)
        c = p - 0.07 * radius * g / np.linalg.norm(g)
        expected[i, :, k, :] = radius * c / np.linalg.norm(c)
    np.testing.assert_allclose(w + delta, expected, rtol=2e-6)


@pytest.mark.parametrize("spatial", [(3,), (2, 3), (2, 2, 2)])
@pytest.mark.parametrize("packed", ["input", "output"])
def test_convolution_radii_follow_the_packed_groups(spatial, packed):
    shape = (*spatial, 4, 3) if packed == "input" else (*spatial, 3, 4)
    layout = auxinax.ConvLayout(
        input_axis=-2, output_axis=-1, groups=2, packed_axis=packed
    )
    p = jnp.arange(1.0, 1 + np.prod(shape)).reshape(shape)
    g = jnp.cos(p)
    tx = apply_hyperball(0.1, weight_dimension_numbers=layout)
    delta, _ = jax.jit(tx.update)(g, tx.init(p), p)
    axis = -2 if packed == "input" else -1
    for pi, gi, out in zip(
        np.split(np.asarray(p), 2, axis),
        np.split(np.asarray(g), 2, axis),
        np.split(np.asarray(p + delta), 2, axis),
        strict=True,
    ):
        radius = np.linalg.norm(pi)
        c = pi - 0.1 * radius * gi / np.linalg.norm(gi)
        np.testing.assert_allclose(
            out, c * radius / np.linalg.norm(c), rtol=2e-6, atol=2e-6
        )


def test_degenerate_spheres_and_fallback_setup():
    p = {"hidden": jnp.array([[1.0, 0.0], [0.0, 0.0]]), "adapter": jnp.zeros((2, 2))}
    selected = apply_hyperball(1.0, hyperball_mask={"hidden": True, "adapter": False})
    state = jax.jit(selected.init)(p)
    assert isinstance(state.init_norm["adapter"], optax.MaskedNode)
    auxinax.validate_hyperball_radii(state)
    delta, _ = jax.jit(selected.update)({**p, "adapter": jnp.ones((2, 2))}, state, p)
    np.testing.assert_array_equal(delta["hidden"], 0.0)
    np.testing.assert_array_equal(delta["adapter"], -1.0)
    with pytest.raises(ValueError, match="adapter"):
        auxinax.validate_hyperball_radii(apply_hyperball(0.1).init(p))


@pytest.mark.parametrize("radius,lr", [(1.0, 1e22), (2.0**80, 0.75), (2.0**-80, 0.75)])
def test_projection_preserves_radius_for_extreme_orthogonal_steps(radius, lr):
    w = jnp.array([[radius, 0.0]])
    g = jnp.array([[0.0, 2.0**90]])
    tx = apply_hyperball(lr)
    delta, _ = jax.jit(tx.update)(g, tx.init(w), w)
    expected = np.array([[1.0, -lr]]) / np.hypot(1.0, lr)
    np.testing.assert_allclose((w + delta) / radius, expected, atol=2e-7)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_projection_rounds_only_at_parameter_application(dtype):
    rng = np.random.default_rng(42)
    p = jnp.asarray(rng.normal(size=(64, 64)), dtype)
    g = jnp.asarray(rng.normal(size=p.shape), jnp.float32)
    tx = apply_hyperball(0.018)
    delta, _ = tx.update(g, tx.init(p), p)
    assert delta.dtype == jnp.float32
    w = p.astype(jnp.float32)
    r = jnp.linalg.norm(w)
    c = w - 0.018 * r * (g / jnp.linalg.norm(g))
    expected = (c * (r / jnp.linalg.norm(c))).astype(dtype)
    np.testing.assert_allclose(
        apply_updates(p, delta, stochastic=False).astype(jnp.float32),
        expected.astype(jnp.float32),
        rtol=float(jnp.finfo(dtype).eps),
    )


def test_adamh_captures_raw_gradient_and_uses_auxiliary_schedule():
    p = {"w": jnp.arange(1.0, 5.0).reshape(2, 2), "bias": jnp.ones(2)}
    tx = adamw_hyperball(
        0.03, caution=True, fallback_learning_rate=lambda t: 0.1 / (t + 1)
    )
    state = tx.init(p)
    mu = nu = np.zeros((2, 2), dtype=np.float64)
    for i, g in enumerate((jnp.ones((2, 2)), jnp.array([[-0.1, 1.0], [-0.3, 1.0]]))):
        grads = {"w": g, "bias": g[0]}
        d, state = tx.update(grads, state, p)
        grad = np.asarray(g, dtype=np.float64)
        mu = 0.9 * mu + 0.1 * grad
        nu = 0.999 * nu + 0.001 * grad**2
        v = (mu / (1 - 0.9 ** (i + 1))) / (np.sqrt(nu / (1 - 0.999 ** (i + 1))) + 1e-8)
        w = p["w"]
        u = np.where(np.signbit(v) == np.signbit(grad), v, 0.0)
        r = jnp.sqrt(30.0)
        c = w - 0.03 * r * u / jnp.linalg.norm(u)
        np.testing.assert_allclose(w + d["w"], c * r / jnp.linalg.norm(c), rtol=1e-6)
        np.testing.assert_allclose(d["bias"], -0.1 / (i + 1) * v[0], rtol=2e-6)
        p = apply_updates(p, d, stochastic=False)


@pytest.mark.skipif(jax.local_device_count() < 2, reason="requires two devices")
@pytest.mark.parametrize("magnitude", [1e30, 1e-13])
def test_cautious_projection_matches_dense_for_model_and_layer_shards(magnitude):
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    devices = jax.local_devices()
    layers = 2 if len(devices) >= 4 else 1
    mesh = Mesh(np.array(devices[: 2 * layers]).reshape(layers, 2), ("layer", "model"))
    s = P("layer", "model", None)
    w = jnp.arange(1.0, 33.0).reshape(2, 4, 4) * 0.1
    u = jnp.full_like(w, magnitude)
    g = jnp.broadcast_to(
        jnp.where(jnp.arange(4)[None, :] <= jnp.arange(4)[:, None], 1.0, -1.0), w.shape
    )

    def step(p, u, g, axis):
        tx = apply_hyperball(
            0.1,
            caution=True,
            axis_name=axis,
            weight_dimension_numbers=auxinax.MatrixDimensionNumbers(1, 2),
        )
        return tx.update(u, tx.init(p), p, grad=g)[0]

    split = jax.jit(
        jax.shard_map(
            lambda p, u, g: step(p, u, g, "model"),
            mesh=mesh,
            in_specs=(s, s, s),
            out_specs=s,
        )
    )(w, u, g)
    dense = step(w, u, g, None)
    np.testing.assert_allclose(split, dense, atol=2e-6)


@pytest.mark.skipif(jax.local_device_count() < 2, reason="requires two devices")
def test_scanned_muon_keeps_layer_sharded_radii_and_matches_separate_layers():
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.local_devices()
    m = 2 if len(devices) >= 4 else 1
    mesh = Mesh(np.array(devices[: 2 * m]).reshape((2, m)), ("layer", "model"))
    w = np.arange(1.0, 49.0, dtype=np.float32).reshape(4, 3, 4)
    g = np.sin(w)
    make = lambda spec: muon_hyperball(
        0.03, ns_iters=2, muon_weight_dimension_numbers=spec
    )
    independent = make(auxinax.MatrixDimensionNumbers())
    expected = np.stack(
        [
            independent.update(
                jnp.asarray(gi), independent.init(jnp.asarray(pi)), jnp.asarray(pi)
            )[0]
            for pi, gi in zip(w, g, strict=True)
        ]
    )
    tx = make(auxinax.MatrixDimensionNumbers(1, 2))
    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P("layer", None, "model"))
        p = jax.device_put(w, sharding)
        grad = jax.device_put(g, sharding)
        for init in (tx.init, jax.jit(tx.init)):
            state = init(p)
            radius = state[-1].init_norm
            assert radius.sharding.is_equivalent_to(
                NamedSharding(mesh, P("layer", None, None)), 3
            )
            np.testing.assert_allclose(
                np.asarray(radius).ravel(), np.linalg.norm(w, axis=(1, 2)), rtol=1e-6
            )
            delta, _ = jax.jit(tx.update)(grad, state, p)
            assert delta.sharding.is_equivalent_to(sharding, 3)
            np.testing.assert_allclose(delta, expected, rtol=2e-4, atol=2e-5)


def test_row_gain_experiment_preserves_initial_model_and_takes_tangent_step():
    from benchmarks.finetuning.hyperball import initialize, row_sphere

    weights = initialize(13, 8, False)
    factored = initialize(13, 8, True)
    for w, q, gain in zip(
        jax.tree.leaves(weights["hidden"]),
        jax.tree.leaves(factored["hidden"]),
        jax.tree.leaves(factored["gains"]),
        strict=True,
    ):
        np.testing.assert_allclose(q * gain, w, rtol=2e-6)
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, rtol=1e-6)

    # A full-rank gradient proportional to identity has a scalar polar polynomial.
    q = jnp.array([[0.6, 0.8], [-0.8, 0.6]])
    g = jnp.eye(2)
    tx = row_sphere(0.02)
    delta, _ = jax.jit(tx.update)(g, tx.init(q), q)
    z = 1 / np.sqrt(2.0)
    for _ in range(5):
        z = 3.4445 * z - 4.7750 * z**3 + 2.0315 * z**5
    u = 0.2 * np.sqrt(2.0) * z * np.eye(2)
    w = np.asarray(q)
    trial = w - 0.02 * (u - (u * w).sum(1, keepdims=True) * w)
    np.testing.assert_allclose(
        q + delta, trial / np.linalg.norm(trial, axis=1, keepdims=True), atol=2e-6
    )
