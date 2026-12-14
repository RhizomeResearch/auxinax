import inspect
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax
import pytest
from optax._src import base

import auxinax
import auxinax.schedules.schedulefree as schedulefree_module
from auxinax import apply_updates, schedules
from auxinax.optim.dimension_numbers import MatrixDimensionNumbers
from auxinax.schedules.schedulefree import (
    ScheduleFreeState,
    schedule_free,
    schedule_free_adam,
    schedule_free_aurora,
    schedule_free_eval_params,
    schedule_free_kron,
    schedule_free_prism,
)
from tests._typing import as_array_dict


def test_schedule_free():
    params = {"w": jnp.ones((2, 2))}
    grads = {"w": jnp.ones((2, 2)) * 0.1}
    base_opt = optax.sgd(0.01)
    tx = schedule_free(base_opt, learning_rate=0.01)
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = as_array_dict(updates)
    assert "w" in updates

    eval_params = schedule_free_eval_params(state, params)
    eval_params = as_array_dict(eval_params)
    assert "w" in eval_params


@pytest.mark.parametrize("jit_update", [False, True])
def test_schedule_free_preserves_implicit_anchor_dtypes_and_zero_updates(jit_update):
    params = {
        "bf16": jnp.asarray([1.0], dtype=jnp.bfloat16),
        "fp32": jnp.asarray([1.001], dtype=jnp.float32),
        "none": None,
    }
    grads = jax.tree.map(
        lambda x: jnp.zeros_like(x) if x is not None else None,
        params,
        is_leaf=lambda x: x is None,
    )
    tx = schedule_free(optax.set_to_zero(), learning_rate=0.01)
    state = tx.init(params)

    assert state.z["bf16"].dtype == params["bf16"].dtype
    assert state.z["fp32"].dtype == params["fp32"].dtype
    assert state.z["none"] is None

    update_fn = jax.jit(tx.update) if jit_update else tx.update
    updates, _ = update_fn(grads, state, params)

    assert updates["bf16"].dtype == params["bf16"].dtype
    assert updates["fp32"].dtype == params["fp32"].dtype
    assert jnp.array_equal(updates["bf16"], jnp.zeros_like(params["bf16"]))
    assert jnp.array_equal(updates["fp32"], jnp.zeros_like(params["fp32"]))
    assert updates["none"] is None


def test_schedule_free_explicit_state_dtype_applies_to_every_anchor_leaf():
    params = {
        "bf16": jnp.asarray([1.0], dtype=jnp.bfloat16),
        "fp32": jnp.asarray([1.001], dtype=jnp.float32),
        "none": None,
    }
    tx = schedule_free(
        optax.set_to_zero(),
        learning_rate=0.01,
        state_dtype=jnp.bfloat16,
    )

    state = tx.init(params)

    assert state.z["bf16"].dtype == jnp.bfloat16
    assert state.z["fp32"].dtype == jnp.bfloat16
    assert state.z["none"] is None


def test_schedule_free_mixed_dtypes_remain_finite_across_two_updates():
    params = {
        "bf16": jnp.asarray([1.0], dtype=jnp.bfloat16),
        "fp32": jnp.asarray([1.0], dtype=jnp.float32),
    }
    grads = {
        "bf16": jnp.asarray([0.125], dtype=jnp.bfloat16),
        "fp32": jnp.asarray([0.125], dtype=jnp.float32),
    }
    tx = schedule_free(optax.scale(-0.125), learning_rate=0.01)
    state = tx.init(params)

    for _ in range(2):
        updates, state = tx.update(grads, state, params)
        for name, param in params.items():
            assert updates[name].dtype == param.dtype
            assert jnp.all(jnp.isfinite(updates[name]))
        params = apply_updates(params, updates, stochastic=False)


def test_schedule_free_implicit_fp32_state_matches_explicit_fp32_reference():
    params = {"w": jnp.asarray([1.001], dtype=jnp.float32)}
    grads = {"w": jnp.asarray([0.125], dtype=jnp.float32)}
    implicit_tx = schedule_free(optax.scale(-0.125), learning_rate=0.01)
    explicit_tx = schedule_free(
        optax.scale(-0.125),
        learning_rate=0.01,
        state_dtype=jnp.float32,
    )
    implicit_state = implicit_tx.init(params)
    explicit_state = explicit_tx.init(params)
    implicit_params = params
    explicit_params = params

    for _ in range(2):
        implicit_updates, implicit_state = implicit_tx.update(
            grads, implicit_state, implicit_params
        )
        explicit_updates, explicit_state = explicit_tx.update(
            grads, explicit_state, explicit_params
        )
        assert jnp.array_equal(implicit_updates["w"], explicit_updates["w"])
        implicit_params = apply_updates(
            implicit_params, implicit_updates, stochastic=False
        )
        explicit_params = apply_updates(
            explicit_params, explicit_updates, stochastic=False
        )


def test_schedule_free_adam_forwards_eps_root():
    # On the first step the iterate moves along the Adam direction
    # g / (sqrt(g**2 + eps_root) + eps): 3 / 5 of the default with g = 3.
    params = {"w": jnp.ones((2,), dtype=jnp.float32)}
    grads = {"w": jnp.full((2,), 3.0, dtype=jnp.float32)}
    steps = []
    for eps_root in (0.0, 16.0):
        tx = schedules.schedule_free_adam(
            0.1,
            total_steps=10,
            warmup_fraction=0.0,
            decay_fraction=0.0,
            eps_root=eps_root,
        )
        updates, _ = tx.update(grads, tx.init(params), params)
        steps.append(as_array_dict(updates)["w"])

    assert jnp.all(steps[0] != 0.0)
    assert jnp.allclose(steps[1] / steps[0], 3.0 / 5.0, rtol=1e-5)


def test_public_schedule_free_exports():
    assert auxinax.schedule_free is schedule_free
    assert schedules.schedule_free is schedule_free
    assert "schedule_free" in schedules.__all__
    assert "schedule_free_adam" in schedulefree_module.__all__
    assert "ScheduleFreeState" in schedulefree_module.__all__


def test_schedule_free_plain_base_optimizer_ignores_extra_args():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    tx = schedule_free(optax.sgd(0.01), learning_rate=0.01)

    updates, _ = tx.update(grads, tx.init(params), params, batch_stats={})
    updates = as_array_dict(updates)

    assert updates["w"].shape == params["w"].shape


def test_schedule_free_requires_params_on_update():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    tx = schedule_free(optax.sgd(0.01), learning_rate=0.01)

    with pytest.raises(ValueError, match=r"params.*schedule_free"):
        tx.update(grads, tx.init(params))


def test_schedule_free_does_not_swallow_base_optimizer_type_errors():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones((2, 2), dtype=jnp.float32)}

    def init_fn(params):
        del params
        return base.EmptyState()

    def update_fn(updates, state, params=None, **extra_args):
        del updates, state, params, extra_args
        raise TypeError("inner optimizer bug")

    tx = schedule_free(
        base.GradientTransformationExtraArgs(init_fn, update_fn),
        learning_rate=0.01,
    )

    with pytest.raises(TypeError, match="inner optimizer bug"):
        tx.update(grads, tx.init(params), params)


def test_schedule_free_does_not_swallow_two_arg_schedule_type_errors():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones((2, 2), dtype=jnp.float32)}

    def bad_schedule(count, params):
        del count, params
        raise TypeError("schedule bug")

    tx = schedule_free(optax.sgd(0.01), learning_rate=bad_schedule)

    with pytest.raises(TypeError, match="schedule bug"):
        tx.update(grads, tx.init(params), params)


def test_schedule_free_rejects_array_valued_learning_rate_leaves():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"])}

    def array_lr(count, params):
        del count, params
        return {"w": jnp.ones((2, 2), dtype=jnp.float32)}

    tx = schedule_free(optax.sgd(0.01), learning_rate=array_lr)

    with pytest.raises(ValueError, match="scalar"):
        tx.update(grads, tx.init(params), params)


def test_schedule_free_prism():
    params = {"w": jnp.ones((4, 4))}
    grads = {"w": jnp.ones((4, 4)) * 0.1}
    tx = schedule_free_prism(learning_rate=0.01, total_steps=100)
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = as_array_dict(updates)
    assert "w" in updates


def test_schedule_free_wrappers_forward_key_to_outer_state():
    params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    key = jax.random.PRNGKey(123)

    for make_tx in (
        lambda: schedule_free_adam(learning_rate=0.01, total_steps=100, key=key),
        lambda: schedule_free_prism(
            learning_rate=0.01,
            total_steps=100,
            ns_iters=2,
            key=key,
        ),
        lambda: schedule_free_kron(
            learning_rate=0.01,
            total_steps=100,
            preconditioner_update_probability=1.0,
            key=key,
        ),
        lambda: schedule_free_aurora(
            learning_rate=0.01,
            total_steps=100,
            polar_ns_iters=2,
            key=key,
        ),
    ):
        state = cast(ScheduleFreeState, make_tx().init(params))
        assert jnp.array_equal(state.key, key)


@pytest.mark.parametrize(
    "make_tx",
    (
        schedule_free_adam,
        lambda **kwargs: schedule_free_prism(ns_iters=2, **kwargs),
        lambda **kwargs: schedule_free_kron(
            preconditioner_update_probability=1.0, **kwargs
        ),
        lambda **kwargs: schedule_free_aurora(polar_ns_iters=2, **kwargs),
    ),
    ids=("adam", "prism", "kron", "aurora"),
)
def test_schedule_free_wrappers_cool_down_without_a_zero_step(make_tx):
    # arXiv:2511.07767, eq. 8: the cooldown is (total_steps - count) / decay_steps.
    peak, total_steps, decay_steps = 0.01, 10, 5
    params = {"w": jnp.eye(4, dtype=jnp.float32)}
    grads = {"w": jnp.full((4, 4), 0.1, dtype=jnp.float32)}
    tx = make_tx(
        learning_rate=peak,
        total_steps=total_steps,
        warmup_fraction=0.0,
        decay_fraction=decay_steps / total_steps,
    )
    state = tx.init(params)

    for count in range(total_steps):
        updates, state = tx.update(grads, state, params)
        params = apply_updates(params, updates, stochastic=False)
        expected = peak * min(1.0, (total_steps - count) / decay_steps)
        scheduled = cast(ScheduleFreeState, state).scheduled_lr
        assert scheduled["w"] == pytest.approx(expected)

    assert jnp.any(as_array_dict(updates)["w"] != 0.0)


def test_schedule_free_kron_does_not_expose_mu_dtype():
    assert "mu_dtype" not in inspect.signature(schedule_free_kron).parameters


def test_schedule_free_kron_rejects_negative_weight_decay():
    with pytest.raises(ValueError, match=r"weight_decay.*nonnegative"):
        schedule_free_kron(learning_rate=0.01, total_steps=100, weight_decay=-0.1)


def test_schedule_free_prism_accepts_shared_ns_coeff_schedule():
    params = {"w": jnp.eye(4, dtype=jnp.float32), "b": jnp.ones((4,))}
    grads = {"w": jnp.ones((4, 4), dtype=jnp.float32) * 0.1, "b": jnp.ones((4,))}
    tx = schedule_free_prism(
        learning_rate=0.01,
        total_steps=100,
        ns_iters=2,
        ns_coeffs=((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    assert updates["w"].shape == params["w"].shape
    assert updates["b"].shape == params["b"].shape
    assert jnp.all(jnp.isfinite(updates["w"]))


def test_schedule_free_prism_accepts_preconditioning_selector():
    params = {"w": jnp.eye(4, dtype=jnp.float32), "b": jnp.ones((4,))}
    grads = {"w": jnp.ones((4, 4), dtype=jnp.float32) * 0.1, "b": jnp.ones((4,))}
    tx = schedule_free_prism(
        learning_rate=0.01,
        total_steps=100,
        ns_iters=2,
        preconditioning="spectral",
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    assert updates["w"].shape == params["w"].shape
    assert jnp.all(jnp.isfinite(updates["w"]))


def test_schedule_free_prism_keeps_magma_out_of_public_api():
    assert "use_magma" not in inspect.signature(schedule_free_prism).parameters
    with pytest.raises(TypeError, match="use_magma"):
        cast(Any, schedule_free_prism)(
            learning_rate=0.01,
            total_steps=100,
            use_magma=True,
        )


def test_schedule_free_prism_accepts_high_rank_dimension_specs():
    params = {
        "kernel": jnp.ones((2, 3, 4), dtype=jnp.float32),
        "b": jnp.ones((4,), dtype=jnp.float32),
    }
    grads = {
        "kernel": jnp.ones_like(params["kernel"]) * 0.1,
        "b": jnp.ones_like(params["b"]) * 0.1,
    }
    tx = schedule_free_prism(
        learning_rate=0.01,
        total_steps=100,
        ns_iters=2,
        prism_weight_dimension_numbers={
            "kernel": MatrixDimensionNumbers(reduction_axis=1, output_axis=2),
            "b": None,
        },
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    assert updates["kernel"].shape == params["kernel"].shape
    assert updates["b"].shape == params["b"].shape
    assert jnp.all(jnp.isfinite(updates["kernel"]))
    assert jnp.all(jnp.isfinite(updates["b"]))


def test_schedule_free_aurora():
    params = {"w": jnp.ones((4, 4))}
    grads = {"w": jnp.ones((4, 4)) * 0.1}
    tx = schedule_free_aurora(
        learning_rate=0.01,
        total_steps=100,
        polar_ns_iters=2,
    )
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = as_array_dict(updates)
    assert "w" in updates


def test_schedule_free_aurora_keeps_magma_out_of_public_api():
    assert "use_magma" not in inspect.signature(schedule_free_aurora).parameters
    with pytest.raises(TypeError, match="use_magma"):
        cast(Any, schedule_free_aurora)(
            learning_rate=0.01,
            total_steps=100,
            use_magma=True,
        )


def test_schedule_free_aurora_accepts_high_rank_dimension_specs():
    params = {
        "kernel": jnp.ones((2, 3, 4), dtype=jnp.float32),
        "b": jnp.ones((4,), dtype=jnp.float32),
    }
    grads = {
        "kernel": jnp.ones_like(params["kernel"]) * 0.1,
        "b": jnp.ones_like(params["b"]) * 0.1,
    }
    tx = schedule_free_aurora(
        learning_rate=0.01,
        total_steps=100,
        polar_ns_iters=2,
        aurora_weight_dimension_numbers={
            "kernel": MatrixDimensionNumbers(reduction_axis=1, output_axis=2),
            "b": None,
        },
    )
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = as_array_dict(updates)

    assert updates["kernel"].shape == params["kernel"].shape
    assert updates["b"].shape == params["b"].shape
    assert jnp.all(jnp.isfinite(updates["kernel"]))
    assert jnp.all(jnp.isfinite(updates["b"]))


def test_schedule_free_kron():
    params = {"w": jnp.ones((4, 4))}
    grads = {"w": jnp.ones((4, 4)) * 0.1}
    tx = schedule_free_kron(
        learning_rate=0.01, total_steps=100, preconditioner_update_probability=1.0
    )
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)
    updates = as_array_dict(updates)
    assert "w" in updates


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    (
        (schedule_free_prism, {"ns_iters": 1}),
        (schedule_free_aurora, {"polar_ns_iters": 1}),
    ),
)
def test_schedule_free_matrix_wrappers_keep_tree_lr_for_adamc(factory, kwargs):
    params = {"matrix": jnp.ones((2, 2)), "vector": jnp.ones((2,))}
    grads = {"matrix": jnp.zeros((2, 2)), "vector": jnp.zeros((2,))}
    tx = factory(
        learning_rate=0.01,
        adam_learning_rate=0.02,
        total_steps=100,
        warmup_fraction=0.0,
        decay_fraction=0.0,
        use_adamc=True,
        weight_decay=0.1,
        grad_clip_max_amps=None,
        **kwargs,
    )
    state = tx.init(params)
    updates, state = tx.update(grads, state, params)

    assert state.scheduled_lr["matrix"] == pytest.approx(0.01)
    assert state.scheduled_lr["vector"] == pytest.approx(0.02)
    assert jnp.allclose(updates["matrix"], -1e-5, rtol=5e-3, atol=2e-8)
    assert jnp.allclose(updates["vector"], -4e-5, rtol=5e-3, atol=2e-8)


def test_schedule_free_kron_records_wsd_lr_for_all_leaves():
    params = {"matrix": jnp.ones((2, 2)), "vector": jnp.ones((2,))}
    grads = {"matrix": jnp.zeros((2, 2)), "vector": jnp.zeros((2,))}
    tx = schedule_free_kron(
        learning_rate=0.01,
        total_steps=100,
        warmup_fraction=0.0,
        decay_fraction=0.0,
        preconditioner_update_probability=1.0,
    )
    state = tx.init(params)
    _, state = tx.update(grads, state, params)

    assert state.scheduled_lr["matrix"] == pytest.approx(0.01)
    assert state.scheduled_lr["vector"] == pytest.approx(0.01)


def test_schedule_free_averaging_mask_and_scan_invariance():
    params = {
        "weight": jnp.ones((4, 4), dtype=jnp.float32),
        "raw_scale": jnp.ones((4, 1), dtype=jnp.float32),
        "masked": optax.MaskedNode(),
        "none": None,
    }
    grads = {
        "weight": jnp.full((4, 4), 0.2, dtype=jnp.float32),
        "raw_scale": jnp.full((4, 1), 10.0, dtype=jnp.float32),
        "masked": optax.MaskedNode(),
        "none": None,
    }
    mask = {"weight": True, "raw_scale": False, "masked": None, "none": None}
    lr_tree = {"weight": 0.05, "raw_scale": 0.01, "masked": None, "none": None}
    tx = schedule_free(
        optax.scale(-0.05),
        learning_rate=lambda _c, _p: lr_tree,
        b1=0.9,
        polyak=True,
        adamc_weight_decay=0.5,
        averaging_mask=mask,
    )
    init_state = tx.init(params)
    assert init_state.z["weight"] is not None
    assert init_state.z["raw_scale"] is None
    assert init_state.weight_sum["raw_scale"] is None
    assert init_state.lr_max["raw_scale"] is None
    assert init_state.scheduled_lr["raw_scale"] is None

    def scan_step(carry, _):
        p, st = carry
        u, next_st = tx.update(grads, st, p, loss=jnp.asarray(1.0))
        next_p = apply_updates(p, u, stochastic=False)
        return (next_p, next_st), u

    (final_p, final_st), all_u = jax.lax.scan(
        scan_step, (params, init_state), None, length=4
    )
    assert jax.tree.structure(
        init_state, is_leaf=lambda x: x is None
    ) == jax.tree.structure(final_st, is_leaf=lambda x: x is None)
    assert final_st.z["raw_scale"] is None
    assert final_st.weight_sum["raw_scale"] is None
    assert final_st.lr_max["raw_scale"] is None
    assert final_st.scheduled_lr["raw_scale"] is None
    assert final_st.scheduled_lr["weight"] is not None
    # Non-participating raw_scale bypasses polyak_lr and adamc_weight_decay and gets base_updates directly.
    assert jnp.allclose(all_u["raw_scale"][0], -0.05 * grads["raw_scale"])
    # grad_l1_ema excluded raw_scale's huge gradient (10.0 * 4 = 40) and saw only weight's (0.2 * 16 = 3.2).
    expected_l1 = jnp.sum(jnp.abs(grads["weight"])) * jnp.sqrt(jnp.pi / 2.0)
    assert jnp.allclose(final_st.grad_l1_ema, expected_l1, rtol=1e-5)

    ev = schedule_free_eval_params(final_st, final_p)
    assert jnp.array_equal(ev["raw_scale"], final_p["raw_scale"])
    assert not jnp.allclose(ev["weight"], final_p["weight"])
    assert isinstance(ev["masked"], optax.MaskedNode)
    assert ev["none"] is None


def test_schedule_free_coupled_projection_no_drift_and_overflow_preservation():
    params = {
        "weight": jnp.array([0.8, -0.8], dtype=jnp.float32),
        "raw_scale": jnp.array([0.5], dtype=jnp.float32),
    }
    mask = {"weight": True, "raw_scale": False}

    def coupled_project(tree):
        s = jnp.maximum(tree["raw_scale"], 0.25)
        bound = 2.0 * s
        w = jnp.clip(tree["weight"], -bound, bound)
        return {"weight": w, "raw_scale": s}

    tx = schedule_free(
        optax.scale(-1.0),
        learning_rate=0.5,
        b1=0.9,
        averaging_mask=mask,
        project_params_fn=coupled_project,
    )
    state = tx.init(params)
    p = params
    # Push weight past bound and raw_scale below 0.25 simultaneously.
    grads = {
        "weight": jnp.array([-5.0, 5.0], dtype=jnp.float32),
        "raw_scale": jnp.array([1.0], dtype=jnp.float32),
    }
    for _ in range(5):
        u, state = tx.update(grads, state, p)
        p = apply_updates(p, u, stochastic=False)
        ev = schedule_free_eval_params(state, p, project_params_fn=coupled_project)
        assert float(p["raw_scale"][0]) >= 0.25 - 1e-6
        assert (
            float(jnp.max(jnp.abs(state.z["weight"])))
            <= 2.0 * float(p["raw_scale"][0]) + 1e-5
        )
        # No 1/b1 extrapolation drift past bound on reconstructed x_t.
        assert (
            float(jnp.max(jnp.abs(ev["weight"])))
            <= 2.0 * float(p["raw_scale"][0]) + 1e-5
        )
        assert jnp.array_equal(ev["raw_scale"], p["raw_scale"])

    # Overflow (+/-inf) must NOT be masked by saturating jnp.clip in coupled_project.
    inf_grads = {
        "weight": jnp.array([-jnp.inf, 0.0], dtype=jnp.float32),
        "raw_scale": jnp.array([jnp.inf], dtype=jnp.float32),
    }
    u_inf, _ = tx.update(inf_grads, state, p)
    assert not bool(jnp.all(jnp.isfinite(u_inf["weight"])))
    assert not bool(jnp.all(jnp.isfinite(u_inf["raw_scale"])))


def test_schedule_free_eval_params_single_non_participating_leaf():
    p = jnp.array([1.5, -0.5], dtype=jnp.float32)
    tx = schedule_free(
        optax.scale(-0.1),
        learning_rate=0.1,
        averaging_mask=False,
    )
    st = tx.init(p)
    assert st.z is None
    u, st = tx.update(jnp.ones_like(p), st, p)
    p2 = apply_updates(p, u, stochastic=False)
    ev = schedule_free_eval_params(st, p2)
    assert jnp.array_equal(ev, p2)
    # Extra `frozen` is ignored when project_params_fn is None.
    assert jnp.array_equal(
        schedule_free_eval_params(st, p2, frozen={"scale": jnp.array([2.0])}), p2
    )


def test_schedule_free_dynamic_frozen_projection_and_extra_arg_isolation():
    params = {
        "weight": jnp.array([0.8, -0.8], dtype=jnp.float32),
        "raw_scale": jnp.array([0.5], dtype=jnp.float32),
    }
    mask = {"weight": True, "raw_scale": False}
    seen_base_extra_args: list[dict] = []

    def spy_init(p):
        del p
        return optax.EmptyState()

    def spy_update(updates, state, params=None, **extra_args):
        del params
        seen_base_extra_args.append(dict(extra_args))
        return jax.tree.map(lambda g: -g, updates), state

    base_tx = optax.GradientTransformationExtraArgs(spy_init, spy_update)

    def dynamic_project(tree, frozen):
        bound = 2.0 * frozen["frozen_scale"]
        return {
            "weight": jnp.clip(tree["weight"], -bound, bound),
            "raw_scale": jnp.maximum(tree["raw_scale"], frozen["min_scale"]),
        }

    with pytest.raises(TypeError, match="project_params_takes_frozen"):
        schedule_free(
            base_tx,
            learning_rate=0.5,
            project_params_fn=dynamic_project,
            project_params_takes_frozen=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="project_params_fn"):
        schedule_free(
            base_tx,
            learning_rate=0.5,
            project_params_fn=None,
            project_params_takes_frozen=True,
        )
    with pytest.raises(TypeError, match="callable"):
        schedule_free(
            base_tx,
            learning_rate=0.5,
            project_params_fn="not-callable",  # type: ignore[arg-type]
        )

    tx = schedule_free(
        base_tx,
        learning_rate=0.5,
        b1=0.9,
        averaging_mask=mask,
        project_params_fn=dynamic_project,
        project_params_takes_frozen=True,
    )
    state = tx.init(params)
    grads = {
        "weight": jnp.array([-5.0, 5.0], dtype=jnp.float32),
        "raw_scale": jnp.array([1.0], dtype=jnp.float32),
    }

    with pytest.raises(ValueError, match="frozen"):
        tx.update(grads, state, params)

    p = params
    for bound_scale, min_scale in ((0.2, 0.3), (0.1, 0.4)):
        frozen = {
            "frozen_scale": jnp.array([bound_scale], dtype=jnp.float32),
            "min_scale": jnp.array([min_scale], dtype=jnp.float32),
        }
        u, state = tx.update(grads, state, p, frozen=frozen)
        p = apply_updates(p, u, stochastic=False)
        assert float(p["raw_scale"][0]) >= min_scale - 1e-6
        assert float(jnp.max(jnp.abs(state.z["weight"]))) <= 2.0 * bound_scale + 1e-5
        ev = schedule_free_eval_params(
            state,
            p,
            project_params_fn=dynamic_project,
            project_params_takes_frozen=True,
            frozen=frozen,
        )
        assert float(jnp.max(jnp.abs(ev["weight"]))) <= 2.0 * bound_scale + 1e-5
        assert jnp.array_equal(ev["raw_scale"], p["raw_scale"])

    assert seen_base_extra_args
    assert all("frozen" not in ea for ea in seen_base_extra_args)

    with pytest.raises(ValueError, match="frozen"):
        schedule_free_eval_params(
            state,
            p,
            project_params_fn=dynamic_project,
            project_params_takes_frozen=True,
        )
    with pytest.raises(ValueError, match="project_params_fn"):
        schedule_free_eval_params(state, p, project_params_takes_frozen=True)

    seen_none = {"called": False}

    def accept_none(tree, frozen):
        assert frozen is None
        seen_none["called"] = True
        return tree

    tx_none = schedule_free(
        optax.scale(-1.0),
        learning_rate=0.1,
        project_params_fn=accept_none,
        project_params_takes_frozen=True,
    )
    st_none = tx_none.init(params)
    u_none, st_none = tx_none.update(grads, st_none, params, frozen=None)
    assert seen_none["called"] is True
    seen_none["called"] = False
    schedule_free_eval_params(
        st_none,
        apply_updates(params, u_none, stochastic=False),
        project_params_fn=accept_none,
        project_params_takes_frozen=True,
        frozen=None,
    )
    assert seen_none["called"] is True
