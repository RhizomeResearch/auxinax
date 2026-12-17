"""Master-parameter precision step tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft

from .helpers import TinyGroup, TinyPlan, assert_tree_allclose, precision_bundle


def _plan(dtype) -> TinyPlan:
    return TinyPlan(
        trainable={"w": jnp.asarray([1.0], dtype=dtype)},
        labels={"w": "w_no_decay"},
        group_specs={
            "w_no_decay": TinyGroup(
                "w_no_decay",
                role="head",
                depth=None,
                lr_multiplier=1.0,
                weight_decay=False,
            )
        },
    )


def _loss_fn(params):
    return jnp.sum(params["w"].astype(jnp.float32) ** 2)


def test_master_params_auto_resolves_for_low_precision_only():
    fp32 = _plan(jnp.float32)
    bf16 = _plan(jnp.bfloat16)
    precision = axft.PrecisionConfig(master_params="auto")

    assert axft.make_master_params(fp32.trainable, precision) is None
    assert axft.make_master_params(bf16.trainable, precision)["w"].dtype == jnp.float32


def test_master_update_step_keeps_fp32_master_and_casts_visible_params():
    plan = _plan(jnp.bfloat16)
    precision = axft.PrecisionConfig(master_params="always")
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-3, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)

    def loss_fn(params):
        return jnp.sum(params["w"].astype(jnp.float32) ** 2)

    step = axft.make_master_update_step(loss_fn, bundle)
    visible, master, state, loss = step(plan.trainable, master, state)

    assert loss > 0.0
    assert state is not None
    assert visible["w"].dtype == jnp.bfloat16
    assert master["w"].dtype == jnp.float32
    assert master["w"][0] < 1.0


def test_static_loss_scaled_master_step_matches_unscaled_step():
    plan = _plan(jnp.float16)
    base_precision = axft.PrecisionConfig(master_params="always")
    scaled_precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="static",
        static_loss_scale=8.0,
    )
    base_bundle = precision_bundle(plan, base_precision)
    scaled_bundle = precision_bundle(plan, scaled_precision)
    base_master = axft.make_master_params(plan.trainable, base_precision)
    scaled_master = axft.make_master_params(plan.trainable, scaled_precision)
    base_state = base_bundle.init(base_master)
    scaled_state = scaled_bundle.init(scaled_master)

    base_step = axft.make_master_update_step(_loss_fn, base_bundle)
    scaled_step = axft.make_loss_scaled_master_update_step(_loss_fn, scaled_bundle)

    base_visible, base_master, _, base_loss = base_step(
        plan.trainable,
        base_master,
        base_state,
    )
    (
        scaled_visible,
        scaled_master,
        _,
        scale_state,
        scaled_loss,
        all_finite,
    ) = scaled_step(
        plan.trainable,
        scaled_master,
        scaled_state,
        axft.init_loss_scale_state(scaled_precision),
    )

    assert bool(all_finite)
    assert scale_state.loss_scale == 8.0
    np.testing.assert_allclose(scaled_loss, base_loss)
    assert_tree_allclose(scaled_visible, base_visible)
    assert_tree_allclose(scaled_master, base_master)


def test_dynamic_loss_scale_skips_nonfinite_update_and_backs_off():
    plan = _plan(jnp.float16)
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
        static_loss_scale=8.0,
        backoff_factor=0.5,
    )
    bundle = precision_bundle(plan, precision)
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)
    scale_state = axft.init_loss_scale_state(precision)

    def nonfinite_loss(params):
        return jnp.sum(params["w"].astype(jnp.float32)) * jnp.asarray(jnp.inf)

    step = axft.make_loss_scaled_master_update_step(nonfinite_loss, bundle)
    visible, new_master, new_state, scale_state, loss, all_finite = step(
        plan.trainable,
        master,
        state,
        scale_state,
    )

    assert not bool(all_finite)
    assert jnp.isinf(loss)
    np.testing.assert_allclose(scale_state.loss_scale, 4.0)
    assert_tree_allclose(visible, plan.trainable)
    assert_tree_allclose(new_master, master)
    assert_tree_allclose(new_state, state)


@pytest.mark.parametrize("storage", ["never", "always", "split"])
def test_projection_waits_for_an_applied_update(storage):
    plan = _plan(jnp.bfloat16)
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=0.01, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.PrecisionConfig(master_params=storage),
        accumulation=axft.AccumulationConfig(steps=2),
        project_params_fn=lambda p: {"w": jnp.clip(p["w"], -0.25, 0.25)},
    )

    def loss(params, offset):
        return jnp.mean(params["w"].astype(jnp.float32)) + offset

    visible = plan.trainable
    master = axft.make_master_params(visible, bundle.precision_config)
    original = master
    state = bundle.init(master if storage == "always" else visible)
    step = jax.jit(axft.make_master_update_step(loss, bundle))
    # One discarded window, then one clean window. Applying even a zero
    # update would move these weights to the bound before the second loss.
    for offset in (0.0, jnp.nan, 0.0):
        visible, master, state, _ = step(visible, master, state, offset)
        assert_tree_allclose(visible, plan.trainable)
        assert_tree_allclose(master, original)
    visible, _, _, value = step(visible, master, state, 0.0)
    assert float(value) == 1.0
    np.testing.assert_array_equal(visible["w"], 0.25)


@pytest.mark.parametrize("bad_position", [0, 1])
def test_nonfinite_primary_loss_discards_window_with_finite_derivatives(bad_position):
    plan = _plan(jnp.float16)
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=8,
        schedule="constant",
        accumulation_steps=2,
        precision=axft.PrecisionConfig(
            master_params="always", loss_scale="dynamic", static_loss_scale=8
        ),
    )
    visible = plan.trainable
    master = axft.make_master_params(visible, bundle.precision_config)
    original = master
    state = bundle.init(master)
    scale = axft.init_loss_scale_state(bundle.precision_config)

    def loss(params, offset):
        return jnp.sum(params["w"].astype(jnp.float32)) + offset

    step = jax.jit(axft.make_loss_scaled_master_update_step(loss, bundle))
    for pos in range(2):
        visible, master, state, scale, _, _ = step(
            visible, master, state, scale, jnp.nan if pos == bad_position else 0.0
        )
    np.testing.assert_array_equal(master["w"], original["w"])
    assert int(state.inner_opt_state.total_nonfinite) == 1
    assert float(scale.loss_scale) == 4.0
    for _ in range(2):
        visible, master, state, scale, _, _ = step(visible, master, state, scale, 0.0)
    assert bool(jnp.all(master["w"] < original["w"]))


def test_dynamic_loss_scale_grows_after_successful_updates():
    plan = _plan(jnp.float16)
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
        static_loss_scale=2.0,
        growth_factor=2.0,
        growth_interval=2,
    )
    bundle = precision_bundle(plan, precision)
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)
    scale_state = axft.init_loss_scale_state(precision)
    step = axft.make_loss_scaled_master_update_step(_loss_fn, bundle)

    visible, master, state, scale_state, _, all_finite = step(
        plan.trainable,
        master,
        state,
        scale_state,
    )
    assert bool(all_finite)
    np.testing.assert_allclose(scale_state.loss_scale, 2.0)
    assert scale_state.growth_tracker == 1

    _, _, _, scale_state, _, all_finite = step(
        visible,
        master,
        state,
        scale_state,
    )
    assert bool(all_finite)
    np.testing.assert_allclose(scale_state.loss_scale, 4.0)
    assert scale_state.growth_tracker == 0


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("stateful", [False, True])
def test_loss_scaled_master_aux_commit_and_overflow_rollback(compiled, stateful):
    plan = _plan(jnp.bfloat16)
    precision = axft.PrecisionConfig(
        master_params="always", loss_scale="dynamic", static_loss_scale=8.0
    )
    bundle = precision_bundle(plan, precision)

    def loss(params, factor):
        # Nonfinite diagnostic values must not veto a finite primary loss.
        return _loss_fn(params) * factor, {"diagnostic": jnp.asarray(jnp.nan)}

    def stateful_loss(params, model_state, key, factor):
        del key
        return loss(params, factor), {"count": model_state["count"] + 1}

    step = (
        axft.make_stateful_loss_scaled_master_update_step(
            plan,
            stateful_loss,
            bundle,
            has_aux=True,
            state_policy="microbatch_sequential",
        )
        if stateful
        else axft.make_loss_scaled_master_update_step(loss, bundle, has_aux=True)
    )
    if compiled:
        step = jax.jit(step)
    visible = plan.trainable
    master = axft.make_master_params(visible, precision)
    state = bundle.init(master)
    scale = axft.init_loss_scale_state(precision)
    model_state = {"count": jnp.asarray(0)}
    rng = axft.init_rng_streams(0)

    for factor in (1.0, jnp.inf):
        previous = visible, master, state, model_state, rng
        if stateful:
            visible, master, state, model_state, scale, rng, info = step(
                visible, master, state, model_state, scale, rng, factor
            )
            value, finite = info.value, info.all_finite
        else:
            visible, master, state, scale, value, finite = step(
                visible, master, state, scale, factor
            )
        assert bool(finite) == bool(jnp.isfinite(factor))
        assert jnp.isnan(value[1]["diagnostic"])
        assert visible["w"].dtype == jnp.bfloat16
        assert master["w"].dtype == jnp.float32
        if bool(finite):
            assert master["w"][0] < previous[1]["w"][0]
            assert scale.loss_scale == 8.0
            if stateful:
                assert model_state["count"] == 1
                assert not jnp.array_equal(rng.forward, previous[4].forward)
        else:
            assert_tree_allclose((visible, master, state, model_state, rng), previous)
            assert scale.loss_scale == 4.0


@pytest.mark.parametrize("loss_scaled", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_master_steps_keep_their_argument_structure_across_jitted_calls(
    dtype, loss_scaled
):
    plan = _plan(dtype)
    precision = axft.PrecisionConfig(
        loss_scale="static" if loss_scaled else "none", static_loss_scale=8.0
    )
    bundle = precision_bundle(plan, precision)
    traces = []

    def loss(params):
        traces.append(None)
        return _loss_fn(params)

    make = (
        axft.make_loss_scaled_master_update_step
        if loss_scaled
        else axft.make_master_update_step
    )
    step = jax.jit(make(loss, bundle))
    # The float32 policy keeps no masters; the BF16 one receives them up front.
    visible = plan.trainable
    master = axft.make_master_params(visible, precision)
    state = bundle.init(visible if master is None else master)
    scale = (axft.init_loss_scale_state(precision),) if loss_scaled else ()
    for _ in range(2):
        visible, master, state, *rest = step(visible, master, state, *scale)
        scale = (rest[0],) if loss_scaled else ()

    assert len(traces) == 1
    assert (master is None) == (dtype == jnp.float32)
    assert (visible if master is None else master)["w"][0] < 1.0
