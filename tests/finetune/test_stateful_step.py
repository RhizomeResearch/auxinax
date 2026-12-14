"""Model-state and RNG-aware update-step tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft

from .helpers import assert_rng_equal, assert_tree_allclose, tiny_plan


def _bundle(plan, precision):
    return axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(
            base_lr=1e-3,
            weight_decay=0.0,
            b1=0.0,
            b2=0.0,
        ),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )


def _loss_with_state(model, model_state, key):
    del key
    return (
        jnp.sum(model["head"]["w"].astype(jnp.float32) ** 2),
        {"updates": model_state["updates"] + 1},
    )


def _nonfinite_loss_with_state(model, model_state, key):
    del key
    return (
        jnp.sum(model["head"]["w"].astype(jnp.float32)) * jnp.asarray(jnp.inf),
        {"updates": model_state["updates"] + 1},
    )


def _loss_with_aggregate_state(model, model_state, key):
    del model_state, key
    return (
        jnp.sum(model["head"]["w"].astype(jnp.float32) ** 2),
        {"updates": jnp.asarray(1, dtype=jnp.int32)},
    )


def _nonfinite_loss_with_aggregate_state(model, model_state, key):
    del model_state, key
    return (
        jnp.sum(model["head"]["w"].astype(jnp.float32)) * jnp.asarray(jnp.inf),
        {"updates": jnp.asarray(1, dtype=jnp.int32)},
    )


def _aggregate_updates(old_state, proposed_state):
    return {"updates": old_state["updates"] + proposed_state["updates"]}


def test_stateful_step_commits_model_state_and_advances_rng_on_success():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(master_params="always")
    bundle = _bundle(plan, precision)
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)
    model_state = {"updates": jnp.asarray(0, dtype=jnp.int32)}
    rng = axft.init_rng_streams(0)
    step = axft.make_stateful_loss_scaled_master_update_step(
        plan,
        _loss_with_state,
        bundle,
        state_policy="microbatch_sequential",
    )

    visible, master, state, model_state, scale_state, rng_after, info = step(
        plan.trainable,
        master,
        state,
        model_state,
        None,
        rng,
    )

    assert bool(info.all_finite)
    assert scale_state is None
    assert model_state["updates"] == 1
    assert info.proposed_model_state["updates"] == 1
    assert not jnp.array_equal(rng_after.forward, rng.forward)
    assert master["head"]["w"][0, 0] != plan.trainable["head"]["w"][0, 0]
    assert visible["head"]["w"][0, 0] != plan.trainable["head"]["w"][0, 0]


def test_stateful_step_skips_state_and_rng_on_nonfinite_update():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
        static_loss_scale=8.0,
    )
    bundle = _bundle(plan, precision)
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)
    model_state = {"updates": jnp.asarray(0, dtype=jnp.int32)}
    scale_state = axft.init_loss_scale_state(precision)
    rng = axft.init_rng_streams(0)
    step = axft.make_stateful_loss_scaled_master_update_step(
        plan,
        _nonfinite_loss_with_state,
        bundle,
        state_policy="microbatch_sequential",
    )

    visible, new_master, new_state, model_state, scale_state, rng_after, info = step(
        plan.trainable,
        master,
        state,
        model_state,
        scale_state,
        rng,
    )

    assert not bool(info.all_finite)
    assert model_state["updates"] == 0
    assert info.proposed_model_state["updates"] == 1
    np.testing.assert_allclose(scale_state.loss_scale, 4.0)
    assert_tree_allclose(visible, plan.trainable)
    assert_tree_allclose(new_master, master)
    assert_tree_allclose(new_state, state)
    assert_rng_equal(rng_after, rng)


def test_stateful_step_rejects_aggregate_policy_without_hook():
    plan = tiny_plan()
    bundle = _bundle(plan, axft.PrecisionConfig())

    with pytest.raises(NotImplementedError, match="aggregation hook"):
        axft.make_stateful_loss_scaled_master_update_step(
            plan,
            _loss_with_state,
            bundle,
            state_policy="optimizer_step_aggregate",
        )


def test_stateful_step_aggregate_policy_commits_via_hook():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(master_params="always")
    bundle = _bundle(plan, precision)
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)
    model_state = {"updates": jnp.asarray(5, dtype=jnp.int32)}
    rng = axft.init_rng_streams(0)
    step = axft.make_stateful_loss_scaled_master_update_step(
        plan,
        _loss_with_aggregate_state,
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=_aggregate_updates,
    )

    *_, model_state, _, _, info = step(
        plan.trainable,
        master,
        state,
        model_state,
        None,
        rng,
    )

    assert bool(info.all_finite)
    assert info.proposed_model_state["updates"] == 1
    assert model_state["updates"] == 6


def test_stateful_step_aggregate_policy_withholds_nonfinite_hook_result():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(master_params="always")
    bundle = _bundle(plan, precision)
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)
    model_state = {"updates": jnp.asarray(5, dtype=jnp.int32)}
    rng = axft.init_rng_streams(0)
    step = axft.make_stateful_loss_scaled_master_update_step(
        plan,
        _nonfinite_loss_with_aggregate_state,
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=_aggregate_updates,
    )

    *_, model_state, _, _, info = step(
        plan.trainable,
        master,
        state,
        model_state,
        None,
        rng,
    )

    assert not bool(info.all_finite)
    assert info.proposed_model_state["updates"] == 1
    assert model_state["updates"] == 5


def test_finetune_step_state_initializes_master_loss_scale_accumulators_and_rng():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="static",
        static_loss_scale=16.0,
    )
    bundle = _bundle(plan, precision)

    state = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state={"updates": jnp.asarray(0, dtype=jnp.int32)},
        rng_seed=123,
    )

    assert state.master_params is not None
    assert state.loss_scale.loss_scale == 16.0
    assert state.accumulation.loss_sum == 0.0
    assert state.accumulation.normalizer == 0.0
    assert state.accumulation.aux_sums == {}
    assert state.accumulation.aux_normalizers == {}
    assert state.accumulation.microsteps_in_window == 0
    assert not bool(state.accumulation.pending_model_state_valid)
    assert state.counters.microstep == 0
    assert state.rng.forward.shape == (2,)
    assert state.optimizer_state is not None
    # The optimizer state owns gradient accumulation; the record holds no buffer.
    assert state.accumulation.grad_numerator is None
    assert state.accumulation.loss_sum.dtype == (
        bundle.accumulation_config.accumulate_dtype
    )


def test_finetune_update_step_advances_success_counters_and_commits_state():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(master_params="always")
    bundle = _bundle(plan, precision)
    step_state = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state={"updates": jnp.asarray(0, dtype=jnp.int32)},
    )
    step = axft.make_finetune_update_step(
        _loss_with_state,
        bundle,
        state_policy="microbatch_sequential",
    )

    visible, step_state, info = step(plan.trainable, step_state, plan.frozen)

    assert bool(info.all_finite)
    assert step_state.model_state["updates"] == 1
    assert step_state.counters.microstep == 1
    assert step_state.counters.attempted_update == 1
    assert step_state.counters.successful_update == 1
    assert step_state.counters.schedule_step == 1
    assert step_state.counters.rank_step == 1
    assert step_state.counters.average_step == 1
    assert step_state.counters.loss_scale_growth_step == 0
    assert step_state.accumulation.microsteps_in_window == 0
    assert visible["head"]["w"][0, 0] != plan.trainable["head"]["w"][0, 0]


def test_finetune_update_step_skips_success_counters_on_nonfinite_update():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
        static_loss_scale=8.0,
    )
    bundle = _bundle(plan, precision)
    step_state = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state={"updates": jnp.asarray(0, dtype=jnp.int32)},
    )
    old_master = step_state.master_params
    old_optimizer_state = step_state.optimizer_state
    old_rng = step_state.rng
    step = axft.make_finetune_update_step(
        _nonfinite_loss_with_state,
        bundle,
        state_policy="microbatch_sequential",
    )

    visible, step_state, info = step(plan.trainable, step_state, plan.frozen)

    assert not bool(info.all_finite)
    assert step_state.model_state["updates"] == 0
    assert step_state.counters.microstep == 1
    assert step_state.counters.attempted_update == 1
    assert step_state.counters.successful_update == 0
    assert step_state.counters.schedule_step == 0
    assert step_state.counters.rank_step == 0
    assert step_state.counters.average_step == 0
    assert step_state.counters.loss_scale_growth_step == 0
    np.testing.assert_allclose(step_state.loss_scale.loss_scale, 4.0)
    assert_tree_allclose(visible, plan.trainable)
    assert_tree_allclose(step_state.master_params, old_master)
    assert_tree_allclose(step_state.optimizer_state, old_optimizer_state)
    assert_rng_equal(step_state.rng, old_rng)


def test_gradient_cast_overflow_rolls_back_then_accepts_next_step():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        gradient_dtype=jnp.float16,
        loss_scale="dynamic",
        static_loss_scale=8.0,
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-3, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
    )
    initial = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state={"updates": jnp.asarray(0)},
        rng_seed=42,
    )

    def loss(model, model_state, key, factor):
        del key
        return (
            jnp.sum(model["head"]["w"]) * factor,
            {"updates": model_state["updates"] + 1},
        )

    step = axft.make_finetune_update_step(
        loss, bundle, state_policy="microbatch_sequential"
    )
    rejected_params, rejected, info = step(
        plan.trainable, initial, plan.frozen, jnp.asarray(1e10)
    )
    assert jnp.isfinite(info.value)
    assert not bool(info.all_finite)
    assert_tree_allclose(rejected_params, plan.trainable)
    assert_tree_allclose(rejected.optimizer_state, initial.optimizer_state)
    assert rejected.model_state["updates"] == 0
    assert_rng_equal(rejected.rng, initial.rng)
    assert rejected.counters.attempted_update == 1
    assert rejected.counters.successful_update == 0
    assert rejected.counters.schedule_step == 0
    assert rejected.optimizer_state.ema_count == 0
    assert rejected.loss_scale.loss_scale == 4.0

    accepted_params, accepted, info = step(
        rejected_params, rejected, plan.frozen, jnp.asarray(1.0)
    )
    assert bool(info.all_finite)
    assert not jnp.array_equal(
        accepted_params["head"]["w"], plan.trainable["head"]["w"]
    )
    assert accepted.model_state["updates"] == 1
    assert accepted.counters.attempted_update == 2
    assert accepted.counters.successful_update == 1
    assert accepted.counters.schedule_step == 1
    assert accepted.optimizer_state.ema_count == 1
    assert not jnp.array_equal(accepted.rng.forward, initial.rng.forward)


def test_jitted_stateful_step_rejects_gradient_cast_overflow():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(gradient_dtype=jnp.float16)
    bundle = _bundle(plan, precision)
    step = jax.jit(
        axft.make_stateful_loss_scaled_master_update_step(
            plan,
            lambda model, state, key, factor: (
                jnp.sum(model["head"]["w"]) * factor,
                {"updates": state["updates"] + 1},
            ),
            bundle,
            state_policy="microbatch_sequential",
        )
    )
    initial_model_state = {"updates": jnp.asarray(0)}
    initial_opt_state = bundle.init(plan.trainable)
    visible, _, opt_state, model_state, _, _, info = step(
        plan.trainable,
        None,
        initial_opt_state,
        initial_model_state,
        None,
        None,
        jnp.asarray(1e10),
    )
    assert not bool(info.all_finite)
    assert_tree_allclose(visible, plan.trainable)
    assert_tree_allclose(opt_state, initial_opt_state)
    assert model_state["updates"] == 0


def test_equinox_state_is_preserved_for_forward_rollback():
    eqx = pytest.importorskip("equinox")
    batch_norm, initial_state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(
        1, axis_name="batch", mode="batch"
    )
    plan = tiny_plan()
    bundle = _bundle(plan, axft.PrecisionConfig())

    def loss(model, model_state, key, factor):
        del key
        values, next_state = jax.vmap(
            lambda value: batch_norm(value, model_state),
            axis_name="batch",
            out_axes=(0, None),
        )(jnp.asarray([[1.0], [3.0]]))
        return jnp.sum(model["head"]["w"]) * jnp.mean(values**2) * factor, next_state

    step = axft.make_stateful_loss_scaled_master_update_step(
        plan, loss, bundle, state_policy="microbatch_sequential"
    )
    initial_opt_state = bundle.init(plan.trainable)
    visible, master, opt_state, model_state, loss_scale, rng, info = step(
        plan.trainable,
        None,
        initial_opt_state,
        initial_state,
        None,
        None,
        jnp.asarray(jnp.inf),
    )
    assert not bool(info.all_finite)
    assert_tree_allclose(model_state, initial_state)
    assert len(jax.tree.leaves(initial_state)) == 3

    _, _, _, accepted_state, _, _, info = step(
        visible, master, opt_state, model_state, loss_scale, rng, jnp.asarray(1.0)
    )
    assert bool(info.all_finite)
    assert len(jax.tree.leaves(accepted_state)) == 3
    assert any(
        not jnp.array_equal(before, after)
        for before, after in zip(
            jax.tree.leaves(initial_state),
            jax.tree.leaves(accepted_state),
            strict=True,
        )
    )


def _accumulating_bundle(plan, nonfinite="skip"):
    return axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None, nonfinite=nonfinite),
        precision=axft.PrecisionConfig(master_params="always"),
        accumulation=axft.AccumulationConfig(steps=2),
    )


def test_finetune_update_step_accumulates_windows_and_discards_nonfinite_ones():
    plan = tiny_plan()
    bundle = _accumulating_bundle(plan)
    state = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"updates": jnp.asarray(0)}
    )

    def loss(model, model_state, key, factor):
        del key
        return (
            jnp.sum(model["head"]["w"] ** 2) * factor,
            {"updates": model_state["updates"] + 1},
        )

    step = jax.jit(
        axft.make_finetune_update_step(
            loss, bundle, state_policy="microbatch_sequential"
        )
    )

    params, state, info = step(plan.trainable, state, plan.frozen, jnp.asarray(1.0))
    assert bool(info.all_finite) and not bool(info.update_applied)
    assert_tree_allclose(params, plan.trainable)
    assert int(state.accumulation.microsteps_in_window) == 1
    assert int(state.counters.attempted_update) == 0

    params, state, info = step(params, state, plan.frozen, jnp.asarray(1.0))
    assert bool(info.update_applied)
    assert int(state.accumulation.microsteps_in_window) == 0
    assert int(state.counters.attempted_update) == 1
    assert int(state.counters.successful_update) == 1
    assert int(state.model_state["updates"]) == 2
    applied = params
    assert not jnp.array_equal(applied["head"]["w"], plan.trainable["head"]["w"])

    params, state, info = step(params, state, plan.frozen, jnp.asarray(jnp.nan))
    assert not bool(info.all_finite)
    params, state, info = step(params, state, plan.frozen, jnp.asarray(1.0))
    assert not bool(info.update_applied)
    assert_tree_allclose(params, applied)
    assert int(state.counters.attempted_update) == 2
    assert int(state.counters.successful_update) == 1
    assert int(state.counters.microstep) == 4
    assert int(state.model_state["updates"]) == 3
    axft.validate_accumulation_complete(state, bundle.accumulation_config)


def test_finetune_update_step_accumulation_requires_skip_guard():
    plan = tiny_plan()
    bundle = _accumulating_bundle(plan, nonfinite="none")

    with pytest.raises(NotImplementedError, match="nonfinite='skip'"):
        axft.make_finetune_update_step(_loss_with_state, bundle)


def test_rng_streams_quantization_derivation_and_pass_quantization_key_contracts():
    seed = 77
    root = jax.random.PRNGKey(seed)
    ref_fwd, ref_sam, ref_sr = jax.random.split(root, 3)
    ref_quant = jax.random.fold_in(root, 0x5155414E)
    rng = axft.init_rng_streams(seed)
    np.testing.assert_array_equal(rng.forward, ref_fwd)
    np.testing.assert_array_equal(rng.sam, ref_sam)
    np.testing.assert_array_equal(rng.stochastic_rounding, ref_sr)
    np.testing.assert_array_equal(rng.quantization, ref_quant)

    plan = tiny_plan()
    bundle = _bundle(plan, axft.PrecisionConfig())

    # pass_quantization_key=False leaves rng.quantization unchanged and info.quantization_key None.
    step_off = axft.make_finetune_update_step(_loss_with_state, bundle)
    ss_off = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"updates": jnp.asarray(0)}, rng_seed=seed
    )
    _, ss_off_after, info_off = step_off(plan.trainable, ss_off, plan.frozen)
    assert info_off.quantization_key is None
    np.testing.assert_array_equal(ss_off_after.rng.quantization, rng.quantization)

    # Unsupported loss_fn raises Python's native TypeError (no inspect.signature reflection).
    step_bad_sig = axft.make_finetune_update_step(
        _loss_with_state, bundle, pass_quantization_key=True
    )
    with pytest.raises(TypeError, match="quantization_key"):
        step_bad_sig(plan.trainable, ss_off, plan.frozen)

    # jax.checkpoint-wrapped loss_fn accepting quantization_key works cleanly.
    @jax.checkpoint
    def ckpt_loss(model, model_state, key, *, quantization_key):
        noise = jax.random.normal(quantization_key, ()) * 1e-4
        del key
        return (
            jnp.sum(model["head"]["w"] ** 2) + noise,
            {"updates": model_state["updates"] + 1},
        )

    step_on = axft.make_finetune_update_step(
        ckpt_loss, bundle, pass_quantization_key=True
    )
    _, ss_on_after, info_on = step_on(plan.trainable, ss_off, plan.frozen)
    assert info_on.quantization_key is not None
    expected_stream, expected_qkey = jax.random.split(rng.quantization)
    np.testing.assert_array_equal(info_on.quantization_key, expected_qkey)
    np.testing.assert_array_equal(ss_on_after.rng.quantization, expected_stream)

    # Duplicate quantization_key kwarg raises TypeError.
    with pytest.raises(TypeError, match="quantization_key"):
        step_on(plan.trainable, ss_off, plan.frozen, quantization_key=expected_qkey)

    # rng is None raises ValueError when pass_quantization_key=True.
    unpacked_step = axft.make_stateful_loss_scaled_master_update_step(
        plan, ckpt_loss, bundle, pass_quantization_key=True
    )
    with pytest.raises(ValueError, match="RNGStreams.quantization"):
        unpacked_step(
            plan.trainable,
            None,
            bundle.init(plan.trainable),
            {"updates": jnp.asarray(0)},
            None,
            None,
        )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_window_mean_rounds_only_at_commit(dtype):
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=5, accumulation_steps=32)

    def loss(model, state, key, value):
        return jnp.sum(model["head"]["w"] ** 2), {"mean": value, "last": value}

    step = axft.make_finetune_update_step(
        loss,
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=axft.make_leaf_state_aggregator(rules={"mean": "mean"}),
    )
    state = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state={"mean": jnp.zeros((), dtype), "last": jnp.zeros((), dtype)},
    )

    def body(carry, value):
        params, state, info = step(*carry, plan.frozen, value)
        return (params, state), info.update_applied & info.all_finite

    run = jax.jit(lambda carry, values: jax.lax.scan(body, carry, values))
    values = jnp.array([1.0] * 16 + [1.0625] * 16, dtype=dtype)
    carry, applied = run((plan.trainable, state), values.at[20].set(jnp.nan))
    assert not applied.any()
    assert carry[1].model_state["mean"] == 0
    for obs in (values, values[::-1]):
        carry, applied = run(carry, obs)
        assert applied.sum() == 1
        assert carry[1].model_state["mean"].dtype == dtype
        assert carry[1].model_state["mean"] == 1.03125
        assert carry[1].model_state["last"] == obs[-1]
        assert carry[1].accumulation.pending_model_state["mean"].dtype == jnp.float32


@pytest.mark.parametrize("sam", [False, True])
def test_frozen_parameters_are_dynamic_step_inputs(sam):
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=5)
    state = axft.init_finetune_step_state(bundle, plan.trainable)
    base = jnp.ones((256, 256))
    frozen = {**plan.frozen, "embed": base}

    def loss(model, state, key, factor):
        return jnp.sum(model["head"]["w"] ** 2) + factor * model["embed"].sum(), state

    if sam:
        step = axft.make_finetune_sam_step(
            plan=plan, base_optimizer=bundle, loss_fn=loss
        )
    else:
        step = axft.make_finetune_update_step(loss, bundle)
    args = plan.trainable, state, frozen, jnp.array(2.0)
    traced = jax.make_jaxpr(step)(*args)
    assert all(getattr(x, "nbytes", 0) < base.nbytes for x in traced.consts)
    compiled = jax.jit(step).lower(*args).compile()
    assert compiled.memory_analysis().argument_size_in_bytes >= base.nbytes
    _, _, info = compiled(*args)
    _, _, zero_info = compiled(
        plan.trainable, state, jax.tree.map(jnp.zeros_like, frozen), args[-1]
    )
    difference = info.loss - zero_info.loss if sam else info.value - zero_info.value
    np.testing.assert_allclose(difference, 2 * base.size)


def test_window_atomic_model_state_rollback_scan_donate_and_observer_nan():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
        static_loss_scale=16.0,
        growth_interval=100,
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0, b1=0.0, b2=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None, nonfinite="skip"),
        precision=precision,
        accumulation=axft.AccumulationConfig(steps=4),
    )
    agg = axft.make_leaf_state_aggregator(
        default="latest",
        rules={
            "mean_stat": "mean",
            "amax": "window_max",
            "ema_stat": ("ema", 0.5),
            "keep_stat": "keep",
        },
    )

    def loss_fn(model, model_state, key, grad_factor, obs_val):
        del model_state, key
        loss = jnp.sum(model["head"]["w"].astype(jnp.float32) ** 2) * grad_factor
        proposed = {
            "mean_stat": obs_val,
            "amax": obs_val,
            "ema_stat": obs_val,
            "keep_stat": obs_val * 100.0,
        }
        return loss, proposed

    step = axft.make_finetune_update_step(
        loss_fn,
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg,
    )
    jitted_donated = jax.jit(step, donate_argnums=(1,))

    init_ms = {
        "mean_stat": jnp.asarray(10.0, dtype=jnp.float32),
        "amax": jnp.asarray(99.0, dtype=jnp.float32),
        "ema_stat": jnp.asarray(2.0, dtype=jnp.float32),
        "keep_stat": jnp.asarray(7.0, dtype=jnp.float32),
    }

    # 1. Clean 4-microbatch window inside jax.lax.scan: exact unbiased mean, window_max, single EMA, keep.
    ss0 = axft.init_finetune_step_state(bundle, plan.trainable, model_state=init_ms)
    assert ss0.accumulation.pending_model_state is not None
    assert not bool(ss0.accumulation.pending_model_state_valid)

    def scan_body(carry, inputs):
        params, ss = carry
        gf, ov = inputs
        params, ss, info = step(params, ss, plan.frozen, gf, ov)
        return (params, ss), (info.all_finite, info.update_applied)

    (p_clean, ss_clean), (finites, applieds) = jax.lax.scan(
        scan_body,
        (plan.trainable, ss0),
        (jnp.ones(4), jnp.asarray([2.0, 4.0, 6.0, 8.0])),
    )
    assert list(map(bool, finites)) == [True, True, True, True]
    assert list(map(bool, applieds)) == [False, False, False, True]
    np.testing.assert_allclose(ss_clean.model_state["mean_stat"], 5.0)
    np.testing.assert_allclose(ss_clean.model_state["amax"], 8.0)  # NOT 99.0!
    # Single EMA update per window: 0.5 * 2.0 + 0.5 * 5.0 = 3.5!
    np.testing.assert_allclose(ss_clean.model_state["ema_stat"], 3.5)
    np.testing.assert_allclose(ss_clean.model_state["keep_stat"], 7.0)
    assert not bool(ss_clean.accumulation.pending_model_state_valid)

    # 2. Overflowing gradient on microbatch 4 of 4 rolls back both params and model_state under donate_argnums.
    p = p_clean
    ss = axft.init_finetune_step_state(
        bundle, p, model_state=ss_clean.model_state, rng_seed=1
    )
    prev_ms = jax.tree.map(np.asarray, ss.model_state)
    for idx, (gf, ov) in enumerate(
        [(1.0, 10.0), (1.0, 20.0), (1.0, 30.0), (jnp.nan, 40.0)]
    ):
        p, ss, info = jitted_donated(
            p, ss, plan.frozen, jnp.asarray(gf), jnp.asarray(ov)
        )
        if idx < 3:
            assert bool(info.all_finite)
        else:
            assert not bool(info.all_finite)
            assert not bool(info.update_applied)
    assert_tree_allclose(p, p_clean)
    assert_tree_allclose(ss.model_state, prev_ms)
    np.testing.assert_allclose(ss.loss_scale.loss_scale, 8.0)

    # 3. Observer-only NaN on microbatch 2 OR 4: model_state rolls back, info.all_finite=False through boundary,
    # dynamic loss scale is NOT halved, and counters.loss_scale_growth_step stays in lockstep with growth_tracker!
    init_ms_ref = jax.tree.map(np.asarray, init_ms)
    for bad_idx in (1, 3):
        p_obs = plan.trainable
        ss_obs = axft.init_finetune_step_state(
            bundle,
            p_obs,
            model_state=jax.tree.map(jnp.asarray, init_ms_ref),
            rng_seed=5,
        )
        obs_vals = [2.0, 4.0, 6.0, 8.0]
        obs_vals[bad_idx] = float("nan")
        seen_finites = []
        for ov in obs_vals:
            p_obs, ss_obs, info_obs = jitted_donated(
                p_obs, ss_obs, plan.frozen, jnp.asarray(1.0), jnp.asarray(ov)
            )
            seen_finites.append(bool(info_obs.all_finite))
        assert seen_finites[:bad_idx] == [True] * bad_idx
        assert seen_finites[bad_idx:] == [False] * (4 - bad_idx)
        assert_tree_allclose(ss_obs.model_state, init_ms_ref)
        # Dynamic loss scale must NOT halve on observer-only NaN!
        np.testing.assert_allclose(ss_obs.loss_scale.loss_scale, 16.0)
        assert (
            int(ss_obs.counters.loss_scale_growth_step)
            == int(ss_obs.loss_scale.growth_tracker)
            == 4
        )
        assert bool(ss_obs.accumulation.all_finite)
        assert not bool(ss_obs.accumulation.pending_model_state_valid)

    # 4. state_policy="frozen" ignores NaN proposed_model_state completely.
    frozen_step = axft.make_finetune_update_step(loss_fn, bundle, state_policy="frozen")
    ss_frz = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state=jax.tree.map(jnp.asarray, init_ms_ref),
        state_policy="frozen",
    )
    assert ss_frz.accumulation.pending_model_state is None
    _, ss_frz_after, info_frz = frozen_step(
        plan.trainable, ss_frz, plan.frozen, jnp.asarray(1.0), jnp.asarray(jnp.nan)
    )
    assert bool(info_frz.all_finite)
    assert_tree_allclose(ss_frz_after.model_state, init_ms_ref)

    # 5. Missing pending_model_state raises ValueError under optimizer_step_aggregate + steps > 1.
    with pytest.raises(ValueError, match="pending_model_state"):
        step(plan.trainable, ss_frz, plan.frozen, jnp.asarray(1.0), jnp.asarray(2.0))


def test_plain_binary_model_state_aggregator_replaces_at_boundary_without_double_counting():
    plan = tiny_plan()
    acc_bundle = _accumulating_bundle(plan)
    ss = axft.init_finetune_step_state(
        acc_bundle,
        plan.trainable,
        model_state={"updates": jnp.asarray(5, dtype=jnp.int32)},
    )
    step_bin = axft.make_finetune_update_step(
        _loss_with_aggregate_state,
        acc_bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=_aggregate_updates,
    )
    p, ss, _ = step_bin(plan.trainable, ss, plan.frozen)
    assert int(ss.model_state["updates"]) == 5  # Not committed mid-window!
    p, ss, info = step_bin(p, ss, plan.frozen)
    assert bool(info.update_applied)
    # 5 + 1 + 1 = 7 (NOT 5 + 7 = 12 double-counted!).
    assert int(ss.model_state["updates"]) == 7


def test_leaf_state_aggregator_globs_flattened_keys_and_freeze_horizon():
    # Custom FlattenedIndexKey PyTree + sequence & dict rules + segment-aware ** and fnmatchcase globs.
    @jax.tree_util.register_pytree_node_class
    class _PairBox:
        def __init__(self, first, second):
            self.first = first
            self.second = second

        def tree_flatten(self):
            return (self.first, self.second), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            del aux
            return cls(children[0], children[1])

    agg_seq = axft.make_leaf_state_aggregator(
        default="latest",
        rules=[
            ("blocks.**.amax", "window_max"),
            ("blocks.*.scale_?", "max"),
            ("box.0", "min"),
            ("box.1", "window_min"),
            (
                lambda path, leaf: len(path) == 1 and str(path[0].key) == "pred",
                ("ema", 0.75),
            ),
        ],
    )
    old_tree = {
        "blocks": {
            "0": {
                "sub": {"amax": jnp.asarray(50.0)},
                "scale_A": jnp.asarray(2.0),
                "scale_a": jnp.asarray(2.0),
            }
        },
        "box": _PairBox(jnp.asarray(1.0), jnp.asarray(1.0)),
        "pred": jnp.asarray(4.0),
        "none_leaf": None,
    }
    prop1 = {
        "blocks": {
            "0": {
                "sub": {"amax": jnp.asarray(3.0)},
                "scale_A": jnp.asarray(5.0),
                "scale_a": jnp.asarray(5.0),
            }
        },
        "box": _PairBox(jnp.asarray(3.0), jnp.asarray(3.0)),
        "pred": jnp.asarray(8.0),
        "none_leaf": None,
    }
    prop2 = {
        "blocks": {
            "0": {
                "sub": {"amax": jnp.asarray(6.0)},
                "scale_A": jnp.asarray(1.0),
                "scale_a": jnp.asarray(1.0),
            }
        },
        "box": _PairBox(jnp.asarray(2.0), jnp.asarray(2.0)),
        "pred": jnp.asarray(12.0),
        "none_leaf": None,
    }
    w1 = agg_seq.seed_window(old_tree, prop1)
    w2 = agg_seq.reduce_window(w1, prop2, jnp.asarray(2, dtype=jnp.int32))
    out = agg_seq.commit_step(old_tree, w2)
    assert float(out["blocks"]["0"]["sub"]["amax"]) == 6.0  # window_max -> replace
    # scale_A matches blocks.*.scale_? (max of 2, 5, 1 = 5), while scale_a also matches scale_? (fnmatchcase ? matches a).
    assert float(out["blocks"]["0"]["scale_A"]) == 5.0
    assert float(out["box"].first) == 1.0  # min across steps (1, 3, 2) -> 1
    assert float(out["box"].second) == 2.0  # window_min (3, 2) -> replace 2
    # pred: mean(8, 12) = 10; ema(0.75 * 4 + 0.25 * 10) = 5.5
    np.testing.assert_allclose(out["pred"], 5.5)
    assert out["none_leaf"] is None

    # Case-sensitivity check via fnmatchcase: "Scale" must NOT match "scale".
    agg_case = axft.make_leaf_state_aggregator(
        default="latest", rules={"Scale": "keep"}
    )
    out_case = agg_case({"scale": jnp.asarray(1.0)}, {"scale": jnp.asarray(9.0)})
    assert float(out_case["scale"]) == 9.0

    # steps == 1 bypasses reduce_window and calls commit_step directly.
    plan = tiny_plan()
    b1 = _bundle(plan, axft.PrecisionConfig())
    agg_ema = axft.make_leaf_state_aggregator(rules={"v": ("ema", 0.5)})
    step1 = axft.make_finetune_update_step(
        lambda m, ms, k: (jnp.sum(m["head"]["w"] ** 2), {"v": jnp.asarray(10.0)}),
        b1,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg_ema,
        freeze_model_state_after_steps=1,
    )
    s1 = axft.init_finetune_step_state(
        b1, plan.trainable, model_state={"v": jnp.asarray(2.0)}
    )
    p1, s1, _ = step1(plan.trainable, s1, plan.frozen)
    np.testing.assert_allclose(s1.model_state["v"], 6.0)
    # Step 2 is frozen (successful_update == 1 == freeze_model_state_after_steps).
    _, s1, _ = step1(p1, s1, plan.frozen)
    np.testing.assert_allclose(s1.model_state["v"], 6.0)

    # freeze_model_state_after_steps also applies to microbatch_sequential.
    step_seq_frz = axft.make_finetune_update_step(
        _loss_with_state,
        b1,
        state_policy="microbatch_sequential",
        freeze_model_state_after_steps=0,
    )
    s_seq = axft.init_finetune_step_state(
        b1, plan.trainable, model_state={"updates": jnp.asarray(3, dtype=jnp.int32)}
    )
    _, s_seq, _ = step_seq_frz(plan.trainable, s_seq, plan.frozen)
    assert int(s_seq.model_state["updates"]) == 3


def test_leaf_state_aggregator_validation_and_loss_bundle_integration():
    plan = tiny_plan()
    b1 = _bundle(plan, axft.PrecisionConfig())
    acc_bundle = _accumulating_bundle(plan)
    agg_ema = axft.make_leaf_state_aggregator(rules={"v": ("ema", 0.5)})

    for bad_pat in ("", "a..b", ".a", "a."):
        with pytest.raises(ValueError):
            axft.make_leaf_state_aggregator(rules={bad_pat: "mean"})
    with pytest.raises(ValueError):
        axft.make_leaf_state_aggregator(rules=[(123, "mean")])  # type: ignore[list-item]
    for bad_spec in (
        "unknown",
        ("ema", True),
        ("ema", -0.1),
        ("ema", 1.0),
        ("ema", float("nan")),
        ("mean", "bad"),
    ):
        with pytest.raises(ValueError):
            axft.make_leaf_state_aggregator(default=bad_spec)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int32"):
        axft.make_leaf_state_aggregator(default="mean")(
            {"cnt": jnp.asarray(1, dtype=jnp.int32)},
            {"cnt": jnp.asarray(2, dtype=jnp.int32)},
        )
    with pytest.raises(ValueError, match="int32"):
        axft.make_leaf_state_aggregator(default=("ema", 0.5))(
            {"cnt": jnp.asarray(1, dtype=jnp.int32)},
            {"cnt": jnp.asarray(2, dtype=jnp.int32)},
        )
    with pytest.raises(ValueError, match="optimizer_step_aggregate"):
        axft.make_finetune_update_step(
            _loss_with_state,
            b1,
            state_policy="frozen",
            model_state_aggregator=agg_ema,
        )
    with pytest.raises(ValueError, match="make_finetune_update_step"):
        axft.make_stateful_loss_scaled_master_update_step(
            plan,
            _loss_with_state,
            acc_bundle,
            state_policy="optimizer_step_aggregate",
            model_state_aggregator=agg_ema,
        )
    for bad_frz in (True, -1, 1.5):
        with pytest.raises(ValueError, match="freeze_model_state_after_steps"):
            axft.make_finetune_update_step(
                _loss_with_state,
                b1,
                freeze_model_state_after_steps=bad_frz,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="step_update"):
        axft.make_accumulating_loss_bundle_update_step(
            lambda m: axft.LossBundle(
                jnp.sum(m["head"]["w"] ** 2),
                jnp.asarray(1.0),
                {},
                {},
                {"v": jnp.asarray(1.0)},
            ),
            b1,
            accumulation=axft.AccumulationConfig(steps=2),
            model_state_aggregator=agg_ema,
        )

    # Valid step_update="replace" aggregator works in make_accumulating_loss_bundle_update_step
    # and NaN bundle.new_model_state rejects the window!
    agg_replace = axft.make_leaf_state_aggregator(
        default="latest", rules={"m": "mean", "mx": "window_max"}
    )
    lb_step = axft.make_accumulating_loss_bundle_update_step(
        lambda m, v: axft.LossBundle(
            jnp.sum(m["head"]["w"] ** 2),
            jnp.asarray(1.0),
            {},
            {},
            {"m": v, "mx": v},
        ),
        b1,
        accumulation=axft.AccumulationConfig(steps=2),
        model_state_aggregator=agg_replace,
    )
    lb_acc = axft.init_accumulation_state(
        plan.trainable, axft.AccumulationConfig(steps=2), bundle=b1
    )
    lb_opt = b1.init(plan.trainable)
    p, lb_opt, lb_acc, _ = lb_step(plan.trainable, lb_opt, lb_acc, jnp.asarray(2.0))
    p, lb_opt, lb_acc, lb_info = lb_step(p, lb_opt, lb_acc, jnp.asarray(6.0))
    assert bool(lb_info.update_applied)
    np.testing.assert_allclose(lb_info.loss_bundle.new_model_state["m"], 4.0)
    np.testing.assert_allclose(lb_info.loss_bundle.new_model_state["mx"], 6.0)
    # NaN new_model_state poisons the LossBundle window!
    p_before = p
    p, lb_opt, lb_acc, _ = lb_step(p, lb_opt, lb_acc, jnp.asarray(jnp.nan))
    p, lb_opt, lb_acc, lb_info_bad = lb_step(p, lb_opt, lb_acc, jnp.asarray(1.0))
    assert not bool(lb_info_bad.all_finite)
    assert not bool(lb_info_bad.update_applied)
    assert_tree_allclose(p, p_before)

    # ("keep", "replace") keeps each window's first microbatch without leaking Window 1 into Window 2.
    agg_keep_replace = axft.make_leaf_state_aggregator(rules={"k": ("keep", "replace")})
    kr_step = jax.jit(
        axft.make_accumulating_loss_bundle_update_step(
            lambda m, v: axft.LossBundle(
                jnp.sum(m["head"]["w"] ** 2),
                jnp.asarray(1.0),
                {},
                {},
                {"k": v},
            ),
            b1,
            accumulation=axft.AccumulationConfig(steps=2),
            model_state_aggregator=agg_keep_replace,
        )
    )
    kr_acc = axft.init_accumulation_state(
        plan.trainable, axft.AccumulationConfig(steps=2), bundle=b1
    )
    kr_opt = b1.init(plan.trainable)
    kr_p = plan.trainable
    for val in (1.0, 2.0):
        kr_p, kr_opt, kr_acc, kr_info = kr_step(
            kr_p, kr_opt, kr_acc, jnp.asarray(val, dtype=jnp.float32)
        )
    assert bool(kr_info.update_applied)
    np.testing.assert_allclose(kr_info.loss_bundle.new_model_state["k"], 1.0)
    for val in (10.0, 20.0):
        kr_p, kr_opt, kr_acc, kr_info = kr_step(
            kr_p, kr_opt, kr_acc, jnp.asarray(val, dtype=jnp.float32)
        )
    assert bool(kr_info.update_applied)
    np.testing.assert_allclose(kr_info.loss_bundle.new_model_state["k"], 10.0)


def test_finetune_update_step_candidate_overflow_rollback_keeps_window_aligned():
    plan = tiny_plan()
    huge_trainable = jax.tree.map(
        lambda x: None if x is None else jnp.full_like(x, 2.5e38),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1.0e38),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        accumulation=axft.AccumulationConfig(steps=4),
    )
    step_state = axft.init_finetune_step_state(
        bundle,
        huge_trainable,
        model_state={"amax": jnp.asarray(0.0, dtype=jnp.float32)},
        rng_seed=0,
    )
    agg = axft.make_leaf_state_aggregator("window_max")

    def loss_fn(model, ms, fk, val_amax):
        del ms, fk
        loss = -sum(jnp.sum(x * 1e-38) for x in jax.tree.leaves(model))
        return loss, {"amax": val_amax}

    step = axft.make_finetune_update_step(
        loss_fn,
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg,
    )
    p = huge_trainable
    for val in (1.0, 2.0, 3.0):
        p, step_state, info = step(
            p, step_state, plan.frozen, jnp.asarray(val, dtype=jnp.float32)
        )
        assert bool(info.all_finite)
        assert not bool(info.update_applied)
    # Microbatch 4 triggers a boundary whose candidate update overflows +inf,
    # rolling back optimizer_state to mini_step=3; accumulation must stay aligned.
    p, step_state, info = step(
        p, step_state, plan.frozen, jnp.asarray(4.0, dtype=jnp.float32)
    )
    assert not bool(info.all_finite)
    assert not bool(info.update_applied)
    assert int(step_state.optimizer_state.mini_step) == 3
    assert int(step_state.accumulation.microsteps_in_window) == 3
    assert bool(step_state.accumulation.pending_model_state_valid)
    np.testing.assert_allclose(step_state.accumulation.pending_model_state["amax"], 3.0)
    np.testing.assert_allclose(step_state.model_state["amax"], 0.0)


@pytest.mark.parametrize(
    "compile_kwargs",
    [
        pytest.param({"ema": axft.EMAConfig(enabled=True, debias=False)}, id="ema"),
        pytest.param({"swa": axft.SWAConfig(enabled=True, start_step=1)}, id="swa"),
        pytest.param(
            {
                "ema": axft.EMAConfig(enabled=True, debias=False),
                "swa": axft.SWAConfig(enabled=True, start_step=1),
                "accumulation": axft.AccumulationConfig(steps=2),
            },
            id="ema_swa_accum",
        ),
        pytest.param({"method": axft.ScheduleFreeConfig()}, id="schedule_free"),
        pytest.param(
            {
                "accumulation": axft.AccumulationConfig(steps=2),
                "group_rules": (axft.GroupRule(role="backbone", freeze_after_steps=1),),
            },
            id="freeze_accum",
        ),
    ],
)
def test_finetune_update_step_supports_donating_both_params_and_step_state(
    compile_kwargs,
):
    plan = tiny_plan()
    bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(total_steps=10),
        **compile_kwargs,
    )
    step_state = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        model_state={"amax": jnp.asarray(1.0), "mean": jnp.asarray(0.0)},
        rng_seed=0,
    )
    agg = axft.make_leaf_state_aggregator(
        rules={"amax": "window_max", "mean": ("ema", 0.9)}
    )

    def loss_fn(model, ms, fk):
        del fk
        loss = sum(jnp.sum(x**2) for x in jax.tree.leaves(model))
        return loss, {"amax": ms["amax"] + 1.0, "mean": ms["mean"] + 0.5}

    step = axft.make_finetune_update_step(
        loss_fn,
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg,
    )
    jstep = jax.jit(step, donate_argnums=(0, 1))
    params = plan.trainable
    for _ in range(3):
        params, step_state, info = jstep(params, step_state, plan.frozen)
        assert bool(info.all_finite)


def test_frozen_group_nan_gradient_rolls_back_accumulated_model_state_without_bias():
    from .helpers import TinyGroup, TinyPlan

    plan = TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=jnp.float32),
            "s": jnp.ones((4, 1), dtype=jnp.float32),
        },
        labels={"w": "latent_decay", "s": "quant_scale_no_decay"},
        group_specs={
            "latent_decay": TinyGroup(
                "latent_decay", "block", 0, 1.0, True, ("quant.latent",)
            ),
            "quant_scale_no_decay": TinyGroup(
                "quant_scale_no_decay", "quant.scale", 0, 1.0, False, ("quant.scale",)
            ),
        },
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        accumulation=axft.AccumulationConfig(steps=4),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=0),),
    )
    agg = axft.make_leaf_state_aggregator(rules={"running": "mean"})

    def loss_fn(model, model_state, forward_key, obs_val, inject_frozen_nan):
        del model_state, forward_key

        @jax.custom_vjp
        def zero_with_optional_nan_grad(x):
            return jnp.sum(x) * 0.0

        def fwd(x):
            return jnp.sum(x) * 0.0, x

        def bwd(x, ct):
            del ct
            return (
                jnp.where(
                    inject_frozen_nan, jnp.full_like(x, jnp.nan), jnp.zeros_like(x)
                ),
            )

        zero_with_optional_nan_grad.defvjp(fwd, bwd)
        loss = jnp.mean(model["w"] ** 2) + zero_with_optional_nan_grad(model["s"])
        return loss, {"running": jnp.asarray(obs_val, dtype=jnp.float32)}

    step = jax.jit(
        axft.make_finetune_update_step(
            loss_fn,
            bundle,
            state_policy="optimizer_step_aggregate",
            model_state_aggregator=agg,
        )
    )
    st = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"running": jnp.asarray(0.0)}
    )
    p = plan.trainable
    for ov, inj in ((10.0, False), (20.0, True), (30.0, False), (40.0, False)):
        p, st, info = step(p, st, plan.frozen, jnp.asarray(ov), jnp.asarray(inj))
    # Even though freeze_groups isolates the frozen NaN at the boundary, the rejected
    # microbatch tainted the model-state window and must roll back rather than commit a biased mean.
    assert not bool(info.all_finite)
    np.testing.assert_allclose(st.model_state["running"], 0.0)
    assert bool(st.accumulation.all_finite)
    assert not bool(st.accumulation.pending_model_state_valid)

    # Next clean 4-microbatch window commits the exact unbiased mean (25.0).
    for ov in (10.0, 20.0, 30.0, 40.0):
        p, st, info = step(p, st, plan.frozen, jnp.asarray(ov), jnp.asarray(False))
    assert bool(info.all_finite)
    assert bool(info.update_applied)
    np.testing.assert_allclose(st.model_state["running"], 25.0)


def _make_fake_lignax_classes():
    """Synthetic PyTrees with __module__='lignax.synthetic' (zero real lignax import)."""

    class _FakeLignaxQArray:
        __module__ = "lignax.synthetic"

        def __init__(self, data):
            self.data = data

    class _FakeLignaxEmpty:
        __module__ = "lignax.synthetic"

    jax.tree_util.register_pytree_node(
        _FakeLignaxQArray,
        lambda node: ((node.data,), None),
        lambda aux, children: _FakeLignaxQArray(children[0]),
    )
    jax.tree_util.register_pytree_node(
        _FakeLignaxEmpty,
        lambda node: ((), None),
        lambda aux, children: _FakeLignaxEmpty(),
    )
    return _FakeLignaxQArray, _FakeLignaxEmpty


_FAKE_LIGNAX_QARRAY, _FAKE_LIGNAX_EMPTY = _make_fake_lignax_classes()


class _NonLignaxWrapper:
    def __init__(self, data):
        self.data = data


jax.tree_util.register_pytree_node(
    _NonLignaxWrapper,
    lambda node: ((node.data,), None),
    lambda aux, children: _NonLignaxWrapper(children[0]),
)


def test_finetune_update_step_dynamic_frozen_projection_avoids_xla_const_capture():
    from .helpers import TinyGroup, TinyPlan

    sentinel = jnp.full((4, 4), 12345.5, dtype=jnp.float32)
    plan = TinyPlan(
        trainable={
            "w": jnp.full((4, 4), 0.9, dtype=jnp.float32),
            "frozen_scale": {"bound": None, "sentinel": None},
        },
        frozen={
            "w": None,
            "frozen_scale": {
                "bound": jnp.asarray(0.25, dtype=jnp.float32),
                "sentinel": sentinel,
            },
        },
        labels={"w": "latent", "frozen_scale": {"bound": None, "sentinel": None}},
        group_specs={
            "latent": TinyGroup("latent", "backbone", 0, 1.0, False, ("quant.latent",))
        },
    )
    traces = {"count": 0}

    def dynamic_project(params, frozen):
        traces["count"] += 1
        bound = frozen["frozen_scale"]["bound"]
        return {
            "w": jnp.clip(params["w"], -bound, bound),
            "frozen_scale": params["frozen_scale"],
        }

    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=0.1, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=dynamic_project,
        project_params_takes_frozen=True,
    )

    def loss_fn(model, model_state, key):
        del key
        return -jnp.sum(model["w"]), model_state

    raw_step = axft.make_finetune_update_step(loss_fn, bundle)
    step = jax.jit(raw_step)
    step_state = axft.init_finetune_step_state(bundle, plan.trainable)

    # Verify frozen arrays are not captured as closed-over jaxpr constants.
    jaxpr = jax.make_jaxpr(raw_step)(plan.trainable, step_state, plan.frozen)
    assert not any(
        getattr(c, "shape", None) == sentinel.shape and bool(jnp.allclose(c, sentinel))
        for c in jaxpr.consts
    )

    # Changing frozen bound across JIT calls updates clipping without retracing.
    p1, step_state, info1 = step(plan.trainable, step_state, plan.frozen)
    assert bool(info1.all_finite)
    assert float(jnp.max(jnp.abs(p1["w"]))) <= 0.25 + 1e-6
    traces_after_first = traces["count"]
    assert traces_after_first >= 1

    tighter_frozen = {
        "w": None,
        "frozen_scale": {
            "bound": jnp.asarray(0.1, dtype=jnp.float32),
            "sentinel": sentinel,
        },
    }
    p2, step_state, info2 = step(p1, step_state, tighter_frozen)
    assert bool(info2.all_finite)
    assert float(jnp.max(jnp.abs(p2["w"]))) <= 0.1 + 1e-6
    assert traces["count"] == traces_after_first


def _make_fake_quantized_plan(*, weight_dtype):
    from .helpers import TinyGroup, TinyPlan

    return TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=weight_dtype),
            "q": _FAKE_LIGNAX_QARRAY(None),
        },
        frozen={
            "w": None,
            "q": _FAKE_LIGNAX_QARRAY(jnp.ones((4, 4), dtype=jnp.int8)),
        },
        labels={"w": "backbone", "q": _FAKE_LIGNAX_QARRAY(None)},
        group_specs={"backbone": TinyGroup("backbone", "backbone", 0, 1.0, False, ())},
    )


def _invoke_non_composite_builder(builder_name, plan, bundle):
    plain_loss = lambda model: jnp.sum(model["w"])
    stateful_loss = lambda model, st, key: (jnp.sum(model["w"]), st)
    bundle_loss = lambda model: axft.LossBundle(
        loss_sum=jnp.sum(model["w"]),
        normalizer=jnp.asarray(1.0),
        metrics_sums={},
        metric_normalizers={},
        new_model_state=None,
    )
    builders = {
        "make_update_step": lambda: axft.make_update_step(plain_loss, bundle),
        "make_plan_update_step": lambda: axft.make_plan_update_step(
            plan, plain_loss, bundle
        ),
        "make_master_update_step": lambda: axft.make_master_update_step(
            plain_loss, bundle
        ),
        "make_plan_master_update_step": lambda: axft.make_plan_master_update_step(
            plan, plain_loss, bundle
        ),
        "make_loss_scaled_master_update_step": lambda: (
            axft.make_loss_scaled_master_update_step(plain_loss, bundle)
        ),
        "make_plan_loss_scaled_master_update_step": lambda: (
            axft.make_plan_loss_scaled_master_update_step(plan, plain_loss, bundle)
        ),
        "make_stateful_loss_scaled_master_update_step": lambda: (
            axft.make_stateful_loss_scaled_master_update_step(
                plan, stateful_loss, bundle
            )
        ),
        "make_loss_bundle_update_step": lambda: axft.make_loss_bundle_update_step(
            bundle_loss, bundle
        ),
        "make_plan_loss_bundle_update_step": lambda: (
            axft.make_plan_loss_bundle_update_step(plan, bundle_loss, bundle)
        ),
        "make_accumulating_loss_bundle_update_step": lambda: (
            axft.make_accumulating_loss_bundle_update_step(
                bundle_loss, bundle, accumulation=axft.AccumulationConfig(steps=2)
            )
        ),
        "make_sam_step": lambda: axft.make_sam_step(
            plan=plan, base_optimizer=bundle, loss_fn=plain_loss
        ),
        "make_stateful_sam_step": lambda: axft.make_stateful_sam_step(
            plan=plan, base_optimizer=bundle, loss_fn=stateful_loss
        ),
    }
    return builders[builder_name]()


@pytest.mark.parametrize(
    "builder_name",
    [
        "make_update_step",
        "make_plan_update_step",
        "make_master_update_step",
        "make_plan_master_update_step",
        "make_loss_scaled_master_update_step",
        "make_plan_loss_scaled_master_update_step",
        "make_stateful_loss_scaled_master_update_step",
        "make_loss_bundle_update_step",
        "make_plan_loss_bundle_update_step",
        "make_accumulating_loss_bundle_update_step",
        "make_sam_step",
        "make_stateful_sam_step",
    ],
)
def test_non_composite_builders_reject_dynamic_frozen_projection_without_prior_warning(
    builder_name,
):
    import warnings

    # Include both BF16 masters (would otherwise warn in _check_direct_precision)
    # and a quantized frozen payload (would otherwise warn in _plan_loss) so we prove
    # _require_unary_projection raises ValueError ahead of every warning!
    plan = _make_fake_quantized_plan(weight_dtype=jnp.bfloat16)
    bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.bf16_mixed_precision(),
        project_params_fn=lambda p, f: p,
        project_params_takes_frozen=True,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(
            ValueError, match="make_finetune_update_step.*make_finetune_sam_step"
        ):
            _invoke_non_composite_builder(builder_name, plan, bundle)
    assert caught == []


@pytest.mark.parametrize(
    "builder_name",
    [
        "make_plan_update_step",
        "make_plan_master_update_step",
        "make_plan_loss_scaled_master_update_step",
        "make_stateful_loss_scaled_master_update_step",
        "make_plan_loss_bundle_update_step",
        "make_sam_step",
        "make_stateful_sam_step",
    ],
)
def test_plan_closing_builders_warn_on_lignax_frozen_payload_with_external_frame(
    builder_name,
):
    import warnings

    plan = _make_fake_quantized_plan(weight_dtype=jnp.float32)
    bundle = axft.compile_optimizer(
        plan, schedule=axft.ScheduleConfig(kind="constant", total_steps=4)
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _invoke_non_composite_builder(builder_name, plan, bundle)

    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert caught[0].filename == __file__
    msg = str(caught[0].message)
    for required in (
        "make_finetune_update_step",
        "make_finetune_sam_step",
        "init_finetune_step_state(bundle, plan.trainable)",
        "donate_argnums=(0, 1)",
    ):
        assert required in msg


def test_plan_closing_builders_skip_warning_for_non_quantized_or_duck_typed_plans():
    import warnings

    from .helpers import TinyGroup, TinyPlan

    # 1. Zero-array lignax node, int32 frequency_indices, and non-lignax wrapper: zero warnings.
    plan = TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=jnp.float32),
            "aux": {
                "empty_quantizer": _FAKE_LIGNAX_EMPTY(),
                "frequency_indices": None,
                "other_wrapper": _NonLignaxWrapper(None),
            },
        },
        frozen={
            "w": None,
            "aux": {
                "empty_quantizer": _FAKE_LIGNAX_EMPTY(),
                "frequency_indices": jnp.arange(4, dtype=jnp.int32),
                "other_wrapper": _NonLignaxWrapper(jnp.ones((2, 2), dtype=jnp.int8)),
            },
        },
        labels={
            "w": "backbone",
            "aux": {
                "empty_quantizer": _FAKE_LIGNAX_EMPTY(),
                "frequency_indices": None,
                "other_wrapper": _NonLignaxWrapper(None),
            },
        },
        group_specs={"backbone": TinyGroup("backbone", "backbone", 0, 1.0, False, ())},
    )
    bundle = axft.compile_optimizer(
        plan, schedule=axft.ScheduleConfig(kind="constant", total_steps=4)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        axft.make_plan_update_step(plan, lambda m: jnp.sum(m["w"]), bundle)
    assert caught == []

    # 2. Duck-typed plan without `.frozen` attribute: zero warnings.
    class _DuckPlan:
        def __init__(self, base):
            self.trainable = base.trainable
            self.labels = base.labels
            self.group_specs = base.group_specs

        def combine(self, trainable):
            return trainable

    duck = _DuckPlan(plan)
    assert not hasattr(duck, "frozen")
    with warnings.catch_warnings(record=True) as caught_duck:
        warnings.simplefilter("always")
        axft.make_plan_update_step(duck, lambda m: jnp.sum(m["w"]), bundle)
    assert caught_duck == []
