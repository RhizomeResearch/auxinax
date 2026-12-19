"""Precision modes of the composite training steps and their reports."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.training as axt

from .helpers import TinyGroup, TinyPlan, assert_tree_allclose


def _plan(dtype, values=(1.0, -2.0, 0.5, 3.0)) -> TinyPlan:
    return TinyPlan(
        trainable={"w": jnp.asarray(values, dtype=dtype)},
        labels={"w": "head"},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, False)},
    )


def _bundle(plan, precision, *, base_lr=1e-2, **kwargs) -> axt.OptimizerBundle:
    return axt.compile_optimizer(
        plan,
        optimizer=axt.OptimizerConfig(base_lr=base_lr, weight_decay=0.0),
        schedule=axt.ScheduleConfig(kind="constant", total_steps=100),
        gradient_policy=axt.GradientPolicy(clip_global_norm=None),
        precision=precision,
        **kwargs,
    )


def _quadratic_loss(model, model_state, key, target):
    del key
    return jnp.sum((model["w"].astype(jnp.float32) - target) ** 2), model_state


def _scaled_linear_loss(model, model_state, key, factor):
    del key
    return jnp.sum(model["w"].astype(jnp.float32)) * factor, model_state


_MODES = {
    "full_precision": (jnp.float32, axt.PrecisionConfig()),
    "master_mixed_precision": (jnp.bfloat16, axt.bf16_mixed_precision()),
    "fp16_dynamic_loss_scale": (
        jnp.float16,
        axt.fp16_mixed_precision(static_loss_scale=2.0**8),
    ),
    "master_free_stochastic": (jnp.bfloat16, axt.bf16_master_free_precision()),
}


@pytest.mark.parametrize("mode", _MODES)
def test_train_step_trains_under_jit_and_scan_in_each_mode(mode):
    dtype, precision = _MODES[mode]
    plan = _plan(dtype)
    bundle = _bundle(plan, precision)
    state = axt.init_train_state(bundle, plan.trainable, rng_seed=0)
    step = axt.make_train_step(_quadratic_loss, bundle)

    @jax.jit
    def train(params, state):
        def body(carry, _):
            params, state, info = step(*carry, plan.frozen, jnp.zeros(4))
            return (params, state), info.value

        return jax.lax.scan(body, (params, state), length=20)

    (params, state), losses = train(plan.trainable, state)

    assert params["w"].dtype == dtype
    assert losses[-1] < losses[0]
    assert int(state.counters.successful_update) == 20
    keeps_masters = bundle.report.precision.master_params
    assert (state.master_params is not None) == keeps_masters
    if keeps_masters:
        assert state.master_params["w"].dtype == jnp.float32
        np.testing.assert_array_equal(
            params["w"], state.master_params["w"].astype(dtype)
        )


def test_master_free_stochastic_rounding_keeps_updates_below_bf16_spacing():
    plan = _plan(jnp.bfloat16, values=np.ones(4096))
    # Adam's constant-gradient step is the learning rate: a quarter of the
    # BF16 spacing below one, which round-to-nearest discards.
    learning_rate = 2.0**-10
    steps = 8
    means = {}
    for rounding in ("nearest", "stochastic"):
        precision = axt.PrecisionConfig(
            master_params="never", parameter_rounding=rounding
        )
        bundle = _bundle(plan, precision, base_lr=learning_rate)
        state = axt.init_train_state(bundle, plan.trainable, rng_seed=3)
        step = jax.jit(axt.make_train_step(_scaled_linear_loss, bundle))
        params = plan.trainable
        for _ in range(steps):
            params, state, info = step(params, state, plan.frozen, jnp.asarray(1.0))
            assert bool(info.update_applied)
        assert state.master_params is None
        assert params["w"].dtype == jnp.bfloat16
        means[rounding] = float(jnp.mean(params["w"].astype(jnp.float32)))

    assert means["nearest"] == 1.0
    np.testing.assert_allclose(
        1.0 - means["stochastic"], steps * learning_rate, rtol=0.05
    )


def test_stochastic_rounding_stream_advances_only_with_applied_updates():
    plan = _plan(jnp.bfloat16)
    bundle = _bundle(plan, axt.bf16_master_free_precision())
    initial = axt.init_train_state(bundle, plan.trainable, rng_seed=0)
    step = jax.jit(axt.make_train_step(_scaled_linear_loss, bundle))

    params, rejected, info = step(
        plan.trainable, initial, plan.frozen, jnp.asarray(jnp.inf)
    )
    assert not bool(info.update_applied)
    assert_tree_allclose(params, plan.trainable)
    assert_tree_allclose(rejected.rng, initial.rng)

    params, accepted, info = step(params, rejected, plan.frozen, jnp.asarray(1.0))
    assert bool(info.update_applied)
    assert not jnp.array_equal(
        accepted.rng.stochastic_rounding, initial.rng.stochastic_rounding
    )
    replayed, _, _ = step(plan.trainable, initial, plan.frozen, jnp.asarray(1.0))
    np.testing.assert_array_equal(replayed["w"], params["w"])


def test_stochastic_rounding_requires_rng_and_an_rng_aware_helper():
    plan = _plan(jnp.bfloat16)
    bundle = _bundle(plan, axt.bf16_master_free_precision())
    stateful = axt.make_stateful_loss_scaled_master_update_step(
        plan, _scaled_linear_loss, bundle
    )

    with pytest.raises(ValueError, match="RNGStreams.stochastic_rounding"):
        stateful(
            plan.trainable,
            None,
            bundle.init(plan.trainable),
            None,
            None,
            None,
            jnp.asarray(1.0),
        )
    for make in (
        lambda: axt.make_master_update_step(lambda p: jnp.sum(p["w"]), bundle),
        lambda: axt.make_loss_scaled_master_update_step(
            lambda p: jnp.sum(p["w"]), bundle
        ),
        lambda: axt.make_update_step(lambda p: jnp.sum(p["w"]), bundle),
    ):
        with pytest.raises(ValueError, match="parameter_rounding='stochastic'"):
            make()


def test_direct_update_helpers_warn_about_ignored_precision_policy():
    def loss(params):
        return jnp.sum(params["w"].astype(jnp.float32))

    masters = _bundle(_plan(jnp.bfloat16), axt.bf16_mixed_precision())
    scaled = _bundle(_plan(jnp.float16), axt.fp16_mixed_precision())

    with pytest.warns(UserWarning, match="ignores the bundle's master parameters;"):
        axt.make_update_step(loss, masters)
    with pytest.warns(UserWarning, match="master parameters and loss scaling"):
        axt.make_update_step(loss, scaled)


def test_candidate_overflow_is_rejected_without_lowering_the_loss_scale():
    # A finite gradient whose update leaves the float16 range must be rejected
    # without being mistaken for a gradient overflow.
    plan = _plan(jnp.float16, values=(65000.0,))
    precision = axt.fp16_mixed_precision(static_loss_scale=8.0)
    bundle = _bundle(plan, precision, base_lr=1000.0)
    initial = axt.init_train_state(bundle, plan.trainable)
    step = axt.make_train_step(_scaled_linear_loss, bundle)

    params, state, info = step(plan.trainable, initial, plan.frozen, jnp.asarray(-1.0))

    assert bool(info.grads_finite)
    assert not bool(info.all_finite) and not bool(info.update_applied)
    assert_tree_allclose(params, plan.trainable)
    assert_tree_allclose(state.master_params, initial.master_params)
    assert float(state.loss_scale.loss_scale) == 8.0
    assert int(state.counters.attempted_update) == 1
    assert int(state.counters.successful_update) == 0


def test_nonfinite_moments_roll_back_the_step_with_a_finite_direction():
    plan = _plan(jnp.bfloat16)
    precision = replace(
        axt.bf16_mixed_precision(),
        loss_scale="dynamic",
        static_loss_scale=2.0,
        growth_interval=1,
    )
    bundle = _bundle(plan, precision)
    initial = axt.init_train_state(bundle, plan.trainable, rng_seed=9)
    step = jax.jit(axt.make_train_step(_scaled_linear_loss, bundle))
    params, state, info = step(plan.trainable, initial, plan.frozen, jnp.float32(1e30))
    assert (
        bool(info.grads_finite)
        and not bool(info.all_finite)
        and not bool(info.update_applied)
    )
    assert_tree_allclose(params, plan.trainable)
    assert_tree_allclose(state.optimizer_state, initial.optimizer_state)
    assert_tree_allclose(state.rng, initial.rng)
    assert state.loss_scale.loss_scale == 2.0
    _, recovered, info = step(params, state, plan.frozen, jnp.float32(1.0))
    assert bool(info.update_applied)
    assert recovered.loss_scale.loss_scale == 4.0


def test_dynamic_loss_scale_stays_within_its_bounds():
    plan = _plan(jnp.float16)
    precision = axt.PrecisionConfig(
        loss_scale="dynamic",
        static_loss_scale=4.0,
        min_loss_scale=2.0,
        max_loss_scale=8.0,
        growth_interval=1,
    )
    bundle = _bundle(plan, precision)
    step = jax.jit(
        axt.make_loss_scaled_master_update_step(
            lambda params, factor: jnp.sum(params["w"].astype(jnp.float32)) * factor,
            bundle,
        )
    )
    visible = plan.trainable
    master = axt.make_master_params(visible, precision)
    opt_state = bundle.init(master)
    scale = axt.init_loss_scale_state(precision)

    observed = []
    for factor in (1.0, 1.0, jnp.inf, jnp.inf, jnp.inf):
        visible, master, opt_state, scale, _, _ = step(
            visible, master, opt_state, scale, jnp.asarray(factor)
        )
        observed.append(float(scale.loss_scale))

    assert observed == [8.0, 8.0, 4.0, 2.0, 2.0]


def test_sam_train_step_matches_stateful_sam_without_masters():
    plan = _plan(jnp.float32)
    bundle = _bundle(plan, axt.PrecisionConfig())
    rng = axt.init_rng_streams(7)
    state = axt.init_train_state(bundle, plan.trainable, rng=rng)
    target = jnp.full(4, 3.0)

    composite = axt.make_sam_train_step(
        plan=plan, base_optimizer=bundle, loss_fn=_quadratic_loss
    )
    direct = axt.make_stateful_sam_step(
        plan=plan, base_optimizer=bundle, loss_fn=_quadratic_loss
    )
    params, state, info = composite(plan.trainable, state, plan.frozen, target)
    expected, opt_state, _, rng, _ = direct(
        plan.trainable, bundle.init(plan.trainable), None, rng, target
    )

    assert bool(info.update_applied)
    assert float(info.perturbed_loss) > float(info.loss)
    assert_tree_allclose(params, expected)
    assert_tree_allclose(state.optimizer_state, opt_state)
    assert_tree_allclose(state.rng, rng)
    assert int(state.counters.successful_update) == 1


def test_sam_train_step_updates_masters_and_backs_off_on_overflow():
    plan = _plan(jnp.float16)
    precision = axt.fp16_mixed_precision(static_loss_scale=8.0)
    bundle = _bundle(plan, precision)
    initial = axt.init_train_state(bundle, plan.trainable)
    step = jax.jit(
        axt.make_sam_train_step(
            plan=plan, base_optimizer=bundle, loss_fn=_quadratic_loss
        )
    )

    params, state, info = step(plan.trainable, initial, plan.frozen, jnp.full(4, 3.0))
    assert bool(info.update_applied)
    assert params["w"].dtype == jnp.float16
    assert state.master_params["w"].dtype == jnp.float32
    np.testing.assert_array_equal(
        params["w"], state.master_params["w"].astype(jnp.float16)
    )
    assert not jnp.array_equal(state.master_params["w"], initial.master_params["w"])

    rejected_params, rejected, info = step(
        params, state, plan.frozen, jnp.full(4, jnp.inf)
    )
    assert not bool(info.all_finite)
    assert int(info.failed_pass) == 1
    assert_tree_allclose(rejected_params, params)
    assert_tree_allclose(rejected.master_params, state.master_params)
    assert float(rejected.loss_scale.loss_scale) == 4.0
    assert int(rejected.counters.successful_update) == 1


def test_train_steps_require_masters_in_step_state():
    plan = _plan(jnp.bfloat16)
    bundle = _bundle(plan, axt.bf16_mixed_precision())
    state = replace(axt.init_train_state(bundle, plan.trainable), master_params=None)
    step = axt.make_train_step(_quadratic_loss, bundle)

    with pytest.raises(ValueError, match="master_params is None"):
        step(plan.trainable, state, plan.frozen, jnp.zeros(4))


def test_step_state_rejects_masters_with_less_precision_than_visible_params():
    plan = _plan(jnp.float32)
    bundle = _bundle(plan, axt.PrecisionConfig(master_params="always"))

    with pytest.raises(ValueError, match="expected at least float32"):
        axt.init_train_state(
            bundle,
            plan.trainable,
            master_params={"w": plan.trainable["w"].astype(jnp.bfloat16)},
        )
    with pytest.raises(ValueError, match="shape"):
        axt.init_train_state(bundle, plan.trainable, master_params={"w": jnp.ones(3)})


@pytest.mark.parametrize(
    ("dtype", "precision"),
    (
        (jnp.float32, axt.PrecisionConfig()),
        (jnp.bfloat16, axt.PrecisionConfig(master_params="never")),
        (jnp.bfloat16, axt.bf16_master_free_precision()),
    ),
)
def test_masters_are_rejected_when_the_policy_keeps_none(dtype, precision):
    plan = _plan(dtype)
    bundle = _bundle(plan, precision)
    masters = {"w": plan.trainable["w"].astype(jnp.float32)}
    step = axt.make_stateful_loss_scaled_master_update_step(
        plan, _quadratic_loss, bundle
    )

    with pytest.raises(ValueError, match="keeps no master parameters"):
        axt.init_train_state(bundle, plan.trainable, master_params=masters)
    with pytest.raises(ValueError, match="keeps no master parameters"):
        step(
            plan.trainable,
            masters,
            bundle.init(masters),
            None,
            None,
            axt.init_rng_streams(0),
            jnp.zeros(4),
        )


def test_step_state_keeps_float32_masters_supplied_for_bf16_params():
    weights = jnp.asarray([1.0, -2.0, 0.5, 3.001], dtype=jnp.float32)
    plan = _plan(jnp.bfloat16, values=weights)
    bundle = _bundle(plan, axt.bf16_mixed_precision())

    state = axt.init_train_state(bundle, plan.trainable, master_params={"w": weights})

    np.testing.assert_array_equal(state.master_params["w"], weights)
    assert not np.array_equal(state.master_params["w"], plan.trainable["w"])


def test_complex_low_precision_trainables_keep_complex_masters():
    trainable = {
        "w": jnp.asarray([1.0, 2.0], dtype=jnp.bfloat16),
        "z": jnp.asarray([1 + 1j, 2 - 1j], dtype=jnp.complex64),
    }
    plan = TinyPlan(
        trainable=trainable,
        labels={"w": "head", "z": "head"},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, False)},
    )
    bundle = _bundle(plan, axt.bf16_mixed_precision())
    state = axt.init_train_state(bundle, trainable)

    def loss(model, model_state, key):
        del key
        value = jnp.sum(model["w"].astype(jnp.float32) ** 2)
        return value + jnp.sum(jnp.abs(model["z"]) ** 2), model_state

    params, state, info = axt.make_train_step(loss, bundle)(
        trainable, state, plan.frozen
    )

    assert bool(info.update_applied)
    assert state.master_params["z"].dtype == jnp.complex64
    assert params["z"].dtype == jnp.complex64
    assert jnp.all(jnp.abs(params["z"].imag) < jnp.abs(trainable["z"].imag))


def test_complex_sam_perturbs_uphill_and_kron_descends():
    plan = _plan(jnp.complex64, values=((1j, 1j), (1j, 1j)))
    bundle = axt.hybrid_kron_adam_from_plan(
        plan,
        total_steps=2,
        base_lr=0.1,
        schedule="constant",
        weight_decay=0.0,
        clip_global_norm=None,
        preconditioner_update_probability=0.0,
    )
    step = axt.make_sam_step(
        plan=plan,
        base_optimizer=bundle,
        config=axt.SAMConfig(rho=0.2),
        loss_fn=lambda m: jnp.sum(jnp.abs(m["w"]) ** 2),
    )
    params, _, info = jax.jit(step)(plan.trainable, bundle.init(plan.trainable))
    # Equal gradients split the perturbation radius over four entries.
    # With no refit Kron's initial gain normalizes the second gradient to 1j.
    np.testing.assert_allclose(info.perturbed_loss, 4 * (1 + 0.2 / 2) ** 2, rtol=1e-6)
    np.testing.assert_allclose(params["w"], (1 - 0.1) * 1j, rtol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "precision", "mode", "masters"),
    (
        (jnp.float32, axt.PrecisionConfig(), "full_precision", ()),
        (
            jnp.bfloat16,
            axt.bf16_mixed_precision(),
            "master_mixed_precision",
            ("float32",),
        ),
        (
            jnp.float16,
            axt.fp16_mixed_precision(),
            "master_mixed_precision",
            ("float32",),
        ),
        (jnp.bfloat16, axt.bf16_master_free_precision(), "master_free_stochastic", ()),
        (
            jnp.bfloat16,
            axt.PrecisionConfig(master_params="never"),
            "master_free_nearest",
            (),
        ),
    ),
)
def test_precision_report_describes_the_resolved_mode(dtype, precision, mode, masters):
    plan = _plan(dtype)
    report = _bundle(plan, precision).report

    assert report.precision.mode == mode
    assert report.precision.master_param_dtypes == masters
    assert report.precision.trainable_dtypes == (jnp.dtype(dtype).name,)
    assert report.precision.visible_param_bytes == 4 * jnp.dtype(dtype).itemsize
    assert report.precision.master_param_bytes == (16 if masters else 0)
    assert mode in str(report)
    manifest = _bundle(plan, precision).manifest()
    assert manifest["resolved_precision"] == report.precision.to_dict()


def test_precision_report_describes_moment_rounding():
    plan = _plan(jnp.bfloat16)
    bf16_moments = axt.PrecisionConfig(moment_dtype=jnp.bfloat16)

    adamw = axt.adamw_from_plan(plan, total_steps=4, precision=bf16_moments)
    assert adamw.report.precision.moment_storage == "bfloat16"
    assert adamw.report.precision.moment_rounding == "stochastic"
    galore = axt.galore_adamw_from_plan(
        _plan(jnp.bfloat16, values=np.ones((4, 4))),
        total_steps=4,
        galore=axt.GaLoreConfig(rank=1),
        precision=bf16_moments,
    )
    assert galore.report.precision.moment_rounding == "nearest"
    quantized = axt.adamw8_from_plan(plan, total_steps=4)
    assert quantized.report.precision.moment_storage == "blockwise8+float32_fallback"


def test_builders_accept_precision_and_reject_conflicting_shorthands():
    plan = _plan(jnp.bfloat16)
    bundle = axt.adamw_from_plan(
        plan, total_steps=4, precision=axt.bf16_master_free_precision()
    )
    assert bundle.precision_config == axt.bf16_master_free_precision()

    with pytest.raises(ValueError, match="moment_dtype conflicts"):
        axt.adamw_from_plan(
            plan,
            total_steps=4,
            moment_dtype=jnp.float32,
            precision=axt.PrecisionConfig(moment_dtype=jnp.bfloat16),
        )
    with pytest.raises(ValueError, match="preconditioner_dtype conflicts"):
        axt.hybrid_kron_adam_from_plan(
            plan,
            total_steps=4,
            preconditioner_dtype=jnp.bfloat16,
            precision=axt.PrecisionConfig(),
        )
    with pytest.raises(ValueError, match="kron_adam only"):
        axt.adamw_from_plan(
            plan,
            total_steps=4,
            precision=axt.PrecisionConfig(preconditioner_dtype=jnp.bfloat16),
        )
    kron = axt.hybrid_kron_adam_from_plan(
        plan, total_steps=4, preconditioner_dtype=jnp.bfloat16
    )
    assert kron.precision_config.preconditioner_dtype == jnp.bfloat16


@pytest.mark.parametrize(
    ("dtype", "precision", "kwargs", "match"),
    (
        (
            jnp.float16,
            axt.PrecisionConfig(master_params="never", parameter_rounding="stochastic"),
            {},
            "bfloat16 parameters only",
        ),
        (
            jnp.float32,
            axt.PrecisionConfig(master_params="never", parameter_rounding="stochastic"),
            {},
            "requires bfloat16",
        ),
        (
            jnp.bfloat16,
            axt.PrecisionConfig(accumulation_dtype=jnp.bfloat16),
            {},
            "must match",
        ),
    ),
)
def test_compile_rejects_precision_the_plan_cannot_honor(
    dtype, precision, kwargs, match
):
    with pytest.raises(ValueError, match=match):
        _bundle(_plan(dtype), precision, **kwargs)


def test_compile_inherits_moment_dtype_for_state_quantization_fallback():
    plan = _plan(jnp.bfloat16)
    bundle = _bundle(
        plan,
        axt.PrecisionConfig(moment_dtype=jnp.bfloat16),
        state_quantization=axt.StateQuantizationConfig(enabled=True),
    )
    state = bundle.init(plan.trainable)
    mu_w = next(
        x
        for x in jax.tree.leaves(state)
        if hasattr(x, "shape") and x.shape == plan.trainable["w"].shape
    )
    assert mu_w.dtype == jnp.bfloat16


@pytest.mark.parametrize("split", [False, True], ids=["master_free", "split"])
def test_stochastic_rounding_noise_differs_across_partitions_not_replicas(split):
    plan = _plan(jnp.bfloat16, values=np.ones(256))
    axes = ("data", "model", "tensor")
    precision = (
        axt.bf16_split_master_precision(stochastic_rounding=True)
        if split
        else axt.bf16_master_free_precision()
    )

    def rounded(partition_axes):
        bundle = axt.compile_optimizer(
            plan,
            # Leave a fractional step on both the BF16 and residual grids.
            optimizer=axt.OptimizerConfig(base_lr=0.00103, weight_decay=0.0),
            schedule=axt.ScheduleConfig(kind="constant", total_steps=10),
            gradient_policy=axt.GradientPolicy(
                clip_global_norm=None,
                axis_name=axes,
                partition_axis_names=partition_axes,
                replicated_axis_names="data",
            ),
            precision=precision,
        )
        state = axt.init_train_state(bundle, plan.trainable, rng_seed=0)
        step = axt.make_train_step(_scaled_linear_loss, bundle)

        def shard_step(params, state):
            params, state, _ = step(params, state, plan.frozen, jnp.asarray(1.0))
            return state.master_params["w"] if split else params["w"]

        mapped = shard_step
        for axis in reversed(axes):
            mapped = jax.vmap(mapped, in_axes=(None, None), axis_name=axis, axis_size=2)
        return np.asarray(jax.jit(mapped)(plan.trainable, state))

    shards = rounded(axes[1:])
    np.testing.assert_array_equal(rounded(None), shards)
    np.testing.assert_array_equal(shards[0], shards[1])
    assert len({row.tobytes() for row in shards[0].reshape(4, -1)}) == 4
