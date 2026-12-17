"""Applied-update outcomes and complete-window lifecycle tests."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax.finetune as axft
from auxinax import apply_updates

from .helpers import ARRAY_LIMITS, TinyGroup, TinyPlan, tiny_plan


def _plan(dtype=jnp.float32):
    return TinyPlan(
        trainable={"w": jnp.array([1.0], dtype=dtype)},
        labels={"w": "head"},
        group_specs={
            "head": TinyGroup("head", "head", None, 1.0, True),
        },
    )


def _outcome(status):
    """Return the single outcome ``UpdateStatus`` reports."""
    flags = {
        name: bool(getattr(status, name))
        for name in ("accumulating", "update_applied", "window_discarded")
    }
    assert sum(flags.values()) == 1, flags
    return next(name for name, value in flags.items() if value)


def _assert_trees_equal(actual, expected):
    # ``jnp.array_equal`` keeps NaN unequal to NaN, unlike ``np.testing``.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, left), right in zip(
        jax.tree_util.tree_leaves_with_path(actual),
        jax.tree.leaves(expected),
        strict=True,
    ):
        assert bool(jnp.array_equal(left, right)), jax.tree_util.keystr(path)


def _bundle(plan, *, steps=2, averaging=True):
    return axft.adamw_from_plan(
        plan,
        total_steps=12,
        base_lr=0.1,
        weight_decay=0.1,
        b1=0.0,
        b2=0.0,
        schedule="constant",
        clip_global_norm=None,
        accumulation_steps=steps,
        ema=axft.EMAConfig(enabled=averaging, decay=0.5),
        swa=axft.SWAConfig(enabled=averaging, start_step=1 if averaging else None),
    )


@pytest.mark.parametrize("kind", ["direct", "master", "bundle", "sam"])
def test_guard_rejects_nonfinite_objective_with_finite_gradient(kind):
    plan = _plan()
    bundle = _bundle(plan, steps=1, averaging=False)
    params = plan.trainable
    state = bundle.init(params)

    def loss(p):
        return p["w"].sum() + jnp.nan

    if kind == "bundle":

        def objective(p):
            return axft.LossBundle(loss(p), jnp.array(1.0), {}, {}, None)

        step = axft.make_loss_bundle_update_step(objective, bundle)
    elif kind == "sam":
        step = axft.make_sam_step(plan=plan, loss_fn=loss, base_optimizer=bundle)
    elif kind == "master":
        step = axft.make_master_update_step(loss, bundle)
        new, _, state, _ = jax.jit(step)(params, None, state)
    else:
        step = axft.make_update_step(loss, bundle)
    if kind != "master":
        new, state, _ = jax.jit(step)(params, state)
    _assert_trees_equal(new, params)
    assert int(state.total_nonfinite) == 1


@pytest.mark.parametrize("named_partitions", [False, True])
def test_fp16_microbatch_sum_reaches_adam_in_fp32(named_partitions):
    plan = _plan()

    def adamw(accumulation):
        return axft.adamw_from_plan(
            plan,
            total_steps=4,
            schedule="constant",
            clip_global_norm=None,
            weight_decay=0.0,
            axis_name="model" if named_partitions else None,
            accumulation=accumulation,
        )

    bundle = adamw(axft.AccumulationConfig(steps=2, normalization="none"))
    reference = adamw(axft.AccumulationConfig())
    params = plan.trainable

    def compare(value):
        grad = {"w": jnp.full_like(params["w"], value, dtype=jnp.float16)}
        pending, state, first = bundle.update_with_status(
            grad, bundle.init(params), params
        )
        actual, _, last = bundle.update_with_status(grad, state, params)
        expected, _ = reference.update(
            {"w": 2 * grad["w"].astype(jnp.float32)}, reference.init(params), params
        )
        return (
            pending["w"],
            actual["w"],
            expected["w"],
            first.accumulating,
            last.update_applied,
        )

    compare = jax.vmap(compare, axis_name="model")
    pending, actual, expected, first, last = jax.jit(compare)(
        jnp.array([60_000.0, 50_000.0])
    )
    assert bool(jnp.all(first)) and bool(jnp.all(last))
    np.testing.assert_array_equal(pending, 0)
    np.testing.assert_allclose(actual, expected, rtol=2e-6)


@pytest.mark.parametrize("use_jit", (False, True))
@pytest.mark.parametrize("bad_position", (0, 1))
def test_discarded_window_does_not_advance_averages_or_poison_next_window(
    use_jit, bad_position
):
    plan = _plan()
    bundle = _bundle(plan)
    update = (
        jax.jit(bundle.update_with_status) if use_jit else bundle.update_with_status
    )
    params = plan.trainable
    state = bundle.init(params)
    events = []
    for factor in (1.0, 1.0):
        grads = {"w": jnp.full_like(params["w"], factor)}
        updates, state, status = update(grads, state, params)
        params = apply_updates(params, updates, stochastic=False)
        events.append(status)
    assert [_outcome(event) for event in events] == ["accumulating", "update_applied"]
    assert int(state.step) == int(state.ema_count) == int(state.swa_count) == 1
    accepted_params = params
    accepted_inner = state.inner_state.inner_opt_state.inner_state

    for position in range(2):
        factor = jnp.nan if position == bad_position else 1.0
        grads = {"w": jnp.full_like(params["w"], factor)}
        updates, state, status = update(grads, state, params)
        params = apply_updates(params, updates, stochastic=False)
    assert _outcome(status) == "window_discarded"
    assert int(status.microsteps_in_window) == 0
    assert int(state.step) == int(state.ema_count) == int(state.swa_count) == 1
    assert int(state.inner_state.gradient_step) == 2
    assert int(state.inner_state.inner_opt_state.total_nonfinite) == 1
    np.testing.assert_array_equal(params["w"], accepted_params["w"])
    _assert_trees_equal(state.inner_state.inner_opt_state.inner_state, accepted_inner)
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(state.inner_state.acc_grads)
    )

    for position in range(2):
        grads = {"w": jnp.ones_like(params["w"])}
        updates, state, status = update(grads, state, params)
        params = apply_updates(params, updates, stochastic=False)
        assert _outcome(status) == (
            "accumulating" if position == 0 else "update_applied"
        )
    assert int(state.step) == int(state.ema_count) == int(state.swa_count) == 2
    assert int(state.inner_state.inner_opt_state.total_nonfinite) == 1
    assert bool(jnp.all(jnp.isfinite(params["w"])))


@pytest.mark.parametrize("use_jit", (False, True))
def test_unaccumulated_status_applies_zero_gradient_decay_and_discards_nonfinite(
    use_jit,
):
    plan = _plan()
    bundle = _bundle(plan, steps=1, averaging=False)
    update = (
        jax.jit(bundle.update_with_status) if use_jit else bundle.update_with_status
    )
    params = plan.trainable
    state = bundle.init(params)
    assert int(state.total_nonfinite) == 0

    zero_grads = {"w": jnp.zeros_like(params["w"])}
    updates, state, status = update(zero_grads, state, params)
    assert _outcome(status) == "update_applied"
    assert int(status.microsteps_in_window) == 0
    assert float(updates["w"][0]) < 0.0

    params = apply_updates(params, updates, stochastic=False)
    updates, state, status = update({"w": jnp.array([jnp.inf])}, state, params)
    assert _outcome(status) == "window_discarded"
    np.testing.assert_array_equal(updates["w"], jnp.zeros_like(params["w"]))


@pytest.mark.parametrize("use_jit", (False, True))
def test_accumulated_mean_matches_optax_adamw(use_jit):
    plan = _plan()
    bundle = _bundle(plan, averaging=False)
    update = (
        jax.jit(bundle.update_with_status) if use_jit else bundle.update_with_status
    )
    params = plan.trainable
    state = bundle.init(params)
    for value in (1.0, 3.0):
        grads = {"w": jnp.full_like(params["w"], value)}
        updates, state, status = update(grads, state, params)
        params = apply_updates(params, updates, stochastic=False)
    reference = optax.adamw(learning_rate=0.1, b1=0.0, b2=0.0, weight_decay=0.1)
    reference_updates, _ = reference.update(
        {"w": jnp.array([2.0])}, reference.init(plan.trainable), plan.trainable
    )
    expected = optax.apply_updates(plan.trainable, reference_updates)
    assert _outcome(status) == "update_applied"
    np.testing.assert_allclose(params["w"], expected["w"], rtol=1e-6)


def test_complete_window_validation_accepts_both_accumulation_routes():
    plan = _plan()
    config = axft.AccumulationConfig(steps=2)
    bundle = _bundle(plan)
    state = bundle.init(plan.trainable)
    axft.validate_accumulation_complete(state, config)
    _, pending, status = bundle.update_with_status(
        {"w": jnp.ones_like(plan.trainable["w"])}, state, plan.trainable
    )
    assert _outcome(status) == "accumulating"
    with pytest.raises(ValueError, match="1 of 2 microsteps"):
        axft.validate_accumulation_complete(pending, config)
    assert int(pending.inner_state.mini_step) == 1
    _, completed, status = bundle.update_with_status(
        {"w": jnp.ones_like(plan.trainable["w"])}, pending, plan.trainable
    )
    assert _outcome(status) == "update_applied"
    axft.validate_accumulation_complete(completed, config)

    explicit = axft.init_accumulation_state(plan.trainable, config)
    axft.validate_accumulation_complete(explicit, config)
    with pytest.raises(ValueError, match="1 of 2 microsteps"):
        axft.validate_accumulation_complete(
            replace(explicit, microsteps_in_window=jnp.asarray(1)), config
        )
    with pytest.raises(ValueError, match="no accumulation window"):
        axft.validate_accumulation_complete(jnp.array(0), config)


@pytest.mark.parametrize("rank", [None, 1], ids=["dense", "flora"])
def test_composite_resume_requires_matching_gradient_and_observer_windows(rank):
    plan = replace(_plan(), trainable={"w": jnp.ones((2, 2))})
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=4,
        ema=axft.EMAConfig(enabled=True),
        accumulation=axft.AccumulationConfig(steps=2, flora_rank=rank, flora_min_dim=2),
    )
    initial = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state=jnp.float32(0)
    )
    step = axft.make_finetune_update_step(
        lambda p, _state, _key, peak: (p["w"].sum(), peak),
        bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=axft.make_leaf_state_aggregator("window_max"),
    )
    params, partial, _ = step(plan.trainable, initial, plan.frozen, jnp.float32(8))

    def resume(opt_state, accumulation=None, *, policy="optimizer_step_aggregate"):
        return axft.init_finetune_step_state(
            bundle,
            params,
            optimizer_state=opt_state,
            accumulation=accumulation,
            rng=partial.rng,
            counters=partial.counters,
            model_state=partial.model_state,
            state_policy=policy,
        )

    with pytest.raises(ValueError, match="matching accumulation record"):
        resume(partial.optimizer_state)
    with pytest.raises(ValueError, match="matching accumulation record"):
        resume(initial.optimizer_state, partial.accumulation)
    with pytest.raises(ValueError, match="on every microbatch"):
        step(params, partial, plan.frozen, None)

    empty = replace(initial.accumulation, microsteps_in_window=jnp.int32(1))
    with pytest.raises(ValueError, match="requires pending model state"):
        resume(partial.optimizer_state, empty)
    resume(partial.optimizer_state, empty, policy="frozen")
    resume(partial.optimizer_state, replace(empty, all_finite=jnp.bool_(False)))

    saved = axft.make_step_state_checkpoint(bundle, partial, model_checkpoint_id="m")
    with pytest.raises(axft.OptimizerStateRestoreError, match="microsteps_in_window"):
        axft.restore_state_checkpoint(
            bundle,
            replace(saved, accumulation=initial.accumulation),
            model_checkpoint_id="m",
        )
    stale = replace(partial.accumulation, microsteps_in_window=jnp.int32(0))
    with pytest.raises(axft.OptimizerStateRestoreError, match="open observer window"):
        axft.restore_state_checkpoint(
            bundle,
            replace(saved, state=initial.optimizer_state, accumulation=stale),
            model_checkpoint_id="m",
        )
    jax.eval_shape(resume, saved.state, saved.accumulation)
    resumed = resume(saved.state, saved.accumulation)
    _, completed, info = step(params, resumed, plan.frozen, jnp.float32(1))
    assert info.update_applied and completed.model_state == 8


@pytest.mark.parametrize("first_bad", (False, True))
def test_safe_checkpoint_replays_partial_window(tmp_path, first_bad):
    plan = _plan()
    bundle = _bundle(plan)
    params = plan.trainable
    initial = bundle.init(params)
    grads = {"w": jnp.array([jnp.nan if first_bad else 1.0])}
    _, state, first = bundle.update_with_status(grads, initial, params)
    assert _outcome(first) == "accumulating"
    checkpoint = axft.make_state_checkpoint(
        bundle, state, model_checkpoint_id="model-1", counters={"successful_update": 0}
    )
    template = axft.make_state_checkpoint(
        bundle,
        initial,
        model_checkpoint_id="model-1",
        counters={"successful_update": 0},
    )
    path = tmp_path / "partial.axarr"
    axft.save_array_state_checkpoint(path, checkpoint, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="model-1",
        applied_updates=0,
        limits=ARRAY_LIMITS,
    )
    with pytest.raises(ValueError, match="1 of 2 microsteps"):
        axft.validate_accumulation_complete(loaded.state, bundle.accumulation_config)
    for factor in (1.0, 1.0, 1.0):
        step_grads = {"w": jnp.full_like(params["w"], factor)}
        expected, state, expected_status = bundle.update_with_status(
            step_grads, state, params
        )
        actual, restored, actual_status = bundle.update_with_status(
            step_grads, loaded.state, params
        )
        _assert_trees_equal(actual, expected)
        _assert_trees_equal(actual_status, expected_status)
        _assert_trees_equal(restored, state)
        params = apply_updates(params, expected, stochastic=False)
        loaded = replace(loaded, state=restored)


def test_masked_bfloat16_discard_keeps_float32_accumulators():
    plan = tiny_plan()
    plan = replace(
        plan,
        trainable=jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), plan.trainable),
    )
    bundle = _bundle(plan, averaging=False)
    params = plan.trainable
    state = bundle.init(params)
    grads = jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan), params)
    update = jax.jit(bundle.update_with_status)
    for _ in range(2):
        _, state, status = update(grads, state, params)
    assert _outcome(status) == "window_discarded"
    assert jax.tree.structure(state.acc_grads) == jax.tree.structure(params)
    for leaf in jax.tree.leaves(state.acc_grads):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))
