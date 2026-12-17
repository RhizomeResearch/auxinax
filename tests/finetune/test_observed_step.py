"""Numerical controls for the experimental observed optimizer step."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft
from benchmarks.finetuning.observed import (
    Observation,
    init_observed_state,
    make_observed_step,
)

from .helpers import ARRAY_LIMITS, TinyGroup, TinyPlan, assert_tree_allclose


def _setup(*, steps=3, rank=None, average=False, **kwargs):
    plan = TinyPlan(
        trainable={"w": jnp.ones((8, 8), jnp.float16)},
        labels={"w": "matrix"},
        group_specs={"matrix": TinyGroup("matrix", "backbone", 0, 1.0, True)},
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=8,
        schedule="constant",
        precision=axft.fp16_mixed_precision(static_loss_scale=8.0),
        accumulation=axft.AccumulationConfig(
            steps=steps,
            flora_rank=rank,
            flora_min_dim=2,
        ),
        ema=axft.EMAConfig(enabled=average),
        swa=axft.SWAConfig(enabled=average, start_step=0),
        **kwargs,
    )
    state = init_observed_state(
        bundle,
        plan.trainable,
        initial_amax=jnp.ones((2, 3)),
        history_length=2,
        model_state=jnp.float32(0),
    )
    return plan, bundle, state


def _loss(model, state, key, reference, spike, factor, delta):
    del key, reference, spike
    return jnp.sum(model["w"].astype(jnp.float32)) * factor, delta


def _differentiate(scaled_loss):
    regular = jax.value_and_grad(scaled_loss, has_aux=True)

    def evaluate(
        params,
        visible,
        state,
        key,
        quant_key,
        scale,
        frozen,
        reference,
        spike,
        factor,
        delta,
    ):
        result = regular(
            params,
            visible,
            state,
            key,
            quant_key,
            scale,
            frozen,
            reference,
            spike,
            factor,
            delta,
        )
        # Known synthetic maxima exercise the commit without relying on FP8 hardware.
        peaks = jnp.array([[spike, 0, 3], [4, 5, 6]], dtype=jnp.float32)
        seen = jnp.array([[True, True, False], [True, True, True]])
        return result, Observation(peaks, seen, peaks > 8 * reference)

    return evaluate


@pytest.mark.parametrize(
    ("rank", "average", "failure_at"), [(None, False, 2), (2, True, 1)]
)
def test_discard_resets_partial_window_and_restores_next_update(
    tmp_path, rank, average, failure_at
):
    plan, bundle, initial = _setup(rank=rank, average=average)
    step = jax.jit(
        make_observed_step(
            _loss,
            bundle,
            differentiate=_differentiate,
            model_state_aggregator=jnp.add,
        )
    )
    params, state = plan.trainable, initial

    def inner(current):
        return (
            current.optimizer_state.inner_state if average else current.optimizer_state
        )

    for _ in range(failure_at):
        params, state, _ = step(params, state, plan.frozen, 2.0, 1.0, 1.0)
    before = state
    params, state, failure = step(params, state, plan.frozen, 12.0, 1.0, 1.0)
    assert (
        failure.window_discarded and failure.grads_finite and failure.failure_site == 0
    )
    assert failure.failure_kind == 1
    assert state.loss_scale.loss_scale == 8.0
    assert state.accumulation.grad_numerator is None
    assert not state.accumulation.pending_model_state_valid
    assert state.accumulation.pending_model_state == 0
    assert not state.accumulation.pending_seen.any()
    assert state.counters.attempted_update == 1
    assert state.counters.successful_update == 0
    assert inner(state).mini_step == inner(state).gradient_step == 0
    assert_tree_allclose(inner(state).inner_opt_state, inner(initial).inner_opt_state)
    assert_tree_allclose(state.master_params, initial.master_params)
    assert_tree_allclose(state.rng, before.rng)
    assert_tree_allclose(params, plan.trainable)
    assert_tree_allclose(state.accumulation.history, initial.accumulation.history)
    if average:
        assert state.optimizer_state.ema_count == state.optimizer_state.swa_count == 0
    if rank:
        key = inner(initial).acc_grads.key
        np.testing.assert_array_equal(
            jax.random.key_data(inner(state).acc_grads.key),
            jax.random.key_data(jax.random.split(key)[0]),
        )
        assert not inner(state).acc_grads.data["w"].any()
    else:
        assert not inner(state).acc_grads["w"].any()

    def checkpoint(state):
        return axft.make_step_state_checkpoint(
            bundle, state, model_checkpoint_id="control"
        )

    path = tmp_path / "window.axarr"
    axft.save_array_state_checkpoint(path, checkpoint(state), limits=ARRAY_LIMITS)
    restored = axft.step_state_from_checkpoint(
        axft.load_array_state_checkpoint(
            path,
            bundle,
            template=checkpoint(initial),
            model_checkpoint_id="control",
            applied_updates=0,
            limits=ARRAY_LIMITS,
        )
    )

    def resume(s):
        p = params
        for i, spike in enumerate([3.0, 12.0, 4.0]):
            p, s, info = step(p, s, plan.frozen, spike, 1.0, 1.0)
            assert not info.window_discarded and bool(info.update_applied) == (i == 2)
        assert s.model_state == 3.0
        assert inner(s).gradient_step == s.counters.successful_update == 1
        assert s.accumulation.rejections == 0
        np.testing.assert_array_equal(
            s.accumulation.history[..., 0], [[12, 0, 1], [4, 5, 6]]
        )
        np.testing.assert_array_equal(s.accumulation.cursor, [[1, 1, 0], [1, 1, 1]])
        return p, s

    assert_tree_allclose(resume(state), resume(restored))


def test_silent_history_retains_the_last_scale_until_signal_resumes():
    plan, bundle, state = _setup(steps=1)
    step = jax.jit(make_observed_step(_loss, bundle, differentiate=_differentiate))
    params = plan.trainable
    for peak in (3.0, 0.0, 0.0):
        params, state, info = step(params, state, plan.frozen, peak, 1.0, 1.0)
        assert info.update_applied
    np.testing.assert_array_equal(state.accumulation.history[0, 0], [0, 0])
    _, _, info = step(params, state, plan.frozen, 12.0, 1.0, 1.0)
    assert info.update_applied and not info.window_discarded


def test_merged_state_rejection_and_true_gradient_overflow_are_distinct():
    plan, bundle, state = _setup()
    step = jax.jit(
        make_observed_step(
            _loss,
            bundle,
            differentiate=_differentiate,
            model_state_aggregator=jnp.add,
            max_rejections=2,
        )
    )
    params, partial, _ = step(plan.trainable, state, plan.frozen, 2.0, 1.0, 2e38)
    _, invalid, info = step(params, partial, plan.frozen, jnp.inf, 1.0, 0.0)
    assert info.window_discarded and info.failure_kind == 2 and info.failure_site == 0
    np.testing.assert_array_equal(invalid.accumulation.backoff, 1.0)

    # A simultaneous range spike cannot explain an invalid update or
    # select a projection for backoff. Only a gradient overflow halves the scale.
    for peak in (2.0, 12.0):
        _, rejected, info = step(params, partial, plan.frozen, peak, 1.0, 2e38)
        assert info.window_discarded and info.failure_kind == 4 and info.grads_finite
        assert info.failure_site == -1 and rejected.model_state == 0
        assert rejected.loss_scale.loss_scale == 8
        np.testing.assert_array_equal(rejected.accumulation.backoff, 1.0)
        _, state, info = step(params, rejected, plan.frozen, peak, 1e5, 0.0)
        assert (
            info.window_discarded and info.failure_kind == 3 and not info.grads_finite
        )
        assert info.failure_site == -1 and info.exhausted
        assert state.loss_scale.loss_scale == 4
        np.testing.assert_array_equal(state.accumulation.backoff, 1.0)
    assert state.counters.successful_update == 0
    _, stopped, info = step(params, state, plan.frozen, 2.0, 1.0, 0.0)
    assert info.exhausted and info.failure_kind == 3
    assert_tree_allclose(stopped, state)


@pytest.mark.parametrize(
    ("replicas", "steps", "rank", "failure_at"),
    [(1, 1, None, 0), (2, 1, None, 0), (4, 1, None, 0), (2, 3, None, 1), (2, 3, 2, 2)],
)
def test_one_replica_spike_discards_globally_and_history_wraps(
    replicas, steps, rank, failure_at
):
    if jax.device_count() < replicas:
        pytest.skip(f"requires {replicas} devices")
    plan, bundle, state = _setup(
        steps=steps,
        rank=rank,
        gradient_policy=axft.GradientPolicy(
            axis_name="data", replicated_axis_names=("data",)
        ),
        sharding=axft.ShardingPolicy(mesh_axes=("data",)),
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:replicas]), ("data",))
    P = jax.sharding.PartitionSpec
    local_step = make_observed_step(_loss, bundle, differentiate=_differentiate)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P(), P(), P("data")), out_specs=P())
    def step(p, s, spike):
        return local_step(p, s, plan.frozen, spike[0], 1.0, 1.0)

    # Flora initializes its factors on the parameter device. Replicate
    # those buffers with the rest of the state before entering shard_map.
    params, state = jax.device_put(
        (plan.trainable, state), jax.sharding.NamedSharding(mesh, P())
    )
    for i, peak in enumerate([10.0, 9.0, 7.0, 8.0]):
        # A remote rejection must leave no credit toward the next window.
        for _ in range(failure_at if i == 0 else steps - 1):
            params, state, pending = step(params, state, jnp.ones(replicas))
            assert not pending.window_discarded and not pending.update_applied
        params, state, info = step(params, state, jnp.ones(replicas).at[-1].set(peak))
        assert bool(info.window_discarded) == (i == 0)
        assert info.grads_finite and state.loss_scale.loss_scale == 8.0
        assert int(state.counters.successful_update) == i
    for replica in state.accumulation.history.addressable_shards:
        np.testing.assert_array_equal(replica.data[0, 0], [8, 7])
