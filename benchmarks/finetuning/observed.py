"""Experimental per-operand maxima and atomic optimizer windows.

Run from the checkout. The caller supplies the differentiated program that
can see incoming cotangents. This module owns only reduction and step state.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

import auxinax.finetune as axft
from auxinax.finetune import flora
from auxinax.finetune.averaging import AveragingState
from auxinax.finetune.builders import _advance_schedule_clocks
from auxinax.finetune.step import (
    _advance_step_state,
    _composite_step,
    _make_stateful_master_step,
    _partitioned_loss,
    _select_tree,
    _tree_all_finite,
    _updated_loss_scale_state,
)
from auxinax.finetune.update_status import UpdateStatus
from auxinax.utils import _axis_name_tuple, zeros_like_preserving_sharding


class Observation(NamedTuple):
    """Unscaled X, W and dY maxima and flags, all shaped (sites, 3)."""

    amax: jax.Array
    seen: jax.Array
    range_failed: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class ObservedWindow(axft.AccumulationState):
    """Keep the native gradient accumulator as the sole gradient storage."""

    history: jax.Array
    last_positive: jax.Array
    cursor: jax.Array
    pending_max: jax.Array
    pending_seen: jax.Array
    backoff: jax.Array
    rejections: jax.Array
    failure_site: jax.Array
    failure_kind: jax.Array


class ObservedInfo(NamedTuple):
    value: jax.Array
    update_applied: jax.Array
    window_discarded: jax.Array
    grads_finite: jax.Array
    failure_site: jax.Array
    failure_kind: jax.Array
    exhausted: jax.Array


def init_observed_state(bundle, params, *, initial_amax, history_length=16, **kwargs):
    """Seed each history with a positive BF16 or current-scale observation."""
    if type(history_length) is not int or history_length < 1:
        raise ValueError("history_length must be a positive integer.")
    seed = jnp.asarray(initial_amax, jnp.float32)
    if (
        seed.ndim != 2
        or seed.shape[1] != 3
        or not seed.size
        or not bool(jnp.all(jnp.isfinite(seed) & (seed > 0)))
    ):
        raise ValueError("initial_amax must be finite, positive and shaped (sites, 3).")
    state = axft.init_finetune_step_state(bundle, params, **kwargs)
    acc = state.accumulation
    if acc.grad_numerator is not None or int(acc.microsteps_in_window):
        raise ValueError("Expected a fresh optimizer-owned accumulation window.")
    history = jnp.broadcast_to(seed[..., None], (*seed.shape, history_length))
    window = ObservedWindow(
        **{field.name: getattr(acc, field.name) for field in fields(acc)},
        history=history,
        last_positive=jnp.array(seed, copy=True),
        cursor=jnp.zeros_like(seed, jnp.int32),
        pending_max=jnp.zeros_like(seed),
        pending_seen=jnp.zeros_like(seed, jnp.bool_),
        backoff=jnp.ones_like(seed),
        rejections=jnp.int32(0),
        failure_site=jnp.int32(-1),
        failure_kind=jnp.int32(0),
    )
    return replace(state, accumulation=window)


def _reset_accumulator(state):
    if isinstance(state, AveragingState):
        return state._replace(inner_state=_reset_accumulator(state.inner_state))
    if isinstance(state, flora._FloraSteps):
        empty = flora.next_window(state.acc_grads)
    elif isinstance(state, optax.MultiStepsState):
        empty = jax.tree.map(zeros_like_preserving_sharding, state.acc_grads)
    else:
        raise TypeError("Expected a MultiSteps or Flora accumulator.")
    return state._replace(mini_step=jnp.zeros_like(state.mini_step), acc_grads=empty)


def _discard(state, bundle, grads_finite):
    """Close the old partial window while retaining committed model and slots."""
    opt_state = state.optimizer_state
    if bundle.accumulation_config.steps > 1:
        opt_state = _reset_accumulator(opt_state)
    if bundle.schedule_config.step_counter == "attempt":
        opt_state = _advance_schedule_clocks(opt_state, 1)
    acc = state.accumulation
    status = UpdateStatus(
        jnp.bool_(False), jnp.bool_(False), jnp.bool_(True), jnp.int32(0)
    )
    return _advance_step_state(
        state,
        bundle,
        status=status,
        committed=jnp.bool_(False),
        optimizer_state=opt_state,
        master_params=state.master_params,
        model_state=state.model_state,
        rng=state.rng,
        loss_scale=_updated_loss_scale_state(
            state.loss_scale,
            grads_finite=grads_finite,
            accepted=jnp.bool_(False),
            precision=bundle.precision_config,
        ),
        accumulation=replace(
            acc,
            microsteps_in_window=jnp.int32(0),
            all_finite=jnp.bool_(True),
            pending_model_state=jax.tree.map(
                zeros_like_preserving_sharding, acc.pending_model_state
            ),
            pending_model_state_valid=jnp.bool_(False),
        ),
    )


def _participants(bundle):
    policy = bundle.gradient_policy
    axes = tuple(
        dict.fromkeys(
            _axis_name_tuple(policy.resolve_partition_axes())
            + _axis_name_tuple(policy.replicated_axis_names)
        )
    )
    mesh = bundle.sharding_policy.mesh_axes
    if mesh and axes and set(axes) != set(mesh):
        raise ValueError("Observation participants must cover the declared mesh.")
    return axes


def make_observed_step(
    loss_fn,
    bundle,
    *,
    differentiate,
    model_state_aggregator=None,
    max_rejections=3,
):
    """Make a private benchmark step over globally shared tensor scales.

    The loss receives (model, model_state, key, amax, *batch). The transform
    differentiate(scaled_loss) returns a callable producing the usual
    value_and_grad(..., has_aux=True) result paired with an Observation.
    It must undo loss scaling only on dY observations. Gradient normalization
    follows the gradient accumulator. Supply globally normalized gradients
    when mapping data replicas. Stop the input stream when info.exhausted.
    """
    if type(max_rejections) is not int or max_rejections <= 0:
        raise ValueError("max_rejections must be a positive integer.")
    if not callable(differentiate):
        raise TypeError("An observed gradient transform is required.")
    axes = _participants(bundle)
    policy = "frozen" if model_state_aggregator is None else "optimizer_step_aggregate"
    inner = _make_stateful_master_step(
        _partitioned_loss(loss_fn),
        bundle,
        has_aux=False,
        state_policy=policy,
        model_state_aggregator=model_state_aggregator,
        helper="make_observed_step",
        manage_model_state=False,
        takes_frozen_arg=True,
        observed_value_and_grad=differentiate,
    )
    propose = _composite_step(
        inner,
        bundle,
        state_policy=policy,
        model_state_aggregator=model_state_aggregator,
        freeze_model_state_after_steps=None,
    )

    def maximum(values):
        return jax.lax.pmax(values, axes) if axes else values

    def step(params, state, frozen, *batch):
        manual = jax.sharding.get_abstract_mesh().manual_axes
        if manual and set(manual) != set(axes):
            raise ValueError("Observation participants must cover all manual axes.")
        old = state.accumulation
        peak = jnp.max(old.history, axis=-1)
        # Zeros advance the history, but an entirely silent window must
        # retain a usable range for the next nonzero observation.
        reference = jnp.where(peak > 0, peak, old.last_positive) * old.backoff
        proposed_params, candidate, info = propose(
            params, state, frozen, reference, *batch
        )
        loss, observation = info.value
        maxima, seen, failed = observation
        if any(x.shape != reference.shape for x in observation):
            raise ValueError("Observation buffers must have shape (sites, 3).")
        if seen.dtype != jnp.bool_ or failed.dtype != jnp.bool_:
            raise TypeError("Observation flags must be boolean.")
        maxima = maxima.astype(jnp.float32)
        invalid = seen & (~jnp.isfinite(maxima) | (maxima < 0))
        peaks = maximum(jnp.where(seen & ~invalid, maxima, 0.0))
        flags = maximum(jnp.stack([seen, invalid, seen & failed]).astype(jnp.int32))
        seen, invalid, failed = flags.astype(jnp.bool_)
        # Every participant has evaluated the same optimizer proposal before
        # voting, including inner transforms containing collectives.
        admissible = (
            info.all_finite
            & jnp.isfinite(loss)
            & (info.update_applied | (candidate.accumulation.microsteps_in_window > 0))
            & _tree_all_finite(
                (candidate.optimizer_state, candidate.accumulation.pending_model_state)
            )
        )
        bad_grad, bad_step = maximum(
            jnp.stack([~info.grads_finite, ~admissible]).astype(jnp.int32)
        ).astype(jnp.bool_)
        # Back off a range only if the step would otherwise be valid.
        kind = jnp.select(
            [bad_grad, jnp.any(invalid), bad_step, jnp.any(failed)],
            [3, 2, 4, 1],
            default=0,
        ).astype(jnp.int32)
        failed_sites = jnp.where(kind == 2, invalid, failed)
        site = jnp.where(
            (kind == 1) | (kind == 2), jnp.argmax(jnp.any(failed_sites, axis=1)), -1
        ).astype(jnp.int32)
        stopped = old.rejections >= max_rejections
        reject = (kind != 0) | stopped
        accepted = info.update_applied & ~reject
        next_state = _select_tree(reject, _discard(state, bundle, ~bad_grad), candidate)
        maxima = jnp.maximum(old.pending_max, peaks)
        seen = seen | old.pending_seen
        write = accepted & seen
        size = old.history.shape[-1]
        slots = jnp.arange(size) == old.cursor[..., None]
        history = jnp.where(slots & write[..., None], maxima[..., None], old.history)
        # Keep recovery local to the failing operand until its next observation.
        backoff = jnp.where(write, 1.0, old.backoff)
        backoff = jnp.where((kind == 1) & failed, 2 * backoff, backoff)
        discard_or_commit = reject | accepted
        streak = jnp.where(
            reject, old.rejections + 1, jnp.where(accepted, 0, old.rejections)
        )
        window = replace(
            next_state.accumulation,
            history=history,
            last_positive=jnp.where(write & (maxima > 0), maxima, old.last_positive),
            cursor=jnp.where(write, (old.cursor + 1) % size, old.cursor),
            pending_max=jnp.where(discard_or_commit, 0.0, maxima),
            pending_seen=seen & ~discard_or_commit,
            backoff=backoff,
            failure_site=site,
            failure_kind=kind,
            rejections=streak,
        )
        committed = replace(next_state, accumulation=window)
        return (
            _select_tree(reject, params, proposed_params),
            _select_tree(stopped, state, committed),
            ObservedInfo(
                loss,
                accepted,
                reject,
                ~bad_grad,
                jnp.where(stopped, old.failure_site, site),
                jnp.where(stopped, old.failure_kind, kind),
                streak >= max_rejections,
            ),
        )

    return step
