"""Cautious masking of positive preconditioned gradient directions."""

import math

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import (
    AxisName,
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    dist_reduce,
)


def _cautious_mask(gradient, direction, axes=None):
    """Masked direction and local counts for each independently scaled tensor."""
    keep = jnp.signbit(gradient) == jnp.signbit(direction)
    accepted = jnp.sum(keep, axis=axes, keepdims=axes is not None, dtype=jnp.float32)
    size = keep.size if axes is None else math.prod(keep.shape[i] for i in axes)
    return jnp.where(keep, direction, 0), accepted, jnp.full_like(accepted, size)


def _cautious_direction(gradient, direction, partition_axis_names=None):
    if _is_aux_leaf(direction):
        return direction
    masked, accepted, size = _cautious_mask(gradient, direction)
    accepted, size = dist_reduce(
        jnp.stack((accepted, size)), partition_axis_names, "sum"
    )
    return (masked * (size / jnp.maximum(accepted, 1))).astype(direction.dtype)


def cautious_preconditioner(
    inner: optax.GradientTransformation,
    *,
    partition_axis_names: AxisName | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Mask a positive direction by gradient sign, dividing each tensor by its retained fraction.

    Wrap a direction transform such as ``scale_by_adam()``. Chain decay and the
    negative learning-rate scale afterwards. The inner transform owns all state.
    Global sharded arrays work directly under JIT. For local shards in a named
    map, supply only the mesh axes that partition the tensor.
    """
    base = optax.with_extra_args_support(inner)

    def init(params):
        _require_trainable_tree(params, caller="cautious_preconditioner")
        _reject_complex_tree(params, "Cautious preconditioning")
        return base.init(params)

    def update(updates, state, params=None, **extra_args):
        direction, state = base.update(updates, state, params, **extra_args)
        masked = jax.tree.map(
            lambda g, d: _cautious_direction(g, d, partition_axis_names),
            updates,
            direction,
            is_leaf=_is_aux_leaf,
        )
        return masked, state

    return optax.GradientTransformationExtraArgs(init, update)
