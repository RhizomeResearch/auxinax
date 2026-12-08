"""Cautious masking of positive preconditioned gradient directions."""

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import AxisName, _is_aux_leaf, _reject_complex_tree, dist_reduce


def _cautious_direction(gradient, direction, partition_axis_names=None):
    if _is_aux_leaf(direction):
        return direction
    keep = jnp.signbit(gradient) == jnp.signbit(direction)
    counts = jnp.stack((jnp.sum(keep, dtype=jnp.float32), jnp.float32(keep.size)))
    accepted, size = dist_reduce(counts, partition_axis_names, "sum")
    scale = size / jnp.maximum(accepted, 1)
    return (
        jnp.where(keep, direction.astype(jnp.result_type(direction, jnp.float32)), 0.0)
        * scale
    ).astype(direction.dtype)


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
