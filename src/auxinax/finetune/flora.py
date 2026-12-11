"""One-sided Flora sketches for accumulating microbatch gradient numerators."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._tensor_factors import factor_sharding, normal_sketches
from auxinax.utils import _safe_increment

from .transforms import at_window_boundary


class FloraBuffer(NamedTuple):
    data: Any
    key: jax.Array


def _eligible(x, config):
    return (
        x.ndim == 2
        and not jnp.issubdtype(x.dtype, jnp.complexfloating)
        and min(x.shape) >= config.flora_min_dim
        and config.flora_rank < min(x.shape)
        and max(x.shape) <= 16 * min(x.shape)
    )


def init_buffer(params, config):
    def zeros(p):
        if not _eligible(p, config):
            return jnp.zeros_like(p, dtype=jnp.result_type(p, config.accumulate_dtype))
        m, n = p.shape
        shape, axes = (
            ((m, config.flora_rank), (0, None))
            if m >= n
            else ((config.flora_rank, n), (None, 1))
        )
        return jnp.zeros(shape, jnp.float32, device=factor_sharding(p, *axes))

    return FloraBuffer(
        jax.tree.map(zeros, params), jax.random.PRNGKey(config.flora_seed)
    )


def _map_project(values, templates, key, config, *, restore):
    leaves, tree = jax.tree.flatten(templates)
    result = tree.flatten_up_to(values)
    eligible = [i for i, p in enumerate(leaves) if _eligible(p, config)]
    shapes = []
    for i in eligible:
        m, n = leaves[i].shape
        shapes.append((n, config.flora_rank) if m >= n else (config.flora_rank, m))
    for i, projection in zip(eligible, normal_sketches(key, shapes), strict=True):
        projection = projection * config.flora_rank**-0.5
        if restore:
            projection = projection.T
        x = result[i].astype(jnp.float32)
        m, n = leaves[i].shape
        left, right = (x, projection) if m >= n else (projection, x)
        result[i] = jnp.matmul(left, right, precision="highest")
    return tree.unflatten(result)


def accumulate(buffer, grads, config):
    projected = _map_project(grads, grads, buffer.key, config, restore=False)
    return FloraBuffer(jax.tree.map(jnp.add, buffer.data, projected), buffer.key)


def reconstruct(buffer, templates, config):
    return _map_project(buffer.data, templates, buffer.key, config, restore=True)


def next_window(buffer):
    return FloraBuffer(
        jax.tree.map(jnp.zeros_like, buffer.data), jax.random.split(buffer.key)[0]
    )


class _FloraSteps(NamedTuple):
    mini_step: jax.Array
    gradient_step: jax.Array
    inner_opt_state: Any
    acc_grads: FloraBuffer


def flora_multisteps(inner, config, *, has_collectives=False):
    inner = optax.with_extra_args_support(inner)

    def init(params):
        zero = jnp.zeros((), jnp.int32)
        return _FloraSteps(zero, zero, inner.init(params), init_buffer(params, config))

    def update(updates, state, params=None, **extra_args):
        grads = updates
        buffer = accumulate(state.acc_grads, grads, config)
        boundary = state.mini_step + 1 == config.steps

        def apply(operand):
            _, inner_state, accumulated = operand
            dense = reconstruct(accumulated, grads, config)
            if config.normalization != "none":
                dense = jax.tree.map(lambda x: x / config.steps, dense)
            delta, inner_state = inner.update(dense, inner_state, params, **extra_args)
            return delta, inner_state, next_window(accumulated)

        # Infer output dtypes without evaluating or materializing a dense update.
        avals = jax.tree.map(
            lambda g: jax.ShapeDtypeStruct(
                g.shape, jnp.result_type(g, config.accumulate_dtype)
            ),
            grads,
        )
        shapes = jax.eval_shape(
            lambda g: inner.update(g, state.inner_opt_state, params, **extra_args),
            avals,
        )[0]
        zeros = jax.tree.map(
            lambda p, s: jnp.zeros_like(p, dtype=s.dtype), grads, shapes
        )
        updates, inner_state, buffer = at_window_boundary(
            boundary,
            apply,
            (zeros, state.inner_opt_state, buffer),
            has_collectives=has_collectives,
        )
        return updates, _FloraSteps(
            jnp.where(boundary, 0, state.mini_step + 1),
            jnp.where(
                boundary, _safe_increment(state.gradient_step), state.gradient_step
            ),
            inner_state,
            buffer,
        )

    return optax.GradientTransformationExtraArgs(init, update)
