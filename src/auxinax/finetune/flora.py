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


def _none_leaf(x: Any) -> bool:
    return x is None


def init_buffer(params, config, *, exclude_mask: Any | None = None):
    def zeros(p, excluded):
        if p is None:
            return None
        if excluded:
            return jnp.zeros_like(p, dtype=jnp.result_type(p, jnp.float32))
        if not _eligible(p, config):
            return jnp.zeros_like(p, dtype=jnp.result_type(p, config.accumulate_dtype))
        m, n = p.shape
        shape, axes = (
            ((m, config.flora_rank), (0, None))
            if m >= n
            else ((config.flora_rank, n), (None, 1))
        )
        return jnp.zeros(shape, jnp.float32, device=factor_sharding(p, *axes))

    if exclude_mask is None:
        data = jax.tree.map(lambda p: zeros(p, False), params, is_leaf=_none_leaf)
    else:
        data = jax.tree.map(
            lambda p, m: zeros(p, bool(m) if m is not None else False),
            params,
            exclude_mask,
            is_leaf=_none_leaf,
        )
    return FloraBuffer(data, jax.random.PRNGKey(config.flora_seed))


def _map_project(
    values, templates, key, config, *, restore, exclude_mask: Any | None = None
):
    leaves, tree = jax.tree.flatten(templates, is_leaf=_none_leaf)
    result = tree.flatten_up_to(values)
    excluded_flags = (
        [False] * len(leaves)
        if exclude_mask is None
        else [
            bool(m) if m is not None else False
            for m in tree.flatten_up_to(exclude_mask)
        ]
    )
    eligible = [
        i
        for i, (p, excluded) in enumerate(zip(leaves, excluded_flags, strict=True))
        if p is not None and not excluded and _eligible(p, config)
    ]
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


def accumulate(buffer, grads, config, *, exclude_mask: Any | None = None):
    projected = _map_project(
        grads, grads, buffer.key, config, restore=False, exclude_mask=exclude_mask
    )
    return FloraBuffer(
        jax.tree.map(
            lambda acc, g: (
                None if acc is None or g is None else jnp.add(acc, g.astype(acc.dtype))
            ),
            buffer.data,
            projected,
            is_leaf=_none_leaf,
        ),
        buffer.key,
    )


def reconstruct(buffer, templates, config, *, exclude_mask: Any | None = None):
    return _map_project(
        buffer.data,
        templates,
        buffer.key,
        config,
        restore=True,
        exclude_mask=exclude_mask,
    )


def next_window(buffer):
    return FloraBuffer(
        jax.tree.map(
            lambda x: None if x is None else jnp.zeros_like(x),
            buffer.data,
            is_leaf=_none_leaf,
        ),
        jax.random.split(buffer.key)[0],
    )


class _FloraSteps(NamedTuple):
    mini_step: jax.Array
    gradient_step: jax.Array
    inner_opt_state: Any
    acc_grads: FloraBuffer


def flora_multisteps(
    inner, config, *, has_collectives=False, exclude_mask: Any | None = None
):
    inner = optax.with_extra_args_support(inner)

    def init(params):
        return _FloraSteps(
            jnp.zeros((), jnp.int32),
            jnp.zeros((), jnp.int32),
            inner.init(params),
            init_buffer(params, config, exclude_mask=exclude_mask),
        )

    def update(updates, state, params=None, **extra_args):
        grads = updates
        buffer = accumulate(state.acc_grads, grads, config, exclude_mask=exclude_mask)
        boundary = state.mini_step + 1 == config.steps

        def apply(operand):
            _, inner_state, accumulated = operand
            dense = reconstruct(accumulated, grads, config, exclude_mask=exclude_mask)
            if config.normalization != "none":
                dense = jax.tree.map(
                    lambda x: None if x is None else x / config.steps,
                    dense,
                    is_leaf=_none_leaf,
                )
            delta, inner_state = inner.update(dense, inner_state, params, **extra_args)
            return delta, inner_state, next_window(accumulated)

        def _aval_leaf(g, excluded):
            if g is None:
                return None
            acc_dtype = (
                jnp.result_type(g, jnp.float32)
                if excluded or _eligible(g, config)
                else jnp.result_type(g, config.accumulate_dtype)
            )
            return jax.ShapeDtypeStruct(g.shape, acc_dtype)

        # Infer output dtypes without evaluating or materializing a dense update.
        if exclude_mask is None:
            avals = jax.tree.map(
                lambda g: _aval_leaf(g, False), grads, is_leaf=_none_leaf
            )
        else:
            avals = jax.tree.map(
                lambda g, m: _aval_leaf(g, bool(m) if m is not None else False),
                grads,
                exclude_mask,
                is_leaf=_none_leaf,
            )
        shapes = jax.eval_shape(
            lambda g: inner.update(g, state.inner_opt_state, params, **extra_args),
            avals,
        )[0]
        zeros = jax.tree.map(
            lambda p, s: (
                None if p is None or s is None else jnp.zeros_like(p, dtype=s.dtype)
            ),
            grads,
            shapes,
            is_leaf=_none_leaf,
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
