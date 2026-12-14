"""APOLLO projected-scaling AdamW optimizer."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import (
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    _resolve_scalar,
    _run_if,
    _safe_increment,
)

from ._projected_adam import corrected_step_size, decay_after_step, moments
from ._tensor_factors import (
    auto_partition_matrix_update,
    factor_sharding,
    normal_sketches_from_keys,
    place_factor,
)
from .codecs import (
    MomentStorage,
    SplitCodec,
    StateCodec,
    _resolve_moment_storage,
    tree_state_nbytes,
)

Scaling = Literal["channel", "tensor"]
Orientation = Literal["left", "right", "full"]
REFERENCE_EPS = 1e-6
SCALING_FACTOR_EPS = 1e-8


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class APOLLOLeafState:
    """Per-leaf APOLLO or fallback Adam state."""

    projection: jax.Array
    mu: Any
    nu: Any
    prev_update_norm: jax.Array
    orientation: Orientation
    projected: bool
    shape: tuple[int, ...]
    leaf_index: int

    def tree_flatten(self):
        return (self.projection, self.mu, self.nu, self.prev_update_norm), (
            self.orientation,
            self.projected,
            self.shape,
            self.leaf_index,
        )

    def tree_flatten_with_keys(self):
        children, metadata = self.tree_flatten()
        keys = map(
            jax.tree_util.GetAttrKey, ("projection", "mu", "nu", "prev_update_norm")
        )
        return tuple(zip(keys, children, strict=True)), metadata

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        orientation, projected, shape, leaf_index = aux_data
        projection, mu, nu, prev_update_norm = children
        return cls(
            projection=projection,
            mu=mu,
            nu=nu,
            prev_update_norm=prev_update_norm,
            orientation=orientation,
            projected=projected,
            shape=shape,
            leaf_index=leaf_index,
        )


class ScaleByAPOLLOState(NamedTuple):
    """State for APOLLO projected-scaling Adam."""

    count: jax.Array
    leaves: Any


@dataclass(frozen=True)
class _LeafUpdateResult:
    update: Any
    state: Any


def apollo_adamw(
    learning_rate: optax.ScalarOrSchedule,
    *,
    rank: int = 256,
    projection_seed: int = 0,
    projection_refresh_interval: int | None = 200,
    scaling: Scaling = "channel",
    mini: bool = False,
    scale: float | None = None,
    scale_front: bool = False,
    disable_norm_growth_limiter: bool = False,
    norm_growth_limiter: float = 1.01,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = REFERENCE_EPS,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = jnp.float32,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
) -> optax.GradientTransformation:
    """AdamW using APOLLO low-rank projected gradient-scaling factors.

    ``weight_decay_mask`` is a tree with the structure of the params, or a
    callable returning one, whose boolean leaves select the leaves to decay.
    By default every leaf decays.
    """

    if rank < 1:
        raise ValueError("APOLLO rank must be >= 1.")
    if projection_refresh_interval is not None and projection_refresh_interval < 1:
        raise ValueError("projection_refresh_interval must be >= 1 when provided.")
    if scaling not in {"channel", "tensor"}:
        raise ValueError("APOLLO scaling must be 'channel' or 'tensor'.")
    if scale is None:
        scale = 128.0 if mini else 1.0
    if scale <= 0.0:
        raise ValueError("APOLLO scale must be positive.")
    if norm_growth_limiter <= 1.0:
        raise ValueError("norm_growth_limiter must be greater than 1.")

    resolved_rank = 1 if mini else rank
    resolved_scaling: Scaling = "tensor" if mini else scaling
    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=False,
        allow_split_codec=True,
        caller="apollo_adamw",
    )
    if isinstance(resolved_mu_storage, StateCodec) and (
        resolved_mu_storage.needs_prng_key("mu")
        or resolved_mu_storage.needs_prng_key("nu")
    ):
        raise ValueError(
            "apollo_adamw does not support stochastic StateCodecs such as "
            f"{type(resolved_mu_storage).__name__}(stochastic_rounding=True)."
        )
    decay_requires_params = callable(weight_decay) or weight_decay != 0.0

    def init_fn(params):
        _require_trainable_tree(params, caller="apollo_adamw")
        _reject_complex_tree(params, "APOLLO")
        flat, tree = jax.tree.flatten(params, is_leaf=_is_aux_leaf)
        shapes = {
            i: (min(resolved_rank, min(p.shape)), min(p.shape))
            for i, p in enumerate(flat)
            if _eligible(p)
        }
        projections = dict(
            zip(shapes, _draw_projections(projection_seed, 0, shapes), strict=True)
        )
        leaves = tree.unflatten(
            [
                _init_leaf_state(
                    i, p, projections.get(i), mu_storage=resolved_mu_storage
                )
                for i, p in enumerate(flat)
            ]
        )
        return ScaleByAPOLLOState(count=jnp.zeros([], jnp.int32), leaves=leaves)

    @auto_partition_matrix_update
    @jax.default_matmul_precision("highest")
    def update_fn(updates, state, params=None):
        _reject_complex_tree(updates, "APOLLO")
        if params is not None:
            _reject_complex_tree(params, "APOLLO")
        if not decay_requires_params:
            params = jax.tree.map(lambda _: None, updates)
        elif params is None:
            raise ValueError(
                "`params` must be provided to `apollo_adamw` when weight_decay "
                "is nonzero or scheduled."
            )
        elif weight_decay_mask is not None:
            # Leaves without params are not decayed.
            params = jax.tree.map(
                lambda param, decays: param if decays else None,
                params,
                _resolve_mask(weight_decay_mask, params),
                is_leaf=_is_aux_leaf,
            )
        count_inc = _safe_increment(state.count)
        wd_step = _resolve_scalar(weight_decay, state.count)
        lr = _resolve_scalar(learning_rate, state.count)

        leaves = _refresh_projections(
            state.leaves,
            count=state.count,
            projection_seed=projection_seed,
            projection_refresh_interval=projection_refresh_interval,
        )
        results = jax.tree.map(
            lambda grad, leaf_state, param: _update_leaf(
                grad,
                leaf_state,
                param,
                count=state.count,
                count_inc=count_inc,
                scaling=resolved_scaling,
                scale=scale,
                scale_front=scale_front,
                disable_norm_growth_limiter=disable_norm_growth_limiter,
                norm_growth_limiter=norm_growth_limiter,
                b1=b1,
                b2=b2,
                eps=eps,
                eps_root=eps_root,
                weight_decay=wd_step,
                learning_rate=lr,
                mu_storage=resolved_mu_storage,
            ),
            updates,
            leaves,
            params,
            is_leaf=_is_state_or_passthrough,
        )
        new_updates = jax.tree.map(
            lambda result: result.update,
            results,
            is_leaf=lambda x: isinstance(x, _LeafUpdateResult),
        )
        new_leaves = jax.tree.map(
            lambda result: result.state,
            results,
            is_leaf=lambda x: isinstance(x, _LeafUpdateResult),
        )
        return new_updates, ScaleByAPOLLOState(count=count_inc, leaves=new_leaves)

    return optax.GradientTransformation(init_fn, update_fn)


def _moment_pair_nbytes(
    moment_shape: tuple[int, ...],
    moment_storage: MomentStorage,
) -> int:
    resolved = _resolve_moment_storage(
        moment_storage,
        allow_ema_codec=False,
        allow_split_codec=True,
        caller="apollo_state_nbytes",
    )
    numel = math.prod(moment_shape)
    if isinstance(resolved, SplitCodec):
        elem_bytes = (
            3
            if numel >= resolved.min_size
            else resolved.resolved_fallback_dtype(jnp.float32).itemsize
        )
        return int(numel * elem_bytes * 2)
    if isinstance(resolved, StateCodec):
        struct = jax.ShapeDtypeStruct(moment_shape, jnp.float32)
        mu_s = jax.eval_shape(lambda x: resolved.init_leaf(x, role="mu"), struct)
        nu_s = jax.eval_shape(lambda x: resolved.init_leaf(x, role="nu"), struct)
        return tree_state_nbytes((mu_s, nu_s))
    return int(numel * jnp.dtype(resolved).itemsize * 2)


def apollo_state_nbytes(
    shape: tuple[int, ...],
    *,
    rank: int = 256,
    mini: bool = False,
    moment_dtype: MomentStorage = jnp.float32,
    projection_dtype: jax.typing.DTypeLike = jnp.float32,
) -> int:
    """Estimate APOLLO projection plus moment buffers for one leaf."""

    projection_itemsize = jnp.dtype(projection_dtype).itemsize
    if len(shape) != 2:
        return _moment_pair_nbytes(shape, moment_dtype) + 4

    rows, cols = shape
    orientation = _resolve_orientation(rows, cols)
    projected_dim = rows if orientation == "left" else cols
    channel_dim = cols if orientation == "left" else rows
    resolved_rank = min(1 if mini else rank, projected_dim)
    projection_items = resolved_rank * projected_dim
    return (
        int(projection_items * projection_itemsize)
        + _moment_pair_nbytes((resolved_rank, channel_dim), moment_dtype)
        + 4
    )


def _init_leaf_state(
    leaf_index: int,
    param: Any,
    projection,
    *,
    mu_storage: MomentStorage,
) -> Any:
    if _is_aux_leaf(param):
        return param
    if not _eligible(param):
        empty = jnp.zeros((0,), dtype=jnp.float32)
        if isinstance(mu_storage, StateCodec):
            mu = mu_storage.init_leaf(param, role="mu")
            nu = mu_storage.init_leaf(param, role="nu")
        else:
            mu = jnp.zeros_like(param, dtype=mu_storage)
            nu = jnp.zeros_like(mu)
        return APOLLOLeafState(
            empty,
            mu,
            nu,
            jnp.zeros([], dtype=jnp.float32),
            "full",
            False,
            tuple(param.shape),
            leaf_index,
        )

    rows, cols = param.shape
    orientation = _resolve_orientation(rows, cols)
    channel_dim = cols if orientation == "left" else rows
    resolved_rank = projection.shape[0]
    axis = 0 if orientation == "left" else 1
    projection = place_factor(projection, param, None, axis)
    subspace_sharding = factor_sharding(param, None, 1 - axis)
    if isinstance(mu_storage, StateCodec):
        coord_struct = jax.ShapeDtypeStruct(
            (resolved_rank, channel_dim), jnp.float32, sharding=subspace_sharding
        )
        mu = mu_storage.init_leaf(coord_struct, role="mu")
        nu = mu_storage.init_leaf(coord_struct, role="nu")
    else:
        mu = jnp.zeros(
            (resolved_rank, channel_dim),
            dtype=mu_storage,
            device=subspace_sharding,
        )
        nu = jnp.zeros_like(mu)
    return APOLLOLeafState(
        projection,
        mu,
        nu,
        jnp.zeros([], dtype=jnp.float32),
        orientation,
        True,
        tuple(param.shape),
        leaf_index,
    )


def _update_leaf(
    grad: Any,
    state: Any,
    param: Any,
    *,
    count,
    count_inc,
    scaling: Scaling,
    scale: float,
    scale_front: bool,
    disable_norm_growth_limiter: bool,
    norm_growth_limiter: float,
    b1,
    b2,
    eps,
    eps_root,
    weight_decay,
    learning_rate,
    mu_storage: MomentStorage,
) -> _LeafUpdateResult:
    if _is_aux_leaf(grad) or _is_aux_leaf(state):
        return _LeafUpdateResult(grad, state)
    codec = mu_storage if isinstance(mu_storage, StateCodec) else None
    projected = isinstance(state, APOLLOLeafState) and state.projected
    projection = state.projection
    # Project and square in float32: low-precision matmuls and squares lose
    # the small gradient components the moments accumulate.
    moment_grad = grad.astype(jnp.float32)
    if projected:
        moment_grad = _project(moment_grad, projection, state.orientation)
    mu, nu = moments(moment_grad, state.mu, state.nu, b1, b2, codec=codec)
    step_size = corrected_step_size(learning_rate, count_inc, b1, b2)
    update = mu / (jnp.sqrt(nu + eps_root) + eps)
    update_norm = state.prev_update_norm
    if projected:
        factors = _scaling_factors(
            moment_grad,
            update,
            scaling=scaling,
            eps=SCALING_FACTOR_EPS,
        )
        update = _apply_scaling(grad.astype(jnp.float32), factors, state.orientation)
        update, update_norm = _apply_reference_scale_and_limiter(
            update,
            previous_norm=state.prev_update_norm,
            first_step=count_inc == 1,
            scale=scale,
            scale_front=scale_front,
            disable_norm_growth_limiter=disable_norm_growth_limiter,
            norm_growth_limiter=norm_growth_limiter,
        )
    update = decay_after_step(-step_size * update, param, learning_rate, weight_decay)
    update = update.astype(jnp.result_type(grad, jnp.float32))
    mu_next = (
        codec.encode_leaf(mu, state.mu, role="mu")
        if codec is not None
        else mu.astype(mu_storage)
    )
    nu_next = (
        codec.encode_leaf(nu, state.nu, role="nu")
        if codec is not None
        else nu.astype(mu_storage)
    )
    return _LeafUpdateResult(
        update,
        APOLLOLeafState(
            projection,
            mu_next,
            nu_next,
            update_norm.astype(jnp.float32),
            state.orientation,
            state.projected,
            state.shape,
            state.leaf_index,
        ),
    )


def _refresh_projections(
    leaves: Any,
    *,
    count,
    projection_seed: int,
    projection_refresh_interval: int | None,
) -> Any:
    """Redraw every projected leaf's projection on refresh steps."""

    if projection_refresh_interval is None:
        return leaves
    flat, treedef = jax.tree.flatten(leaves, is_leaf=_is_state_or_passthrough)
    projected = [
        index
        for index, leaf in enumerate(flat)
        if isinstance(leaf, APOLLOLeafState) and leaf.projected
    ]
    if not projected:
        return leaves

    def redraw(_):
        shapes = {flat[i].leaf_index: flat[i].projection.shape for i in projected}
        return _draw_projections(projection_seed, count, shapes)

    # One skip for all leaves: each _run_if is a while loop that splits the
    # update's CUDA graph, which costs ~20 us per loop on A100 GPUs.
    projections = _run_if(
        (count > 0) & (count % projection_refresh_interval == 0),
        redraw,
        [flat[index].projection for index in projected],
    )
    for index, projection in zip(projected, projections, strict=True):
        flat[index] = replace(flat[index], projection=projection)
    return jax.tree.unflatten(treedef, flat)


def _draw_projections(seed, step, shapes):
    if not shapes:
        return []
    root = jax.random.PRNGKey(seed)

    def key(index):
        return jax.random.fold_in(jax.random.fold_in(root, index), step)

    # RBG's vmap sampler uses the first key for every draw in the batch.
    if str(jax.random.key_impl(root)) in ("rbg", "unsafe_rbg"):
        draws = [
            jax.random.normal(key(i), shape, jnp.float32) for i, shape in shapes.items()
        ]
    else:
        keys = jax.vmap(key)(jnp.asarray(list(shapes), dtype=jnp.uint32))
        draws = normal_sketches_from_keys(keys, shapes.values())
    return [
        draw / math.sqrt(shape[0])
        for draw, shape in zip(draws, shapes.values(), strict=True)
    ]


def _project(
    grad: jax.Array,
    projection: jax.Array,
    orientation: Orientation,
) -> jax.Array:
    if orientation == "left":
        return projection.astype(grad.dtype) @ grad
    if orientation == "right":
        return (grad @ projection.T.astype(grad.dtype)).T
    raise ValueError("full fallback leaves are not projected.")


def _scaling_factors(
    projected_grad: jax.Array,
    projected_update: jax.Array,
    *,
    scaling: Scaling,
    eps,
) -> jax.Array:
    if scaling == "tensor":
        return jnp.linalg.norm(projected_update) / (
            jnp.linalg.norm(projected_grad) + eps
        )
    update_norm = jnp.linalg.norm(projected_update, axis=0)
    grad_norm = jnp.linalg.norm(projected_grad, axis=0)
    return update_norm / (grad_norm + eps)


def _apply_scaling(
    grad: jax.Array,
    factors: jax.Array,
    orientation: Orientation,
) -> jax.Array:
    if factors.ndim == 0:
        return grad * factors
    if orientation == "left":
        return grad * factors[None, :]
    if orientation == "right":
        return grad * factors[:, None]
    raise ValueError("full fallback leaves are not APOLLO-scaled.")


def _apply_reference_scale_and_limiter(
    update: jax.Array,
    *,
    previous_norm: jax.Array,
    first_step: jax.Array,
    scale: float,
    scale_front: bool,
    disable_norm_growth_limiter: bool,
    norm_growth_limiter: float,
) -> tuple[jax.Array, jax.Array]:
    scale_factor = math.sqrt(scale)
    update = update * scale_factor if scale_front else update
    if disable_norm_growth_limiter:
        tracked_norm = jnp.linalg.norm(update)
        return (update if scale_front else update * scale_factor), tracked_norm
    norm = jnp.linalg.norm(update)
    ratio = norm / ((previous_norm + SCALING_FACTOR_EPS) * norm_growth_limiter)
    limiter = jnp.where(first_step, 1.0, jnp.maximum(ratio, 1.0))
    update = update / limiter
    return (update if scale_front else update * scale_factor), norm / limiter


def _eligible(param: Any) -> bool:
    return hasattr(param, "shape") and len(param.shape) == 2


def _resolve_orientation(rows: int, cols: int) -> Literal["left", "right"]:
    return "right" if rows >= cols else "left"


def _is_state_or_passthrough(value: Any) -> bool:
    return isinstance(value, APOLLOLeafState) or _is_aux_leaf(value)


__all__ = (
    "APOLLOLeafState",
    "ScaleByAPOLLOState",
    "apollo_adamw",
    "apollo_state_nbytes",
)
