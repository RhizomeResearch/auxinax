"""GaLore projected AdamW optimizer."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from optax._src import utils

from auxinax.utils import (
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    _resolve_scalar,
    _run_if,
    _safe_increment,
)

from ._projected_adam import corrected_step_size, decay_after_step
from ._projected_adam import moments as adam_moments
from ._tensor_factors import (
    _parameter_sharding,
    auto_partition_matrix_update,
    factor_sharding,
)
from .codecs import (
    EncodedStateLeaf,
    MomentStorage,
    SplitCodec,
    StateCodec,
    _resolve_moment_storage,
    tree_state_nbytes,
)

Projection = Literal["std", "auto", "left", "right", "two_sided"]
StateOnRefresh = Literal["reuse_coordinates", "reset", "transport"]


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class GaLoreLeafState:
    """Per-leaf projected or fallback Adam state."""

    basis_left: jax.Array
    basis_right: jax.Array
    mu: Any
    nu: Any
    orientation: Literal["left", "right", "full"]
    projected: bool
    shape: tuple[int, ...]

    def tree_flatten(self):
        return (self.basis_left, self.basis_right, self.mu, self.nu), (
            self.orientation,
            self.projected,
            self.shape,
        )

    def tree_flatten_with_keys(self):
        children, metadata = self.tree_flatten()
        keys = map(jax.tree_util.GetAttrKey, ("basis_left", "basis_right", "mu", "nu"))
        return tuple(zip(keys, children, strict=True)), metadata

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        orientation, projected, shape = aux_data
        basis_left, basis_right, mu, nu = children
        return cls(
            basis_left=basis_left,
            basis_right=basis_right,
            mu=mu,
            nu=nu,
            orientation=orientation,
            projected=projected,
            shape=shape,
        )


class ScaleByGaLoreState(NamedTuple):
    """State for GaLore projected Adam."""

    count: jax.Array
    leaves: Any


@dataclass(frozen=True)
class _LeafUpdateResult:
    update: Any
    state: Any


def galore_adamw(
    learning_rate: optax.ScalarOrSchedule,
    *,
    rank: int,
    update_interval: int = 200,
    scale: float = 1.0,
    projection: Projection = "std",
    basis_method: Literal["svd", "randomized_svd"] = "svd",
    canonicalize_basis: bool = False,
    basis_dtype: jax.typing.DTypeLike = jnp.float32,
    state_on_basis_refresh: StateOnRefresh = "reuse_coordinates",
    min_matrix_size: int = 4096,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-6,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = jnp.float32,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
) -> optax.GradientTransformation:
    """AdamW with GaLore low-rank moment states for eligible matrices.

    ``weight_decay_mask`` is a tree with the structure of the params, or a
    callable returning one, whose boolean leaves select the leaves to decay.
    By default every leaf decays.
    """

    if rank < 1:
        raise ValueError("GaLore rank must be >= 1.")
    if update_interval < 1:
        raise ValueError("GaLore update_interval must be >= 1.")
    if scale <= 0.0:
        raise ValueError("GaLore scale must be positive.")
    if min_matrix_size < 0:
        raise ValueError("GaLore min_matrix_size must be non-negative.")
    if projection not in {"std", "auto", "left", "right", "two_sided"}:
        raise ValueError(
            "GaLore projection must be 'std', 'auto', 'left', 'right', or 'two_sided'."
        )
    if basis_method != "svd":
        raise NotImplementedError("GaLore currently supports basis_method='svd'.")
    if state_on_basis_refresh not in {"reuse_coordinates", "reset", "transport"}:
        raise ValueError(
            "GaLore state_on_basis_refresh must be 'reuse_coordinates', "
            "'reset', or 'transport'."
        )

    basis_dtype = cast(jax.typing.DTypeLike, utils.canonicalize_dtype(basis_dtype))
    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=False,
        allow_split_codec=True,
        caller="galore_adamw",
    )
    codec = resolved_mu_storage if isinstance(resolved_mu_storage, StateCodec) else None
    if codec is not None and (codec.needs_prng_key("mu") or codec.needs_prng_key("nu")):
        raise ValueError(
            "galore_adamw does not support stochastic StateCodecs such as "
            f"{type(codec).__name__}(stochastic_rounding=True)."
        )
    decay_requires_params = callable(weight_decay) or weight_decay != 0.0

    def init_fn(params):
        _require_trainable_tree(params, caller="galore_adamw")
        _reject_complex_tree(params, "GaLore")
        leaves = jax.tree.map(
            lambda param: _init_leaf_state(
                param,
                rank=rank,
                projection=projection,
                basis_dtype=basis_dtype,
                mu_storage=resolved_mu_storage,
                min_matrix_size=min_matrix_size,
            ),
            params,
            is_leaf=_is_aux_leaf,
        )
        return ScaleByGaLoreState(count=jnp.zeros([], jnp.int32), leaves=leaves)

    @auto_partition_matrix_update
    @jax.default_matmul_precision("highest")
    def update_fn(updates, state, params=None):
        _reject_complex_tree(updates, "GaLore")
        if params is not None:
            _reject_complex_tree(params, "GaLore")
        if not decay_requires_params:
            params = jax.tree.map(lambda _: None, updates)
        elif params is None:
            raise ValueError(
                "`params` must be provided to `galore_adamw` when weight_decay "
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
        should_refresh = (state.count % update_interval) == 0
        wd_step = _resolve_scalar(weight_decay, state.count)
        lr = _resolve_scalar(learning_rate, state.count)

        leaves = _refresh_projected_leaves(
            updates,
            state.leaves,
            should_refresh=should_refresh,
            canonicalize_basis=canonicalize_basis,
            transport=state_on_basis_refresh == "transport",
            basis_dtype=basis_dtype,
            codec=codec,
        )
        results = jax.tree.map(
            lambda grad, leaf_state, param: _update_leaf(
                grad,
                leaf_state,
                param,
                count_inc=count_inc,
                should_refresh=should_refresh,
                state_on_basis_refresh=state_on_basis_refresh,
                b1=b1,
                b2=b2,
                eps=eps,
                eps_root=eps_root,
                scale=scale,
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
        return new_updates, ScaleByGaLoreState(count=count_inc, leaves=new_leaves)

    return optax.GradientTransformation(init_fn, update_fn)


def _moment_pair_nbytes(
    moment_shape: tuple[int, ...],
    moment_storage: MomentStorage,
) -> int:
    resolved = _resolve_moment_storage(
        moment_storage,
        allow_ema_codec=False,
        allow_split_codec=True,
        caller="projected_state_nbytes",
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


def projected_state_nbytes(
    shape: tuple[int, ...],
    *,
    rank: int,
    projection: Projection = "std",
    basis_dtype: jax.typing.DTypeLike = jnp.float32,
    moment_dtype: MomentStorage = jnp.float32,
    min_matrix_size: int = 4096,
) -> int:
    """Estimate GaLore basis plus two projected moment buffers for one leaf."""

    if len(shape) != 2 or math.prod(shape) < min_matrix_size:
        return _moment_pair_nbytes(shape, moment_dtype)
    rows, cols = shape
    rank = min(rank, rows, cols)
    orientation = _resolve_orientation(rows, cols, projection)
    basis_items = (
        (rows + cols) * rank
        if orientation == "full"
        else (rows if orientation == "left" else cols) * rank
    )
    coord_shape = (
        (rank, rank)
        if orientation == "full"
        else ((rank, cols) if orientation == "left" else (rows, rank))
    )
    return int(basis_items * jnp.dtype(basis_dtype).itemsize) + _moment_pair_nbytes(
        coord_shape, moment_dtype
    )


def _init_leaf_state(
    param: Any,
    *,
    rank: int,
    projection: Projection,
    basis_dtype,
    mu_storage: MomentStorage,
    min_matrix_size: int,
) -> Any:
    if _is_aux_leaf(param):
        return param
    if not _eligible(param, min_matrix_size=min_matrix_size):
        empty = jnp.zeros((0,), dtype=basis_dtype)
        if isinstance(mu_storage, StateCodec):
            mu = mu_storage.init_leaf(param, role="mu")
            nu = mu_storage.init_leaf(param, role="nu")
        else:
            mu = jnp.zeros_like(param, dtype=mu_storage)
            nu = jnp.zeros_like(mu)
        return GaLoreLeafState(
            empty,
            jnp.zeros_like(empty),
            mu,
            nu,
            "full",
            False,
            tuple(param.shape),
        )
    rows, cols = param.shape
    rank = min(rank, rows, cols)
    orientation = _resolve_orientation(rows, cols, projection)
    empty = jnp.zeros((0,), dtype=basis_dtype, device=factor_sharding(param))
    basis_left = (
        empty
        if orientation == "right"
        else jnp.zeros(
            (rows, rank), dtype=basis_dtype, device=factor_sharding(param, 0, None)
        )
    )
    basis_right = (
        empty
        if orientation == "left"
        else jnp.zeros(
            (cols, rank), dtype=basis_dtype, device=factor_sharding(param, 1, None)
        )
    )
    if orientation == "left":
        coord_shape, axes = (rank, cols), (None, 1)
    elif orientation == "right":
        coord_shape, axes = (rows, rank), (0, None)
    else:
        coord_shape, axes = (rank, rank), (None, None)
    subspace_sharding = factor_sharding(param, *axes)
    if isinstance(mu_storage, StateCodec):
        coord_struct = jax.ShapeDtypeStruct(
            coord_shape, jnp.float32, sharding=subspace_sharding
        )
        mu = mu_storage.init_leaf(coord_struct, role="mu")
        nu = mu_storage.init_leaf(coord_struct, role="nu")
    else:
        mu = jnp.zeros(coord_shape, dtype=mu_storage, device=subspace_sharding)
        nu = jnp.zeros_like(mu)
    return GaLoreLeafState(
        basis_left,
        basis_right,
        mu,
        nu,
        orientation,
        True,
        tuple(param.shape),
    )


def _update_leaf(
    grad: Any,
    state: Any,
    param: Any,
    *,
    count_inc,
    should_refresh,
    state_on_basis_refresh: StateOnRefresh,
    b1,
    b2,
    eps,
    eps_root,
    scale: float,
    weight_decay,
    learning_rate,
    mu_storage: MomentStorage,
) -> _LeafUpdateResult:
    """Update one leaf whose basis and moments ``_refresh_projected_leaves`` refreshed."""
    if _is_aux_leaf(grad) or _is_aux_leaf(state):
        return _LeafUpdateResult(grad, state)
    codec = mu_storage if isinstance(mu_storage, StateCodec) else None
    projected = isinstance(state, GaLoreLeafState) and state.projected
    basis_left, basis_right = state.basis_left, state.basis_right
    # Project and square in float32: low-precision matmuls and squares lose
    # the small gradient components the moments accumulate.
    moment_grad = grad.astype(jnp.float32)
    mu_prev, nu_prev = state.mu, state.nu
    if projected:
        moment_grad = _project(moment_grad, basis_left, basis_right, state.orientation)
        if state_on_basis_refresh == "reset":
            if codec is not None:
                coord_shape = (
                    state.mu.logical_shape
                    if isinstance(state.mu, EncodedStateLeaf)
                    else state.mu.shape
                )
                ref_buf = (
                    state.mu.buffers[0]
                    if isinstance(state.mu, EncodedStateLeaf)
                    else state.mu
                )
                coord_struct = jax.ShapeDtypeStruct(
                    coord_shape, jnp.float32, sharding=_parameter_sharding(ref_buf)
                )
                zero_mu = codec.init_leaf(coord_struct, role="mu")
                zero_nu = codec.init_leaf(coord_struct, role="nu")
                mu_prev = jax.tree.map(
                    lambda z, m: jnp.where(should_refresh, z, m), zero_mu, state.mu
                )
                nu_prev = jax.tree.map(
                    lambda z, n: jnp.where(should_refresh, z, n), zero_nu, state.nu
                )
            else:
                mu_prev = jnp.where(should_refresh, jnp.zeros_like(state.mu), state.mu)
                nu_prev = jnp.where(should_refresh, jnp.zeros_like(state.nu), state.nu)
    mu, nu = adam_moments(moment_grad, mu_prev, nu_prev, b1, b2, codec=codec)
    update = mu / (jnp.sqrt(nu + eps_root) + eps)
    if projected:
        update = _reconstruct(update, basis_left, basis_right, state.orientation)
        update = update * scale
    step_size = corrected_step_size(learning_rate, count_inc, b1, b2)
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
        GaLoreLeafState(
            basis_left,
            basis_right,
            mu_next,
            nu_next,
            state.orientation,
            state.projected,
            state.shape,
        ),
    )


def _refresh_projected_leaves(
    grads: Any,
    leaves: Any,
    *,
    should_refresh,
    transport: bool,
    canonicalize_basis: bool = False,
    basis_dtype,
    codec: StateCodec | None = None,
) -> Any:
    """Refresh every projected basis on refresh steps, transporting moments."""

    flat, treedef = jax.tree.flatten(leaves, is_leaf=_is_state_or_passthrough)
    flat_grads = treedef.flatten_up_to(grads)
    projected = [
        index
        for index, leaf in enumerate(flat)
        if isinstance(leaf, GaLoreLeafState) and leaf.projected
    ]
    if not projected:
        return leaves

    def current(state):
        moments = (state.mu, state.nu) if transport else ()
        return (state.basis_left, state.basis_right, *moments)

    def refresh(_):
        refreshed = []
        for index in projected:
            state = flat[index]
            bases = _fresh_basis(
                flat_grads[index], state, basis_dtype, canonicalize_basis
            )
            moments = (
                _transported_moments(state, *bases, codec=codec) if transport else ()
            )
            refreshed.append((*bases, *moments))
        return refreshed

    # The SVDs run once per refresh interval. Skip them all in one _run_if:
    # a lax.cond stalls H100 GPUs (driver 595) when XLA captures it into a
    # CUDA graph, and each _run_if is a while loop that splits the update's
    # CUDA graph.
    refreshed = _run_if(
        should_refresh, refresh, [current(flat[index]) for index in projected]
    )
    for index, (basis_left, basis_right, *moments) in zip(
        projected, refreshed, strict=True
    ):
        state = replace(flat[index], basis_left=basis_left, basis_right=basis_right)
        if transport:
            state = replace(state, mu=moments[0], nu=moments[1])
        flat[index] = state
    return jax.tree.unflatten(treedef, flat)


def _fresh_basis(
    grad: jax.Array, state: GaLoreLeafState, basis_dtype, canonicalize_basis
) -> tuple[jax.Array, jax.Array]:
    coord_shape = (
        state.mu.logical_shape
        if isinstance(state.mu, EncodedStateLeaf)
        else state.mu.shape
    )
    basis_left, basis_right = _basis_from_grad(grad, state.orientation, coord_shape)
    if canonicalize_basis:
        if state.orientation != "right":
            basis_left = _canonicalize_basis(basis_left)
        if state.orientation != "left":
            basis_right = _canonicalize_basis(basis_right)
    return (
        state.basis_left
        if state.orientation == "right"
        else basis_left.astype(basis_dtype),
        state.basis_right
        if state.orientation == "left"
        else basis_right.astype(basis_dtype),
    )


def _transported_moments(
    state: GaLoreLeafState,
    basis_left: jax.Array,
    basis_right: jax.Array,
    *,
    codec: StateCodec | None = None,
) -> tuple[Any, Any]:
    """Express ``state``'s moments in the new bases."""

    mu_in = (
        codec.decode_leaf(state.mu, role="mu")
        if codec is not None
        else state.mu.astype(jnp.float32)
    )
    nu_in = (
        codec.decode_leaf(state.nu, role="nu")
        if codec is not None
        else state.nu.astype(jnp.float32)
    )
    if state.orientation == "left":
        overlap = basis_left.T.astype(jnp.float32) @ state.basis_left.astype(
            jnp.float32
        )
        mu = overlap @ mu_in
        nu = jnp.square(overlap) @ nu_in
    elif state.orientation == "right":
        overlap = state.basis_right.T.astype(jnp.float32) @ basis_right.astype(
            jnp.float32
        )
        mu = mu_in @ overlap
        nu = nu_in @ jnp.square(overlap)
    else:
        left_overlap = basis_left.T.astype(jnp.float32) @ state.basis_left.astype(
            jnp.float32
        )
        right_overlap = state.basis_right.T.astype(jnp.float32) @ basis_right.astype(
            jnp.float32
        )
        mu = left_overlap @ mu_in @ right_overlap
        nu = jnp.square(left_overlap) @ nu_in @ jnp.square(right_overlap)
    if codec is not None:
        return (
            codec.encode_leaf(mu, state.mu, role="mu"),
            codec.encode_leaf(nu, state.nu, role="nu"),
        )
    return mu.astype(state.mu.dtype), nu.astype(state.nu.dtype)


def _basis_from_grad(
    grad: jax.Array,
    orientation: Literal["left", "right", "full"],
    coord_shape: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
    grad32 = grad.astype(jnp.float32)
    u, _, vh = jnp.linalg.svd(grad32, full_matrices=False)
    if orientation == "left":
        rank = coord_shape[0]
        return u[:, :rank], jnp.zeros((0,), dtype=grad32.dtype)
    if orientation == "right":
        rank = coord_shape[1]
        return jnp.zeros((0,), dtype=grad32.dtype), vh[:rank].T
    rank = coord_shape[0]
    return u[:, :rank], vh[:rank].T


def _canonicalize_basis(basis: jax.Array) -> jax.Array:
    abs_basis = jnp.abs(basis)
    pivot = jnp.argmax(abs_basis, axis=0)
    signs = jnp.sign(jnp.take_along_axis(basis, pivot[None, :], axis=0)[0])
    signs = jnp.where(signs == 0, 1.0, signs)
    return basis * signs[None, :]


def _project(
    grad: jax.Array,
    basis_left: jax.Array,
    basis_right: jax.Array,
    orientation: Literal["left", "right", "full"],
) -> jax.Array:
    if orientation == "left":
        return basis_left.T.astype(grad.dtype) @ grad
    if orientation == "right":
        return grad @ basis_right.astype(grad.dtype)
    return basis_left.T.astype(grad.dtype) @ grad @ basis_right.astype(grad.dtype)


def _reconstruct(
    update: jax.Array,
    basis_left: jax.Array,
    basis_right: jax.Array,
    orientation: Literal["left", "right", "full"],
) -> jax.Array:
    if orientation == "left":
        return basis_left.astype(update.dtype) @ update
    if orientation == "right":
        return update @ basis_right.T.astype(update.dtype)
    return basis_left.astype(update.dtype) @ update @ basis_right.T.astype(update.dtype)


def _eligible(param: Any, *, min_matrix_size: int) -> bool:
    return (
        hasattr(param, "shape")
        and len(param.shape) == 2
        and math.prod(param.shape) >= min_matrix_size
    )


def _resolve_orientation(
    rows: int,
    cols: int,
    projection: Projection,
) -> Literal["left", "right", "full"]:
    if projection == "std":
        return "right" if rows >= cols else "left"
    if projection == "auto":
        return "right" if rows <= cols else "left"
    if projection == "two_sided":
        return "full"
    return projection


def _is_state_or_passthrough(value: Any) -> bool:
    return isinstance(value, GaLoreLeafState) or _is_aux_leaf(value)


__all__ = (
    "GaLoreLeafState",
    "ScaleByGaLoreState",
    "galore_adamw",
    "projected_state_nbytes",
)
