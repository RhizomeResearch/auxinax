"""Pion usage notes.

Pion preserves each optimized matrix's singular values up to truncation error. Treat the
initial spectrum as part of the model design: avoid zero, rank-deficient, badly
conditioned, or intentionally under-scaled initialization for matrices routed to
Pion, because the optimizer will not repair those properties later.

Do not route every 2D tensor blindly. Large embedding tables and LM heads can be
expensive because Pion stores in-side and out-side square moment matrices; route
them to the AdamW fallback with ``pion_weight_dimension_numbers`` when that cost
is not acceptable. Keep learnable scale paths, such as normalization parameters,
gates, residual scales, and biases, on the AdamW branch when the model needs
magnitude adaptation.

Weight decay is intentionally applied only to the AdamW fallback branch in
``pion``. Applying additive decay to Pion-managed matrices would change the
singular spectrum and work against the optimizer's core invariant. For
higher-rank tensors such as convolution kernels, provide explicit
``MatrixDimensionNumbers`` so the preserved matrix spectrum matches the intended
input/output axes.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

from auxinax._storage import _needs_bf16_stochastic_key
from auxinax.optim._tensor_factors import auto_partition_matrix_update, factor_sharding
from auxinax.optim.adam import adamw
from auxinax.optim.codecs import (
    MomentStorage,
    StateCodec,
    _is_encoded_state_leaf,
    _is_state_or_aux_leaf,
    _resolve_moment_storage,
)
from auxinax.optim.dimension_numbers import (
    MatrixDimensionNumbers,
    WeightDimNumOrFn,
    _compute_matrix_reshape,
    _get_dimension_numbers,
    _is_dimension_numbers_leaf,
    _make_matrix_partition_fns,
)
from auxinax.utils import (
    MomentumAccumulator,
    _cast_state_tree,
    _fresh_prng_key,
    _momentum_grad_scale,
    _require_trainable_tree,
    _resolve_scalar,
    _run_if,
    _safe_increment,
    _tree_stochastic_cast,
    _unzip_leaf_tuple_tree,
    _validate_beta_static_scalar,
    _validate_positive_static_scalar,
)


class ScaleByPionState(NamedTuple):
    """State for Pion's Lie-algebra moment estimates."""

    count: jax.Array
    m_in: optax.Updates
    v_in: optax.Updates
    m_out: optax.Updates
    v_out: optax.Updates
    key: jax.Array | None


def _zeros_for_pion(
    param: Any,
    dim_nums: MatrixDimensionNumbers | None,
    mu_storage: MomentStorage,
    second_moment: bool,
) -> tuple[Any, Any, Any, Any]:
    if isinstance(param, optax.MaskedNode):
        node = optax.MaskedNode()
        return node, node, node, node
    if param is None or dim_nums is None:
        return None, None, None, None
    if param.ndim < 2:
        raise ValueError(
            f"Pion optimized parameters must have rank >= 2, got {param.ndim=}."
        )

    reshape_fn, _ = _compute_matrix_reshape(param, dim_nums)
    matrix = reshape_fn(param)
    batch, rows, cols = matrix.shape
    if isinstance(mu_storage, StateCodec):
        in_struct = jax.ShapeDtypeStruct(
            (batch, cols, cols),
            jnp.float32,
            sharding=factor_sharding(matrix, 0, 2, None),
        )
        out_struct = jax.ShapeDtypeStruct(
            (batch, rows, rows),
            jnp.float32,
            sharding=factor_sharding(matrix, 0, 1, None),
        )
        m_in = mu_storage.init_leaf(in_struct, role="mu")
        v_in = mu_storage.init_leaf(in_struct, role="nu") if second_moment else None
        m_out = mu_storage.init_leaf(out_struct, role="mu")
        v_out = mu_storage.init_leaf(out_struct, role="nu") if second_moment else None
        return m_in, v_in, m_out, v_out
    m_in = jnp.zeros(
        (batch, cols, cols),
        dtype=mu_storage,
        device=factor_sharding(matrix, 0, 2, None),
    )
    v_in = jnp.zeros_like(m_in) if second_moment else None
    m_out = jnp.zeros(
        (batch, rows, rows),
        dtype=mu_storage,
        device=factor_sharding(matrix, 0, 1, None),
    )
    v_out = jnp.zeros_like(m_out) if second_moment else None
    return m_in, v_in, m_out, v_out


def _e2(
    A: jax.Array,
    eta_alpha: jax.Array,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
    size = A.shape[-1]
    eye = jnp.eye(size, dtype=A.dtype)
    X = eta_alpha[..., None, None] * A
    return eye + X + 0.5 * jnp.matmul(X, X, precision=precision)


@dataclass(frozen=True)
class _AlternatingStep:
    """One leaf's two Pion sides, run for all leaves by ``_alternate_sides``.

    Not a PyTree, so tree utilities keep it whole as a leaf.
    """

    weight: jax.Array
    out_step: Callable[[], jax.Array]
    in_step: Callable[[], jax.Array]
    finish: Callable[[jax.Array], Any]


def _alternate_sides(steps: Any, count: jax.Array) -> Any:
    """Apply the out side on even counts and the in side on odd counts.

    Each side runs once for all leaves. A lax.cond stalls H100 GPUs (driver
    595) when XLA captures it into a CUDA graph, a select would double the
    matmuls, and each _run_if is a while loop that splits the CUDA graph, so
    the sides share two.
    """

    is_step = lambda x: isinstance(x, _AlternatingStep)
    flat, treedef = jax.tree.flatten(steps, is_leaf=is_step)
    indices = [index for index, leaf in enumerate(flat) if is_step(leaf)]
    if not indices:
        return steps
    even = count % 2 == 0
    weights = [flat[index].weight for index in indices]
    weights = _run_if(even, lambda _: [flat[i].out_step() for i in indices], weights)
    weights = _run_if(
        jnp.logical_not(even), lambda _: [flat[i].in_step() for i in indices], weights
    )
    for index, weight in zip(indices, weights, strict=True):
        flat[index] = flat[index].finish(weight)
    return jax.tree.unflatten(treedef, flat)


def _pion_matrix_update(
    grad: Any,
    param: Any,
    m_in_prev: Any,
    v_in_prev: Any,
    m_out_prev: Any,
    v_out_prev: Any,
    dim_nums: MatrixDimensionNumbers | None,
    learning_rate: optax.ScalarOrSchedule,
    b1: float,
    b2: float | None,
    rms_constant: float,
    eps: float,
    alternating: bool,
    count: jax.Array,
    precision: jax.lax.PrecisionLike,
    momentum_accumulator: MomentumAccumulator,
    codec: StateCodec | None = None,
    key_m_in: jax.Array | None = None,
    key_v_in: jax.Array | None = None,
    key_m_out: jax.Array | None = None,
    key_v_out: jax.Array | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    if isinstance(param, optax.MaskedNode) or isinstance(grad, optax.MaskedNode):
        node = optax.MaskedNode()
        return node, node, node, node, node
    if grad is None or param is None or dim_nums is None:
        return grad, m_in_prev, v_in_prev, m_out_prev, v_out_prev

    reshape_fn, inverse_fn = _compute_matrix_reshape(param, dim_nums)
    W = reshape_fn(param).astype(jnp.float32)
    G = reshape_fn(grad).astype(jnp.float32)

    G_in = jnp.matmul(jnp.swapaxes(W, -1, -2), G, precision=precision)
    G_in = G_in - jnp.swapaxes(G_in, -1, -2)
    G_out = jnp.matmul(G, jnp.swapaxes(W, -1, -2), precision=precision)
    G_out = G_out - jnp.swapaxes(G_out, -1, -2)

    grad_scale = _momentum_grad_scale(b1, momentum_accumulator)
    m_in_prev_f32 = (
        codec.decode_leaf(m_in_prev, role="mu")
        if codec is not None
        else m_in_prev.astype(jnp.float32)
    )
    m_out_prev_f32 = (
        codec.decode_leaf(m_out_prev, role="mu")
        if codec is not None
        else m_out_prev.astype(jnp.float32)
    )
    m_in = b1 * m_in_prev_f32 + grad_scale * G_in
    m_out = b1 * m_out_prev_f32 + grad_scale * G_out
    v_in = v_out = None
    A_in, A_out = -m_in, -m_out
    if b2 is not None:
        v_in_prev_f32 = (
            codec.decode_leaf(v_in_prev, role="nu")
            if codec is not None
            else v_in_prev.astype(jnp.float32)
        )
        v_out_prev_f32 = (
            codec.decode_leaf(v_out_prev, role="nu")
            if codec is not None
            else v_out_prev.astype(jnp.float32)
        )
        v_in = b2 * v_in_prev_f32 + (1.0 - b2) * jnp.square(G_in)
        v_out = b2 * v_out_prev_f32 + (1.0 - b2) * jnp.square(G_out)
        A_in /= jnp.sqrt(v_in) + eps
        A_out /= jnp.sqrt(v_out) + eps

    rows, cols = W.shape[-2], W.shape[-1]
    target_rms = rms_constant * math.sqrt(rows * cols)
    lr = _resolve_scalar(learning_rate, count)
    lr = jnp.asarray(lr, dtype=jnp.float32)

    def out_step():
        direction = jnp.matmul(A_out, W, precision=precision)
        alpha = target_rms / (jnp.linalg.norm(direction, axis=(-2, -1)) + 1e-12)
        E_out = _e2(A_out, lr * alpha, precision)
        return jnp.matmul(E_out, W, precision=precision)

    def in_step():
        direction = jnp.matmul(W, A_in, precision=precision)
        alpha = target_rms / (jnp.linalg.norm(direction, axis=(-2, -1)) + 1e-12)
        E_in = _e2(A_in, lr * alpha, precision)
        return jnp.matmul(W, E_in, precision=precision)

    def bilateral_step():
        left = jnp.matmul(A_out, W, precision=precision)
        right = jnp.matmul(W, A_in, precision=precision)
        alpha = target_rms / (jnp.linalg.norm(left + right, axis=(-2, -1)) + 1e-12)
        E_out = _e2(A_out, lr * alpha, precision)
        E_in = _e2(A_in, lr * alpha, precision)
        return jnp.matmul(
            jnp.matmul(E_out, W, precision=precision), E_in, precision=precision
        )

    def finish(W_new):
        return inverse_fn(W_new - W).astype(param.dtype)

    if codec is not None:
        m_in_out = codec.encode_leaf(m_in, m_in_prev, role="mu", key=key_m_in)
        m_out_out = codec.encode_leaf(m_out, m_out_prev, role="mu", key=key_m_out)
        v_in_out = (
            codec.encode_leaf(v_in, v_in_prev, role="nu", key=key_v_in)
            if v_in is not None
            else None
        )
        v_out_out = (
            codec.encode_leaf(v_out, v_out_prev, role="nu", key=key_v_out)
            if v_out is not None
            else None
        )
    else:
        m_in_out, v_in_out, m_out_out, v_out_out = m_in, v_in, m_out, v_out

    if alternating:
        # The update is completed for all leaves at once by _alternate_sides.
        step = _AlternatingStep(W, out_step, in_step, finish)
        return step, m_in_out, v_in_out, m_out_out, v_out_out
    return finish(bilateral_step()), m_in_out, v_in_out, m_out_out, v_out_out


def scale_by_pion(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.9,
    b2: float | None = None,
    rms_constant: float = 0.2,
    eps: float = 1e-8,
    alternating: bool = False,
    mu_dtype: MomentStorage = None,
    momentum_accumulator: MomentumAccumulator = "ema",
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    r"""Pion's spectrum-preserving matrix update as an Optax transform.

    For a matrix parameter ``W`` and gradient ``G``, Pion forms skew-symmetric
    in/out Lie-algebra gradients and their first moments. Both sides use a
    second-order exponential update with target RMS 0.2. Set ``b2`` to
    normalize by second moments, or ``alternating=True`` to start with the in side. The returned Optax update is ``W_next - W`` because Optax
    applies updates by addition.
    """
    _validate_beta_static_scalar("b1", b1)
    if b2 is not None:
        _validate_beta_static_scalar("b2", b2)
    _validate_positive_static_scalar("rms_constant", rms_constant)
    _validate_positive_static_scalar("eps", eps)
    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=False,
        allow_split_codec=True,
        caller="pion",
    )
    codec = resolved_mu_storage if isinstance(resolved_mu_storage, StateCodec) else None
    is_pion_leaf = lambda x: _is_dimension_numbers_leaf(x) or _is_encoded_state_leaf(x)

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_pion")
        state_key = _fresh_prng_key(key)
        dim_nums = _get_dimension_numbers(weight_dimension_numbers, params)
        states = jax.tree.map(
            lambda p, d: _zeros_for_pion(p, d, resolved_mu_storage, b2 is not None),
            params,
            dim_nums,
            is_leaf=_is_dimension_numbers_leaf,
        )
        m_in, v_in, m_out, v_out = _unzip_leaf_tuple_tree(
            states, 4, like=params, is_leaf=_is_dimension_numbers_leaf
        )
        return ScaleByPionState(
            count=jnp.zeros([], jnp.int32),
            m_in=m_in,
            v_in=v_in,
            m_out=m_out,
            v_out=v_out,
            key=state_key,
        )

    @auto_partition_matrix_update
    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("`params` must be provided to `scale_by_pion`.")

        count_inc = _safe_increment(state.count)
        dim_nums = _get_dimension_numbers(weight_dimension_numbers, params)

        unsupported = jax.tree.leaves(
            jax.tree.map(
                lambda p, d: (
                    p is not None and not isinstance(p, optax.MaskedNode) and d is None
                ),
                params,
                dim_nums,
                is_leaf=_is_dimension_numbers_leaf,
            )
        )
        if any(unsupported):
            raise ValueError(
                "`scale_by_pion` only supports leaves with Pion dimension specs. "
                "Use the public `pion` wrapper for Adam fallback leaves, or pass "
                "a `weight_dimension_numbers` tree that marks every updated leaf."
            )

        if codec is not None:
            m_in_leaves, treedef = jax.tree.flatten(state.m_in, is_leaf=is_pion_leaf)
            n_leaves = len(m_in_leaves)

            def _has_bf16_fallback(tree: Any) -> bool:
                return any(
                    (not _is_state_or_aux_leaf(leaf))
                    and hasattr(leaf, "dtype")
                    and leaf.dtype == jnp.bfloat16
                    for leaf in jax.tree.leaves(tree, is_leaf=is_pion_leaf)
                )

            need_m_key = (
                codec.needs_prng_key("mu")
                or _has_bf16_fallback(state.m_in)
                or _has_bf16_fallback(state.m_out)
            )
            need_v_key = b2 is not None and (
                codec.needs_prng_key("nu")
                or _has_bf16_fallback(state.v_in)
                or _has_bf16_fallback(state.v_out)
            )
            active_slots = (2 if need_m_key else 0) + (2 if need_v_key else 0)
            if active_slots > 0 and n_leaves > 0:
                splits = jax.random.split(cast(jax.Array, state.key), 1 + active_slots)
                next_key = splits[0]
                cursor = 1
                if need_m_key:
                    km_in = list(jax.random.split(splits[cursor], n_leaves))
                    km_out = list(jax.random.split(splits[cursor + 1], n_leaves))
                    cursor += 2
                else:
                    km_in = km_out = [None] * n_leaves
                if need_v_key:
                    kv_in = list(jax.random.split(splits[cursor], n_leaves))
                    kv_out = list(jax.random.split(splits[cursor + 1], n_leaves))
                else:
                    kv_in = kv_out = [None] * n_leaves
            else:
                next_key = state.key
                km_in = km_out = kv_in = kv_out = [None] * n_leaves

            km_in_tree = jax.tree.unflatten(treedef, km_in)
            kv_in_tree = jax.tree.unflatten(treedef, kv_in)
            km_out_tree = jax.tree.unflatten(treedef, km_out)
            kv_out_tree = jax.tree.unflatten(treedef, kv_out)

            out = jax.tree.map(
                lambda g, p, mi, vi, mo, vo, d, kmi, kvi, kmo, kvo: _pion_matrix_update(
                    g,
                    p,
                    mi,
                    vi,
                    mo,
                    vo,
                    d,
                    learning_rate,
                    b1,
                    b2,
                    rms_constant,
                    eps,
                    alternating,
                    state.count,
                    precision,
                    momentum_accumulator,
                    codec=codec,
                    key_m_in=kmi,
                    key_v_in=kvi,
                    key_m_out=kmo,
                    key_v_out=kvo,
                ),
                updates,
                params,
                state.m_in,
                state.v_in,
                state.m_out,
                state.v_out,
                dim_nums,
                km_in_tree,
                kv_in_tree,
                km_out_tree,
                kv_out_tree,
                is_leaf=is_pion_leaf,
            )
            new_updates, m_in, v_in, m_out, v_out = _unzip_leaf_tuple_tree(
                out, 5, like=updates, is_leaf=is_pion_leaf
            )
            if alternating:
                new_updates = _alternate_sides(new_updates, count_inc)
            return new_updates, ScaleByPionState(
                count=count_inc,
                m_in=m_in,
                v_in=v_in,
                m_out=m_out,
                v_out=v_out,
                key=next_key,
            )

        out = jax.tree.map(
            lambda g, p, mi, vi, mo, vo, d: _pion_matrix_update(
                g,
                p,
                mi,
                vi,
                mo,
                vo,
                d,
                learning_rate,
                b1,
                b2,
                rms_constant,
                eps,
                alternating,
                state.count,
                precision,
                momentum_accumulator,
            ),
            updates,
            params,
            state.m_in,
            state.v_in,
            state.m_out,
            state.v_out,
            dim_nums,
            is_leaf=is_pion_leaf,
        )

        new_updates, m_in, v_in, m_out, v_out = _unzip_leaf_tuple_tree(
            out, 5, like=updates, is_leaf=is_pion_leaf
        )
        if alternating:
            new_updates = _alternate_sides(new_updates, count_inc)

        float_mu_dtype = cast(jnp.dtype, resolved_mu_storage)
        if _needs_bf16_stochastic_key(float_mu_dtype):
            next_key, sr_in, sr_vin, sr_out, sr_vout = jax.random.split(
                cast(jax.Array, state.key), 5
            )
            m_in = _tree_stochastic_cast(m_in, float_mu_dtype, sr_in)
            v_in = _tree_stochastic_cast(v_in, float_mu_dtype, sr_vin)
            m_out = _tree_stochastic_cast(m_out, float_mu_dtype, sr_out)
            v_out = _tree_stochastic_cast(v_out, float_mu_dtype, sr_vout)
        else:
            next_key = state.key
            m_in = _cast_state_tree(m_in, float_mu_dtype)
            v_in = _cast_state_tree(v_in, float_mu_dtype)
            m_out = _cast_state_tree(m_out, float_mu_dtype)
            v_out = _cast_state_tree(v_out, float_mu_dtype)

        return new_updates, ScaleByPionState(
            count=count_inc,
            m_in=m_in,
            v_in=v_in,
            m_out=m_out,
            v_out=v_out,
            key=next_key,
        )

    return optax.GradientTransformation(init_fn, update_fn)


def pion(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.9,
    b2: float | None = None,
    rms_constant: float = 0.2,
    eps: float = 1e-8,
    alternating: bool = False,
    mu_dtype: MomentStorage = None,
    momentum_accumulator: MomentumAccumulator = "ema",
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    pion_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    key: jax.Array | None = None,
    adam_eps_root: float = 0.0,
    adam_nesterov: bool = False,
) -> optax.GradientTransformation:
    """Pion optimizer with AdamW fallback for non-matrix parameters.

    Matrix leaves are optimized by Pion's orthogonal-equivalence update. Leaves
    without a Pion dimension specification, such as biases and normalization
    scales, are optimized by AdamW. ``weight_decay`` applies only to those AdamW
    fallback leaves; additive decay is intentionally not applied to Pion-managed
    matrices because it would change their singular spectrum.
    """
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    key_pion, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    partition = _make_matrix_partition_fns(pion_weight_dimension_numbers, "pion")

    return optax.partition(
        transforms={
            "pion": scale_by_pion(
                learning_rate=learning_rate,
                b1=b1,
                b2=b2,
                rms_constant=rms_constant,
                eps=eps,
                alternating=alternating,
                mu_dtype=mu_dtype,
                momentum_accumulator=momentum_accumulator,
                weight_dimension_numbers=partition.masked_specs,
                precision=precision,
                key=key_pion,
            ),
            "adam": adamw(
                learning_rate=adam_learning_rate,
                b1=adam_b1,
                b2=adam_b2,
                eps=adam_eps,
                eps_root=adam_eps_root,
                weight_decay=weight_decay,
                weight_decay_mask=weight_decay_mask,
                mu_dtype=mu_dtype,
                nesterov=adam_nesterov,
                key=key_adam,
            ),
        },
        param_labels=partition.labels,
    )
