"""AdamW variants with FP32 moments, stochastic BF16 storage, state codecs, and Magma support."""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from optax._src import numerics

from auxinax._storage import _store_float_leaf
from auxinax.optim.cautious import cautious_preconditioner
from auxinax.optim.codecs import (
    EncodedStateLeaf,
    MomentStorage,
    PairedStateCodec,
    StateCodec,
    _is_state_or_aux_leaf,
    _resolve_moment_storage,
)
from auxinax.optim.magma import apply_magma_internal, validate_magma_args
from auxinax.utils import (
    AxisName,
    _apply_weight_decay_tree,
    _cast_state_tree,
    _fresh_prng_key,
    _has_nonzero_or_scheduled,
    _init_magma_state,
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    _resolve_scalar,
    _safe_bias_correction,
    _safe_increment,
    _tree_stochastic_cast,
    _tree_update_moment_f32,
    _tree_update_moment_sq_f32,
    _unzip_leaf_tuple_tree,
    _zeros_like_tree,
    zeros_like_preserving_sharding,
)


def _has_complex_fallback(codec: StateCodec) -> bool:
    if isinstance(codec, PairedStateCodec):
        return _has_complex_fallback(codec.mu) or _has_complex_fallback(codec.nu)
    fb = codec.fallback_dtype
    return fb is not None and bool(jnp.issubdtype(fb, jnp.complexfloating))


def _is_storage_spec_leaf(x: Any) -> bool:
    return x is None or isinstance(x, StateCodec)


@partial(jax.jit, static_argnums=(10,))
def _adam_codec_step_f32(
    g: jax.Array,
    mu_prev: jax.Array,
    nu_prev: jax.Array,
    b1_f32: jax.Array,
    b2_f32: jax.Array,
    mu_bc_factor: jax.Array,
    nu_bc_factor: jax.Array,
    mu_bc_factor_next: jax.Array,
    eps_f32: jax.Array,
    eps_root_f32: jax.Array,
    nesterov: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    g_f32 = g.astype(jnp.float32)
    mu_f32 = b1_f32 * mu_prev + (jnp.float32(1.0) - b1_f32) * g_f32
    nu_f32 = b2_f32 * nu_prev + (jnp.float32(1.0) - b2_f32) * jnp.square(g_f32)
    if nesterov:
        mu_hat = b1_f32 * (mu_f32 / mu_bc_factor_next) + (jnp.float32(1.0) - b1_f32) * (
            g_f32 / mu_bc_factor
        )
    else:
        mu_hat = mu_f32 / mu_bc_factor
    nu_hat = nu_f32 / nu_bc_factor
    adam_u = mu_hat / (jnp.sqrt(nu_hat + eps_root_f32) + eps_f32)
    return adam_u, mu_f32, nu_f32


class ScaleByAdamState(NamedTuple):
    """State for the Adam algorithm."""

    count: jax.Array  # shape=(), dtype=jnp.int32.
    mu: optax.Updates
    nu: optax.Updates
    magma_s: Any
    key: jax.Array | None


def scale_by_adam(
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = None,
    *,
    leaf_storage: Any | None = None,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    nesterov: bool = False,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    r"""Rescale updates according to the Adam algorithm.

    See :func:`optax.adam` for more details.

    Args:
        b1: Decay rate for the exponentially weighted average of grads.
        b2: Decay rate for the exponentially weighted average of squared grads.
        eps: Term added to the denominator to improve numerical stability.
        eps_root: Term added to the denominator inside the square-root to improve
            numerical stability when backpropagating gradients through the rescaling.
        mu_dtype: Optional dtype or :class:`StateCodec` for Adam state storage.
            Real dtypes are used for both first and second moments; complex first
            moments keep a real second-moment tree.
        leaf_storage: Optional prefix PyTree overriding moment storage per leaf.
            ``None`` leaves inherit ``mu_dtype``; explicit dtypes or
            :class:`StateCodec` instances override individual leaves or subtrees.
        weight_decay: Optional decoupled weight decay applied inside this transform
            when `params` are provided. Public `adamw` only passes nonzero decay here
            when `use_magma=True`; otherwise it applies decay as a separate transform.
        weight_decay_mask: A tree with same structure as (or a prefix of) the params PyTree,
            or a Callable that returns such a pytree given the params/updates.
            The leaves should be booleans, `True` for leaves/subtrees you want to
            apply the weight decay to, and `False` for those you want to skip.
        nesterov: Whether to use Nesterov momentum. The variant of Adam with
            Nesterov momentum is described in [Dozat 2016]
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        axis_name: Named axis that shards the parameters under `vmap` or
            `shard_map`. Read only when `use_magma=True`: Magma reduces its
            alignment statistics over the axis and draws one mask for all shards.
        key: Initial PRNG seed for Magma's Bernoulli sampling and stochastic storage.

    Returns:
        A :class:`optax.GradientTransformation` object.

    Reference:
        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.
    """

    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=True,
        allow_split_codec=True,
        caller="scale_by_adam",
    )
    assert resolved_mu_storage is not None

    has_codec = isinstance(resolved_mu_storage, StateCodec)
    resolved_leaf_storage: Any | None = None
    if leaf_storage is not None:

        def _validate_spec(spec: Any) -> Any:
            if spec is None:
                return None
            return _resolve_moment_storage(
                spec,
                allow_ema_codec=True,
                allow_split_codec=True,
                caller="scale_by_adam",
            )

        resolved_leaf_storage = jax.tree.map(
            _validate_spec, leaf_storage, is_leaf=_is_storage_spec_leaf
        )
        has_codec = has_codec or any(
            isinstance(spec, StateCodec)
            for spec in jax.tree.leaves(
                resolved_leaf_storage, is_leaf=_is_storage_spec_leaf
            )
        )

    if use_magma:
        validate_magma_args(magma_p, magma_tau)
        if has_codec:
            raise ValueError(
                "scale_by_adam does not support use_magma=True with a StateCodec."
            )

    default_fallback_dtype = (
        jnp.dtype(jnp.float32)
        if isinstance(resolved_mu_storage, StateCodec)
        else resolved_mu_storage
    )
    canonical_mu_dtype = (
        None if isinstance(resolved_mu_storage, StateCodec) else resolved_mu_storage
    )
    canonical_nu_dtype = (
        None
        if canonical_mu_dtype is None
        else (
            jnp.dtype(jnp.float32)
            if jnp.issubdtype(canonical_mu_dtype, jnp.complexfloating)
            else canonical_mu_dtype
        )
    )

    def _expand_storage(tree: Any) -> Any:
        if resolved_leaf_storage is None:
            return jax.tree.map(
                lambda _: resolved_mu_storage, tree, is_leaf=_is_aux_leaf
            )

        def _expand_subtree(spec: Any, subtree: Any) -> Any:
            target = resolved_mu_storage if spec is None else spec
            return jax.tree.map(lambda _: target, subtree, is_leaf=_is_aux_leaf)

        return jax.tree.map(
            _expand_subtree,
            resolved_leaf_storage,
            tree,
            is_leaf=_is_storage_spec_leaf,
        )

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_adam")
        state_key = _fresh_prng_key(key)

        if not has_codec and resolved_leaf_storage is None:
            assert canonical_mu_dtype is not None and canonical_nu_dtype is not None
            mu = _zeros_like_tree(params, canonical_mu_dtype)
            nu = jax.tree.map(
                lambda p: (
                    p
                    if _is_aux_leaf(p)
                    else zeros_like_preserving_sharding(p, canonical_nu_dtype)
                ),
                params,
                is_leaf=_is_aux_leaf,
            )
        else:
            if has_codec and resolved_leaf_storage is None:
                _reject_complex_tree(params, "scale_by_adam with a StateCodec")
            storage_tree = _expand_storage(params)

            def _init_leaf(p: Any, spec: Any) -> tuple[Any, Any]:
                if _is_aux_leaf(p):
                    return p, p
                if isinstance(spec, StateCodec):
                    if jnp.issubdtype(p.dtype, jnp.complexfloating):
                        _reject_complex_tree(params, "scale_by_adam with a StateCodec")
                    return (
                        spec.init_leaf(
                            p, role="mu", resolved_fallback=default_fallback_dtype
                        ),
                        spec.init_leaf(
                            p, role="nu", resolved_fallback=default_fallback_dtype
                        ),
                    )
                mu_leaf_dtype = (
                    jnp.complex64
                    if jnp.issubdtype(p.dtype, jnp.complexfloating)
                    and not jnp.issubdtype(spec, jnp.complexfloating)
                    else spec
                )
                nu_leaf_dtype = (
                    jnp.dtype(jnp.float32)
                    if jnp.issubdtype(spec, jnp.complexfloating)
                    else spec
                )
                return (
                    zeros_like_preserving_sharding(p, mu_leaf_dtype),
                    zeros_like_preserving_sharding(p, nu_leaf_dtype),
                )

            mapped = jax.tree.map(
                _init_leaf, params, storage_tree, is_leaf=_is_aux_leaf
            )
            mu, nu = _unzip_leaf_tuple_tree(
                mapped, 2, like=params, is_leaf=_is_aux_leaf
            )

        magma_s = _init_magma_state(params) if use_magma else ()

        return ScaleByAdamState(
            count=jnp.zeros([], jnp.int32),
            mu=mu,
            nu=nu,
            magma_s=magma_s,
            key=state_key,
        )

    def _apply_decay(adam_updates: Any, count: jax.Array, params: Any) -> Any:
        if not _has_nonzero_or_scheduled(weight_decay):
            return adam_updates
        if params is None:
            raise ValueError(
                "`params` must be provided to `scale_by_adam.update` when "
                "`weight_decay` is nonzero or scheduled."
            )
        wd_step = _resolve_scalar(weight_decay, count)
        resolved_mask = _resolve_mask(weight_decay_mask, params)
        if resolved_mask is None:
            resolved_mask = jax.tree.map(
                lambda _: True,
                params,
                is_leaf=_is_aux_leaf,
            )
        return _apply_weight_decay_tree(
            adam_updates,
            params,
            wd_step,
            resolved_mask,
            is_leaf=_is_aux_leaf,
        )

    def update_fn(updates, state, params=None):
        count_inc = _safe_increment(state.count)
        b1_f32 = jnp.asarray(b1, dtype=jnp.float32)
        b2_f32 = jnp.asarray(b2, dtype=jnp.float32)
        eps_f32 = jnp.asarray(eps, dtype=jnp.float32)
        eps_root_f32 = jnp.asarray(eps_root, dtype=jnp.float32)
        mu_bc_factor = jnp.float32(1.0) - jnp.power(b1_f32, count_inc)
        nu_bc_factor = jnp.float32(1.0) - jnp.power(b2_f32, count_inc)
        mu_bc_factor_next = (
            jnp.float32(1.0) - jnp.power(b1_f32, optax.safe_increment(count_inc))
            if nesterov
            else None
        )
        mu_bc_factor_next_arr = (
            mu_bc_factor if mu_bc_factor_next is None else mu_bc_factor_next
        )

        if has_codec or (resolved_leaf_storage is not None and not use_magma):
            if has_codec and resolved_leaf_storage is None:
                _reject_complex_tree(updates, "scale_by_adam with a StateCodec")
            storage_tree = _expand_storage(updates)
            mu_leaves, mu_treedef = jax.tree.flatten(
                state.mu, is_leaf=_is_state_or_aux_leaf
            )
            nu_leaves = jax.tree.leaves(state.nu, is_leaf=_is_state_or_aux_leaf)
            spec_leaves = jax.tree.leaves(storage_tree, is_leaf=_is_state_or_aux_leaf)

            needs_mu_key = False
            needs_nu_key = False
            for spec, mu_leaf, nu_leaf in zip(
                spec_leaves, mu_leaves, nu_leaves, strict=True
            ):
                if not _is_aux_leaf(mu_leaf):
                    if isinstance(mu_leaf, EncodedStateLeaf):
                        needs_mu_key = needs_mu_key or (
                            isinstance(spec, StateCodec) and spec.needs_prng_key("mu")
                        )
                    elif hasattr(mu_leaf, "dtype") and mu_leaf.dtype == jnp.bfloat16:
                        needs_mu_key = True
                if not _is_aux_leaf(nu_leaf):
                    if isinstance(nu_leaf, EncodedStateLeaf):
                        needs_nu_key = needs_nu_key or (
                            isinstance(spec, StateCodec) and spec.needs_prng_key("nu")
                        )
                    elif hasattr(nu_leaf, "dtype") and nu_leaf.dtype == jnp.bfloat16:
                        needs_nu_key = True

            n_leaves = len(mu_leaves)
            if needs_mu_key or needs_nu_key:
                key_mu, key_nu, next_state_key = jax.random.split(
                    cast(jax.Array, state.key), 3
                )
                mu_keys = (
                    list(jax.random.split(key_mu, n_leaves))
                    if needs_mu_key and n_leaves > 0
                    else [None] * n_leaves
                )
                nu_keys = (
                    list(jax.random.split(key_nu, n_leaves))
                    if needs_nu_key and n_leaves > 0
                    else [None] * n_leaves
                )
            else:
                next_state_key = state.key
                mu_keys = [None] * n_leaves
                nu_keys = [None] * n_leaves

            mu_keys_tree = jax.tree.unflatten(mu_treedef, mu_keys)
            nu_keys_tree = jax.tree.unflatten(mu_treedef, nu_keys)

            def _fused_adam_leaf(
                g: Any,
                mu_stored: Any,
                nu_stored: Any,
                spec: Any,
                k_mu: jax.Array | None,
                k_nu: jax.Array | None,
            ) -> tuple[Any, Any, Any]:
                if (
                    _is_aux_leaf(g)
                    or _is_aux_leaf(mu_stored)
                    or _is_aux_leaf(nu_stored)
                ):
                    return g, mu_stored, nu_stored
                if isinstance(spec, StateCodec):
                    if jnp.issubdtype(g.dtype, jnp.complexfloating):
                        raise ValueError(
                            "scale_by_adam with a StateCodec does not support complex leaves."
                        )
                    mu_prev = spec.decode_leaf(mu_stored, role="mu")
                    nu_prev = spec.decode_leaf(nu_stored, role="nu")
                    adam_u, mu_f32, nu_f32 = _adam_codec_step_f32(
                        g,
                        mu_prev,
                        nu_prev,
                        b1_f32,
                        b2_f32,
                        mu_bc_factor,
                        nu_bc_factor,
                        mu_bc_factor_next_arr,
                        eps_f32,
                        eps_root_f32,
                        nesterov,
                    )
                    mu_next = spec.encode_leaf(mu_f32, mu_stored, role="mu", key=k_mu)
                    nu_next = spec.encode_leaf(nu_f32, nu_stored, role="nu", key=k_nu)
                    return adam_u, mu_next, nu_next

                compute_dtype = (
                    jnp.complex64
                    if jnp.issubdtype(g.dtype, jnp.complexfloating)
                    or jnp.issubdtype(mu_stored.dtype, jnp.complexfloating)
                    else jnp.float32
                )
                g_c = g.astype(compute_dtype)
                mu_f32 = (
                    b1_f32 * mu_stored.astype(compute_dtype)
                    + (jnp.float32(1.0) - b1_f32) * g_c
                )
                sq_norm = (
                    numerics.abs_sq(g_c)
                    if jnp.issubdtype(compute_dtype, jnp.complexfloating)
                    else jnp.square(g_c)
                )
                nu_f32 = (
                    b2_f32 * jnp.real(nu_stored).astype(jnp.float32)
                    + (jnp.float32(1.0) - b2_f32) * sq_norm
                )
                if nesterov:
                    mu_hat = b1_f32 * (mu_f32 / cast(jax.Array, mu_bc_factor_next)) + (
                        jnp.float32(1.0) - b1_f32
                    ) * (g_c / mu_bc_factor)
                else:
                    mu_hat = mu_f32 / mu_bc_factor
                nu_hat = nu_f32 / nu_bc_factor
                adam_u = mu_hat / (jnp.sqrt(nu_hat + eps_root) + eps)
                mu_target_dtype = jnp.dtype(mu_stored.dtype)
                nu_target_dtype = jnp.dtype(nu_stored.dtype)
                mu_next = _store_float_leaf(
                    mu_f32,
                    mu_target_dtype,
                    key=k_mu,
                    stochastic=(mu_target_dtype == jnp.dtype(jnp.bfloat16)),
                    preserve_complex=True,
                    reference=mu_stored,
                )
                nu_next = _store_float_leaf(
                    nu_f32,
                    nu_target_dtype,
                    key=k_nu,
                    stochastic=(nu_target_dtype == jnp.dtype(jnp.bfloat16)),
                    preserve_complex=False,
                    reference=nu_stored,
                )
                return adam_u, mu_next, nu_next

            mapped = jax.tree.map(
                _fused_adam_leaf,
                updates,
                state.mu,
                state.nu,
                storage_tree,
                mu_keys_tree,
                nu_keys_tree,
                is_leaf=_is_state_or_aux_leaf,
            )
            adam_updates, mu_stored, nu_stored = _unzip_leaf_tuple_tree(
                mapped, 3, like=updates, is_leaf=_is_state_or_aux_leaf
            )
            adam_updates = _apply_decay(adam_updates, state.count, params)
            return adam_updates, ScaleByAdamState(
                count=count_inc,
                mu=mu_stored,
                nu=nu_stored,
                magma_s=state.magma_s,
                key=next_state_key,
            )

        # Plain float path (supports use_magma=True and optional float leaf_storage)
        assert canonical_mu_dtype is not None and canonical_nu_dtype is not None
        raw_gradients = updates
        mu_leaves_plain = jax.tree.leaves(state.mu, is_leaf=_is_aux_leaf)
        nu_leaves_plain = jax.tree.leaves(state.nu, is_leaf=_is_aux_leaf)
        any_bf16 = (
            canonical_mu_dtype == jnp.bfloat16
            if resolved_leaf_storage is None
            else any(
                (not _is_aux_leaf(leaf))
                and hasattr(leaf, "dtype")
                and leaf.dtype == jnp.bfloat16
                for leaf in (*mu_leaves_plain, *nu_leaves_plain)
            )
        )

        if use_magma:
            next_state_key, sr_key, magma_key = jax.random.split(
                cast(jax.Array, state.key), 3
            )
        elif any_bf16:
            next_state_key, sr_key = jax.random.split(cast(jax.Array, state.key), 2)
            magma_key = None
        else:
            next_state_key = state.key
            sr_key = None
            magma_key = None

        mu_f32 = _tree_update_moment_f32(updates, state.mu, b1)
        nu_f32 = _tree_update_moment_sq_f32(updates, state.nu, b2)

        if nesterov:
            mu_bc = _safe_bias_correction(mu_f32, cast(jax.Array, mu_bc_factor_next))
            updates_f32 = _cast_state_tree(updates, jnp.float32)
            g_bc = _safe_bias_correction(updates_f32, mu_bc_factor)
            mu_hat = jax.tree.map(
                lambda m, g: (
                    m
                    if _is_aux_leaf(m)
                    else (b1 * m + (1.0 - b1) * g if m is not None else None)
                ),
                mu_bc,
                g_bc,
                is_leaf=_is_aux_leaf,
            )
        else:
            mu_hat = _safe_bias_correction(mu_f32, mu_bc_factor)

        nu_hat = _safe_bias_correction(nu_f32, nu_bc_factor)

        adam_updates = jax.tree.map(
            lambda m, v: (
                m
                if _is_aux_leaf(m)
                else (None if m is None else m / (jnp.sqrt(v + eps_root) + eps))
            ),
            mu_hat,
            nu_hat,
            is_leaf=_is_aux_leaf,
        )

        adam_updates = _apply_decay(adam_updates, state.count, params)

        if use_magma:
            final_updates, new_magma_s = apply_magma_internal(
                raw_gradients=raw_gradients,
                first_moments=mu_f32,
                base_updates=adam_updates,
                magma_s_prev=state.magma_s,
                key=magma_key,
                p=magma_p,
                tau=magma_tau,
                axis_name=axis_name,
            )
        else:
            final_updates = adam_updates
            new_magma_s = state.magma_s

        if resolved_leaf_storage is None:
            if canonical_mu_dtype == jnp.bfloat16:
                k1, k2 = jax.random.split(cast(jax.Array, sr_key))
                mu_stored = _tree_stochastic_cast(mu_f32, jnp.bfloat16, k1)
                nu_stored = _tree_stochastic_cast(nu_f32, jnp.bfloat16, k2)
            else:
                mu_stored = _cast_state_tree(mu_f32, canonical_mu_dtype)
                nu_stored = _cast_state_tree(nu_f32, canonical_nu_dtype)
        else:
            k1, k2 = (
                jax.random.split(cast(jax.Array, sr_key)) if any_bf16 else (None, None)
            )
            mu_treedef = jax.tree.structure(state.mu, is_leaf=_is_aux_leaf)
            mu_ks = (
                list(jax.random.split(cast(jax.Array, k1), len(mu_leaves_plain)))
                if any_bf16 and mu_leaves_plain
                else [None] * len(mu_leaves_plain)
            )
            nu_ks = (
                list(jax.random.split(cast(jax.Array, k2), len(nu_leaves_plain)))
                if any_bf16 and nu_leaves_plain
                else [None] * len(nu_leaves_plain)
            )
            mu_stored = jax.tree.map(
                lambda val, tmpl, k: (
                    tmpl
                    if _is_aux_leaf(tmpl)
                    else _store_float_leaf(
                        val,
                        tmpl.dtype,
                        key=k,
                        stochastic=(tmpl.dtype == jnp.bfloat16),
                        preserve_complex=True,
                        reference=tmpl,
                    )
                ),
                mu_f32,
                state.mu,
                jax.tree.unflatten(mu_treedef, mu_ks),
                is_leaf=_is_aux_leaf,
            )
            nu_stored = jax.tree.map(
                lambda val, tmpl, k: (
                    tmpl
                    if _is_aux_leaf(tmpl)
                    else _store_float_leaf(
                        val,
                        tmpl.dtype,
                        key=k,
                        stochastic=(tmpl.dtype == jnp.bfloat16),
                        preserve_complex=False,
                        reference=tmpl,
                    )
                ),
                nu_f32,
                state.nu,
                jax.tree.unflatten(mu_treedef, nu_ks),
                is_leaf=_is_aux_leaf,
            )

        return final_updates, ScaleByAdamState(
            count=count_inc,
            mu=mu_stored,
            nu=nu_stored,
            magma_s=new_magma_s,
            key=next_state_key,
        )

    return optax.GradientTransformation(init_fn, update_fn)


def adamw(
    learning_rate: optax.ScalarOrSchedule,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = None,
    weight_decay: optax.ScalarOrSchedule = 1e-4,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    *,
    nesterov: bool = False,
    caution: bool = False,
    partition_axis_names: AxisName | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformationExtraArgs:
    r"""Adam with weight decay regularization.

    AdamW uses weight decay to regularize learning towards small weights, as
    this leads to better generalization. In SGD you can also use L2 regularization
    to implement this as an additive loss term, however L2 regularization
    does not behave as intended for adaptive gradient algorithms such as Adam,
    see [Loshchilov et al, 2019].

    Let :math:`\alpha_t` represent the learning rate and :math:`\beta_1, \beta_2`,
    :math:`\varepsilon`, :math:`\bar{\varepsilon}` represent the arguments
    ``b1``, ``b2``, ``eps`` and ``eps_root`` respectively. The learning rate is
    indexed by :math:`t` since the learning rate may also be provided by a
    schedule function. Let :math:`\lambda` be the weight decay and
    :math:`\theta_t` the parameter vector at time :math:`t`.

    The ``init`` function of this optimizer initializes an internal state
    :math:`S_0 := (m_0, v_0) = (0, 0)`, representing initial estimates for the
    first and second moments. In practice these values are stored as pytrees
    containing all zeros, with the same shape as the model updates.
    At step :math:`t`, the ``update`` function of this optimizer takes as
    arguments the incoming gradients :math:`g_t`, the optimizer state :math:`S_t`
    and the parameters :math:`\theta_t` and computes updates :math:`u_t` and
    new state :math:`S_{t+1}`. Thus, for :math:`t > 0`, we have,

    .. math::

      \begin{align*}
        m_t &\leftarrow \beta_1 \cdot m_{t-1} + (1-\beta_1) \cdot g_t \\
        v_t &\leftarrow \beta_2 \cdot v_{t-1} + (1-\beta_2) \cdot {g_t}^2 \\
        \hat{m}_t &\leftarrow m_t / {(1-\beta_1^t)} \\
        \hat{v}_t &\leftarrow v_t / {(1-\beta_2^t)} \\
        u_t &\leftarrow -\alpha_t \cdot \left( \hat{m}_t / \left({\sqrt{\hat{v}_t
        + \bar{\varepsilon}} + \varepsilon} \right) + \lambda \theta_{t} \right)\\
        S_t &\leftarrow (m_t, v_t).
      \end{align*}

    This implementation can incorporate a momentum a la Nesterov introduced by
    [Dozat 2016]. The resulting optimizer is then often referred as NAdamW.
    With the keyword argument `nesterov=True`, the optimizer uses Nesterov
    momentum, replacing the above :math:`\hat{m}_t` with

    .. math::
        \hat{m}_t \leftarrow
          \beta_1 m_t / {(1-\beta_1^{t+1})} + (1 - \beta_1) g_t / {(1-\beta_1^t)}.

    Args:
        learning_rate: A global scaling factor, either fixed or evolving along
            iterations with a scheduler, see :func:`optax.scale_by_learning_rate`.
        b1: Exponential decay rate to track the first moment of past gradients.
        b2: Exponential decay rate to track the second moment of past gradients.
        eps: A small constant applied to denominator outside of the square root
            (as in the Adam paper) to avoid dividing by zero when rescaling.
        eps_root: A small constant applied to denominator inside the square root (as
            in RMSProp), to avoid dividing by zero when rescaling. This is needed for
            instance when computing (meta-)gradients through Adam.
        mu_dtype: Storage dtype of both moments. `None` stores float32 whatever
            the dtype of `params`. The moments are computed in float32 and, for
            `jnp.bfloat16`, rounded stochastically when stored. A complex
            `mu_dtype` applies to the first moment; the second stays float32.
        weight_decay: Strength of the weight decay regularization. Note that this
            weight decay is multiplied with the learning rate. This is consistent
            with other frameworks such as PyTorch, but different from
            (Loshchilov et al, 2019) where the weight decay is only multiplied with
            the "schedule multiplier", but not the base learning rate.
        weight_decay_mask: A tree with same structure as (or a prefix of) the params PyTree,
            or a Callable that returns such a pytree given the params/updates.
            The leaves should be booleans, `True` for leaves/subtrees you want to
            apply the weight decay to, and `False` for those you want to skip. Note
            that the Adam gradient transformations are applied to all parameters.
        nesterov: Whether to use Nesterov momentum. The solver with
            nesterov=True is equivalent to the :func:`optax.nadamw` optimizer. This
            modification is described in [Dozat 2016].
        caution: If True, wraps :func:`scale_by_adam` in
            :func:`cautious_preconditioner` prior to decoupled weight decay
            (C-AdamW, Liang et al., 2024). Cannot be combined with
            ``use_magma=True`` or complex parameters / ``mu_dtype``.
        partition_axis_names: Named sharding axis or axes over which each
            parameter tensor is partitioned inside a manual map (such as
            ``shard_map``) when ``caution=True``. Rejected when ``caution=False``.
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
            The conditional expected multiplier on the proposed update is magma_p
            times the current alignment score.
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        axis_name: Named axis that shards the parameters under `vmap` or
            `shard_map`. Read only when `use_magma=True`: Magma reduces its
            alignment statistics over the axis and draws one mask for all shards.
        key: Initial PRNG seed for Magma's Bernoulli sampling.

    Returns:
        The corresponding :class:`optax.GradientTransformationExtraArgs`.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from auxinax import adamw, apply_updates
        >>> def f(x): return jnp.sum(x ** 2)  # simple quadratic function
        >>> solver = adamw(learning_rate=0.003)
        >>> params = jnp.array([1., 2., 3.])
        >>> print('Objective function: ', f(params))
        Objective function:  14.0
        >>> opt_state = solver.init(params)
        >>> for _ in range(5):
        ...  grad = jax.grad(f)(params)
        ...  updates, opt_state = solver.update(grad, opt_state, params)
        ...  params = apply_updates(params, updates, stochastic=False)
        ...  print('Objective function: {:.2E}'.format(f(params)))
        Objective function: 1.40E+01
        Objective function: 1.39E+01
        Objective function: 1.39E+01
        Objective function: 1.39E+01
        Objective function: 1.38E+01

    References:
        Loshchilov et al, `Decoupled Weight Decay
        Regularization <https://arxiv.org/abs/1711.05101>`_, 2019

        Dozat, `Incorporating Nesterov Momentum into Adam
        <https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ>`_, 2016

        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.

        Liang, K., Chen, L., Liu, B., & Liu, Q. (2024).
        Cautious Optimizers: Improving Training with One Line of Code.
        arXiv preprint arXiv:2411.16085.

    .. seealso::
        The related functions :func:`optax.adam` and :func:`optax.nadamw`.
    """
    resolved_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=True,
        allow_split_codec=True,
        caller="adamw",
    )
    if type(caution) is not bool:
        raise TypeError(f"caution must be a bool, got {type(caution).__name__}.")
    if not caution and partition_axis_names is not None:
        raise ValueError("partition_axis_names is only supported when caution=True.")
    if caution:
        if use_magma:
            raise ValueError("caution=True cannot be combined with use_magma=True.")
        if axis_name is not None:
            raise ValueError(
                "axis_name is only used when use_magma=True; pass "
                "partition_axis_names for sharded cautious AdamW."
            )
        if isinstance(resolved_storage, StateCodec):
            if _has_complex_fallback(resolved_storage):
                raise ValueError("caution=True does not support complex mu_dtype.")
        elif resolved_storage is not None and jnp.issubdtype(
            resolved_storage, jnp.complexfloating
        ):
            raise ValueError("caution=True does not support complex mu_dtype.")

    direction_transform: optax.GradientTransformation = scale_by_adam(
        b1=b1,
        b2=b2,
        eps=eps,
        eps_root=eps_root,
        mu_dtype=mu_dtype,
        weight_decay=weight_decay if use_magma else 0.0,
        weight_decay_mask=weight_decay_mask if use_magma else None,
        nesterov=nesterov,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        axis_name=axis_name,
        key=key,
    )
    if caution:
        direction_transform = cautious_preconditioner(
            direction_transform,
            partition_axis_names=partition_axis_names,
        )

    components: list[optax.GradientTransformation] = [direction_transform]

    if _has_nonzero_or_scheduled(weight_decay) and not use_magma:
        components.append(optax.add_decayed_weights(weight_decay, weight_decay_mask))

    components.append(optax.scale_by_learning_rate(learning_rate))
    return optax.chain(*components)
