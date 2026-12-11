"""Optimizers for paired low-rank adapter factors in structural fine-tuning plans."""

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._projected_adam import (
    bias_correction,
    corrected_step_size,
    decay_after_step,
    moments,
)
from auxinax.optim._tensor_factors import auto_partition_matrix_update, outer_sharding
from auxinax.utils import _safe_increment


@dataclass(frozen=True)
class AdapterPair:
    """Logical IDs of A (rank × input) and B (output × rank), and forward scale."""

    a: str
    b: str
    scale: float

    def __post_init__(self):
        if not self.a or not self.b or self.a == self.b:
            raise ValueError("An adapter needs distinct A and B logical IDs.")
        if not math.isfinite(self.scale) or self.scale == 0:
            raise ValueError("Adapter scale must be finite and nonzero.")


@dataclass(frozen=True)
class LoRAFAConfig:
    pairs: tuple[AdapterPair, ...]
    gradient_input: Literal["raw", "corrected"] = "raw"
    ridge: float = 1e-8

    def __post_init__(self):
        if not self.pairs:
            raise ValueError("LoRA-FA requires at least one pair.")
        if (
            self.gradient_input not in ("raw", "corrected")
            or not math.isfinite(self.ridge)
            or self.ridge < 0
        ):
            raise ValueError("Invalid LoRA-FA gradient input or ridge.")


@dataclass(frozen=True)
class LoRAProConfig:
    pairs: tuple[AdapterPair, ...]
    ridge: float = 1e-8

    def __post_init__(self):
        if not self.pairs:
            raise ValueError("LoRA-Pro requires at least one pair.")
        if not math.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("LoRA-Pro ridge must be nonnegative.")


class AdapterState(NamedTuple):
    count: jax.Array
    mu: tuple
    nu: tuple
    corrections: tuple


def _inverse_gram(eigh, ridge):
    eigenvalues, basis = eigh
    # Match the default float32 pseudoinverse threshold for a square Gram matrix.
    values = eigenvalues + ridge
    cutoff = 10 * values.size * jnp.finfo(values.dtype).eps * jnp.max(jnp.abs(values))
    keep = jnp.abs(values) > cutoff
    inverse = jnp.where(keep, 1.0 / jnp.where(keep, values, 1.0), 0.0)
    return (basis * inverse) @ basis.T


def _sylvester(left_eigh, right_eigh, rhs):
    # The same small eigensystems also define the two Gram pseudoinverses.
    l, u = left_eigh
    r, v = right_eigh
    denom = jnp.maximum(l[:, None], 0) + jnp.maximum(r[None, :], 0)
    active = denom > jnp.finfo(rhs.dtype).eps * denom.max()
    transformed = u.T @ rhs @ v
    solution = jnp.where(active, transformed / jnp.where(active, denom, 1.0), 0.0)
    return u @ solution @ v.T


def _pro_direction(a, b, ga, gb, scale, ridge, mu, nu, count, optimizer):
    aat = jnp.linalg.eigh(a @ a.T)
    btb = jnp.linalg.eigh(b.T @ b)
    ai = _inverse_gram(aat, ridge)
    bi = _inverse_gram(btb, ridge)
    inv = 1.0 / scale**2
    # A fresh optimizer can start from trained factors. Only a zero B admits
    # the reference implementation's zero-initialization shortcut.
    zero_b = btb[0][-1] == 0

    def adjust(da, db):
        projected_b = db - b @ (bi @ (b.T @ db))
        return jnp.where(zero_b, da, inv * (bi @ da)), inv * (
            jnp.where(zero_b, db, projected_b) @ ai
        )

    da, db = adjust(ga, gb)
    # A single rank-2r product avoids two concurrent output-by-input temporaries.
    equiv = scale * (
        jnp.concatenate((b, db), axis=1) @ jnp.concatenate((da, a), axis=0)
    )
    mu, nu = moments(equiv, mu, nu, optimizer.b1, optimizer.b2)
    normalized = (mu / bias_correction(optimizer.b1, count)) / (
        jnp.sqrt(nu / bias_correction(optimizer.b2, count)) + optimizer.eps
    )
    ga = scale * (b.T @ normalized)
    gb = scale * (normalized @ a.T)
    da, db = adjust(ga, gb)
    x = jnp.where(zero_b, 0.0, _sylvester(btb, aat, -inv * bi @ ga @ a.T))
    return da + x @ a, db - b @ x, mu, nu


def adapter_transform(plan, config, optimizer, groups, schedule):
    """Resolve static bindings once. Per-step state carries only numeric arrays."""
    none_leaf = lambda x: x is None
    train, tree = jax.tree.flatten(plan.trainable, is_leaf=none_leaf)
    frozen = tree.flatten_up_to(plan.frozen)
    identities = tree.flatten_up_to(plan.identities)
    labels = tree.flatten_up_to(plan.labels)
    by_id = {}
    for i, ident in enumerate(identities):
        if ident is not None:
            if ident.logical_id in by_id:
                raise ValueError(f"Ambiguous adapter logical ID {ident.logical_id!r}.")
            by_id[ident.logical_id] = i
    fa = isinstance(config, LoRAFAConfig)
    pairs = []
    used = set()
    for pair in config.pairs:
        if pair.a not in by_id or pair.b not in by_id:
            raise ValueError(f"Unknown adapter factor in {pair!r}.")
        ia, ib = by_id[pair.a], by_id[pair.b]
        a = frozen[ia] if fa else train[ia]
        b = train[ib]
        if (
            a is None
            or b is None
            or a.ndim != 2
            or b.ndim != 2
            or not a.size
            or not b.size
            or a.shape[0] != b.shape[1]
        ):
            raise ValueError(
                f"Adapter binding {pair!r} has incompatible trainability or dimensions."
            )
        if ia in used or ib in used:
            raise ValueError("An adapter factor cannot belong to multiple pairs.")
        used.update((ia, ib))
        pairs.append((ia, ib, pair.scale))
    # Raw LoRA-FA needs its frozen A at initialization. Capturing the whole
    # frozen tree would keep every backbone parameter alive with the optimizer.
    frozen_a = (
        tuple(frozen[ia] for ia, _, _ in pairs)
        if fa and config.gradient_input == "raw"
        else ()
    )
    group_map = {g.source_label: g for g in groups}
    for ia, ib, _ in pairs:
        if labels[ib] is not None and group_map[labels[ib]].optimizer == "adamw":
            raise ValueError(
                f"Paired adapter factor in group {labels[ib]!r} cannot use optimizer='adamw'."
            )
        if not fa:
            if labels[ia] is not None and group_map[labels[ia]].optimizer == "adamw":
                raise ValueError(
                    f"Paired adapter factor in group {labels[ia]!r} cannot use optimizer='adamw'."
                )
            if (
                labels[ia] is not None
                and labels[ib] is not None
                and group_map[labels[ia]].freeze_after_steps
                != group_map[labels[ib]].freeze_after_steps
            ):
                raise ValueError(
                    "LoRA-Pro adapter factors in a pair must share the same "
                    "freeze_after_steps horizon."
                )

    @jax.default_matmul_precision("highest")
    def init(params):
        values = tree.flatten_up_to(params)
        buffers = [
            None
            if p is None or (not fa and i in used)
            else jnp.zeros_like(p, dtype=jnp.float32)
            for i, p in enumerate(values)
        ]
        corrections = []
        for frozen_factor in frozen_a:
            a = frozen_factor.astype(jnp.float32)
            # The small rank-by-rank correction is shared by all factor shards.
            replicated = (
                jax.sharding.PartitionSpec()
                if jax.sharding.get_abstract_mesh().explicit_axes
                else None
            )
            gram = jnp.matmul(a, a.T, out_sharding=replicated)
            corrections.append(_inverse_gram(jnp.linalg.eigh(gram), config.ridge))
        if not fa:
            for ia, ib, _ in pairs:
                buffers[ib] = jnp.zeros(
                    (values[ib].shape[0], values[ia].shape[1]),
                    jnp.float32,
                    device=outer_sharding(values[ib], 0, values[ia], 1),
                )
        return AdapterState(
            jnp.zeros((), jnp.int32),
            tuple(buffers),
            jax.tree.map(jnp.zeros_like, tuple(buffers)),
            tuple(corrections),
        )

    @auto_partition_matrix_update
    @jax.default_matmul_precision("highest")
    def update(updates, state, params=None):
        grads = updates
        if params is None:
            raise ValueError("Adapter optimizers require current params.")
        p = tree.flatten_up_to(params)
        tree_grads = tree.flatten_up_to(grads)
        g = [None if v is None else v.astype(jnp.float32) for v in tree_grads]
        mu, nu = list(state.mu), list(state.nu)
        count = _safe_increment(state.count)
        deltas = [None] * len(p)
        for k, (ia, ib, scale) in enumerate(pairs):
            if fa:
                if config.gradient_input == "raw":
                    g[ib] = (g[ib] @ state.corrections[k]) / scale**2
            else:
                g[ia], g[ib], mu[ib], nu[ib] = _pro_direction(
                    p[ia].astype(jnp.float32),
                    p[ib].astype(jnp.float32),
                    g[ia],
                    g[ib],
                    scale,
                    config.ridge,
                    mu[ib],
                    nu[ib],
                    count,
                    optimizer,
                )
        lr_scale = schedule(state.count)
        for i, grad in enumerate(g):
            if grad is None:
                continue
            group = group_map[labels[i]]
            lr = lr_scale * group.effective_lr
            if not fa and i in used:
                delta = -lr * grad
            else:
                mu[i], nu[i] = moments(grad, mu[i], nu[i], optimizer.b1, optimizer.b2)
                step = corrected_step_size(lr, count, optimizer.b1, optimizer.b2)
                delta = -step * mu[i] / (jnp.sqrt(nu[i]) + optimizer.eps)
            deltas[i] = decay_after_step(
                delta, p[i], lr, group.weight_decay_value
            ).astype(jnp.result_type(tree_grads[i], jnp.float32))
        return tree.unflatten(deltas), AdapterState(
            count, tuple(mu), tuple(nu), state.corrections
        )

    return optax.GradientTransformation(init, update)
