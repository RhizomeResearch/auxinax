"""Adafactor with FP32 statistics placed on the parameter mesh."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax

from auxinax.utils import _add_decayed_weights, _require_trainable_tree

from ._tensor_factors import factor_sharding, validate_dimension


def _relative_step_size(count, peak_lr=0.01):
    """The paper's flat/inverse-square-root schedule, with group LR scaling."""
    t = jnp.asarray(count, dtype=jnp.float32) + 1
    return peak_lr * jnp.minimum(1.0, 100.0 * jax.lax.rsqrt(t))


def adafactor(
    learning_rate: optax.ScalarOrSchedule | None = None,
    *,
    factored: bool = True,
    min_dim_size_to_factor: int = 128,
    decay_rate: float = 0.8,
    clipping_threshold: float | None = 1.0,
    multiply_by_parameter_scale: bool = True,
    parameter_scale_floor: float = 1e-3,
    momentum: float | None = None,
    weight_decay: float = 0.0,
    eps: float = 1e-30,
) -> optax.GradientTransformation:
    """Optax Adafactor with FP32 computation for BF16 and FP16 training.

    By default the relative step size is min(0.01, 1/sqrt(t)) for t starting
    at one. A scalar or schedule overrides it. The weight decay coefficient is the fraction
    of the parameter subtracted each step, independent of the learning rate.
    Set factored=False for dense statistics.
    """
    validate_dimension("min_dim_size_to_factor", min_dim_size_to_factor)
    if (
        not math.isfinite(decay_rate)
        or decay_rate <= 0
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("decay_rate and eps must be finite and positive.")
    if clipping_threshold is not None and not (0 < clipping_threshold < math.inf):
        raise ValueError("clipping_threshold must be positive or None.")
    if momentum is not None and not 0 <= momentum < 1:
        raise ValueError("momentum must be in [0, 1).")
    if not 0 < parameter_scale_floor < math.inf:
        raise ValueError("parameter_scale_floor must be finite and positive.")
    core = optax.scale_by_factored_rms(
        factored=factored,
        decay_rate=decay_rate,
        min_dim_size_to_factor=min_dim_size_to_factor,
        epsilon=eps,
    )

    def init(params):
        _require_trainable_tree(params, caller="adafactor")
        leaves, tree = jax.tree.flatten(params)
        rows, cols, dense = [], [], []
        for p in leaves:
            if jnp.issubdtype(p.dtype, jnp.complexfloating):
                raise ValueError("Adafactor requires real parameters.")
            axes = np.argsort(p.shape)
            empty = jnp.zeros((1,), jnp.float32, device=factor_sharding(p))
            if factored and p.ndim >= 2 and p.shape[axes[-2]] >= min_dim_size_to_factor:
                for dest, removed in ((rows, axes[-1]), (cols, axes[-2])):
                    keep = tuple(i for i in range(p.ndim) if i != removed)
                    dest.append(
                        jnp.zeros(
                            tuple(p.shape[i] for i in keep),
                            jnp.float32,
                            device=factor_sharding(p, *keep),
                        )
                    )
                dense.append(empty)
            else:
                rows.append(empty)
                cols.append(empty)
                dense.append(jnp.zeros_like(p, dtype=jnp.float32))
        return optax.FactoredState(
            jnp.zeros((), jnp.int32),
            tree.unflatten(rows),
            tree.unflatten(cols),
            tree.unflatten(dense),
        )

    def update(updates, state, params=None):
        grads = jax.tree.map(lambda x: x.astype(jnp.float32), updates)
        # Factored RMS reads only shape and dtype from its parameter argument.
        return core.update(grads, state, grads)

    transforms = [optax.GradientTransformation(init, update)]
    if clipping_threshold is not None:
        transforms.append(optax.clip_by_block_rms(clipping_threshold))
    rate = _relative_step_size if learning_rate is None else learning_rate
    transforms.append(optax.scale_by_learning_rate(rate, flip_sign=False))
    if multiply_by_parameter_scale:
        scale = optax.scale_by_param_block_rms(min_scale=parameter_scale_floor)

        def scale_update(updates, state, params=None):
            if params is None:
                raise ValueError("Parameter-scaled Adafactor requires params.")
            return scale.update(
                updates, state, jax.tree.map(lambda x: x.astype(jnp.float32), params)
            )

        transforms.append(optax.GradientTransformation(scale.init, scale_update))
    if momentum is not None:
        transforms.append(
            optax.ema(momentum, debias=False, accumulator_dtype=jnp.float32)
        )
    if weight_decay:
        transforms.append(_add_decayed_weights(weight_decay))
    transforms.append(optax.scale(-1.0))
    return optax.chain(*transforms)
