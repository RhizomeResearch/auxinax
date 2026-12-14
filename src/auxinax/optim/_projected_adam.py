"""Adam arithmetic shared by methods derived from the Hugging Face AdamW."""

import math
from numbers import Real

import jax.numpy as jnp


def moments(grad, mu, nu, b1, b2, *, codec=None):
    grad = grad.astype(jnp.float32)
    mu_f32 = (
        codec.decode_leaf(mu, role="mu")
        if codec is not None
        else mu.astype(jnp.float32)
    )
    nu_f32 = (
        codec.decode_leaf(nu, role="nu")
        if codec is not None
        else nu.astype(jnp.float32)
    )
    return (
        b1 * mu_f32 + (1 - b1) * grad,
        b2 * nu_f32 + (1 - b2) * jnp.square(grad),
    )


def bias_correction(beta, step):
    # Compute static logarithms before lowering to FP32, especially for beta near 1.
    log_beta = (
        (math.log(beta) if beta > 0 else -math.inf)
        if isinstance(beta, Real)
        else jnp.log(beta)
    )
    return -jnp.expm1(step * jnp.asarray(log_beta, jnp.float32))


def corrected_step_size(lr, step, b1, b2):
    return lr * jnp.sqrt(bias_correction(b2, step)) / bias_correction(b1, step)


def decay_after_step(delta, param, lr, weight_decay):
    if param is None:
        return delta
    return delta - lr * weight_decay * (param.astype(jnp.float32) + delta)
