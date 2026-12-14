"""Internal leaf-level float storage and half-shifted ULP bf16+int8 split primitives."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.core
import jax.numpy as jnp
from jax.sharding import NamedSharding


def _with_sharding(value: jax.Array, reference: Any | None) -> jax.Array:
    if reference is None:
        return value
    sharding = getattr(reference, "sharding", None)
    if sharding is None or not hasattr(value, "shape"):
        return value
    if getattr(value, "sharding", None) == sharding:
        return value
    return jax.lax.with_sharding_constraint(value, sharding)


def _needs_bf16_stochastic_key(
    target_dtype: Any,
    *,
    stochastic: bool = True,
) -> bool:
    """Return True when storing into ``target_dtype`` requires a BF16 rounding key."""
    return bool(stochastic and jnp.dtype(target_dtype) == jnp.dtype(jnp.bfloat16))


_THREEFRY2X32_ROTS: tuple[int, ...] = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY2X32_PARITY = 0x1BD11BDA


def _rotl32(x: jax.Array, bits: int) -> jax.Array:
    return (x << jnp.uint32(bits)) | (x >> jnp.uint32(32 - bits))


def _explicit_iota_sharding(like: Any, shape: tuple[int, ...]) -> Any:
    """Return ``like``'s explicit sharding when active and shape-matched."""
    if like is None or not jax.sharding.get_abstract_mesh().explicit_axes:
        return None
    if tuple(getattr(like, "shape", ())) != shape:
        return None
    sharding = (
        jax.typeof(like).sharding
        if isinstance(like, (jax.Array, jax.core.Tracer))
        else getattr(like, "sharding", None)
    )
    if (
        isinstance(sharding, NamedSharding)
        and getattr(sharding, "spec", None) is not None
        and len(sharding.spec) <= len(shape)
    ):
        return sharding
    return None


def _elementwise_threefry_u32_impl(
    key: jax.Array,
    shape: tuple[int, ...],
    out_sharding: Any = None,
) -> jax.Array:
    """Elementwise 20-round Threefry-2x32 ``uint32`` generator avoiding XLA CSE fusion.

    JAX's ``jax.random.bits`` / ``uniform`` / ``bernoulli`` split counters in
    half via ``iota_2x32_shape`` and ``concatenate``. Across many equal-shaped
    leaves, XLA GPU CSEs that counter array and horizontally fuses the rounding
    epilogues across leaves, pinning O(L) FP32 temporaries live in HBM.
    Computing per-element Threefry-2x32 directly from leaf-keyed
    ``broadcasted_iota`` keeps every stochastic rounding step fused inside its
    own leaf kernel at O(max_leaf) transient HBM while remaining bit-exact
    across 1-device and multi-device Auto/Explicit meshes (and natively sharded
    at source under ``AxisType.Explicit`` via ``out_sharding``).
    """
    if len(shape) == 0:
        return jax.random.bits(key, (), dtype=jnp.uint32)
    if 0 in shape:
        return jnp.zeros(shape, dtype=jnp.uint32, out_sharding=out_sharding)

    k = jax.random.bits(key, (2,), dtype=jnp.uint32)
    k0, k1 = k[0], k[1]

    # Partition axes into two balanced uint32 lanes; adding k0/k1 on the first
    # axis prevents XLA CSE of coordinate arithmetic across equal-shaped leaves.
    left_axes: list[int] = []
    right_axes: list[int] = []
    left_prod = 1
    right_prod = 1
    for ax_i, dim in enumerate(shape):
        if left_prod <= right_prod:
            left_axes.append(ax_i)
            left_prod *= dim
        else:
            right_axes.append(ax_i)
            right_prod *= dim

    x0 = (
        jax.lax.broadcasted_iota(
            jnp.uint32, shape, left_axes[0], out_sharding=out_sharding
        )
        + k0
    )
    for ax_i in left_axes[1:]:
        x0 = x0 * jnp.uint32(shape[ax_i] & 0xFFFFFFFF) + jax.lax.broadcasted_iota(
            jnp.uint32, shape, ax_i, out_sharding=out_sharding
        )
    if right_axes:
        x1 = (
            jax.lax.broadcasted_iota(
                jnp.uint32, shape, right_axes[0], out_sharding=out_sharding
            )
            + k1
        )
        for ax_i in right_axes[1:]:
            x1 = x1 * jnp.uint32(shape[ax_i] & 0xFFFFFFFF) + jax.lax.broadcasted_iota(
                jnp.uint32, shape, ax_i, out_sharding=out_sharding
            )
    else:
        x1 = k1

    k2 = k0 ^ k1 ^ jnp.uint32(_THREEFRY2X32_PARITY)
    ks = (k0, k1, k2)
    for round_idx in range(20):
        x0 = x0 + x1
        x1 = _rotl32(x1, _THREEFRY2X32_ROTS[round_idx & 7]) ^ x0
        if (round_idx + 1) % 4 == 0:
            inj = (round_idx + 1) // 4
            x0 = x0 + ks[inj % 3]
            x1 = x1 + ks[(inj + 1) % 3] + jnp.uint32(inj)
    return x0


_elementwise_threefry_u32_jit = jax.jit(
    _elementwise_threefry_u32_impl, static_argnums=(1, 2)
)


def _elementwise_threefry_u32(
    key: jax.Array,
    shape: tuple[int, ...],
    *,
    like: Any = None,
) -> jax.Array:
    """Dispatch inline during tracing and via a cached JIT kernel in eager mode."""
    out_sharding = _explicit_iota_sharding(like, shape)
    if not isinstance(like, jax.core.Tracer) and not isinstance(key, jax.core.Tracer):
        return _elementwise_threefry_u32_jit(key, shape, out_sharding)
    return _elementwise_threefry_u32_impl(key, shape, out_sharding)


def _elementwise_uniform_f32(
    key: jax.Array,
    shape: tuple[int, ...],
    *,
    like: Any = None,
) -> jax.Array:
    """Return elementwise ``float32`` samples in ``[0, 1)`` using Threefry-2x32."""
    bits = _elementwise_threefry_u32(key, shape, like=like)
    u = (bits >> jnp.uint32(9)) | jnp.uint32(0x3F800000)
    return jax.lax.bitcast_convert_type(u, jnp.float32) - jnp.float32(1.0)


def _stochastic_round_bf16(x: jax.Array, key: jax.Array) -> jax.Array:
    """Stochastic rounding from FP32 -> BF16 via uint32 bit manipulation.

    A finite value rounds away from zero with probability equal to its distance
    from the truncated BF16 value, in units of the BF16 spacing. Exactly
    representable values, signed zeros, and infinities are unchanged. Finite
    values above the largest finite BF16 value treat infinity as the next
    representable value, so they may round to infinity.

    Infinities receive no noise, so the mask (& 0xFFFF0000) keeps their
    encoding. A NaN whose payload lies only in the discarded low bits would
    truncate to infinity; setting the quiet bit keeps every NaN a NaN.

    Uses elementwise ``uint32`` Threefry-2x32 so the rounding stays integer-typed
    and fuses per leaf without cross-leaf GPU horizontal-fusion HBM spikes.
    """
    if x.dtype == jnp.bfloat16:
        return x

    x_f32 = x.astype(jnp.float32)
    noise = _elementwise_threefry_u32(key, x_f32.shape, like=x_f32) & jnp.uint32(0xFFFF)
    x_u32 = jax.lax.bitcast_convert_type(x_f32, jnp.uint32)
    abs_u32 = x_u32 & jnp.uint32(0x7FFFFFFF)
    is_special = abs_u32 >= jnp.uint32(0x7F800000)
    noise = jnp.where(is_special, jnp.uint32(0), noise)
    x_u32 = jnp.where(
        abs_u32 > jnp.uint32(0x7F800000), x_u32 | jnp.uint32(0x00400000), x_u32
    )
    rounded = (x_u32 + noise) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(rounded, jnp.float32).astype(jnp.bfloat16)


def _store_float_leaf(
    x_f32: jax.Array,
    target_dtype: Any,
    *,
    key: jax.Array | None = None,
    stochastic: bool = False,
    preserve_complex: bool = True,
    reference: Any | None = None,
) -> jax.Array:
    """Store one floating or complex leaf into ``target_dtype``.

    Complex leaves promote to ``complex64`` when ``preserve_complex=True`` and
    ``target_dtype`` is real. For ``bfloat16`` targets, ``stochastic=True``
    applies integer-ALU stochastic rounding and requires ``key is not None``.
    """
    canonical = jnp.dtype(target_dtype)
    if (
        preserve_complex
        and jnp.issubdtype(x_f32.dtype, jnp.complexfloating)
        and not jnp.issubdtype(canonical, jnp.complexfloating)
    ):
        stored = x_f32.astype(jnp.complex64)
    elif canonical == jnp.dtype(jnp.bfloat16):
        if stochastic:
            if key is None:
                raise ValueError(
                    "_store_float_leaf requires a PRNG key when stochastic=True "
                    "for bfloat16 storage."
                )
            stored = _stochastic_round_bf16(x_f32, key)
        else:
            stored = x_f32.astype(jnp.bfloat16)
    else:
        stored = x_f32.astype(canonical)
    return _with_sharding(stored, reference)


def _widen_bf16_exact(bf16_hi: jax.Array) -> jax.Array:
    """Widen BF16 to FP32 via uint16 -> uint32 << 16 bitcast.

    Bit-shifting prevents XLA from eliding ``f32 -> bf16 -> f32`` when
    computing the residual ``x_f32 - widen(bf16(x_f32))``.
    """
    hi_u16 = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16)
    hi_u32 = hi_u16.astype(jnp.uint32) << jnp.uint32(16)
    return jax.lax.bitcast_convert_type(hi_u32, jnp.float32)


def _half_shifted_log_ulp(bf16_hi: jax.Array) -> jax.Array:
    """Return half-shifted log2-ULP ``ls`` in ``[-134, 119]`` for BF16 values."""
    hi_u16 = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16)
    exp = (hi_u16.astype(jnp.int32) >> jnp.int32(7)) & jnp.int32(0xFF)
    # Clamp exponent 255 (Inf/NaN) so power-of-two scaling stays finite on masked lanes.
    exp_safe = jnp.minimum(exp, jnp.int32(254))
    log_ulp = jnp.where(
        exp_safe == jnp.int32(0), jnp.int32(-133), exp_safe - jnp.int32(134)
    )
    return log_ulp - jnp.int32(1)


def _exp2_int32(k: jax.Array) -> jax.Array:
    """Exact ``2**k`` in FP32 for integer ``k`` in ``[-126, 127]``."""
    bits = (k + jnp.int32(127)).astype(jnp.uint32) << jnp.uint32(23)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _scale_by_exp2(x: jax.Array, s: jax.Array) -> jax.Array:
    """Two-step scaling by ``2**s`` for normal FP32 values with ``s`` in ``[-134, 134]``.

    Splitting ``s`` into ``s1 = s >> 1`` and ``s2 = s - s1`` keeps both factors
    inside ``[2^-67, 2^67]``, well within normal FP32 range even at ``bf16 == 0``
    (``ls == -134``).
    """
    s1 = s >> jnp.int32(1)
    s2 = s - s1
    return (x * _exp2_int32(s1)) * _exp2_int32(s2)


def _scale_up_daz_safe(x: jax.Array, s: jax.Array) -> jax.Array:
    """Compute ``x * 2**s`` without flushing subnormal FP32 inputs under DAZ/FTZ."""
    u = jax.lax.bitcast_convert_type(x, jnp.uint32)
    is_sub = ((u >> jnp.uint32(23)) & jnp.uint32(0xFF)) == jnp.uint32(0)
    sign = u & jnp.uint32(0x80000000)
    mant = u & jnp.uint32(0x007FFFFF)
    signed_one = jax.lax.bitcast_convert_type(
        sign | jnp.uint32(0x3F800000), jnp.float32
    )
    # Exact x * 2^126 computed entirely in normal FP32 [1.0, 2.0).
    sub_times_2p126 = (
        jax.lax.bitcast_convert_type(sign | jnp.uint32(0x3F800000) | mant, jnp.float32)
        - signed_one
    )
    s_sub = jnp.clip(s - jnp.int32(126), -126, 127)
    sub_scaled = sub_times_2p126 * _exp2_int32(s_sub)
    return jnp.where(is_sub, sub_scaled, _scale_by_exp2(x, s))


def split_bf16_int8_encode(
    x_f32: jax.Array,
    *,
    stochastic: bool = False,
    key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Encode an FP32 array into ``(bf16_hi, int8_lo)`` half-shifted ULP storage.

    ``stochastic=False`` applies round-half-away-from-zero matching FlashOptim's
    error-compensation code (ECC). ``stochastic=True`` applies unbiased
    stochastic residual rounding matching HeavyBall's ``_ULPState``.
    Non-finite values (including ``|x_f32| > bf16_max``) preserve the BF16
    sentinel and zero out ``int8_lo``.
    """
    if stochastic and key is None:
        raise ValueError(
            "split_bf16_int8_encode requires a PRNG key when stochastic=True."
        )

    x = jnp.asarray(x_f32, dtype=jnp.float32)
    bf16_hi = x.astype(jnp.bfloat16)
    hi_f32 = _widen_bf16_exact(bf16_hi)
    finite = jnp.isfinite(hi_f32)
    ls = _half_shifted_log_ulp(bf16_hi)

    # Scale both operands into [0, 512) before subtracting so small normal and
    # subnormal values do not flush residuals to zero under FTZ/DAZ.
    x_safe = jnp.where(finite, x, jnp.float32(0.0))
    hi_safe = jnp.where(finite, hi_f32, jnp.float32(0.0))
    residual_scaled = _scale_up_daz_safe(x_safe, -ls) - _scale_up_daz_safe(hi_safe, -ls)
    z = jnp.clip(residual_scaled, -1.0, 1.0) * jnp.float32(127.0)

    if stochastic:
        u = _elementwise_uniform_f32(cast(jax.Array, key), z.shape, like=z)
        floor_z = jnp.floor(z)
        frac = z - floor_z
        q_f32 = floor_z + (u < frac).astype(jnp.float32)
    else:
        q_f32 = jnp.sign(z) * jnp.floor(jnp.abs(z) + jnp.float32(0.5))

    q_clipped = jnp.clip(q_f32, -127.0, 127.0)
    int8_lo = jnp.where(finite, q_clipped, jnp.float32(0.0)).astype(jnp.int8)
    return _with_sharding(bf16_hi, x_f32), _with_sharding(int8_lo, x_f32)


def split_bf16_int8_decode(bf16_hi: jax.Array, int8_lo: jax.Array) -> jax.Array:
    """Decode ``(bf16_hi, int8_lo)`` back to 24-bit FP32 via exact integer bit math.

    Operates purely on IEEE-754 sign-magnitude bit patterns so subnormal values
    (down to ``2^-149``) never flush under CPU/GPU DAZ/FTZ and the op count stays
    small enough for XLA GPU to rematerialize ``SplitCodec`` moments across
    ``make_finetune_update_step``'s finite-update barrier without FP32 HBM spills.
    """
    hi_u32 = jax.lax.bitcast_convert_type(bf16_hi, jnp.uint16).astype(
        jnp.uint32
    ) << jnp.uint32(16)
    hi_i32 = hi_u32.astype(jnp.int32)
    mask = hi_i32 >> jnp.int32(31)
    mag = hi_i32 & jnp.int32(0x7FFFFFFF)
    hi_s = (mag ^ mask) - mask

    lo_i32 = int8_lo.astype(jnp.int32)
    # Subtracting from a normal power of 2 >= 2^-125 crosses into the lower
    # exponent decade where FP32 ULPs are half as wide (65536 vs 32768 per 2^ls).
    double_ulp = (
        ((mag & jnp.int32(0x007F0000)) == jnp.int32(0))
        & (mag >= jnp.int32(0x01000000))
        & ((hi_i32 ^ lo_i32) < jnp.int32(0))
    )
    # Exact fixed-point round(lo * 32768 / 127) or round(lo * 65536 / 127):
    # 0x00810204 = round(2^22 / 127) fits safely in int32 even at int8_lo == -128.
    prod = lo_i32 * jnp.int32(0x00810204)
    delta = (
        prod + jnp.where(double_ulp, jnp.int32(0x2000), jnp.int32(0x4000))
    ) >> jnp.where(double_ulp, jnp.int32(14), jnp.int32(15))

    out_s = hi_s + delta
    omask = out_s >> jnp.int32(31)
    out_u32 = (((out_s ^ omask) - omask) | (omask & jnp.int32(-2147483648))).astype(
        jnp.uint32
    )
    res_u32 = jnp.where(mag < jnp.int32(0x7F800000), out_u32, hi_u32)
    return _with_sharding(jax.lax.bitcast_convert_type(res_u32, jnp.float32), bf16_hi)


def split_bf16_int8_add_update(
    bf16_hi: jax.Array,
    int8_lo: jax.Array,
    delta: jax.Array,
    *,
    stochastic: bool = False,
    key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Leaf-local decode -> FP32 add -> re-encode for split BF16+INT8 storage."""
    updated = split_bf16_int8_decode(bf16_hi, int8_lo) + jnp.asarray(
        delta, dtype=jnp.float32
    )
    next_hi, next_lo = split_bf16_int8_encode(updated, stochastic=stochastic, key=key)
    return _with_sharding(next_hi, bf16_hi), _with_sharding(next_lo, int8_lo)
