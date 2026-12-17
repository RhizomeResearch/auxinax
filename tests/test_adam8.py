import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax import Blockwise8Codec, apply_updates
from auxinax.optim.adam import ScaleByAdamState, adamw
from auxinax.optim.adam8 import (
    DYNAMIC_SIGNED_CODEBOOK_ID,
    DYNAMIC_UNSIGNED_CODEBOOK_ID,
    SYMMETRIC_INT8_CODEBOOK_ID,
    _dynamic_codebook_values,
    adamw8,
    scale_by_adam8,
)
from auxinax.optim.codecs import EncodedStateLeaf


def _encode_decode(
    x: jax.Array,
    *,
    role: str = "mu",
    block_size: int = 128,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    stochastic_rounding: bool = False,
    quantizer: str = "dynamic",
    key: jax.Array | None = None,
) -> tuple[EncodedStateLeaf, jax.Array]:
    codec = Blockwise8Codec(
        block_size=block_size,
        min_size=0,
        scale_dtype=scale_dtype,
        stochastic_rounding=stochastic_rounding,
        quantizer=quantizer,  # type: ignore[arg-type]
    )
    tpl = codec.init_leaf(x, role=role)  # type: ignore[arg-type]
    encoded = codec.encode_leaf(x, tpl, role=role, key=key)  # type: ignore[arg-type]
    assert isinstance(encoded, EncodedStateLeaf)
    restored = codec.decode_leaf(encoded, role=role)  # type: ignore[arg-type]
    return encoded, restored


@pytest.mark.parametrize(
    ("signed", "digest"),
    [
        (False, "02a9b523750e21348029626da435f2adadb851b687d86349cd20752f9255de26"),
        (True, "035c4114538df2a03bbcb4d8a39b9325d26d84a00cf6cf29018d1a6608ab14c4"),
    ],
)
def test_dynamic_v1_codebook_values_are_checkpoint_stable(signed, digest):
    # Stored indices and v1 codebook IDs must continue decoding to these values.
    values = np.asarray(_dynamic_codebook_values(signed=signed), dtype="<f4")
    assert values.shape == (256,)
    assert hashlib.sha256(values.tobytes()).hexdigest() == digest


def test_stochastic_int8_preserves_signed_means_and_exact_codes():
    # The endpoints set the scale to one. Each interior value is a quarter
    # step away from its nearest integer, on opposite sides of the grid.
    block = jnp.array([-127.0, -2.25, 2.25, 127.0], dtype=jnp.float32)
    values = jnp.tile(block, (16384, 1))
    _, decoded = _encode_decode(
        values,
        block_size=4,
        stochastic_rounding=True,
        quantizer="symmetric_int8",
        key=jax.random.key(42),
    )
    actual = np.asarray(decoded)
    np.testing.assert_array_equal(actual[:, ::3], np.asarray(values)[:, ::3])
    standard_error = np.sqrt(0.25 * 0.75 / len(values))
    np.testing.assert_allclose(actual.mean(axis=0), block, atol=6 * standard_error)


def test_symmetric_int8_quantize_dequantize_error_is_bounded_by_half_scale():
    x = jnp.linspace(-3.0, 2.0, 513, dtype=jnp.float32)
    encoded, restored = _encode_decode(
        x,
        role="mu",
        block_size=128,
        stochastic_rounding=False,
        quantizer="symmetric_int8",
    )
    values, scales = encoded.buffers
    meta = encoded.metadata()

    assert encoded.codec_id == "blockwise8"
    assert values.dtype == jnp.int8
    assert scales.dtype == jnp.float32
    assert encoded.logical_shape == x.shape
    assert meta["quantizer"] == "symmetric_int8"
    assert meta["codebook_id"] == SYMMETRIC_INT8_CODEBOOK_ID
    assert meta["zero_code"] == 0
    assert jnp.max(jnp.abs(restored - x)) <= jnp.max(scales) / 2 + 1e-6


def test_default_dynamic_codebook_quantizer_metadata_and_error_bound():
    x = jnp.linspace(-3.0, 2.0, 513, dtype=jnp.float32)
    encoded, restored = _encode_decode(
        x,
        role="mu",
        block_size=128,
        stochastic_rounding=False,
        quantizer="dynamic",
    )
    values, scales = encoded.buffers
    meta = encoded.metadata()

    assert encoded.codec_id == "blockwise8"
    assert values.dtype == jnp.uint8
    assert scales.dtype == jnp.float32
    assert meta["quantizer"] == "dynamic_signed"
    assert meta["codebook_id"] == DYNAMIC_SIGNED_CODEBOOK_ID
    assert meta["zero_code"] == 127
    assert jnp.max(jnp.abs(restored - x)) <= jnp.max(scales) * 0.01


def test_dynamic_unsigned_quantizer_keeps_nonnegative_values():
    x = jnp.linspace(0.0, 3.0, 513, dtype=jnp.float32)
    encoded, restored = _encode_decode(
        x,
        role="nu",
        block_size=128,
        stochastic_rounding=False,
        quantizer="dynamic",
    )
    values, scales = encoded.buffers
    meta = encoded.metadata()

    assert values.dtype == jnp.uint8
    assert meta["quantizer"] == "dynamic_unsigned"
    assert meta["codebook_id"] == DYNAMIC_UNSIGNED_CODEBOOK_ID
    assert meta["zero_code"] == 0
    assert jnp.min(restored) >= 0.0
    assert jnp.max(jnp.abs(restored - x)) <= jnp.max(scales) * 0.01


@pytest.mark.parametrize(
    ("quantizer", "role"),
    [
        ("dynamic", "mu"),
        ("dynamic", "nu"),
        ("symmetric_int8", "mu"),
    ],
)
@pytest.mark.parametrize("scale_dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_scales_encode_extreme_finite_blocks_and_preserve_zeros(
    quantizer, role, scale_dtype
):
    peak = 127 if quantizer == "symmetric_int8" else 1
    largest = float(jnp.finfo(scale_dtype).max)
    small = max(
        float(jnp.finfo(scale_dtype).smallest_subnormal),
        # Leave room for codebook rounding on backends that flush FP32 subnormals.
        8 * float(jnp.finfo(jnp.float32).tiny),
    )
    big = min(largest * peak * 2, float(jnp.finfo(jnp.float32).max))
    values = jnp.array([0, big, largest / 2, 0, small * 4, small, 0, 0.12345, 0.06172])
    codec = Blockwise8Codec(
        block_size=3,
        min_size=0,
        scale_dtype=scale_dtype,
        quantizer=quantizer,  # type: ignore[arg-type]
    )
    tpl = codec.init_leaf(values, role=role)  # type: ignore[arg-type]

    @jax.jit
    def roundtrip(x):
        encoded = codec.encode_leaf(x, tpl, role=role)  # type: ignore[arg-type]
        assert isinstance(encoded, EncodedStateLeaf)
        return codec.decode_leaf(encoded, role=role), encoded  # type: ignore[arg-type]

    restored, encoded = roundtrip(values)
    scales = encoded.buffers[1]
    # Fusing encode and decode must include the rounding of the persisted scale.
    np.testing.assert_array_equal(restored, codec.decode_leaf(encoded, role=role))
    assert scales.dtype == scale_dtype
    assert jnp.all(jnp.isfinite(scales)) and jnp.all(scales > 0)
    np.testing.assert_array_equal(restored[::3], [0, 0, 0])
    np.testing.assert_allclose(restored[1], min(big, largest * peak), rtol=0.005)
    np.testing.assert_allclose(restored[4:6] / small, [4.0, 1.0], rtol=0.02)


def test_adam8_fp16_scale_overflow_keeps_next_update_finite():
    tx = scale_by_adam8(block_size=2, min_size=1, scale_dtype=jnp.float16)
    grads = jnp.asarray([0.0, 20000.0])
    state = tx.init(jnp.zeros_like(grads))
    assert isinstance(state, ScaleByAdamState)
    for _ in range(2):
        update, state = jax.jit(tx.update)(grads, state)
        assert jnp.all(jnp.isfinite(update))
        assert update[0] == 0 and update[1] > 0


def test_scale_by_adam8_uses_signed_first_and_unsigned_second_moments():
    params = {
        "w": jnp.linspace(-1.0, 1.0, 4096, dtype=jnp.float32).reshape(64, 64),
    }
    tx = scale_by_adam8(
        block_size=256,
        min_size=1,
        stochastic_rounding=False,
    )
    state = tx.init(params)
    assert isinstance(state, ScaleByAdamState)
    mu_blocks = [
        leaf
        for leaf in jax.tree.leaves(
            state.mu,
            is_leaf=lambda x: isinstance(x, EncodedStateLeaf),
        )
        if isinstance(leaf, EncodedStateLeaf)
    ]
    nu_blocks = [
        leaf
        for leaf in jax.tree.leaves(
            state.nu,
            is_leaf=lambda x: isinstance(x, EncodedStateLeaf),
        )
        if isinstance(leaf, EncodedStateLeaf)
    ]

    assert {leaf.metadata()["codebook_id"] for leaf in mu_blocks} == {
        DYNAMIC_SIGNED_CODEBOOK_ID
    }
    assert {leaf.metadata()["codebook_id"] for leaf in nu_blocks} == {
        DYNAMIC_UNSIGNED_CODEBOOK_ID
    }
    assert {leaf.buffers[0].dtype for leaf in mu_blocks + nu_blocks} == {
        jnp.dtype(jnp.uint8)
    }


def test_adamw8_second_step_is_close_to_fp32_adamw():
    params = {
        "w": jnp.linspace(-1.0, 1.0, 4096, dtype=jnp.float32).reshape(64, 64),
    }
    grads = {"w": jnp.ones((64, 64), dtype=jnp.float32) * 0.125}
    fp32 = adamw(
        learning_rate=1e-3,
        weight_decay=0.01,
        eps=1e-6,
    )
    quantized = adamw8(
        learning_rate=1e-3,
        weight_decay=0.01,
        eps=1e-6,
        block_size=256,
        min_size=1,
        stochastic_rounding=False,
    )
    fp32_state = fp32.init(params)
    q_state = quantized.init(params)
    fp32_updates, fp32_state = fp32.update(grads, fp32_state, params)
    q_updates, q_state = quantized.update(grads, q_state, params)
    fp32_params = apply_updates(params, fp32_updates, stochastic=False)
    q_params = apply_updates(params, q_updates, stochastic=False)

    fp32_updates, _ = fp32.update(grads, fp32_state, fp32_params)
    q_updates, _ = quantized.update(grads, q_state, q_params)

    assert jnp.allclose(q_updates["w"], fp32_updates["w"], rtol=0.03, atol=3e-4)
