"""Tests for StateCodec, EncodedStateLeaf, built-in codecs, and optimizer matrix."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax
import auxinax.finetune as axft
from auxinax import (
    Blockwise8Codec,
    CompandedCodec,
    PairedStateCodec,
    SplitCodec,
)
from auxinax.optim.adam import scale_by_adam
from auxinax.optim.apollo import apollo_adamw, apollo_state_nbytes
from auxinax.optim.codecs import (
    EncodedStateLeaf,
    _decode_dynamic_codebook_fast,
    _dynamic_codebook,
    _encode_dynamic_codebook,
    tree_state_nbytes,
)
from auxinax.optim.galore import galore_adamw, projected_state_nbytes

from .finetune.helpers import TinyGroup, TinyPlan, find_adam_mu, ones_like_trainable

_COMPANDED_REF = Path(__file__).parent / "reference" / "flashoptim_companded.json"


@pytest.mark.parametrize("scale_dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("role", ["mu", "nu"])
def test_companded_moments_preserve_finite_scales_at_both_extremes(scale_dtype, role):
    codec = CompandedCodec(scale_dtype=scale_dtype, min_size=1)
    power = 1 if role == "mu" else 2
    limit = np.finfo(np.float32).max
    if scale_dtype == jnp.float16:
        limit = np.float32(65504) ** power
    peaks = jnp.asarray(
        [0.0, 2.0 ** (-24 * power), 2.0 ** (-23 * power), 0.12345, limit], jnp.float32
    )
    values = jnp.broadcast_to(peaks[:, None], (len(peaks), 32))
    template = codec.init_leaf(values, role=role)

    @jax.jit
    def roundtrip(x):
        stored = codec.encode_leaf(x, template, role=role)
        fraction = axft.codec_state_health(stored)["floor_clamped_scale_fraction"]
        return codec.decode_leaf(stored, role=role), stored, fraction

    actual, stored, fraction = roundtrip(values)
    np.testing.assert_array_equal(actual, codec.decode_leaf(stored, role=role))
    np.testing.assert_allclose(actual, values, rtol=0.008, atol=0)
    # FP16 supports the next subnormal above its floor of 2**-24.
    expected = 1 / len(peaks) if scale_dtype == jnp.float16 else 0.0
    np.testing.assert_allclose(fraction, expected)


def test_companded_codec_matches_pinned_flashoptim_reference_trace():
    ref = json.loads(_COMPANDED_REF.read_text())
    mu_in = jnp.asarray(ref["mu_input_f32"], dtype=jnp.float32)
    nu_in = jnp.asarray(ref["nu_input_f32"], dtype=jnp.float32)

    for sdt_name, scale_dt in (("float16", jnp.float16), ("bfloat16", jnp.bfloat16)):
        expected = ref["roundtrips"][sdt_name]
        codec = CompandedCodec(group_size=32, scale_dtype=scale_dt, min_size=0)
        tpl_mu = codec.init_leaf(mu_in, role="mu")
        tpl_nu = codec.init_leaf(nu_in, role="nu")
        enc_mu = jax.jit(
            lambda x, c=codec, tpl=tpl_mu: c.encode_leaf(x, tpl, role="mu")
        )(mu_in)
        enc_nu = jax.jit(
            lambda x, c=codec, tpl=tpl_nu: c.encode_leaf(x, tpl, role="nu")
        )(nu_in)
        dec_mu = jax.jit(lambda leaf, c=codec: c.decode_leaf(leaf, role="mu"))(enc_mu)
        dec_nu = jax.jit(lambda leaf, c=codec: c.decode_leaf(leaf, role="nu"))(enc_nu)

        assert isinstance(enc_mu, EncodedStateLeaf)
        assert isinstance(enc_nu, EncodedStateLeaf)
        np.testing.assert_array_equal(
            np.asarray(enc_mu.buffers[0]),
            np.asarray(expected["mu_values_i8"], dtype=np.int8),
        )
        np.testing.assert_allclose(
            np.asarray(enc_mu.buffers[1].astype(jnp.float32)),
            np.asarray(expected["mu_scales_f32"], dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(dec_mu),
            np.asarray(expected["mu_decoded_f32"], dtype=np.float32),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_array_equal(
            np.asarray(enc_nu.buffers[0]),
            np.asarray(expected["nu_values_u8"], dtype=np.uint8),
        )
        np.testing.assert_allclose(
            np.asarray(enc_nu.buffers[1].astype(jnp.float32)),
            np.asarray(expected["nu_scales_f32"], dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(dec_nu),
            np.asarray(expected["nu_decoded_f32"], dtype=np.float32),
            rtol=1e-6,
            atol=1e-7,
        )

    # Multi-step FlashAdamW trajectory (FP16 scales + 24-bit split bf16+int8 params).
    traj = ref["flash_adamw_trajectory"]
    w0 = jnp.asarray(traj["initial_weights_f32"], dtype=jnp.float32)
    vis0, res0 = axft.split_bf16_params({"w": w0})
    plan = TinyPlan(
        trainable=vis0,
        labels={"w": "backbone_decay"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ())
        },
        frozen={"w": None},
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=len(traj["steps"]),
        base_lr=traj["lr"],
        schedule="constant",
        weight_decay=traj["weight_decay"],
        b1=traj["b1"],
        b2=traj["b2"],
        eps=traj["eps"],
        clip_global_norm=None,
        precision=axft.bf16_split_master_precision(stochastic_rounding=False),
        state_quantization=axft.StateQuantizationConfig(
            enabled=True,
            codec=CompandedCodec(group_size=32, scale_dtype=jnp.float16, min_size=0),
        ),
    )
    opt_state = bundle.init(vis0)
    vis, res = vis0, res0
    for g_vals, exp_step in zip(traj["grads_f32"], traj["steps"], strict=True):
        grads = {"w": jnp.asarray(g_vals, dtype=jnp.float32)}
        updates, opt_state = bundle.update(grads, opt_state, vis, master_residuals=res)
        vis, res = bundle.apply_split_updates(vis, res, updates)
        rec = np.asarray(axft.reconstruct_split_params(vis, res)["w"])
        np.testing.assert_allclose(
            rec,
            np.asarray(exp_step["weights_f32"], dtype=np.float32),
            rtol=2e-5,
            atol=2e-5,
        )


def test_companded_axis_selection_fallbacks_nonfinite_and_validation():
    codec = CompandedCodec(group_size=32, min_size=64)

    # Conv2D (O=64, I=32, 3, 3): picks rightmost axis % 32 == 0 -> axis 1 (zero padding).
    conv_w = jnp.ones((64, 32, 3, 3), dtype=jnp.float32)
    plan_conv = codec.inspect_leaf(conv_w, role="mu")
    assert plan_conv.encoded is True
    assert plan_conv.group_axis == 1
    leaf_conv = codec.init_leaf(conv_w, role="mu")
    assert isinstance(leaf_conv, EncodedStateLeaf)
    assert leaf_conv.buffers[0].shape == (64, 32, 3, 3)
    assert leaf_conv.buffers[1].shape == (64, 1, 3, 3)
    assert not hasattr(leaf_conv, "shape")
    assert not hasattr(leaf_conv, "dtype")

    # forbidden_axes=(-1,) skips axis 1 on (64, 32) and selects axis 0.
    w2d = jnp.ones((64, 32), dtype=jnp.float32)
    codec_forbid = CompandedCodec(group_size=32, min_size=64, forbidden_axes=(-1,))
    plan_forbid = codec_forbid.inspect_leaf(w2d, role="mu")
    assert plan_forbid.encoded is True and plan_forbid.group_axis == 0

    # Fallbacks: below_min_size, incompatible_shape, non_real_dtype.
    assert (
        codec.inspect_leaf(jnp.ones((32,), jnp.float32), role="mu").fallback_reason
        == "below_min_size"
    )
    assert (
        codec.inspect_leaf(jnp.ones((10, 10), jnp.float32), role="mu").fallback_reason
        == "incompatible_shape"
    )
    assert (
        codec.inspect_leaf(jnp.ones((64, 32), jnp.complex64), role="mu").fallback_reason
        == "non_real_dtype"
    )

    # Non-finite values propagate into scales for both mu and nu (including -inf on nu).
    bad = jnp.ones((3, 32), dtype=jnp.float32)
    bad = bad.at[0, 0].set(jnp.nan).at[1, 0].set(jnp.inf).at[2, 0].set(-jnp.inf)
    for role in ("mu", "nu"):
        tpl = codec.init_leaf(bad, role=role)  # type: ignore[arg-type]
        enc = codec.encode_leaf(bad, tpl, role=role)  # type: ignore[arg-type]
        assert isinstance(enc, EncodedStateLeaf)
        assert not bool(jnp.all(jnp.isfinite(enc.buffers[1])))
        assert jnp.isnan(enc.buffers[1][0, 0])
        assert jnp.isinf(enc.buffers[1][1, 0])
        assert jnp.isinf(enc.buffers[1][2, 0])

    # Small norm 1e-12 stays representable under default BF16 scales.
    tiny = jnp.full((2, 32), 1e-12, dtype=jnp.float32)
    tpl_t = codec.init_leaf(tiny, role="mu")
    enc_t = codec.encode_leaf(tiny, tpl_t, role="mu")
    dec_t = codec.decode_leaf(enc_t, role="mu")
    np.testing.assert_allclose(dec_t, tiny, rtol=0.05)

    # Validation errors.
    with pytest.raises(ValueError, match="group_size"):
        CompandedCodec(group_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size"):
        CompandedCodec(group_size=1)
    for codec_type in (CompandedCodec, Blockwise8Codec):
        for dtype in (jnp.int8, jnp.float8_e4m3fn):
            with pytest.raises(ValueError, match="scale_dtype"):
                codec_type(scale_dtype=dtype)


def test_moment_storage_requires_negative_values_and_zero():
    params = jnp.ones((2,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="direct moment storage.*float8_e8m0fnu"):
        scale_by_adam(mu_dtype=jnp.float8_e8m0fnu)
    with pytest.raises(ValueError, match="fallback_dtype.*float8_e8m0fnu"):
        SplitCodec(fallback_dtype=jnp.float8_e8m0fnu)
    codec = SplitCodec(min_size=32)
    with pytest.raises(ValueError, match="fallback_dtype.*float8_e8m0fnu"):
        codec.init_leaf(params, role="nu", resolved_fallback=jnp.float8_e8m0fnu)

    state = scale_by_adam(mu_dtype=jnp.float8_e4m3fn).init(params)
    for moment in (state.mu, state.nu):
        assert moment.dtype == jnp.float8_e4m3fn
        np.testing.assert_array_equal(moment.astype(jnp.float32), 0)


def test_blockwise8_zero_gather_dynamic_codebook_matches_reference():
    codes = jnp.arange(256, dtype=jnp.uint8)
    for signed in (True, False):
        codebook = _dynamic_codebook(signed=signed)
        # Fast zero-gather decode used for SR stays within 2 ULP of the pinned codebook.
        decoded_fast = jax.jit(
            lambda c, s=signed: _decode_dynamic_codebook_fast(c, signed=s)
        )(codes)
        ulp_diff = np.abs(
            np.asarray(decoded_fast).view(np.int32)
            - np.asarray(codebook).view(np.int32)
        )
        assert int(np.max(ulp_diff)) <= 2

        # Blockwise8Codec.decode_leaf decodes stored indices bit-identically (0 ULP).
        bw_check = Blockwise8Codec(block_size=256, min_size=0, quantizer="dynamic")
        role = "mu" if signed else "nu"
        tpl = bw_check.init_leaf(jnp.zeros((256,), dtype=jnp.float32), role=role)  # type: ignore[arg-type]
        assert isinstance(tpl, EncodedStateLeaf)
        stored = EncodedStateLeaf(
            buffers=(codes.reshape(1, 256), jnp.ones((1,), dtype=jnp.float32)),
            codec_id=tpl.codec_id,
            role=tpl.role,
            logical_shape=tpl.logical_shape,
            metadata_items=tpl.metadata_items,
        )
        decoded_exact = jax.jit(
            lambda leaf, c=bw_check, r=role: c.decode_leaf(leaf, role=r)
        )(stored)
        np.testing.assert_array_equal(
            np.asarray(decoded_exact).view(np.uint32),
            np.asarray(codebook).view(np.uint32),
        )

        # Zero-gather deterministic encode matches searchsorted exactly across
        # linear grids, log-spaced grids, all 256 codebook values, and +/-inf, NaN.
        midpoints = 0.5 * (codebook[:-1] + codebook[1:])
        xs = jnp.concatenate(
            [
                jnp.linspace(-1.2 if signed else -0.1, 1.2, 10001, dtype=jnp.float32),
                jnp.geomspace(1e-8, 1.0, 2000, dtype=jnp.float32),
                -jnp.geomspace(1e-8, 1.0, 2000, dtype=jnp.float32)
                if signed
                else jnp.zeros((1,), dtype=jnp.float32),
                codebook,
                jnp.array([0.0, -0.0, -jnp.inf, jnp.inf, jnp.nan], dtype=jnp.float32),
            ]
        )
        got = np.asarray(
            jax.jit(
                lambda x, s=signed: _encode_dynamic_codebook(
                    x, signed=s, stochastic_rounding=False, key=None
                )
            )(xs)
        )
        ref_idx = np.asarray(
            jnp.where(
                jnp.isnan(xs),
                jnp.int32(0),
                jnp.searchsorted(midpoints, xs, side="right"),
            ).astype(jnp.uint8)
        )
        np.testing.assert_array_equal(got, ref_idx)

        # On exact midpoint ties, reconstruction distance matches reference within 1e-6.
        got_mid = jax.jit(
            lambda x, s=signed: _encode_dynamic_codebook(
                x, signed=s, stochastic_rounding=False, key=None
            )
        )(midpoints)
        ref_mid = jnp.searchsorted(midpoints, midpoints, side="right").astype(jnp.uint8)
        assert (
            float(
                jnp.max(
                    jnp.abs(midpoints - codebook[got_mid])
                    - jnp.abs(midpoints - codebook[ref_mid])
                )
            )
            <= 1e-6
        )

        # Stochastic rounding outputs finite codes and maps NaN to 0.
        got_sr = jax.jit(
            lambda x, s=signed: _encode_dynamic_codebook(
                x, signed=s, stochastic_rounding=True, key=jax.random.PRNGKey(0)
            )
        )(xs)
        assert got_sr.dtype == jnp.uint8
        assert int(got_sr[-1]) == 0

    # Empty (0-element) array falls back instead of allocating a padded 2048-byte block.
    bw0 = Blockwise8Codec(min_size=0)
    empty = jnp.zeros((0, 4), dtype=jnp.float32)
    plan0 = bw0.inspect_leaf(empty, role="mu")
    assert plan0.encoded is False
    assert plan0.fallback_reason == "below_min_size"
    leaf0 = bw0.init_leaf(empty, role="mu")
    assert not isinstance(leaf0, EncodedStateLeaf)
    assert leaf0.nbytes == 0


def test_paired_codec_and_tuple_container_length_collision():
    paired = PairedStateCodec(
        mu=CompandedCodec(group_size=32, min_size=0),
        nu=SplitCodec(stochastic_rounding=False),
    )
    assert paired.ema_only is True
    assert paired.needs_prng_key("mu") is False
    assert paired.needs_prng_key("nu") is False
    assert paired.to_dict()["codec_id"] == "paired"

    # Tuple of 3 leaves (matching scale_by_adam's 3-tuple return width) must unzip safely!
    params = (
        jnp.ones((2, 32), dtype=jnp.float32),
        jnp.full((2, 32), -0.5, dtype=jnp.float32),
        jnp.full((2, 32), 0.25, dtype=jnp.float32),
    )
    grads = (
        jnp.full((2, 32), 0.1, dtype=jnp.float32),
        jnp.full((2, 32), -0.2, dtype=jnp.float32),
        jnp.full((2, 32), 0.3, dtype=jnp.float32),
    )
    tx = scale_by_adam(mu_dtype=paired)
    state = tx.init(params)
    assert all(
        isinstance(leaf, EncodedStateLeaf) and leaf.codec_id == "companded"
        for leaf in state.mu
    )
    assert all(
        isinstance(leaf, EncodedStateLeaf) and leaf.codec_id == "split"
        for leaf in state.nu
    )
    updates, _next_state = jax.jit(tx.update)(grads, state, params)
    assert isinstance(updates, tuple) and len(updates) == 3
    assert all(jnp.all(jnp.isfinite(u)) for u in updates)

    # Passing bare 2-tuple raises TypeError pointing to PairedStateCodec.
    with pytest.raises(TypeError, match="PairedStateCodec"):
        scale_by_adam(mu_dtype=(CompandedCodec(), SplitCodec()))  # type: ignore[arg-type]


def test_standalone_optimizer_codec_compatibility_matrix():
    params = {
        "w": jnp.linspace(-0.5, 0.5, 1024, dtype=jnp.float32).reshape(32, 32),
        "b": jnp.ones((32,), dtype=jnp.float32) * 0.1,
    }
    grads = {
        "w": jnp.linspace(-0.1, 0.1, 1024, dtype=jnp.float32).reshape(32, 32),
        "b": jnp.ones((32,), dtype=jnp.float32) * 0.05,
    }
    companded = CompandedCodec(group_size=32, min_size=64)
    split_det = SplitCodec(stochastic_rounding=False)
    split_sr = SplitCodec(stochastic_rounding=True)

    # Optimizers supporting both CompandedCodec (EMA) and SplitCodec.
    for name, tx in (
        ("adamw", auxinax.adamw(1e-2, mu_dtype=companded)),
        ("adamw-cautious", auxinax.adamw(1e-2, mu_dtype=companded, caution=True)),
        ("adamw8-cautious", auxinax.adamw8(1e-2, min_size=64, caution=True)),
        ("muon", auxinax.muon(1e-2, ns_iters=2, mu_dtype=companded)),
        ("normuon", auxinax.normuon(1e-2, ns_iters=2, mu_dtype=companded)),
        ("contramuon", auxinax.contramuon(1e-2, ns_iters=2, mu_dtype=companded)),
        ("contranormuon", auxinax.contranormuon(1e-2, ns_iters=2, mu_dtype=companded)),
        ("trasmuon", auxinax.trasmuon(1e-2, ns_iters=2, mu_dtype=companded)),
        ("aurora", auxinax.aurora(1e-2, polar_ns_iters=2, mu_dtype=companded)),
        (
            "riemannian_aurora",
            auxinax.riemannian_aurora(
                1e-2, outer_steps=1, cg_steps=2, polar_ns_iters=2, mu_dtype=companded
            ),
        ),
        ("prism", auxinax.prism(1e-2, ns_iters=2, mu_dtype=companded)),
        (
            "rmnp-ema",
            auxinax.rmnp(1e-2, momentum_accumulator="ema", mu_dtype=companded),
        ),
        ("kron", auxinax.kron(1e-2, mu_dtype=companded)),
        ("adamw_hyperball", auxinax.adamw_hyperball(1e-2, mu_dtype=companded)),
        (
            "muon_hyperball",
            auxinax.muon_hyperball(1e-2, ns_iters=2, mu_dtype=companded),
        ),
        ("soda_adam", auxinax.soda_adam(1e-2, total_steps=4, mu_dtype=companded)),
        (
            "soda_muon",
            auxinax.soda_muon(1e-2, total_steps=4, ns_iters=2, mu_dtype=companded),
        ),
        (
            "sf_adam",
            auxinax.schedule_free_adam(1e-2, total_steps=4, mu_dtype=companded),
        ),
        (
            "sf_prism",
            auxinax.schedule_free_prism(
                1e-2, total_steps=4, ns_iters=2, mu_dtype=companded
            ),
        ),
        (
            "sf_aurora",
            auxinax.schedule_free_aurora(
                1e-2, total_steps=4, polar_ns_iters=2, mu_dtype=companded
            ),
        ),
    ):
        state = tx.init(params)
        updates, next_state = jax.jit(tx.update)(grads, state, params)
        assert all(jnp.all(jnp.isfinite(u)) for u in jax.tree.leaves(updates)), name
        assert any(
            isinstance(leaf, EncodedStateLeaf)
            for leaf in jax.tree.leaves(
                next_state, is_leaf=lambda x: isinstance(x, EncodedStateLeaf)
            )
        ), name

    # Heavy-ball rejects 8-bit EMA codecs, accepts SplitCodec.
    for fn in (
        lambda c: auxinax.muon(1e-2, momentum_accumulator="heavy_ball", mu_dtype=c),
        lambda c: auxinax.normuon(1e-2, momentum_accumulator="heavy_ball", mu_dtype=c),
        lambda c: auxinax.trasmuon(1e-2, momentum_accumulator="heavy_ball", mu_dtype=c),
        lambda c: auxinax.aurora(1e-2, momentum_accumulator="heavy_ball", mu_dtype=c),
        lambda c: auxinax.prism(1e-2, momentum_accumulator="heavy_ball", mu_dtype=c),
        lambda c: auxinax.rmnp(1e-2, mu_dtype=c),  # default heavy_ball
    ):
        with pytest.raises(ValueError):
            fn(companded)
        tx = fn(split_det)
        s = tx.init(params)
        u, _ = tx.update(grads, s, params)
        assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(u))

    # Pion: rejects CompandedCodec, accepts SplitCodec (both det and stochastic, with b2 & alternating).
    with pytest.raises(ValueError):
        auxinax.pion(1e-2, mu_dtype=companded)
    for codec in (split_det, split_sr):
        tx_pion = auxinax.pion(1e-2, b2=0.95, alternating=True, mu_dtype=codec)
        s_pion = tx_pion.init(params)
        u_pion, s_pion = jax.jit(tx_pion.update)(grads, s_pion, params)
        assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(u_pion))

    # GaLore & APOLLO: reject CompandedCodec and stochastic SplitCodec, accept deterministic SplitCodec.
    with pytest.raises(ValueError):
        galore_adamw(1e-2, rank=4, min_matrix_size=0, mu_dtype=companded)
    with pytest.raises(ValueError):
        galore_adamw(1e-2, rank=4, min_matrix_size=0, mu_dtype=split_sr)
    with pytest.raises(ValueError):
        apollo_adamw(1e-2, rank=4, mu_dtype=companded)
    with pytest.raises(ValueError):
        apollo_adamw(1e-2, rank=4, mu_dtype=split_sr)

    for refresh_mode in ("reuse_coordinates", "reset", "transport"):
        tx_g = galore_adamw(
            1e-2,
            rank=4,
            update_interval=1,
            min_matrix_size=0,
            state_on_basis_refresh=refresh_mode,  # type: ignore[arg-type]
            mu_dtype=split_det,
        )
        sg = tx_g.init(params)
        ug, sg = jax.jit(tx_g.update)(grads, sg, params)
        ug, sg = jax.jit(tx_g.update)(grads, sg, params)
        assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(ug))
    assert (
        projected_state_nbytes(
            (32, 32), rank=4, moment_dtype=split_det, min_matrix_size=0
        )
        == 32 * 4 * 4 + (4 * 32) * 3 * 2
    )

    tx_a = apollo_adamw(1e-2, rank=4, mu_dtype=split_det)
    sa = tx_a.init(params)
    ua, sa = jax.jit(tx_a.update)(grads, sa, params)
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(ua))
    assert apollo_state_nbytes((32, 32), rank=4, moment_dtype=split_det) == (
        4 * 32 * 4 + 4 * 32 * 3 * 2 + 4
    )

    # SODA and Schedule-Free reject StateCodec on state_dtype, preserve None.
    with pytest.raises(ValueError):
        auxinax.soda(auxinax.adamw(1e-2), state_dtype=split_det)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        auxinax.schedule_free(auxinax.adamw(1e-2), 1e-2, state_dtype=companded)  # type: ignore[arg-type]

    # use_magma=True rejects StateCodec across Adam, Muon, Aurora, Prism, Kron.
    for bad_call in (
        lambda: auxinax.adamw(1e-2, mu_dtype=companded, use_magma=True),
        lambda: auxinax.muon(1e-2, mu_dtype=companded, use_magma=True),
        lambda: auxinax.aurora(1e-2, mu_dtype=companded, use_magma=True),
        lambda: auxinax.prism(1e-2, mu_dtype=companded, use_magma=True),
        lambda: auxinax.kron(1e-2, mu_dtype=companded, use_magma=True),
    ):
        with pytest.raises(ValueError, match="magma"):
            bad_call()

    # Complex params rejected in scale_by_adam and kron with StateCodec.
    with pytest.raises(ValueError, match="complex"):
        scale_by_adam(mu_dtype=companded).init({"z": jnp.ones((4, 32), jnp.complex64)})
    with pytest.raises(ValueError, match="complex"):
        auxinax.kron(1e-2, mu_dtype=companded).init(
            {"z": jnp.ones((4, 32), jnp.complex64)}
        )

    # PSGD Kron scanned_layers passes forbidden_axes=(0,) and verbose=True works cleanly.
    scanned_params = {"stack": jnp.ones((32, 8, 32), dtype=jnp.float32)}
    tx_kron_scan = auxinax.kron(
        1e-2,
        mu_dtype=CompandedCodec(group_size=32, min_size=64),
        scanned_layers={"stack": True},
        verbose=True,
    )
    sk = tx_kron_scan.init(scanned_params)
    mu_leaf = sk[0].mu["stack"]
    assert isinstance(mu_leaf, EncodedStateLeaf)
    assert mu_leaf.metadata()["group_axis"] == 2
    # If only axis 0 is divisible by 32 and scanned_layers forbids axis 0, falls back cleanly!
    scanned_fallback = {"stack": jnp.ones((32, 4, 4), dtype=jnp.float32)}
    sk_fb = tx_kron_scan.init(scanned_fallback)
    assert not isinstance(sk_fb[0].mu["stack"], EncodedStateLeaf)
    flat = Blockwise8Codec(block_size=32, min_size=0)
    for stack, expected in ((scanned_params, True), (scanned_fallback, False)):
        leaf = flat.init_leaf(stack["stack"], role="mu", forbidden_axes=(0,))
        assert isinstance(leaf, EncodedStateLeaf) is expected


def test_state_quantization_config_roundtrip_fallback_migration_and_checkpoint(
    tmp_path,
):
    # Default codec is "companded".
    default_sq = axft.StateQuantizationConfig(enabled=True)
    assert isinstance(default_sq.resolved_codec(), CompandedCodec)

    # Closed from_dict dispatch for all built-in codecs + shorthands.
    for cfg in (
        axft.StateQuantizationConfig(enabled=False),
        axft.StateQuantizationConfig(enabled=True, codec="companded"),
        axft.StateQuantizationConfig(enabled=True, codec="split"),
        axft.StateQuantizationConfig(enabled=True, codec="blockwise"),
        axft.StateQuantizationConfig(
            enabled=True,
            codec=PairedStateCodec(CompandedCodec(min_size=128), SplitCodec()),
        ),
    ):
        d = cfg.to_dict()
        restored = axft.StateQuantizationConfig.from_dict(d)
        assert restored.to_dict() == d

    # Rejects lignax_qspec and unknown custom codec_id with actionable guidance.
    with pytest.raises(ValueError, match="LignaxQSpecCodec"):
        axft.StateQuantizationConfig.from_dict(
            {
                "schema_version": axft.SCHEMA_VERSION,
                "enabled": True,
                "codec": {"codec_id": "lignax_qspec"},
                "keep_fp32_tags": ["bias"],
            }
        )
    with pytest.raises(ValueError, match="custom"):
        axft.StateQuantizationConfig.from_dict(
            {
                "schema_version": axft.SCHEMA_VERSION,
                "enabled": True,
                "codec": {"codec_id": "my_custom_codec"},
                "keep_fp32_tags": [],
            }
        )

    # adamw8_from_plan enforces Blockwise8Codec and enabled=True.
    plan = TinyPlan(
        trainable={
            "w": jnp.ones((64, 64), dtype=jnp.bfloat16),
            "small": jnp.ones((8, 8), dtype=jnp.bfloat16),
            "bias": jnp.ones((64,), dtype=jnp.bfloat16),
        },
        labels={
            "w": "backbone_decay",
            "small": "backbone_decay",
            "bias": "bias_no_decay",
        },
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "bias_no_decay": TinyGroup(
                "bias_no_decay", "bias", 0, 1.0, False, ("bias",)
            ),
        },
        frozen={"w": None, "small": None, "bias": None},
    )
    with pytest.raises(ValueError, match="enabled=True"):
        axft.adamw8_from_plan(
            plan,
            total_steps=4,
            state_quantization=axft.StateQuantizationConfig(enabled=False),
        )
    with pytest.raises(ValueError, match="Blockwise8Codec"):
        axft.adamw8_from_plan(
            plan,
            total_steps=4,
            state_quantization=axft.StateQuantizationConfig(
                enabled=True, codec="companded"
            ),
        )

    # Complex trainable plans fail fast when StateQuantizationConfig is enabled.
    complex_plan = TinyPlan(
        trainable={"z": jnp.ones((4, 32), dtype=jnp.complex64)},
        labels={"z": "backbone_decay"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ())
        },
        frozen={"z": None},
    )
    with pytest.raises(ValueError, match="complex"):
        axft.adamw_from_plan(
            complex_plan,
            total_steps=4,
            state_quantization=axft.StateQuantizationConfig(enabled=True),
        )

    # PairedStateCodec warns when nu hits incompatible_shape even if mu succeeds.
    odd_plan = TinyPlan(
        trainable={"w": jnp.ones((65, 65), dtype=jnp.float32)},
        labels={"w": "backbone_decay"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ())
        },
        frozen={"w": None},
    )
    b_paired_odd = axft.adamw_from_plan(
        odd_plan,
        total_steps=4,
        state_quantization=axft.StateQuantizationConfig(
            enabled=True,
            codec=PairedStateCodec(SplitCodec(min_size=0), CompandedCodec(min_size=0)),
        ),
    )
    assert any("incompatible_shape" in w for w in b_paired_odd.report.warnings)

    # NorMuonConfig with StateQuantizationConfig reports codec state_policies accurately.
    b_normuon_q = axft.compile_optimizer(
        plan,
        method=axft.NorMuonConfig(),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        state_quantization=axft.StateQuantizationConfig(enabled=True),
    )
    assert b_normuon_q.report.state_policies["backbone_decay"] == "companded_moments"
    assert (
        b_normuon_q.report.state_policies["bias_no_decay"] == "float32_fallback_moments"
    )

    # fallback_dtype=None inherits bf16_master_free_precision(moment_dtype=bf16) without collision!
    b_comp = axft.adamw_from_plan(
        plan,
        total_steps=6,
        precision=axft.bf16_master_free_precision(moment_dtype=jnp.bfloat16),
        state_quantization=axft.StateQuantizationConfig(
            enabled=True, codec=CompandedCodec(group_size=32, min_size=128)
        ),
    )
    s_comp = b_comp.init(plan.trainable)

    mu_comp = find_adam_mu(s_comp)
    assert b_comp.optimizer_config.name == "adamw"
    assert isinstance(mu_comp["w"], EncodedStateLeaf)
    assert mu_comp["small"].dtype == jnp.bfloat16
    assert mu_comp["bias"].dtype == jnp.float32
    est = axft.estimate_optimizer_state_memory(plan, b_comp)
    assert (
        b_comp.report.estimated_state_bytes
        == est.total_bytes
        == tree_state_nbytes(s_comp)
    )

    # Run a step and verify health metrics + array checkpoint roundtrip + migration.
    grads = ones_like_trainable(plan.trainable)
    _, s_comp = b_comp.update(grads, s_comp, plan.trainable)
    mu_comp = find_adam_mu(s_comp)
    health = jax.jit(axft.codec_state_health)(s_comp)
    assert int(health["nonfinite_scale_count"]) == 0
    assert int(health["nonfinite_value_count"]) == 0

    ckpt_dir = tmp_path / "comp_ckpt"
    ckpt = axft.make_state_checkpoint(
        b_comp,
        s_comp,
        model_checkpoint_id="comp-test",
        rng=axft.init_rng_streams(0),
    )
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=1024 * 1024,
        max_arrays=128,
        max_shards=128,
        max_array_bytes=16 * 1024 * 1024,
        max_total_bytes=64 * 1024 * 1024,
    )
    axft.save_array_state_checkpoint(ckpt_dir, ckpt, limits=limits)
    loaded = axft.load_array_state_checkpoint(
        ckpt_dir,
        b_comp,
        template=ckpt,
        model_checkpoint_id="comp-test",
        limits=limits,
    )
    np.testing.assert_array_equal(
        np.asarray(find_adam_mu(loaded.state)["w"].buffers[0]),
        np.asarray(mu_comp["w"].buffers[0]),
    )

    # Migration between CompandedCodec and SplitCodec: strict=True fails, strict=False resets with warning.
    b_split = axft.adamw_from_plan(
        plan,
        total_steps=6,
        precision=axft.bf16_master_free_precision(moment_dtype=jnp.bfloat16),
        state_quantization=axft.StateQuantizationConfig(
            enabled=True, codec=SplitCodec(min_size=128)
        ),
    )
    with pytest.raises(ValueError):
        axft.reconfigure_optimizer(
            old_plan=plan,
            old_bundle=b_comp,
            old_state=s_comp,
            new_plan=plan,
            new_bundle=b_split,
            state_policy="preserve_shared",
            strict=True,
        )
    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=b_comp,
        old_state=s_comp,
        new_plan=plan,
        new_bundle=b_split,
        state_policy="preserve_shared",
        strict=False,
    )
    assert any("codec" in r.lower() for r in report.mismatch_reasons)
    assert report.incompatible_state_leaves
    mu_migrated = find_adam_mu(migrated)
    assert isinstance(mu_migrated["w"], EncodedStateLeaf)
    assert mu_migrated["w"].codec_id == "split"


def test_registered_parameter_tree_validates_nested_codec_role_and_typed_metadata():
    from auxinax.finetune._checkpoint_tree import describe_tree, match_tree_schema
    from auxinax.finetune.array_storage import _schema_without_scalar_values

    @jax.tree_util.register_dataclass
    @dataclass(frozen=True)
    class Layer:
        weight: EncodedStateLeaf

    leaf_int = EncodedStateLeaf(
        buffers=(jnp.zeros((4,), jnp.int8),),
        codec_id="custom",
        role="mu",
        logical_shape=(4,),
        metadata_items=(("flag", 1), ("value", 42)),
    )
    schema, _ = describe_tree(Layer(leaf_int))
    child = _schema_without_scalar_values(schema)["children"][0]
    assert child["metadata"]["value"] == 42
    for changed in (
        replace(leaf_int, metadata_items=(("flag", True), ("value", 42))),
        replace(leaf_int, role="nu"),
    ):
        other, _ = describe_tree(Layer(changed))
        with pytest.raises(ValueError, match="schema mismatch"):
            match_tree_schema(schema, other)


@pytest.mark.parametrize("role", ["mu", "nu"])
def test_blockwise8_dynamic_stochastic_matches_eager_and_jit(role):
    """Dynamic stochastic codebook encoding must match bit-for-bit across eager and jit."""
    codec = Blockwise8Codec(
        block_size=8,
        min_size=8,
        quantizer="dynamic",
        stochastic_rounding=True,
    )
    values = jnp.concatenate(
        [
            jnp.arange(24, dtype=jnp.float32) * (0.1 if role == "mu" else 0.05),
            jnp.array(
                [0.0, 0.99, 0.995, 0.999, 1.0, 2.39, 2.4, 2.4]
                if role == "nu"
                else [-2.4, -0.995, 0.0, 0.5, 0.99, 0.995, 2.39, 2.4],
                dtype=jnp.float32,
            ),
        ]
    )
    template = codec.init_leaf(values, role=role)
    key = jax.random.PRNGKey(19)
    eager = codec.encode_leaf(values, template, role=role, key=key)
    compiled = jax.jit(lambda x, t, k: codec.encode_leaf(x, t, role=role, key=k))(
        values, template, key
    )
    np.testing.assert_array_equal(
        np.asarray(compiled.buffers[0]), np.asarray(eager.buffers[0])
    )
    np.testing.assert_allclose(
        np.asarray(compiled.buffers[1]),
        np.asarray(eager.buffers[1]),
        rtol=0.0,
        atol=0.0,
    )
