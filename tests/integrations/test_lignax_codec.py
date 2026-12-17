"""Tests for lazy PEP 562 auxinax.integrations.lignax and LignaxQSpecCodec."""

from __future__ import annotations

import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

lignax = pytest.importorskip("lignax")

import auxinax
import auxinax.finetune as axft
from auxinax.integrations.lignax import LignaxQSpecCodec
from auxinax.optim.codecs import EncodedStateLeaf, tree_state_nbytes

from ..finetune.helpers import TinyGroup, TinyPlan, find_adam_mu, ones_like_trainable


def test_import_firewall_keeps_optional_packages_out_of_sys_modules():
    code = (
        "import sys\n"
        "import auxinax\n"
        "import auxinax.finetune\n"
        "import auxinax.integrations\n"
        "import auxinax.integrations.lignax\n"
        "leaked = [m for m in ('lignax', 'meristax', 'equinox') if m in sys.modules]\n"
        "assert not leaked, f'leaked: {leaked}'\n"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_lignax_codec_validation_and_signed_nu_warning():
    # Rejects Fixed and Learned range estimators eagerly.
    with pytest.raises(ValueError, match="Learned"):
        LignaxQSpecCodec(lignax.presets.w4_per_channel)

    fixed_spec = lignax.QSpec(
        encoding=lignax.presets.w8_per_channel.encoding,
        range=lignax.fixed,
    )
    with pytest.raises(ValueError, match="Fixed"):
        LignaxQSpecCodec(fixed_spec)

    filter_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("nf4"),
            scales=(lignax.ScaleLevel(lignax.Tensor()),),
            row_ndim=3,
        ),
        range=lignax.absmax,
    )
    with pytest.raises(ValueError, match="row_ndim=1"):
        LignaxQSpecCodec(filter_spec, packed=True)

    # Lignax grids may span zero without representing it. Starting Adam
    # with a negative nearest level would make its first variance invalid.
    nonzero = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.CodebookFormat("midrise", (-1.0, -0.25, 0.25, 1.0)),
            scales=(lignax.ScaleLevel(lignax.Tensor()),),
        ),
        range=lignax.absmax,
    )
    with pytest.raises(ValueError, match="mu_spec.*exact zero"):
        LignaxQSpecCodec(nonzero)
    with pytest.raises(ValueError, match="nu_spec.*exact zero"):
        LignaxQSpecCodec(lignax.presets.nf4, nonzero)

    # Emits stateless UserWarning when nu_spec is None and mu_spec is signed.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LignaxQSpecCodec(lignax.presets.w8_per_channel)
        LignaxQSpecCodec(lignax.presets.w8_per_channel)
    assert len(caught) == 2
    assert all(issubclass(w.category, UserWarning) for w in caught)

    # No warning when explicit unsigned nu_spec is supplied.
    unsigned_nu = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.IntFormat(bits=8, signed=False),
            scales=(
                lignax.ScaleLevel(lignax.Channel((-1,)), "float32", symmetric=False),
            ),
        ),
        range=lignax.minmax,
    )
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        codec = LignaxQSpecCodec(lignax.presets.w8_per_channel, unsigned_nu)
    assert not caught_ok
    exported = codec.to_dict()
    assert exported["codec_id"] == "lignax_qspec"
    for role in ("mu_spec", "nu_spec"):
        exported[role]["encoding"].clear()
        assert codec.to_dict()[role]["encoding"]
    # Hashable as frozen dataclass and inside StateQuantizationConfig.
    assert isinstance(hash(codec), int)
    assert isinstance(
        hash(axft.StateQuantizationConfig(enabled=True, codec=codec)), int
    )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "preset_name",
    ["w8_per_channel", "mxfp8", "mxfp4", "nvfp4", "nvfp4_2d", "nf4"],
)
def test_lignax_codec_presets_init_roundtrip_nonfinite_and_checkpoint(
    tmp_path, preset_name, packed
):
    spec = getattr(lignax.presets, preset_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        codec = LignaxQSpecCodec(spec, min_size=64, packed=packed)

    param = jnp.linspace(-0.5, 0.5, 64 * 64, dtype=jnp.float32).reshape(64, 64)
    init_mu = codec.init_leaf(param, role="mu")
    init_nu = codec.init_leaf(param, role="nu")
    for role, leaf in (("mu", init_mu), ("nu", init_nu)):
        assert isinstance(leaf, EncodedStateLeaf)
        np.testing.assert_array_equal(
            codec.decode_leaf(leaf, role=role), np.zeros(param.shape, dtype=np.float32)
        )
    if preset_name == "nf4":
        assert init_mu.metadata()["zero_code"] == 7

    # Logical bytes use dtype.itemsize. A native 4-bit device buffer can be smaller.
    if spec.encoding.format.bits == 4:
        expected_val_bytes = (64 * 32) if packed else (64 * 64)
        assert init_mu.buffers[0].nbytes == expected_val_bytes

    # Non-finite input poisons scales cleanly even on e8m0/fp8/fp4.
    bad = param.at[0, 0].set(jnp.nan).at[1, 0].set(jnp.inf)
    enc_bad = jax.jit(lambda x: codec.encode_leaf(x, init_mu, role="mu"))(bad)
    assert isinstance(enc_bad, EncodedStateLeaf)
    assert not bool(jnp.all(jnp.isfinite(enc_bad.buffers[1])))

    # End-to-end AdamW + array checkpoint roundtrip (verifying ml_dtypes NPY serialization).
    plan = TinyPlan(
        trainable={"w": param, "bias": jnp.ones((64,), dtype=jnp.float32)},
        labels={"w": "backbone_decay", "bias": "bias_no_decay"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "bias_no_decay": TinyGroup(
                "bias_no_decay", "bias", 0, 1.0, False, ("bias",)
            ),
        },
        frozen={"w": None, "bias": None},
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=4,
        state_quantization=axft.StateQuantizationConfig(enabled=True, codec=codec),
    )
    state = bundle.init(plan.trainable)
    est = axft.estimate_optimizer_state_memory(plan, bundle)
    assert (
        bundle.report.estimated_state_bytes
        == est.total_bytes
        == tree_state_nbytes(state)
    )
    measured = axft.optimizer_state_memory_summary(bundle, state)
    assert measured.total_bytes == est.total_bytes
    assert measured.bytes_by_addressable_device == {
        str(param.device): sum(
            v.on_device_size_in_bytes() for v in jax.tree.leaves(state)
        )
    }

    grads = ones_like_trainable(plan.trainable)
    updates, state = jax.jit(bundle.update)(grads, state, plan.trainable)
    assert jnp.all(jnp.isfinite(updates["w"]))

    ckpt_dir = tmp_path / f"lignax_{preset_name}_{packed}"
    ckpt = axft.make_state_checkpoint(
        bundle, state, model_checkpoint_id=f"lignax-{preset_name}"
    )
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=1024 * 1024,
        max_arrays=128,
        max_shards=128,
        max_array_bytes=16 * 1024 * 1024,
        max_total_bytes=64 * 1024 * 1024,
    )
    axft.save_array_state_checkpoint(ckpt_dir, ckpt, limits=limits)
    restored = axft.load_array_state_checkpoint(
        ckpt_dir,
        bundle,
        template=ckpt,
        model_checkpoint_id=f"lignax-{preset_name}",
        limits=limits,
    )

    restored_leaf = find_adam_mu(restored.state)["w"]
    orig_leaf = find_adam_mu(state)["w"]
    assert isinstance(restored_leaf, EncodedStateLeaf)
    for b_got, b_exp in zip(restored_leaf.buffers, orig_leaf.buffers, strict=True):
        np.testing.assert_array_equal(
            np.asarray(b_got).view(np.uint8), np.asarray(b_exp).view(np.uint8)
        )


def test_lignax_codec_asymmetric_zero_point_stochastic_and_odd_packed_tail():
    # Asymmetric minmax uint8 with zero_point and stochastic rounding.
    asym_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.IntFormat(bits=8, signed=False),
            scales=(
                lignax.ScaleLevel(lignax.Channel((-1,)), "float32", symmetric=False),
            ),
        ),
        range=lignax.minmax,
        rounding="stochastic",
    )
    codec = LignaxQSpecCodec(asym_spec, asym_spec, min_size=16)
    assert codec.needs_prng_key("mu") is True
    x = jnp.linspace(-1.0, 2.0, 64, dtype=jnp.float32).reshape(4, 16)
    tpl = codec.init_leaf(x, role="mu")
    assert isinstance(tpl, EncodedStateLeaf)
    assert tpl.metadata()["has_zero_point"] is True
    assert len(tpl.buffers) == 3  # (values, scale, zero_point)
    np.testing.assert_array_equal(codec.decode_leaf(tpl, role="mu"), 0.0)

    tx = auxinax.adamw(1e-2, mu_dtype=codec)
    s = tx.init({"w": x})
    u, s2 = jax.jit(tx.update)({"w": jnp.ones_like(x) * 0.1}, s, {"w": x})
    assert jnp.all(jnp.isfinite(u["w"]))
    assert not jnp.array_equal(s2[0].key, s[0].key)

    # Odd trailing axis with NF4 packed=True (pad_last == 1 -> trailing pad lane must be 0!).
    odd_nf4_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("nf4"),
            scales=(
                lignax.ScaleLevel(lignax.Channel((-1,)), "float32", symmetric=True),
            ),
        ),
        range=lignax.absmax,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        odd_codec = LignaxQSpecCodec(odd_nf4_spec, min_size=1, packed=True)
    odd_x = jnp.zeros((4, 5), dtype=jnp.float32)
    odd_init = odd_codec.init_leaf(odd_x, role="mu")
    assert isinstance(odd_init, EncodedStateLeaf)
    assert odd_init.metadata()["pad_last"] == 1
    # High nibble of last packed byte must be 0 (not 7)!
    last_bytes = np.asarray(odd_init.buffers[0][:, -1])
    np.testing.assert_array_equal(last_bytes, np.full((4,), 0x07, dtype=np.uint8))
    np.testing.assert_array_equal(
        np.asarray(odd_codec.decode_leaf(odd_init, role="mu")),
        np.zeros((4, 5), dtype=np.float32),
    )

    # Incompatible shape and forbidden_axes fall back cleanly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mx_codec = LignaxQSpecCodec(lignax.presets.mxfp8, min_size=1)
    assert (
        mx_codec.inspect_leaf(jnp.ones((4, 30), jnp.float32), role="mu").fallback_reason
        == "incompatible_shape"
    )
    assert (
        mx_codec.inspect_leaf(
            jnp.ones((4, 32), jnp.float32), role="mu", forbidden_axes=(1,)
        ).fallback_reason
        == "incompatible_shape"
    )

    # codec_state_health: packed odd NF4 zero-initialized leaf reports 1.0 all-zero groups,
    # and Block(-2, 32) column-split leaf reports exact per-axis 0.75 all-zero groups.
    h_odd = jax.jit(axft.codec_state_health)({"m": odd_init})
    assert float(h_odd["all_zero_group_fraction"]) == 1.0

    b_col_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Block(-2, 32), "float32", True),),
        ),
        range=lignax.absmax,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c_col = LignaxQSpecCodec(b_col_spec, min_size=0)
    x_col = jnp.zeros((64, 64), dtype=jnp.float32).at[:, :16].set(1.0)
    enc_col = c_col.encode_leaf(x_col, c_col.init_leaf(x_col, role="mu"), role="mu")
    h_col = jax.jit(axft.codec_state_health)({"m": enc_col})
    np.testing.assert_allclose(float(h_col["all_zero_group_fraction"]), 0.75)


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
def test_lignax_codec_explicit_multidevice_halo_and_packed_sharding():
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:4]), ("x",), axis_types=(AxisType.Explicit,))
    nf4_ch = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("nf4"),
            scales=(lignax.ScaleLevel(lignax.Channel((-1,)), "float32", True),),
        ),
        range=lignax.absmax,
    )
    with jax.set_mesh(mesh):
        for spec, packed, shape, pspec in (
            (lignax.presets.mxfp8, False, (64, 64), P(None, "x")),
            (nf4_ch, True, (64, 65), P("x", None)),
            (lignax.presets.nf4, True, (64, 64), P(None, "x")),
            (nf4_ch, True, (64, 68), P(None, "x")),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                codec = LignaxQSpecCodec(spec, min_size=0, packed=packed)
            x = jax.device_put(
                jnp.linspace(-0.5, 0.5, int(np.prod(shape)), dtype=jnp.float32).reshape(
                    shape
                ),
                NamedSharding(mesh, pspec),
            )
            tx = auxinax.adamw(1e-2, mu_dtype=codec)
            st = jax.jit(tx.init)({"w": x})
            u, st2 = jax.jit(tx.update)({"w": jnp.ones_like(x) * 0.1}, st, {"w": x})
            assert jnp.all(jnp.isfinite(u["w"]))
            assert u["w"].sharding == x.sharding
            health = jax.jit(axft.codec_state_health)(st2)
            assert int(health["nonfinite_scale_count"]) == 0


@pytest.mark.integration
@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
@pytest.mark.parametrize("storage", ["fp32", "companded", "nf4"])
def test_adapter_moments_resume_on_different_mesh(tmp_path, storage):
    import equinox as eqx
    import meristax.finetune as mxft
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from ..finetune.helpers import ARRAY_LIMITS

    model = eqx.nn.MLP(256, 64, 256, 0, key=jax.random.key(42))
    target = mxft.TargetSpec(predicate=mxft.is_linear)
    model = mxft.apply_lora(
        model, mxft.LoRAConfig(target=target, rank=32), key=jax.random.key(0)
    )
    plan = mxft.prepare_finetune(
        model, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
    )
    nf4 = lignax.presets.make_nf4(block_size=64)
    codec = LignaxQSpecCodec(nf4, nf4, packed=True) if storage == "nf4" else "companded"
    policy = axft.StateQuantizationConfig(enabled=storage != "fp32", codec=codec)
    bundle = axft.adamw_from_plan(
        plan, total_steps=6, schedule="constant", state_quantization=policy
    )

    def loss(model, model_state, key, factor):
        # Both adapter factors receive deterministic gradients even at zero B.
        layer = model.layers[0]
        return factor * (jnp.sum(layer.lora_A) - jnp.sum(layer.lora_B)), model_state

    step = eqx.filter_jit(axft.make_finetune_update_step(loss, bundle))

    def place(params, count):
        mesh = Mesh(np.array(jax.local_devices()[:count]), ("x",))
        spec = P("x", None) if count == 2 else P(None, "x")
        return jax.tree.map(
            lambda x: jax.device_put(x, NamedSharding(mesh, spec)), params
        )

    params = place(plan.trainable, 2)
    state = axft.init_finetune_step_state(bundle, params)
    a_bytes = {
        "fp32": 32 * 256 * 4,
        "companded": 32 * 256 + 32 * 8 * 2,
        "nf4": 32 * 128 + 32 * 4 * 4,
    }
    # B is below the codec threshold. The Adam key, five scalar counters
    # and two guard flags are replicated separately from the moments.
    moment_bytes = 2 * (a_bytes[storage] + 64 * 32 * 4)
    assert tree_state_nbytes(state.optimizer_state) == moment_bytes + 8 + 5 * 4 + 2
    assert params.layers[0].base.weight is None
    for factor in (0.0, 0.125, -10.0, 1e-8):
        params, state, info = step(params, state, plan.frozen, jnp.float32(factor))
        assert info.update_applied

    def checkpoint(state):
        return axft.make_step_state_checkpoint(
            bundle, state, model_checkpoint_id="lora"
        )

    path = tmp_path / "adapter.axarr"
    axft.save_array_state_checkpoint(path, checkpoint(state), limits=ARRAY_LIMITS)
    expected, expected_state, _ = step(params, state, plan.frozen, jnp.float32(0.5))
    for count in (2, 4):
        target = place(params, count)
        template = checkpoint(axft.init_finetune_step_state(bundle, target))
        loaded = axft.load_array_state_checkpoint(
            path,
            bundle,
            template=template,
            model_checkpoint_id="lora",
            applied_updates=4,
            limits=ARRAY_LIMITS,
        )
        restored = axft.step_state_from_checkpoint(loaded)
        # A compiled update can silently repartition a misplaced moment.
        for value, saved, expected_leaf in zip(
            jax.tree.leaves(restored.optimizer_state),
            jax.tree.leaves(state.optimizer_state),
            jax.tree.leaves(template.state),
            strict=True,
        ):
            assert value.sharding == expected_leaf.sharding
            np.testing.assert_array_equal(np.asarray(value), np.asarray(saved))
        actual, actual_state, _ = step(target, restored, plan.frozen, jnp.float32(0.5))
        for lhs, rhs in zip(
            jax.tree.leaves((actual, actual_state)),
            jax.tree.leaves((expected, expected_state)),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(lhs), np.asarray(rhs))

    if storage == "nf4":
        with pytest.raises(ValueError, match="lignax_qspec"):
            axft.StateQuantizationConfig.from_dict(policy.to_dict())
        mismatch = axft.adamw_from_plan(
            plan,
            total_steps=6,
            schedule="constant",
            state_quantization=axft.StateQuantizationConfig(
                enabled=True, codec=LignaxQSpecCodec(nf4, nf4, packed=False)
            ),
        )
        with pytest.raises(axft.OptimizerStateRestoreError, match="mismatch"):
            axft.load_array_state_checkpoint(
                path,
                mismatch,
                template=template,
                model_checkpoint_id="lora",
                limits=ARRAY_LIMITS,
            )
        mesh = Mesh(np.array(jax.local_devices()[:4]), ("x",))
        invalid = lignax.quantize(jnp.ones((32, 128)), nf4).pack()
        with pytest.raises(ValueError, match="non-divisible shard width"):
            lignax.validate_sharding(invalid, P(None, "x"), mesh=mesh)
