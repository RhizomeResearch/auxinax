"""Collective and sharding checks for forced multi-device CPU CI."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import auxinax.finetune as axft
from auxinax import adamw, apply_updates
from auxinax.finetune.transforms import always_skip_nonfinite, clip_by_global_norm
from auxinax.optim.sam import global_l2_norm, sam_perturbation
from tests.finetune.helpers import TinyGroup, TinyPlan, find_adam_mu

pytestmark = pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="requires XLA_FLAGS=--xla_force_host_platform_device_count=4",
)


def test_blockwise_moments_keep_complete_shards_through_resumed_updates():
    from auxinax.optim.adam8 import scale_by_adam8

    devices = jax.devices()
    n = len(devices)
    mesh = Mesh(np.asarray(devices), ("d",), axis_types=(AxisType.Explicit,))
    # Two rows per block, a block across columns, and a padded tail.
    cases = (
        ((4 * n, 32), P("d", None), P("d", None), P("d")),
        ((2, 4, 64), P(None, None, "d"), P(None, "d"), P()),
        ((n, 19), P("d", None), P(), P()),
    )
    tx = scale_by_adam8(
        min_size=1, block_size=64, stochastic_rounding=True, key=jax.random.key(42)
    )
    step = jax.jit(tx.update)
    for shape, param_spec, codes_spec, scale_spec in cases:
        g = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) % 17 - 8
        _, first = step(g, tx.init(g))
        expected, state = step(-g, first)
        with jax.set_mesh(mesh):
            sharding = NamedSharding(mesh, param_spec)
            grads = jax.device_put(g, sharding)
            template = jax.jit(tx.init)(grads)
            restored = jax.tree.map(
                lambda x, t: jax.device_put(x, t.sharding), first, template
            )
            actual, updated = step(-grads, restored)
            assert actual.sharding.is_equivalent_to(sharding, len(shape))
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
            for moments in (template.mu, template.nu, updated.mu, updated.nu):
                codes, scales = moments.buffers
                assert codes.sharding.is_equivalent_to(
                    NamedSharding(mesh, codes_spec), 2
                )
                assert scales.sharding.is_equivalent_to(
                    NamedSharding(mesh, scale_spec), 1
                )
            for got, want in ((updated.mu, state.mu), (updated.nu, state.nu)):
                np.testing.assert_array_equal(got.buffers[0], want.buffers[0])
                np.testing.assert_allclose(got.buffers[1], want.buffers[1], rtol=2e-6)


def test_collective_norm_clipping_and_sam_use_all_devices():
    device_count = jax.local_device_count()
    values = jnp.arange(1, device_count * 2 + 1, dtype=jnp.float32).reshape(
        device_count, 2
    )
    expected_norm = np.linalg.norm(np.asarray(values))

    @partial(jax.pmap, axis_name="devices")
    def distributed_norm(local_values):
        return global_l2_norm({"w": local_values}, axis_name="devices")

    @partial(jax.pmap, axis_name="devices")
    def distributed_clip(local_values):
        tx = clip_by_global_norm(1.0, axis_name="devices")
        clipped, _ = tx.update({"w": local_values}, tx.init(None))
        return clipped["w"]

    @partial(jax.pmap, axis_name="devices")
    def distributed_sam(local_values):
        perturbation, perturbation_norm = sam_perturbation(
            {"w": local_values},
            rho=0.5,
            axis_name="devices",
        )
        return perturbation["w"], perturbation_norm

    norms = distributed_norm(values)
    clipped = distributed_clip(values)
    perturbation, perturbation_norms = distributed_sam(values)

    np.testing.assert_allclose(norms, expected_norm, rtol=1e-6)
    np.testing.assert_allclose(clipped, values / expected_norm, rtol=1e-6)
    np.testing.assert_allclose(
        perturbation,
        values * (0.5 / expected_norm),
        rtol=1e-6,
    )
    np.testing.assert_allclose(perturbation_norms, 0.5, rtol=1e-6)


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
def test_adamw_state_and_updates_preserve_multi_device_sharding(dtype):
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    sharding = NamedSharding(mesh, P("data", None))
    shape = (jax.local_device_count() * 2, 2)
    params = {"w": jax.device_put(jnp.ones(shape, dtype=dtype), sharding)}
    grads = {"w": jax.device_put(jnp.full(shape, 0.25, dtype=jnp.float32), sharding)}

    tx = adamw(learning_rate=1e-2)
    state = tx.init(params)
    moment_leaves = [
        leaf
        for leaf in jax.tree.leaves(state)
        if hasattr(leaf, "shape") and leaf.shape == params["w"].shape
    ]

    assert len(moment_leaves) >= 2
    assert all(
        leaf.sharding.is_equivalent_to(sharding, leaf.ndim) for leaf in moment_leaves
    )

    updates, state = tx.update(grads, state, params)
    updated = apply_updates(params, updates, stochastic=False)

    assert updates["w"].sharding.is_equivalent_to(sharding, updates["w"].ndim)
    assert updated["w"].sharding.is_equivalent_to(sharding, updated["w"].ndim)
    assert all(
        leaf.sharding.is_equivalent_to(sharding, leaf.ndim)
        for leaf in jax.tree.leaves(state)
        if hasattr(leaf, "shape") and leaf.shape == params["w"].shape
    )


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
def test_nonfinite_guard_preserves_multi_device_sharding(dtype):
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    sharding = NamedSharding(mesh, P("data", None))
    shape = (jax.local_device_count() * 2, 2)
    params = {"w": jax.device_put(jnp.ones(shape, dtype=dtype), sharding)}
    grads = {"w": jax.device_put(jnp.full(shape, 0.25, dtype=dtype), sharding)}
    nan_grads = {"w": jax.device_put(jnp.full(shape, jnp.nan, dtype=dtype), sharding)}
    tx = always_skip_nonfinite(adamw(learning_rate=1e-2), alert_threshold=1)
    state = tx.init(params)
    update = jax.jit(tx.update)

    for batch, expected_finite in ((grads, True), (nan_grads, False)):
        updates, next_state = update(batch, state, params)

        assert updates["w"].sharding.is_equivalent_to(sharding, len(shape))
        moments = [
            leaf
            for leaf in jax.tree.leaves(next_state.inner_state)
            if hasattr(leaf, "shape") and leaf.shape == shape
        ]
        assert moments
        assert all(
            leaf.sharding.is_equivalent_to(sharding, len(shape)) for leaf in moments
        )
        assert bool(next_state.last_finite) is expected_finite
        assert bool(jnp.all(updates["w"] != 0.0)) is expected_finite


def test_discarded_accumulation_preserves_sharding_and_recovers():
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    sharding = NamedSharding(mesh, P("data"))
    params = {
        "w": jax.device_put(
            jnp.ones((jax.local_device_count() * 2,), dtype=jnp.float32),
            sharding,
        )
    }
    plan = TinyPlan(
        trainable=params,
        labels={"w": "head"},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, False)},
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=8,
        schedule="constant",
        clip_global_norm=None,
        accumulation_steps=2,
    )
    state = bundle.init(params)
    update = jax.jit(bundle.update_with_status)
    bad = {"w": jax.device_put(jnp.full(params["w"].shape, jnp.nan), sharding)}
    for _ in range(2):
        _, state, status = update(bad, state, params)
    assert bool(status.window_discarded)
    assert state.acc_grads["w"].sharding.is_equivalent_to(sharding, 1)
    assert bool(jnp.all(jnp.isfinite(state.acc_grads["w"])))

    good = {"w": jax.device_put(jnp.ones(params["w"].shape), sharding)}
    for _ in range(2):
        updates, state, status = update(good, state, params)
    assert bool(status.update_applied)
    assert updates["w"].sharding.is_equivalent_to(sharding, 1)


@pytest.mark.parametrize("spec", [P("devices", None), P(None, "devices"), P()])
@pytest.mark.parametrize("block_size", [8, 32])
def test_quantized_zero_initialization_preserves_derived_sharding(spec, block_size):
    from auxinax import Blockwise8Codec
    from auxinax.utils import zeros_like_preserving_sharding

    mesh = Mesh(np.asarray(jax.devices()), ("devices",))
    sharding = NamedSharding(mesh, spec)
    params = jax.device_put(jnp.ones((8, 8), dtype=jnp.bfloat16), sharding)
    codec = Blockwise8Codec(
        block_size=block_size,
        min_size=0,
        scale_dtype=jnp.float32,
        fallback_dtype=jnp.float32,
        quantizer="dynamic",
    )

    def initialize(param):
        return codec.init_leaf(param, role="mu")

    def reference(param):
        tpl = codec.init_leaf(param, role="mu")
        return codec.encode_leaf(
            zeros_like_preserving_sharding(param, jnp.float32), tpl, role="mu"
        )

    for init, ref in (
        (initialize, reference),
        (jax.jit(initialize), jax.jit(reference)),
    ):
        actual, expected = init(params), ref(params)
        assert jax.tree.structure(actual) == jax.tree.structure(expected)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_array_equal(a, b)
            assert a.dtype == b.dtype
            assert a.sharding.is_equivalent_to(b.sharding, b.ndim)


@pytest.mark.parametrize("axis_type", [AxisType.Auto, AxisType.Explicit])
def test_companded_and_split_multidevice_spmd_and_cross_mesh_restore(
    tmp_path, axis_type
):
    """Verify CompandedCodec (divisible + halo) and Split master parity across meshes."""
    from auxinax import CompandedCodec
    from auxinax.optim.codecs import EncodedStateLeaf

    # An even mesh fits both whole and half groups per shard at group_size=32.
    devices = jax.devices()[: 2 * (jax.device_count() // 2)]
    mesh = Mesh(np.asarray(devices), ("devices",), axis_types=(axis_type,))
    mesh_1 = Mesh(np.asarray(devices[:1]), ("devices",))

    def matrix(amplitude, shard_width):
        width = shard_width * len(devices)
        return jnp.linspace(
            -amplitude, amplitude, 64 * width, dtype=jnp.float32
        ).reshape(64, width)

    w_div_f32, w_halo_f32 = matrix(0.5, 32), matrix(0.4, 16)
    g_div, g_halo = matrix(0.1, 32), matrix(0.1, 16)

    vis1, res1 = axft.split_bf16_params({"div": w_div_f32, "halo": w_halo_f32})
    sh_col = NamedSharding(mesh, P(None, "devices"))
    vis_sh = {k: jax.device_put(v, sh_col) for k, v in vis1.items()}
    res_sh = {k: jax.device_put(v, sh_col) for k, v in res1.items()}
    grads_sh = {
        "div": jax.device_put(g_div, sh_col),
        "halo": jax.device_put(g_halo, sh_col),
    }

    def _make_plan(trainable):
        return TinyPlan(
            trainable=trainable,
            labels={"div": "backbone", "halo": "backbone"},
            group_specs={
                "backbone": TinyGroup("backbone", "backbone", 0, 1.0, True, ())
            },
            frozen={"div": None, "halo": None},
        )

    sq = axft.StateQuantizationConfig(
        enabled=True, codec=CompandedCodec(group_size=32, min_size=64)
    )
    prec = axft.bf16_split_master_precision(stochastic_rounding=False)
    b1 = axft.adamw_from_plan(
        _make_plan(vis1),
        total_steps=4,
        schedule="constant",
        clip_global_norm=None,
        precision=prec,
        state_quantization=sq,
    )
    b_sh = axft.adamw_from_plan(
        _make_plan(vis_sh),
        total_steps=4,
        schedule="constant",
        clip_global_norm=None,
        precision=prec,
        state_quantization=sq,
    )
    # Report the half-group per shard (16 % 32 != 0),
    # including when CompandedCodec is paired only on the second moment (nu).
    assert any("halo" in w for w in b_sh.report.warnings)
    from auxinax import PairedStateCodec, SplitCodec

    b_sh_paired = axft.adamw_from_plan(
        _make_plan(vis_sh),
        total_steps=4,
        schedule="constant",
        clip_global_norm=None,
        precision=prec,
        state_quantization=axft.StateQuantizationConfig(
            enabled=True,
            codec=PairedStateCodec(
                SplitCodec(min_size=0), CompandedCodec(group_size=32, min_size=64)
            ),
        ),
    )
    assert any("halo" in w for w in b_sh_paired.report.warnings)

    s1 = jax.jit(b1.init)(vis1)
    with jax.set_mesh(mesh):
        s_sh = b_sh.init(vis_sh)
        if axis_type == AxisType.Explicit:
            compiled = jax.jit(b_sh.init)(vis_sh)
            for eager, traced in zip(
                jax.tree.leaves(find_adam_mu(s_sh)),
                jax.tree.leaves(find_adam_mu(compiled)),
                strict=True,
            ):
                assert eager.sharding.is_equivalent_to(traced.sharding, eager.ndim)
    mu_sh = find_adam_mu(s_sh)
    div_mu = mu_sh["div"]
    halo_mu = mu_sh["halo"]
    assert isinstance(div_mu, EncodedStateLeaf) and isinstance(
        halo_mu, EncodedStateLeaf
    )
    assert div_mu.buffers[0].sharding.is_equivalent_to(sh_col, 2)
    assert div_mu.buffers[1].sharding.is_equivalent_to(sh_col, 2)
    assert halo_mu.buffers[0].sharding.is_equivalent_to(sh_col, 2)
    assert halo_mu.buffers[1].sharding.is_equivalent_to(
        NamedSharding(mesh, P(None, None)), 2
    )
    # Diagnostics distinguishes mixed_placement and conserves bytes across buckets.
    summary_sh = axft.optimizer_state_memory_summary(b_sh, s_sh)
    assert (
        summary_sh.replicated_bytes
        + summary_sh.globally_sharded_bytes
        + summary_sh.unsharded_bytes
        == summary_sh.total_bytes
    )
    halo_summary = next(
        leaf
        for leaf in summary_sh.leaves
        if leaf.category == "first_moment" and leaf.path.endswith("key:halo")
    )
    assert halo_summary.placement == "mixed_placement"

    # Compare sharded updates with the single-device reference.
    u1, s1 = jax.jit(b1.update)(
        {"div": g_div, "halo": g_halo}, s1, vis1, master_residuals=res1
    )
    v1_next, r1_next = jax.jit(b1.apply_split_updates)(vis1, res1, u1)
    with jax.set_mesh(mesh):
        u_sh, s_sh = jax.jit(b_sh.update)(
            grads_sh, s_sh, vis_sh, master_residuals=res_sh
        )
        v_sh_next, r_sh_next = jax.jit(b_sh.apply_split_updates)(vis_sh, res_sh, u_sh)
        # codec_state_health works under jit even on Explicit halo leaves.
        health_sh = jax.jit(axft.codec_state_health)(s_sh, master_residuals=r_sh_next)
        assert int(health_sh["nonfinite_scale_count"]) == 0
        assert int(health_sh["nonfinite_value_count"]) == 0
    # Atomic host offload preserves mixed per-child shardings on halo EncodedStateLeaf.
    offload_policy = axft.StateOffloadPolicy(enabled=True, target="host", min_bytes=64)
    offloaded_sh = axft.offload_optimizer_state(s_sh, policy=offload_policy)
    restored_off_sh = axft.restore_offloaded_optimizer_state(
        offloaded_sh, policy=offload_policy, reference=s_sh
    )
    halo_restored = find_adam_mu(restored_off_sh)["halo"]
    assert isinstance(halo_restored, EncodedStateLeaf)
    assert halo_restored.buffers[0].sharding.is_equivalent_to(sh_col, 2)
    assert halo_restored.buffers[1].sharding.is_equivalent_to(
        NamedSharding(mesh, P(None, None)), 2
    )
    for key_name in ("div", "halo"):
        np.testing.assert_allclose(
            np.asarray(axft.reconstruct_split_params(v_sh_next, r_sh_next)[key_name]),
            np.asarray(axft.reconstruct_split_params(v1_next, r1_next)[key_name]),
            rtol=1e-5,
            atol=1e-6,
        )

    # Restore the sharded checkpoint on a single device.
    ckpt_dir = tmp_path / f"cross_mesh_companded_split_{axis_type.name}"
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=1024 * 1024,
        max_arrays=128,
        max_shards=128,
        max_array_bytes=16 * 1024 * 1024,
        max_total_bytes=64 * 1024 * 1024,
    )
    ckpt_sh = axft.make_state_checkpoint(
        b_sh, s_sh, model_checkpoint_id="cross-mesh", master_params=r_sh_next
    )
    axft.save_array_state_checkpoint(ckpt_dir, ckpt_sh, limits=limits)
    sh_1 = NamedSharding(mesh_1, P(None, None))
    vis1_tpl = {k: jax.device_put(v, sh_1) for k, v in vis1.items()}
    res1_tpl = {k: jax.device_put(v, sh_1) for k, v in res1.items()}
    s1_tpl = b1.init(vis1_tpl)
    ckpt1_tpl = axft.make_state_checkpoint(
        b1, s1_tpl, model_checkpoint_id="cross-mesh", master_params=res1_tpl
    )
    restored = axft.load_array_state_checkpoint(
        ckpt_dir,
        b1,
        template=ckpt1_tpl,
        model_checkpoint_id="cross-mesh",
        limits=limits,
    )
    np.testing.assert_array_equal(
        np.asarray(restored.master_params["div"]), np.asarray(r_sh_next["div"])
    )
    np.testing.assert_array_equal(
        np.asarray(find_adam_mu(restored.state)["div"].buffers[0]),
        np.asarray(find_adam_mu(s_sh)["div"].buffers[0]),
    )
    # Verify next compiled update succeeds on restored cross-mesh checkpoint.
    u_after, _ = jax.jit(b1.update)(
        {"div": g_div, "halo": g_halo},
        restored.state,
        vis1_tpl,
        master_residuals=restored.master_params,
    )
    assert jnp.all(jnp.isfinite(u_after["div"]))


@pytest.mark.parametrize("declared_axis", [False, True])
def test_rejected_master_steps_keep_collective_participation(declared_axis):
    import auxinax.finetune as axft
    from auxinax.finetune.step import _commit_update, _unscale_gradients
    from tests.finetune.helpers import tiny_plan

    def update(grads, state, params=None):
        total = jax.lax.psum(grads["w"], "devices")
        return {"w": -0.1 * total}, state + 1

    bundle = axft.adamw_from_plan(tiny_plan(), total_steps=10)
    bundle = replace(
        bundle,
        tx=optax.GradientTransformation(lambda _: jnp.array(0), update),
        gradient_policy=axft.GradientPolicy(
            axis_name="devices" if declared_axis else None, nonfinite="none"
        ),
    )

    @partial(jax.pmap, axis_name="devices")
    def apply(local_grad):
        grads, finite = _unscale_gradients(
            bundle, {"w": local_grad}, jnp.array(1.0), jnp.array(1.0)
        )
        commit = _commit_update(
            bundle,
            {"w": jnp.ones(2, dtype=jnp.bfloat16)},
            {"w": jnp.ones(2)},
            jnp.array(0),
            grads,
            finite,
            sr_key=None,
        )
        return commit.master, commit.opt_state, commit.accepted

    count = jax.local_device_count()
    grads = jnp.ones((count, 2)).at[0].set(jnp.nan)
    master, state, accepted = apply(grads)
    if declared_axis:
        # Partition participants agree, so one overflow rejects every replica.
        np.testing.assert_array_equal(master["w"], np.ones(grads.shape))
        np.testing.assert_array_equal(state, [0] * count)
        np.testing.assert_array_equal(accepted, [False] * count)
        return
    expected = np.full(grads.shape, 1.0 - 0.1 * (count - 1))
    expected[0] = 1.0
    np.testing.assert_allclose(master["w"], expected, rtol=1e-6)
    np.testing.assert_array_equal(state, [0] + [1] * (count - 1))
    np.testing.assert_array_equal(accepted, [False] + [True] * (count - 1))


def test_accumulated_loss_bundle_window_is_skipped_on_every_partition():
    plan = TinyPlan(
        trainable={"w": jnp.ones(2)},
        labels={"w": "head"},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, False)},
    )
    bundle = axft.adamw_from_plan(
        plan, total_steps=8, schedule="constant", clip_global_norm=None
    )
    bundle = replace(
        bundle, gradient_policy=replace(bundle.gradient_policy, axis_name="devices")
    )
    accumulation = axft.AccumulationConfig(steps=2)

    def loss(params, value):
        return axft.LossBundle(
            loss_sum=jnp.sum((params["w"] - value) ** 2),
            normalizer=jnp.asarray(1.0),
            metrics_sums={},
            metric_normalizers={},
            new_model_state=None,
        )

    step = jax.pmap(
        axft.make_accumulating_loss_bundle_update_step(
            loss, bundle, accumulation=accumulation
        ),
        axis_name="devices",
    )
    count = jax.local_device_count()

    def replicate(tree):
        return jax.tree.map(lambda leaf: jnp.stack([leaf] * count), tree)

    params = replicate(plan.trainable)
    state = replicate(bundle.init(plan.trainable))
    window = replicate(axft.init_accumulation_state(plan.trainable, accumulation))
    # Only the first partition sees a nonfinite microbatch.
    values = jnp.zeros(count).at[0].set(jnp.nan)
    for microbatch in (values, jnp.zeros(count)):
        params, state, window, info = step(params, state, window, microbatch)

    np.testing.assert_array_equal(info.update_applied, [False] * count)
    np.testing.assert_array_equal(params["w"], np.ones((count, 2)))


def test_compiled_adam_init_accepts_parameters_created_before_the_mesh():
    from auxinax import scale_by_adam

    devices = np.asarray(jax.devices())
    mesh = Mesh(devices, ("model",), axis_types=(AxisType.Explicit,))
    sharding = NamedSharding(mesh, P("model", None))
    head = jnp.ones((2 * devices.size, 4), dtype=jnp.bfloat16)
    params = {"head": head, "body": jax.device_put(head, sharding)}
    tx = scale_by_adam()
    with jax.set_mesh(mesh):
        state = jax.jit(tx.init)(params)
    for moment in (state.mu, state.nu):
        assert moment["body"].sharding.is_equivalent_to(sharding, 2)
        assert moment["head"].shape == head.shape
        np.testing.assert_array_equal(moment["head"], 0)


def test_eager_bundle_init_places_parameter_state_like_parameters():
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    sharding = NamedSharding(mesh, P("data", None))
    params = {
        "w": jax.device_put(jnp.ones((jax.local_device_count() * 2, 2)), sharding)
    }
    plan = TinyPlan(
        trainable=params,
        labels={"w": "head"},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, True)},
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=4,
        schedule="constant",
        accumulation_steps=2,
        ema=axft.EMAConfig(enabled=True),
    )

    state = bundle.init(params)

    parameter_state = [
        leaf for leaf in jax.tree.leaves(state) if leaf.shape == params["w"].shape
    ]
    assert len(parameter_state) == 4  # Adam moments, accumulator, and EMA.
    assert all(
        leaf.sharding.is_equivalent_to(sharding, leaf.ndim) for leaf in parameter_state
    )


@pytest.mark.parametrize(
    "precision",
    [axft.bf16_mixed_precision(), axft.bf16_master_free_precision()],
    ids=["masters", "master_free_stochastic"],
)
def test_low_precision_finetune_step_preserves_parameter_sharding(precision):
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    sharding = NamedSharding(mesh, P("data", None))
    shape = (jax.local_device_count() * 2, 4)
    params = {"w": jax.device_put(jnp.ones(shape, dtype=jnp.bfloat16), sharding)}
    plan = TinyPlan(
        trainable=params,
        labels={"w": "head"},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, False)},
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=precision,
    )
    state = axft.init_finetune_step_state(bundle, params, rng_seed=0)

    def loss(model, model_state, key):
        del key
        return jnp.sum(model["w"].astype(jnp.float32) ** 2), model_state

    step = jax.jit(axft.make_finetune_update_step(loss, bundle))
    updated, state, info = step(params, state, plan.frozen)

    assert bool(info.update_applied)
    assert updated["w"].dtype == jnp.bfloat16
    assert updated["w"].sharding.is_equivalent_to(sharding, 2)
    if state.master_params is not None:
        assert state.master_params["w"].sharding.is_equivalent_to(sharding, 2)


@pytest.mark.parametrize(
    "name", ["soap", "shampoo", "galore", "apollo", "lora_fa", "lora_pro"]
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("axis_type", [AxisType.Auto, AxisType.Explicit])
def test_preconditioned_finetuning_matches_single_device_on_a_mesh(
    name, dtype, axis_type
):
    from tests.test_research_profiles import adapter_plan

    mesh = _matrix_mesh(axis_type)
    placement = NamedSharding(mesh, P("data", "model"))
    rng = np.random.default_rng(42)
    a = jnp.asarray(rng.normal(size=(4, 4)), dtype=dtype)
    b = jnp.asarray(rng.normal(size=(4, 4)), dtype=dtype)
    pairs = (axft.AdapterPair("a", "b", 2.0),)
    methods = {
        "soap": axft.SOAPConfig(precondition_frequency=2),
        "shampoo": axft.ShampooConfig(
            block_size=2, merge_dims=False, start_preconditioning_step=1
        ),
        "galore": axft.GaLoreConfig(
            rank=2, min_matrix_size=1, update_interval=2, canonicalize_basis=True
        ),
        "apollo": axft.APOLLOConfig(rank=2, projection_refresh_interval=2),
        "lora_fa": axft.LoRAFAConfig(pairs),
        "lora_pro": axft.LoRAProConfig(pairs),
    }
    precision = (
        axft.fp16_mixed_precision(static_loss_scale=16.0)
        if dtype == jnp.float16
        else axft.bf16_mixed_precision()
    )

    def run(a, b, *, explicit=False):
        plan = adapter_plan(a, b, freeze_a=name == "lora_fa")
        bundle = axft.compile_optimizer(
            plan,
            method=methods[name],
            precision=precision,
            gradient_policy=axft.GradientPolicy(clip_global_norm=1.0),
            sharding=axft.ShardingPolicy(
                mesh_axes=("data", "model"), parameter_axes=("model",)
            ),
        )
        p = plan.trainable
        init = partial(axft.init_finetune_step_state, bundle)
        state = jax.jit(init)(p) if explicit else init(p)

        def loss(params, model_state, key, target):
            left = a if params["a"] is None else params["a"]
            product = jnp.matmul(
                params["b"].astype(jnp.float32),
                left.astype(jnp.float32),
                out_sharding=P("data", "model") if explicit else None,
            )
            return jnp.mean((product - target) ** 2), model_state

        step = jax.jit(axft.make_finetune_update_step(loss, bundle))
        for target in (
            np.random.default_rng(16).normal(size=(4, 4, 4)).astype(np.float32)
        ):
            p, state, info = step(p, state, plan.frozen, target)
            assert bool(info.update_applied)
        return p, state.master_params

    expected = run(a, b)
    with jax.set_mesh(mesh):
        actual = run(
            jax.device_put(a, placement),
            jax.device_put(b, placement),
            explicit=axis_type == AxisType.Explicit,
        )
    for visible, masters in (actual, expected):
        # Close masters can straddle a BF16 rounding midpoint on different meshes.
        for weight, master in zip(
            jax.tree.leaves(visible), jax.tree.leaves(masters), strict=True
        ):
            assert weight.dtype == dtype and master.dtype == jnp.float32
            np.testing.assert_array_equal(weight, master.astype(dtype))
    for got in jax.tree.leaves(actual):
        assert got.sharding.is_equivalent_to(placement, got.ndim)
    for got, want in zip(
        jax.tree.leaves(actual[1]), jax.tree.leaves(expected[1]), strict=True
    ):
        np.testing.assert_allclose(
            got,
            want,
            atol=0.0005,
            rtol=0.002,
        )


@pytest.mark.parametrize("eps", [1e-8, 1e-4])
def test_soap_repeated_gradient_in_its_initial_eigenbasis(eps):
    import auxinax as ax

    mesh = Mesh(np.array(jax.local_devices()), ("model",))
    placement = NamedSharding(mesh, P("model", None))
    size = 2 * mesh.size
    grad = np.random.default_rng(42).normal(size=(size, 4)).astype(np.float16)
    tx = ax.soap(0.003, eps=eps, weight_decay=0.0)
    update = jax.jit(tx.update)

    def run(g):
        p = jnp.zeros_like(g, dtype=jnp.float32)
        state = tx.init(p)
        for _ in range(3):
            delta, state = update(g.astype(jnp.float32), state, p)
            p = ax.apply_updates(p, delta, stochastic=False)
        return p

    actual = run(jax.device_put(grad, placement))
    expected = run(jnp.asarray(grad))
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    # Identical batches can put off-diagonal coordinates below FP32 roundoff.
    # A larger epsilon bounds how much their reduction order affects the update.
    if eps == 1e-4:
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0.002)


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg"])
def test_magma_draws_one_mask_for_the_complete_sharded_block(impl):
    from auxinax.optim.magma import apply_magma_internal

    n = jax.local_device_count()
    g = jnp.arange(1, n * 2 + 1, dtype=jnp.float32).reshape(n, 2)
    m = jnp.ones_like(g).at[0].set(-3)

    def apply(g, m, key, axis_name):
        return apply_magma_internal(g, m, g, jnp.float32(0.5), key, axis_name=axis_name)

    mapped = jax.pmap(lambda g, m, k: apply(g, m, k, "shards"), axis_name="shards")
    for seed in range(5):
        keys = jax.random.split(jax.random.key(seed, impl=impl), n)
        expected, score = apply(g, m, keys[0], None)
        deltas, scores = mapped(g, m, keys)
        np.testing.assert_allclose(deltas, expected, rtol=2e-6)
        np.testing.assert_allclose(scores, score, rtol=1e-6)


def test_cautious_normalization_counts_all_parameter_shards():
    from auxinax import cautious_preconditioner

    count = jax.local_device_count()
    g = jnp.arange(2 * count, dtype=jnp.float32).reshape(count, 2) - 1
    inner = optax.GradientTransformation(
        optax.identity().init,
        lambda updates, state, params=None: (jnp.ones_like(updates), state),
    )
    local = cautious_preconditioner(inner, partition_axis_names="model")
    out = jax.pmap(lambda x: local.update(x, local.init(x))[0], axis_name="model")(g)
    np.testing.assert_allclose(out, jnp.where(g < 0, 0.0, g.size / (g.size - 1)))


def _matrix_mesh(axis_type):
    if jax.local_device_count() < 4:
        pytest.skip("requires a 2-by-2 device mesh")
    return Mesh(
        np.asarray(jax.local_devices()[:4]).reshape(2, 2),
        ("data", "model"),
        axis_types=(axis_type, axis_type),
    )


@pytest.fixture(params=("eager", "jit"))
def matrix_init(request):
    compiled = request.param == "jit"
    mesh = _matrix_mesh(AxisType.Explicit if compiled else AxisType.Auto)

    def initialize(tx, p):
        return jax.jit(tx.init)(p) if compiled else tx.init(p)

    with jax.set_mesh(mesh):
        yield mesh, initialize


def test_matrix_factor_storage_on_a_two_dimensional_mesh(matrix_init):
    import auxinax as ax

    mesh, initialize = matrix_init
    p = jax.device_put(jnp.eye(8), NamedSharding(mesh, P("data", "model")))
    soap = ax.soap(weight_decay=0)
    state = initialize(soap, p)
    for axis, m in zip(("data", "model"), state.leaves[0].statistics, strict=True):
        assert m.sharding.is_equivalent_to(NamedSharding(mesh, P(axis, None)), 2)
    shampoo = ax.shampoo(0.01, block_size=2, merge_dims=False)
    state = initialize(shampoo, p)
    for blocks in (*state.leaves[0].statistics, *state.leaves[0].roots):
        for factor in blocks:
            assert factor.sharding.is_equivalent_to(
                NamedSharding(mesh, P(("data", "model"), None, None)), 3
            )


@pytest.mark.parametrize("axis_type", [AxisType.Explicit, AxisType.Auto])
def test_kron_scanned_factors_and_refit_follow_the_parameter_mesh(axis_type):
    import auxinax as ax

    mesh = _matrix_mesh(axis_type)
    data = np.random.default_rng(42).standard_normal((4, 16, 8), dtype=np.float32)
    rows = NamedSharding(mesh, P("data", None, "model"))
    p = jax.device_put(data, rows)
    tx = ax.scale_by_kron(
        scanned_layers=True,
        preconditioner_update_probability=1.0,
        key=jax.random.key(42),
    )
    dense = jnp.asarray(data)
    step = jax.jit(tx.update)
    reference = tx.init(dense)
    with jax.set_mesh(mesh):
        state = jax.jit(tx.init)(p) if axis_type == AxisType.Explicit else tx.init(p)
    for gradient in (data, np.roll(data, 1, axis=1)):
        expected, reference = step(jnp.asarray(gradient), reference, dense)
        with jax.set_mesh(mesh):
            delta, state = step(jax.device_put(gradient, rows), state, p)
        for actual, control in zip(
            (delta, *state.Qs_preconditioners, *state.Ls_lipschitz),
            (expected, *reference.Qs_preconditioners, *reference.Ls_lipschitz),
            strict=True,
        ):
            np.testing.assert_allclose(actual, control, rtol=3e-5, atol=2e-6)
    for factor, spec in zip(
        state.Qs_preconditioners,
        (P("data", None), P("data", "model", None)),
        strict=True,
    ):
        assert factor.sharding.is_equivalent_to(NamedSharding(mesh, spec), factor.ndim)
    for estimate in state.Ls_lipschitz:
        assert estimate.sharding.is_equivalent_to(NamedSharding(mesh, P("data")), 1)


def test_projected_moments_follow_the_uncontracted_parameter_axis(matrix_init):
    from auxinax.optim.apollo import apollo_adamw
    from auxinax.optim.galore import galore_adamw
    from auxinax.optim.pion import scale_by_pion

    mesh, initialize = matrix_init
    p = jax.device_put(jnp.ones((8, 4)), NamedSharding(mesh, P("data", "model")))
    for mode, axes in (
        ("left", P(None, "model")),
        ("right", P("data", None)),
        ("two_sided", P()),
    ):
        tx = galore_adamw(0.01, rank=2, min_matrix_size=1, projection=mode)
        state = initialize(tx, p).leaves
        assert state.mu.sharding.is_equivalent_to(NamedSharding(mesh, axes), 2)
        assert state.nu.sharding.is_equivalent_to(state.mu.sharding, 2)
    state = initialize(apollo_adamw(0.01, rank=2), p).leaves
    assert state.mu.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "data")), 2)
    assert state.projection.sharding.is_equivalent_to(
        NamedSharding(mesh, P(None, "model")), 2
    )
    pion = initialize(scale_by_pion(0.01), p)
    assert pion.m_in.sharding.is_equivalent_to(
        NamedSharding(mesh, P(None, "model", None)), 3
    )
    assert pion.m_out.sharding.is_equivalent_to(
        NamedSharding(mesh, P(None, "data", None)), 3
    )


def test_factored_state_uses_only_the_axes_it_indexes(matrix_init):
    import auxinax as ax

    mesh, initialize = matrix_init
    p = jax.device_put(
        jnp.ones((8, 4), jnp.bfloat16), NamedSharding(mesh, P("data", "model"))
    )
    state = initialize(ax.adafactor(min_dim_size_to_factor=2), p)[0]
    assert state.v_col.sharding.is_equivalent_to(NamedSharding(mesh, P("data")), 1)
    assert state.v_row.sharding.is_equivalent_to(NamedSharding(mesh, P("model")), 1)
    dion = initialize(ax.dion(), p)[0].inner_states["matrix"].inner_state
    assert dion.basis.sharding.is_equivalent_to(
        NamedSharding(mesh, P("model", None)), 2
    )
    dion3 = initialize(ax.dion3(), p)[0].inner_states["matrix"].inner_state
    assert dion3.variance.sharding.is_equivalent_to(NamedSharding(mesh, P("data")), 1)


@pytest.mark.parametrize("frozen", [False, True], ids=["lora-pro", "lora-fa"])
def test_compiled_adapter_step_preserves_factor_layouts(frozen):
    from tests.test_research_profiles import adapter_plan

    mesh = _matrix_mesh(AxisType.Explicit)
    with jax.set_mesh(mesh):
        a = jax.device_put(jnp.eye(4, 8), NamedSharding(mesh, P(None, "model")))
        b = jax.device_put(jnp.ones((8, 4)), NamedSharding(mesh, P("data", None)))
        plan = adapter_plan(a, b, freeze_a=frozen)
        pairs = (axft.AdapterPair("a", "b", 2.0),)
        method = axft.LoRAFAConfig(pairs) if frozen else axft.LoRAProConfig(pairs)
        bundle = axft.compile_optimizer(plan, method=method)
        state = jax.jit(bundle.init)(plan.trainable)
        delta, next_state = jax.jit(bundle.update)(
            plan.trainable, state, plan.trainable
        )
        for current in (state, next_state):
            by_shape = [
                x
                for x in jax.tree.leaves(current)
                if x.shape == ((4, 4) if frozen else (8, 8))
            ]
            assert by_shape
            expected = NamedSharding(mesh, P() if frozen else P("data", "model"))
            assert all(x.sharding.is_equivalent_to(expected, 2) for x in by_shape)
        assert delta["b"].sharding.is_equivalent_to(b.sharding, 2)
        assert jnp.all(jnp.isfinite(delta["b"]))


def test_galore_gather_policy_uses_actual_matrix_placement():
    mesh = Mesh(np.array(jax.local_devices()), ("model",))
    p = jax.device_put(
        jnp.ones((mesh.size * 2, 4)), NamedSharding(mesh, P("model", None))
    )
    plan = TinyPlan(
        {"w": p}, {"w": "head"}, {"head": TinyGroup("head", "head", None, 1.0, False)}
    )
    method = axft.GaLoreConfig(rank=1, min_matrix_size=1)
    with pytest.raises(ValueError, match="device all-gather"):
        axft.compile_optimizer(plan, method=replace(method, allow_gathered_svd=False))
    bundle = axft.compile_optimizer(plan, method=method)
    assert bundle.method_config["basis_refresh_communication_bytes"] == p.size * 4


@pytest.mark.parametrize("method", ("adafactor", "dion", "dion2", "dion3"))
@pytest.mark.parametrize("dtype", (jnp.bfloat16, jnp.float16))
@pytest.mark.parametrize("axis_type", [AxisType.Auto, AxisType.Explicit])
def test_low_precision_matrix_updates_follow_parameter_mesh(method, dtype, axis_type):
    import auxinax as ax

    mesh = Mesh(np.array(jax.devices()), ("model",), axis_types=(axis_type,))
    rows = NamedSharding(mesh, P("model", None))
    weights = jax.random.normal(jax.random.PRNGKey(5), (16, 8)).astype(dtype)
    kwargs = {"min_dim_size_to_factor": 4} if method == "adafactor" else {}
    tx = getattr(ax, method)(0.01, **kwargs)
    p = jax.device_put(weights, rows)
    with jax.set_mesh(mesh):
        state = jax.jit(tx.init)(p) if axis_type == AxisType.Explicit else tx.init(p)
    oracle = tx.init(weights)
    update = jax.jit(tx.update)
    for grad in (jnp.zeros_like(weights), weights, -weights * 0.33):
        with jax.set_mesh(mesh):
            delta, state = update(jax.device_put(grad, rows), state, p)
        expected, oracle = update(grad, oracle, weights)
        np.testing.assert_allclose(
            delta.astype(jnp.float32),
            expected.astype(jnp.float32),
            rtol=2e-4,
            atol=1e-5,
        )
        assert delta.sharding.is_equivalent_to(rows, 2)
        assert jnp.all(jnp.isfinite(delta))
        p = ax.apply_updates(p, delta, stochastic=False)
        weights = ax.apply_updates(weights, expected, stochastic=False)
    if method == "adafactor":
        assert state[0].v_col.sharding.is_equivalent_to(
            NamedSharding(mesh, P("model")), 1
        )
        assert state[0].v_row.sharding.is_fully_replicated
    for v in jax.tree.leaves(state):
        if jnp.issubdtype(v.dtype, jnp.inexact):
            assert v.dtype == jnp.float32


@pytest.mark.parametrize("rank_fraction", (0.125, 1.0))
def test_dion_averaging_matches_dense_reference_over_distinct_replicas(rank_fraction):
    import auxinax as ax

    replicas = jax.local_device_count()
    p = jax.random.normal(jax.random.PRNGKey(0), (12, 16))
    tx = ax.dion(0.03, rank_fraction=rank_fraction)
    mapped = ax.dion(0.03, rank_fraction=rank_fraction, replica_axis_name="data")
    weights = jnp.broadcast_to(p, (replicas, *p.shape))
    states, state = jax.pmap(mapped.init)(weights), tx.init(p)
    update = jax.pmap(mapped.update, axis_name="data")
    for seed in range(3):
        grads = jax.random.normal(jax.random.PRNGKey(seed + 8), weights.shape)
        deltas, states = update(grads, states, weights)
        delta, state = jax.jit(tx.update)(grads.mean(axis=0), state, p)
        np.testing.assert_allclose(
            deltas, jnp.broadcast_to(delta, deltas.shape), rtol=3e-4, atol=1e-5
        )
        weights = ax.apply_updates(weights, deltas, stochastic=False)
        p = ax.apply_updates(p, delta, stochastic=False)


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 2-by-2 mesh")
def test_bundle_finite_guard_agrees_only_across_partition_axes():
    plan = TinyPlan(
        {"w": jnp.ones(2)},
        {"w": "head"},
        {"head": TinyGroup("head", "head", None, 1.0, False)},
    )
    bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant"),
        gradient_policy=axft.GradientPolicy(
            clip_global_norm=None,
            partition_axis_names="model",
            replicated_axis_names="data",
        ),
    )
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "model"))

    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P("data", "model"),
        out_specs=P("data", "model"),
        check_vma=False,
    )
    def step(local):
        grad = {"w": local.ravel()}
        delta, state = bundle.update(grad, bundle.init(grad), grad)
        return state.last_finite.reshape(1, 1), delta["w"].reshape(1, 1)

    finite, delta = step(jnp.ones((2, 2)).at[1, 1].set(jnp.nan))
    np.testing.assert_array_equal(finite, [[True, True], [False, False]])
    np.testing.assert_array_equal(delta[1], [0.0, 0.0])


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 2-by-2 mesh")
def test_flora_restores_both_explicit_matrix_axes_at_the_window_boundary():
    from auxinax.finetune.flora import flora_multisteps

    config = axft.AccumulationConfig(
        steps=2, flora_rank=2, flora_min_dim=2, flora_seed=7
    )
    tx = flora_multisteps(optax.identity(), config)
    mesh = Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("x", "y"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    tiled = NamedSharding(mesh, P("x", "y"))
    matrix = jnp.arange(128, dtype=jnp.bfloat16).reshape(16, 8)
    with jax.set_mesh(mesh):
        grads = tuple(jax.device_put(x, tiled) for x in (matrix, matrix.T))
        state = jax.jit(tx.init)(grads)
        tall, wide = state.acc_grads.data
        assert tall.sharding.spec == P("x", None)
        assert wide.sharding.spec == P(None, "y")
        update = jax.jit(tx.update)
        _, state = update(grads, state)
        delta, _ = update(grads, state)
    k1, k2 = jax.random.split(jax.random.PRNGKey(config.flora_seed))
    right = np.asarray(jax.random.normal(k1, (8, 2))) / np.sqrt(2.0)
    left = np.asarray(jax.random.normal(k2, (2, 8))) / np.sqrt(2.0)
    x = np.asarray(matrix, dtype=np.float64)
    expected = ((x @ right) @ right.T, left.T @ (left @ x.T))
    for value, reference in zip(delta, expected, strict=True):
        assert value.sharding.is_equivalent_to(tiled, 2)
        np.testing.assert_allclose(value, reference, rtol=2e-5, atol=3e-5)


def test_dion3_fractional_update_keeps_independent_shards_and_runs_local_kernels():
    import auxinax as ax

    devices = jax.local_devices()
    cuda = getattr(devices[0], "compute_capability", None)
    triangular = (
        "NVIDIA" in devices[0].device_kind and cuda is not None and float(cuda) >= 8
    )
    rows, cols = (512, 320) if triangular else (16, 12)
    mesh = Mesh(np.array(devices), ("batch",))
    spec = P("batch", None, None)
    rng = np.random.default_rng(42)
    g = jnp.array(rng.standard_normal((len(devices), rows, cols), dtype=np.float32))
    tx = ax.dion3(fraction=0.5, weight_decay=0)

    @jax.shard_map(mesh=mesh, in_specs=spec, out_specs=spec)
    def local(g):
        return tx.update(g, tx.init(g), g)[0]

    placed = jax.device_put(g, NamedSharding(mesh, spec))
    exe = jax.jit(local).lower(placed).compile()
    out = exe(placed)
    assert out.sharding.is_equivalent_to(placed.sharding, out.ndim)
    if triangular:
        assert "dion_symmetric_gemm/pallas_call" in exe.as_text()
    reference = ax.dion3(fraction=0.5, weight_decay=0, use_symmetric_kernels=False)
    dense = jax.jit(lambda g: reference.update(g, reference.init(g), g)[0])(g)
    np.testing.assert_array_equal(
        jnp.any(out != 0, axis=-1), jnp.any(dense != 0, axis=-1)
    )
    np.testing.assert_allclose(out, dense, atol=3e-6, rtol=2e-4)


def test_dion3_auto_mesh_without_context_preserves_global_fractional_update():
    import auxinax as ax

    mesh = Mesh(np.array(jax.devices()), ("model",), axis_types=(AxisType.Auto,))
    rows = NamedSharding(mesh, P("model", None))
    rng = np.random.default_rng(42)
    g = jnp.array(rng.standard_normal((512, 320), dtype=np.float32))
    sharded = jax.device_put(g, rows)
    tx = ax.dion3(fraction=0.5, weight_decay=0)
    state = tx.init(sharded)
    exe = (
        jax.jit(tx.update, out_shardings=(rows, None))
        .lower(sharded, state, sharded)
        .compile()
    )
    out, _ = exe(sharded, state, sharded)
    # The HLO can also list unrelated source names from the trace cache.
    assert "dion_symmetric_gemm/pallas_call" not in (exe.as_text() or "")
    assert out.sharding.is_equivalent_to(rows, 2)
    selected = np.argsort(-np.sum(np.abs(g), axis=1))[:256]
    np.testing.assert_array_equal(
        np.flatnonzero(np.any(out, axis=1)), np.sort(selected)
    )


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
def test_explicit_mesh_jit_init_places_freeze_groups_schedule_free_and_leaf_aggregator():
    mesh = Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("data", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    w_sharding = NamedSharding(mesh, P("data", "model"))
    s_sharding = NamedSharding(mesh, P("data", None))

    with jax.set_mesh(mesh):
        params = {
            "w": jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), w_sharding),
            "scale": jax.device_put(jnp.ones((4, 1), dtype=jnp.float32), s_sharding),
        }
        plan = TinyPlan(
            trainable=params,
            labels={"w": "backbone", "scale": "quant_scale"},
            group_specs={
                "backbone": TinyGroup("backbone", "backbone", 0, 1.0, True, ()),
                "quant_scale": TinyGroup(
                    "quant_scale", "backbone", 0, 1.0, False, ("quant.scale",)
                ),
            },
        )
        bundle = axft.compile_optimizer(
            plan,
            method=axft.ScheduleFreeConfig(),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
            group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
            project_params_fn=lambda p: jax.tree.map(
                lambda x: jnp.clip(x, -2.0, 2.0), p
            ),
        )
        # Assert factor layouts immediately after compiled jax.jit(bundle.init).
        state = jax.jit(bundle.init)(params)
        from auxinax.schedules.schedulefree import ScheduleFreeState

        sf_state = next(
            x
            for x in jax.tree.leaves(
                state, is_leaf=lambda x: isinstance(x, ScheduleFreeState)
            )
            if isinstance(x, ScheduleFreeState)
        )
        assert sf_state.z["w"].sharding.is_equivalent_to(w_sharding, 2)
        assert sf_state.z["scale"] is None

        # Verify _LeafStateAggregator preserves explicit sharding across reduce_window and commit_step.
        agg = axft.make_leaf_state_aggregator(
            rules={"mean_s": "mean", "amax": "window_max", "ema_s": ("ema", 0.5)}
        )
        old_ms = {
            "mean_s": jax.device_put(jnp.ones((4, 1), dtype=jnp.float32), s_sharding),
            "amax": jax.device_put(jnp.ones((4, 1), dtype=jnp.float32), s_sharding),
            "ema_s": jax.device_put(jnp.ones((4, 1), dtype=jnp.float32), s_sharding),
        }
        prop_ms = {
            "mean_s": jax.device_put(
                jnp.full((4, 1), 3.0, dtype=jnp.float32), s_sharding
            ),
            "amax": jax.device_put(
                jnp.full((4, 1), 5.0, dtype=jnp.float32), s_sharding
            ),
            "ema_s": jax.device_put(
                jnp.full((4, 1), 3.0, dtype=jnp.float32), s_sharding
            ),
        }
        reduced = jax.jit(agg.reduce_window)(
            old_ms, prop_ms, jnp.asarray(2, dtype=jnp.int32)
        )
        committed = jax.jit(agg.commit_step)(old_ms, reduced)
        for key in ("mean_s", "amax", "ema_s"):
            assert reduced[key].sharding.is_equivalent_to(s_sharding, 2)
            assert committed[key].sharding.is_equivalent_to(s_sharding, 2)


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
def test_sharded_donated_finetune_step_rolls_back_boundary_overflow_preserving_sharding():
    mesh = Mesh(np.array(jax.devices()[:4]), ("data",))
    w_sharding = NamedSharding(mesh, P("data", None))
    ms_sharding = NamedSharding(mesh, P("data"))

    with jax.set_mesh(mesh):
        params = {
            "w": jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), w_sharding),
            "scale": jax.device_put(jnp.ones((4, 1), dtype=jnp.float32), w_sharding),
        }
        plan = TinyPlan(
            trainable=params,
            labels={"w": "latent_decay", "scale": "quant_scale"},
            group_specs={
                "latent_decay": TinyGroup(
                    "latent_decay", "block", 0, 1.0, True, ("quant.latent",)
                ),
                "quant_scale": TinyGroup(
                    "quant_scale", "quant.scale", 0, 1.0, False, ("quant.scale",)
                ),
            },
        )
        bundle = axft.compile_optimizer(
            plan,
            optimizer=axft.OptimizerConfig(base_lr=2.0, weight_decay=0.0),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
            accumulation=axft.AccumulationConfig(steps=2),
            project_params_fn=lambda tree: {
                "w": jnp.where(tree["w"] > 1.5, jnp.nan, tree["w"]),
                "scale": tree["scale"],
            },
        )
        agg = axft.make_leaf_state_aggregator(rules={"running": ("mean", ("ema", 0.5))})

        def loss_fn(model, model_state, forward_key, mult, obs):
            del model_state, forward_key
            return jnp.sum(model["w"] * mult), {
                "running": jax.device_put(
                    jnp.full((4,), obs, dtype=jnp.float32), ms_sharding
                )
            }

        step = jax.jit(
            axft.make_finetune_update_step(
                loss_fn,
                bundle,
                state_policy="optimizer_step_aggregate",
                model_state_aggregator=agg,
            ),
            donate_argnums=(0, 1),
        )
        st = axft.init_finetune_step_state(
            bundle,
            params,
            model_state={
                "running": jax.device_put(
                    jnp.zeros((4,), dtype=jnp.float32), ms_sharding
                )
            },
        )
        p = params
        p, st, info1 = step(p, st, plan.frozen, jnp.asarray(-1.0), jnp.asarray(10.0))
        assert not bool(info1.update_applied)
        assert int(st.accumulation.microsteps_in_window) == 1
        # Boundary candidate overflow rolls back optimizer and keeps pending window aligned.
        p, st, info2 = step(p, st, plan.frozen, jnp.asarray(-1.0), jnp.asarray(20.0))
        assert not bool(info2.update_applied)
        assert not bool(info2.all_finite)
        assert int(st.accumulation.microsteps_in_window) == 1
        assert bool(st.accumulation.pending_model_state_valid)
        assert jnp.allclose(st.model_state["running"], 0.0)
        # Clean boundary retry commits mean(10, 30) = 20 with EMA 0.5 -> 10.0 and preserves sharding.
        p, st, info3 = step(p, st, plan.frozen, jnp.asarray(10.0), jnp.asarray(30.0))
        assert bool(info3.update_applied)
        assert bool(info3.all_finite)
        assert int(st.accumulation.microsteps_in_window) == 0
        assert not bool(st.accumulation.pending_model_state_valid)
        assert jnp.allclose(st.model_state["running"], 10.0)
        assert st.model_state["running"].sharding.is_equivalent_to(ms_sharding, 1)
        assert p["w"].sharding.is_equivalent_to(w_sharding, 2)


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_adamw_caution_shard_map_matches_dense_with_exact_acceptance_counts(
    weight_decay,
):
    import auxinax as ax

    mesh = Mesh(np.array(jax.devices()[:4]), ("tp",))
    spec = P("tp", None)
    rng = np.random.default_rng(7)
    w0 = jnp.asarray(rng.standard_normal((8, 6)), dtype=jnp.float32)
    grads = [
        jnp.asarray(rng.standard_normal((8, 6)), dtype=jnp.float32) for _ in range(4)
    ]

    dense_tx = ax.adamw(learning_rate=0.05, weight_decay=weight_decay, caution=True)
    sharded_tx = ax.adamw(
        learning_rate=0.05,
        weight_decay=weight_decay,
        caution=True,
        partition_axis_names="tp",
    )

    p_dense = {"w": w0}
    s_dense = dense_tx.init(p_dense)
    dense_updates = []
    for g in grads:
        u, s_dense = dense_tx.update({"w": g}, s_dense, p_dense)
        dense_updates.append(u["w"])
        p_dense = ax.apply_updates(p_dense, u, stochastic=False)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(spec, (spec,) * len(grads)),
        out_specs=(spec, (spec,) * len(grads)),
    )
    def run_sharded(w_local, g_locals):
        p = {"w": w_local}
        s = sharded_tx.init(p)
        outs = []
        for g in g_locals:
            u, s = sharded_tx.update({"w": g}, s, p)
            outs.append(u["w"])
            p = ax.apply_updates(p, u, stochastic=False)
        return p["w"], tuple(outs)

    sharding = NamedSharding(mesh, spec)
    p_sharded_w, sharded_updates = jax.jit(run_sharded)(
        jax.device_put(w0, sharding),
        tuple(jax.device_put(g, sharding) for g in grads),
    )

    np.testing.assert_allclose(p_sharded_w, p_dense["w"], atol=1e-6, rtol=1e-6)
    saw_partial_rejection = False
    for step_idx, (u_s, u_d) in enumerate(
        zip(sharded_updates, dense_updates, strict=True)
    ):
        np.testing.assert_allclose(u_s, u_d, atol=1e-6, rtol=1e-6)
        assert int(jnp.sum(jnp.signbit(u_s))) == int(jnp.sum(jnp.signbit(u_d)))
        if weight_decay == 0.0:
            accepted_s = int(jnp.count_nonzero(u_s))
            accepted_d = int(jnp.count_nonzero(u_d))
            assert accepted_s == accepted_d
            if step_idx > 0 and 0 < accepted_s < u_s.size:
                saw_partial_rejection = True
    if weight_decay == 0.0:
        assert saw_partial_rejection


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
@pytest.mark.parametrize(
    ("policy_mode", "force_multi_transform"),
    [
        ("tp", False),
        ("tp", True),
        ("dp_replicated", False),
        ("dp_replicated", True),
    ],
)
def test_plan_compiled_qat_cautious_adamw_shard_map_matches_dense(
    policy_mode, force_multi_transform
):
    mesh_axis = "tp" if policy_mode == "tp" else "dp"
    mesh = Mesh(np.array(jax.devices()[:4]), (mesh_axis,))
    w_spec = P("tp", None) if policy_mode == "tp" else P(None, None)
    s_spec = P(None, None)

    rng = np.random.default_rng(13)
    w0 = jnp.asarray(rng.standard_normal((8, 6)), dtype=jnp.float32)
    s0 = jnp.ones((1, 6), dtype=jnp.float32)
    w_grads = [
        jnp.asarray(rng.standard_normal((8, 6)), dtype=jnp.float32) for _ in range(3)
    ]
    s_grads = [
        jnp.full((1, 6), 5.0, dtype=jnp.float32),
        jnp.full((1, 6), -1.0, dtype=jnp.float32),
        jnp.full((1, 6), -1.0, dtype=jnp.float32),
    ]

    def _make_plan(w, s):
        return TinyPlan(
            trainable={"w": w, "scale": s},
            labels={"w": "latent_w", "scale": "quant_scale"},
            group_specs={
                "latent_w": TinyGroup(
                    "latent_w", "backbone", 0, 1.0, True, ("quant.latent",)
                ),
                "quant_scale": TinyGroup(
                    "quant_scale", "backbone", 0, 1.0, False, ("quant.scale",)
                ),
            },
        )

    recipe = axft.qat_adamw(
        total_steps=100,
        base_lr=0.05,
        caution=True,
        freeze_scales_after_steps=100 if force_multi_transform else None,
    )
    schedule = axft.ScheduleConfig(kind="constant", total_steps=100)

    # Single-device dense reference.
    dense_plan = _make_plan(w0, s0)
    dense_bundle = axft.compile_optimizer(
        dense_plan,
        recipe=recipe,
        schedule=schedule,
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
    )
    p_dense = dense_plan.trainable
    st_dense = dense_bundle.init(p_dense)
    dense_updates = []
    for gw, gs in zip(w_grads, s_grads, strict=True):
        u, st_dense = dense_bundle.update({"w": gw, "scale": gs}, st_dense, p_dense)
        dense_updates.append(u)
        p_dense = dense_bundle.apply_updates(p_dense, u)

    # Sharded bundle using either TP partition axis or DP replicated axis.
    sharded_policy = (
        axft.GradientPolicy(clip_global_norm=None, axis_name="tp")
        if policy_mode == "tp"
        else axft.GradientPolicy(
            clip_global_norm=None, axis_name="dp", replicated_axis_names="dp"
        )
    )
    local_w_shape = (2, 6) if policy_mode == "tp" else (8, 6)
    sharded_bundle = axft.compile_optimizer(
        _make_plan(jnp.zeros(local_w_shape, dtype=jnp.float32), s0),
        recipe=recipe,
        schedule=schedule,
        gradient_policy=sharded_policy,
    )

    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            w_spec,
            s_spec,
            (w_spec,) * len(w_grads),
            (s_spec,) * len(s_grads),
        ),
        out_specs=(
            w_spec,
            s_spec,
            (w_spec,) * len(w_grads),
            (s_spec,) * len(s_grads),
        ),
    )
    def run_sharded(w_loc, s_loc, gw_locs, gs_locs):
        p = {"w": w_loc, "scale": s_loc}
        st = sharded_bundle.init(p)
        uw_list, us_list = [], []
        for gw, gs in zip(gw_locs, gs_locs, strict=True):
            u, st = sharded_bundle.update({"w": gw, "scale": gs}, st, p)
            uw_list.append(u["w"])
            us_list.append(u["scale"])
            p = sharded_bundle.apply_updates(p, u)
        return p["w"], p["scale"], tuple(uw_list), tuple(us_list)

    w_sharding = NamedSharding(mesh, w_spec)
    s_sharding = NamedSharding(mesh, s_spec)
    p_sw, p_ss, uw_s, us_s = jax.jit(run_sharded)(
        jax.device_put(w0, w_sharding),
        jax.device_put(s0, s_sharding),
        tuple(jax.device_put(g, w_sharding) for g in w_grads),
        tuple(jax.device_put(g, s_sharding) for g in s_grads),
    )

    np.testing.assert_allclose(p_sw, p_dense["w"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(p_ss, p_dense["scale"], atol=1e-6, rtol=1e-6)
    for uw, us, u_d in zip(uw_s, us_s, dense_updates, strict=True):
        np.testing.assert_allclose(uw, u_d["w"], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(us, u_d["scale"], atol=1e-6, rtol=1e-6)


def test_dynamic_frozen_projection_matches_dense_across_gspmd_and_shard_map():
    if jax.local_device_count() < 4:
        pytest.skip("requires 4 devices")
    mesh = Mesh(np.array(jax.devices()[:4]), ("tp",))
    w_spec = P("tp", None)
    b_spec = P("tp", None)

    rng = np.random.default_rng(77)
    w0 = jnp.asarray(rng.standard_normal((8, 6)), dtype=jnp.float32)
    frozen_bound = jnp.asarray(rng.uniform(0.15, 0.4, size=(8, 1)), dtype=jnp.float32)

    def _make_plan(w, bound):
        return TinyPlan(
            trainable={"w": w, "bound": None},
            frozen={"w": None, "bound": bound},
            labels={"w": "latent_w", "bound": None},
            group_specs={
                "latent_w": TinyGroup(
                    "latent_w", "backbone", 0, 1.0, False, ("quant.latent",)
                )
            },
        )

    def dynamic_clip(params, frozen):
        bound = frozen["bound"]
        return {"w": jnp.clip(params["w"], -bound, bound), "bound": None}

    def loss_fn(model, model_state, key):
        del key
        return -jnp.sum(model["w"]), model_state

    # 1. Single-device dense reference.
    dense_plan = _make_plan(w0, frozen_bound)
    dense_bundle = axft.compile_optimizer(
        dense_plan,
        optimizer=axft.OptimizerConfig(base_lr=0.2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        project_params_fn=dynamic_clip,
        project_params_takes_frozen=True,
    )
    dense_step = jax.jit(axft.make_finetune_update_step(loss_fn, dense_bundle))
    dense_ss = axft.init_finetune_step_state(dense_bundle, dense_plan.trainable)
    p_dense, dense_ss, _ = dense_step(dense_plan.trainable, dense_ss, dense_plan.frozen)
    p_dense, dense_ss, _ = dense_step(p_dense, dense_ss, dense_plan.frozen)

    # 2. 4-device global GSPMD automatic sharding.
    w_sharding = NamedSharding(mesh, w_spec)
    b_sharding = NamedSharding(mesh, b_spec)
    w_gspmd = jax.device_put(w0, w_sharding)
    b_gspmd = jax.device_put(frozen_bound, b_sharding)
    gspmd_plan = _make_plan(w_gspmd, b_gspmd)
    gspmd_ss = axft.init_finetune_step_state(dense_bundle, gspmd_plan.trainable)
    p_gspmd, gspmd_ss, _ = dense_step(gspmd_plan.trainable, gspmd_ss, gspmd_plan.frozen)
    p_gspmd, gspmd_ss, _ = dense_step(p_gspmd, gspmd_ss, gspmd_plan.frozen)
    np.testing.assert_allclose(p_gspmd["w"], p_dense["w"], atol=1e-6, rtol=1e-6)
    assert p_gspmd["w"].sharding == w_sharding

    # 3. 4-device manual shard_map (local shards of shape (2, 6) and (2, 1)).
    local_plan = _make_plan(
        jnp.zeros((2, 6), dtype=jnp.float32), jnp.ones((2, 1), dtype=jnp.float32)
    )
    sharded_bundle = axft.compile_optimizer(
        local_plan,
        optimizer=axft.OptimizerConfig(base_lr=0.2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None, axis_name="tp"),
        project_params_fn=dynamic_clip,
        project_params_takes_frozen=True,
    )
    sharded_step = axft.make_finetune_update_step(loss_fn, sharded_bundle)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(w_spec, b_spec),
        out_specs=w_spec,
    )
    def run_sharded(w_loc, b_loc):
        p = {"w": w_loc, "bound": None}
        fr = {"w": None, "bound": b_loc}
        ss = axft.init_finetune_step_state(sharded_bundle, p)
        p, ss, _ = sharded_step(p, ss, fr)
        p, ss, _ = sharded_step(p, ss, fr)
        return p["w"]

    p_sm = jax.jit(run_sharded)(w_gspmd, b_gspmd)
    np.testing.assert_allclose(p_sm, p_dense["w"], atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(jax.local_device_count() < 4, reason="requires a 4-device mesh")
@pytest.mark.parametrize("axis_type", [AxisType.Auto, AxisType.Explicit])
def test_elementwise_stochastic_rounding_matches_across_1_and_4_devices(axis_type):
    from auxinax import SplitCodec
    from auxinax._storage import _stochastic_round_bf16, split_bf16_int8_encode

    mesh = Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = NamedSharding(mesh, P("x", "y"))
    x = jnp.linspace(-0.5, 0.5, 64 * 64, dtype=jnp.float32).reshape(64, 64)
    g = jnp.full_like(x, 1e-3)
    key = jax.random.key(11)

    bf_ref = jax.jit(_stochastic_round_bf16)(x, key)
    hi_ref, lo_ref = jax.jit(
        lambda a, k: split_bf16_int8_encode(a, stochastic=True, key=k)
    )(x, key)
    tx = adamw(1e-2, mu_dtype=SplitCodec(stochastic_rounding=True), key=key)
    st_ref = jax.jit(tx.init)({"w": x})
    u_ref, st_ref2 = jax.jit(tx.update)({"w": g}, st_ref, {"w": x})

    with jax.set_mesh(mesh):
        x_sh = jax.device_put(x, sharding)
        g_sh = jax.device_put(g, sharding)
        key_rep = jax.device_put(key, NamedSharding(mesh, P()))
        compiled_bf = jax.jit(_stochastic_round_bf16).lower(x_sh, key_rep).compile()
        if axis_type == AxisType.Explicit:
            # Explicit mesh propagates out_sharding to broadcasted_iota so each
            # shard generates only its local [32, 32] coordinates.
            hlo = compiled_bf.as_text()
            assert "u32[64,64]" not in hlo and "f32[64,64]" not in hlo
            assert "u32[32]" in hlo or "f32[32,32]" in hlo
        bf_sh = compiled_bf(x_sh, key_rep)
        bf_eager = _stochastic_round_bf16(x_sh, key_rep)
        hi_sh, lo_sh = jax.jit(
            lambda a, k: split_bf16_int8_encode(a, stochastic=True, key=k)
        )(x_sh, key_rep)
        st_sh = jax.jit(tx.init)({"w": x_sh})
        u_sh, st_sh2 = jax.jit(tx.update)({"w": g_sh}, st_sh, {"w": x_sh})

        assert bf_sh.sharding.is_equivalent_to(sharding, 2)
        assert bf_eager.sharding.is_equivalent_to(sharding, 2)
        assert hi_sh.sharding.is_equivalent_to(sharding, 2)
        assert lo_sh.sharding.is_equivalent_to(sharding, 2)
        assert u_sh["w"].sharding.is_equivalent_to(sharding, 2)
        np.testing.assert_array_equal(np.asarray(bf_sh), np.asarray(bf_ref))
        np.testing.assert_array_equal(np.asarray(bf_eager), np.asarray(bf_ref))
        np.testing.assert_array_equal(np.asarray(hi_sh), np.asarray(hi_ref))
        np.testing.assert_array_equal(np.asarray(lo_sh), np.asarray(lo_ref))
        np.testing.assert_array_equal(np.asarray(u_sh["w"]), np.asarray(u_ref["w"]))
        np.testing.assert_array_equal(
            np.asarray(st_sh2[0].mu["w"].buffers[1]),
            np.asarray(st_ref2[0].mu["w"].buffers[1]),
        )
