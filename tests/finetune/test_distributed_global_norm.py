"""Mesh-aware global norm tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft
from auxinax.finetune.transforms import clip_by_global_norm
from auxinax.optim.sam import global_l2_norm, sam_perturbation
from auxinax.utils import resolve_partition_norm_axis_name

from .helpers import tiny_plan


def test_partition_norm_axis_resolution_filters_replicated_axes():
    assert (
        resolve_partition_norm_axis_name(
            axis_name=("data", "model"),
            replicated_axis_names=("data",),
        )
        == "model"
    )
    assert (
        resolve_partition_norm_axis_name(
            axis_name=("data",),
            replicated_axis_names=("data",),
        )
        is None
    )
    assert resolve_partition_norm_axis_name(
        axis_name=("data", "model"),
        partition_axis_names=("model", "tensor"),
        replicated_axis_names=("data",),
    ) == ("model", "tensor")


def test_global_l2_norm_reduces_only_partition_axes():
    def norm_on_shard(grad):
        return global_l2_norm(
            {"w": grad},
            axis_name=("data", "model"),
            replicated_axis_names=("data",),
        )

    # Two replicas of four model shards, each containing two gradient values.
    grads = jnp.ones((2, 4, 2), dtype=jnp.float32)
    norms = jax.jit(
        jax.vmap(jax.vmap(norm_on_shard, axis_name="model"), axis_name="data")
    )(grads)
    np.testing.assert_allclose(norms, jnp.sqrt(8.0))


def test_global_norm_clip_uses_explicit_partition_axes():
    tx = clip_by_global_norm(
        1.0,
        axis_name=("data", "model"),
        partition_axis_names=("model",),
        replicated_axis_names=("data",),
    )

    def clip_shard(grad):
        updates, _ = tx.update({"w": grad}, tx.init(None))
        return updates["w"]

    grads = jnp.ones((2, 4, 2), dtype=jnp.float32)
    updates = jax.jit(
        jax.vmap(jax.vmap(clip_shard, axis_name="model"), axis_name="data")
    )(grads)
    np.testing.assert_allclose(updates, grads / jnp.sqrt(8.0), rtol=1e-5)


def test_global_norm_clip_uses_complex_magnitude_and_preserves_phase():
    tx = clip_by_global_norm(1.0)
    updates, _ = tx.update(
        {"w": jnp.asarray([1.0 + 2.0j], dtype=jnp.complex64)},
        tx.init(None),
    )

    np.testing.assert_allclose(jnp.abs(updates["w"]), 1.0, rtol=1e-5)
    assert updates["w"].dtype == jnp.complex64
    assert jnp.imag(updates["w"][0]) != 0.0


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(jnp.float16, 300.0), (jnp.bfloat16, 3.0e38), (jnp.float32, 1.0e22)],
)
def test_low_precision_global_norms_do_not_overflow(dtype, value):
    grads = {"w": jnp.asarray([value], dtype=dtype)}
    tx = clip_by_global_norm(1.0)

    def clip(grads):
        return tx.update(grads, tx.init(None))[0]

    for fn in (clip, jax.jit(clip)):
        clipped = fn(grads)
        assert clipped["w"].dtype == dtype
        np.testing.assert_allclose(clipped["w"].astype(jnp.float32), 1.0, rtol=1e-3)
    np.testing.assert_allclose(global_l2_norm(grads), float(grads["w"][0]), rtol=1e-6)
    perturbation, norm = jax.jit(lambda g: sam_perturbation(g, rho=0.5))(grads)
    np.testing.assert_allclose(perturbation["w"].astype(jnp.float32), 0.5, rtol=1e-3)
    np.testing.assert_allclose(norm, 0.5, rtol=1e-3)


def test_global_norm_gradient_is_scale_invariant_away_from_zero():
    x = jnp.exp2(jnp.arange(-120, 124, 4)[:, None]) * jnp.array([3.0, -4.0])
    grad = jax.jit(jax.vmap(jax.grad(global_l2_norm)))(x)
    np.testing.assert_allclose(grad, np.broadcast_to([0.6, -0.8], x.shape), rtol=2e-6)


def test_clipping_preserves_small_norms_and_their_derivatives():
    tx = clip_by_global_norm(1e-27)

    def clip(grad):
        return tx.update(grad, tx.init(None))[0]

    x = jnp.array([3e-28, 4e-28])
    np.testing.assert_allclose(global_l2_norm(x), 5e-28, rtol=1e-6)
    np.testing.assert_array_equal(jax.jit(clip)(x), x)
    np.testing.assert_allclose(jax.jit(clip)(4 * x), 2 * x, rtol=1e-6)
    np.testing.assert_array_equal(jax.jacfwd(clip)(jnp.zeros(2)), jnp.eye(2))


def test_sam_perturbation_uses_partition_axes():
    def perturb_shard(grad):
        perturbation, norm = sam_perturbation(
            {"w": grad},
            rho=0.5,
            axis_name=("data", "model"),
            partition_axis_names=("model",),
            replicated_axis_names=("data",),
        )
        return perturbation["w"], norm

    grads = jnp.ones((2, 4, 2), dtype=jnp.float32)
    perturbation, norms = jax.jit(
        jax.vmap(jax.vmap(perturb_shard, axis_name="model"), axis_name="data")
    )(grads)
    np.testing.assert_allclose(perturbation, 0.5 * grads / jnp.sqrt(8.0), rtol=1e-5)
    np.testing.assert_allclose(norms, 0.5, rtol=1e-5)


def test_builder_derives_norm_axes_from_sharding_policy():
    plan = tiny_plan()
    sharding = axft.ShardingPolicy(
        mesh_axes=("data", "model"),
        data_axes=("data",),
        parameter_axes=("model",),
    )

    bundle = axft.adamw_from_plan(
        plan,
        total_steps=4,
        schedule="constant",
        axis_name=("data", "model"),
        sharding=sharding,
    )

    assert bundle.gradient_policy.partition_axis_names == ("model",)
    assert bundle.gradient_policy.replicated_axis_names == ("data",)
