from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import auxinax.finetune as axft

from .helpers import tiny_plan


def test_state_offload_policy_round_trip_and_bundle_manifest():
    policy = axft.StateOffloadPolicy(
        enabled=True,
        target="host",
        min_bytes=16,
        preserve_sharding=False,
    )
    assert axft.StateOffloadPolicy.from_dict(policy.to_dict()) == policy

    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    bundle = axft.with_state_offload(bundle, policy)

    assert bundle.manifest()["state_offload"]["enabled"] is True
    assert bundle.manifest()["state_offload"]["min_bytes"] == 16


def test_offload_without_a_policy_moves_every_array_leaf_to_host():
    state = {"m": jnp.ones((4,), dtype=jnp.float32), "count": jnp.zeros((), jnp.int32)}

    offloaded = axft.offload_optimizer_state(state)

    assert all(isinstance(leaf, np.ndarray) for leaf in offloaded.values())
    restored = axft.restore_offloaded_optimizer_state(offloaded)
    assert all(isinstance(leaf, jax.Array) for leaf in restored.values())
    assert jnp.array_equal(restored["m"], state["m"])


def test_offload_with_a_disabled_policy_returns_the_state_unchanged():
    state = {"m": jnp.ones((4,), dtype=jnp.float32)}

    offloaded = axft.offload_optimizer_state(state, policy=axft.StateOffloadPolicy())

    assert offloaded is state


def test_optimizer_state_offload_and_restore_thresholds():
    policy = axft.StateOffloadPolicy(enabled=True, target="host", min_bytes=8)
    state = {
        "large": jnp.ones((4,), dtype=jnp.float32),
        "small": jnp.ones((), dtype=jnp.float32),
    }

    offloaded = axft.offload_optimizer_state(state, policy=policy)

    assert isinstance(offloaded["large"], np.ndarray)
    assert isinstance(offloaded["small"], jax.Array)
    manifest = axft.state_offload_manifest(policy, state)
    assert manifest["eligible_leaves"] == 1
    assert manifest["eligible_bytes"] == 16

    restored = axft.restore_offloaded_optimizer_state(offloaded, policy=policy)

    assert isinstance(restored["large"], jax.Array)
    assert jnp.allclose(restored["large"], state["large"])
