"""GaLore optimizer builder tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import auxinax.finetune as axft
from auxinax import apply_updates
from auxinax.optim.adam8 import tree_state_nbytes
from auxinax.optim.galore import GaLoreLeafState, galore_adamw

from .helpers import ones_like_trainable, tiny_plan


def _galore_leaf_states(state):
    return [
        leaf
        for leaf in jax.tree.leaves(
            state, is_leaf=lambda x: isinstance(x, GaLoreLeafState)
        )
        if isinstance(leaf, GaLoreLeafState)
    ]


def test_galore_from_plan_updates_and_reports_projected_state():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=1, update_interval=1),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(
        ones_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )
    params = apply_updates(plan.trainable, updates, stochastic=False)
    groups = {group.source_label: group for group in bundle.report.groups}
    projected_states = [leaf for leaf in _galore_leaf_states(state) if leaf.projected]

    projected_leaf_bytes = sum(
        tree_state_nbytes(leaf) for leaf in _galore_leaf_states(state)
    )
    fallback_bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=5),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    assert groups["block_00_decay"].optimizer == "galore_adamw"
    assert projected_leaf_bytes < 14 * 4 * 2
    assert bundle.report.estimated_state_bytes == tree_state_nbytes(state)
    assert (
        bundle.report.estimated_state_bytes
        == axft.estimate_optimizer_state_memory(plan, bundle).total_bytes
    )
    assert (
        bundle.report.estimated_state_bytes
        < fallback_bundle.report.estimated_state_bytes
    )
    assert bundle.report.state_policies["block_00_decay"] == "galore_projected_moments"
    assert not jnp.allclose(params["blocks"][0]["w"], plan.trainable["blocks"][0]["w"])
    assert projected_states
    assert {leaf.orientation for leaf in projected_states} <= {"left", "right"}
    assert all(min(leaf.mu.shape) == 1 for leaf in projected_states)


def test_galore_auto_projection_manifest_marks_auxinax_profile():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=1, projection="auto"),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    method_config = bundle.manifest()["method_config"]

    assert method_config["projection_profile"] == "auxinax_memory_min_auto"
    assert method_config["reference_projection"] == "galore_std"
    assert method_config["profile_fidelity"] == "safe_default"
    assert method_config["reference_validated"] is False
    assert method_config["known_deviations"] == (
        "projection_auto_uses_memory_min_orientation_not_galore_std",
    )
    assert any("projection='auto'" in warning for warning in bundle.report.warnings)


def test_galore_explicit_projection_alone_does_not_establish_parity():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=1, projection="right"),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    method_config = bundle.manifest()["method_config"]

    assert method_config["projection_profile"] == "galore_explicit_right"
    assert method_config["known_deviations"] == ()
    assert method_config["profile_fidelity"] == "experimental"
    assert method_config["reference_validated"] is False


def test_galore_min_matrix_size_falls_back_to_full_moments():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=5),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    leaf_states = _galore_leaf_states(state)

    leaf_bytes = sum(tree_state_nbytes(leaf) for leaf in leaf_states)
    assert leaf_bytes == 14 * 4 * 2
    assert bundle.report.estimated_state_bytes == tree_state_nbytes(state)
    assert (
        bundle.report.estimated_state_bytes
        == axft.estimate_optimizer_state_memory(plan, bundle).total_bytes
    )
    assert leaf_states
    assert all(not leaf.projected for leaf in leaf_states)


def test_galore_basis_refresh_canonicalizes_svd_signs():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(
            rank=1, min_matrix_size=1, update_interval=1, canonicalize_basis=True
        ),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    _, state = bundle.update(grads, state, plan.trainable)

    for leaf in _galore_leaf_states(state):
        if not leaf.projected:
            continue
        basis = leaf.basis_left if leaf.orientation == "left" else leaf.basis_right
        pivot = jnp.argmax(jnp.abs(basis), axis=0)
        signs = jnp.take_along_axis(basis, pivot[None, :], axis=0)[0]
        assert jnp.all(signs >= 0.0)


def test_galore_transport_refresh_is_experimental_and_preserves_shapes():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(
            rank=1,
            min_matrix_size=1,
            update_interval=1,
            state_on_basis_refresh="transport",
        ),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    grads = ones_like_trainable(plan.trainable)
    state = bundle.init(plan.trainable)
    _, state = bundle.update(grads, state, plan.trainable)
    first_shapes = tuple(
        leaf.mu.shape for leaf in _galore_leaf_states(state) if leaf.projected
    )
    second_grads = jax.tree.map(
        lambda x: (
            (jnp.arange(x.size, dtype=x.dtype).reshape(x.shape) + 1.0)
            if x is not None
            else None
        ),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    _, state = bundle.update(second_grads, state, plan.trainable)
    projected_states = [leaf for leaf in _galore_leaf_states(state) if leaf.projected]
    manifest = bundle.manifest()

    assert tuple(leaf.mu.shape for leaf in projected_states) == first_shapes
    assert all(jnp.all(leaf.nu >= 0.0) for leaf in projected_states)
    assert manifest["method_config"]["state_on_basis_refresh"] == "transport"
    assert (
        manifest["method_config"]["state_transport_profile"]
        == "experimental_basis_overlap"
    )
    assert manifest["method_config"]["reference_validated"] is False
    assert (
        "basis_transport_experimental_not_reference_validated"
        in manifest["method_config"]["known_deviations"]
    )
    assert any("experimental" in warning for warning in bundle.report.warnings)


def test_galore_rank_mapping_must_cover_labels():
    plan = tiny_plan()
    with pytest.raises(ValueError, match="missing label"):
        axft.galore_adamw_from_plan(
            plan,
            galore=axft.GaLoreConfig(
                rank={
                    "block_00_decay": 1,
                },
                min_matrix_size=1,
            ),
            total_steps=10,
            schedule="constant",
            clip_global_norm=None,
        )


def test_galore_sharded_refresh_rejects_hidden_all_gather():
    plan = tiny_plan()
    sharding = axft.ShardingPolicy(
        mesh_axes=("data", "model"),
        data_axes=("data",),
        parameter_axes=("model",),
        allow_host_materialization=False,
    )

    with pytest.raises(ValueError, match="device all-gather"):
        axft.galore_adamw_from_plan(
            plan,
            galore=axft.GaLoreConfig(
                rank=1, min_matrix_size=1, update_interval=1, allow_gathered_svd=False
            ),
            total_steps=10,
            schedule="constant",
            clip_global_norm=None,
            sharding=sharding,
        )


def test_galore_sharded_refresh_allows_no_projected_matrices():
    plan = tiny_plan()
    sharding = axft.ShardingPolicy(
        mesh_axes=("data", "model"),
        data_axes=("data",),
        parameter_axes=("model",),
        allow_host_materialization=False,
    )

    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=10_000),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        sharding=sharding,
    )

    assert bundle.manifest()["method_config"]["basis_refresh_communication_bytes"] == 0


def test_galore_sharded_refresh_reports_device_communication_without_host_opt_in():
    plan = tiny_plan()
    sharding = axft.ShardingPolicy(
        mesh_axes=("data", "model"),
        data_axes=("data",),
        parameter_axes=("model",),
        allow_host_materialization=False,
    )

    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=1, update_interval=1),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        sharding=sharding,
    )
    method_config = bundle.manifest()["method_config"]

    assert method_config["basis_refresh_collective"] == "possible_device_all_gather"
    assert method_config["basis_refresh_communication_bytes"] > 0
    assert method_config["allow_host_materialization"] is False
    assert any(
        "estimated refresh communication bytes" in warning
        for warning in bundle.report.warnings
    )


@pytest.mark.parametrize("weight_decay", [0.1, lambda count: jnp.asarray(0.0)])
def test_galore_requires_params_for_configured_weight_decay(weight_decay):
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = jax.tree.map(jnp.ones_like, params)
    tx = galore_adamw(
        learning_rate=0.1,
        rank=1,
        min_matrix_size=1,
        weight_decay=weight_decay,
    )

    with pytest.raises(ValueError, match=r"params.*galore_adamw"):
        tx.update(grads, tx.init(params))


def test_galore_static_zero_weight_decay_allows_missing_params():
    params = {"w": jnp.ones((2, 2), dtype=jnp.float32)}
    grads = jax.tree.map(jnp.ones_like, params)
    tx = galore_adamw(
        learning_rate=0.1,
        rank=1,
        min_matrix_size=1,
        weight_decay=0.0,
    )

    updates, _ = tx.update(grads, tx.init(params))

    assert updates["w"].shape == params["w"].shape


def test_galore_zero_gradient_decay_uses_params_for_all_leaf_paths():
    params = {
        "w": jnp.full((2, 2), 2.0, dtype=jnp.float32),
        "b": jnp.full((2,), 3.0, dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.zeros_like, params)
    tx = galore_adamw(
        learning_rate=0.1,
        rank=1,
        min_matrix_size=1,
        weight_decay=0.2,
    )

    updates, _ = tx.update(grads, tx.init(params), params)

    assert jax.tree.all(
        jax.tree.map(
            lambda update, param: jnp.allclose(update, -0.02 * param),
            updates,
            params,
        )
    )


def test_galore_weight_decay_mask_skips_unselected_leaves():
    params = {
        "w": jnp.full((2, 2), 2.0, dtype=jnp.float32),
        "b": jnp.full((2,), 3.0, dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.zeros_like, params)
    tx = galore_adamw(
        learning_rate=0.1,
        rank=1,
        min_matrix_size=1,
        weight_decay=0.2,
        weight_decay_mask=lambda tree: {"w": True, "b": False},
    )
    state = tx.init(params)

    updates, _ = tx.update(grads, state, params)
    jit_updates, _ = jax.jit(tx.update)(grads, state, params)

    assert jnp.allclose(updates["w"], -0.02 * params["w"])
    assert jnp.array_equal(updates["b"], jnp.zeros_like(params["b"]))
    assert jax.tree.all(jax.tree.map(jnp.array_equal, updates, jit_updates))


def test_galore_scheduled_weight_decay_matches_eager_under_jit():
    params = {
        "w": jnp.ones((2, 2), dtype=jnp.float32),
        "b": jnp.ones((2,), dtype=jnp.float32),
    }
    grads = jax.tree.map(jnp.ones_like, params)
    schedule = lambda count: jnp.where(count == 0, 0.1, 0.0)
    tx = galore_adamw(
        learning_rate=0.1,
        rank=1,
        min_matrix_size=1,
        weight_decay=schedule,
    )
    eager_state = tx.init(params)
    jit_state = tx.init(params)
    jit_update = jax.jit(tx.update)

    for _ in range(2):
        eager_updates, eager_state = tx.update(grads, eager_state, params)
        jit_updates, jit_state = jit_update(grads, jit_state, params)
        assert jax.tree.all(jax.tree.map(jnp.allclose, eager_updates, jit_updates))


def _bf16_gradients(trainable, seed=0):
    leaves, treedef = jax.tree.flatten(trainable, is_leaf=lambda x: x is None)
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            None
            if leaf is None
            else (0.37 + 1e-2 * jax.random.normal(key, leaf.shape)).astype(jnp.bfloat16)
            for leaf, key in zip(leaves, keys, strict=True)
        ],
    )


def test_galore_updates_bf16_gradients_like_their_float32_values():
    plan = tiny_plan()
    bundle = axft.galore_adamw_from_plan(
        plan,
        galore=axft.GaLoreConfig(rank=1, min_matrix_size=1, update_interval=1),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    grads = _bf16_gradients(plan.trainable)

    low, _ = bundle.update(grads, state, plan.trainable)
    wide, _ = bundle.update(
        jax.tree.map(lambda g: g.astype(jnp.float32), grads), state, plan.trainable
    )

    for actual, expected in zip(
        jax.tree.leaves(low), jax.tree.leaves(wide), strict=True
    ):
        assert actual.dtype == jnp.float32
        assert jnp.array_equal(actual, expected)
