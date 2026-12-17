from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft
from auxinax import Blockwise8Codec

from .helpers import TinyGroup, TinyPlan, large_plan, leaf_estimation_plan, tiny_plan


def test_state_paths_keep_encoded_leaves_atomic_and_ignore_masked_nodes():
    class State(NamedTuple):
        mu: Any
        count: Any

    # Compatible masked nodes are identified by name in state inspection.
    class MaskedNode:
        pass

    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=8)
    codec = Blockwise8Codec(block_size=4, min_size=0, stochastic_rounding=False)
    x = jnp.arange(4, dtype=jnp.float32)
    blocks = codec.encode_leaf(x, codec.init_leaf(x, role="mu"), role="mu")
    summary = axft.optimizer_state_memory_summary(
        bundle,
        State({"head_decay": (blocks, None, MaskedNode())}, jnp.asarray(3, jnp.int32)),
    )
    assert [leaf.path for leaf in summary.leaves] == [
        "attr:mu/key:head_decay/idx:0",
        "attr:count",
    ]
    assert summary.leaves[0].storage == "encoded"
    assert summary.leaves[0].codec_id == "blockwise8"
    assert summary.by_group == {"head_decay": blocks.nbytes}
    assert summary.total_bytes == sum(summary.by_category.values())


def test_state_memory_summary_measures_adamw_state_categories():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    summary = axft.optimizer_state_memory_summary(bundle, state)

    assert summary.optimizer == "adamw"
    assert summary.total_bytes >= bundle.report.estimated_state_bytes
    assert summary.by_category["first_moment"] == 14 * 4
    assert summary.by_category["second_moment"] == 14 * 4
    # Adam age, LR schedule and two nonfinite counters. Both guard flags are bools.
    assert summary.by_category["counter"] == 4 * 4
    assert summary.by_category["finite_guard"] == 2
    assert summary.preconditioner_bytes == 0
    assert sum(summary.by_placement.values()) == summary.total_bytes
    assert (
        summary.replicated_bytes
        + summary.globally_sharded_bytes
        + summary.unsharded_bytes
        == summary.total_bytes
    )
    assert all(leaf.placement for leaf in summary.leaves)
    assert (
        summary.to_dict()["estimated_state_bytes"]
        == bundle.report.estimated_state_bytes
    )


def test_single_step_complex_adam_reports_real_second_moment_storage():
    plan = tiny_plan()
    plan = replace(
        plan, trainable=jax.tree.map(lambda x: x.astype(jnp.complex64), plan.trainable)
    )
    bundle = axft.adamw_from_plan(plan, total_steps=8)
    estimate = axft.estimate_optimizer_state_memory(plan, bundle)
    actual = axft.optimizer_state_memory_summary(bundle, bundle.init(plan.trainable))
    assert (
        estimate.by_category["first_moment"]
        == actual.by_category["first_moment"]
        == 14 * 8
    )
    assert (
        estimate.by_category["second_moment"]
        == actual.by_category["second_moment"]
        == 14 * 4
    )
    assert bundle.report.estimated_state_bytes == estimate.moment_bytes == 14 * 12


@pytest.mark.parametrize("build", [axft.adamw_from_plan, axft.adamw8_from_plan])
def test_accumulation_estimates_count_the_entire_initialized_state(build):
    plan = tiny_plan()
    bundle = build(plan, total_steps=8, accumulation_steps=4)
    state = bundle.init(plan.trainable)
    estimate = axft.estimate_optimizer_state_memory(plan, bundle)
    assert estimate.by_category["accumulation"] == sum(
        x.size * 4 for x in jax.tree.leaves(plan.trainable)
    )
    actual = sum(x.nbytes for x in jax.tree.leaves(state))
    assert estimate.total_bytes == bundle.report.estimated_state_bytes == actual


def test_state_memory_summary_accounts_for_blockwise_int8_state():
    plan = large_plan()
    quantization = axft.StateQuantizationConfig(
        enabled=True,
        codec=Blockwise8Codec(
            block_size=512,
            min_size=1024,
            stochastic_rounding=False,
        ),
    )
    fp32_bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    q_bundle = axft.adamw8_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        state_quantization=quantization,
    )
    fp32_summary = axft.optimizer_state_memory_summary(
        fp32_bundle,
        fp32_bundle.init(plan.trainable),
    )
    q_summary = axft.optimizer_state_memory_summary(
        q_bundle,
        q_bundle.init(plan.trainable),
    )

    assert q_summary.total_bytes < fp32_summary.total_bytes
    assert any(
        leaf.storage == "encoded" and leaf.codec_id == "blockwise8"
        for leaf in q_summary.leaves
    )
    assert (
        q_summary.by_category["first_moment"] < fp32_summary.by_category["first_moment"]
    )


@pytest.mark.parametrize(
    ("method", "first", "second", "factors"),
    [
        (None, 32, 32, 0),
        (axft.KronConfig(), 32, 0, 64),
        (axft.APOLLOConfig(rank=1), 16, 16, 16),
        (axft.DionConfig(rank_fraction=0.5), 32, 0, 16),
    ],
)
def test_model_fields_do_not_change_state_categories(method, first, second, factors):
    class Layer(NamedTuple):
        projection: Any
        v: Any

    plan = TinyPlan(
        trainable=Layer(jnp.ones((2, 2)), jnp.ones((2, 2))),
        labels=Layer("head_decay", "head_decay"),
        group_specs={"head_decay": TinyGroup("head_decay", "head", None, 1.0, True)},
    )
    bundle = axft.compile_optimizer(plan, method=method, total_steps=10)
    estimate = axft.estimate_optimizer_state_memory(plan, bundle)
    actual = axft.optimizer_state_memory_summary(bundle, bundle.init(plan.trainable))
    for report in (estimate, actual):
        assert report.by_category["first_moment"] == first
        assert report.by_category.get("second_moment", 0) == second
        assert report.preconditioner_bytes == factors


def test_state_memory_summary_reports_kron_preconditioner_factors():
    plan = tiny_plan()
    bundle = axft.hybrid_kron_adam_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )
    state = bundle.init(plan.trainable)
    summary = axft.optimizer_state_memory_summary(bundle, state)
    factor_shapes = {factor.shape for factor in summary.preconditioner_factors}
    storages = {factor.storage for factor in summary.preconditioner_factors}

    assert summary.optimizer == "kron_adam"
    assert summary.preconditioner_bytes > 0
    assert summary.by_category["preconditioner"] == summary.preconditioner_bytes
    assert (2, 2) in factor_shapes
    assert "matrix_factor" in storages
    assert "diagonal_factor" in storages


def test_state_memory_estimate_predicts_kron_preconditioner_factors_before_init():
    plan = tiny_plan()
    bundle = axft.hybrid_kron_adam_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )

    estimate = axft.estimate_optimizer_state_memory(plan, bundle)
    measured = axft.optimizer_state_memory_summary(bundle, bundle.init(plan.trainable))

    assert estimate.optimizer == "kron_adam"
    assert estimate.preconditioner_bytes == measured.preconditioner_bytes
    assert (
        estimate.by_category["preconditioner_aux"]
        == measured.by_category["preconditioner_aux"]
    )
    assert estimate.by_category["first_moment"] == measured.by_category["first_moment"]
    assert estimate.warnings == ()
    assert estimate.total_bytes == measured.total_bytes
    assert estimate.to_dict()["preconditioner_bytes"] == measured.preconditioner_bytes


@pytest.mark.parametrize(
    ("build", "estimator_counts_whole_state"),
    (
        (axft.muon_adam_from_plan, True),
        (axft.hybrid_aurora_adam_from_plan, True),
        (axft.hybrid_prism_adam_from_plan, True),
        (axft.schedule_free_adam_from_plan, True),
        (axft.hybrid_kron_adam_from_plan, True),
    ),
    ids=("muon", "aurora", "prism", "schedule_free", "kron"),
)
def test_state_estimates_match_state_that_is_not_two_moments_per_parameter(
    build, estimator_counts_whole_state
):
    plan = tiny_plan()
    bundle = build(plan, total_steps=10)
    state_bytes = sum(
        leaf.size * leaf.dtype.itemsize
        for leaf in jax.tree.leaves(bundle.init(plan.trainable))
    )
    adam_style_bytes = 14 * 4 * 2

    assert state_bytes != adam_style_bytes
    assert bundle.report.estimated_state_bytes == state_bytes
    if estimator_counts_whole_state:
        estimate = axft.estimate_optimizer_state_memory(plan, bundle)
        assert estimate.total_bytes == state_bytes
        assert estimate.warnings == ()


def test_state_memory_estimate_honors_kron_preconditioner_dtype():
    plan = tiny_plan()
    plan = replace(
        plan,
        trainable={**plan.trainable, "head": {"w": jnp.ones((2, 1), jnp.complex64)}},
    )

    def build(dtype):
        return axft.hybrid_kron_adam_from_plan(
            plan, total_steps=10, preconditioner_dtype=dtype
        )

    bundle = build(jnp.bfloat16)
    estimate = axft.estimate_optimizer_state_memory(
        plan, bundle, preconditioner_dtype=jnp.bfloat16
    )
    measured = axft.optimizer_state_memory_summary(bundle, bundle.init(plan.trainable))
    assert estimate == axft.estimate_optimizer_state_memory(plan, bundle)
    assert estimate.preconditioner_bytes == measured.preconditioner_bytes
    assert {factor.dtype for factor in estimate.preconditioner_factors} == {
        "bfloat16",
        "complex64",
    }

    hypothetical = axft.estimate_optimizer_state_memory(
        plan, bundle, preconditioner_dtype=jnp.float32
    )
    target = build(jnp.float32)
    state = target.init(plan.trainable)
    actual = axft.optimizer_state_memory_summary(target, state)
    assert hypothetical.total_bytes == sum(
        leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(state)
    )
    assert hypothetical.by_category == actual.by_category
    assert hypothetical.by_group == actual.by_group
    assert hypothetical.warnings == ()
    assert {factor.dtype for factor in hypothetical.preconditioner_factors} == {
        "float32",
        "complex64",
    }


def test_state_memory_estimate_rejects_unsupported_kron_overrides():
    plan = tiny_plan()
    bundle = axft.hybrid_kron_adam_from_plan(plan, total_steps=10)
    with pytest.raises(ValueError, match="float32 or bfloat16"):
        axft.estimate_optimizer_state_memory(
            plan, bundle, preconditioner_dtype=jnp.float16
        )

    frozen_bundle = axft.hybrid_kron_adam_from_plan(
        plan,
        total_steps=10,
        preconditioner_dtype=jnp.bfloat16,
        group_rules=(axft.GroupRule(label="head_decay", freeze_after_steps=5),),
    )
    with pytest.raises(ValueError, match="preconditioner_dtype"):
        axft.estimate_optimizer_state_memory(
            plan, frozen_bundle, preconditioner_dtype=jnp.float32
        )


def test_state_memory_estimate_reports_replicated_and_sharded_policy_bytes():
    plan = tiny_plan()
    replicated_bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        sharding=axft.ShardingPolicy(
            mesh_axes=("data",),
            state_placement="replicate_small_follow_large",
            small_state_threshold=10_000,
        ),
    )
    sharded_bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        sharding=axft.ShardingPolicy(
            mesh_axes=("data",),
            state_placement="replicate_small_follow_large",
            small_state_threshold=0,
        ),
    )

    replicated = axft.estimate_optimizer_state_memory(plan, replicated_bundle)
    sharded = axft.estimate_optimizer_state_memory(plan, sharded_bundle)

    assert replicated.replicated_bytes == replicated.total_bytes
    assert replicated.globally_sharded_bytes == 0
    assert sharded.globally_sharded_bytes == sharded.total_bytes
    assert sharded.replicated_bytes == 0
    assert replicated.to_dict()["by_placement"]["replicated"] == replicated.total_bytes


def test_state_memory_summary_reports_no_preconditioners_for_aurora_prism():
    plan = tiny_plan()
    for builder in (
        axft.hybrid_aurora_adam_from_plan,
        axft.hybrid_prism_adam_from_plan,
    ):
        bundle = builder(
            plan,
            total_steps=10,
            schedule="constant",
            clip_global_norm=None,
        )
        summary = axft.optimizer_state_memory_summary(
            bundle, bundle.init(plan.trainable)
        )

        assert summary.preconditioner_bytes == 0
        assert "first_moment" in summary.by_category


def test_state_memory_summary_serializes_quantized_leaf_metadata():
    plan = large_plan()
    bundle = axft.adamw8_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        state_quantization=axft.StateQuantizationConfig(
            enabled=True,
            codec=Blockwise8Codec(
                block_size=512,
                min_size=1024,
                stochastic_rounding=False,
            ),
        ),
    )
    summary = axft.optimizer_state_memory_summary(bundle, bundle.init(plan.trainable))
    first_quantized = next(leaf for leaf in summary.leaves if leaf.storage == "encoded")

    assert first_quantized.codec_id == "blockwise8"
    assert isinstance(first_quantized.bytes, int)
    assert first_quantized.shape == (128, 64)
    assert "uint8" in first_quantized.dtype
    assert "float32" in first_quantized.dtype


def test_adamw8_static_estimate_uses_real_leaf_shapes_and_storage():
    plan = leaf_estimation_plan(mixed=True)
    quantization = axft.StateQuantizationConfig(
        enabled=True,
        codec=Blockwise8Codec(
            block_size=512,
            min_size=4096,
            stochastic_rounding=False,
        ),
    )
    bundle = axft.adamw8_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        state_quantization=quantization,
    )

    estimate = axft.estimate_optimizer_state_memory(plan, bundle)
    measured = axft.optimizer_state_memory_summary(
        bundle,
        bundle.init(plan.trainable),
    )
    measured_moments = (
        measured.by_category["first_moment"] + measured.by_category["second_moment"]
    )
    quantized_bytes = (9 * 512 + 9 * 4) * 2
    fallback_bytes = (2048 + 33 + 5000) * 4 * 2

    assert estimate.moment_bytes == quantized_bytes + fallback_bytes
    assert (
        estimate.total_bytes
        == bundle.report.estimated_state_bytes
        == measured.total_bytes
    )
    assert estimate.moment_bytes == measured_moments
    mu_leaves = {
        leaf.path.split("/")[-1]: leaf
        for leaf in estimate.leaves
        if leaf.category == "first_moment"
    }
    nu_leaves = {
        leaf.path.split("/")[-1]: leaf
        for leaf in estimate.leaves
        if leaf.category == "second_moment"
    }
    assert mu_leaves["key:large"].shape == (4097,)
    assert mu_leaves["key:large"].storage == "encoded"
    assert mu_leaves["key:large"].codec_id == "blockwise8"
    assert mu_leaves["key:small_a"].storage == "array"
    assert mu_leaves["key:small_a"].fallback_reason == "below_min_size"
    assert nu_leaves["key:small_b"].storage == "array"
    assert nu_leaves["key:small_b"].fallback_reason == "below_min_size"
    assert nu_leaves["key:sensitive"].storage == "array"
    assert nu_leaves["key:sensitive"].fallback_reason == "keep_fp32_tags"


def test_state_memory_counts_master_parameters_when_requested():
    plan = tiny_plan()
    plan = replace(
        plan, trainable=jax.tree.map(lambda x: x.astype(jnp.bfloat16), plan.trainable)
    )
    bundle = axft.adamw_from_plan(plan, total_steps=4)
    masters = axft.make_master_params(plan.trainable, bundle.precision_config)

    summary = axft.optimizer_state_memory_summary(
        bundle, bundle.init(masters), master_params=masters
    )
    included = axft.estimate_optimizer_state_memory(
        plan, bundle, include_master_params=True
    )
    excluded = axft.estimate_optimizer_state_memory(plan, bundle)

    assert summary.by_category["master_params"] == 14 * 4
    assert included.by_category["master_params"] == 14 * 4
    assert "master_params" not in excluded.by_category
    assert any("include_master_params=True" in w for w in excluded.warnings)


def test_low_precision_update_metrics_count_updates_rounding_would_discard():
    masters = {"w": jnp.ones(4, dtype=jnp.float32), "frozen": None}
    visible = {"w": jnp.ones(4, dtype=jnp.bfloat16), "frozen": None}
    # Half the BF16 spacing at one is 2**-8; the zero update is not counted.
    updates = {
        "w": jnp.asarray([2.0**-10, 2.0**-6, 0.0, -(2.0**-10)], dtype=jnp.float32),
        "frozen": None,
    }

    metrics = axft.low_precision_update_metrics
    for fn in (metrics, jax.jit(metrics)):
        result = fn(visible, updates)
        np.testing.assert_allclose(result["below_half_spacing_fraction"], 2 / 3)
        np.testing.assert_allclose(result["param_rms"], 1.0)
        np.testing.assert_allclose(
            result["update_to_param_ratio"], result["update_rms"], rtol=1e-6
        )
    assert float(metrics(masters, updates)["below_half_spacing_fraction"]) == 0.0
    np.testing.assert_allclose(
        metrics(masters, updates, storage_dtype=jnp.bfloat16)[
            "below_half_spacing_fraction"
        ],
        2 / 3,
    )

    # Split BF16+INT8 master residuals stay exact across subnormal and boundary
    # exponents under jax.jit (immune to DAZ/FTZ and LLVM bitcast->fcmp rewrites).
    jit_metrics = jax.jit(metrics)
    for p_val, u_val, expected in (
        (0.0, 2.0**-149, 1.0),
        (0.0, 2.0**-130, 0.0),
        (2.0**-120, 1e-42, 1.0),
        (2.0**-126, 1e-43, 1.0),
        (2.0**-111, 2.0**-127, 1.0),
        (2.0**-111, 2.0**-126, 0.0),
        (2.0**-110, 2.0**-126, 1.0),
        (2.0**-110, 2.0**-125, 0.0),
        (1.0, 2.0**-16, 1.0),
        (1.0, 2.0**-15, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, float("nan"), 0.0),
        (1.0, float("inf"), 0.0),
    ):
        res = jit_metrics(
            {"w": jnp.full((8,), p_val, dtype=jnp.bfloat16)},
            {"w": jnp.full((8,), u_val, dtype=jnp.float32)},
            master_residuals={"w": jnp.zeros((8,), dtype=jnp.int8)},
        )
        np.testing.assert_allclose(res["below_half_spacing_fraction"], expected)
