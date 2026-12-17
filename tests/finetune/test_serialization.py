import functools
import pickle
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

import auxinax.finetune as axft

from .helpers import ARRAY_LIMITS, ones_like_trainable, tiny_lora_plan, tiny_plan


def _assert_tree_allclose(left, right):
    leaves = zip(
        jax.tree.leaves(left, is_leaf=lambda x: x is None),
        jax.tree.leaves(right, is_leaf=lambda x: x is None),
        strict=True,
    )
    for lhs, rhs in leaves:
        if lhs is None:
            assert rhs is None
        elif hasattr(lhs, "dtype"):
            assert jnp.allclose(lhs, rhs)
        else:
            assert lhs == rhs


def test_state_checkpoint_round_trip_preserves_next_update():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
    )
    state = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    updates, state = bundle.update(grads, state, plan.trainable)
    params = jax.tree.map(
        lambda p, u: p + u if p is not None else None,
        plan.trainable,
        updates,
        is_leaf=lambda x: x is None,
    )

    checkpoint = axft.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="model-step-1",
        metadata={"epoch": 1},
    )
    restored = axft.restore_state_checkpoint(
        bundle,
        checkpoint,
        model_checkpoint_id="model-step-1",
    )
    updates_a, _ = bundle.update(grads, state, params)
    updates_b, _ = bundle.update(grads, restored, params)

    assert checkpoint.metadata["epoch"] == 1
    _assert_tree_allclose(updates_a, updates_b)


def test_state_checkpoint_rejects_mismatched_plan_fingerprint():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    other = axft.adamw_from_plan(
        tiny_lora_plan(),
        total_steps=10,
        schedule="constant",
    )

    with pytest.raises(axft.OptimizerStateRestoreError, match="fingerprint mismatch"):
        axft.restore_state_checkpoint(
            other,
            checkpoint,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_mismatched_model_checkpoint_id():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="model checkpoint mismatch"
    ):
        axft.restore_state_checkpoint(
            bundle,
            checkpoint,
            model_checkpoint_id="model-step-2",
        )


@pytest.mark.parametrize(
    ("case", "field"),
    (
        ("adamw_to_schedule_free", "optimizer"),
        ("schedule_free_to_adamw", "optimizer"),
        ("schedule_kind", "schedule"),
        ("schedule_length", "schedule"),
        ("accumulation", "accumulation"),
        ("moment_dtype", "precision"),
        ("ema", "ema"),
        ("swa", "swa"),
        ("structured_method", "method_config"),
        ("kron_geometry", "method_config"),
    ),
)
def test_state_checkpoint_rejects_state_defining_mismatch(case, field):
    plan = tiny_plan()
    adamw_kwargs = {"total_steps": 10, "schedule": "constant"}
    schedule_free_kwargs = {"total_steps": 10, "schedule": "constant"}

    if case == "adamw_to_schedule_free":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.schedule_free_adam_from_plan(plan, **schedule_free_kwargs)
    elif case == "schedule_free_to_adamw":
        saved = axft.schedule_free_adam_from_plan(plan, **schedule_free_kwargs)
        target = axft.adamw_from_plan(plan, **adamw_kwargs)
    elif case == "schedule_kind":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.adamw_from_plan(plan, total_steps=10, schedule="linear")
    elif case == "schedule_length":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.adamw_from_plan(plan, total_steps=11, schedule="constant")
    elif case == "accumulation":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.adamw_from_plan(plan, **adamw_kwargs, accumulation_steps=2)
    elif case == "moment_dtype":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.adamw_from_plan(plan, **adamw_kwargs, moment_dtype=jnp.bfloat16)
    elif case == "ema":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.adamw_from_plan(
            plan, **adamw_kwargs, ema=axft.EMAConfig(enabled=True)
        )
    elif case == "swa":
        saved = axft.adamw_from_plan(plan, **adamw_kwargs)
        target = axft.adamw_from_plan(
            plan, **adamw_kwargs, swa=axft.SWAConfig(enabled=True, start_step=1)
        )
    elif case == "kron_geometry":
        saved = axft.hybrid_kron_adam_from_plan(
            plan, total_steps=10, preconditioner_mode="EQ"
        )
        target = axft.hybrid_kron_adam_from_plan(
            plan, total_steps=10, preconditioner_mode="QUAD"
        )
    else:
        saved = axft.schedule_free_adam_from_plan(
            plan, **schedule_free_kwargs, weighting_mode="practical"
        )
        target = axft.schedule_free_adam_from_plan(
            plan, **schedule_free_kwargs, weighting_mode="theoretical"
        )

    checkpoint = axft.make_state_checkpoint(
        saved,
        saved.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )

    with pytest.raises(axft.OptimizerStateRestoreError, match=field):
        axft.restore_state_checkpoint(
            target,
            checkpoint,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_non_strict_allows_state_defining_mismatch():
    plan = tiny_plan()
    saved = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
    )
    target = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    state = saved.init(plan.trainable)
    checkpoint = axft.make_state_checkpoint(
        saved,
        state,
        model_checkpoint_id="model-step-1",
    )

    restored = axft.restore_state_checkpoint(
        target,
        checkpoint,
        model_checkpoint_id="model-step-1",
        strict=False,
    )

    assert restored is state


def test_state_checkpoint_non_strict_still_validates_schema():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axft.OptimizerStateCheckpoint(
        manifest={},
        state=bundle.init(plan.trainable),
        format="other",
    )

    with pytest.raises(axft.OptimizerStateRestoreError, match="unsupported.*format"):
        axft.restore_state_checkpoint(
            bundle,
            checkpoint,
            model_checkpoint_id="model-step-1",
            strict=False,
        )


def test_state_checkpoint_rejects_missing_compatibility_field():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incomplete_manifest = dict(checkpoint.manifest)
    del incomplete_manifest["gradient_policy"]
    incomplete = axft.OptimizerStateCheckpoint(
        manifest=incomplete_manifest,
        state=checkpoint.state,
        metadata=checkpoint.metadata,
    )

    with pytest.raises(
        axft.OptimizerStateRestoreError,
        match="missing compatibility field 'gradient_policy'",
    ):
        axft.restore_state_checkpoint(
            bundle,
            incomplete,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_missing_has_project_params_fn():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incomplete_manifest = {
        k: v for k, v in checkpoint.manifest.items() if k != "has_project_params_fn"
    }
    incomplete = replace(checkpoint, manifest=incomplete_manifest)

    with pytest.raises(
        axft.OptimizerStateRestoreError,
        match="missing compatibility field 'has_project_params_fn'",
    ):
        axft.restore_state_checkpoint(
            bundle,
            incomplete,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_mismatched_sharding_policy():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        sharding=axft.ShardingPolicy(mesh_axes=("data",)),
    )
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    other = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        sharding=axft.ShardingPolicy(mesh_axes=("data", "model")),
    )

    with pytest.raises(axft.OptimizerStateRestoreError, match="sharding mismatch"):
        axft.restore_state_checkpoint(
            other,
            checkpoint,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_mismatched_logical_id_table_hash():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incompatible = axft.OptimizerStateCheckpoint(
        manifest={
            **checkpoint.manifest,
            "logical_id_table_hash": "other-logical-table",
        },
        state=checkpoint.state,
        metadata=checkpoint.metadata,
    )

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="logical-ID table mismatch"
    ):
        axft.restore_state_checkpoint(
            bundle,
            incompatible,
            model_checkpoint_id="model-step-1",
        )


def test_strict_restore_rejects_in_place_edits_to_nested_method_config():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(plan, total_steps=10, sf_b1=0.9)
    checkpoint = axft.make_state_checkpoint(
        bundle, bundle.init(plan.trainable), model_checkpoint_id="model-1"
    )
    checkpoint.manifest["method_config"]["config"]["sf_b1"] = 0.8
    with pytest.raises(axft.OptimizerStateRestoreError, match="method_config"):
        axft.restore_state_checkpoint(bundle, checkpoint, model_checkpoint_id="model-1")


def test_state_checkpoint_rejects_mismatched_quantization_metadata():
    from auxinax import Blockwise8Codec

    plan = tiny_plan()
    bundle = axft.adamw8_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        state_quantization=axft.StateQuantizationConfig(
            enabled=True,
            codec=Blockwise8Codec(
                block_size=16,
                min_size=1,
                stochastic_rounding=False,
            ),
        ),
    )
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incompatible = axft.OptimizerStateCheckpoint(
        manifest={
            **checkpoint.manifest,
            "state_quantization": {
                **checkpoint.manifest["state_quantization"],
                "codec": {
                    **checkpoint.manifest["state_quantization"]["codec"],
                    "block_size": 32,
                },
            },
        },
        state=checkpoint.state,
        metadata=checkpoint.metadata,
    )

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="quantization metadata mismatch"
    ):
        axft.restore_state_checkpoint(
            bundle,
            incompatible,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_includes_required_master_and_loss_scale_components():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )
    master = axft.make_master_params(plan.trainable, precision)
    loss_scale = axft.init_loss_scale_state(precision)
    state = bundle.init(master)

    checkpoint = axft.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="model-step-1",
        master_params=master,
        loss_scale=loss_scale,
    )
    restored = axft.restore_state_checkpoint(
        bundle,
        checkpoint,
        model_checkpoint_id="model-step-1",
    )

    assert checkpoint.master_params is master
    assert checkpoint.loss_scale == loss_scale
    assert checkpoint.manifest["components"]["master_params"] is True
    assert checkpoint.manifest["components"]["loss_scale"] is True
    assert restored is state


def test_state_checkpoint_rejects_missing_required_master_or_loss_scale():
    plan = tiny_plan()
    precision = axft.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )
    master = axft.make_master_params(plan.trainable, precision)
    state = bundle.init(master)

    with pytest.raises(ValueError, match="master_params"):
        axft.make_state_checkpoint(
            bundle,
            state,
            model_checkpoint_id="model-step-1",
            loss_scale=axft.init_loss_scale_state(precision),
        )
    with pytest.raises(ValueError, match="loss_scale"):
        axft.make_state_checkpoint(
            bundle,
            state,
            model_checkpoint_id="model-step-1",
            master_params=master,
        )


def test_state_checkpoint_requires_trust_before_opening_path(tmp_path):
    path = tmp_path / "missing.axopt"

    with pytest.raises(
        axft.OptimizerStateRestoreError,
        match="pickle checkpoints may execute code.*trusted",
    ):
        axft.load_state_checkpoint(path)


def test_state_checkpoint_save_and_load(tmp_path):
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    path = tmp_path / "optimizer.axopt"

    checkpoint = axft.save_state_checkpoint(
        path,
        bundle,
        state,
        model_checkpoint_id="model-step-1",
    )
    loaded = axft.load_state_checkpoint(path, trusted=True)
    restored = axft.load_state_checkpoint(
        path,
        bundle,
        model_checkpoint_id="model-step-1",
        trusted=True,
    )

    assert (
        loaded.manifest["plan_fingerprint"] == checkpoint.manifest["plan_fingerprint"]
    )
    assert loaded.manifest["model_checkpoint_id"] == "model-step-1"
    assert loaded.manifest["components"]["schedule_free"] is True
    assert restored is not None


def test_state_checkpoint_rejects_wrong_object_after_trusted_load(tmp_path):
    path = tmp_path / "wrong-object.axopt"
    path.write_bytes(pickle.dumps({"not": "an Auxinax checkpoint"}))

    with pytest.raises(
        axft.OptimizerStateRestoreError,
        match="does not contain an Auxinax checkpoint",
    ):
        axft.load_state_checkpoint(path, trusted=True)


def test_state_checkpoint_rejects_unknown_format_deterministically():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = replace(
        axft.make_state_checkpoint(
            bundle,
            bundle.init(plan.trainable),
            model_checkpoint_id="model-step-1",
        ),
        format="rollfast.finetune.optimizer_state",
    )

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="unsupported optimizer-state format"
    ):
        axft.restore_state_checkpoint(
            bundle, checkpoint, model_checkpoint_id="model-step-1"
        )


@pytest.mark.parametrize(
    ("model_state", "cause"),
    [
        ({"scale": float("inf")}, "nonfinite Python checkpoint scalar"),
        (
            functools.reduce(lambda tree, _: [tree], range(70), jnp.zeros(())),
            "maximum depth",
        ),
    ],
    ids=["nonfinite-scalar", "deep-tree"],
)
def test_state_checkpoint_keeps_trees_array_storage_cannot_describe(
    tmp_path, model_state, cause
):
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=5, schedule="constant")
    state = bundle.init(plan.trainable)
    path = tmp_path / "optimizer.axopt"

    checkpoint = axft.save_state_checkpoint(
        path,
        bundle,
        state,
        model_checkpoint_id="model-step-1",
        model_state=model_state,
    )
    restored = axft.load_state_checkpoint(
        path, bundle, model_checkpoint_id="model-step-1", trusted=True
    )

    assert "state_schema" not in checkpoint.manifest
    assert jax.tree.structure(restored) == jax.tree.structure(state)
    with pytest.raises(axft.OptimizerStateRestoreError, match=f"write failed.*{cause}"):
        axft.save_array_state_checkpoint(
            tmp_path / "optimizer.axarr", checkpoint, limits=ARRAY_LIMITS
        )


def test_schedule_free_checkpoint_rejects_missing_schedule_free_state():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
    )
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    missing_state = axft.OptimizerStateCheckpoint(
        manifest=checkpoint.manifest,
        state=(),
        metadata=checkpoint.metadata,
    )
    missing_metadata = axft.OptimizerStateCheckpoint(
        manifest={
            **checkpoint.manifest,
            "components": {
                **checkpoint.manifest["components"],
                "schedule_free": False,
            },
        },
        state=checkpoint.state,
        metadata=checkpoint.metadata,
    )

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="schedule-free optimizer state"
    ):
        axft.restore_state_checkpoint(
            bundle,
            missing_state,
            model_checkpoint_id="model-step-1",
        )
    with pytest.raises(
        axft.OptimizerStateRestoreError, match="schedule-free state metadata"
    ):
        axft.restore_state_checkpoint(
            bundle,
            missing_metadata,
            model_checkpoint_id="model-step-1",
        )


def test_state_manifest_contains_eval_views_and_averaging_configs():
    plan = tiny_plan()
    sharding = axft.ShardingPolicy(
        mesh_axes=("data", "model"),
        parameter_axes=("model",),
        state_placement="replicate_small_follow_large",
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        sharding=sharding,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
        swa=axft.SWAConfig(enabled=True, start_step=1),
    )
    manifest = axft.state_manifest(bundle)

    assert manifest["plan_fingerprint"] == bundle.report.fingerprint
    assert manifest["auxinax_revision"]
    assert manifest["model_checkpoint_id"] is None
    assert manifest["base_model_value_hash"] is None
    assert manifest["optimizer_profiles"] == ("adamw",)
    for removed_alias in (
        "fingerprint",
        "optimizer_config",
        "schedule_config",
        "accumulation_config",
        "precision_config",
        "sharding_config",
        "offload_policy",
        "quantization_metadata",
        "group_table",
    ):
        assert removed_alias not in manifest
    assert manifest["optimizer"] == bundle.optimizer_config.to_dict()
    assert manifest["schedule"] == bundle.schedule_config.to_dict()
    assert manifest["accumulation"] == bundle.accumulation_config.to_dict()
    assert manifest["precision"] == bundle.precision_config.to_dict()
    assert manifest["state_offload"] == bundle.offload_policy.to_dict()
    assert manifest["state_quantization"] == bundle.quantization_config.to_dict()
    assert manifest["groups"] == bundle.report.group_table()
    assert manifest["logical_id_table_hash"] == bundle.report.logical_id_table_hash
    assert manifest["model_state_structure_hash"] is None
    assert manifest["counters"] == {}
    assert manifest["serializable"] is True
    assert manifest["ema"]["enabled"] is True
    assert manifest["swa"]["enabled"] is True
    assert manifest["sharding"] == sharding.to_dict()
    assert set(manifest["eval_views"]) == {"optimizer", "ema", "swa"}


def test_state_checkpoint_manifest_records_runtime_counters():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=10, schedule="constant")
    counters = axft.StepCounters(
        microstep=jnp.asarray(3, dtype=jnp.int32),
        attempted_update=jnp.asarray(3, dtype=jnp.int32),
        successful_update=jnp.asarray(2, dtype=jnp.int32),
        schedule_step=jnp.asarray(2, dtype=jnp.int32),
        rank_step=jnp.asarray(2, dtype=jnp.int32),
        average_step=jnp.asarray(2, dtype=jnp.int32),
        loss_scale_growth_step=jnp.asarray(0, dtype=jnp.int32),
    )

    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-3",
        counters=counters,
    )

    assert checkpoint.manifest["counters"]["microstep"] == 3
    assert checkpoint.manifest["counters"]["successful_update"] == 2
    assert checkpoint.manifest["components"]["counters"] is True

    stale = replace(counters, schedule_step=jnp.int32(1))
    with pytest.raises(axft.OptimizerStateRestoreError, match="counters mismatch"):
        axft.restore_state_checkpoint(
            bundle,
            replace(checkpoint, counters=stale),
            model_checkpoint_id="model-step-3",
            applied_updates=2,
        )


@pytest.mark.parametrize("version", [None, 0, 2, True])
def test_strict_restore_rejects_unversioned_or_unknown_fingerprints(version):
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=4, schedule="constant")
    checkpoint = axft.make_state_checkpoint(
        bundle, bundle.init(plan.trainable), model_checkpoint_id="model"
    )
    manifest = dict(checkpoint.manifest)
    if version is None:
        del manifest["plan_fingerprint_version"]
    else:
        manifest["plan_fingerprint_version"] = version
    with pytest.raises(axft.OptimizerStateRestoreError, match="fingerprint version"):
        axft.restore_state_checkpoint(
            bundle, replace(checkpoint, manifest=manifest), model_checkpoint_id="model"
        )


def _low_precision_run(precision):
    plan = tiny_plan()
    plan = replace(
        plan,
        trainable=jax.tree.map(lambda x: x.astype(jnp.bfloat16), plan.trainable),
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )

    def loss(model, model_state, key):
        noise = jax.random.normal(key, ())
        value = jnp.sum(model["head"]["w"].astype(jnp.float32) ** 2) * (1 + noise**2)
        return value, {"updates": model_state["updates"] + 1}

    step = jax.jit(
        axft.make_finetune_update_step(
            loss, bundle, state_policy="microbatch_sequential"
        )
    )
    state = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"updates": jnp.asarray(0)}, rng_seed=5
    )
    params, state, _ = step(plan.trainable, state, plan.frozen)
    return bundle, step, params, state, plan.frozen


@pytest.mark.parametrize(
    "precision",
    (
        axft.PrecisionConfig(loss_scale="dynamic", static_loss_scale=8.0),
        axft.bf16_master_free_precision(),
    ),
    ids=("masters_and_loss_scale", "master_free_stochastic"),
)
def test_step_state_checkpoint_resumes_the_next_step_exactly(precision):
    bundle, step, params, state, frozen = _low_precision_run(precision)

    checkpoint = axft.make_step_state_checkpoint(
        bundle, state, model_checkpoint_id="model-step-1"
    )
    loaded = pickle.loads(pickle.dumps(checkpoint))
    axft.restore_state_checkpoint(
        bundle, loaded, model_checkpoint_id="model-step-1", applied_updates=1
    )
    resumed = axft.step_state_from_checkpoint(loaded)

    assert checkpoint.manifest["components"]["rng"] is True
    assert checkpoint.manifest["counters"]["successful_update"] == 1
    expected = step(params, state, frozen)
    actual = step(params, resumed, frozen)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert jnp.array_equal(left, right)


def test_step_state_from_checkpoint_rejects_a_plain_optimizer_checkpoint():
    bundle, _, _, state, _ = _low_precision_run(axft.bf16_mixed_precision())

    plain = axft.make_state_checkpoint(
        bundle,
        state.optimizer_state,
        model_checkpoint_id="model-step-1",
        master_params=state.master_params,
    )
    with pytest.raises(axft.OptimizerStateRestoreError, match="counters and RNG"):
        axft.step_state_from_checkpoint(plain)


def test_low_precision_checkpoints_require_rounding_rng_and_warn_without_masters():
    bundle, _, _, state, _ = _low_precision_run(axft.bf16_master_free_precision())
    with pytest.raises(ValueError, match="stochastic"):
        axft.make_state_checkpoint(
            bundle, state.optimizer_state, model_checkpoint_id="model-step-1"
        )

    bundle, _, _, state, _ = _low_precision_run(axft.bf16_mixed_precision())
    with pytest.warns(UserWarning, match="checkpoint omits them"):
        axft.make_state_checkpoint(
            bundle, state.optimizer_state, model_checkpoint_id="model-step-1"
        )


def test_rank_controller_arrays_survive_a_step_checkpoint(tmp_path):
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=6)
    ctl = axft.make_adalora_controller(
        {"layer": 2},
        total_steps=6,
        config=axft.AdaLoRAControllerConfig(target_budget=1),
    )
    factors = {
        "layer": axft.AdaLoRATriplet(jnp.eye(2), jnp.array([0.5, 1.0]), jnp.eye(2))
    }
    initial = axft.init_finetune_step_state(
        bundle, plan.trainable, adalora_state=ctl.init(factors)
    )
    state = replace(
        initial, adalora_state=ctl.update(initial.adalora_state, factors, factors)
    )

    def checkpoint(s):
        return axft.make_step_state_checkpoint(bundle, s, model_checkpoint_id="rank")

    path = tmp_path / "ranks"
    axft.save_array_state_checkpoint(path, checkpoint(state), limits=ARRAY_LIMITS)
    restored = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=checkpoint(initial),
        model_checkpoint_id="rank",
        limits=ARRAY_LIMITS,
    )
    next_rank = ctl.update(
        axft.step_state_from_checkpoint(restored).adalora_state, factors, factors
    )
    _assert_tree_allclose(next_rank, ctl.update(state.adalora_state, factors, factors))


def test_quant_routing_serialization_roundtrip_and_rng_schema(tmp_path):
    from dataclasses import dataclass

    from .helpers import TinyGroup, TinyPlan

    q_plan = TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=jnp.float32),
            "scale": jnp.ones((4, 1), dtype=jnp.float32),
        },
        labels={"w": "backbone_decay", "scale": "quant_scale"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "quant_scale": TinyGroup(
                "quant_scale", "backbone", 0, 1.0, False, ("quant.scale",)
            ),
        },
    )

    # 1. SAMConfig / ASAMConfig perturb_quant_params to_dict/from_dict + legacy absence default False.
    for cfg_cls in (axft.SAMConfig, axft.ASAMConfig):
        cfg = cfg_cls(rho=0.1, perturb_quant_params=True)
        d = cfg.to_dict()
        assert d["perturb_quant_params"] is True
        assert cfg_cls.from_dict(d).perturb_quant_params is True
        legacy_d = {k: v for k, v in d.items() if k != "perturb_quant_params"}
        assert cfg_cls.from_dict(legacy_d).perturb_quant_params is False

    # 2. Pickle round-trip for 4-field RNGStreams, FreezeGroupsState, single-outer Schedule-Free,
    # and mixed-adamw kron_adam.
    for name, method in (
        ("sf_freeze", axft.ScheduleFreeConfig()),
        ("kron_mixed", axft.KronConfig(beta=0.85)),
    ):
        proj = lambda p: jax.tree.map(lambda x: jnp.clip(x, -2.0, 2.0), p)
        bundle = axft.compile_optimizer(
            q_plan,
            method=method,
            optimizer=axft.OptimizerConfig(base_lr=1e-3, b1=0.88),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
            group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
            project_params_fn=proj,
        )
        step_state = axft.init_finetune_step_state(
            bundle, q_plan.trainable, rng_seed=11
        )
        ckpt = axft.make_step_state_checkpoint(
            bundle, step_state, model_checkpoint_id=f"ckpt-{name}"
        )
        path = tmp_path / f"{name}.axopt"
        axft.save_state_checkpoint(
            path,
            bundle,
            step_state.optimizer_state,
            model_checkpoint_id=f"ckpt-{name}",
            master_params=step_state.master_params,
            accumulation=step_state.accumulation,
            model_state=step_state.model_state,
            loss_scale=step_state.loss_scale,
            rng=step_state.rng,
            counters=step_state.counters,
        )
        restored = axft.load_state_checkpoint(
            path, bundle, model_checkpoint_id=f"ckpt-{name}", trusted=True
        )
        assert restored is not None
        loaded = axft.load_state_checkpoint(path, trusted=True)
        assert jnp.array_equal(loaded.rng.quantization, step_state.rng.quantization)
        # has_project_params_fn mismatch is rejected.
        bundle_no_proj = axft.compile_optimizer(
            q_plan,
            method=method,
            optimizer=axft.OptimizerConfig(base_lr=1e-3, b1=0.88),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
            group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
        )
        with pytest.raises(
            axft.OptimizerStateRestoreError, match="has_project_params_fn"
        ):
            axft.restore_state_checkpoint(
                bundle_no_proj, ckpt, model_checkpoint_id=f"ckpt-{name}"
            )
        if name == "kron_mixed":
            assert ckpt.manifest["method_config"]["adam_b1"] == pytest.approx(0.88)
            other_b1 = axft.compile_optimizer(
                q_plan,
                method=method,
                optimizer=axft.OptimizerConfig(base_lr=1e-3, b1=0.77),
                schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
                group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
                project_params_fn=proj,
            )
            with pytest.raises(
                axft.OptimizerStateRestoreError, match="compatibility mismatch"
            ):
                axft.restore_state_checkpoint(
                    other_b1, ckpt, model_checkpoint_id=f"ckpt-{name}"
                )

    # 3. A 3-field RNGStreams payload is rejected by strict schema matching.
    plain_plan = tiny_plan()
    plain_bundle = axft.adamw_from_plan(plain_plan, total_steps=5, schedule="constant")

    @dataclass(frozen=True)
    class _Legacy3RNG:
        forward: object
        sam: object
        stochastic_rounding: object

    ss_ref = axft.init_finetune_step_state(
        plain_bundle, plain_plan.trainable, rng_seed=3
    )
    ckpt_ref = axft.make_step_state_checkpoint(
        plain_bundle, ss_ref, model_checkpoint_id="m-rng"
    )
    rng_3 = _Legacy3RNG(
        ss_ref.rng.forward, ss_ref.rng.sam, ss_ref.rng.stochastic_rounding
    )
    bad_rng_ckpt = replace(ckpt_ref, rng=rng_3)
    with pytest.raises(axft.OptimizerStateRestoreError):
        axft.restore_state_checkpoint(
            plain_bundle,
            bad_rng_ckpt,
            template=ckpt_ref,
            model_checkpoint_id="m-rng",
        )


def test_restore_validates_optimizer_caution_strictly():
    plan = tiny_plan()
    bundle_off = axft.adamw_from_plan(plan, total_steps=5, schedule="constant")
    bundle_on = axft.adamw_from_plan(
        plan, total_steps=5, schedule="constant", caution=True
    )
    ckpt_off = axft.make_state_checkpoint(
        bundle_off, bundle_off.init(plan.trainable), model_checkpoint_id="m-caution"
    )
    ckpt_on = axft.make_state_checkpoint(
        bundle_on, bundle_on.init(plan.trainable), model_checkpoint_id="m-caution"
    )

    with pytest.raises(axft.OptimizerStateRestoreError, match="'optimizer'"):
        axft.restore_state_checkpoint(
            bundle_on, ckpt_off, model_checkpoint_id="m-caution"
        )
    with pytest.raises(axft.OptimizerStateRestoreError, match="'optimizer'"):
        axft.restore_state_checkpoint(
            bundle_off, ckpt_on, model_checkpoint_id="m-caution"
        )
    assert (
        axft.restore_state_checkpoint(
            bundle_on, ckpt_on, model_checkpoint_id="m-caution"
        )
        is ckpt_on.state
    )


def test_restore_allows_unary_to_dynamic_projector_mode_and_records_informational_flag():
    plan = tiny_plan()
    unary_bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=lambda p: p,
        project_params_takes_frozen=False,
    )
    dynamic_bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=lambda p, f: p,
        project_params_takes_frozen=True,
    )
    no_proj_bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
    )
    assert unary_bundle.manifest()["project_params_takes_frozen"] is False
    assert dynamic_bundle.manifest()["project_params_takes_frozen"] is True
    assert no_proj_bundle.manifest()["project_params_takes_frozen"] is False

    unary_ckpt = axft.make_state_checkpoint(
        unary_bundle, unary_bundle.init(plan.trainable), model_checkpoint_id="m-proj"
    )
    dynamic_ckpt = axft.make_state_checkpoint(
        dynamic_bundle,
        dynamic_bundle.init(plan.trainable),
        model_checkpoint_id="m-proj",
    )

    # Informational project_params_takes_frozen allows strict unary <-> dynamic resume.
    assert (
        axft.restore_state_checkpoint(
            dynamic_bundle, unary_ckpt, model_checkpoint_id="m-proj"
        )
        is unary_ckpt.state
    )
    assert (
        axft.restore_state_checkpoint(
            unary_bundle, dynamic_ckpt, model_checkpoint_id="m-proj"
        )
        is dynamic_ckpt.state
    )
    # Omitting project_params_fn entirely is still rejected via has_project_params_fn.
    with pytest.raises(axft.OptimizerStateRestoreError, match="has_project_params_fn"):
        axft.restore_state_checkpoint(
            no_proj_bundle, dynamic_ckpt, model_checkpoint_id="m-proj"
        )
