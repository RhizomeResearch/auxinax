import functools
import pickle
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

import auxinax.training as axt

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
    bundle = axt.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        ema=axt.EMAConfig(enabled=True, decay=0.5),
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

    checkpoint = axt.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="model-step-1",
        metadata={"epoch": 1},
    )
    assert checkpoint.format == "auxinax.training.optimizer_state"
    restored = axt.restore_state_checkpoint(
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
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    other = axt.adamw_from_plan(
        tiny_lora_plan(),
        total_steps=10,
        schedule="constant",
    )

    with pytest.raises(axt.OptimizerStateRestoreError, match="fingerprint mismatch"):
        axt.restore_state_checkpoint(
            other,
            checkpoint,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_mismatched_model_checkpoint_id():
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )

    with pytest.raises(
        axt.OptimizerStateRestoreError, match="model checkpoint mismatch"
    ):
        axt.restore_state_checkpoint(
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
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.schedule_free_adam_from_plan(plan, **schedule_free_kwargs)
    elif case == "schedule_free_to_adamw":
        saved = axt.schedule_free_adam_from_plan(plan, **schedule_free_kwargs)
        target = axt.adamw_from_plan(plan, **adamw_kwargs)
    elif case == "schedule_kind":
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.adamw_from_plan(plan, total_steps=10, schedule="linear")
    elif case == "schedule_length":
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.adamw_from_plan(plan, total_steps=11, schedule="constant")
    elif case == "accumulation":
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.adamw_from_plan(plan, **adamw_kwargs, accumulation_steps=2)
    elif case == "moment_dtype":
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.adamw_from_plan(plan, **adamw_kwargs, moment_dtype=jnp.bfloat16)
    elif case == "ema":
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.adamw_from_plan(
            plan, **adamw_kwargs, ema=axt.EMAConfig(enabled=True)
        )
    elif case == "swa":
        saved = axt.adamw_from_plan(plan, **adamw_kwargs)
        target = axt.adamw_from_plan(
            plan, **adamw_kwargs, swa=axt.SWAConfig(enabled=True, start_step=1)
        )
    elif case == "kron_geometry":
        saved = axt.hybrid_kron_adam_from_plan(
            plan, total_steps=10, preconditioner_mode="EQ"
        )
        target = axt.hybrid_kron_adam_from_plan(
            plan, total_steps=10, preconditioner_mode="QUAD"
        )
    else:
        saved = axt.schedule_free_adam_from_plan(
            plan, **schedule_free_kwargs, weighting_mode="practical"
        )
        target = axt.schedule_free_adam_from_plan(
            plan, **schedule_free_kwargs, weighting_mode="theoretical"
        )

    checkpoint = axt.make_state_checkpoint(
        saved,
        saved.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )

    with pytest.raises(axt.OptimizerStateRestoreError, match=field):
        axt.restore_state_checkpoint(
            target,
            checkpoint,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_non_strict_allows_state_defining_mismatch():
    plan = tiny_plan()
    saved = axt.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
    )
    target = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    state = saved.init(plan.trainable)
    checkpoint = axt.make_state_checkpoint(
        saved,
        state,
        model_checkpoint_id="model-step-1",
    )

    restored = axt.restore_state_checkpoint(
        target,
        checkpoint,
        model_checkpoint_id="model-step-1",
        strict=False,
    )

    assert restored is state


def test_state_checkpoint_non_strict_still_validates_schema():
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axt.OptimizerStateCheckpoint(
        manifest={},
        state=bundle.init(plan.trainable),
        format="other",
    )

    with pytest.raises(axt.OptimizerStateRestoreError, match="unsupported.*format"):
        axt.restore_state_checkpoint(
            bundle,
            checkpoint,
            model_checkpoint_id="model-step-1",
            strict=False,
        )


def test_state_checkpoint_rejects_missing_compatibility_field():
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incomplete_manifest = dict(checkpoint.manifest)
    del incomplete_manifest["gradient_policy"]
    incomplete = axt.OptimizerStateCheckpoint(
        manifest=incomplete_manifest,
        state=checkpoint.state,
        metadata=checkpoint.metadata,
    )

    with pytest.raises(
        axt.OptimizerStateRestoreError,
        match="missing compatibility field 'gradient_policy'",
    ):
        axt.restore_state_checkpoint(
            bundle,
            incomplete,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_missing_has_project_params_fn():
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incomplete_manifest = {
        k: v for k, v in checkpoint.manifest.items() if k != "has_project_params_fn"
    }
    incomplete = replace(checkpoint, manifest=incomplete_manifest)

    with pytest.raises(
        axt.OptimizerStateRestoreError,
        match="missing compatibility field 'has_project_params_fn'",
    ):
        axt.restore_state_checkpoint(
            bundle,
            incomplete,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_mismatched_sharding_policy():
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        sharding=axt.ShardingPolicy(mesh_axes=("data",)),
    )
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    other = axt.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        sharding=axt.ShardingPolicy(mesh_axes=("data", "model")),
    )

    with pytest.raises(axt.OptimizerStateRestoreError, match="sharding mismatch"):
        axt.restore_state_checkpoint(
            other,
            checkpoint,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_rejects_mismatched_logical_id_table_hash():
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incompatible = axt.OptimizerStateCheckpoint(
        manifest={
            **checkpoint.manifest,
            "logical_id_table_hash": "other-logical-table",
        },
        state=checkpoint.state,
        metadata=checkpoint.metadata,
    )

    with pytest.raises(
        axt.OptimizerStateRestoreError, match="logical-ID table mismatch"
    ):
        axt.restore_state_checkpoint(
            bundle,
            incompatible,
            model_checkpoint_id="model-step-1",
        )


def test_strict_restore_rejects_in_place_edits_to_nested_method_config():
    plan = tiny_plan()
    bundle = axt.schedule_free_adam_from_plan(plan, total_steps=10, sf_b1=0.9)
    checkpoint = axt.make_state_checkpoint(
        bundle, bundle.init(plan.trainable), model_checkpoint_id="model-1"
    )
    checkpoint.manifest["method_config"]["config"]["sf_b1"] = 0.8
    with pytest.raises(axt.OptimizerStateRestoreError, match="method_config"):
        axt.restore_state_checkpoint(bundle, checkpoint, model_checkpoint_id="model-1")


def test_state_checkpoint_rejects_mismatched_quantization_metadata():
    from auxinax import Blockwise8Codec

    plan = tiny_plan()
    bundle = axt.adamw8_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        state_quantization=axt.StateQuantizationConfig(
            enabled=True,
            codec=Blockwise8Codec(
                block_size=16,
                min_size=1,
                stochastic_rounding=False,
            ),
        ),
    )
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    incompatible = axt.OptimizerStateCheckpoint(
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
        axt.OptimizerStateRestoreError, match="quantization metadata mismatch"
    ):
        axt.restore_state_checkpoint(
            bundle,
            incompatible,
            model_checkpoint_id="model-step-1",
        )


def test_state_checkpoint_includes_required_master_and_loss_scale_components():
    plan = tiny_plan()
    precision = axt.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
    )
    bundle = axt.compile_optimizer(
        plan,
        optimizer=axt.OptimizerConfig(weight_decay=0.0),
        schedule=axt.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axt.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )
    master = axt.make_master_params(plan.trainable, precision)
    loss_scale = axt.init_loss_scale_state(precision)
    state = bundle.init(master)

    checkpoint = axt.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="model-step-1",
        master_params=master,
        loss_scale=loss_scale,
    )
    restored = axt.restore_state_checkpoint(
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
    precision = axt.PrecisionConfig(
        master_params="always",
        loss_scale="dynamic",
    )
    bundle = axt.compile_optimizer(
        plan,
        optimizer=axt.OptimizerConfig(weight_decay=0.0),
        schedule=axt.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axt.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )
    master = axt.make_master_params(plan.trainable, precision)
    state = bundle.init(master)

    with pytest.raises(ValueError, match="master_params"):
        axt.make_state_checkpoint(
            bundle,
            state,
            model_checkpoint_id="model-step-1",
            loss_scale=axt.init_loss_scale_state(precision),
        )
    with pytest.raises(ValueError, match="loss_scale"):
        axt.make_state_checkpoint(
            bundle,
            state,
            model_checkpoint_id="model-step-1",
            master_params=master,
        )


def test_state_checkpoint_requires_trust_before_opening_path(tmp_path):
    path = tmp_path / "missing.axopt"

    with pytest.raises(
        axt.OptimizerStateRestoreError,
        match="pickle checkpoints may execute code.*trusted",
    ):
        axt.load_state_checkpoint(path)


def test_state_checkpoint_save_and_load(tmp_path):
    plan = tiny_plan()
    bundle = axt.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    path = tmp_path / "optimizer.axopt"

    checkpoint = axt.save_state_checkpoint(
        path,
        bundle,
        state,
        model_checkpoint_id="model-step-1",
    )
    loaded = axt.load_state_checkpoint(path, trusted=True)
    restored = axt.load_state_checkpoint(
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
        axt.OptimizerStateRestoreError,
        match="does not contain an Auxinax checkpoint",
    ):
        axt.load_state_checkpoint(path, trusted=True)


@pytest.mark.parametrize(
    "old_format",
    ["rollfast.finetune.optimizer_state", "auxinax.finetune.optimizer_state"],
)
def test_state_checkpoint_rejects_unknown_format_deterministically(old_format):
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    checkpoint = replace(
        axt.make_state_checkpoint(
            bundle,
            bundle.init(plan.trainable),
            model_checkpoint_id="model-step-1",
        ),
        format=old_format,
    )

    with pytest.raises(
        axt.OptimizerStateRestoreError, match="unsupported optimizer-state format"
    ):
        axt.restore_state_checkpoint(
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
    bundle = axt.adamw_from_plan(plan, total_steps=5, schedule="constant")
    state = bundle.init(plan.trainable)
    path = tmp_path / "optimizer.axopt"

    checkpoint = axt.save_state_checkpoint(
        path,
        bundle,
        state,
        model_checkpoint_id="model-step-1",
        model_state=model_state,
    )
    restored = axt.load_state_checkpoint(
        path, bundle, model_checkpoint_id="model-step-1", trusted=True
    )

    assert "state_schema" not in checkpoint.manifest
    assert jax.tree.structure(restored) == jax.tree.structure(state)
    with pytest.raises(axt.OptimizerStateRestoreError, match=f"write failed.*{cause}"):
        axt.save_array_state_checkpoint(
            tmp_path / "optimizer.axarr", checkpoint, limits=ARRAY_LIMITS
        )


def test_schedule_free_checkpoint_rejects_missing_schedule_free_state():
    plan = tiny_plan()
    bundle = axt.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
    )
    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-1",
    )
    missing_state = axt.OptimizerStateCheckpoint(
        manifest=checkpoint.manifest,
        state=(),
        metadata=checkpoint.metadata,
    )
    missing_metadata = axt.OptimizerStateCheckpoint(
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
        axt.OptimizerStateRestoreError, match="schedule-free optimizer state"
    ):
        axt.restore_state_checkpoint(
            bundle,
            missing_state,
            model_checkpoint_id="model-step-1",
        )
    with pytest.raises(
        axt.OptimizerStateRestoreError, match="schedule-free state metadata"
    ):
        axt.restore_state_checkpoint(
            bundle,
            missing_metadata,
            model_checkpoint_id="model-step-1",
        )


def test_state_manifest_contains_eval_views_and_averaging_configs():
    plan = tiny_plan()
    sharding = axt.ShardingPolicy(
        mesh_axes=("data", "model"),
        parameter_axes=("model",),
        state_placement="replicate_small_follow_large",
    )
    bundle = axt.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        sharding=sharding,
        ema=axt.EMAConfig(enabled=True, decay=0.5),
        swa=axt.SWAConfig(enabled=True, start_step=1),
    )
    manifest = axt.state_manifest(bundle)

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
    bundle = axt.adamw_from_plan(plan, total_steps=10, schedule="constant")
    counters = axt.StepCounters(
        microstep=jnp.asarray(3, dtype=jnp.int32),
        attempted_update=jnp.asarray(3, dtype=jnp.int32),
        successful_update=jnp.asarray(2, dtype=jnp.int32),
        schedule_step=jnp.asarray(2, dtype=jnp.int32),
        rank_step=jnp.asarray(2, dtype=jnp.int32),
        average_step=jnp.asarray(2, dtype=jnp.int32),
        loss_scale_growth_step=jnp.asarray(0, dtype=jnp.int32),
    )

    checkpoint = axt.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="model-step-3",
        counters=counters,
    )

    assert checkpoint.manifest["counters"]["microstep"] == 3
    assert checkpoint.manifest["counters"]["successful_update"] == 2
    assert checkpoint.manifest["components"]["counters"] is True

    stale = replace(counters, schedule_step=jnp.int32(1))
    with pytest.raises(axt.OptimizerStateRestoreError, match="counters mismatch"):
        axt.restore_state_checkpoint(
            bundle,
            replace(checkpoint, counters=stale),
            model_checkpoint_id="model-step-3",
            applied_updates=2,
        )


@pytest.mark.parametrize("version", [None, 0, 2, True])
def test_strict_restore_rejects_unversioned_or_unknown_fingerprints(version):
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=4, schedule="constant")
    checkpoint = axt.make_state_checkpoint(
        bundle, bundle.init(plan.trainable), model_checkpoint_id="model"
    )
    manifest = dict(checkpoint.manifest)
    if version is None:
        del manifest["plan_fingerprint_version"]
    else:
        manifest["plan_fingerprint_version"] = version
    with pytest.raises(axt.OptimizerStateRestoreError, match="fingerprint version"):
        axt.restore_state_checkpoint(
            bundle, replace(checkpoint, manifest=manifest), model_checkpoint_id="model"
        )


def _low_precision_run(precision):
    plan = tiny_plan()
    plan = replace(
        plan,
        trainable=jax.tree.map(lambda x: x.astype(jnp.bfloat16), plan.trainable),
    )
    bundle = axt.compile_optimizer(
        plan,
        optimizer=axt.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axt.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axt.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )

    def loss(model, model_state, key):
        noise = jax.random.normal(key, ())
        value = jnp.sum(model["head"]["w"].astype(jnp.float32) ** 2) * (1 + noise**2)
        return value, {"updates": model_state["updates"] + 1}

    step = jax.jit(
        axt.make_train_step(loss, bundle, state_policy="microbatch_sequential")
    )
    state = axt.init_train_state(
        bundle, plan.trainable, model_state={"updates": jnp.asarray(0)}, rng_seed=5
    )
    params, state, _ = step(plan.trainable, state, plan.frozen)
    return bundle, step, params, state, plan.frozen


@pytest.mark.parametrize(
    "precision",
    (
        axt.PrecisionConfig(loss_scale="dynamic", static_loss_scale=8.0),
        axt.bf16_master_free_precision(),
    ),
    ids=("masters_and_loss_scale", "master_free_stochastic"),
)
def test_step_state_checkpoint_resumes_the_next_step_exactly(precision):
    bundle, step, params, state, frozen = _low_precision_run(precision)

    checkpoint = axt.make_step_state_checkpoint(
        bundle, state, model_checkpoint_id="model-step-1"
    )
    loaded = pickle.loads(pickle.dumps(checkpoint))
    axt.restore_state_checkpoint(
        bundle, loaded, model_checkpoint_id="model-step-1", applied_updates=1
    )
    resumed = axt.step_state_from_checkpoint(loaded)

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
    bundle, _, _, state, _ = _low_precision_run(axt.bf16_mixed_precision())

    plain = axt.make_state_checkpoint(
        bundle,
        state.optimizer_state,
        model_checkpoint_id="model-step-1",
        master_params=state.master_params,
    )
    with pytest.raises(axt.OptimizerStateRestoreError, match="counters and RNG"):
        axt.step_state_from_checkpoint(plain)


def test_low_precision_checkpoints_require_rounding_rng_and_warn_without_masters():
    bundle, _, _, state, _ = _low_precision_run(axt.bf16_master_free_precision())
    with pytest.raises(ValueError, match="stochastic"):
        axt.make_state_checkpoint(
            bundle, state.optimizer_state, model_checkpoint_id="model-step-1"
        )

    bundle, _, _, state, _ = _low_precision_run(axt.bf16_mixed_precision())
    with pytest.warns(UserWarning, match="checkpoint omits them"):
        axt.make_state_checkpoint(
            bundle, state.optimizer_state, model_checkpoint_id="model-step-1"
        )


def test_rank_controller_arrays_survive_a_step_checkpoint(tmp_path):
    plan = tiny_plan()
    bundle = axt.adamw_from_plan(plan, total_steps=6)
    ctl = axt.make_adalora_controller(
        {"layer": 2},
        total_steps=6,
        config=axt.AdaLoRAControllerConfig(target_budget=1),
    )
    factors = {
        "layer": axt.AdaLoRATriplet(jnp.eye(2), jnp.array([0.5, 1.0]), jnp.eye(2))
    }
    initial = axt.init_train_state(
        bundle, plan.trainable, adalora_state=ctl.init(factors)
    )
    state = replace(
        initial, adalora_state=ctl.update(initial.adalora_state, factors, factors)
    )

    def checkpoint(s):
        return axt.make_step_state_checkpoint(bundle, s, model_checkpoint_id="rank")

    path = tmp_path / "ranks"
    axt.save_array_state_checkpoint(path, checkpoint(state), limits=ARRAY_LIMITS)
    restored = axt.load_array_state_checkpoint(
        path,
        bundle,
        template=checkpoint(initial),
        model_checkpoint_id="rank",
        limits=ARRAY_LIMITS,
    )
    next_rank = ctl.update(
        axt.step_state_from_checkpoint(restored).adalora_state, factors, factors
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
    for cfg_cls in (axt.SAMConfig, axt.ASAMConfig):
        cfg = cfg_cls(rho=0.1, perturb_quant_params=True)
        d = cfg.to_dict()
        assert d["perturb_quant_params"] is True
        assert cfg_cls.from_dict(d).perturb_quant_params is True
        legacy_d = {k: v for k, v in d.items() if k != "perturb_quant_params"}
        assert cfg_cls.from_dict(legacy_d).perturb_quant_params is False

    # 2. Pickle round-trip for 4-field RNGStreams, FreezeGroupsState, single-outer Schedule-Free,
    # and mixed-adamw kron_adam.
    for name, method in (
        ("sf_freeze", axt.ScheduleFreeConfig()),
        ("kron_mixed", axt.KronConfig(beta=0.85)),
    ):
        proj = lambda p: jax.tree.map(lambda x: jnp.clip(x, -2.0, 2.0), p)
        bundle = axt.compile_optimizer(
            q_plan,
            method=method,
            optimizer=axt.OptimizerConfig(base_lr=1e-3, b1=0.88),
            schedule=axt.ScheduleConfig(kind="constant", total_steps=6),
            group_rules=(axt.GroupRule(tag="quant.scale", freeze_after_steps=2),),
            project_params_fn=proj,
        )
        step_state = axt.init_train_state(bundle, q_plan.trainable, rng_seed=11)
        ckpt = axt.make_step_state_checkpoint(
            bundle, step_state, model_checkpoint_id=f"ckpt-{name}"
        )
        path = tmp_path / f"{name}.axopt"
        axt.save_state_checkpoint(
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
        restored = axt.load_state_checkpoint(
            path, bundle, model_checkpoint_id=f"ckpt-{name}", trusted=True
        )
        assert restored is not None
        loaded = axt.load_state_checkpoint(path, trusted=True)
        assert jnp.array_equal(loaded.rng.quantization, step_state.rng.quantization)
        # has_project_params_fn mismatch is rejected.
        bundle_no_proj = axt.compile_optimizer(
            q_plan,
            method=method,
            optimizer=axt.OptimizerConfig(base_lr=1e-3, b1=0.88),
            schedule=axt.ScheduleConfig(kind="constant", total_steps=6),
            group_rules=(axt.GroupRule(tag="quant.scale", freeze_after_steps=2),),
        )
        with pytest.raises(
            axt.OptimizerStateRestoreError, match="has_project_params_fn"
        ):
            axt.restore_state_checkpoint(
                bundle_no_proj, ckpt, model_checkpoint_id=f"ckpt-{name}"
            )
        if name == "kron_mixed":
            assert ckpt.manifest["method_config"]["adam_b1"] == pytest.approx(0.88)
            other_b1 = axt.compile_optimizer(
                q_plan,
                method=method,
                optimizer=axt.OptimizerConfig(base_lr=1e-3, b1=0.77),
                schedule=axt.ScheduleConfig(kind="constant", total_steps=6),
                group_rules=(axt.GroupRule(tag="quant.scale", freeze_after_steps=2),),
                project_params_fn=proj,
            )
            with pytest.raises(
                axt.OptimizerStateRestoreError, match="compatibility mismatch"
            ):
                axt.restore_state_checkpoint(
                    other_b1, ckpt, model_checkpoint_id=f"ckpt-{name}"
                )

    # 3. A 3-field RNGStreams payload is rejected by strict schema matching.
    plain_plan = tiny_plan()
    plain_bundle = axt.adamw_from_plan(plain_plan, total_steps=5, schedule="constant")

    @dataclass(frozen=True)
    class _Legacy3RNG:
        forward: object
        sam: object
        stochastic_rounding: object

    ss_ref = axt.init_train_state(plain_bundle, plain_plan.trainable, rng_seed=3)
    ckpt_ref = axt.make_step_state_checkpoint(
        plain_bundle, ss_ref, model_checkpoint_id="m-rng"
    )
    rng_3 = _Legacy3RNG(
        ss_ref.rng.forward, ss_ref.rng.sam, ss_ref.rng.stochastic_rounding
    )
    bad_rng_ckpt = replace(ckpt_ref, rng=rng_3)
    with pytest.raises(axt.OptimizerStateRestoreError):
        axt.restore_state_checkpoint(
            plain_bundle,
            bad_rng_ckpt,
            template=ckpt_ref,
            model_checkpoint_id="m-rng",
        )


def test_restore_validates_optimizer_caution_strictly():
    plan = tiny_plan()
    bundle_off = axt.adamw_from_plan(plan, total_steps=5, schedule="constant")
    bundle_on = axt.adamw_from_plan(
        plan, total_steps=5, schedule="constant", caution=True
    )
    ckpt_off = axt.make_state_checkpoint(
        bundle_off, bundle_off.init(plan.trainable), model_checkpoint_id="m-caution"
    )
    ckpt_on = axt.make_state_checkpoint(
        bundle_on, bundle_on.init(plan.trainable), model_checkpoint_id="m-caution"
    )

    with pytest.raises(axt.OptimizerStateRestoreError, match="'optimizer'"):
        axt.restore_state_checkpoint(
            bundle_on, ckpt_off, model_checkpoint_id="m-caution"
        )
    with pytest.raises(axt.OptimizerStateRestoreError, match="'optimizer'"):
        axt.restore_state_checkpoint(
            bundle_off, ckpt_on, model_checkpoint_id="m-caution"
        )
    assert (
        axt.restore_state_checkpoint(
            bundle_on, ckpt_on, model_checkpoint_id="m-caution"
        )
        is ckpt_on.state
    )


def test_restore_allows_unary_to_dynamic_projector_mode_and_records_informational_flag():
    plan = tiny_plan()
    unary_bundle = axt.compile_optimizer(
        plan,
        schedule=axt.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=lambda p: p,
        project_params_takes_frozen=False,
    )
    dynamic_bundle = axt.compile_optimizer(
        plan,
        schedule=axt.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=lambda p, f: p,
        project_params_takes_frozen=True,
    )
    no_proj_bundle = axt.compile_optimizer(
        plan,
        schedule=axt.ScheduleConfig(kind="constant", total_steps=6),
    )
    assert unary_bundle.manifest()["project_params_takes_frozen"] is False
    assert dynamic_bundle.manifest()["project_params_takes_frozen"] is True
    assert no_proj_bundle.manifest()["project_params_takes_frozen"] is False

    unary_ckpt = axt.make_state_checkpoint(
        unary_bundle, unary_bundle.init(plan.trainable), model_checkpoint_id="m-proj"
    )
    dynamic_ckpt = axt.make_state_checkpoint(
        dynamic_bundle,
        dynamic_bundle.init(plan.trainable),
        model_checkpoint_id="m-proj",
    )

    # Informational project_params_takes_frozen allows strict unary <-> dynamic resume.
    assert (
        axt.restore_state_checkpoint(
            dynamic_bundle, unary_ckpt, model_checkpoint_id="m-proj"
        )
        is unary_ckpt.state
    )
    assert (
        axt.restore_state_checkpoint(
            unary_bundle, dynamic_ckpt, model_checkpoint_id="m-proj"
        )
        is dynamic_ckpt.state
    )
    # Omitting project_params_fn entirely is still rejected via has_project_params_fn.
    with pytest.raises(axt.OptimizerStateRestoreError, match="has_project_params_fn"):
        axt.restore_state_checkpoint(
            no_proj_bundle, dynamic_ckpt, model_checkpoint_id="m-proj"
        )
