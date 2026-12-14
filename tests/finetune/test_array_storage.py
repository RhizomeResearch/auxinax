"""Strict optimizer checkpoint restoration and non-executable storage tests."""

import copy
import errno
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import auxinax.finetune as axft
from auxinax import apply_updates
from auxinax.finetune import array_storage
from auxinax.finetune._checkpoint_tree import checkpoint_parts, describe_tree
from auxinax.utils import zeros_like_preserving_sharding

from .helpers import (
    ARRAY_LIMITS,
    TinyGroup,
    TinyPlan,
    fingerprint_process,
    ones_like_trainable,
    tiny_plan,
)

requires_four_devices = pytest.mark.skipif(
    jax.local_device_count() < 4, reason="requires four devices"
)


def _bundle(*, averaging=False, dtype=jnp.float32):
    plan = tiny_plan()
    averages = {
        "ema": axft.EMAConfig(enabled=averaging),
        "swa": axft.SWAConfig(enabled=averaging, start_step=0 if averaging else None),
    }
    if dtype == jnp.float32:
        bundle = axft.adamw_from_plan(
            plan, total_steps=5, schedule="constant", **averages
        )
    else:
        plan = replace(
            plan, trainable=jax.tree.map(lambda x: x.astype(dtype), plan.trainable)
        )
        bundle = axft.compile_optimizer(
            plan,
            optimizer=axft.OptimizerConfig(),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=5),
            gradient_policy=axft.GradientPolicy(nonfinite="none"),
            **averages,
        )
    return plan, bundle


def _checkpoints(plan, bundle):
    state = bundle.init(plan.trainable)
    _, state = bundle.update(ones_like_trainable(plan.trainable), state, plan.trainable)
    saved = axft.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="training-model-1",
        base_model_value_hash="model-digest",
        counters={"successful_update": 1},
        rng=axft.init_rng_streams(jax.random.key(123)),
    )
    template = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="training-model-1",
        base_model_value_hash="model-digest",
        counters={"successful_update": 0},
        rng=axft.init_rng_streams(jax.random.key(0)),
    )
    return saved, template


def _shape_only(tree):
    return jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=leaf.sharding
        ),
        tree,
    )


def _assert_restored_onto(restored, expected, template):
    for actual, value, target in zip(
        jax.tree.leaves(restored),
        jax.tree.leaves(expected),
        jax.tree.leaves(template),
        strict=True,
    ):
        assert actual.sharding == target.sharding
        # Check every device's copy; ``np.asarray`` would read a single replica.
        expected_value = np.asarray(value)
        for shard in actual.addressable_shards:
            np.testing.assert_array_equal(shard.data, expected_value[shard.index])


def _placement_checkpoint(bundle, state, updates):
    return axft.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="placement-model-0",
        counters={"successful_update": updates},
    )


def _load_placement(path, bundle, template_state):
    return axft.load_array_state_checkpoint(
        path,
        bundle,
        template=_placement_checkpoint(bundle, template_state, 0),
        model_checkpoint_id="placement-model-0",
        limits=ARRAY_LIMITS,
    )


def _trained_placement_state(trainable):
    plan = TinyPlan(
        trainable=trainable,
        labels={name: "head" for name in trainable},
        group_specs={"head": TinyGroup("head", "head", None, 1.0, True)},
    )
    bundle = axft.adamw_from_plan(
        plan, total_steps=4, schedule="constant", clip_global_norm=None
    )
    state = bundle.init(plan.trainable)
    # Updates replicate scalar counters that init leaves on one device.
    _, state = bundle.update(plan.trainable, state, plan.trainable)
    return plan, bundle, state


def _read_index(path):
    """Return the published generation directory and its index."""
    pointer = json.loads(path.read_text())
    generation = array_storage._generation_root(path) / pointer["generation"]
    payload = (generation / "index.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == pointer["sha256"]
    return generation, json.loads(payload)


def _npy_bytes(array):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _first_chunk(index):
    return index["records"][0]["arrays"][0]["chunks"][0]


def _publish_index(path, index):
    """Replace the published index and update the pointer checksum to match."""
    pointer = json.loads(path.read_text())
    index_file = (
        array_storage._generation_root(path) / pointer["generation"] / "index.json"
    )
    index_file.write_text(json.dumps(index))
    pointer["sha256"] = hashlib.sha256(index_file.read_bytes()).hexdigest()
    path.write_text(json.dumps(pointer))


# The round trip updates the visible parameters directly and omits masters.
@pytest.mark.filterwarnings("ignore:the precision policy keeps master parameters")
@pytest.mark.parametrize("averaging", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_safe_adamw_round_trip_preserves_next_update(tmp_path, averaging, dtype):
    plan, bundle = _bundle(averaging=averaging, dtype=dtype)
    saved, template = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"

    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="training-model-1",
        base_model_value_hash="model-digest",
        applied_updates=1,
        limits=ARRAY_LIMITS,
    )

    assert loaded.manifest["counters"]["successful_update"] == 1
    assert loaded.counters["successful_update"] == 1
    assert jnp.array_equal(loaded.rng.forward, saved.rng.forward)
    grads = ones_like_trainable(plan.trainable)
    expected, _ = jax.jit(bundle.update)(grads, saved.state, plan.trainable)
    actual, _ = jax.jit(bundle.update)(grads, loaded.state, plan.trainable)
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        np.testing.assert_allclose(
            left, right, rtol=2e-2 if dtype == jnp.bfloat16 else 1e-6
        )


@pytest.mark.parametrize(
    "method",
    [
        None,
        axft.SOAPConfig(precondition_frequency=2),
        axft.ShampooConfig(block_size=2, precondition_frequency=2, merge_dims=False),
        axft.GaLoreConfig(rank=2, min_matrix_size=1, update_interval=2),
        axft.APOLLOConfig(rank=2, projection_refresh_interval=2),
    ],
    ids=("magma", "soap", "shampoo", "galore", "apollo"),
)
def test_rejected_step_and_checkpoint_preserve_the_next_optimizer_updates(
    tmp_path, method
):
    mesh = Mesh(np.array(jax.local_devices()[:4]), ("model",))
    placement = NamedSharding(mesh, P("model", None))
    weight = np.arange(12 * mesh.size, dtype=np.float32).reshape(-1, 6)
    weight = jax.device_put(weight / weight.size, placement)
    plan = TinyPlan(
        {"w": weight},
        {"w": "matrix"},
        {"matrix": TinyGroup("matrix", "backbone", None, 1.0, False)},
    )
    bundle = axft.compile_optimizer(
        plan,
        method=method,
        schedule=axft.ScheduleConfig(kind="constant"),
        optimizer=axft.OptimizerConfig(use_magma=True) if method is None else None,
        key=jax.random.key(42),
    )
    step = jax.jit(bundle.update)
    p = plan.trainable
    initial = bundle.init(p)
    state = initial
    grads = [
        {"w": jax.device_put(g.astype(np.float32), placement)}
        for g in np.random.default_rng(42).normal(size=(3, *weight.shape))
    ]
    for grad in grads[:2]:
        delta, state = step(grad, state, p)
        p = apply_updates(p, delta, stochastic=False)
    expected, expected_state = step(grads[2], state, p)
    rejected, skipped = step({"w": grads[2]["w"].at[0, 0].set(jnp.inf)}, state, p)
    np.testing.assert_array_equal(rejected["w"], jnp.zeros_like(weight))

    def checkpoint(s):
        return axft.make_state_checkpoint(
            bundle, s, model_checkpoint_id="before-refresh"
        )

    path = tmp_path / "before-refresh.axarr"
    axft.save_array_state_checkpoint(path, checkpoint(skipped), limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=checkpoint(initial),
        model_checkpoint_id="before-refresh",
        limits=ARRAY_LIMITS,
    )
    actual, restored = step(grads[2], loaded.state, p)
    np.testing.assert_array_equal(actual["w"], expected["w"])
    # The rejection changes monitoring counters. Future optimizer deltas must still match.
    next_p = apply_updates(p, expected, stochastic=False)
    actual, _ = step(grads[0], restored, next_p)
    expected, _ = step(grads[0], expected_state, next_p)
    np.testing.assert_array_equal(actual["w"], expected["w"])


def test_strict_restore_rejects_changed_group_and_state_shape():
    plan, bundle = _bundle()
    checkpoint, template = _checkpoints(plan, bundle)
    changed = axft.adamw_from_plan(
        plan,
        total_steps=5,
        schedule="constant",
        group_rules=(axft.GroupRule(name="head-rate", role="head", lr_multiplier=3.0),),
    )
    assert changed.report.fingerprint == bundle.report.fingerprint
    with pytest.raises(axft.OptimizerStateRestoreError, match="effective group table"):
        axft.restore_state_checkpoint(
            changed, checkpoint, model_checkpoint_id="training-model-1"
        )
    with pytest.raises(axft.OptimizerStateRestoreError, match="state schema"):
        axft.restore_state_checkpoint(
            bundle,
            replace(checkpoint, state=()),
            model_checkpoint_id="training-model-1",
        )
    with pytest.raises(axft.OptimizerStateRestoreError, match="template mismatch"):
        axft.restore_state_checkpoint(
            bundle,
            replace(
                checkpoint,
                manifest={
                    key: value
                    for key, value in checkpoint.manifest.items()
                    if key != "state_schema"
                },
                state=(),
            ),
            model_checkpoint_id="training-model-1",
            template=template,
        )


@pytest.mark.parametrize(
    ("overrides", "cause"),
    [
        pytest.param(
            {"model_checkpoint_id": "wrong"}, "model checkpoint mismatch", id="model"
        ),
        pytest.param(
            {"base_model_value_hash": "wrong"},
            "base model hash mismatch",
            id="base-model",
        ),
        pytest.param(
            {"applied_updates": 2}, "applied update mismatch", id="applied-updates"
        ),
    ],
)
def test_safe_reader_rejects_wrong_identity_or_update_position(
    tmp_path, overrides, cause
):
    plan, bundle = _bundle()
    saved, template = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)

    with pytest.raises(axft.OptimizerStateRestoreError, match=cause):
        axft.load_array_state_checkpoint(
            path,
            bundle,
            template=template,
            limits=ARRAY_LIMITS,
            **{"model_checkpoint_id": "training-model-1", **overrides},
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_manifest_bytes", 0),
        ("max_arrays", -1),
        ("max_shards", True),
        ("max_array_bytes", 1.5),
        ("max_total_bytes", 0),
    ],
)
def test_array_limits_require_positive_integers(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        replace(ARRAY_LIMITS, **{field: value})


_LIMIT_CASES = [
    pytest.param(
        "max_manifest_bytes", 64, "manifest exceeds byte limit", id="manifest"
    ),
    pytest.param("max_arrays", 1, "array count exceeds limit", id="arrays"),
    pytest.param("max_shards", 1, "shard allocation exceeds limit", id="shards"),
    pytest.param(
        "max_array_bytes", 1, "array exceeds per-array limit", id="array-bytes"
    ),
    pytest.param(
        "max_total_bytes", 1, "shard allocation exceeds limit", id="total-bytes"
    ),
]


@pytest.mark.parametrize(("field", "value", "cause"), _LIMIT_CASES)
def test_writer_enforces_each_limit(tmp_path, field, value, cause):
    plan, bundle = _bundle()
    saved, _ = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"

    with pytest.raises(axft.OptimizerStateRestoreError, match=f"write failed.*{cause}"):
        axft.save_array_state_checkpoint(
            path, saved, limits=replace(ARRAY_LIMITS, **{field: value})
        )
    assert not path.exists()


@pytest.mark.parametrize(("field", "value", "cause"), _LIMIT_CASES)
def test_reader_enforces_each_limit(tmp_path, field, value, cause):
    plan, bundle = _bundle()
    saved, template = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)

    with pytest.raises(axft.OptimizerStateRestoreError, match=f"read failed.*{cause}"):
        axft.load_array_state_checkpoint(
            path,
            bundle,
            template=template,
            model_checkpoint_id="training-model-1",
            limits=replace(ARRAY_LIMITS, **{field: value}),
        )


def test_step_state_array_checkpoint_resumes_the_next_step_exactly(tmp_path):
    plan = tiny_plan()
    mesh = Mesh(np.array(jax.local_devices()[:2]), ("data",))
    placement = NamedSharding(mesh, P("data"))
    plan = replace(
        plan,
        trainable=jax.tree.map(
            lambda x: jax.device_put(x.astype(jnp.bfloat16), placement), plan.trainable
        ),
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=5),
        precision=axft.bf16_master_free_precision(),
    )

    def loss(model, model_state, key):
        del model_state, key
        return jnp.sum(model["head"]["w"].astype(jnp.float32) ** 2), None

    step = jax.jit(axft.make_finetune_update_step(loss, bundle))
    initial = axft.init_finetune_step_state(bundle, plan.trainable, rng_seed=9)
    params, state, _ = step(plan.trainable, initial, plan.frozen)
    path = tmp_path / "optimizer.axarr"
    saved = axft.make_step_state_checkpoint(
        bundle, state, model_checkpoint_id="training-model-1"
    )

    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=axft.make_step_state_checkpoint(
            bundle, initial, model_checkpoint_id="training-model-1"
        ),
        model_checkpoint_id="training-model-1",
        applied_updates=1,
        limits=ARRAY_LIMITS,
    )
    resumed = axft.step_state_from_checkpoint(loaded)

    for actual, expected in zip(
        jax.tree.leaves(step(params, resumed, plan.frozen)),
        jax.tree.leaves(step(params, state, plan.frozen)),
        strict=True,
    ):
        assert jnp.array_equal(actual, expected)
    # Registering these as PyTrees must not change their stored schema.
    schema, _ = describe_tree({"counters": state.counters, "rng": state.rng})
    assert [child["kind"] for child in schema["children"]] == ["dataclass"] * 2


def test_array_shards_are_plain_npy_byte_files(tmp_path):
    plan, bundle = _bundle()
    saved, _ = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    generation, index = _read_index(path)
    _, leaves = describe_tree(checkpoint_parts(saved))

    entries = index["records"][0]["arrays"]
    assert len(entries) == len(leaves)
    for leaf, entry in zip(leaves, entries, strict=True):
        (chunk,) = entry["chunks"]
        stored = (generation / "rank-00000" / chunk["file"]).read_bytes()
        expected = np.asarray(
            jax.random.key_data(leaf)
            if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key)
            else leaf
        ).tobytes()
        assert stored == _npy_bytes(np.frombuffer(expected, dtype=np.uint8))
        assert chunk["size"] == len(stored)
        assert chunk["sha256"] == hashlib.sha256(stored).hexdigest()


def test_array_checkpoint_paths_reject_symlinks(tmp_path):
    plan, bundle = _bundle()
    saved, template = _checkpoints(plan, bundle)
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="write failed.*traverses a symlink"
    ):
        axft.save_array_state_checkpoint(
            linked / "optimizer.axarr", saved, limits=ARRAY_LIMITS
        )
    assert not (real / "optimizer.axarr").exists()

    axft.save_array_state_checkpoint(
        real / "optimizer.axarr", saved, limits=ARRAY_LIMITS
    )
    with pytest.raises(axft.OptimizerStateRestoreError, match="traverses a symlink"):
        axft.load_array_state_checkpoint(
            linked / "optimizer.axarr",
            bundle,
            template=template,
            model_checkpoint_id="training-model-1",
            limits=ARRAY_LIMITS,
        )

    # A shard file must not be a symlink either, even to identical bytes.
    generation, index = _read_index(real / "optimizer.axarr")
    shard = generation / "rank-00000" / _first_chunk(index)["file"]
    target = tmp_path / "shard-copy.npy"
    target.write_bytes(shard.read_bytes())
    shard.unlink()
    shard.symlink_to(target)
    with pytest.raises(axft.OptimizerStateRestoreError, match="read failed") as error:
        axft.load_array_state_checkpoint(
            real / "optimizer.axarr",
            bundle,
            template=template,
            model_checkpoint_id="training-model-1",
            limits=ARRAY_LIMITS,
        )
    assert error.value.__cause__.errno == errno.ELOOP


def test_safe_round_trip_preserves_accumulation_and_precision_parts(tmp_path):
    plan = tiny_plan()
    precision = axft.PrecisionConfig(master_params="always", loss_scale="dynamic")
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        precision=precision,
    )
    master = axft.make_master_params(plan.trainable, precision)
    loss_scale = axft.init_loss_scale_state(precision)
    accumulation = axft.init_accumulation_state(
        plan.trainable, axft.AccumulationConfig(steps=2)
    )
    checkpoint = axft.make_state_checkpoint(
        bundle,
        bundle.init(master),
        model_checkpoint_id="training-model-0",
        master_params=master,
        loss_scale=loss_scale,
        accumulation=replace(accumulation, microsteps_in_window=jnp.asarray(1)),
        counters={"successful_update": 0},
    )
    template = axft.make_state_checkpoint(
        bundle,
        bundle.init(master),
        model_checkpoint_id="training-model-0",
        master_params=master,
        loss_scale=loss_scale,
        accumulation=accumulation,
        counters={"successful_update": 0},
    )
    path = tmp_path / "precision.axarr"
    axft.save_array_state_checkpoint(path, checkpoint, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="training-model-0",
        applied_updates=0,
        limits=ARRAY_LIMITS,
    )

    assert int(loaded.accumulation.microsteps_in_window) == 1
    assert loaded.loss_scale == loss_scale
    for actual, expected in zip(
        jax.tree.leaves(loaded.master_params), jax.tree.leaves(master), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_strict_restore_rejects_missing_declared_component():
    plan, bundle = _bundle()
    checkpoint, _ = _checkpoints(plan, bundle)

    with pytest.raises(axft.OptimizerStateRestoreError, match="rng component presence"):
        axft.restore_state_checkpoint(
            bundle,
            replace(checkpoint, rng=None),
            model_checkpoint_id="training-model-1",
        )


@requires_four_devices
@pytest.mark.parametrize(
    ("mesh_shape", "spec", "distinct_shards"),
    [((4,), P(), 1), ((2, 2), P("data", None), 2)],
    ids=["replicated", "partially-replicated"],
)
def test_replicated_shards_are_written_once_and_restored_to_every_replica(
    tmp_path, mesh_shape, spec, distinct_shards
):
    devices = np.asarray(jax.devices()[:4]).reshape(mesh_shape)
    mesh = Mesh(devices, ("data", "model")[: len(mesh_shape)])
    weight = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
    _, bundle, state = _trained_placement_state(
        {"w": jax.device_put(weight, NamedSharding(mesh, spec))}
    )
    saved = _placement_checkpoint(bundle, state, 1)
    path = tmp_path / "replicated.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)

    generation, index = _read_index(path)
    (record,) = index["records"]
    _, leaves = describe_tree(checkpoint_parts(saved))
    moment_chunks = [
        entry["chunks"]
        for leaf, entry in zip(leaves, record["arrays"], strict=True)
        if leaf.shape == weight.shape
    ]
    assert len(moment_chunks) == 2
    for chunks in moment_chunks:
        assert len({json.dumps(chunk["index"]) for chunk in chunks}) == len(chunks)
        assert len(chunks) == distinct_shards
    assert len(list(generation.glob("rank-00000/*.npy"))) == sum(
        len(entry["chunks"]) for entry in record["arrays"]
    )

    # Restoring onto the saved layout must fill every replica from one stored copy.
    template = jax.tree.map(zeros_like_preserving_sharding, state)
    restored = _load_placement(path, bundle, template)
    _assert_restored_onto(restored.state, state, template)

    # A repeated shard index, as in per-replica layouts, is ambiguous.
    moment_chunks[0].append(dict(moment_chunks[0][0]))
    _publish_index(path, index)
    with pytest.raises(axft.OptimizerStateRestoreError, match="shard layout mismatch"):
        _load_placement(path, bundle, template)


def test_shape_only_templates_restore_without_template_arrays(tmp_path):
    plan, bundle = _bundle()
    saved, template = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)

    abstract = replace(
        template, state=_shape_only(template.state), rng=_shape_only(template.rng)
    )
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=abstract,
        model_checkpoint_id="training-model-1",
        applied_updates=1,
        limits=ARRAY_LIMITS,
    )
    _assert_restored_onto(loaded.state, saved.state, template.state)

    assert loaded.rng.forward.dtype == saved.rng.forward.dtype
    np.testing.assert_array_equal(
        jax.random.key_data(loaded.rng.forward), jax.random.key_data(saved.rng.forward)
    )
    with pytest.raises(axft.OptimizerStateRestoreError, match="shape-only arrays"):
        axft.save_array_state_checkpoint(
            tmp_path / "abstract.axarr", abstract, limits=ARRAY_LIMITS
        )


@requires_four_devices
@pytest.mark.parametrize("abstract", [False, True])
def test_sharded_typed_key_batches_restore_with_their_logical_shape(tmp_path, abstract):
    plan, bundle = _bundle()
    state = bundle.init(plan.trainable)
    keys = jax.random.split(jax.random.key(17, impl="rbg"), 8)
    mesh = Mesh(np.array(jax.local_devices()[:4]), ("model",))

    def checkpoint(spec):
        return axft.make_state_checkpoint(
            bundle,
            state,
            model_checkpoint_id="rng",
            rng=jax.device_put(keys, NamedSharding(mesh, spec)),
        )

    path = tmp_path / "keys.axarr"
    axft.save_array_state_checkpoint(path, checkpoint(P("model")), limits=ARRAY_LIMITS)
    template = checkpoint(P())
    if abstract:
        template = replace(template, rng=_shape_only(template.rng))
    restored = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="rng",
        limits=ARRAY_LIMITS,
    ).rng
    assert restored.dtype == keys.dtype
    assert restored.sharding.is_equivalent_to(NamedSharding(mesh, P()), 1)
    np.testing.assert_array_equal(
        jax.random.key_data(restored), jax.random.key_data(keys)
    )


@requires_four_devices
def test_trained_state_restores_onto_eager_init_and_shape_only_templates(tmp_path):
    mesh = Mesh(np.asarray(jax.devices()[:4]), ("data",))
    plan, bundle, state = _trained_placement_state(
        {
            "w": jax.device_put(
                jnp.arange(32, dtype=jnp.float32).reshape(8, 4),
                NamedSharding(mesh, P("data", None)),
            ),
            "r": jax.device_put(
                jnp.arange(4, dtype=jnp.float32), NamedSharding(mesh, P())
            ),
        }
    )
    saved = _placement_checkpoint(bundle, state, 1)
    path = tmp_path / "trained.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    init_state = bundle.init(plan.trainable)

    for template_state in (init_state, _shape_only(init_state)):
        restored = _load_placement(path, bundle, template_state)
        _assert_restored_onto(restored.state, state, template_state)
    axft.restore_state_checkpoint(
        bundle,
        saved,
        model_checkpoint_id="placement-model-0",
        template=_placement_checkpoint(bundle, init_state, 0),
    )

    # One device is filled by stitching the four stored row shards together.
    single_device = jax.tree.map(
        lambda leaf: jax.device_put(leaf, jax.devices()[0]), init_state
    )
    restored = _load_placement(path, bundle, single_device)
    _assert_restored_onto(restored.state, state, single_device)


@requires_four_devices
def test_replicated_and_single_device_placements_are_interchangeable(tmp_path):
    mesh = Mesh(np.asarray(jax.devices()[:4]), ("data",))
    _, bundle, replicated = _trained_placement_state(
        {"r": jax.device_put(jnp.arange(4.0), NamedSharding(mesh, P()))}
    )
    single_device = jax.tree.map(
        lambda leaf: jax.device_put(leaf, jax.devices()[1]), replicated
    )

    for number, (saved, target) in enumerate(
        ((replicated, single_device), (single_device, replicated))
    ):
        path = tmp_path / f"direction-{number}.axarr"
        axft.save_array_state_checkpoint(
            path, _placement_checkpoint(bundle, saved, 1), limits=ARRAY_LIMITS
        )
        template = jax.tree.map(zeros_like_preserving_sharding, target)
        restored = _load_placement(path, bundle, template)
        _assert_restored_onto(restored.state, saved, template)


@requires_four_devices
def test_sharded_state_restores_onto_a_different_partition(tmp_path):
    devices = np.asarray(jax.devices()[:4])
    rows = Mesh(devices, ("data",))
    grid = Mesh(devices.reshape(2, 2), ("data", "model"))
    weight = jnp.arange(64, dtype=jnp.float32).reshape(8, 8)
    _, bundle, state = _trained_placement_state(
        {"w": jax.device_put(weight, NamedSharding(rows, P("data", None)))}
    )
    path = tmp_path / "sharded.axarr"
    axft.save_array_state_checkpoint(
        path, _placement_checkpoint(bundle, state, 1), limits=ARRAY_LIMITS
    )

    # Each target piece overlaps several stored row shards or a part of one.
    for sharding in (
        NamedSharding(rows, P(None, "data")),
        NamedSharding(grid, P("data", "model")),
        jax.device_put(0, jax.devices()[3]).sharding,
    ):
        template = jax.tree.map(
            lambda leaf, sharding=sharding: jax.ShapeDtypeStruct(
                leaf.shape,
                leaf.dtype,
                sharding=sharding if leaf.shape == weight.shape else leaf.sharding,
            ),
            state,
        )
        restored = _load_placement(path, bundle, template)
        _assert_restored_onto(restored.state, state, template)

    # Stored shards must tile each array exactly once.
    _, original = _read_index(path)
    moment = next(
        number
        for number, entry in enumerate(original["records"][0]["arrays"])
        if len(entry["chunks"]) == 4
    )
    for tamper in (
        lambda chunks: chunks.pop(),
        lambda chunks: chunks[1].update(index=[[1, 3], [0, 8]]),
    ):
        index = copy.deepcopy(original)
        tamper(index["records"][0]["arrays"][moment]["chunks"])
        _publish_index(path, index)
        with pytest.raises(
            axft.OptimizerStateRestoreError, match="shard layout mismatch"
        ):
            _load_placement(path, bundle, state)


def test_failed_publication_keeps_last_complete_checkpoint(tmp_path, monkeypatch):
    plan, bundle = _bundle()
    saved, template = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    original_pointer = path.read_bytes()

    def fail_publish(*args, **kwargs):
        raise OSError("publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(array_storage, "_atomic_json", fail_publish)
        with pytest.raises(axft.OptimizerStateRestoreError, match="publication failed"):
            axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    assert path.read_bytes() == original_pointer
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="training-model-1",
        limits=ARRAY_LIMITS,
    )
    assert loaded.manifest["counters"]["successful_update"] == 1


def _edit_index(edit):
    def tamper(path):
        _, index = _read_index(path)
        edit(index)
        _publish_index(path, index)

    return tamper


def _edit_first_shard(edit, *, record=True):
    """Rewrite the first shard; ``record`` also stores its new size and checksum."""

    def tamper(path):
        generation, index = _read_index(path)
        chunk = _first_chunk(index)
        shard = generation / "rank-00000" / chunk["file"]
        payload = edit(shard.read_bytes())
        shard.write_bytes(payload)
        if record:
            chunk.update(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            _publish_index(path, index)

    return tamper


def _edit_index_without_pointer(path):
    generation, index = _read_index(path)
    index["metadata"] = {"edited": True}
    (generation / "index.json").write_text(json.dumps(index))


def _newer_pointer_version(path):
    pointer = json.loads(path.read_text())
    path.write_text(json.dumps({**pointer, "version": 2}))


def _rollfast_pointer_format(path):
    pointer = json.loads(path.read_text())
    path.write_text(json.dumps({**pointer, "format": "rollfast.finetune.array_state"}))


def _first_shard_as_directory(path):
    generation, index = _read_index(path)
    shard = generation / "rank-00000" / _first_chunk(index)["file"]
    shard.unlink()
    shard.mkdir()


@pytest.mark.parametrize(
    ("tamper", "cause"),
    [
        pytest.param(
            _newer_pointer_version, "unsupported array checkpoint pointer", id="pointer"
        ),
        pytest.param(
            _rollfast_pointer_format, "written by rollfast 1.x", id="rollfast-format"
        ),
        pytest.param(
            _edit_index_without_pointer, "index checksum mismatch", id="index-checksum"
        ),
        pytest.param(
            _edit_index(lambda index: index.update(process_count=2)),
            "process count mismatch",
            id="process-count",
        ),
        pytest.param(
            _edit_index(
                lambda index: index["manifest"].update(base_model_value_hash="other")
            ),
            "manifest differs from process records",
            id="manifest",
        ),
        pytest.param(
            _edit_index(lambda index: index.update(metadata={"epoch": 2})),
            "metadata differs from process records",
            id="metadata",
        ),
        pytest.param(
            _edit_index(lambda index: _first_chunk(index).update(index=[[0, 1]])),
            "local array layout mismatch",
            id="local-layout",
        ),
        pytest.param(
            _edit_index(
                lambda index: _first_chunk(index).update(file="../../outside.npy")
            ),
            "filename is invalid",
            id="filename",
        ),
        pytest.param(
            _first_shard_as_directory, "not a regular file", id="non-regular-file"
        ),
        pytest.param(
            _edit_first_shard(lambda payload: payload[:-1], record=False),
            "shard size mismatch",
            id="truncated-shard",
        ),
        pytest.param(
            _edit_first_shard(
                lambda payload: payload[:-1] + bytes([payload[-1] ^ 0xFF]),
                record=False,
            ),
            "shard checksum mismatch",
            id="flipped-byte",
        ),
        pytest.param(
            _edit_first_shard(lambda payload: payload[:6] + b"\x09" + payload[7:]),
            "unsupported NPY version",
            id="npy-version",
        ),
        pytest.param(
            _edit_first_shard(lambda _: _npy_bytes(np.zeros(1, np.float32))),
            "shard header mismatch",
            id="npy-header",
        ),
        pytest.param(
            _edit_first_shard(lambda payload: payload + b"\x00"),
            "payload length mismatch",
            id="npy-payload",
        ),
    ],
)
def test_reader_rejects_damaged_or_inconsistent_checkpoints(tmp_path, tamper, cause):
    plan, bundle = _bundle()
    saved, template = _checkpoints(plan, bundle)
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    tamper(path)

    with pytest.raises(axft.OptimizerStateRestoreError, match=cause):
        axft.load_array_state_checkpoint(
            path,
            bundle,
            template=template,
            model_checkpoint_id="training-model-1",
            limits=ARRAY_LIMITS,
        )


def test_distributed_shards_and_local_rng_round_trip(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.lower().endswith("_proxy"):
            del environment[name]
    environment.update(
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=1 --xla_cpu_multi_thread_eigen=false",
        OMP_NUM_THREADS="1",
    )
    workers = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.finetune._array_storage_worker",
                address,
                str(rank),
                str(tmp_path / "shared.axarr"),
            ],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(2)
    ]
    try:
        outputs = [worker.communicate(timeout=45) for worker in workers]
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    for worker, (stdout, stderr) in zip(workers, outputs, strict=True):
        assert worker.returncode == 0, stdout + stderr
        assert "restored" in stdout


def test_static_callable_checkpoint_survives_restart(tmp_path):
    path = tmp_path / "optimizer.axarr"
    written = fingerprint_process("write", 1, tmp_path, path)
    files = {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}
    other_directory = tmp_path / "reader"
    other_directory.mkdir()
    restored = fingerprint_process("read", 42, other_directory, path)
    assert written["fingerprint"] == restored["fingerprint"]
    assert restored["mode"] == "read"
    assert all(file.read_bytes() == contents for file, contents in files.items())


@pytest.mark.parametrize(
    "method,mode",
    [
        (axft.MuonConfig(), "fourier"),
        (axft.NorMuonConfig(), "fourier"),
        (axft.PrismConfig(), "fourier"),
        (axft.AuroraConfig(), "flatten"),
        (axft.DionConfig(), "flatten"),
        (axft.Dion2Config(), "flatten"),
        (axft.Dion3Config(), "flatten"),
        (axft.GaLoreConfig(rank=2, min_matrix_size=1), "flatten"),
        (axft.APOLLOConfig(rank=2), "flatten"),
    ],
)
def test_convolution_plan_records_routes_and_restores_next_update(
    tmp_path, method, mode
):
    from auxinax import ConvLayout

    plan = TinyPlan(
        {
            "kernel": jax.random.normal(jax.random.key(0), (4, 2, 3)),
            "bias": jnp.ones(4),
        },
        {"kernel": "weights", "bias": "biases"},
        {
            n: TinyGroup(n, "backbone", 0, 1.0, decay)
            for n, decay in [("weights", True), ("biases", False)]
        },
    )
    bundle = axft.compile_optimizer(
        plan,
        method=method,
        convolution_spec={"kernel": ConvLayout(groups=2, mode=mode), "bias": None},
        total_steps=5,
    )
    routes = bundle.manifest()["method_config"]["convolution_routes"]
    assert routes["kernel"]["mode"] == mode
    assert routes["bias"]["mode"] == "delegate"
    saved, template = _checkpoints(plan, bundle)
    actual_bytes = sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(saved.state))
    assert bundle.report.estimated_state_bytes == actual_bytes
    assert (
        axft.estimate_optimizer_state_memory(plan, bundle).total_bytes == actual_bytes
    )
    path = tmp_path / "conv.axarr"
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="training-model-1",
        base_model_value_hash="model-digest",
        applied_updates=1,
        limits=ARRAY_LIMITS,
    )
    update = jax.jit(bundle.update)
    expected = update(plan.trainable, saved.state, plan.trainable)
    actual = update(plan.trainable, loaded.state, plan.trainable)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        np.testing.assert_array_equal(a, b)


def test_hyperball_resume_preserves_initial_radii_and_adam_moments(tmp_path):
    import auxinax as ax

    plan, bundle = _bundle()
    bundle = replace(bundle, tx=ax.adamw_hyperball(0.03))
    p = plan.trainable
    init = bundle.init(p)
    step = jax.jit(bundle.update)
    d, state = step(jax.tree.map(jnp.cos, p), init, p)
    p = ax.apply_updates(p, d, stochastic=False)

    def checkpoint(st):
        return axft.make_state_checkpoint(bundle, st, model_checkpoint_id="hyperball")

    path = tmp_path / "hyperball.axarr"
    axft.save_array_state_checkpoint(path, checkpoint(state), limits=ARRAY_LIMITS)
    restored = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=checkpoint(init),
        model_checkpoint_id="hyperball",
        limits=ARRAY_LIMITS,
    ).state
    g = jax.tree.map(jnp.sin, p)
    for actual, expected in zip(
        jax.tree.leaves(step(g, restored, p)),
        jax.tree.leaves(step(g, state, p)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


@requires_four_devices
def test_sharded_step_state_array_checkpoint_preserves_quant_rng_and_pending_model_state(
    tmp_path,
):
    mesh = Mesh(np.array(jax.local_devices()[:4]).reshape(2, 2), ("data", "model"))
    w_sharding = NamedSharding(mesh, P("data", "model"))
    s_sharding = NamedSharding(mesh, P("data", None))
    plan = TinyPlan(
        trainable={
            "w": jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), w_sharding),
            "scale": jax.device_put(jnp.ones((4, 1), dtype=jnp.float32), s_sharding),
        },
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
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=8),
        accumulation=axft.AccumulationConfig(steps=2),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=3),),
        project_params_fn=lambda p: jax.tree.map(lambda x: jnp.clip(x, -2.0, 2.0), p),
    )
    agg = axft.make_leaf_state_aggregator(
        rules={"amax": "window_max", "ema": ("ema", 0.5)}
    )

    def loss(model, model_state, key, *, quantization_key):
        del key, model_state
        noise = jax.random.normal(quantization_key, ()) * 1e-3
        val = jnp.sum(model["w"] ** 2) + jnp.sum(model["scale"] ** 2) + noise
        return val, {
            "amax": jax.device_put(
                jnp.max(jnp.abs(model["w"]), axis=1, keepdims=True), s_sharding
            ),
            "ema": jax.device_put(
                jnp.mean(model["w"], axis=1, keepdims=True), s_sharding
            ),
        }

    step = jax.jit(
        axft.make_finetune_update_step(
            loss,
            bundle,
            state_policy="optimizer_step_aggregate",
            model_state_aggregator=agg,
            pass_quantization_key=True,
        )
    )
    init_ms = {
        "amax": jax.device_put(jnp.zeros((4, 1), dtype=jnp.float32), s_sharding),
        "ema": jax.device_put(jnp.ones((4, 1), dtype=jnp.bfloat16), s_sharding),
    }
    initial = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state=init_ms, rng_seed=17
    )
    # Checkpoint a live window so the pending mean affects the next commit.
    p, st, _ = step(plan.trainable, initial, plan.frozen)
    p, st, info_win = step(p, st, plan.frozen)
    assert bool(info_win.update_applied)
    assert st.accumulation.pending_model_state is not None
    assert not bool(st.accumulation.pending_model_state_valid)

    p, st, _ = step(p, st, plan.frozen)
    assert bool(st.accumulation.pending_model_state_valid)
    path = tmp_path / "sharded_quant_step.axarr"
    saved = axft.make_step_state_checkpoint(bundle, st, model_checkpoint_id="q-step-1")
    axft.save_array_state_checkpoint(path, saved, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=axft.make_step_state_checkpoint(
            bundle, initial, model_checkpoint_id="q-step-1"
        ),
        model_checkpoint_id="q-step-1",
        applied_updates=1,
        limits=ARRAY_LIMITS,
    )
    resumed = axft.step_state_from_checkpoint(loaded)
    assert resumed.accumulation.pending_model_state is not None
    assert resumed.model_state["ema"].dtype == jnp.bfloat16
    pending = resumed.accumulation.pending_model_state["ema"]
    assert pending.dtype == jnp.float32
    assert pending.sharding.is_equivalent_to(s_sharding, 2)
    assert resumed.model_state["amax"].sharding.is_equivalent_to(s_sharding, 2)
    assert resumed.accumulation.pending_model_state["amax"].sharding.is_equivalent_to(
        s_sharding, 2
    )
    # Verify bit-identical next-step quantization draws and updates!
    out_expected = step(p, st, plan.frozen)
    out_actual = step(p, resumed, plan.frozen)
    for actual, expected in zip(
        jax.tree.leaves(out_actual), jax.tree.leaves(out_expected), strict=True
    ):
        if jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
            actual = jax.random.key_data(actual)
            expected = jax.random.key_data(expected)
        np.testing.assert_array_equal(actual, expected)


class _CustomZeroChildPyTree:
    """Non-dataclass 0-child registered PyTree node."""

    def __init__(self, tag: str):
        self.tag = tag


jax.tree_util.register_pytree_node(
    _CustomZeroChildPyTree,
    lambda node: ((), node.tag),
    lambda aux, children: _CustomZeroChildPyTree(aux),
)


def test_zero_child_registered_pytrees_roundtrip_and_2x_dataclass_compat(tmp_path):
    import equinox as eqx

    lignax = pytest.importorskip("lignax")

    from auxinax.finetune._checkpoint_tree import (
        describe_tree,
        match_tree_schema,
        restore_tree,
    )

    class _CustomInitStatelessModule(eqx.Module):
        label: str = eqx.field(static=True)
        derived: int = eqx.field(init=False, static=True)

        def __init__(self, label: str):
            self.label = label
            self.derived = len(label)

    # 1. Round-trip lignax.DynamicQuantizer, eqx.nn.Identity, custom non-dataclass 0-child PyTree,
    #    and custom-__init__ stateless eqx.Module through save/load_array_state_checkpoint.
    plan, bundle = _bundle()
    init_state = bundle.init(plan.trainable)
    dyn_q = lignax.DynamicQuantizer(lignax.presets.a8_dynamic_per_token)
    identity = eqx.nn.Identity()
    custom_node = _CustomZeroChildPyTree("meta")
    stateless_mod = _CustomInitStatelessModule("abc")
    model_state = {
        "dyn_q": dyn_q,
        "identity": identity,
        "custom": custom_node,
        "stateless": stateless_mod,
        "obs": jnp.ones((2,), dtype=jnp.float32),
    }

    ckpt = axft.make_state_checkpoint(
        bundle,
        init_state,
        model_checkpoint_id="zero-child-1",
        model_state=model_state,
    )
    path = tmp_path / "zero_child.axarr"
    axft.save_array_state_checkpoint(path, ckpt, limits=ARRAY_LIMITS)
    loaded = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=ckpt,
        model_checkpoint_id="zero-child-1",
        limits=ARRAY_LIMITS,
    )
    assert isinstance(loaded.model_state["dyn_q"], lignax.DynamicQuantizer)
    assert isinstance(loaded.model_state["identity"], eqx.nn.Identity)
    assert isinstance(loaded.model_state["custom"], _CustomZeroChildPyTree)
    assert loaded.model_state["custom"].tag == "meta"
    assert isinstance(loaded.model_state["stateless"], _CustomInitStatelessModule)
    assert loaded.model_state["stateless"].derived == 3
    np.testing.assert_array_equal(loaded.model_state["obs"], model_state["obs"])

    # 2. Symmetric 2.x "dataclass" <-> "registered_pytree" strict match and restore_tree
    #    for eqx.nn.Identity and custom-__init__ stateless eqx.Module.
    for mod, legacy_dc_schema in (
        (
            identity,
            {
                "kind": "dataclass",
                "type": f"{type(identity).__module__}.{type(identity).__qualname__}",
                "fields": [],
                "children": [],
            },
        ),
        (
            stateless_mod,
            {
                "kind": "dataclass",
                "type": f"{type(stateless_mod).__module__}.{type(stateless_mod).__qualname__}",
                "fields": ["label", "derived"],
                "children": [
                    {"kind": "scalar", "type": "str", "value": "abc"},
                    {"kind": "scalar", "type": "int", "value": 3},
                ],
            },
        ),
    ):
        new_schema, _ = describe_tree(mod)
        assert new_schema["kind"] == "registered_pytree"
        assert new_schema["children"] == []
        # Both argument orders (serialization.py vs array_storage.py) must match.
        match_tree_schema(new_schema, legacy_dc_schema)
        match_tree_schema(legacy_dc_schema, new_schema)
        # restore_tree uses definition.unflatten([]) instead of dataclasses.replace.
        rebuilt = restore_tree(mod, legacy_dc_schema, [])
        assert type(rebuilt) is type(mod)
        if isinstance(mod, _CustomInitStatelessModule):
            assert rebuilt.label == "abc" and rebuilt.derived == 3

    # 3. Malformed / non-zero-array legacy dataclass schemas must still be rejected.
    id_schema, _ = describe_tree(identity)
    id_type = id_schema["type"]
    bad_schemas = [
        # Contains an array leaf.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": ["w"],
            "children": [
                {
                    "kind": "array",
                    "index": 0,
                    "shape": [2],
                    "dtype": "float32",
                    "scope": "local",
                }
            ],
        },
        # Wrong type name.
        {
            "kind": "dataclass",
            "type": "other.Type",
            "fields": [],
            "children": [],
        },
        # Extra key on dataclass node.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": [],
            "children": [],
            "extra": 1,
        },
        # bool smuggled as int scalar.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": ["n"],
            "children": [{"kind": "scalar", "type": "int", "value": True}],
        },
        # Non-finite float scalar.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": ["x"],
            "children": [{"kind": "scalar", "type": "float", "value": float("nan")}],
        },
        # Field/children length mismatch.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": ["a"],
            "children": [],
        },
        # Duplicate dataclass field names.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": ["a", "a"],
            "children": [{"kind": "none"}, {"kind": "none"}],
        },
        # Duplicate dict keys inside a dataclass field.
        {
            "kind": "dataclass",
            "type": id_type,
            "fields": ["d"],
            "children": [
                {
                    "kind": "dict",
                    "keys": ["k", "k"],
                    "children": [{"kind": "none"}, {"kind": "none"}],
                }
            ],
        },
    ]
    # Also test depth > 64 rejection.
    deep: dict[str, object] = {"kind": "none"}
    for _ in range(66):
        deep = {"kind": "list", "children": [deep]}
    bad_schemas.append(
        {"kind": "dataclass", "type": id_type, "fields": ["deep"], "children": [deep]}
    )
    for bad in bad_schemas:
        with pytest.raises(ValueError):
            match_tree_schema(id_schema, bad)
        with pytest.raises(ValueError):
            match_tree_schema(bad, id_schema)

    # 4. restore_tree rejects a "registered_pytree" schema against a non-registered dataclass.
    import dataclasses as _dc

    @_dc.dataclass(frozen=True)
    class _PlainZeroArrayDC:
        tag: str = "x"

    plain = _PlainZeroArrayDC()
    plain_schema, _ = describe_tree(plain)
    forged_reg = {
        "kind": "registered_pytree",
        "type": plain_schema["type"],
        "children": [],
    }
    with pytest.raises(ValueError, match="non-registered template"):
        restore_tree(plain, forged_reg, [])
