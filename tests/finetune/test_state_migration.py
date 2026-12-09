from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

import auxinax.finetune as axft
from auxinax.finetune import state_migration as migration_module

from .helpers import TinyGroup, TinyPlan, ones_like_trainable, tiny_plan


def _head_only_plan() -> TinyPlan:
    full = tiny_plan()
    return TinyPlan(
        trainable={
            "embed": None,
            "blocks": (
                {"w": None, "b": None},
                {"w": None, "b": None},
            ),
            "head": {"w": full.trainable["head"]["w"]},
        },
        labels={
            "embed": None,
            "blocks": (
                {"w": None, "b": None},
                {"w": None, "b": None},
            ),
            "head": {"w": "head_decay"},
        },
        group_specs={"head_decay": full.group_specs["head_decay"]},
    )


def _renamed_groups_plan() -> TinyPlan:
    full = tiny_plan()
    mapping = {label: f"stage2_{label}" for label in full.group_specs}

    def rename_label(label):
        return None if label is None else mapping[label]

    labels = jax.tree.map(
        rename_label,
        full.labels,
        is_leaf=lambda x: x is None,
    )
    groups = {
        mapping[label]: TinyGroup(
            mapping[label],
            role=group.role,
            depth=group.depth,
            lr_multiplier=group.lr_multiplier,
            weight_decay=group.weight_decay,
            tags=group.tags,
        )
        for label, group in full.group_specs.items()
    }
    return TinyPlan(
        trainable=full.trainable,
        labels=labels,
        group_specs=groups,
    )


def _path_text(path):
    parts = []
    for part in path:
        if hasattr(part, "name"):
            parts.append(f"attr:{part.name}")
        elif hasattr(part, "key"):
            parts.append(f"key:{part.key}")
        elif hasattr(part, "idx"):
            parts.append(f"idx:{part.idx}")
        else:
            parts.append(repr(part))
    return "/".join(parts)


def _state_leaf(state, *needles):
    for path, leaf in jax.tree_util.tree_flatten_with_path(
        state,
        is_leaf=lambda x: x is None,
    )[0]:
        text = _path_text(path)
        if all(needle in text for needle in needles) and hasattr(leaf, "shape"):
            return leaf
    raise AssertionError(f"state leaf not found for {needles!r}")


def _count_leaves(state, group_label):
    leaves = []
    global_leaves = []
    for path, leaf in jax.tree_util.tree_flatten_with_path(
        state,
        is_leaf=lambda x: x is None,
    )[0]:
        text = _path_text(path)
        if text.endswith("attr:count") and hasattr(leaf, "shape"):
            if group_label in text:
                leaves.append(leaf)
            elif "_FactorizedAdamWState" not in text:
                global_leaves.append(leaf)
    if leaves:
        return leaves
    del group_label
    return global_leaves
    return leaves


def _counter_leaves(state):
    leaves = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(
        state,
        is_leaf=lambda x: x is None,
    )[0]:
        tokens = tuple(_path_text((part,)) for part in path)
        owner = migration_module._counter_owner(tokens)
        if owner is not None and hasattr(leaf, "shape"):
            leaves[_path_text(path)] = (owner, leaf)
    return leaves


def _advance_clock_fixture(bundle, params):
    state = bundle.init(params)
    finite_grads = ones_like_trainable(params)
    nonfinite_grads = jax.tree.map(
        lambda x: None if x is None else jnp.full_like(x, jnp.nan),
        params,
        is_leaf=lambda x: x is None,
    )
    for grads in (
        finite_grads,
        finite_grads,
        nonfinite_grads,
        nonfinite_grads,
        finite_grads,
    ):
        updates, state = bundle.update(grads, state, params)
        params = jax.tree.map(
            lambda param, update: None if param is None else param + update,
            params,
            updates,
            is_leaf=lambda x: x is None,
        )
    return state


class _MysteryCounterState(NamedTuple):
    mystery_count: jax.Array


def test_reconfigure_preserves_shared_head_moments_and_initializes_backbone():
    old_plan = _head_only_plan()
    new_plan = tiny_plan()
    old_bundle = axft.adamw_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    new_bundle = axft.adamw_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
    )
    old_state = old_bundle.init(old_plan.trainable)
    grads = ones_like_trainable(old_plan.trainable)
    _, old_state = old_bundle.update(grads, old_state, old_plan.trainable)

    _, migrated_state, migration = axft.reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        state_policy="preserve_shared",
        counter_policy="restart_schedule",
    )

    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:head", "key:w"),
        _state_leaf(old_state, "attr:mu", "key:head", "key:w"),
    )
    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:blocks", "idx:0", "key:w"),
        0.0,
    )
    assert any("key:head/key:w" in path for path in migration.preserved_state_leaves)
    assert any(
        "key:blocks/idx:0/key:w" in path for path in migration.initialized_state_leaves
    )
    assert "logical/head.w" in migration.preserved_param_leaves
    assert "logical/blocks.0.w" in migration.initialized_param_leaves
    assert migration.schedule_counter_behavior.startswith("all known clocks reset")
    assert migration.new_state_bytes >= migration.old_state_bytes


def test_transfer_optimizer_state_reports_new_preserved_and_warnings():
    old_plan = _head_only_plan()
    new_plan = tiny_plan()
    old_bundle = axft.adamw_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    new_bundle = axft.adamw_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
    )
    old_state = old_bundle.init(old_plan.trainable)
    _, old_state = old_bundle.update(
        ones_like_trainable(old_plan.trainable),
        old_state,
        old_plan.trainable,
    )

    _, migrated_state, transfer = axft.transfer_optimizer_state(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        state_policy="preserve_shared",
        counter_policy="restart_schedule",
    )

    assert not transfer.exact
    assert "logical/head.w" in transfer.preserved_ids
    assert "logical/blocks.0.w" in transfer.new_ids
    assert transfer.dropped_ids == ()
    assert transfer.reset_ids == ()
    assert transfer.source_state_bytes > 0
    assert transfer.target_state_bytes >= transfer.source_state_bytes
    assert transfer.counter_policy["optimizer"] == "restart_schedule"
    assert transfer.counter_policy["selected_policy"] == "restart_schedule"
    assert transfer.counter_policy["optimizer_algorithm_schedule"] == "reset"
    assert transfer.counter_policy["finite_guard"] == "reset"
    assert transfer.counter_policy["accumulation"] == "reset"
    assert transfer.counter_policy["averaging"] == "reset"
    assert transfer.to_dict()["counter_policy"] == dict(transfer.counter_policy)
    assert any("new trainable parameters" in warning for warning in transfer.warnings)
    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:head", "key:w"),
        _state_leaf(old_state, "attr:mu", "key:head", "key:w"),
    )


def test_transfer_optimizer_state_can_be_exact_for_identical_stage():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    _, state = bundle.update(ones_like_trainable(plan.trainable), state, plan.trainable)

    _, migrated_state, transfer = axft.transfer_optimizer_state(
        old_plan=plan,
        old_bundle=bundle,
        old_state=state,
        new_plan=plan,
        new_bundle=bundle,
        state_policy="preserve_exact_group",
        counter_policy="continue_global_step",
    )

    assert transfer.exact
    assert transfer.converted_ids == ()
    assert transfer.new_ids == ()
    assert transfer.dropped_ids == ()
    assert transfer.reset_ids == ()
    assert transfer.source_state_bytes == transfer.target_state_bytes
    assert transfer.to_dict()["exact"] is True
    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:head", "key:w"),
        _state_leaf(state, "attr:mu", "key:head", "key:w"),
    )


def test_transfer_optimizer_state_reports_group_conversion():
    old_plan = tiny_plan()
    new_plan = _renamed_groups_plan()
    old_bundle = axft.hybrid_kron_adam_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )
    new_bundle = axft.hybrid_kron_adam_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )
    old_state = old_bundle.init(old_plan.trainable)
    _, old_state = old_bundle.update(
        ones_like_trainable(old_plan.trainable),
        old_state,
        old_plan.trainable,
    )

    _, migrated_state, transfer = axft.transfer_optimizer_state(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        state_policy="preserve_by_path_and_shape",
        counter_policy="restart_schedule",
    )

    assert not transfer.exact
    assert "logical/blocks.0.w" in transfer.converted_ids
    assert "logical/blocks.0.w" in transfer.preserved_ids
    assert any("deliberately transferred" in warning for warning in transfer.warnings)
    assert jnp.allclose(
        _state_leaf(
            migrated_state,
            "attr:Qs_preconditioners",
            "key:blocks",
            "idx:0",
            "key:w",
            "idx:0",
        ),
        _state_leaf(
            old_state,
            "attr:Qs_preconditioners",
            "key:blocks",
            "idx:0",
            "key:w",
            "idx:0",
        ),
    )


def test_reconfigure_reset_all_initializes_shared_state():
    old_plan = _head_only_plan()
    new_plan = tiny_plan()
    old_bundle = axft.adamw_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    new_bundle = axft.adamw_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
    )
    old_state = old_bundle.init(old_plan.trainable)
    _, old_state = old_bundle.update(
        ones_like_trainable(old_plan.trainable),
        old_state,
        old_plan.trainable,
    )

    _, migrated_state, migration = axft.reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        state_policy="reset_all",
    )

    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:head", "key:w"),
        0.0,
    )
    assert migration.preserved_state_leaves == ()


def test_reconfigure_counter_policy_is_explicit():
    old_plan = _head_only_plan()
    new_plan = tiny_plan()
    old_bundle = axft.adamw_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    new_bundle = axft.adamw_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
    )
    old_state = old_bundle.init(old_plan.trainable)
    _, old_state = old_bundle.update(
        ones_like_trainable(old_plan.trainable),
        old_state,
        old_plan.trainable,
    )

    _, restart_state, _ = axft.reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        counter_policy="restart_schedule",
    )
    _, continued_state, _ = axft.reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        counter_policy="continue_global_step",
    )

    assert all(
        jnp.all(count == 0) for count in _count_leaves(restart_state, "head_decay")
    )
    assert any(
        jnp.all(count > 0) for count in _count_leaves(continued_state, "head_decay")
    )


@pytest.mark.parametrize(
    ("counter_policy", "preserved_owners"),
    (
        ("restart_schedule", frozenset()),
        (
            "continue_global_step",
            frozenset(
                {
                    "optimizer_algorithm_schedule",
                    "finite_guard",
                    "accumulation",
                    "averaging",
                }
            ),
        ),
        (
            "continue_optimizer_step_with_new_schedule",
            frozenset({"optimizer_algorithm_schedule"}),
        ),
    ),
)
def test_reconfigure_applies_clock_policy_by_owner(counter_policy, preserved_owners):
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=1.0,
        accumulation_steps=2,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
        swa=axft.SWAConfig(enabled=True, start_step=0),
    )
    old_state = _advance_clock_fixture(bundle, plan.trainable)
    initial_state = bundle.init(plan.trainable)

    _, migrated_state, report = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=bundle,
        old_state=old_state,
        new_plan=plan,
        new_bundle=bundle,
        counter_policy=counter_policy,
    )

    expected_averages = old_state if "averaging" in preserved_owners else initial_state
    for field in ("ema_params", "swa_params"):
        expected = jax.tree.leaves(getattr(expected_averages, field))
        actual = jax.tree.leaves(getattr(migrated_state, field))
        assert all(jnp.array_equal(a, b) for a, b in zip(actual, expected, strict=True))
    old_counters = _counter_leaves(old_state)
    initial_counters = _counter_leaves(initial_state)
    migrated_counters = _counter_leaves(migrated_state)
    assert old_counters.keys() == initial_counters.keys() == migrated_counters.keys()
    assert {owner for owner, _ in old_counters.values()} == {
        "optimizer_algorithm_schedule",
        "finite_guard",
        "accumulation",
        "averaging",
    }
    for path, (owner, migrated) in migrated_counters.items():
        expected = (
            old_counters[path][1]
            if owner in preserved_owners
            else initial_counters[path][1]
        )
        assert jnp.array_equal(migrated, expected), path
    assert report.clock_behavior == {
        owner: "preserved" if owner in preserved_owners else "reset"
        for owner in (
            "optimizer_algorithm_schedule",
            "finite_guard",
            "accumulation",
            "averaging",
        )
    }
    serialized = report.to_dict()
    assert serialized["counter_policy"] == counter_policy
    assert serialized["clock_behavior"] == report.clock_behavior


@pytest.mark.parametrize(
    ("counter_policy", "preserved"),
    (
        ("restart_schedule", False),
        ("continue_global_step", True),
        ("continue_optimizer_step_with_new_schedule", True),
    ),
)
def test_reconfigure_schedule_free_step_count_is_optimizer_clock(
    counter_policy, preserved
):
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
    )
    old_state = bundle.init(plan.trainable)
    updates, old_state = bundle.update(
        ones_like_trainable(plan.trainable), old_state, plan.trainable
    )
    del updates

    _, migrated_state, report = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=bundle,
        old_state=old_state,
        new_plan=plan,
        new_bundle=bundle,
        counter_policy=counter_policy,
    )

    old_step = _state_leaf(old_state, "attr:step_count")
    migrated_step = _state_leaf(migrated_state, "attr:step_count")
    assert int(old_step) == 1
    assert int(migrated_step) == (1 if preserved else 0)
    if counter_policy == "continue_optimizer_step_with_new_schedule":
        assert "new schedule is evaluated at the continued optimizer step" in (
            report.schedule_counter_behavior
        )


def test_strict_migration_rejects_unknown_counter_name():
    state = _MysteryCounterState(jnp.asarray(1, dtype=jnp.int32))

    with pytest.raises(ValueError, match=r"unclassified.*attr:mystery_count"):
        migration_module._validate_counter_paths(state)


def test_counter_classification_covers_supported_legacy_names():
    assert migration_module._counter_owner(("attr:notfinite_count",)) == (
        "finite_guard"
    )
    assert migration_module._counter_owner(("attr:total_notfinite",)) == (
        "finite_guard"
    )


def test_reconfigure_preserves_kron_preconditioners_across_group_relabel():
    old_plan = tiny_plan()
    new_plan = _renamed_groups_plan()
    old_bundle = axft.hybrid_kron_adam_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )
    new_bundle = axft.hybrid_kron_adam_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )
    old_state = old_bundle.init(old_plan.trainable)
    _, old_state = old_bundle.update(
        ones_like_trainable(old_plan.trainable),
        old_state,
        old_plan.trainable,
    )

    _, migrated_state, migration = axft.reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_bundle=new_bundle,
        state_policy="preserve_by_path_and_shape",
        counter_policy="restart_schedule",
    )

    assert jnp.allclose(
        _state_leaf(
            migrated_state,
            "attr:Qs_preconditioners",
            "key:blocks",
            "idx:0",
            "key:w",
            "idx:0",
        ),
        _state_leaf(
            old_state,
            "attr:Qs_preconditioners",
            "key:blocks",
            "idx:0",
            "key:w",
            "idx:0",
        ),
    )
    assert any(
        "attr:Qs_preconditioners" in path for path in migration.preserved_state_leaves
    )
    assert "logical/blocks.0.w" in migration.changed_group_leaves


def test_reconfigure_rejects_incompatible_shared_parameter_shape():
    old_plan = TinyPlan(
        trainable={"head": {"w": jnp.ones((3, 1), dtype=jnp.float32)}},
        labels={"head": {"w": "head_decay"}},
        group_specs={
            "head_decay": TinyGroup(
                "head_decay",
                role="head",
                depth=None,
                lr_multiplier=1.0,
                weight_decay=True,
            )
        },
    )
    new_plan = TinyPlan(
        trainable={"head": {"w": jnp.ones((2, 1), dtype=jnp.float32)}},
        labels={"head": {"w": "head_decay"}},
        group_specs=old_plan.group_specs,
    )
    old_bundle = axft.adamw_from_plan(
        old_plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )
    new_bundle = axft.adamw_from_plan(
        new_plan,
        total_steps=20,
        schedule="constant",
        clip_global_norm=None,
    )

    with pytest.raises(ValueError, match="incompatible shared parameter"):
        axft.reconfigure_optimizer(
            old_plan=old_plan,
            old_bundle=old_bundle,
            old_state=old_bundle.init(old_plan.trainable),
            new_plan=new_plan,
            new_bundle=new_bundle,
        )


@pytest.mark.parametrize(
    "method",
    [
        axft.SOAPConfig(),
        axft.ShampooConfig(),
        axft.AdafactorConfig(min_dim_size_to_factor=2),
        axft.Dion3Config(),
        axft.APOLLOConfig(rank=1, projection_refresh_interval=None),
        axft.GaLoreConfig(rank=1, min_matrix_size=1),
    ],
)
def test_regrouping_preserves_each_parameters_next_update(method):
    def plan(keys, group):
        return TinyPlan(
            {key: jnp.ones((3, 2)) for key in keys},
            dict.fromkeys(keys, group),
            {group: TinyGroup(group, "weight", None, 1.0, False)},
        )

    def compile(plan):
        return axft.compile_optimizer(
            plan,
            method=replace(method, rank=dict.fromkeys(plan.group_specs, 1))
            if isinstance(method, axft.GaLoreConfig)
            else method,
            gradient_policy=axft.GradientPolicy(clip_global_norm=None),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        )

    old, new = plan(("b", "c"), "old"), plan(("a", "b", "c"), "new")
    source, target = compile(old), compile(new)
    grads = {"b": jnp.arange(6.0).reshape(3, 2) - 2, "c": jnp.eye(3, 2)}
    state = source.init(old.trainable)
    update = jax.jit(source.update)
    for _ in range(3):
        _, state = update(grads, state, old.trainable)
    expected, _ = update(grads, state, old.trainable)
    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        new_bundle=target,
        counter_policy="continue_global_step",
    )
    assert report.initialized_param_leaves == ("logical/a",)
    actual, _ = jax.jit(target.update)(
        {"a": grads["b"], **grads}, migrated, new.trainable
    )
    for key in grads:
        assert jnp.allclose(actual[key], expected[key], rtol=1e-5, atol=1e-8), key


def test_migration_moves_logical_moments_and_resets_a_changed_family():
    group = {"g": TinyGroup("g", "weight", None, 1.0, False)}
    old = TinyPlan({"w": jnp.ones((2, 2))}, {"w": "g"}, group)
    new = TinyPlan(
        {"renamed": old.trainable["w"]},
        {"renamed": "g"},
        group,
        identities={"renamed": old.identities["w"]},
    )
    before = axft.compile_optimizer(old, total_steps=8)
    _, state = before.update(old.trainable, before.init(old.trainable), old.trainable)
    for method in (None, axft.SOAPConfig()):
        after = axft.compile_optimizer(new, method=method, total_steps=8)
        _, moved, _ = axft.reconfigure_optimizer(
            old_plan=old,
            old_bundle=before,
            old_state=state,
            new_plan=new,
            new_bundle=after,
        )
        if method is None:
            assert jnp.array_equal(
                _state_leaf(moved, "attr:mu", "key:renamed"),
                _state_leaf(state, "attr:mu", "key:w"),
            )
        else:
            assert jnp.array_equal(_state_leaf(moved, "attr:mu"), jnp.zeros((2, 2)))


def test_incompatible_projection_resets_its_moments_and_basis_together():
    plan = TinyPlan(
        {"w": jnp.eye(3)}, {"w": "g"}, {"g": TinyGroup("g", "weight", None, 1.0, False)}
    )
    bundle = axft.compile_optimizer(
        plan, method=axft.APOLLOConfig(rank=1), total_steps=8
    )
    initial = bundle.init(plan.trainable)
    _, state = bundle.update(plan.trainable, initial, plan.trainable)
    # An old basis stored at a different precision cannot carry these moments.
    state = jax.tree_util.tree_map_with_path(
        lambda p, x: (
            x.astype(jnp.bfloat16) if _path_text(p).endswith("attr:projection") else x
        ),
        state,
    )
    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=bundle,
        old_state=state,
        new_plan=plan,
        new_bundle=bundle,
        strict=False,
    )
    assert report.to_state_transfer_report().reset_ids == ("logical/w",)
    for field in ("projection", "mu", "nu", "prev_update_norm"):
        assert any(
            p.endswith("attr:" + field) for p in report.incompatible_state_leaves
        )
        assert jnp.array_equal(
            _state_leaf(initial, "attr:" + field),
            _state_leaf(migrated, "attr:" + field),
        )


@pytest.mark.parametrize(
    ("conflict", "independent", "clock_behavior"),
    [(False, False, "preserved"), (True, False, "reset"), (True, True, "mixed")],
)
def test_merging_groups_requires_matching_algorithm_clocks(
    conflict, independent, clock_behavior
):
    def plan(labels):
        return TinyPlan(
            {k: jnp.eye(2) for k in labels},
            labels,
            {
                label: TinyGroup(label, "weight", None, 1.0, False)
                for label in set(labels.values())
            },
        )

    other = {"c": "other"} if independent else {}
    old = plan({"a": "left", "b": "right", **other})
    new = plan({"a": "both", "b": "both", **other})

    def build(p):
        return axft.compile_optimizer(p, method=axft.SOAPConfig(), total_steps=8)

    source, target = build(old), build(new)
    state = source.init(old.trainable)
    for _ in range(2):
        _, state = source.update(old.trainable, state, old.trainable)
    if conflict:
        state = jax.tree_util.tree_map_with_path(
            lambda path, x: (
                x + 1
                if "key:left" in _path_text(path)
                and _path_text(path).endswith("attr:count")
                else x
            ),
            state,
        )
    _, state, report = axft.reconfigure_optimizer(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        new_bundle=target,
        counter_policy="continue_global_step",
    )
    count = _state_leaf(state, "key:both", "attr:count")
    assert int(count) == (0 if conflict else 2)
    assert bool(jnp.any(_state_leaf(state, "key:both", "attr:mu"))) == (not conflict)
    if independent:
        assert int(_state_leaf(state, "key:other", "attr:count")) == 2
    assert report.clock_behavior["optimizer_algorithm_schedule"] == clock_behavior


def test_restarting_accumulation_clears_the_pending_gradient_with_its_clock():
    plan = _head_only_plan()
    bundle = axft.adamw_from_plan(plan, total_steps=8, accumulation_steps=2)
    init = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    _, pending = bundle.update(grads, init, plan.trainable)
    _, fresh, _ = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=bundle,
        old_state=pending,
        new_plan=plan,
        new_bundle=bundle,
        counter_policy="restart_schedule",
    )
    assert int(_state_leaf(fresh, "attr:mini_step")) == 0
    assert jnp.array_equal(
        _state_leaf(fresh, "attr:acc_grads"), _state_leaf(init, "attr:acc_grads")
    )


@pytest.mark.parametrize("freeze_a", [False, True])
def test_adapter_moments_follow_factor_ids_when_flattened_positions_shift(freeze_a):
    from tests.test_research_profiles import adapter_plan

    old = adapter_plan(jnp.eye(2), jnp.ones((2, 2)), freeze_a=freeze_a)
    extra = TinyPlan({"0": jnp.eye(2)}, {"0": "adapters"}, old.group_specs)
    new = replace(
        old,
        trainable=extra.trainable | old.trainable,
        frozen=extra.frozen | old.frozen,
        labels=extra.labels | old.labels,
        identities=extra.identities | old.identities,
    )
    pairs = (axft.AdapterPair("a", "b", 1.0),)
    method = axft.LoRAFAConfig(pairs) if freeze_a else axft.LoRAProConfig(pairs)
    source, target = (
        axft.compile_optimizer(
            p, method=method, gradient_policy=axft.GradientPolicy(clip_global_norm=None)
        )
        for p in (old, new)
    )

    state = source.init(old.trainable)
    grads = jax.tree.map(jnp.ones_like, old.trainable)
    _, state = source.update(grads, state, old.trainable)
    expected, _ = source.update(grads, state, old.trainable)
    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        new_bundle=target,
        counter_policy="continue_global_step",
    )
    assert report.to_state_transfer_report().reset_ids == ()
    actual, _ = target.update(extra.trainable | grads, migrated, new.trainable)
    for k in ("b",) if freeze_a else ("a", "b"):
        assert jnp.array_equal(actual[k], expected[k])
