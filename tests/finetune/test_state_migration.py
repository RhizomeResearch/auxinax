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
        state_policy="preserve_shared",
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
        state_policy="preserve_shared",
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


def test_freeze_groups_migration_roundtrip_with_averaging_and_multisteps():
    from auxinax.finetune.builders import _FactorizedAdamWState
    from auxinax.finetune.transforms import FreezeGroupsState

    plan = tiny_plan()
    common = {
        "schedule": axft.ScheduleConfig(kind="constant", total_steps=10),
        "accumulation": axft.AccumulationConfig(steps=2),
        "ema": axft.EMAConfig(enabled=True, decay=0.5),
        "swa": axft.SWAConfig(enabled=True, start_step=1),
    }
    plain_bundle = axft.compile_optimizer(plan, **common)
    frozen_bundle = axft.compile_optimizer(
        plan,
        **common,
        group_rules=(axft.GroupRule(label="head_decay", freeze_after_steps=5),),
    )

    state = plain_bundle.init(plan.trainable)
    assert any(
        isinstance(x, _FactorizedAdamWState)
        for x in jax.tree.leaves(
            state, is_leaf=lambda x: isinstance(x, _FactorizedAdamWState)
        )
    )
    # Run 4 microsteps (2 completed windows) with distinct gradients per leaf.
    grads_a = jax.tree.map(
        lambda x: None if x is None else jnp.ones_like(x),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    grads_b = jax.tree.map(
        lambda x: None if x is None else 2.0 * jnp.ones_like(x),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    params = plan.trainable
    for g in (grads_a, grads_b, grads_a, grads_b):
        u, state = plain_bundle.update(g, state, params)
        params = plain_bundle.apply_updates(params, u, stochastic=False)

    # Non-freeze migration omits freeze_schedule from clock_behavior (4-key contract).
    _, _, non_freeze_rep = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=plain_bundle,
        old_state=state,
        new_plan=plan,
        new_bundle=plain_bundle,
        counter_policy="continue_global_step",
    )
    assert "freeze_schedule" not in non_freeze_rep.clock_behavior

    # Stage 1 -> Stage 2: add freeze_after_steps (_FactorizedAdamWState -> FreezeGroupsState + MultiTransformState).
    _, stage2_state, rep_add = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=plain_bundle,
        old_state=state,
        new_plan=plan,
        new_bundle=frozen_bundle,
        counter_policy="continue_global_step",
    )
    assert rep_add.clock_behavior["freeze_schedule"] == "preserved"
    fg = next(
        x
        for x in jax.tree.leaves(
            stage2_state, is_leaf=lambda x: isinstance(x, FreezeGroupsState)
        )
        if isinstance(x, FreezeGroupsState)
    )
    assert int(fg.freeze_count) == 2
    assert jnp.allclose(
        stage2_state.ema_params["head"]["w"], state.ema_params["head"]["w"]
    )
    assert jnp.allclose(
        stage2_state.swa_params["head"]["w"], state.swa_params["head"]["w"]
    )
    assert int(stage2_state.ema_count) == int(state.ema_count) == 2
    assert int(stage2_state.swa_count) == int(state.swa_count) == 2

    # Under continue_optimizer_step_with_new_schedule, freeze_count resets to 0.
    _, stage2_reset, rep_reset = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=plain_bundle,
        old_state=state,
        new_plan=plan,
        new_bundle=frozen_bundle,
        counter_policy="continue_optimizer_step_with_new_schedule",
    )
    assert rep_reset.clock_behavior["freeze_schedule"] == "reset"
    fg_reset = next(
        x
        for x in jax.tree.leaves(
            stage2_reset, is_leaf=lambda x: isinstance(x, FreezeGroupsState)
        )
        if isinstance(x, FreezeGroupsState)
    )
    assert int(fg_reset.freeze_count) == 0

    # Stage 2 -> Stage 3: remove freeze_after_steps (MultiTransformState -> _FactorizedAdamWState).
    _, stage3_state, rep_rem = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=frozen_bundle,
        old_state=stage2_state,
        new_plan=plan,
        new_bundle=plain_bundle,
        counter_policy="continue_global_step",
    )
    assert "freeze_schedule" not in rep_rem.clock_behavior
    assert jnp.allclose(
        stage3_state.ema_params["head"]["w"], state.ema_params["head"]["w"]
    )
    # Qualify with next update on two same-shaped parameters receiving distinct gradients.
    distinct_grads = {
        "embed": None,
        "blocks": (
            {"w": jnp.full((2, 2), 0.3), "b": jnp.full((2,), 0.1)},
            {"w": jnp.full((2, 2), -0.7), "b": jnp.full((2,), -0.2)},
        ),
        "head": {"w": jnp.full((2, 1), 0.5)},
    }
    _, s_orig = plain_bundle.update(distinct_grads, state, params)
    u_orig, _ = plain_bundle.update(distinct_grads, s_orig, params)
    _, s_mig = plain_bundle.update(distinct_grads, stage3_state, params)
    u_mig, _ = plain_bundle.update(distinct_grads, s_mig, params)
    assert jnp.allclose(u_mig["blocks"][0]["w"], u_orig["blocks"][0]["w"], atol=1e-6)
    assert jnp.allclose(u_mig["blocks"][1]["w"], u_orig["blocks"][1]["w"], atol=1e-6)
    assert not jnp.allclose(u_mig["blocks"][0]["w"], u_mig["blocks"][1]["w"])


def test_schedule_free_averaging_mask_non_same_layout_transfer_preserves_coordinates():
    from auxinax.schedules.schedulefree import ScheduleFreeState

    old_plan = TinyPlan(
        trainable={
            "w1": jnp.ones((2, 2), dtype=jnp.float32),
            "w2": jnp.ones((2, 2), dtype=jnp.float32) * 2.0,
            "scale": jnp.ones((2, 1), dtype=jnp.float32),
        },
        labels={"w1": "backbone_decay", "w2": "backbone_decay", "scale": "quant_scale"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "quant_scale": TinyGroup(
                "quant_scale", "quant.scale", 0, 1.0, True, ("quant.scale",)
            ),
        },
    )
    new_plan = TinyPlan(
        trainable={
            **old_plan.trainable,
            "w3": jnp.ones((2, 2), dtype=jnp.float32) * 0.5,
        },
        labels={**old_plan.labels, "w3": "backbone_decay"},
        group_specs=old_plan.group_specs,
    )
    old_bundle = axft.compile_optimizer(
        old_plan,
        method=axft.ScheduleFreeConfig(),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
    )
    new_bundle = axft.compile_optimizer(
        new_plan,
        method=axft.ScheduleFreeConfig(),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
    )
    st = old_bundle.init(old_plan.trainable)
    g1 = {
        "w1": jnp.full((2, 2), 0.25, dtype=jnp.float32),
        "w2": jnp.full((2, 2), -0.9, dtype=jnp.float32),
        "scale": jnp.full((2, 1), 0.1, dtype=jnp.float32),
    }
    p = old_plan.trainable
    for _ in range(2):
        u, st = old_bundle.update(g1, st, p)
        p = old_bundle.apply_updates(p, u, stochastic=False)

    _, migrated, transfer = axft.transfer_optimizer_state(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=st,
        new_plan=new_plan,
        new_bundle=new_bundle,
        counter_policy="continue_global_step",
    )
    assert transfer.reset_ids == ()
    sf_old = next(
        x
        for x in jax.tree.leaves(st, is_leaf=lambda x: isinstance(x, ScheduleFreeState))
        if isinstance(x, ScheduleFreeState)
    )
    sf_new = next(
        x
        for x in jax.tree.leaves(
            migrated, is_leaf=lambda x: isinstance(x, ScheduleFreeState)
        )
        if isinstance(x, ScheduleFreeState)
    )
    assert jnp.array_equal(sf_new.z["w1"], sf_old.z["w1"])
    assert jnp.array_equal(sf_new.z["w2"], sf_old.z["w2"])
    assert sf_new.z["scale"] is None

    # Qualify with next update on both same-shaped parameters w1 and w2 with distinct gradients.
    g_next_old = {
        "w1": jnp.full((2, 2), 0.4, dtype=jnp.float32),
        "w2": jnp.full((2, 2), -0.3, dtype=jnp.float32),
        "scale": jnp.full((2, 1), 0.2, dtype=jnp.float32),
    }
    u_ref, _ = old_bundle.update(g_next_old, st, p)
    p_new = {**p, "w3": new_plan.trainable["w3"]}
    u_mig, _ = new_bundle.update(
        {**g_next_old, "w3": jnp.zeros((2, 2), dtype=jnp.float32)},
        migrated,
        p_new,
    )
    assert jnp.allclose(u_mig["w1"], u_ref["w1"], atol=1e-6)
    assert jnp.allclose(u_mig["w2"], u_ref["w2"], atol=1e-6)
    assert jnp.allclose(u_mig["scale"], u_ref["scale"], atol=1e-6)
    assert not jnp.allclose(u_mig["w1"], u_mig["w2"])


def test_factorized_adamw_to_freeze_groups_seeds_optimizer_clock_after_rejected_attempt():
    plan = tiny_plan()
    old_bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(name="adamw", base_lr=1e-3),
        schedule=axft.ScheduleConfig(total_steps=20, step_counter="attempt"),
        gradient_policy=axft.GradientPolicy(nonfinite="skip"),
    )
    old_state = old_bundle.init(plan.trainable)
    ones = jax.tree.map(
        lambda x: None if x is None else jnp.ones_like(x),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    nans = jax.tree.map(
        lambda x: None if x is None else jnp.full_like(x, jnp.nan),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    for _ in range(3):
        _, old_state = old_bundle.update(ones, old_state, plan.trainable)
    _, old_state = old_bundle.update(nans, old_state, plan.trainable)

    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=plan,
        counter_policy="continue_global_step",
        optimizer=axft.OptimizerConfig(name="adamw", base_lr=1e-3),
        schedule=axft.ScheduleConfig(total_steps=20, step_counter="optimizer"),
        group_rules=(axft.GroupRule(role="backbone", freeze_after_steps=5),),
    )
    assert int(migrated.freeze_count) == 3
    assert report.clock_behavior["freeze_schedule"] == "preserved"


def test_hybrid_qat_to_adamw_e2eqp_preserves_adam_clock_and_resets_mismatched_clocks():
    from auxinax.optim.adam import ScaleByAdamState

    qat_plan = TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=jnp.float32),
            "scale": jnp.ones((4, 1), dtype=jnp.float32),
            "zp": jnp.ones((4, 1), dtype=jnp.float32),
        },
        labels={"w": "latent_decay", "scale": "quant_scale", "zp": "quant_zp"},
        group_specs={
            "latent_decay": TinyGroup(
                "latent_decay", "block", 0, 1.0, True, ("quant.latent",)
            ),
            "quant_scale": TinyGroup(
                "quant_scale", "quant.scale", 0, 1.0, False, ("quant.scale",)
            ),
            "quant_zp": TinyGroup(
                "quant_zp", "quant.zero_point", 0, 1.0, False, ("quant.zero_point",)
            ),
        },
    )
    e2e_plan = TinyPlan(
        trainable={
            "w": None,
            "scale": jnp.ones((4, 1), dtype=jnp.float32),
            "zp": jnp.ones((4, 1), dtype=jnp.float32),
        },
        frozen={"w": jnp.ones((4, 4), dtype=jnp.float32), "scale": None, "zp": None},
        labels={"w": None, "scale": "quant_scale", "zp": "quant_zp"},
        group_specs={
            "quant_scale": TinyGroup(
                "quant_scale", "quant.scale", 0, 1.0, False, ("quant.scale",)
            ),
            "quant_zp": TinyGroup(
                "quant_zp", "quant.zero_point", 0, 1.0, False, ("quant.zero_point",)
            ),
        },
    )
    opt_cfg = axft.OptimizerConfig(
        name="muon_adam", base_lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0
    )
    muon_b = axft.compile_optimizer(
        qat_plan,
        method=axft.MuonConfig(ns_iters=2),
        optimizer=opt_cfg,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=20),
    )
    st = muon_b.init(qat_plan.trainable)
    g = {
        "w": jnp.ones((4, 4), dtype=jnp.float32),
        "scale": jnp.full((4, 1), 0.5, dtype=jnp.float32),
        "zp": jnp.full((4, 1), -0.3, dtype=jnp.float32),
    }
    p = qat_plan.trainable
    for _ in range(5):
        u, st = muon_b.update(g, st, p)
        p = muon_b.apply_updates(p, u, stochastic=False)

    e2e_b, e2e_st, rep = axft.reconfigure_optimizer(
        old_plan=qat_plan,
        old_bundle=muon_b,
        old_state=st,
        new_plan=e2e_plan,
        counter_policy="continue_global_step",
        optimizer=axft.OptimizerConfig(
            name="adamw", base_lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0
        ),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=20),
    )
    adam_st = next(
        x
        for x in jax.tree.leaves(
            e2e_st, is_leaf=lambda x: isinstance(x, ScaleByAdamState)
        )
        if isinstance(x, ScaleByAdamState)
    )
    assert int(adam_st.count) == 5
    assert rep.clock_behavior["optimizer_algorithm_schedule"] == "preserved"

    # Qualify with the next update on both same-shaped parameters with distinct gradients.
    g_next = {
        "w": None,
        "scale": jnp.full((4, 1), 0.7, dtype=jnp.float32),
        "zp": jnp.full((4, 1), -0.2, dtype=jnp.float32),
    }
    p_e2e = {"w": None, "scale": p["scale"], "zp": p["zp"]}
    u_ref, _ = muon_b.update(
        {"w": jnp.zeros((4, 4)), "scale": g_next["scale"], "zp": g_next["zp"]}, st, p
    )
    u_mig, _ = e2e_b.update(g_next, e2e_st, p_e2e)
    assert jnp.allclose(u_mig["scale"], u_ref["scale"], rtol=1e-6, atol=1e-7)
    assert jnp.allclose(u_mig["zp"], u_ref["zp"], rtol=1e-6, atol=1e-7)
    assert not jnp.allclose(u_mig["scale"], u_mig["zp"])

    # When source adamw groups have mismatched counts (e.g. quant_scale froze earlier),
    # transitioning to factorized AdamW resets moments and count cleanly rather than
    # pairing warm moments with count=0.
    frozen_muon_b = axft.compile_optimizer(
        qat_plan,
        method=axft.MuonConfig(ns_iters=2),
        optimizer=opt_cfg,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=20),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
    )
    st_f = frozen_muon_b.init(qat_plan.trainable)
    pf = qat_plan.trainable
    for _ in range(5):
        uf, st_f = frozen_muon_b.update(g, st_f, pf)
        pf = frozen_muon_b.apply_updates(pf, uf, stochastic=False)
    _, e2e_st_reset, rep_reset = axft.reconfigure_optimizer(
        old_plan=qat_plan,
        old_bundle=frozen_muon_b,
        old_state=st_f,
        new_plan=e2e_plan,
        counter_policy="continue_global_step",
        optimizer=axft.OptimizerConfig(
            name="adamw", base_lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0
        ),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=20),
    )
    adam_reset = next(
        x
        for x in jax.tree.leaves(
            e2e_st_reset, is_leaf=lambda x: isinstance(x, ScaleByAdamState)
        )
        if isinstance(x, ScaleByAdamState)
    )
    assert int(adam_reset.count) == 0
    assert jnp.all(adam_reset.mu["scale"] == 0.0)
    assert jnp.all(adam_reset.mu["zp"] == 0.0)
    assert rep_reset.clock_behavior["optimizer_algorithm_schedule"] == "reset"


def test_qat_caution_toggle_preserves_factorized_layout_ema_swa_and_coordinates():
    from auxinax.finetune.builders import _FactorizedAdamWState

    plan = TinyPlan(
        trainable={
            "w1": jnp.full((2, 2), 1.0, dtype=jnp.float32),
            "w2": jnp.full((2, 2), 2.0, dtype=jnp.float32),
            "scale": jnp.full((2, 1), 0.5, dtype=jnp.float32),
        },
        labels={"w1": "latent", "w2": "latent", "scale": "quant_scale"},
        group_specs={
            "latent": TinyGroup("latent", "backbone", 0, 1.0, True, ("quant.latent",)),
            "quant_scale": TinyGroup(
                "quant_scale", "quant.scale", 0, 1.0, False, ("quant.scale",)
            ),
        },
    )
    common = {
        "ema": axft.EMAConfig(enabled=True, decay=0.5),
        "swa": axft.SWAConfig(enabled=True, start_step=0, frequency=1),
    }
    b_off = axft.compile_optimizer(
        plan, recipe=axft.qat_adamw(total_steps=10, caution=False), **common
    )
    b_on = axft.compile_optimizer(
        plan, recipe=axft.qat_adamw(total_steps=10, caution=True), **common
    )
    st_off = b_off.init(plan.trainable)
    assert any(
        isinstance(x, _FactorizedAdamWState)
        for x in jax.tree.leaves(
            st_off, is_leaf=lambda x: isinstance(x, _FactorizedAdamWState)
        )
    )
    g1 = {
        "w1": jnp.full((2, 2), 0.4, dtype=jnp.float32),
        "w2": jnp.full((2, 2), -0.7, dtype=jnp.float32),
        "scale": jnp.full((2, 1), 0.2, dtype=jnp.float32),
    }
    p = plan.trainable
    for _ in range(2):
        u, st_off = b_off.update(g1, st_off, p)
        p = b_off.apply_updates(p, u, stochastic=False)

    # Toggle caution False -> True: exact same_layout preserves EMA/SWA & moments cleanly.
    _, st_on, rep_on = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=b_off,
        old_state=st_off,
        new_plan=plan,
        new_bundle=b_on,
        counter_policy="continue_global_step",
    )
    assert rep_on.clock_behavior["averaging"] == "preserved"
    assert jnp.allclose(st_on.ema_params["w1"], st_off.ema_params["w1"])
    assert jnp.allclose(st_on.swa_params["w2"], st_off.swa_params["w2"])
    assert int(st_on.ema_count) == int(st_off.ema_count) == 2

    # Toggle back True -> False and verify next update on two same-shaped leaves matches.
    _, st_back, _ = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=b_on,
        old_state=st_on,
        new_plan=plan,
        new_bundle=b_off,
        counter_policy="continue_global_step",
    )
    g2 = {
        "w1": jnp.full((2, 2), 0.15, dtype=jnp.float32),
        "w2": jnp.full((2, 2), -0.35, dtype=jnp.float32),
        "scale": jnp.full((2, 1), 0.05, dtype=jnp.float32),
    }
    u_ref, _ = b_off.update(g2, st_off, p)
    u_back, _ = b_off.update(g2, st_back, p)
    assert jnp.allclose(u_back["w1"], u_ref["w1"], atol=1e-6)
    assert jnp.allclose(u_back["w2"], u_ref["w2"], atol=1e-6)
    assert not jnp.allclose(u_back["w1"], u_back["w2"])


def test_reconfigure_and_transfer_warn_on_projection_drop_or_mode_change_only_after_strict_checks():
    import warnings

    plan = tiny_plan()
    b_none = axft.compile_optimizer(
        plan, schedule=axft.ScheduleConfig(kind="constant", total_steps=6)
    )
    b_unary = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=lambda p: p,
        project_params_takes_frozen=False,
    )
    b_dyn = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        project_params_fn=lambda p, f: p,
        project_params_takes_frozen=True,
    )
    st_none = b_none.init(plan.trainable)
    st_unary = b_unary.init(plan.trainable)
    st_dyn = b_dyn.init(plan.trainable)

    # 1. Dropping projection emits UserWarning with external-frame attribution on both APIs.
    for fn in (axft.reconfigure_optimizer, axft.transfer_optimizer_state):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn(
                old_plan=plan,
                old_bundle=b_unary,
                old_state=st_unary,
                new_plan=plan,
                new_bundle=b_none,
            )
        assert len(caught) == 1
        assert caught[0].category is UserWarning
        assert caught[0].filename == __file__
        assert "project_params_fn=None" in str(caught[0].message)

    # 2. Flipping unary <-> dynamic emits UserWarning with external-frame attribution.
    for old_b, old_st, new_b in ((b_unary, st_unary, b_dyn), (b_dyn, st_dyn, b_unary)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            axft.transfer_optimizer_state(
                old_plan=plan,
                old_bundle=old_b,
                old_state=old_st,
                new_plan=plan,
                new_bundle=new_b,
            )
        assert len(caught) == 1
        assert caught[0].category is UserWarning
        assert caught[0].filename == __file__
        assert "project_params_takes_frozen" in str(caught[0].message)

    # 3. Same projection mode or None -> projected emits zero warnings.
    for old_b, old_st, new_b in (
        (b_unary, st_unary, b_unary),
        (b_dyn, st_dyn, b_dyn),
        (b_none, st_none, b_dyn),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            axft.reconfigure_optimizer(
                old_plan=plan,
                old_bundle=old_b,
                old_state=old_st,
                new_plan=plan,
                new_bundle=new_b,
            )
        assert caught == []

    # 4. Strict ValueError (incompatible shared parameter shape) emits ZERO preceding warning.
    bad_plan = TinyPlan(
        trainable={
            **plan.trainable,
            "head": {"w": jnp.ones((4, 1), dtype=jnp.float32)},
        },
        labels=plan.labels,
        group_specs=plan.group_specs,
    )
    b_bad = axft.compile_optimizer(
        bad_plan, schedule=axft.ScheduleConfig(kind="constant", total_steps=6)
    )
    with warnings.catch_warnings(record=True) as caught_err:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="incompatible shared parameter leaves"):
            axft.reconfigure_optimizer(
                old_plan=plan,
                old_bundle=b_dyn,
                old_state=st_dyn,
                new_plan=bad_plan,
                new_bundle=b_bad,
                strict=True,
            )
    assert caught_err == []


def test_reconfigure_transfers_same_codec_state_verbatim_without_leaf_swap():
    """Verify same-codec stage transfer preserves exact next-update parity on
    two same-shaped parameters with distinct gradients."""
    from auxinax import CompandedCodec

    params = {
        "a": jnp.linspace(-0.4, 0.4, 64 * 32, dtype=jnp.float32).reshape(64, 32),
        "b": jnp.linspace(0.2, -0.6, 64 * 32, dtype=jnp.float32).reshape(64, 32),
    }
    plan = TinyPlan(
        trainable=params,
        labels={"a": "backbone", "b": "backbone"},
        group_specs={"backbone": TinyGroup("backbone", "backbone", 0, 1.0, True, ())},
        frozen={"a": None, "b": None},
    )
    sq = axft.StateQuantizationConfig(
        enabled=True, codec=CompandedCodec(group_size=32, min_size=64)
    )
    b1 = axft.adamw_from_plan(
        plan, total_steps=10, schedule="constant", state_quantization=sq
    )
    b2 = axft.adamw_from_plan(
        plan, total_steps=20, schedule="constant", state_quantization=sq
    )
    st = b1.init(params)
    g1 = {
        "a": jnp.full((64, 32), 0.15, dtype=jnp.float32),
        "b": jnp.full((64, 32), -0.35, dtype=jnp.float32),
    }
    _, st = jax.jit(b1.update)(g1, st, params)

    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=plan,
        old_bundle=b1,
        old_state=st,
        new_plan=plan,
        new_bundle=b2,
        state_policy="preserve_shared",
        counter_policy="continue_global_step",
        strict=True,
    )
    assert not report.incompatible_state_leaves

    g2 = {
        "a": jnp.full((64, 32), -0.05, dtype=jnp.float32),
        "b": jnp.full((64, 32), 0.25, dtype=jnp.float32),
    }
    u_ref, _ = jax.jit(b1.update)(g2, st, params)
    u_mig, _ = jax.jit(b2.update)(g2, migrated, params)
    for k in ("a", "b"):
        assert jnp.array_equal(u_mig[k], u_ref[k])
