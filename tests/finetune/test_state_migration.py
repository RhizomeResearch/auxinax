from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

import auxinax.finetune as axft
from auxinax.finetune import state_migration as migration_module

from .helpers import (
    TinyGroup,
    TinyPlan,
    assert_tree_allclose,
    ones_like_trainable,
    tiny_plan,
)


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


def _optimizer_counts(state):
    return {
        int(leaf)
        for path, leaf in jax.tree_util.tree_leaves_with_path(state)
        if _path_text(path).endswith("attr:count") and leaf.dtype == jnp.int32
    }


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


@pytest.fixture
def head_to_full():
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
    return {
        "old_plan": old_plan,
        "old_bundle": old_bundle,
        "old_state": old_state,
        "new_plan": new_plan,
        "new_bundle": new_bundle,
    }


def test_reconfigure_preserves_shared_head_moments_and_initializes_backbone(
    head_to_full,
):
    _, migrated_state, migration = axft.reconfigure_optimizer(
        **head_to_full,
        state_policy="preserve_shared",
        counter_policy="restart_schedule",
    )

    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:head", "key:w"),
        _state_leaf(head_to_full["old_state"], "attr:mu", "key:head", "key:w"),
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


def test_transfer_optimizer_state_reports_new_preserved_and_warnings(head_to_full):
    _, migrated_state, transfer = axft.transfer_optimizer_state(
        **head_to_full,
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
        _state_leaf(head_to_full["old_state"], "attr:mu", "key:head", "key:w"),
    )


@pytest.mark.parametrize("build", [axft.adamw_from_plan, axft.muon_adam_from_plan])
def test_transfer_optimizer_state_can_be_exact_for_identical_stage(build):
    plan = tiny_plan()
    bundle = build(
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
    assert jax.tree.all(jax.tree.map(jnp.array_equal, migrated_state, state))


@pytest.mark.parametrize(
    ("mode", "decay", "reset_ids"), [("QUAD", 0.05, ("logical/w",)), ("EQ", 0.0, ())]
)
def test_kron_geometry_and_decay_changes_keep_independent_adamw_state(
    mode, decay, reset_ids
):
    from auxinax import PreconditionerMode

    params = {
        "w": jnp.ones((2, 2)),
        "s": jnp.ones(1),
        "head": jnp.array([0.34113, 0.92265, 1.628, 1.2725]) / 16,
    }
    plan = TinyPlan(
        params,
        {k: k for k in params},
        {
            "w": TinyGroup("w", "backbone", None, 1.0, False),
            "s": TinyGroup("s", "quant.scale", None, 1.0, False),
            "head": TinyGroup("head", "head", None, 1.0, True),
        },
    )

    def build(rule, weight_decay):
        return axft.hybrid_kron_adam_from_plan(
            plan,
            total_steps=8,
            schedule="constant",
            clip_global_norm=None,
            moment_dtype=jnp.bfloat16,
            group_rules=(axft.GroupRule(role="head", optimizer="adamw"),),
            weight_decay=weight_decay,
            preconditioner_mode=rule,
        )

    source = build(PreconditionerMode.EQ, 0.05)
    target = build(mode, decay)
    grads = jax.tree.map(lambda p: 0.7 * p, params)
    _, state = source.update(grads, source.init(params), params)
    q = _state_leaf(state, "attr:Qs_preconditioners", "key:w")
    assert q[0, 1] != 0 and q[1, 0] == 0
    assert source.manifest()["method_config"]["preconditioner_mode"] == "EQ"

    _, migrated, report = axft.transfer_optimizer_state(
        old_plan=plan,
        old_bundle=source,
        old_state=state,
        new_plan=plan,
        new_bundle=target,
        counter_policy="continue_global_step",
    )
    assert target.manifest()["method_config"]["preconditioner_mode"] == mode
    assert report.reset_ids == reset_ids
    assert jnp.array_equal(
        _state_leaf(migrated, "attr:mu", "key:s"),
        _state_leaf(state, "attr:mu", "key:s"),
    )
    # The BF16 head needs its own advanced stochastic rounding key.
    _, control = source.update(params, state, params)
    resumed, continued = target.update(params, migrated, params)
    for field in ("attr:key", "attr:mu", "attr:nu"):
        assert jnp.array_equal(
            _state_leaf(continued, "key:head", field),
            _state_leaf(control, "key:head", field),
        )

    if reset_ids:
        # A new geometry needs a fresh scale and momentum age.
        fresh, _ = target.update(params, target.init(params), params)
        assert jnp.allclose(resumed["w"], fresh["w"])


@pytest.mark.parametrize("role", ["backbone", "quant.scale"])
def test_new_group_cannot_repeat_an_unadvanced_kron_stream(role):
    def group(name, role):
        return TinyGroup(name, role, None, 1.0, False)

    p = jnp.ones(2)
    old = TinyPlan({"w": p}, {"w": "z"}, {"z": group("z", "backbone")})
    new = TinyPlan(
        {"w": p, "q": p},
        {"w": "z", "q": "a"},
        {**old.group_specs, "a": group("a", role)},
    )
    method = axft.KronConfig(preconditioner_mode="Q0p5EQ1p5")
    source = axft.compile_optimizer(old, method=method, total_steps=8)
    state = source.init(old.trainable)
    _, moved, _ = axft.transfer_optimizer_state(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        method=axft.KronConfig(),
        total_steps=8,
    )

    def words(tree, label):
        return jax.random.key_data(_state_leaf(tree, "key:" + label, "attr:key"))

    assert jnp.array_equal(words(state, "z"), words(moved, "z"))
    assert not jnp.array_equal(words(moved, "a"), words(moved, "z"))


def test_splitting_kron_groups_keeps_independent_keys_and_resets_mixed_age_factors():
    def plan(labels):
        return TinyPlan(
            {k: jnp.full((2,), 0.0625) for k in labels},
            labels,
            {
                g: TinyGroup(g, "weight", None, 1.0, False)
                for g in sorted(set(labels.values()))
            },
        )

    old = plan({"a": "pair", "b": "pair", "c": "other"})
    new = plan({"a": "left", "b": "right", "c": "other", "d": "other"})
    method = axft.KronConfig(preconditioner_update_probability=0.0)
    source = axft.compile_optimizer(old, method=method, total_steps=8)
    _, state = source.update(old.trainable, source.init(old.trainable), old.trainable)
    target, migrated, report = axft.transfer_optimizer_state(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        method=method,
        total_steps=8,
        counter_policy="continue_global_step",
    )
    assert report.preserved_ids == ("logical/a", "logical/b")
    assert report.reset_ids == ("logical/c",)
    assert report.new_ids == ("logical/d",)
    left, right = (
        _state_leaf(migrated, "key:" + g, "attr:key") for g in ("left", "right")
    )
    assert not jnp.array_equal(jax.random.key_data(left), jax.random.key_data(right))
    assert not _state_leaf(migrated, "key:left", "attr:needs_scale_init")
    assert _state_leaf(migrated, "key:other", "attr:needs_scale_init")
    actual, _ = target.update(new.trainable, migrated, new.trainable)
    expected, _ = target.update(
        new.trainable, target.init(new.trainable), new.trainable
    )
    assert_tree_allclose(actual, expected)


def test_reconfigure_reset_all_initializes_shared_state(head_to_full):
    _, migrated_state, migration = axft.reconfigure_optimizer(
        **head_to_full, state_policy="reset_all"
    )

    assert jnp.allclose(
        _state_leaf(migrated_state, "attr:mu", "key:head", "key:w"),
        0.0,
    )
    assert migration.preserved_state_leaves == ()


def test_reconfigure_counter_policy_is_explicit(head_to_full):
    _, restart_state, _ = axft.reconfigure_optimizer(
        **head_to_full, counter_policy="restart_schedule"
    )
    _, continued_state, _ = axft.reconfigure_optimizer(
        **head_to_full, counter_policy="continue_global_step"
    )

    assert _optimizer_counts(restart_state) == {0}
    assert _optimizer_counts(continued_state) == {1}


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
    # Classify this fixture's clocks independently of the migration code.
    owners = {
        "count": "optimizer_algorithm_schedule",
        "consecutive_nonfinite": "finite_guard",
        "total_nonfinite": "finite_guard",
        "mini_step": "accumulation",
        "gradient_step": "accumulation",
        "step": "averaging",
        "ema_count": "averaging",
        "swa_count": "averaging",
    }
    observed = set()

    def check_clock(path, old, initial, migrated):
        if getattr(old, "shape", None) != () or not jnp.issubdtype(
            old.dtype, jnp.integer
        ):
            return
        field = path[-1].name
        observed.add(field)
        expected = old if owners[field] in preserved_owners else initial
        assert jnp.array_equal(migrated, expected), _path_text(path)

    jax.tree_util.tree_map_with_path(
        check_clock, old_state, initial_state, migrated_state
    )
    assert observed == owners.keys()
    assert report.clock_behavior == {
        owner: "preserved" if owner in preserved_owners else "reset"
        for owner in set(owners.values())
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


def test_reconfigure_preserves_kron_fit_across_group_relabel():
    old, new = tiny_plan(), _renamed_groups_plan()

    def build(plan, steps):
        return axft.hybrid_kron_adam_from_plan(
            plan,
            total_steps=steps,
            schedule="constant",
            clip_global_norm=None,
            preconditioner_mode="EQ",
        )

    source, target = build(old, 10), build(new, 20)
    # A non-unit initial gain exposes a second application of lazy scaling.
    grads = jax.tree.map(lambda p: jnp.full_like(p, 0.0625), old.trainable)
    _, state = source.update(grads, source.init(old.trainable), old.trainable)
    _, migrated, migration = axft.reconfigure_optimizer(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        new_bundle=target,
        counter_policy="continue_global_step",
    )
    transfer = migration.to_state_transfer_report()
    assert not transfer.exact
    assert "logical/blocks.0.w" in transfer.converted_ids
    assert "logical/blocks.0.w" in transfer.preserved_ids
    assert any("deliberately transferred" in warning for warning in transfer.warnings)
    assert any(
        "attr:Qs_preconditioners" in path for path in migration.preserved_state_leaves
    )
    assert "logical/blocks.0.w" in migration.changed_group_leaves
    factor = ("attr:Qs_preconditioners", "key:blocks", "idx:0", "key:w")
    assert jnp.array_equal(_state_leaf(migrated, *factor), _state_leaf(state, *factor))
    expected, _ = source.update(grads, state, old.trainable)
    actual, _ = target.update(grads, migrated, new.trainable)
    assert_tree_allclose(actual, expected)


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

    def build(p, rules=()):
        return axft.compile_optimizer(
            p, method=axft.SOAPConfig(), total_steps=8, group_rules=rules
        )

    source = build(old)
    target = build(new, (axft.GroupRule(role="weight", freeze_after_steps=6),))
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
    assert int(state.freeze_count) == (0 if conflict else 2)
    messages = report.to_state_transfer_report().warnings
    assert any("unique global step" in msg for msg in messages) == conflict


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
def test_adapter_history_survives_adding_and_removing_adamw_groups(freeze_a):
    from tests.test_research_profiles import adapter_plan

    old = adapter_plan(jnp.eye(2), jnp.ones((2, 2)), freeze_a=freeze_a)
    # The new head shifts both factor indices. A and B may have distinct
    # labels even though LoRA-Pro updates them together.
    extra = TinyPlan(
        {"0": jnp.float32(0.25), "scale": jnp.float32(0.5)},
        {"0": "head", "scale": "scales"},
        {
            "head": TinyGroup("head", "other", None, 1.0, True, ("head",)),
            "scales": TinyGroup("scales", "quant.scale", None, 1.0, True),
        },
    )
    labels = extra.labels | old.labels
    groups = extra.group_specs | old.group_specs
    if not freeze_a:
        labels["a"] = "factor_a"
        groups["factor_a"] = TinyGroup("factor_a", "peft", None, 1.0, True)
    new = TinyPlan(
        trainable=extra.trainable | old.trainable,
        frozen=extra.frozen | old.frozen,
        labels=labels,
        group_specs=groups,
        identities=extra.identities | old.identities,
    )
    pairs = (axft.AdapterPair("a", "b", 1.0),)
    method = axft.LoRAFAConfig(pairs) if freeze_a else axft.LoRAProConfig(pairs)

    def build(plan, rules=(), *, clip=None):
        return axft.compile_optimizer(
            plan,
            method=method,
            optimizer=axft.OptimizerConfig(base_lr=0.04, weight_decay=0.1, eps=1e-6),
            schedule=axft.ScheduleConfig(
                kind="warmup_cosine", total_steps=8, warmup_steps=4
            ),
            gradient_policy=axft.GradientPolicy(clip_global_norm=clip),
            group_rules=rules,
        )

    source = build(old)
    # Adding clipping changes the chain index of the joint adapter transform.
    target = build(new, (axft.GroupRule(tag="head", optimizer="adamw"),), clip=10.0)

    state = source.init(old.trainable)
    grads = jax.tree.map(jnp.ones_like, old.trainable)
    update = jax.jit(source.update)
    _, state = update(grads, state, old.trainable)
    _, migrated, report = axft.reconfigure_optimizer(
        old_plan=old,
        old_bundle=source,
        old_state=state,
        new_plan=new,
        new_bundle=target,
        counter_policy="continue_global_step",
    )
    assert report.to_state_transfer_report().reset_ids == ()
    actual, mixed_state = jax.jit(target.update)(
        grads | {"0": jnp.float32(-1e-6), "scale": jnp.float32(1e-7)},
        migrated,
        new.trainable,
    )
    # New AdamW groups are on the second warmup step but first bias correction.
    # A tiny gradient distinguishes epsilon placement, and only the head decays.
    lr = 0.04 * 2 / 4
    assert float(actual["scale"]) == pytest.approx(-lr * 1e-7 / (1e-7 + 1e-6))
    assert float(actual["0"]) == pytest.approx(-lr * (-0.5 + 0.1 * 0.25))
    expected, state = update(grads, state, old.trainable)
    for k in ("b",) if freeze_a else ("a", "b"):
        assert jnp.array_equal(actual[k], expected[k])

    _, restored, _ = axft.reconfigure_optimizer(
        old_plan=new,
        old_bundle=target,
        old_state=mixed_state,
        new_plan=old,
        new_bundle=source,
        counter_policy="continue_global_step",
    )
    assert jax.tree.all(jax.tree.map(jnp.array_equal, restored, state))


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


def test_schedule_free_preserves_annealed_coordinates_and_polyak_history_when_adding_a_leaf():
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
    beta_max = 0.98
    method = axft.ScheduleFreeConfig(
        sf_b1_anneal_steps=4, sf_b1_max=beta_max, polyak=True, polyak_beta=0.5
    )
    schedule = axft.ScheduleConfig(kind="constant", total_steps=10)
    old_bundle = axft.compile_optimizer(old_plan, method=method, schedule=schedule)
    new_bundle = axft.compile_optimizer(
        new_plan,
        method=method,
        schedule=schedule,
        ema=axft.EMAConfig(enabled=True, source_view="optimizer"),
    )
    st = old_bundle.init(old_plan.trainable)
    g1 = {
        "w1": jnp.full((2, 2), 0.25, dtype=jnp.float32),
        "w2": jnp.full((2, 2), -0.9, dtype=jnp.float32),
        "scale": jnp.full((2, 1), 0.1, dtype=jnp.float32),
    }
    p = old_plan.trainable
    for loss in (1.0, 0.5, 1.5):
        u, st = old_bundle.update(g1, st, p, loss=loss)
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

    # After three updates the zero-based annealing clock is halfway through.
    # Reconstruct the old average from y and z independently of the migration.
    beta = 1.0 - ((1.0 - method.sf_b1) * (1.0 - beta_max)) ** 0.5
    expected_x = (p["w1"] - (1.0 - beta) * sf_old.z["w1"]) / beta
    p_new = {**p, "w3": new_plan.trainable["w3"]}
    x_new = new_bundle.eval_params(p_new, migrated, view="schedule_free")
    assert jnp.allclose(x_new["w1"], expected_x, atol=2e-7, rtol=0)

    # Qualify with next update on both same-shaped parameters w1 and w2 with distinct gradients.
    g_next_old = {
        "w1": jnp.full((2, 2), 0.4, dtype=jnp.float32),
        "w2": jnp.full((2, 2), -0.3, dtype=jnp.float32),
        "scale": jnp.full((2, 1), 0.2, dtype=jnp.float32),
    }
    u_ref, _ = old_bundle.update(g_next_old, st, p, loss=1.0)
    u_mig, _ = new_bundle.update(
        {**g_next_old, "w3": jnp.zeros((2, 2), dtype=jnp.float32)},
        migrated,
        p_new,
        loss=1.0,
    )
    assert jnp.allclose(u_mig["w1"], u_ref["w1"], atol=1e-6)
    assert jnp.allclose(u_mig["w2"], u_ref["w2"], atol=1e-6)
    assert jnp.allclose(u_mig["scale"], u_ref["scale"], atol=1e-6)
    assert not jnp.allclose(u_mig["w1"], u_mig["w2"])


def test_factorized_adamw_to_freeze_groups_seeds_optimizer_clock_after_rejected_attempt():
    # A model field name can coincide with a clock in the enclosing state.
    class Params(NamedTuple):
        count: jax.Array | str
        freeze_count: jax.Array | str

    plan = TinyPlan(
        Params(jnp.ones(2), jnp.ones(())),
        Params("backbone", "head"),
        {k: TinyGroup(k, k, None, 1.0, False) for k in ("backbone", "head")},
    )
    old_bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(name="adamw", base_lr=1e-3),
        schedule=axft.ScheduleConfig(total_steps=20, step_counter="attempt"),
        gradient_policy=axft.GradientPolicy(nonfinite="skip"),
    )
    old_state = old_bundle.init(plan.trainable)
    ones = ones_like_trainable(plan.trainable)
    nans = jax.tree.map(lambda x: jnp.full_like(x, jnp.nan), ones)
    for _ in range(3):
        _, old_state = old_bundle.update(ones, old_state, plan.trainable)
    _, old_state = old_bundle.update(nans, old_state, plan.trainable)
    assert _optimizer_counts(old_state) == {3, 4}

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
    assert _optimizer_counts(migrated) == {3}
    assert report.clock_behavior["freeze_schedule"] == "preserved"


def _plans_before_and_after_quantization():
    fp = TinyPlan(
        {"w": jnp.ones(2), "head": jnp.ones(1)},
        {"w": "w", "head": "head"},
        {k: TinyGroup(k, k, None, 1.0, False) for k in ("w", "head")},
    )
    qat = TinyPlan(
        fp.trainable | {"s": jnp.ones(1)},
        fp.labels | {"s": "s"},
        fp.group_specs | {"s": TinyGroup("s", "quant.scale", None, 1.0, False)},
    )
    return fp, qat


@pytest.mark.parametrize(
    "method",
    [axft.ScheduleFreeConfig(), axft.KronConfig(preconditioner_update_probability=0.0)],
)
def test_adding_and_retuning_adamw_preserves_independent_groups(method):
    fp, qat = _plans_before_and_after_quantization()
    optimizer = axft.OptimizerConfig(base_lr=0.01, b1=0.7, eps=1e-8)
    schedule = axft.ScheduleConfig(kind="warmup_cosine", total_steps=8, warmup_steps=4)
    source = axft.compile_optimizer(
        fp, method=method, optimizer=optimizer, schedule=schedule
    )
    params = fp.trainable
    state = source.init(params)
    for _ in range(2):
        delta, state = source.update(fp.trainable, state, params)
        params = source.apply_updates(params, delta, stochastic=False)

    def transfer(plan, bundle, state, config):
        return axft.transfer_optimizer_state(
            old_plan=plan,
            old_bundle=bundle,
            old_state=state,
            new_plan=qat,
            method=method,
            optimizer=config,
            schedule=schedule,
            counter_policy="continue_global_step",
        )

    mixed, migrated, report = transfer(fp, source, state, optimizer)
    assert report.reset_ids == ()
    reference, _ = source.update(fp.trainable, state, params)
    params = params | {"s": qat.trainable["s"]}
    delta, state = mixed.update(qat.trainable, migrated, params)
    assert jnp.allclose(delta["w"], reference["w"])
    params = mixed.apply_updates(params, delta, stochastic=False)

    retuned, migrated, report = transfer(qat, mixed, state, replace(optimizer, b1=0.9))
    assert report.reset_ids == ("logical/s",)
    grads = jax.tree.map(jnp.negative, qat.trainable)
    reference, _ = mixed.update(grads, state, params)
    delta, _ = retuned.update(grads, migrated, params)
    assert jnp.allclose(delta["w"], reference["w"])
    # AdamW starts at age one, while the fourth warmup step uses the full rate.
    assert jnp.allclose(delta["s"], optimizer.base_lr)


@pytest.mark.parametrize("history", ["direct", "factorized_reset", "frozen_head"])
def test_fresh_quantizer_uses_global_schedule_for_warmup_and_freeze(history):
    fp, qat = _plans_before_and_after_quantization()
    schedule = axft.ScheduleConfig(kind="warmup_cosine", total_steps=8, warmup_steps=4)
    optimizer = axft.OptimizerConfig(base_lr=0.01, eps=1e-6)
    rules = (
        (axft.GroupRule(role="head", freeze_after_steps=1),)
        if history == "frozen_head"
        else ()
    )
    source = axft.compile_optimizer(
        fp, optimizer=optimizer, schedule=schedule, group_rules=rules
    )
    state = source.init(fp.trainable)
    for _ in range(3):
        _, state = source.update(fp.trainable, state, fp.trainable)

    def transfer(old, bundle, state, *, rules=()):
        return axft.reconfigure_optimizer(
            old_plan=old,
            old_bundle=bundle,
            old_state=state,
            new_plan=qat,
            counter_policy="continue_global_step",
            optimizer=optimizer,
            schedule=schedule,
            group_rules=rules,
        )

    if history == "factorized_reset":
        # A factorized transfer resets the shared Adam age to zero, while
        # the accepted-update schedule stays at three.
        source, state, _ = transfer(fp, source, state)
    target, migrated, report = transfer(
        qat if history == "factorized_reset" else fp,
        source,
        state,
        rules=(axft.GroupRule(role="quant.scale", freeze_after_steps=4),),
    )
    assert int(migrated.freeze_count) == 3
    assert report.clock_behavior["freeze_schedule"] == "preserved"
    grads = jax.tree.map(jnp.zeros_like, qat.trainable)
    grads["s"] = jnp.full((1,), 1e-7)
    before, state = target.update(grads, migrated, qat.trainable)
    after, _ = target.update(grads, state, qat.trainable)
    assert float(before["s"][0]) == pytest.approx(-0.01 * 1e-7 / (1e-7 + 1e-6))
    assert float(after["s"][0]) == 0.0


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
