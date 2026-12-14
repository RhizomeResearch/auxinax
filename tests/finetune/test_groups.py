import pytest

import auxinax.finetune as axft

from .helpers import tiny_lora_plan, tiny_plan


def test_compile_groups_applies_llrd_and_auxinax_rules_once():
    normalized = axft.validate_plan(tiny_plan())
    groups = axft.compile_groups(
        normalized.groups,
        axft.OptimizerConfig(base_lr=1e-3, weight_decay=0.05),
        (axft.GroupRule(label="head_decay", lr_multiplier=3.0, name="head_lr"),),
    )
    by_label = {group.source_label: group for group in groups}

    assert by_label["block_00_decay"].effective_lr == pytest.approx(5e-4)
    assert by_label["block_01_decay"].effective_lr == pytest.approx(1e-3)
    assert by_label["head_decay"].effective_lr == pytest.approx(6e-3)
    assert by_label["head_decay"].matched_rule_names == ("head_lr",)
    assert by_label["block_00_no_decay"].weight_decay_value == 0.0
    assert by_label["block_00_decay"].weight_decay_value == pytest.approx(0.05)


def test_compile_groups_supports_wd_ft_weight_decay_values():
    normalized = axft.validate_plan(tiny_plan())
    groups = axft.compile_groups(
        normalized.groups,
        axft.OptimizerConfig(base_lr=1e-3, weight_decay=0.123),
        (
            axft.GroupRule(role="backbone", weight_decay_value=0.05),
            axft.GroupRule(role="head", weight_decay_value=0.01),
        ),
    )
    by_label = {group.source_label: group for group in groups}

    assert by_label["block_00_decay"].weight_decay_value == pytest.approx(0.05)
    assert by_label["block_01_decay"].weight_decay_value == pytest.approx(0.05)
    assert by_label["head_decay"].weight_decay_value == pytest.approx(0.01)
    assert by_label["block_00_no_decay"].weight_decay_value == 0.0
    assert by_label["block_01_no_decay"].weight_decay_value == 0.0
    assert by_label["block_00_decay"].weight_decay is True
    assert by_label["block_00_no_decay"].weight_decay is False


def test_lora_b_ratio_applies_only_to_lora_b_labels():
    normalized = axft.validate_plan(tiny_lora_plan())
    groups = axft.compile_groups(
        normalized.groups,
        axft.OptimizerConfig(base_lr=2e-4, weight_decay=0.0, lora_b_lr_ratio=16.0),
    )
    by_label = {group.source_label: group for group in groups}

    assert by_label["lora_A_decay"].effective_lr == pytest.approx(2e-4)
    assert by_label["lora_B_decay"].effective_lr == pytest.approx(3.2e-3)


def test_conflicting_equal_priority_rules_raise():
    normalized = axft.validate_plan(tiny_plan())

    with pytest.raises(ValueError, match="conflicting weight_decay"):
        axft.compile_groups(
            normalized.groups,
            axft.OptimizerConfig(),
            (
                axft.GroupRule(role="head", weight_decay=True, priority=1),
                axft.GroupRule(role="head", weight_decay=False, priority=1),
            ),
        )


def test_conflicting_equal_priority_weight_decay_values_raise():
    normalized = axft.validate_plan(tiny_plan())

    with pytest.raises(ValueError, match="conflicting weight_decay"):
        axft.compile_groups(
            normalized.groups,
            axft.OptimizerConfig(),
            (
                axft.GroupRule(role="backbone", weight_decay_value=0.05, priority=1),
                axft.GroupRule(tag="block", weight_decay_value=0.01, priority=1),
            ),
        )


def test_preview_groups_includes_matched_rule_names():
    normalized = axft.validate_plan(tiny_plan())
    groups = axft.compile_groups(
        normalized.groups,
        axft.OptimizerConfig(),
        (axft.GroupRule(label="head_decay", lr_multiplier=2.0, name="head_lr"),),
    )
    rows = {row["label"]: row for row in axft.preview_groups(groups)}

    assert rows["head_decay"]["matched_rules"] == ("head_lr",)


def test_required_group_rule_accepts_populated_match_from_iterator():
    plan = tiny_plan()
    rules = iter((axft.GroupRule(label="head_decay", required=True, name="head"),))

    groups = axft.compile_groups(
        axft.validate_plan(plan).groups,
        axft.OptimizerConfig(),
        rules,
    )

    assert {group.source_label for group in groups} >= {"head_decay"}
    assert next(
        group for group in groups if group.source_label == "head_decay"
    ).matched_rule_names == ("head",)


def test_required_group_rule_rejects_missing_and_empty_matches():
    plan = tiny_plan()

    with pytest.raises(ValueError, match="required group rule 'missing'"):
        axft.compile_optimizer(
            plan,
            total_steps=2,
            group_rules=(
                axft.GroupRule(label="missing", required=True, name="missing"),
            ),
        )

    groups = axft.validate_plan(plan).groups
    empty_group = axft.PlanGroup(
        label="empty_decay",
        role="head",
        depth=None,
        lr_multiplier=1.0,
        weight_decay=True,
        tags=frozenset(),
    )
    with pytest.raises(ValueError, match="required group rule 'empty'"):
        axft.compile_groups(
            {**groups, "empty_decay": empty_group},
            axft.OptimizerConfig(),
            (axft.GroupRule(label="empty_decay", required=True, name="empty"),),
        )


def test_group_rule_terms_any_matching_validation_and_quantizer_specificity():
    plan = tiny_plan()
    groups = {
        **axft.validate_plan(plan).groups,
        "quant_scale": axft.PlanGroup(
            label="quant_scale",
            role="backbone",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=frozenset({"QUANT.SCALE"}),
            leaf_count=1,
            param_count=4,
            byte_count=16,
        ),
        "quant_zp": axft.PlanGroup(
            label="quant_zp",
            role="Quant.Zero_Point",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=frozenset(),
            leaf_count=1,
            param_count=4,
            byte_count=16,
        ),
    }

    # Mixed broad terms_any ("backbone", "quant.scale") must NOT override quantizer defaults.
    broad_rule = axft.GroupRule(
        terms_any=("BACKBONE", "quant.scale"),
        weight_decay_value=0.2,
        optimizer="muon_adam",
        name="broad",
    )
    compiled_broad = {
        g.source_label: g
        for g in axft.compile_groups(
            groups, axft.OptimizerConfig(base_lr=1e-3, weight_decay=0.05), (broad_rule,)
        )
    }
    assert compiled_broad["block_00_decay"].weight_decay_value == pytest.approx(0.2)
    assert compiled_broad["block_00_decay"].optimizer == "muon_adam"
    assert compiled_broad["quant_scale"].weight_decay_value == 0.0
    assert compiled_broad["quant_scale"].optimizer == "adamw"

    # All-quantizer terms_any ("quant.scale", "quant.zero_point") DOES count as specific.
    specific_rule = axft.GroupRule(
        terms_any=("QUANT.SCALE", "quant.zero_point"),
        lr_multiplier=0.5,
        weight_decay_value=0.02,
        name="quant_specific",
    )
    compiled_specific = {
        g.source_label: g
        for g in axft.compile_groups(
            groups,
            axft.OptimizerConfig(base_lr=1e-3, weight_decay=0.05),
            (specific_rule,),
        )
    }
    assert compiled_specific["quant_scale"].weight_decay_value == pytest.approx(0.02)
    assert compiled_specific["quant_scale"].effective_lr == pytest.approx(5e-4)
    assert compiled_specific["quant_zp"].weight_decay_value == pytest.approx(0.02)
    assert compiled_specific["quant_zp"].effective_lr == pytest.approx(5e-4)

    # Validation checks on terms_any and lr_multiplier.
    with pytest.raises(TypeError, match="terms_any must be a tuple"):
        axft.GroupRule(terms_any=["quant.scale"])  # type: ignore[arg-type]
    for bad_terms in (("",), ("   ",), (123,)):
        with pytest.raises(ValueError, match="terms_any elements"):
            axft.GroupRule(terms_any=bad_terms)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutually exclusive"):
        axft.GroupRule(role="backbone", terms_any=("quant.scale",))
    with pytest.raises(ValueError, match="mutually exclusive"):
        axft.GroupRule(tag="block", terms_any=("quant.scale",))
    for bad_lr in (True, False, 0.0, -1.0, float("nan"), float("inf"), "1.0"):
        with pytest.raises(ValueError, match="lr_multiplier"):
            axft.GroupRule(lr_multiplier=bad_lr)  # type: ignore[arg-type]


def test_group_rule_forbidden_enforcement_empty_groups_and_validation():
    groups = {
        **axft.validate_plan(tiny_plan()).groups,
        "latent_active": axft.PlanGroup(
            label="latent_active",
            role="block",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=frozenset({"quant.latent"}),
            leaf_count=1,
            param_count=4,
            byte_count=16,
        ),
        "latent_empty": axft.PlanGroup(
            label="latent_empty",
            role="block",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=frozenset({"latent_weight"}),
            leaf_count=0,
        ),
    }
    forbid_rule = axft.GroupRule(
        terms_any=("quant.latent", "latent_weight"),
        forbidden=True,
        name="no_latent",
    )

    with pytest.raises(
        ValueError, match=r"forbidden group rule 'no_latent'.*latent_active"
    ):
        axft.compile_groups(groups, axft.OptimizerConfig(), (forbid_rule,))

    # Empty matching group is allowed and does not record the forbidden rule name
    # or emit an unmatched-rule warning.
    only_empty = {k: v for k, v in groups.items() if k != "latent_active"}
    compiled = {
        g.source_label: g
        for g in axft.compile_groups(only_empty, axft.OptimizerConfig(), (forbid_rule,))
    }
    assert "no_latent" not in compiled["latent_empty"].matched_rule_names
    assert (
        axft.unmatched_rule_warnings(
            axft.validate_plan(tiny_plan()).groups, (forbid_rule,)
        )
        == ()
    )

    # Validation checks on forbidden.
    with pytest.raises(TypeError, match="forbidden must be a bool"):
        axft.GroupRule(forbidden=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutually exclusive"):
        axft.GroupRule(terms_any=("quant.latent",), forbidden=True, required=True)
    for modifier in (
        {"lr_multiplier": 0.5},
        {"weight_decay": False},
        {"weight_decay_value": 0.0},
        {"optimizer": "adamw"},
        {"freeze_after_steps": 5},
        {"freeze_after_fraction": 0.5},
    ):
        with pytest.raises(ValueError, match="modifier fields"):
            axft.GroupRule(terms_any=("quant.latent",), forbidden=True, **modifier)  # type: ignore[arg-type]
