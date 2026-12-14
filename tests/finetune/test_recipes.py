import jax.numpy as jnp
import pytest

import auxinax.finetune as axft

from .helpers import TinyGroup, TinyPlan


def _head_backbone_plan() -> TinyPlan:
    trainable = {
        "block": {
            "w": jnp.ones((2, 2), dtype=jnp.float32),
            "b": jnp.ones((2,), dtype=jnp.float32),
        },
        "head": {
            "w": jnp.ones((2, 1), dtype=jnp.float32),
            "b": jnp.ones((1,), dtype=jnp.float32),
        },
    }
    labels = {
        "block": {"w": "block_decay", "b": "block_no_decay"},
        "head": {"w": "head_decay", "b": "head_no_decay"},
    }
    groups = {
        "block_decay": TinyGroup(
            "block_decay",
            role="block",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("block",),
        ),
        "block_no_decay": TinyGroup(
            "block_no_decay",
            role="block",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=False,
            tags=("block", "bias"),
        ),
        "head_decay": TinyGroup(
            "head_decay",
            role="head",
            depth=None,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("head",),
        ),
        "head_no_decay": TinyGroup(
            "head_no_decay",
            role="head",
            depth=None,
            lr_multiplier=1.0,
            weight_decay=False,
            tags=("head", "bias"),
        ),
    }
    return TinyPlan(trainable=trainable, labels=labels, group_specs=groups)


def test_head_backbone_adamw_recipe_compiles_expected_policy():
    bundle = axft.compile_optimizer(
        _head_backbone_plan(),
        recipe=axft.head_backbone_adamw(
            total_steps=10,
            backbone_lr=1e-5,
            head_lr=1e-3,
            backbone_weight_decay=0.05,
            head_weight_decay=0.01,
            no_decay_tags=("bias",),
            eps=1e-8,
        ),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
    )
    groups = {group.source_label: group for group in bundle.report.groups}

    assert groups["block_decay"].effective_lr == pytest.approx(1e-5)
    assert groups["block_decay"].weight_decay_value == pytest.approx(0.05)
    assert groups["block_no_decay"].weight_decay_value == 0.0
    assert groups["head_decay"].effective_lr == pytest.approx(1e-3)
    assert groups["head_decay"].weight_decay_value == pytest.approx(0.01)
    assert groups["head_no_decay"].effective_lr == pytest.approx(1e-3)
    assert groups["head_no_decay"].weight_decay_value == 0.0
    assert groups["head_no_decay"].matched_rule_names == (
        "head_backbone:head",
        "no_decay:bias",
    )
    assert bundle.optimizer_config.eps == pytest.approx(1e-8)


def test_discriminative_adamw_rules_return_direct_builder_inputs():
    base_lr, weight_decay, rules = axft.discriminative_adamw_rules(
        backbone_lr=2e-5,
        head_lr=2e-3,
        backbone_weight_decay=0.02,
        head_weight_decay=0.01,
        no_decay_tags=("bias",),
    )
    bundle = axft.adamw_from_plan(
        _head_backbone_plan(),
        total_steps=10,
        base_lr=base_lr,
        weight_decay=weight_decay,
        group_rules=rules,
        schedule="constant",
        clip_global_norm=None,
    )
    groups = {group.source_label: group for group in bundle.report.groups}

    assert groups["block_decay"].effective_lr == pytest.approx(2e-5)
    assert groups["head_decay"].effective_lr == pytest.approx(2e-3)
    assert groups["head_decay"].weight_decay_value == pytest.approx(0.01)
    assert groups["head_no_decay"].weight_decay_value == 0.0


def test_precision_presets_name_supported_low_precision_policies():
    mixed = axft.bf16_mixed_precision()
    assert mixed.master_params == "auto"
    assert mixed.moment_dtype == jnp.float32
    assert axft.bf16_mixed_precision(moment_dtype=jnp.bfloat16).moment_dtype == (
        jnp.bfloat16
    )

    master_free = axft.bf16_master_free_precision()
    assert master_free.master_params == "never"
    assert master_free.parameter_rounding == "stochastic"
    assert master_free.moment_dtype == jnp.bfloat16

    fp16 = axft.fp16_mixed_precision(static_loss_scale=1024.0, growth_interval=10)
    assert fp16.master_params == "auto"
    assert fp16.loss_scale == "dynamic"
    assert fp16.static_loss_scale == 1024.0
    assert fp16.growth_interval == 10
    with pytest.raises(ValueError, match="static_loss_scale"):
        axft.fp16_mixed_precision(static_loss_scale=0.0)


@pytest.mark.parametrize(
    "anchor,a,b", [("A", 1, 16), ("B", 1 / 16, 1), ("geometric_mean", 0.25, 4)]
)
def test_lora_plus_anchors_and_explicit_recipe_override(anchor, a, b):
    labels = {"a": "lora_A", "b": "lora_B"}
    plan = TinyPlan(
        {"a": jnp.ones((2, 4)), "b": jnp.ones((4, 2))},
        labels,
        {label: TinyGroup(label, "peft", None, 1.0, True) for label in labels.values()},
    )
    recipe = axft.FineTuneOptimizerRecipe(
        optimizer=axft.OptimizerConfig(base_lr=0.01),
        schedule=axft.ScheduleConfig(kind="constant"),
        lora_plus=axft.LoRAPlusConfig(),
        group_rules=(axft.GroupRule(label="lora_B", lr_multiplier=3.0),),
    )
    bundle = axft.compile_optimizer(
        plan,
        recipe=recipe,
        group_rules=(),
        lora_plus=axft.LoRAPlusConfig(anchor=anchor, weight_decay_B=0.02),
    )
    groups = {g.source_label: g for g in bundle.report.groups}
    assert groups["lora_A"].effective_lr == pytest.approx(0.01 * a)
    assert groups["lora_B"].effective_lr == pytest.approx(0.01 * b)
    assert groups["lora_A"].weight_decay_value == 0.0
    assert groups["lora_B"].weight_decay_value == 0.02


def _symmetric_qat_plan(*, include_zp: bool = False) -> TinyPlan:
    trainable = {
        "latent_w": jnp.ones((4, 4), dtype=jnp.float32),
        "scale": jnp.ones((4, 1), dtype=jnp.float32),
        "head_w": jnp.ones((4, 2), dtype=jnp.float32),
    }
    labels = {
        "latent_w": "block_latent",
        "scale": "block_scale",
        "head_w": "head_decay",
    }
    group_specs = {
        "block_latent": TinyGroup(
            "block_latent",
            role="attention.qkv",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("quant.latent",),
        ),
        "block_scale": TinyGroup(
            "block_scale",
            role="attention.qkv",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=False,
            tags=("quant.scale",),
        ),
        "head_decay": TinyGroup(
            "head_decay",
            role="head",
            depth=None,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("head",),
        ),
    }
    if include_zp:
        trainable["zp"] = jnp.zeros((4, 1), dtype=jnp.float32)
        labels["zp"] = "block_zp"
        group_specs["block_zp"] = TinyGroup(
            "block_zp",
            role="attention.qkv",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=False,
            tags=("quant.zero_point",),
        )
    return TinyPlan(trainable=trainable, labels=labels, group_specs=group_specs)


def test_qat_group_rules_composition_naming_warnings_and_validation():
    # Default: ParetoQ zero latent decay only (no no-op scale rule).
    default_rules = axft.qat_group_rules()
    assert [r.name for r in default_rules] == ["qat:latent_decay"]
    assert default_rules[0].priority == 1
    assert default_rules[0].weight_decay_value == 0.0

    # Joint scale/zero-point rule avoids unmatched warnings on symmetric QAT.
    joint_rules = axft.qat_group_rules(
        scale_lr_multiplier=0.5, freeze_scales_after_fraction=0.8
    )
    assert [r.name for r in joint_rules] == ["qat:latent_decay", "qat:quant_params"]
    bundle = axft.compile_optimizer(
        _symmetric_qat_plan(include_zp=False),
        recipe=axft.qat_adamw(
            total_steps=100,
            scale_lr_multiplier=0.5,
            freeze_scales_after_fraction=0.8,
        ),
    )
    assert bundle.optimizer_config.eps == pytest.approx(1e-8)
    assert bundle.report.warnings == ()
    by_label = {g.source_label: g for g in bundle.report.groups}
    assert by_label["block_latent"].weight_decay_value == 0.0
    assert by_label["head_decay"].weight_decay_value == pytest.approx(0.05)
    assert by_label["block_scale"].effective_lr == pytest.approx(5e-5)
    assert by_label["block_scale"].freeze_after_steps == 80

    # Distinct multipliers suppress the side whose multiplier == 1.0 when no freeze is set.
    zp_only_rules = axft.qat_group_rules(
        latent_weight_decay=None,
        scale_lr_multiplier=1.0,
        zero_point_lr_multiplier=0.25,
    )
    assert [r.name for r in zp_only_rules] == ["qat:quant.zero_point"]

    both_distinct = axft.qat_group_rules(
        latent_weight_decay=None,
        scale_lr_multiplier=0.5,
        zero_point_lr_multiplier=0.25,
    )
    assert [r.name for r in both_distinct] == [
        "qat:quant.scale",
        "qat:quant.zero_point",
    ]

    # Priority=1 composes with head_backbone_adamw priority=0 head rule without conflict.
    hb_recipe = axft.head_backbone_adamw(
        backbone_lr=1e-4, head_lr=1e-3, total_steps=20, eps=1e-8
    )
    hb_bundle = axft.compile_optimizer(
        _symmetric_qat_plan(include_zp=True),
        recipe=hb_recipe,
        group_rules=(
            *hb_recipe.group_rules,
            *axft.qat_group_rules(scale_lr_multiplier=0.5),
        ),
    )
    hb_groups = {g.source_label: g for g in hb_bundle.report.groups}
    assert hb_groups["block_latent"].weight_decay_value == 0.0
    assert hb_groups["head_decay"].weight_decay_value == pytest.approx(0.01)
    assert hb_groups["block_scale"].effective_lr == pytest.approx(5e-5)
    assert hb_groups["block_zp"].effective_lr == pytest.approx(5e-5)

    # lora_adamw accepts eps=1e-8 and composes with latent_weight_decay=None.
    lora_recipe = axft.lora_adamw(total_steps=10, eps=1e-8)
    assert lora_recipe.optimizer.eps == pytest.approx(1e-8)
    assert axft.qat_group_rules(latent_weight_decay=None) == ()

    # Entry validation rejects bool, non-finite, out-of-range, and mutually exclusive args.
    for kwargs in (
        {"latent_weight_decay": True},
        {"latent_weight_decay": -0.1},
        {"scale_lr_multiplier": False},
        {"scale_lr_multiplier": 0.0},
        {"zero_point_lr_multiplier": float("inf")},
        {"freeze_scales_after_steps": True},
        {"freeze_scales_after_steps": -1},
        {"freeze_scales_after_fraction": 1.5},
        {"freeze_scales_after_steps": 1, "freeze_scales_after_fraction": 0.5},
        {"priority": True},
    ):
        with pytest.raises(ValueError):
            axft.qat_group_rules(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="caution must be a bool"):
        axft.qat_adamw(caution=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="total_steps"):
        axft.qat_adamw(total_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_lr"):
        axft.qat_adamw(base_lr=0.0)


def test_qat_scale_only_adamw_accepts_valid_plans_and_forbids_latent_weights():
    # Valid role-only scale plan with trainable norm and bias (matches quant_scales_trainable_spec).
    role_only_plan = TinyPlan(
        trainable={
            "scale": jnp.ones((4, 1), dtype=jnp.float32),
            "zp": jnp.zeros((4, 1), dtype=jnp.float32),
            "norm": jnp.ones((4,), dtype=jnp.float32),
            "bias": jnp.zeros((4,), dtype=jnp.float32),
        },
        labels={
            "scale": "s_grp",
            "zp": "zp_grp",
            "norm": "norm_grp",
            "bias": "bias_grp",
        },
        group_specs={
            "s_grp": TinyGroup(
                "s_grp",
                role="quant.scale",
                depth=0,
                lr_multiplier=1.0,
                weight_decay=False,
                tags=(),
            ),
            "zp_grp": TinyGroup(
                "zp_grp",
                role="quant.zero_point",
                depth=0,
                lr_multiplier=1.0,
                weight_decay=False,
                tags=(),
            ),
            "norm_grp": TinyGroup(
                "norm_grp",
                role="norm",
                depth=0,
                lr_multiplier=1.0,
                weight_decay=False,
                tags=("norm",),
            ),
            "bias_grp": TinyGroup(
                "bias_grp",
                role="bias",
                depth=0,
                lr_multiplier=1.0,
                weight_decay=False,
                tags=("bias",),
            ),
        },
    )
    recipe = axft.qat_scale_only_adamw(total_steps=50, zero_point_lr_multiplier=0.5)
    assert recipe.optimizer.eps == pytest.approx(1e-8)
    assert recipe.optimizer.weight_decay == 0.0
    assert recipe.optimizer.caution is False
    assert recipe.precision.moment_dtype == jnp.float32
    assert [r.name for r in recipe.group_rules] == [
        "qat_scale_only:quant.scale",
        "qat_scale_only:forbid_latent",
        "qat_scale_only:quant.zero_point",
    ]
    bundle = axft.compile_optimizer(role_only_plan, recipe=recipe)
    by_label = {g.source_label: g for g in bundle.report.groups}
    assert by_label["s_grp"].effective_lr == pytest.approx(5e-5)
    assert by_label["zp_grp"].effective_lr == pytest.approx(2.5e-5)
    assert by_label["norm_grp"].weight_decay_value == 0.0
    assert bundle.report.warnings == ()

    # Omitting zero_point_lr_multiplier (or passing 1.0) omits the extra zero-point rule.
    assert [
        r.name
        for r in axft.qat_scale_only_adamw(zero_point_lr_multiplier=1.0).group_rules
    ] == [
        "qat_scale_only:quant.scale",
        "qat_scale_only:forbid_latent",
    ]

    # Misconfigured QAT plan with trainable quant.latent fails at compile time.
    with pytest.raises(ValueError, match=r"qat_scale_only:forbid_latent.*block_latent"):
        axft.compile_optimizer(
            _symmetric_qat_plan(),
            recipe=axft.qat_scale_only_adamw(total_steps=50),
        )

    # Plan lacking any quant.scale group fails required rule.
    with pytest.raises(ValueError, match="qat_scale_only:quant.scale"):
        axft.compile_optimizer(
            _head_backbone_plan(),
            recipe=axft.qat_scale_only_adamw(total_steps=50),
        )

    with pytest.raises(ValueError, match="eps"):
        axft.qat_scale_only_adamw(eps=-1e-8)
    with pytest.raises(ValueError, match="zero_point_lr_multiplier"):
        axft.qat_scale_only_adamw(zero_point_lr_multiplier=True)  # type: ignore[arg-type]
    for bad_eps in (True, False, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            axft.lora_adamw(eps=bad_eps)  # type: ignore[arg-type]
