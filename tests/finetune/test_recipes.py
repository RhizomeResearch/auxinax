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
