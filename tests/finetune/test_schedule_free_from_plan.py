import math

import jax.numpy as jnp
import pytest

import auxinax.finetune as axft
from auxinax import apply_updates

from .helpers import (
    TinyGroup,
    TinyPlan,
    ones_like_trainable,
    tiny_lora_plan,
    tiny_plan,
    zeros_like_trainable,
)


def test_schedule_free_adam_from_plan_defaults_to_wsd():
    bundle = axft.schedule_free_adam_from_plan(tiny_plan(), total_steps=20)

    assert bundle.schedule_config.kind == "wsd"


def test_schedule_free_adam_from_plan_honors_explicit_warmup_cosine():
    schedule = axft.ScheduleConfig(
        kind="warmup_cosine",
        total_steps=20,
        warmup_steps=2,
        end_lr_ratio=0.1,
    )

    bundle = axft.schedule_free_adam_from_plan(
        tiny_plan(),
        total_steps=20,
        schedule=schedule,
        base_lr=1.0,
    )

    assert bundle.schedule_config == schedule
    preview_lr = max(group.effective_lr for group in bundle.report.groups)
    assert bundle.report.schedule_preview == axft.preview_schedule(
        schedule,
        peak_lr=preview_lr,
    )


def _adamw_recipe(total_steps=40, base_lr=1e-3):
    return axft.full_ft_adamw(total_steps=total_steps, base_lr=base_lr)


def test_schedule_free_on_adamw_recipe_keeps_warmup_and_drops_decay_and_momentum():
    recipe = _adamw_recipe()

    bundle = axft.compile_optimizer(
        tiny_plan(), recipe=recipe, method=axft.ScheduleFreeConfig()
    )

    # The recipe warms up over int(40 * 0.05) = 2 slots: half the peak, then the peak.
    peak = max(group.effective_lr for group in bundle.report.groups)
    preview = axft.preview_schedule(
        bundle.schedule_config, peak_lr=peak, steps=(0, 1, 2, 20, 39)
    )
    assert [point.value for point in preview] == pytest.approx(
        [peak / 2, peak, peak, peak, peak]
    )
    assert bundle.optimizer_config.b1 == 0.0
    assert bundle.optimizer_config.b2 == recipe.optimizer.b2
    assert bundle.optimizer_config.eps == recipe.optimizer.eps
    assert bundle.optimizer_config.weight_decay == recipe.optimizer.weight_decay
    assert bundle.method_config["config"]["sf_b1"] == 0.9


def test_schedule_free_plus_on_adamw_recipe_keeps_inner_momentum():
    recipe = _adamw_recipe()

    bundle = axft.compile_optimizer(
        tiny_plan(),
        recipe=recipe,
        method=axft.ScheduleFreeConfig(schedule_free_plus=True),
    )

    assert bundle.optimizer_config.b1 == recipe.optimizer.b1


def _mixed_quantizer_plan():
    return TinyPlan(
        trainable={"w": jnp.ones(4), "s": jnp.ones(2)},
        labels={"w": "weight", "s": "scale"},
        group_specs={
            "weight": TinyGroup("weight", "backbone", 0, 1.0, False),
            "scale": TinyGroup("scale", "quant.scale", 0, 1.0, False),
        },
    )


def test_schedule_free_checkpoint_distinguishes_plain_adamw_momentum():
    plan = _mixed_quantizer_plan()
    lr = 0.01

    def build(beta):
        return axft.compile_optimizer(
            plan,
            method=axft.ScheduleFreeConfig(),
            optimizer=axft.OptimizerConfig(base_lr=lr, b1=beta, eps=1e-8),
        )

    beta = 0.7
    bundle = build(beta)
    target = build(0.9)
    assert bundle.optimizer_config.b1 == target.optimizer_config.b1 == 0.0
    params = plan.trainable
    grads = ones_like_trainable(params)
    updates, state = bundle.update(grads, bundle.init(params), params)
    checkpoint = axft.make_state_checkpoint(bundle, state, model_checkpoint_id="step-1")
    with pytest.raises(axft.OptimizerStateRestoreError, match="method_config"):
        axft.restore_state_checkpoint(target, checkpoint, model_checkpoint_id="step-1")

    restored = axft.restore_state_checkpoint(
        bundle, checkpoint, model_checkpoint_id="step-1"
    )
    params = apply_updates(params, updates, stochastic=False)
    grads["s"] = -grads["s"]
    updates, _ = bundle.update(grads, restored, params)
    # For gradients +1 then -1 the corrected second moment is one.
    assert jnp.allclose(updates["s"], lr * (1 - beta) / (1 + beta))


def test_polyak_multiplier_does_not_scale_plain_adamw_quantizers():
    plan = _mixed_quantizer_plan()
    bundle = axft.compile_optimizer(
        plan,
        method=axft.ScheduleFreeConfig(schedule_free_plus=True, sf_b1_anneal_steps=4),
        optimizer=axft.OptimizerConfig(
            name="schedule_free_adam", base_lr=1.0, b2=0.95, eps=1e-8, weight_decay=0.0
        ),
        group_rules=(
            axft.GroupRule(
                terms_any=("quant.scale", "quant.zero_point"),
                lr_multiplier=0.0025,
                freeze_after_steps=2,
            ),
        ),
    )
    rates = {g.optimizer: g.effective_lr for g in bundle.report.groups}
    assert rates == {"adamw": 0.0025, "schedule_free_adam": 1.0}
    updates, _ = bundle.update(
        ones_like_trainable(plan.trainable),
        bundle.init(plan.trainable),
        plan.trainable,
        loss=1.0,
    )
    assert jnp.allclose(updates["w"], -1.0 / (4 * math.sqrt(math.pi / 2)))
    assert jnp.allclose(updates["s"], -0.0025)


def test_schedule_free_rejects_staggered_freezes_while_beta_changes():
    method = axft.ScheduleFreeConfig(sf_b1_anneal_steps=4)
    with pytest.raises(ValueError, match="freeze horizon"):
        axft.compile_optimizer(
            tiny_plan(),
            method=method,
            group_rules=(axft.GroupRule(role="head", freeze_after_steps=2),),
        )
    # After the fifth update the shared beta has reached its final value.
    axft.compile_optimizer(
        tiny_plan(),
        method=method,
        group_rules=(axft.GroupRule(role="head", freeze_after_steps=5),),
    )


def test_schedule_free_on_adamw_recipe_honors_explicit_schedule():
    recipe = _adamw_recipe()

    bundle = axft.compile_optimizer(
        tiny_plan(),
        recipe=recipe,
        method=axft.ScheduleFreeConfig(),
        schedule=recipe.schedule,
    )

    assert bundle.schedule_config == recipe.schedule


def test_schedule_free_named_optimizer_config_opts_into_inner_momentum():
    bundle = axft.compile_optimizer(
        tiny_plan(),
        method=axft.ScheduleFreeConfig(),
        optimizer=axft.OptimizerConfig(name="schedule_free_adam", b1=0.9),
        total_steps=40,
    )

    assert bundle.optimizer_config.b1 == 0.9


def test_schedule_free_adam_from_plan_reports_grouped_lrs():
    bundle = axft.schedule_free_adam_from_plan(
        tiny_plan(),
        total_steps=20,
        base_lr=1e-3,
        schedule="wsd",
        weight_decay=0.05,
        clip_global_norm=None,
    )
    groups = {group.source_label: group for group in bundle.report.groups}

    assert bundle.eval_params_kind == "schedule_free"
    assert groups["block_00_decay"].optimizer == "schedule_free_adam"
    assert groups["block_00_decay"].effective_lr == pytest.approx(5e-4)
    assert groups["head_decay"].effective_lr == pytest.approx(2e-3)
    assert groups["block_00_no_decay"].weight_decay_value == 0.0
    method_config = bundle.manifest()["method_config"]
    assert method_config["method"] == "schedule_free_adam"
    assert method_config["profile_fidelity"] == "safe_default"
    assert method_config["paper_profile"] is False
    assert method_config["known_deviations"] == ("uses_external_wsd_schedule",)
    assert method_config["config"]["external_schedule"] == "wsd"


def test_schedule_free_adamc_rejects_multiple_weight_decay_values():
    with pytest.raises(ValueError, match="Schedule-Free AdamC"):
        axft.schedule_free_adam_from_plan(
            tiny_plan(),
            total_steps=20,
            schedule="wsd",
            schedule_free_plus=True,
            group_rules=(
                axft.GroupRule(role="backbone", weight_decay_value=0.05),
                axft.GroupRule(role="head", weight_decay_value=0.01),
            ),
        )


def test_schedule_free_adam_updates_and_returns_eval_params():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=20,
        schedule="wsd",
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(
        ones_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )
    params = apply_updates(plan.trainable, updates, stochastic=False)
    updates, state = bundle.update(
        ones_like_trainable(params),
        state,
        params,
    )
    params = apply_updates(params, updates, stochastic=False)
    eval_params = bundle.eval_params(params, state)

    assert eval_params["embed"] is None
    assert eval_params["head"]["w"].shape == plan.trainable["head"]["w"].shape
    assert not jnp.allclose(eval_params["head"]["w"], params["head"]["w"])


def test_schedule_free_eval_params_unwraps_accumulation_and_finite_guard_state():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=20,
        schedule="wsd",
        clip_global_norm=None,
        accumulation_steps=2,
    )
    state = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    updates, state = bundle.update(grads, state, plan.trainable)
    params = apply_updates(plan.trainable, updates, stochastic=False)
    updates, state = bundle.update(grads, state, params)
    params = apply_updates(params, updates, stochastic=False)

    eval_params = bundle.eval_params(params, state)

    assert eval_params["blocks"][1]["w"].shape == params["blocks"][1]["w"].shape


def test_schedule_free_no_decay_leaf_unchanged_under_zero_gradients():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=20,
        schedule="wsd",
        weight_decay=0.1,
        clip_global_norm=None,
    )
    state = bundle.init(plan.trainable)
    updates, _ = bundle.update(
        zeros_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )

    assert jnp.allclose(updates["blocks"][0]["b"], 0.0)
    assert jnp.all(updates["blocks"][0]["w"] < 0.0)


def test_schedule_free_lora_plus_ratio_is_visible_in_report():
    bundle = axft.schedule_free_adam_from_plan(
        tiny_lora_plan(),
        total_steps=20,
        base_lr=2e-4,
        schedule="wsd",
        weight_decay=0.0,
        lora_b_lr_ratio=16.0,
    )
    groups = {group.source_label: group for group in bundle.report.groups}

    assert groups["lora_A_decay"].effective_lr == pytest.approx(2e-4)
    assert groups["lora_B_decay"].effective_lr == pytest.approx(3.2e-3)


def test_schedule_free_requires_total_steps():
    with pytest.raises(TypeError, match="required keyword-only argument"):
        axft.schedule_free_adam_from_plan(tiny_plan())
