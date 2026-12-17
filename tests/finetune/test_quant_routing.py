"""Quantization parameter routing, freeze_groups, Flora exclusion, and 18-family tests."""

from __future__ import annotations

import enum
import sys
import types
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax.finetune as axft
from auxinax import Blockwise8Codec
from auxinax.finetune.adapter_optim import AdapterState
from auxinax.finetune.builders import _FactorizedAdamWState
from auxinax.finetune.transforms import FreezeGroupsState
from auxinax.optim.adam import ScaleByAdamState
from auxinax.optim.codecs import EncodedStateLeaf, tree_state_nbytes
from auxinax.schedules.schedulefree import ScheduleFreeState

from .helpers import TinyGroup, TinyPlan, ones_like_trainable


def _find_state(tree: Any, cls: type) -> Any:
    return next(
        x
        for x in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, cls))
        if isinstance(x, cls)
    )


class _RoundingMode(enum.Enum):
    STE = "ste"
    STOCHASTIC = "stochastic"


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class _MetaWithEnum:
    weight: Any
    mode: _RoundingMode

    def tree_flatten_with_keys(self):
        return (((jax.tree_util.GetAttrKey("weight"), self.weight),), (self.mode,))

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(children[0], aux[0])


def _quant_plan(
    *, include_adapter_pair: bool = False, dtype: Any = jnp.float32
) -> TinyPlan:
    trainable: dict[str, Any] = {
        "latent_w": jnp.ones((8, 8), dtype=dtype),
        "head_w": jnp.ones((8, 8), dtype=dtype),
        "scale_ch": jnp.ones((8, 1), dtype=dtype),
        "scale_blk": jnp.ones((8, 4), dtype=dtype),
        "zero_pt": jnp.full((8, 1), 0.25, dtype=dtype),
        "frozen_slot": None,
    }
    labels: dict[str, Any] = {
        "latent_w": "backbone_latent_decay",
        "head_w": "head_decay",
        "scale_ch": "quant_scale_group",
        "scale_blk": "quant_scale_group",
        "zero_pt": "quant_zp_group",
        "frozen_slot": None,
    }
    group_specs = {
        "backbone_latent_decay": TinyGroup(
            "backbone_latent_decay",
            role="backbone",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("backbone", "quant.latent"),
        ),
        "head_decay": TinyGroup(
            "head_decay",
            role="head",
            depth=1,
            lr_multiplier=2.0,
            weight_decay=True,
            tags=("head", "weight"),
        ),
        "quant_scale_group": TinyGroup(
            "quant_scale_group",
            role="backbone",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("backbone", "quant.scale"),
        ),
        "quant_zp_group": TinyGroup(
            "quant_zp_group",
            role="quant.zero_point",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("backbone",),
        ),
    }
    frozen: dict[str, Any] = {k: None for k in trainable}
    if include_adapter_pair:
        trainable["lora_a"] = jnp.eye(4, 8, dtype=dtype)
        trainable["lora_b"] = jnp.ones((8, 4), dtype=dtype) * 0.1
        frozen["lora_a"] = None
        frozen["lora_b"] = None
        labels["lora_a"] = "adapters_decay"
        labels["lora_b"] = "adapters_decay"
        group_specs["adapters_decay"] = TinyGroup(
            "adapters_decay",
            role="adapter",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=True,
            tags=("adapter",),
        )
    return TinyPlan(
        trainable=trainable, labels=labels, group_specs=group_specs, frozen=frozen
    )


def test_specificity_gated_compile_groups_and_freeze_validation():
    plan = _quant_plan()
    normalized = axft.validate_plan(plan)
    opt = axft.OptimizerConfig(name="muon_adam", base_lr=1e-3, weight_decay=0.05)

    broad_opt_wd = axft.GroupRule(
        role="backbone",
        optimizer="muon_adam",
        weight_decay_value=0.05,
        name="broad_opt_wd",
    )
    broad_lr = axft.GroupRule(
        role="backbone",
        lr_multiplier=0.5,
        name="broad_lr",
    )
    broad_freeze = axft.GroupRule(
        role="backbone",
        freeze_after_fraction=0.75,
        name="broad_freeze",
    )

    compiled = axft.compile_groups(
        normalized.groups,
        opt,
        rules=(broad_opt_wd, broad_lr, broad_freeze),
        total_updates=100,
    )
    by_label = {g.source_label: g for g in compiled}

    # Quantizer scale ignores broad optimizer & weight_decay, keeps broad lr_multiplier & freeze.
    scale_g = by_label["quant_scale_group"]
    assert scale_g.optimizer == "adamw"
    assert scale_g.weight_decay is False
    assert scale_g.weight_decay_value == 0.0
    assert scale_g.rule_lr_multiplier == pytest.approx(0.5)
    assert scale_g.freeze_after_steps == 75
    assert "broad_opt_wd" not in scale_g.matched_rule_names
    assert "broad_lr" in scale_g.matched_rule_names
    assert "broad_freeze" in scale_g.matched_rule_names

    # Explicit tag="quant.scale" or exact case-sensitive label overrides optimizer & weight_decay.
    explicit_scale = axft.GroupRule(
        tag="quant.scale",
        weight_decay_value=0.01,
        name="explicit_scale_wd",
    )
    compiled_override = axft.compile_groups(
        normalized.groups,
        opt,
        rules=(broad_opt_wd, explicit_scale),
        total_updates=100,
    )
    override_by_label = {g.source_label: g for g in compiled_override}
    assert override_by_label["quant_scale_group"].weight_decay_value == pytest.approx(
        0.01
    )
    assert (
        "explicit_scale_wd" in override_by_label["quant_scale_group"].matched_rule_names
    )

    # Upstream plan weight_decay=False is preserved even with explicit quantizer rule.
    no_decay_plan = TinyPlan(
        trainable={"s": jnp.ones((4, 1))},
        labels={"s": "scale_no_decay"},
        group_specs={
            "scale_no_decay": TinyGroup(
                "scale_no_decay", "quant.scale", 0, 1.0, False, ("quant.scale",)
            )
        },
    )
    compiled_nd = axft.compile_groups(
        axft.validate_plan(no_decay_plan).groups,
        opt,
        rules=(axft.GroupRule(label="scale_no_decay", weight_decay_value=0.1),),
    )
    assert compiled_nd[0].weight_decay_value == 0.0

    # preview_groups keeps unchanged signature and emits freeze_after_steps.
    rows = axft.preview_groups(compiled)
    assert all("freeze_after_steps" in row for row in rows)
    row_by_label = {row["label"]: row for row in rows}
    assert row_by_label["quant_scale_group"]["freeze_after_steps"] == 75

    # Reject bools and invalid bounds on GroupRule.
    with pytest.raises(ValueError, match="freeze_after_steps"):
        axft.GroupRule(tag="quant.scale", freeze_after_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="freeze_after_fraction"):
        axft.GroupRule(tag="quant.scale", freeze_after_fraction=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutually exclusive"):
        axft.GroupRule(
            tag="quant.scale", freeze_after_steps=10, freeze_after_fraction=0.5
        )

    # freeze_after_fraction requires total_updates when matched.
    with pytest.raises(ValueError, match="total_updates"):
        axft.compile_groups(
            normalized.groups,
            opt,
            rules=(axft.GroupRule(tag="quant.scale", freeze_after_fraction=0.5),),
            total_updates=None,
        )

    # Same-priority conflict detected after fraction resolution.
    with pytest.raises(ValueError, match="conflicting freeze_after_steps"):
        axft.compile_groups(
            normalized.groups,
            opt,
            rules=(
                axft.GroupRule(tag="quant.scale", freeze_after_steps=50),
                axft.GroupRule(tag="quant.scale", freeze_after_fraction=0.6),
            ),
            total_updates=100,
        )
    # Matching resolved value at same priority succeeds.
    ok_same = axft.compile_groups(
        normalized.groups,
        opt,
        rules=(
            axft.GroupRule(tag="quant.scale", freeze_after_steps=50),
            axft.GroupRule(tag="quant.scale", freeze_after_fraction=0.5),
        ),
        total_updates=100,
    )
    assert {g.source_label: g for g in ok_same}[
        "quant_scale_group"
    ].freeze_after_steps == 50


def test_validate_plan_rejects_mixed_quant_latent_and_active_lignax_frozen(monkeypatch):
    bad_plan = TinyPlan(
        trainable={"w": jnp.ones((4, 4))},
        labels={"w": "mixed"},
        group_specs={
            "mixed": TinyGroup(
                "mixed", "backbone", 0, 1.0, True, ("quant.scale", "quant.latent")
            )
        },
    )
    with pytest.raises(ValueError, match="mixes quantizer parameters"):
        axft.validate_plan(bad_plan)

    # Non-inexact error includes path and dtype.
    int_plan = TinyPlan(
        trainable={"q": jnp.ones((4, 4), dtype=jnp.int8)},
        labels={"q": "g"},
        group_specs={"g": TinyGroup("g", "weight", 0, 1.0, True, ())},
    )
    with pytest.raises(ValueError, match=r"q.*int8"):
        axft.validate_plan(int_plan)

    # Passive lignax.roles check rejects active quant.frozen.
    mod = types.ModuleType("lignax")
    mod.roles = lambda tree: jax.tree.map(lambda _: "quant.frozen", tree)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lignax", mod)
    ok_plan = TinyPlan(
        trainable={"s": jnp.ones((4, 1), dtype=jnp.float32)},
        labels={"s": "g"},
        group_specs={"g": TinyGroup("g", "weight", 0, 1.0, True, ())},
    )
    with pytest.raises(ValueError, match=r"validate_plan.*quant\.frozen"):
        axft.validate_plan(ok_plan)


def test_enum_static_metadata_passes_plan_fingerprint():
    plan_a = TinyPlan(
        trainable={"layer": _MetaWithEnum(jnp.ones((4, 4)), _RoundingMode.STE)},
        labels={"layer": _MetaWithEnum("g", _RoundingMode.STE)},
        group_specs={"g": TinyGroup("g", "weight", 0, 1.0, True, ())},
    )
    plan_b = TinyPlan(
        trainable={"layer": _MetaWithEnum(jnp.ones((4, 4)), _RoundingMode.STOCHASTIC)},
        labels={"layer": _MetaWithEnum("g", _RoundingMode.STOCHASTIC)},
        group_specs={"g": TinyGroup("g", "weight", 0, 1.0, True, ())},
    )
    norm_a = axft.validate_plan(plan_a)
    norm_b = axft.validate_plan(plan_b)
    assert norm_a.fingerprint != norm_b.fingerprint


def test_non_qat_bf16_factorized_and_adamw8_keep_fp32_tags_preserved():
    # Non-QAT BF16 plan keeps BF16 moments and factorized AdamW.
    non_qat = TinyPlan(
        trainable={"embed": jnp.ones((4, 4)), "w": jnp.ones((4, 4))},
        labels={"embed": "embed_no_decay", "w": "backbone_decay"},
        group_specs={
            "embed_no_decay": TinyGroup(
                "embed_no_decay", "embed", 0, 1.0, False, ("embed",)
            ),
            "backbone_decay": TinyGroup(
                "backbone_decay", "backbone", 0, 1.0, True, ("backbone",)
            ),
        },
    )
    bundle = axft.compile_optimizer(
        non_qat,
        precision=axft.PrecisionConfig(moment_dtype=jnp.bfloat16),
        total_steps=10,
    )
    state = bundle.init(non_qat.trainable)
    assert any(
        isinstance(x, _FactorizedAdamWState)
        for x in jax.tree.leaves(
            state, is_leaf=lambda x: isinstance(x, _FactorizedAdamWState)
        )
    )
    adam_state = _find_state(state, ScaleByAdamState)
    assert adam_state.mu["embed"].dtype == jnp.bfloat16

    # Codec-enabled AdamW forces FP32 on keep_fp32_tags (embed) and quant.scale while
    # small non-exempt leaves inherit precision.moment_dtype / fallback_dtype (bf16)
    # and large leaves encode inside one single-tree _FactorizedAdamWState.
    mixed_q8 = TinyPlan(
        trainable={
            "embed": jnp.ones((4, 4)),
            "scale": jnp.ones((8, 1)),
            "small_w": jnp.ones((4, 4)),
            "big": jnp.ones((64, 64)),
        },
        labels={
            "embed": "embed_no_decay",
            "scale": "quant_scale",
            "small_w": "backbone_decay",
            "big": "backbone_decay",
        },
        group_specs={
            "embed_no_decay": TinyGroup(
                "embed_no_decay", "embed", 0, 1.0, False, ("embed",)
            ),
            "quant_scale": TinyGroup(
                "quant_scale", "quant.scale", 0, 1.0, True, ("quant.scale",)
            ),
            "backbone_decay": TinyGroup(
                "backbone_decay", "backbone", 0, 1.0, True, ("backbone",)
            ),
        },
    )
    q_cfg = axft.StateQuantizationConfig(
        enabled=True,
        codec=Blockwise8Codec(min_size=128, fallback_dtype=jnp.bfloat16),
    )
    b8 = axft.compile_optimizer(
        mixed_q8,
        state_quantization=q_cfg,
        precision=axft.PrecisionConfig(moment_dtype=jnp.bfloat16),
        total_steps=10,
    )
    assert b8.optimizer_config.name == "adamw"
    s8 = b8.init(mixed_q8.trainable)
    assert any(
        isinstance(x, _FactorizedAdamWState)
        for x in jax.tree.leaves(
            s8, is_leaf=lambda x: isinstance(x, _FactorizedAdamWState)
        )
    )
    adam_s8 = _find_state(s8, ScaleByAdamState)
    assert adam_s8.mu["embed"].dtype == jnp.float32
    assert adam_s8.mu["scale"].dtype == jnp.float32
    assert adam_s8.mu["small_w"].dtype == jnp.bfloat16
    assert isinstance(adam_s8.mu["big"], EncodedStateLeaf)
    est = axft.estimate_optimizer_state_memory(mixed_q8, b8)
    assert b8.report.estimated_state_bytes == est.total_bytes == tree_state_nbytes(s8)


def _all_18_families():
    return [
        ("adamw", None, jnp.bfloat16, False, None),
        (
            "adamw8",
            None,
            jnp.bfloat16,
            False,
            axft.StateQuantizationConfig(
                enabled=True,
                codec=Blockwise8Codec(min_size=16, fallback_dtype=jnp.bfloat16),
            ),
        ),
        (
            "muon_adam",
            axft.MuonConfig(ns_iters=2, beta1=0.95, adam_nesterov=True),
            jnp.bfloat16,
            False,
            None,
        ),
        (
            "normuon_adam",
            axft.NorMuonConfig(ns_iters=2, beta1=0.95),
            jnp.bfloat16,
            False,
            None,
        ),
        (
            "aurora_adam",
            axft.AuroraConfig(beta=0.95, polar_ns_iters=2),
            jnp.bfloat16,
            False,
            None,
        ),
        (
            "prism_adam",
            axft.PrismConfig(beta=0.95, ns_iters=2, adam_nesterov=True),
            jnp.bfloat16,
            False,
            None,
        ),
        ("kron_adam", axft.KronConfig(beta=0.95), jnp.bfloat16, False, None),
        ("schedule_free_adam", axft.ScheduleFreeConfig(), jnp.bfloat16, False, None),
        (
            "galore_adamw",
            axft.GaLoreConfig(rank=2, min_matrix_size=0),
            jnp.bfloat16,
            False,
            None,
        ),
        ("apollo_adamw", axft.APOLLOConfig(rank=2), jnp.bfloat16, False, None),
        ("dion", axft.DionConfig(rank_fraction=0.5), jnp.float32, False, None),
        ("dion2", axft.Dion2Config(fraction=0.5), jnp.float32, False, None),
        ("dion3", axft.Dion3Config(fraction=0.5), jnp.float32, False, None),
        ("soap", axft.SOAPConfig(precondition_frequency=2), jnp.float32, False, None),
        ("shampoo", axft.ShampooConfig(block_size=4), jnp.float32, False, None),
        ("adafactor", axft.AdafactorConfig(), jnp.float32, False, None),
        ("lora_fa", "lora_fa", jnp.float32, True, None),
        ("lora_pro", "lora_pro", jnp.float32, True, None),
    ]


@pytest.mark.parametrize(
    ("family", "method", "moment_dtype", "is_adapter", "state_quant"),
    _all_18_families(),
    ids=[row[0] for row in _all_18_families()],
)
def test_all_18_families_protect_quant_scales_and_match_state_estimates(
    family, method, moment_dtype, is_adapter, state_quant
):
    if is_adapter:
        if method == "lora_fa":
            base_plan = _quant_plan(include_adapter_pair=True)
            plan = TinyPlan(
                trainable={**base_plan.trainable, "lora_a": None},
                frozen={**base_plan.frozen, "lora_a": jnp.eye(4, 8, dtype=jnp.float32)},
                labels={**base_plan.labels, "lora_a": None},
                group_specs=base_plan.group_specs,
                identities=base_plan.identities,
                param_info=base_plan.param_info,
            )
            resolved_method: Any = axft.LoRAFAConfig(
                pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)
            )
        else:
            plan = _quant_plan(include_adapter_pair=True)
            resolved_method = axft.LoRAProConfig(
                pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)
            )
    else:
        plan = _quant_plan()
        resolved_method = method

    freeze_rule = axft.GroupRule(
        tag="quant.scale", freeze_after_fraction=0.5, name="freeze_scales"
    )
    opt_cfg = axft.OptimizerConfig(
        name="adamw8" if family == "adamw8" else "adamw",
        base_lr=1e-3,
        b1=0.87,
        weight_decay=0.05,
    )
    bundle = axft.compile_optimizer(
        plan,
        method=resolved_method,
        optimizer=opt_cfg,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.PrecisionConfig(moment_dtype=moment_dtype),
        state_quantization=state_quant,
        group_rules=(freeze_rule,),
    )
    assert bundle.optimizer_config.name == family

    table = {row["label"]: row for row in bundle.report.group_table()}
    assert table["quant_scale_group"]["optimizer"] == "adamw"
    assert table["quant_scale_group"]["weight_decay"] == 0.0
    assert table["quant_scale_group"]["state_policy"] == "adamw_fp32_moments"
    assert table["quant_scale_group"]["freeze_after_steps"] == 2
    assert table["quant_zp_group"]["optimizer"] == "adamw"
    assert table["quant_zp_group"]["weight_decay"] == 0.0
    assert table["quant_zp_group"]["state_policy"] == "adamw_fp32_moments"

    state = bundle.init(plan.trainable)
    estimate = axft.estimate_optimizer_state_memory(plan, bundle)
    measured = axft.optimizer_state_memory_summary(bundle, state)
    assert (
        bundle.report.estimated_state_bytes
        == estimate.total_bytes
        == tree_state_nbytes(state)
    )
    assert any(
        leaf.path.endswith("attr:freeze_count") and leaf.category == "counter"
        for leaf in measured.leaves
    )
    if is_adapter:
        # AdamW slots for the scale and zero point must be allocated only once.
        assert {"quant_scale_group", "quant_zp_group"} <= measured.by_group.keys()
        assert estimate.by_group == measured.by_group
        shapes = {k: v.shape for k, v in plan.trainable.items() if v is not None}
        if family == "lora_pro":
            a, b = shapes.pop("lora_a"), shapes.pop("lora_b")
            shapes["dense"] = (b[0], a[1])
        for role in ("first_moment", "second_moment"):
            slots = [leaf for leaf in measured.leaves if leaf.category == role]
            assert sorted(leaf.shape for leaf in slots) == sorted(shapes.values())
            assert all(leaf.dtype == "float32" for leaf in slots)

    # Verify quantizer scale moments are FP32 and scale updates freeze after step 2.
    params = plan.trainable
    grads = ones_like_trainable(params)
    for step_idx in range(3):
        updates, state = bundle.update(grads, state, params)
        if step_idx < 2:
            assert bool(jnp.any(updates["scale_ch"] != 0.0))
            assert bool(jnp.any(updates["scale_blk"] != 0.0))
        else:
            assert jnp.all(updates["scale_ch"] == 0.0)
            assert jnp.all(updates["scale_blk"] == 0.0)
            assert bool(jnp.any(updates["latent_w"] != 0.0))
        params = bundle.apply_updates(params, updates, stochastic=False)

    # For MultiTransformState families, verify quant_scale_group moments are strictly FP32.
    mt_states = [
        x
        for x in jax.tree.leaves(
            state, is_leaf=lambda x: isinstance(x, optax.MultiTransformState)
        )
        if isinstance(x, optax.MultiTransformState)
    ]
    if mt_states:
        scale_adam = _find_state(
            mt_states[0].inner_states["quant_scale_group"], ScaleByAdamState
        )
        assert scale_adam.mu["scale_ch"].dtype == jnp.float32
        assert scale_adam.mu["scale_blk"].dtype == jnp.float32
        assert scale_adam.nu["scale_blk"].dtype == jnp.float32


def test_hybrid_adam_group_uses_adam_b1_not_matrix_beta1():
    plan = _quant_plan()
    bundle = axft.muon_adam_from_plan(
        plan,
        muon=axft.MuonConfig(beta1=0.95, ns_iters=2, adam_nesterov=False),
        total_steps=4,
        schedule="constant",
        clip_global_norm=None,
        base_lr=1e-2,
        adam_b1=0.5,
        adam_b2=0.99,
        adam_eps=1e-8,
    )
    state = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    grads_2 = jax.tree.map(
        lambda x: None if x is None else 3.0 * x, grads, is_leaf=lambda x: x is None
    )
    _, state = bundle.update(grads, state, plan.trainable)
    _, state = bundle.update(grads_2, state, plan.trainable)
    mt = _find_state(state, optax.MultiTransformState)
    scale_adam = _find_state(mt.inner_states["quant_scale_group"], ScaleByAdamState)
    # After g1=1, g2=3 with b1=0.5: m1 = 0.5, m2 = 0.5*0.5 + 0.5*3 = 1.75 (NOT 0.95-decayed).
    assert jnp.allclose(scale_adam.mu["scale_ch"], 1.75, atol=1e-6)


def test_freeze_groups_zero_step_clip_nan_and_step_counters():
    plan = _quant_plan(dtype=jnp.bfloat16)
    # freeze_after_steps=0 must not promote BF16 gradients/updates.
    bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        gradient_policy=axft.GradientPolicy(clip_global_norm=1.0),
        precision=axft.PrecisionConfig(master_params="never"),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=0),),
    )
    state = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    # Standalone freeze_groups(identity) must not promote BF16 gradients/updates.
    from auxinax.finetune.transforms import freeze_groups

    id_tx = freeze_groups(
        optax.identity(),
        labels=plan.labels,
        group_freeze_steps={"quant_scale_group": 0},
    )
    id_grads = ones_like_trainable(plan.trainable)
    id_updates, _ = id_tx.update(id_grads, id_tx.init(plan.trainable), plan.trainable)
    assert id_updates["scale_ch"].dtype == jnp.bfloat16
    assert id_updates["latent_w"].dtype == jnp.bfloat16
    assert jnp.all(id_updates["scale_ch"] == 0.0)

    # Inject NaN in frozen scale group — bundle.update must isolate it so active groups update!
    grads_with_frozen_nan = {
        **grads,
        "scale_ch": jnp.full_like(grads["scale_ch"], jnp.nan),
        "scale_blk": jnp.full_like(grads["scale_blk"], 1e6),
    }
    updates, _ = bundle.update(grads_with_frozen_nan, state, plan.trainable)
    assert jnp.all(updates["scale_ch"] == 0.0)
    assert jnp.all(updates["scale_blk"] == 0.0)
    applied = bundle.apply_updates(plan.trainable, updates, stochastic=False)
    assert applied["scale_ch"].dtype == jnp.bfloat16
    assert jnp.array_equal(applied["scale_ch"], plan.trainable["scale_ch"])
    assert bool(jnp.all(jnp.isfinite(updates["latent_w"])))
    assert bool(jnp.any(updates["latent_w"] != 0.0))

    # Compare clip_global_norm with zero frozen grads vs huge frozen grads (frozen excluded from clip).
    grads_zero_frozen = {
        **grads,
        "scale_ch": jnp.zeros_like(grads["scale_ch"]),
        "scale_blk": jnp.zeros_like(grads["scale_blk"]),
    }
    updates_clean, _ = bundle.update(grads_zero_frozen, state, plan.trainable)
    assert jnp.array_equal(updates["latent_w"], updates_clean["latent_w"])

    # step_counter="optimizer" vs "attempt" clock synchronization on rejected nonfinite active grad.
    for counter in ("optimizer", "attempt"):
        b = axft.compile_optimizer(
            plan,
            schedule=axft.ScheduleConfig(
                kind="constant", total_steps=4, step_counter=counter
            ),
            precision=axft.PrecisionConfig(master_params="never"),
            group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=1),),
        )
        st = b.init(plan.trainable)
        bad_active = {**grads, "latent_w": jnp.full_like(grads["latent_w"], jnp.nan)}
        _, st_after_rej = b.update(bad_active, st, plan.trainable)
        fg = _find_state(st_after_rej, FreezeGroupsState)
        assert int(fg.freeze_count) == (1 if counter == "attempt" else 0)
        u2, _ = b.update(grads, st_after_rej, plan.trainable)
        if counter == "attempt":
            assert jnp.all(u2["scale_ch"] == 0.0)
        else:
            assert bool(jnp.any(u2["scale_ch"] != 0.0))


@pytest.mark.parametrize(
    ("scale", "gradient"),
    [(1.0, 5e20), (1e-20, 1.0), (1e20, 1.0)],
)
def test_mixed_lora_pro_preserves_representable_product_steps(scale, gradient):
    plan = _quant_plan(include_adapter_pair=True)
    # For orthonormal A and zero B the first step of scale * B matches
    # AdamW on the selected columns. Either g² or 1/scale² can exceed FP32.
    params = {**plan.trainable, "lora_b": jnp.zeros_like(plan.trainable["lora_b"])}
    plan = replace(plan, trainable=params)
    bundle = axft.compile_optimizer(
        plan,
        method=axft.LoRAProConfig((axft.AdapterPair("lora_a", "lora_b", scale),)),
        optimizer=axft.OptimizerConfig(base_lr=0.01, weight_decay=0.0, eps=1e-6),
    )
    grads = jax.tree.map(jnp.zeros_like, params)
    grads["lora_b"] = jnp.full_like(params["lora_b"], scale * gradient)
    grads["scale_ch"] = jnp.full_like(params["scale_ch"], gradient)
    updates, _ = jax.jit(bundle.update)(grads, bundle.init(params), params)
    expected = -0.01 * gradient / (gradient + 1e-6)
    np.testing.assert_allclose(scale * updates["lora_b"], expected, rtol=2e-6)
    np.testing.assert_allclose(updates["scale_ch"], expected, rtol=2e-6)


def test_freeze_groups_schedule_free_and_adapter_validation():
    plan = _quant_plan()
    # Freeze the Schedule-Free participating groups while scale group stays active.
    bundle = axft.compile_optimizer(
        plan,
        method=axft.ScheduleFreeConfig(),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        group_rules=(
            axft.GroupRule(label="backbone_latent_decay", freeze_after_steps=1),
            axft.GroupRule(label="head_decay", freeze_after_steps=1),
        ),
    )
    st = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)
    u1, st1 = bundle.update(grads, st, plan.trainable)
    p1 = bundle.apply_updates(plan.trainable, u1, stochastic=False)
    u2, st2 = bundle.update(grads, st1, p1)
    assert jnp.all(u2["latent_w"] == 0.0)
    assert jnp.all(u2["head_w"] == 0.0)
    assert bool(jnp.any(u2["scale_ch"] != 0.0))
    sf1 = _find_state(st1, ScheduleFreeState)
    sf2 = _find_state(st2, ScheduleFreeState)
    # All participating SF groups are frozen after step 1 -> SF step_count & z stay frozen!
    assert int(sf2.step_count) == int(sf1.step_count)
    assert jnp.array_equal(sf2.z["latent_w"], sf1.z["latent_w"])

    # Compile-time adapter validation: reject paired factor in adamw group & mismatched LoRA-Pro freeze.
    a_plan = _quant_plan(include_adapter_pair=True)
    with pytest.raises(ValueError, match="cannot use optimizer='adamw'"):
        axft.compile_optimizer(
            a_plan,
            method=axft.LoRAProConfig(
                pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)
            ),
            group_rules=(axft.GroupRule(label="adapters_decay", optimizer="adamw"),),
        )

    fa_plan = TinyPlan(
        trainable={**a_plan.trainable, "lora_a": None},
        frozen={**a_plan.frozen, "lora_a": jnp.eye(4, 8, dtype=jnp.float32)},
        labels={**a_plan.labels, "lora_a": None},
        group_specs=a_plan.group_specs,
        identities=a_plan.identities,
        param_info=a_plan.param_info,
    )
    with pytest.raises(ValueError, match="cannot use optimizer='adamw'"):
        axft.compile_optimizer(
            fa_plan,
            method=axft.LoRAFAConfig(
                pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)
            ),
            group_rules=(axft.GroupRule(label="adapters_decay", optimizer="adamw"),),
        )

    # Freezing scales leaves the paired LoRA-Pro update active.
    pro_bundle = axft.compile_optimizer(
        a_plan,
        method=axft.LoRAProConfig(pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=1),),
    )
    pro_state = pro_bundle.init(a_plan.trainable)
    pro_grads = ones_like_trainable(a_plan.trainable)
    pro_u1, pro_st1 = pro_bundle.update(pro_grads, pro_state, a_plan.trainable)
    pro_p1 = pro_bundle.apply_updates(a_plan.trainable, pro_u1, stochastic=False)
    pro_u2, pro_st2 = pro_bundle.update(pro_grads, pro_st1, pro_p1)
    assert jnp.all(pro_u2["scale_ch"] == 0.0)
    assert bool(jnp.any(pro_u2["lora_b"] != 0.0))
    assert int(_find_state(pro_st2, AdapterState).count) == 2

    # Freeze all native groups first. AdamW continues with independent clocks.
    frozen_pro = axft.compile_optimizer(
        a_plan,
        method=axft.LoRAProConfig(pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        group_rules=(
            axft.GroupRule(freeze_after_steps=1),
            axft.GroupRule(tag="quant.scale", freeze_after_steps=2, priority=1),
        ),
    )
    update = jax.jit(frozen_pro.update)
    _, s1 = update(pro_grads, frozen_pro.init(a_plan.trainable), a_plan.trainable)
    u2, s2 = update(pro_grads, s1, a_plan.trainable)
    assert jnp.all(u2["lora_b"] == 0.0)
    assert jnp.any(u2["scale_ch"] != 0.0)
    u3, s3 = update(pro_grads, s2, a_plan.trainable)
    assert all(jnp.all(u == 0.0) for u in jax.tree.leaves(u3))
    for state in (s1, s2, s3):
        assert int(_find_state(state, AdapterState).count) == 1

    split_plan = TinyPlan(
        trainable={
            "lora_a": jnp.eye(4, 8, dtype=jnp.float32),
            "lora_b": jnp.ones((8, 4), dtype=jnp.float32) * 0.1,
        },
        labels={"lora_a": "grp_a", "lora_b": "grp_b"},
        group_specs={
            "grp_a": TinyGroup("grp_a", "adapter", 0, 1.0, True, ()),
            "grp_b": TinyGroup("grp_b", "adapter", 0, 1.0, True, ()),
        },
    )
    with pytest.raises(ValueError, match="freeze_after_steps"):
        axft.compile_optimizer(
            split_plan,
            method=axft.LoRAProConfig(
                pairs=(axft.AdapterPair("lora_a", "lora_b", 1.0),)
            ),
            group_rules=(axft.GroupRule(label="grp_a", freeze_after_steps=1),),
        )


def test_flora_excludes_quant_scales_and_forwards_schedule_free_plus_extra_args():
    plan = TinyPlan(
        trainable={
            "w": jnp.ones((8, 8), dtype=jnp.float32),
            "scale_2d": jnp.ones((8, 8), dtype=jnp.bfloat16),
            "frozen_leaf": None,
        },
        labels={
            "w": "backbone_decay",
            "scale_2d": "quant_scale",
            "frozen_leaf": None,
        },
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "quant_scale": TinyGroup(
                "quant_scale", "quant.scale", 0, 1.0, True, ("quant.scale",)
            ),
        },
    )
    acc = axft.AccumulationConfig(steps=2, flora_rank=2, flora_min_dim=4, flora_seed=7)
    bundle = axft.compile_optimizer(
        plan,
        method=axft.ScheduleFreeConfig(schedule_free_plus=True),
        accumulation=acc,
        precision=axft.PrecisionConfig(master_params="never"),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
    )
    assert bundle.flora_exclude_mask == {
        "w": False,
        "scale_2d": True,
        "frozen_leaf": None,
    }
    state = bundle.init(plan.trainable)
    # w is sketched to (8, 2), scale_2d stays dense FP32 (8, 8), frozen_leaf stays None.
    assert state.acc_grads.data["w"].shape == (8, 2)
    assert state.acc_grads.data["scale_2d"].shape == (8, 8)
    assert state.acc_grads.data["scale_2d"].dtype == jnp.float32
    assert state.acc_grads.data["frozen_leaf"] is None

    grads = {
        "w": jnp.full((8, 8), 0.1, dtype=jnp.float32),
        "scale_2d": jnp.full((8, 8), 0.25, dtype=jnp.bfloat16),
        "frozen_leaf": None,
    }
    # ScheduleFree+ requires loss=... forwarded via **extra_args through flora_multisteps.
    u1, state = bundle.update(grads, state, plan.trainable, loss=jnp.asarray(1.5))
    assert jnp.all(u1["w"] == 0.0)
    u2, state = bundle.update(grads, state, plan.trainable, loss=jnp.asarray(1.2))
    assert bool(jnp.any(u2["w"] != 0.0))
    assert bool(jnp.any(u2["scale_2d"] != 0.0))
    assert u2["frozen_leaf"] is None


def test_qat_cautious_adamw_preserves_factorized_state_excludes_scales_and_matches_multi_transform():
    plan = _quant_plan()
    g1 = jax.tree.map(
        lambda x: None if x is None else jnp.full_like(x, 10.0),
        plan.trainable,
        is_leaf=lambda x: x is None,
    )
    g2 = {
        key: (
            None
            if leaf is None
            # Opposite sign to momentum: scales/zp must stay uncautious (not dropped to 0!).
            else (
                jnp.full_like(leaf, -1.0)
                if key in ("scale_blk", "scale_ch", "zero_pt")
                else jnp.where(
                    (jnp.arange(leaf.size).reshape(leaf.shape) % 2) == 0, -1.0, 1.0
                ).astype(leaf.dtype)
            )
        )
        for key, leaf in plan.trainable.items()
    }
    grads_seq = [g1, g2]

    # Factorized C-AdamW (FP32 moments, no freeze_after_steps).
    fact_bundle = axft.compile_optimizer(
        plan,
        recipe=axft.qat_adamw(total_steps=10, caution=True),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
    )
    fact_state = fact_bundle.init(plan.trainable)
    assert _find_state(fact_state, _FactorizedAdamWState) is not None

    # Multi-transform C-AdamW (freeze_after_steps=100 forces multi_transform without freezing steps 0-1).
    mt_bundle = axft.compile_optimizer(
        plan,
        recipe=axft.qat_adamw(
            total_steps=100, caution=True, freeze_scales_after_steps=100
        ),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=100),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
    )
    mt_state = mt_bundle.init(plan.trainable)
    assert _find_state(mt_state, optax.MultiTransformState) is not None

    # Uncautious baseline to confirm scales match uncautious updates while weights differ.
    base_bundle = axft.compile_optimizer(
        plan,
        recipe=axft.qat_adamw(total_steps=10, caution=False),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None),
    )
    base_state = base_bundle.init(plan.trainable)

    p_fact = p_mt = p_base = plan.trainable
    for g in grads_seq:
        u_fact, fact_state = fact_bundle.update(g, fact_state, p_fact)
        u_mt, mt_state = mt_bundle.update(g, mt_state, p_mt)
        u_base, base_state = base_bundle.update(g, base_state, p_base)
        assert u_fact["frozen_slot"] is None and u_mt["frozen_slot"] is None
        for key in ("latent_w", "head_w", "scale_blk", "scale_ch", "zero_pt"):
            np.testing.assert_allclose(u_fact[key], u_mt[key], atol=1e-7)
        # Quantizer parameters stay uncautious (identical to uncautious AdamW).
        for q_key in ("scale_blk", "scale_ch", "zero_pt"):
            np.testing.assert_allclose(u_fact[q_key], u_base[q_key], atol=1e-7)
        p_fact = fact_bundle.apply_updates(p_fact, u_fact)
        p_mt = mt_bundle.apply_updates(p_mt, u_mt)
        p_base = base_bundle.apply_updates(p_base, u_base)

    # Step 2 had opposing gradient signs on latent_w and head_w, so cautious updates differ from uncautious.
    assert not jnp.allclose(u_fact["latent_w"], u_base["latent_w"])
    assert not jnp.allclose(u_fact["head_w"], u_base["head_w"])
    assert bool(jnp.all(u_fact["scale_blk"] != 0.0))
    assert bool(jnp.all(u_fact["scale_ch"] != 0.0))
    assert bool(jnp.all(u_fact["zero_pt"] != 0.0))

    # adamw_from_plan forwards caution=True cleanly.
    plan_bundle = axft.adamw_from_plan(plan, total_steps=10, caution=True)
    assert plan_bundle.optimizer_config.caution is True


def test_cautious_optimizer_config_and_compile_optimizer_reject_unsupported_combinations():
    plan = _quant_plan()
    with pytest.raises(TypeError, match="caution must be a bool"):
        axft.OptimizerConfig(caution=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_magma"):
        axft.OptimizerConfig(caution=True, use_magma=True)
    with pytest.raises(ValueError, match="SOAPConfig"):
        axft.OptimizerConfig(name="soap", caution=True)
    with pytest.raises(ValueError, match="name='adamw'"):
        axft.compile_optimizer(
            plan,
            recipe=axft.qat_adamw(total_steps=10, caution=True),
            method=axft.MuonConfig(),
        )
    with pytest.raises(ValueError, match="SOAPConfig"):
        axft.compile_optimizer(
            plan,
            recipe=axft.qat_adamw(total_steps=10, caution=True),
            method=axft.SOAPConfig(),
        )
    # Caution is supported with StateQuantizationConfig (keeps optimizer name='adamw').
    cautious_quant = axft.compile_optimizer(
        plan,
        recipe=axft.qat_adamw(total_steps=10, caution=True),
        state_quantization=axft.StateQuantizationConfig(enabled=True),
    )
    assert cautious_quant.optimizer_config.name == "adamw"
    assert cautious_quant.optimizer_config.caution is True
    with pytest.raises(ValueError, match="complex moment_dtype"):
        axft.compile_optimizer(
            plan,
            recipe=axft.qat_adamw(total_steps=10, caution=True),
            precision=axft.PrecisionConfig(moment_dtype=jnp.complex64),
        )
    complex_plan = TinyPlan(
        trainable={"w": jnp.ones((2, 2), dtype=jnp.complex64)},
        labels={"w": "backbone"},
        group_specs={"backbone": TinyGroup("backbone", "backbone", 0, 1.0, True, ())},
    )
    with pytest.raises(ValueError, match="complex fine-tuning leaves"):
        axft.compile_optimizer(
            complex_plan,
            optimizer=axft.OptimizerConfig(caution=True),
        )
