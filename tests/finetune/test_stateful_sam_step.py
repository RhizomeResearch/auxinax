"""Stateful SAM/ASAM step tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft

from .helpers import assert_rng_equal, tiny_plan


def _bundle(plan, *, accumulation_steps: int = 1):
    return axft.adamw_from_plan(
        plan,
        total_steps=10,
        base_lr=1e-3,
        weight_decay=0.0,
        b1=0.0,
        b2=0.0,
        schedule="constant",
        clip_global_norm=None,
        accumulation_steps=accumulation_steps,
    )


def _loss_with_state(model, model_state, key):
    sample = jax.random.normal(key, ())
    loss = jnp.sum(model["head"]["w"] ** 2)
    return (loss, {"sample": sample}), {"updates": model_state["updates"] + 1}


def _loss_with_aggregate_state(model, model_state, key):
    sample = jax.random.normal(key, ())
    del model_state
    loss = jnp.sum(model["head"]["w"] ** 2)
    return (loss, {"sample": sample}), {"updates": jnp.asarray(1, dtype=jnp.int32)}


def _aggregate_updates(old_state, proposed_state):
    return {"updates": old_state["updates"] + proposed_state["updates"]}


def _assert_tree_allclose(left, right):
    for lhs, rhs in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        if hasattr(lhs, "dtype"):
            np.testing.assert_allclose(lhs, rhs)


def test_stateful_sam_replays_same_key_and_commits_first_pass_state_only():
    plan = tiny_plan()
    bundle = _bundle(plan)
    opt_state = bundle.init(plan.trainable)
    model_state = {"updates": jnp.asarray(0, dtype=jnp.int32)}
    rng = axft.init_rng_streams(42)
    step = axft.make_stateful_sam_step(
        plan=plan,
        base_optimizer=bundle,
        loss_fn=_loss_with_state,
        has_aux=True,
    )

    params, opt_state, model_state, rng_after, info = step(
        plan.trainable,
        opt_state,
        model_state,
        rng,
    )

    assert bool(info.all_finite)
    assert int(info.failed_pass) == 0
    assert model_state["updates"] == 1
    assert info.proposed_model_state["updates"] == 1
    assert info.perturbed_model_state["updates"] == 1
    np.testing.assert_allclose(info.aux["sample"], info.perturbed_aux["sample"])
    assert not jnp.array_equal(rng_after.sam, rng.sam)
    np.testing.assert_allclose(rng_after.forward, rng.forward)
    assert not jnp.allclose(params["head"]["w"], plan.trainable["head"]["w"])
    assert opt_state is not None


def test_stateful_sam_skips_transaction_when_second_pass_is_nonfinite():
    plan = tiny_plan()
    bundle = _bundle(plan)
    opt_state = bundle.init(plan.trainable)
    old_opt_state = opt_state
    model_state = {"updates": jnp.asarray(0, dtype=jnp.int32)}
    rng = axft.init_rng_streams(42)
    base_head_sum = jnp.sum(plan.trainable["head"]["w"])

    def loss_fn(model, model_state, key):
        del key
        loss = jnp.sum(model["head"]["w"] ** 2)
        perturbed = jnp.abs(jnp.sum(model["head"]["w"]) - base_head_sum) > 1e-6
        loss = jnp.where(perturbed, jnp.asarray(jnp.inf), loss)
        return loss, {"updates": model_state["updates"] + 1}

    step = axft.make_stateful_sam_step(
        plan=plan,
        base_optimizer=bundle,
        loss_fn=loss_fn,
    )
    params, opt_state, model_state, rng_after, info = step(
        plan.trainable,
        opt_state,
        model_state,
        rng,
    )

    assert not bool(info.all_finite)
    assert int(info.failed_pass) == 2
    assert model_state["updates"] == 0
    _assert_tree_allclose(params, plan.trainable)
    _assert_tree_allclose(opt_state, old_opt_state)
    assert_rng_equal(rng_after, rng)


def test_stateful_sam_reuses_equinox_state_across_both_passes():
    eqx = pytest.importorskip("equinox")
    batch_norm, initial_state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(
        1, axis_name="batch", mode="batch"
    )
    plan = tiny_plan()
    bundle = _bundle(plan)

    def loss(model, model_state, key):
        del key
        values, next_state = jax.vmap(
            lambda value: batch_norm(value, model_state),
            axis_name="batch",
            out_axes=(0, None),
        )(jnp.asarray([[1.0], [3.0]]))
        return jnp.sum(model["head"]["w"]) * jnp.mean(values**2), next_state

    step = axft.make_stateful_sam_step(plan=plan, base_optimizer=bundle, loss_fn=loss)
    params, opt_state, next_state, rng, info = step(
        plan.trainable,
        bundle.init(plan.trainable),
        initial_state,
        axft.init_rng_streams(42),
    )
    assert bool(info.all_finite)
    assert len(jax.tree.leaves(initial_state)) == 3
    assert len(jax.tree.leaves(next_state)) == 3
    _, _, _, _, next_info = step(params, opt_state, next_state, rng)
    assert bool(next_info.all_finite)


def test_stateful_sam_aggregate_policy_commits_first_pass_via_hook():
    plan = tiny_plan()
    bundle = _bundle(plan)
    opt_state = bundle.init(plan.trainable)
    model_state = {"updates": jnp.asarray(5, dtype=jnp.int32)}
    rng = axft.init_rng_streams(42)
    step = axft.make_stateful_sam_step(
        plan=plan,
        base_optimizer=bundle,
        loss_fn=_loss_with_aggregate_state,
        has_aux=True,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=_aggregate_updates,
    )

    _, _, model_state, _, info = step(
        plan.trainable,
        opt_state,
        model_state,
        rng,
    )

    assert bool(info.all_finite)
    assert model_state["updates"] == 6
    assert info.proposed_model_state["updates"] == 1
    assert info.perturbed_model_state["updates"] == 1


def test_stateful_sam_rejects_accumulation_and_aggregate_state_policy():
    plan = tiny_plan()

    with pytest.raises(ValueError, match="accumulation_steps=1"):
        axft.make_stateful_sam_step(
            plan=plan,
            base_optimizer=_bundle(plan, accumulation_steps=2),
            loss_fn=_loss_with_state,
        )
    with pytest.raises(NotImplementedError, match="aggregation hook"):
        axft.make_stateful_sam_step(
            plan=plan,
            base_optimizer=_bundle(plan),
            loss_fn=_loss_with_state,
            state_policy="optimizer_step_aggregate",
        )


def test_sam_quantization_key_replay_freeze_model_state_and_pass1_finiteness():
    plan = tiny_plan()
    bundle = _bundle(plan)

    def loss_fn(
        model,
        model_state,
        sam_key,
        *,
        quantization_key,
        extra_scale,
        bad_pass1=False,
        bad_pass2=False,
    ):
        q_draw = jax.random.normal(quantization_key, ())
        s_draw = jax.random.normal(sam_key, ())
        loss = (
            jnp.sum(model["head"]["w"] ** 2) * extra_scale + 0.0 * q_draw + 0.0 * s_draw
        )
        is_perturbed = jnp.any(
            jnp.abs(model["head"]["w"] - plan.trainable["head"]["w"]) > 1e-7
        )
        proposed_val = jnp.where(
            is_perturbed,
            jnp.where(bad_pass2, jnp.asarray(jnp.nan), model_state["v"] + 10.0),
            jnp.where(bad_pass1, jnp.asarray(jnp.nan), model_state["v"] + 1.0),
        )
        return (loss, {"q_draw": q_draw, "s_draw": s_draw}), {"v": proposed_val}

    # 1. make_finetune_sam_step: identical quantization_key replay across Pass 1 & Pass 2,
    # **kwargs forwarding preserved with manage_model_state=False, freeze_model_state_after_steps works.
    step = axft.make_finetune_sam_step(
        plan=plan,
        base_optimizer=bundle,
        loss_fn=loss_fn,
        has_aux=True,
        state_policy="microbatch_sequential",
        pass_quantization_key=True,
        freeze_model_state_after_steps=1,
    )
    ss = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"v": jnp.asarray(0.0)}, rng_seed=7
    )
    expected_qstream, expected_qkey = jax.random.split(ss.rng.quantization)
    p1, ss1, info1 = step(plan.trainable, ss, plan.frozen, extra_scale=jnp.asarray(1.0))
    assert bool(info1.all_finite)
    np.testing.assert_array_equal(info1.quantization_key, expected_qkey)
    np.testing.assert_array_equal(ss1.rng.quantization, expected_qstream)
    # Pass 1 and Pass 2 saw the exact same quantization_key draw!
    np.testing.assert_allclose(info1.aux["q_draw"], info1.perturbed_aux["q_draw"])
    assert float(ss1.model_state["v"]) == 1.0

    # Step 2: model_state frozen (successful_update == 1 == freeze_model_state_after_steps).
    _, ss2, info2 = step(p1, ss1, plan.frozen, extra_scale=jnp.asarray(1.0))
    assert bool(info2.all_finite)
    assert float(ss2.model_state["v"]) == 1.0

    # 2. Pass-2 NaN perturbed_model_state is ignored; Pass-1 NaN proposed_model_state withholds model_state!
    step_unfrozen = axft.make_finetune_sam_step(
        plan=plan,
        base_optimizer=bundle,
        loss_fn=loss_fn,
        has_aux=True,
        state_policy="microbatch_sequential",
        pass_quantization_key=True,
    )
    ss_p2 = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"v": jnp.asarray(0.0)}, rng_seed=7
    )
    _, ss_p2_after, info_p2 = step_unfrozen(
        plan.trainable, ss_p2, plan.frozen, extra_scale=jnp.asarray(1.0), bad_pass2=True
    )
    assert bool(info_p2.all_finite)
    assert float(ss_p2_after.model_state["v"]) == 1.0

    ss_p1 = axft.init_finetune_step_state(
        bundle, plan.trainable, model_state={"v": jnp.asarray(0.0)}, rng_seed=7
    )
    _, ss_p1_after, info_p1 = step_unfrozen(
        plan.trainable, ss_p1, plan.frozen, extra_scale=jnp.asarray(1.0), bad_pass1=True
    )
    assert not bool(info_p1.all_finite)
    assert float(ss_p1_after.model_state["v"]) == 0.0

    # Duplicate quantization_key kwarg raises TypeError.
    with pytest.raises(TypeError, match="quantization_key"):
        step_unfrozen(
            plan.trainable,
            ss_p1,
            plan.frozen,
            extra_scale=jnp.asarray(1.0),
            quantization_key=expected_qkey,
        )


@pytest.mark.parametrize("cfg_cls", [axft.SAMConfig, axft.ASAMConfig])
def test_sam_excludes_quant_params_by_default_and_honors_perturb_quant_params(cfg_cls):
    from .helpers import TinyGroup, TinyPlan

    q_plan = TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=jnp.float32),
            "scale": jnp.ones((4, 1), dtype=jnp.float32),
            "zp": jnp.ones((4, 1), dtype=jnp.float32),
        },
        labels={"w": "latent_w", "scale": "quant_scale", "zp": "quant_zp"},
        group_specs={
            "latent_w": TinyGroup(
                "latent_w", "backbone", 0, 1.0, True, ("quant.latent",)
            ),
            "quant_scale": TinyGroup(
                "quant_scale", "backbone", 0, 1.0, False, ("quant.scale",)
            ),
            "quant_zp": TinyGroup("quant_zp", "quant.zero_point", 0, 1.0, False, ()),
        },
    )
    cfg_default = cfg_cls(rho=0.2)
    cfg_enabled = cfg_cls(rho=0.2, perturb_quant_params=True)
    assert cfg_default.perturb_quant_params is False

    rep_default = axft.sam_cost_report(q_plan, cfg_default)
    rep_enabled = axft.sam_cost_report(q_plan, cfg_enabled)
    assert rep_default["perturbation_bytes"] == 16 * 4  # only w (4x4 fp32)
    assert rep_enabled["perturbation_bytes"] == (16 + 4 + 4) * 4  # w + scale + zp

    # Verify Pass 2 actually leaves scale/zp unperturbed when perturb_quant_params=False
    # and perturbs them when True!
    for cfg, expect_scale_perturbed in ((cfg_default, False), (cfg_enabled, True)):

        def loss_fn(model, model_state, key):
            del key
            loss = (
                jnp.sum(model["w"] ** 2)
                + jnp.sum(model["scale"] ** 2)
                + jnp.sum(model["zp"] ** 2)
            )
            return (loss, {"scale": model["scale"], "zp": model["zp"]}), model_state

        bundle = _bundle(q_plan)
        step = axft.make_stateful_sam_step(
            plan=q_plan,
            base_optimizer=bundle,
            config=cfg,
            loss_fn=loss_fn,
            has_aux=True,
        )
        *_, info = step(
            q_plan.trainable,
            bundle.init(q_plan.trainable),
            None,
            axft.init_rng_streams(0),
        )
        scale_delta = float(
            jnp.max(jnp.abs(info.perturbed_aux["scale"] - info.aux["scale"]))
        )
        zp_delta = float(jnp.max(jnp.abs(info.perturbed_aux["zp"] - info.aux["zp"])))
        if expect_scale_perturbed:
            assert scale_delta > 0.0
            assert zp_delta > 0.0
        else:
            assert scale_delta == 0.0
            assert zp_delta == 0.0


def test_finetune_sam_step_dynamic_frozen_projection_no_const_capture_and_bf16_masters():
    from .helpers import TinyGroup, TinyPlan

    sentinel = jnp.full((4, 4), 54321.25, dtype=jnp.float32)
    plan = TinyPlan(
        trainable={
            "w": jnp.full((4, 4), 0.9, dtype=jnp.bfloat16),
            "frozen_scale": {"bound": None, "sentinel": None},
        },
        frozen={
            "w": None,
            "frozen_scale": {
                "bound": jnp.asarray(0.25, dtype=jnp.float32),
                "sentinel": sentinel,
            },
        },
        labels={"w": "latent", "frozen_scale": {"bound": None, "sentinel": None}},
        group_specs={
            "latent": TinyGroup("latent", "backbone", 0, 1.0, False, ("quant.latent",))
        },
    )
    traces = {"count": 0}
    seen_dtypes = []

    def dynamic_project(params, frozen):
        traces["count"] += 1
        seen_dtypes.append(params["w"].dtype)
        bound = frozen["frozen_scale"]["bound"]
        return {
            "w": jnp.clip(params["w"], -bound, bound).astype(params["w"].dtype),
            "frozen_scale": params["frozen_scale"],
        }

    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=0.1, b1=0.0, b2=0.0, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        ema=axft.EMAConfig(enabled=True, decay=0.5),
        precision=axft.bf16_mixed_precision(),
        project_params_fn=dynamic_project,
        project_params_takes_frozen=True,
    )

    def loss_fn(model, model_state, key, scale_factor=1.0):
        del key
        return -scale_factor * jnp.sum(model["w"].astype(jnp.float32)), model_state

    raw_step = axft.make_finetune_sam_step(
        plan=plan, base_optimizer=bundle, loss_fn=loss_fn
    )
    step = jax.jit(raw_step, donate_argnums=(0, 1))
    ss = axft.init_finetune_step_state(bundle, plan.trainable)

    jaxpr = jax.make_jaxpr(raw_step)(plan.trainable, ss, plan.frozen)
    assert not any(
        getattr(c, "shape", None) == sentinel.shape and bool(jnp.allclose(c, sentinel))
        for c in jaxpr.consts
    )
    assert seen_dtypes and all(dt == jnp.float32 for dt in seen_dtypes)

    p1, ss, info1 = step(plan.trainable, ss, plan.frozen)
    assert bool(info1.all_finite)
    assert all(dt == jnp.float32 for dt in seen_dtypes)
    traces_after_first = traces["count"]
    assert traces_after_first >= 1
    assert float(jnp.max(jnp.abs(ss.master_params["w"]))) <= 0.25 + 1e-6
    assert p1["w"].dtype == jnp.bfloat16

    tighter_frozen = {
        "w": None,
        "frozen_scale": {
            "bound": jnp.asarray(0.125, dtype=jnp.float32),
            "sentinel": sentinel,
        },
    }
    p2, ss, info2 = step(p1, ss, tighter_frozen)
    assert bool(info2.all_finite)
    assert traces["count"] == traces_after_first
    assert float(jnp.max(jnp.abs(ss.master_params["w"]))) <= 0.125 + 1e-6
    assert float(jnp.max(jnp.abs(p2["w"].astype(jnp.float32)))) <= 0.125 + 1e-3
    ema_view = bundle.eval_params(
        p2, ss.optimizer_state, view="ema", frozen=tighter_frozen
    )
    assert float(jnp.max(jnp.abs(ema_view["w"]))) <= 0.125 + 1e-3

    # Non-finite gradient rollback under donate_argnums=(0, 1) preserves params and masters.
    p2_snap = p2["w"].copy()
    m2_snap = ss.master_params["w"].copy()
    p3, ss, info3 = step(p2, ss, tighter_frozen, jnp.asarray(jnp.nan))
    assert not bool(info3.all_finite)
    assert not bool(info3.update_applied)
    assert jnp.array_equal(p3["w"], p2_snap)
    assert jnp.array_equal(ss.master_params["w"], m2_snap)
