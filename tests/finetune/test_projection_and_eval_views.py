"""Tests for OptimizerBundle.apply_updates, project_params_fn, LossBundle Flora, and eval views."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax.finetune as axft

from .helpers import TinyGroup, TinyPlan, assert_tree_allclose


class _FrozenBlob:
    """Sentinel frozen object used to verify OptimizerBundle retains no reference to plan.frozen."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload


def _proj_plan(
    *,
    dtype: Any = jnp.float32,
    init_val: float = 0.5,
    frozen_sentinel: Any = None,
) -> TinyPlan:
    trainable = {
        "w": jnp.full((4, 4), init_val, dtype=dtype),
        "scale": jnp.full((4, 1), init_val, dtype=dtype),
        "frozen_slot": None,
    }
    labels = {"w": "backbone_no_decay", "scale": "quant_scale", "frozen_slot": None}
    groups = {
        "backbone_no_decay": TinyGroup(
            "backbone_no_decay",
            role="backbone",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=False,
            tags=("quant.latent",),
        ),
        "quant_scale": TinyGroup(
            "quant_scale",
            role="backbone",
            depth=0,
            lr_multiplier=1.0,
            weight_decay=False,
            tags=("quant.scale",),
        ),
    }
    frozen = {"w": None, "scale": None, "frozen_slot": frozen_sentinel}
    return TinyPlan(
        trainable=trainable, labels=labels, group_specs=groups, frozen=frozen
    )


def _clip_projection(bound: float = 0.25):
    def project(params):
        return jax.tree.map(
            lambda x: None if x is None else jnp.clip(x, -bound, bound),
            params,
            is_leaf=lambda x: x is None,
        )

    return project


def test_bundle_apply_updates_custom_loop_stochastic_default_and_validation():
    plan = _proj_plan(dtype=jnp.bfloat16, init_val=0.5)
    project = _clip_projection(0.25)

    # Default stochastic=None honors precision_config.parameter_rounding == "stochastic".
    bundle_sr = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.bf16_master_free_precision(),
        project_params_fn=project,
    )
    assert bundle_sr.manifest()["has_project_params_fn"] is True
    updates = {
        "w": jnp.full((4, 4), 1e-4, dtype=jnp.float32),
        "scale": jnp.zeros((4, 1), dtype=jnp.float32),
        "frozen_slot": None,
    }
    with pytest.raises(ValueError, match="PRNG .*key"):
        bundle_sr.apply_updates(plan.trainable, updates)
    projected_sr = bundle_sr.apply_updates(
        plan.trainable, updates, key=jax.random.PRNGKey(0)
    )
    assert projected_sr["w"].dtype == jnp.bfloat16
    assert float(jnp.max(jnp.abs(projected_sr["w"]))) <= 0.25
    assert float(jnp.max(jnp.abs(projected_sr["scale"]))) <= 0.25

    # Explicit stochastic=False overrides precision_config without requiring a key.
    projected_det = bundle_sr.apply_updates(plan.trainable, updates, stochastic=False)
    assert float(jnp.max(jnp.abs(projected_det["w"]))) <= 0.25

    # eval_params(..., view="optimizer") returns params verbatim without projecting.
    raw = bundle_sr.eval_params(
        plan.trainable, bundle_sr.init(plan.trainable), view="optimizer"
    )
    assert jnp.array_equal(raw["w"], plan.trainable["w"])

    # Mismatched structure / shape / dtype raises ValueError at trace time.
    bad_fns = [
        lambda p: {"w": p["w"]},
        lambda p: {**p, "w": p["w"].reshape(-1)},
        lambda p: {**p, "w": p["w"].astype(jnp.float32)},
    ]
    for bad_fn in bad_fns:
        bad_bundle = axft.compile_optimizer(
            plan,
            schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
            project_params_fn=bad_fn,
        )
        with pytest.raises(ValueError):
            jax.jit(
                lambda p, u, _b=bad_bundle: _b.apply_updates(p, u, stochastic=False)
            )(plan.trainable, updates)


def _run_builder_step(builder_name: str, *, overflow: bool, nonfinite: str = "skip"):
    init_val = 2e38 if overflow else 0.5
    plan = _proj_plan(init_val=init_val)
    bound = 0.25
    lr = 2e38 if overflow else 0.1
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=lr, b1=0.0, b2=0.0, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None, nonfinite=nonfinite),
        precision=axft.PrecisionConfig(master_params="never"),
        project_params_fn=_clip_projection(bound),
    )

    # Subtract init_val so loss (0.0) and grads (-1.0) stay strictly finite even when
    # init_val=2e38; only params + updates overflows to +inf right before jnp.clip!
    offset = jnp.asarray(init_val, dtype=jnp.float32)

    def plain_loss(model):
        return -jnp.sum(model["w"] - offset) - jnp.sum(model["scale"] - offset)

    def stateful_loss(model, model_state, key):
        del key
        return plain_loss(model), model_state

    def bundle_loss(model):
        return axft.LossBundle(
            loss_sum=plain_loss(model),
            normalizer=jnp.asarray(1.0),
            metrics_sums={},
            metric_normalizers={},
            new_model_state=None,
        )

    state = bundle.init(plan.trainable)
    params = plan.trainable
    rng = axft.init_rng_streams(0)
    model_state = {"step": jnp.asarray(0, dtype=jnp.int32)}

    if builder_name == "make_update_step":
        step = axft.make_update_step(plain_loss, bundle)
        new_p, new_s, _ = step(params, state)
        return new_p, new_s, None
    if builder_name == "make_plan_update_step":
        step = axft.make_plan_update_step(plan, plain_loss, bundle)
        new_p, new_s, _ = step(params, state)
        return new_p, new_s, None
    if builder_name == "make_master_update_step":
        step = axft.make_master_update_step(plain_loss, bundle)
        new_p, _, new_s, _ = step(params, None, state)
        return new_p, new_s, None
    if builder_name == "make_plan_master_update_step":
        step = axft.make_plan_master_update_step(plan, plain_loss, bundle)
        new_p, _, new_s, _ = step(params, None, state)
        return new_p, new_s, None
    if builder_name == "make_loss_bundle_update_step":
        step = axft.make_loss_bundle_update_step(bundle_loss, bundle)
        new_p, new_s, _ = step(params, state)
        return new_p, new_s, None
    if builder_name == "make_plan_loss_bundle_update_step":
        step = axft.make_plan_loss_bundle_update_step(plan, bundle_loss, bundle)
        new_p, new_s, _ = step(params, state)
        return new_p, new_s, None
    if builder_name == "make_sam_step":
        step = axft.make_sam_step(plan=plan, base_optimizer=bundle, loss_fn=plain_loss)
        new_p, new_s, _ = step(params, state)
        return new_p, new_s, None
    if builder_name == "make_loss_scaled_master_update_step":
        step = axft.make_loss_scaled_master_update_step(plain_loss, bundle)
        new_p, _, new_s, _, _, finite = step(params, None, state, None)
        return new_p, new_s, bool(finite)
    if builder_name == "make_plan_loss_scaled_master_update_step":
        step = axft.make_plan_loss_scaled_master_update_step(plan, plain_loss, bundle)
        new_p, _, new_s, _, _, finite = step(params, None, state, None)
        return new_p, new_s, bool(finite)
    if builder_name == "make_stateful_loss_scaled_master_update_step":
        step = axft.make_stateful_loss_scaled_master_update_step(
            plan, stateful_loss, bundle
        )
        new_p, _, new_s, _, _, _, info = step(
            params, None, state, model_state, None, rng
        )
        return new_p, new_s, bool(info.all_finite)
    if builder_name == "make_finetune_update_step":
        step_state = axft.init_finetune_step_state(
            bundle, params, model_state=model_state
        )
        step = axft.make_finetune_update_step(stateful_loss, bundle)
        new_p, new_ss, info = step(params, step_state, plan.frozen)
        return new_p, new_ss.optimizer_state, bool(info.all_finite)
    if builder_name == "make_stateful_sam_step":
        step = axft.make_stateful_sam_step(
            plan=plan, base_optimizer=bundle, loss_fn=stateful_loss
        )
        new_p, new_s, _, _, info = step(params, state, model_state, rng)
        return new_p, new_s, bool(info.all_finite)
    if builder_name == "make_finetune_sam_step":
        step_state = axft.init_finetune_step_state(
            bundle, params, model_state=model_state
        )
        step = axft.make_finetune_sam_step(
            plan=plan, base_optimizer=bundle, loss_fn=stateful_loss
        )
        new_p, new_ss, info = step(params, step_state, plan.frozen)
        return new_p, new_ss.optimizer_state, bool(info.all_finite)
    if builder_name == "make_accumulating_loss_bundle_update_step":
        acc_cfg = axft.AccumulationConfig(steps=2)
        acc_state = axft.init_accumulation_state(params, acc_cfg, bundle=bundle)
        step = axft.make_accumulating_loss_bundle_update_step(
            bundle_loss, bundle, accumulation=acc_cfg
        )
        new_p, new_s, acc_state, _ = step(params, state, acc_state)
        new_p, new_s, _, info = step(new_p, new_s, acc_state)
        return new_p, new_s, bool(info.all_finite) and bool(info.update_applied)
    raise AssertionError(f"Unknown builder: {builder_name}")


_ALL_14_BUILDERS = (
    "make_update_step",
    "make_plan_update_step",
    "make_master_update_step",
    "make_plan_master_update_step",
    "make_loss_bundle_update_step",
    "make_plan_loss_bundle_update_step",
    "make_sam_step",
    "make_loss_scaled_master_update_step",
    "make_plan_loss_scaled_master_update_step",
    "make_stateful_loss_scaled_master_update_step",
    "make_finetune_update_step",
    "make_stateful_sam_step",
    "make_finetune_sam_step",
    "make_accumulating_loss_bundle_update_step",
)

_ALL_7_GUARDED_BUILDERS = (
    "make_loss_scaled_master_update_step",
    "make_plan_loss_scaled_master_update_step",
    "make_stateful_loss_scaled_master_update_step",
    "make_finetune_update_step",
    "make_stateful_sam_step",
    "make_finetune_sam_step",
    "make_accumulating_loss_bundle_update_step",
)


@pytest.mark.parametrize("builder_name", _ALL_14_BUILDERS)
def test_all_14_step_builders_enforce_project_params_fn(builder_name):
    new_p, _, ok = _run_builder_step(builder_name, overflow=False)
    if ok is not None:
        assert ok is True
    assert float(jnp.max(jnp.abs(new_p["w"]))) <= 0.25
    assert float(jnp.max(jnp.abs(new_p["scale"]))) <= 0.25


@pytest.mark.parametrize("builder_name", _ALL_7_GUARDED_BUILDERS)
def test_all_7_guarded_builders_roll_back_pre_projection_inf_overflow(builder_name):
    plan = _proj_plan(init_val=2e38)
    new_p, _, ok = _run_builder_step(builder_name, overflow=True)
    assert ok is False
    # Saturating jnp.clip must NOT mask pre-projection +inf into 0.25; must roll back to 2e38!
    assert_tree_allclose(new_p, plan.trainable)


def test_accumulating_loss_bundle_cand_finite_rollback_under_nonfinite_none_and_attempt_clock():
    init_val = 2e38
    plan = _proj_plan(init_val=init_val)
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=2e38, b1=0.0, b2=0.0, weight_decay=0.0),
        schedule=axft.ScheduleConfig(
            kind="constant", total_steps=4, step_counter="attempt"
        ),
        gradient_policy=axft.GradientPolicy(clip_global_norm=None, nonfinite="none"),
        precision=axft.PrecisionConfig(master_params="never"),
        project_params_fn=_clip_projection(0.25),
    )
    offset = jnp.asarray(init_val, dtype=jnp.float32)

    def bundle_loss(model):
        return axft.LossBundle(
            loss_sum=-jnp.sum(model["w"] - offset) - jnp.sum(model["scale"] - offset),
            normalizer=jnp.asarray(1.0),
            metrics_sums={},
            metric_normalizers={},
            new_model_state=None,
        )

    acc_cfg = axft.AccumulationConfig(steps=2)
    step = axft.make_accumulating_loss_bundle_update_step(
        bundle_loss, bundle, accumulation=acc_cfg
    )
    init_state = bundle.init(plan.trainable)
    acc_state = axft.init_accumulation_state(plan.trainable, acc_cfg, bundle=bundle)
    p1, s1, acc_state, info1 = step(plan.trainable, init_state, acc_state)
    assert bool(info1.all_finite) and not bool(info1.update_applied)
    p2, s2, _, info2 = step(p1, s1, acc_state)
    assert not bool(info2.update_applied)
    assert not bool(info2.all_finite)
    assert_tree_allclose(p2, plan.trainable)
    # Schedule clock must advance by 1 under step_counter="attempt" even though weights rolled back.
    import optax

    from auxinax.finetune.builders import _FactorizedAdamWState

    counts = [
        int(x.count)
        for x in jax.tree.leaves(
            s2,
            is_leaf=lambda x: isinstance(
                x, (optax.ScaleByScheduleState, _FactorizedAdamWState)
            ),
        )
        if isinstance(x, (optax.ScaleByScheduleState, _FactorizedAdamWState))
    ]
    assert counts and all(c == 1 for c in counts)


def test_accumulating_loss_bundle_flora_excludes_quant_scales():
    plan = TinyPlan(
        trainable={
            "w": jnp.ones((8, 8), dtype=jnp.float32),
            "scale_2d": jnp.ones((8, 8), dtype=jnp.bfloat16),
            "frozen_slot": None,
        },
        labels={
            "w": "backbone_no_decay",
            "scale_2d": "quant_scale",
            "frozen_slot": None,
        },
        group_specs={
            "backbone_no_decay": TinyGroup(
                "backbone_no_decay", "backbone", 0, 1.0, False, ()
            ),
            "quant_scale": TinyGroup(
                "quant_scale", "backbone", 0, 1.0, False, ("quant.scale",)
            ),
        },
    )
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=1e-2, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.PrecisionConfig(master_params="never"),
    )
    acc_cfg = axft.AccumulationConfig(steps=2, flora_rank=2, flora_min_dim=4)
    with pytest.raises(ValueError, match="at most one"):
        axft.init_accumulation_state(
            plan.trainable,
            acc_cfg,
            bundle=bundle,
            exclude_mask=bundle.flora_exclude_mask,
        )

    acc_state = axft.init_accumulation_state(plan.trainable, acc_cfg, bundle=bundle)
    # Backbone leaf sketched (rank 2), 2D quant.scale kept dense FP32 (8, 8), None preserved!
    assert acc_state.grad_numerator.data["w"].shape != (8, 8)
    assert acc_state.grad_numerator.data["scale_2d"].shape == (8, 8)
    assert acc_state.grad_numerator.data["scale_2d"].dtype == jnp.float32
    assert acc_state.grad_numerator.data["frozen_slot"] is None

    def loss_fn(model):
        loss = jnp.sum(model["w"] ** 2) + jnp.sum(
            model["scale_2d"].astype(jnp.float32) ** 2
        )
        return axft.LossBundle(
            loss_sum=loss,
            normalizer=jnp.asarray(1.0),
            metrics_sums={},
            metric_normalizers={},
            new_model_state=None,
        )

    step = jax.jit(
        axft.make_accumulating_loss_bundle_update_step(
            loss_fn, bundle, accumulation=acc_cfg
        )
    )
    opt_state = bundle.init(plan.trainable)
    p = plan.trainable
    # Run 2 full windows (4 microsteps) to verify accumulate, reconstruct, and reset keep scale_2d dense.
    for i in range(4):
        p, opt_state, acc_state, info = step(p, opt_state, acc_state)
        assert acc_state.grad_numerator.data["scale_2d"].shape == (8, 8)
        assert acc_state.grad_numerator.data["scale_2d"].dtype == jnp.float32
        assert bool(info.update_applied) == (i % 2 == 1)


def test_project_params_fn_with_ema_swa_schedule_free_bind_eval_and_no_frozen_retention():
    blob = _FrozenBlob(jnp.ones((4, 4)))
    blob_ref = weakref.ref(blob)
    plan = _proj_plan(init_val=0.8, frozen_sentinel=blob)

    # Track calls to verify Schedule-Free + EMA/SWA does NOT double-project inside update.
    calls = {"count": 0}

    def counting_project(params):
        calls["count"] += 1
        return jax.tree.map(
            lambda x: None if x is None else jnp.clip(x, -0.25, 0.25),
            params,
            is_leaf=lambda x: x is None,
        )

    # 1. AdamW + EMA (source_view=None and source_view="optimizer") + SWA.
    for source_view in (None, "optimizer"):
        bundle = axft.compile_optimizer(
            plan,
            optimizer=axft.OptimizerConfig(base_lr=0.1, weight_decay=0.0),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
            ema=axft.EMAConfig(enabled=True, decay=0.5, source_view=source_view),
            swa=axft.SWAConfig(
                enabled=True, start_step=0, frequency=1, source_view=source_view
            ),
            project_params_fn=counting_project,
        )
        state = bundle.init(plan.trainable)
        grads = {
            "w": -jnp.ones((4, 4)),
            "scale": -jnp.ones((4, 1)),
            "frozen_slot": None,
        }
        calls["count"] = 0
        updates, state = bundle.update(grads, state, plan.trainable)
        # EMA + SWA share a single projection inside wrap_with_averaging.
        assert calls["count"] == 1
        params = bundle.apply_updates(plan.trainable, updates, stochastic=False)
        assert float(jnp.max(jnp.abs(params["w"]))) <= 0.25
        # EMA and SWA eval views must be feasible without plan.frozen!
        ckpt = axft.make_state_checkpoint(bundle, state, model_checkpoint_id="m1")
        for view in ("ema", "swa"):
            eval_p = bundle.eval_params(params, state, view=view)
            assert float(jnp.max(jnp.abs(eval_p["w"]))) <= 0.25
            assert float(jnp.max(jnp.abs(eval_p["scale"]))) <= 0.25
            bound = axft.bind_evaluation_view(
                bundle,
                plan,
                params,
                ckpt,
                view=view,
                model_checkpoint_id="m1",
                optimizer_checkpoint_id="opt1",
                applied_updates=1,
            )
            assert float(jnp.max(jnp.abs(bound.trainable["w"]))) <= 0.25

    # 2. Schedule-Free + EMA (source_view="optimizer" AND source_view="schedule_free_eval") -> NO double projection!
    for sf_source in ("optimizer", "schedule_free_eval"):
        sf_bundle = axft.compile_optimizer(
            plan,
            method=axft.ScheduleFreeConfig(),
            optimizer=axft.OptimizerConfig(base_lr=0.1, weight_decay=0.0),
            schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
            ema=axft.EMAConfig(enabled=True, decay=0.5, source_view=sf_source),
            swa=axft.SWAConfig(
                enabled=True, start_step=0, frequency=1, source_view=sf_source
            ),
            project_params_fn=counting_project,
        )
        sf_state = sf_bundle.init(plan.trainable)
        grads = {
            "w": -jnp.ones((4, 4)),
            "scale": -jnp.ones((4, 1)),
            "frozen_slot": None,
        }
        calls["count"] = 0
        sf_updates, sf_state = sf_bundle.update(grads, sf_state, plan.trainable)
        # Schedule-Free calls project_fn once inside schedule_free; averaging does NOT double-project
        # when source_view == "optimizer" (and each enabled schedule_free_eval resolves once).
        expected_calls = 1 if sf_source == "optimizer" else 3
        assert calls["count"] == expected_calls
        # bundle.apply_updates skips projection when "schedule_free" in eval_views.
        calls["count"] = 0
        sf_params = sf_bundle.apply_updates(
            plan.trainable, sf_updates, stochastic=False
        )
        assert calls["count"] == 0
        for view in ("schedule_free", "ema", "swa"):
            eval_p = sf_bundle.eval_params(sf_params, sf_state, view=view)
            assert float(jnp.max(jnp.abs(eval_p["w"]))) <= 0.25 + 1e-6
            assert float(jnp.max(jnp.abs(eval_p["scale"]))) <= 0.25 + 1e-6

    # 3. Verify OptimizerBundle retains zero references to plan.frozen.
    del plan, blob, bundle, sf_bundle
    bundle_only = axft.compile_optimizer(
        _proj_plan(init_val=0.5, frozen_sentinel=_FrozenBlob(jnp.ones((4, 4)))),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        project_params_fn=_clip_projection(0.25),
    )
    gc.collect()
    assert blob_ref() is None
    assert bundle_only.project_params_fn is not None


def test_master_param_projection_runs_in_fp32_before_bf16_cast_and_rolls_back_nonfinite():
    plan = _proj_plan(dtype=jnp.bfloat16, init_val=0.5)
    observed_dtypes: list[Any] = []

    def inspect_and_clip(params):
        observed_dtypes.append(params["w"].dtype)
        return jax.tree.map(
            lambda x: None if x is None else jnp.clip(x, -0.33333334, 0.33333334),
            params,
            is_leaf=lambda x: x is None,
        )

    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=0.1, b1=0.0, b2=0.0, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.bf16_mixed_precision(),
        project_params_fn=inspect_and_clip,
    )

    def loss(model, model_state, key, factor):
        del key
        return -jnp.sum(model["w"].astype(jnp.float32)) * factor, model_state

    step = axft.make_finetune_update_step(loss, bundle)
    step_state = axft.init_finetune_step_state(bundle, plan.trainable)

    visible, next_state, info = step(
        plan.trainable, step_state, plan.frozen, jnp.asarray(1.0)
    )
    assert bool(info.all_finite)
    # Projection saw FP32 master params, NOT BF16 visible params!
    assert observed_dtypes == [jnp.float32]
    np.testing.assert_allclose(next_state.master_params["w"], 0.33333334, rtol=1e-6)
    np.testing.assert_array_equal(
        visible["w"], next_state.master_params["w"].astype(jnp.bfloat16)
    )

    # Nonfinite projection output triggers rollback of both visible and master params.
    def bad_proj(params):
        return {**params, "w": jnp.full_like(params["w"], jnp.nan)}

    bad_bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(base_lr=0.1, b1=0.0, b2=0.0, weight_decay=0.0),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=4),
        precision=axft.bf16_mixed_precision(),
        project_params_fn=bad_proj,
    )
    bad_step = axft.make_finetune_update_step(loss, bad_bundle)
    init_ss = axft.init_finetune_step_state(bad_bundle, plan.trainable)
    vis2, ss2, info2 = bad_step(plan.trainable, init_ss, plan.frozen, jnp.asarray(1.0))
    assert not bool(info2.all_finite)
    assert_tree_allclose(vis2, plan.trainable)
    assert_tree_allclose(ss2.master_params, init_ss.master_params)
