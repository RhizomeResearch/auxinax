"""Tests for split bf16+int8 storage primitives and master_params='split'."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax
import auxinax.finetune as axft
from auxinax._storage import (
    split_bf16_int8_add_update,
    split_bf16_int8_decode,
    split_bf16_int8_encode,
)
from auxinax.optim.codecs import SplitCodec

from .finetune.helpers import TinyGroup, TinyPlan, ones_like_trainable

_REF_PATH = Path(__file__).parent / "reference" / "split_bf16_int8.json"


def _bf16_plan(
    *, include_fp32_bias: bool = True, dtype: Any = jnp.bfloat16
) -> TinyPlan:
    trainable: dict[str, Any] = {
        "w": jnp.linspace(-0.5, 0.5, 64, dtype=jnp.float32).reshape(8, 8).astype(dtype),
        "none_slot": None,
    }
    labels: dict[str, Any] = {"w": "backbone_decay", "none_slot": None}
    group_specs = {
        "backbone_decay": TinyGroup(
            "backbone_decay", "backbone", 0, 1.0, True, ("backbone",)
        ),
    }
    if include_fp32_bias:
        trainable["bias"] = jnp.linspace(-0.2, 0.2, 8, dtype=jnp.float32)
        labels["bias"] = "bias_no_decay"
        group_specs["bias_no_decay"] = TinyGroup(
            "bias_no_decay", "bias", 0, 1.0, False, ("bias",)
        )
    frozen = {k: None for k in trainable}
    return TinyPlan(
        trainable=trainable, labels=labels, group_specs=group_specs, frozen=frozen
    )


def test_split_bf16_int8_matches_pinned_reference_trace():
    ref = json.loads(_REF_PATH.read_text())
    ed = ref["encode_decode"]
    u32 = jnp.asarray(ed["inputs_u32"], dtype=jnp.uint32)
    x_f32 = jax.lax.bitcast_convert_type(u32, jnp.float32)

    hi, lo = split_bf16_int8_encode(x_f32, stochastic=False)
    hi_u16 = np.asarray(jax.lax.bitcast_convert_type(hi, jnp.uint16))
    lo_i8 = np.asarray(lo)
    dec = np.asarray(split_bf16_int8_decode(hi, lo))

    expected_hi_u16 = np.asarray(ed["bf16_u16"], dtype=np.uint16)
    # NaN payload bits differ across CPU (0x7FC0) and CUDA PTX (0x7FFF); check NaN semantically.
    is_nan = np.asarray([v == "nan" for v in ed["decoded_f32"]], dtype=bool)
    np.testing.assert_array_equal(hi_u16[~is_nan], expected_hi_u16[~is_nan])
    assert np.all(np.isnan(np.asarray(hi.astype(jnp.float32))[is_nan]))
    np.testing.assert_array_equal(lo_i8, np.asarray(ed["int8_lo"], dtype=np.int8))
    for actual, expected in zip(dec, ed["decoded_f32"], strict=True):
        if expected == "nan":
            assert np.isnan(actual)
        elif expected == "inf":
            assert np.isposinf(actual)
        elif expected == "-inf":
            assert np.isneginf(actual)
        else:
            np.testing.assert_allclose(actual, float(expected), rtol=1e-6, atol=0.0)

    # Check that composition preserves the stored rounding.
    hi_j, lo_j = jax.jit(split_bf16_int8_encode)(x_f32)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(hi_j, jnp.uint16)), hi_u16
    )
    np.testing.assert_array_equal(np.asarray(lo_j), lo_i8)

    # Pure-integer decode stays 0-ULP exact to float64 truth across subnormals,
    # powers of 2, and near-max BF16 under DAZ/FTZ (and finite for int8_lo=-128).
    sample_u16 = np.concatenate(
        [
            np.arange(0x0000, 0x0200, dtype=np.uint16),
            np.arange(0x3F7C, 0x3F90, dtype=np.uint16),
            np.arange(0x7F70, 0x7F80, dtype=np.uint16),
            np.arange(0x8000, 0x8200, dtype=np.uint16),
        ]
    )
    i8_grid = np.arange(-127, 128, dtype=np.int8)
    hi_grid = jnp.broadcast_to(
        jax.lax.bitcast_convert_type(jnp.asarray(sample_u16), jnp.bfloat16)[:, None],
        (len(sample_u16), len(i8_grid)),
    )
    lo_grid = jnp.broadcast_to(jnp.asarray(i8_grid)[None, :], hi_grid.shape)
    got_f32 = np.asarray(jax.jit(split_bf16_int8_decode)(hi_grid, lo_grid))
    hi_f64 = np.asarray(hi_grid.astype(jnp.float32), dtype=np.float64)
    exp_grid = (sample_u16.astype(np.int32) >> 7) & 0xFF
    ls_grid = np.where(exp_grid == 0, -133, exp_grid - 134) - 1
    truth_f32 = (
        hi_f64
        + (i8_grid[None, :].astype(np.float64) / 127.0) * (2.0 ** ls_grid[:, None])
    ).astype(np.float32)
    nonzero_mask = (got_f32 != 0.0) | (truth_f32 != 0.0)
    np.testing.assert_array_equal(
        got_f32[nonzero_mask].view(np.uint32),
        truth_f32[nonzero_mask].view(np.uint32),
    )
    # Degenerate -128 residual does not overflow int32 fixed-point scaling.
    neg128 = split_bf16_int8_decode(
        jnp.array([1.0, -1.0, 0.0], dtype=jnp.bfloat16),
        jnp.array([-128, -128, -128], dtype=jnp.int8),
    )
    assert bool(jnp.all(jnp.isfinite(neg128)))


def test_split_residual_at_an_exponent_boundary():
    # The subnormal-to-normal transition has no change of spacing. Every
    # later exponent transition, including at 1, doubles the spacing.
    centers = np.exp2(np.array([-126, -125, 0, 127], dtype=np.float64))
    expected_hi = np.concatenate((centers, -centers))[:, None]
    values = (expected_hi * np.linspace(1.0 - 2**-9, 1.0, 257)).astype(np.float32)
    hi, lo = jax.jit(split_bf16_int8_encode)(jnp.asarray(values))
    np.testing.assert_array_equal(
        np.asarray(hi, np.float32), np.broadcast_to(expected_hi, values.shape)
    )
    z = (values.astype(np.float64) - expected_hi) * (127 * 256 / np.abs(expected_hi))
    np.testing.assert_array_equal(lo, np.copysign(np.floor(np.abs(z) + 0.5), z))


@pytest.mark.parametrize("project", [False, True])
def test_split_zero_update_preserves_midpoint_and_rounded_residual(project):
    plan = _bf16_plan()
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(name="adamw", base_lr=1e-2, weight_decay=0.1),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=2),
        group_rules=(axft.GroupRule(tag="backbone", freeze_after_steps=0),),
        precision=axft.bf16_split_master_precision(stochastic_rounding=True),
        project_params_fn=(lambda p: {**p, "w": jnp.clip(p["w"], -1.5, 1.5)})
        if project
        else None,
    )
    # The residual reaches +127 just below a midpoint. Re-encoding the
    # decoded master would choose the other BF16 neighbour on an even tie.
    w = jnp.full((8, 8), 1.01171875 - 2**-23, jnp.float32).at[0].set(2.0)
    hi, lo = split_bf16_int8_encode(w)
    params = {**plan.trainable, "w": hi}
    residuals = {"w": lo, "bias": None, "none_slot": None}
    state = bundle.init(params)

    @jax.jit
    def step(p, r, state):
        grads = jax.tree.map(jnp.ones_like, p)
        updates, _ = bundle.update(grads, state, p, master_residuals=r)
        return bundle.apply_split_updates(p, r, updates, key=jax.random.key(42))

    updated, new_residuals = step(params, residuals, state)
    expected = hi.at[0].set(1.5) if project else hi
    np.testing.assert_array_equal(updated["w"], expected)
    np.testing.assert_array_equal(new_residuals["w"], lo)
    assert not jnp.array_equal(updated["bias"], params["bias"])


def test_split_bf16_int8_stochastic_rounding_is_unbiased_and_tracks_tiny_updates():
    with pytest.raises(ValueError, match="key"):
        split_bf16_int8_encode(jnp.ones(4), stochastic=True, key=None)

    base = jnp.full((4096,), 1.0, dtype=jnp.float32)
    hi0, lo0 = split_bf16_int8_encode(base, stochastic=False)
    # About 1/8 of one bf16+int8 residual step (2^-8 / 127): deterministic stalls.
    tiny = jnp.full((4096,), 2.0**-18, dtype=jnp.float32)
    hi_det, lo_det = split_bf16_int8_add_update(hi0, lo0, tiny, stochastic=False)
    np.testing.assert_array_equal(np.asarray(hi_det), np.asarray(hi0))
    np.testing.assert_array_equal(np.asarray(lo_det), np.zeros(4096, dtype=np.int8))

    hi_sr, lo_sr = split_bf16_int8_add_update(
        hi0, lo0, tiny, stochastic=True, key=jax.random.PRNGKey(7)
    )
    mean_delta = float(jnp.mean(split_bf16_int8_decode(hi_sr, lo_sr) - base))
    np.testing.assert_allclose(mean_delta, float(2.0**-18), rtol=0.15)

    # Edge shapes (scalar, empty, 1D, 2D, 4D) and all PRNG impls produce valid outputs.
    from auxinax._storage import _stochastic_round_bf16

    jit_split_sr = jax.jit(
        lambda a, k: split_bf16_int8_encode(a, stochastic=True, key=k)
    )
    jit_bf16_sr = jax.jit(_stochastic_round_bf16)
    for shp in ((), (0, 4), (16,), (8, 8), (4, 4, 3, 3)):
        x = jnp.full(shp, 1.0 + 2.0**-18, dtype=jnp.float32)
        key = jax.random.key(19)
        hi_e, lo_e = jit_split_sr(x, key)
        assert hi_e.shape == shp and hi_e.dtype == jnp.bfloat16
        assert lo_e.shape == shp and lo_e.dtype == jnp.int8
        bf_e = jit_bf16_sr(x, key)
        assert bf_e.shape == shp and bf_e.dtype == jnp.bfloat16
        if x.size > 0:
            assert bool(jnp.all(jnp.isfinite(hi_e)))
            assert bool(jnp.all(jnp.isfinite(bf_e)))
    for impl in ("rbg", "unsafe_rbg"):
        key = jax.random.key(19, impl=impl)
        x = jnp.full((4, 4), 1.0 + 2.0**-18, dtype=jnp.float32)
        hi_e, lo_e = jit_split_sr(x, key)
        assert hi_e.shape == (4, 4) and lo_e.shape == (4, 4)
        assert bool(jnp.all(jnp.isfinite(hi_e)))


def test_split_24bit_adamw_trajectory_matches_reference_trace():
    ref = json.loads(_REF_PATH.read_text())["adamw_24bit_trajectory"]
    w0_f32 = jnp.asarray(ref["initial_weights_f32"], dtype=jnp.float32)
    w_vis, w_res = axft.split_bf16_params({"w": w0_f32})

    plan = TinyPlan(
        trainable=w_vis,
        labels={"w": "backbone_decay"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ())
        },
        frozen={"w": None},
    )
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=len(ref["steps"]),
        base_lr=ref["lr"],
        schedule="constant",
        weight_decay=ref["weight_decay"],
        b1=ref["b1"],
        b2=ref["b2"],
        eps=ref["eps"],
        clip_global_norm=None,
        precision=axft.bf16_split_master_precision(stochastic_rounding=False),
    )
    step_state = axft.init_finetune_step_state(bundle, w_vis, master_params=w_res)
    opt_state = step_state.optimizer_state
    vis, res = w_vis, step_state.master_params
    for g_vals, expected_step in zip(ref["grads_f32"], ref["steps"], strict=True):
        grads = {"w": jnp.asarray(g_vals, dtype=jnp.float32)}
        updates, opt_state = bundle.update(
            grads,
            opt_state,
            vis,
            master_residuals=res,
        )
        vis, res = bundle.apply_split_updates(vis, res, updates)
        rec = np.asarray(axft.reconstruct_split_params(vis, res)["w"])
        np.testing.assert_allclose(
            rec,
            np.asarray(expected_step["reconstructed_f32"], dtype=np.float32),
            rtol=2e-5,
            atol=5e-6,
        )


def test_split_bf16_params_modes_and_validation():
    tree = {
        "a": jnp.array([1.23456, -0.78901], dtype=jnp.float32),
        "b": jnp.array([2.5, -1.5], dtype=jnp.float32),
        "c": jnp.array([0.5], dtype=jnp.bfloat16),
        "d": None,
        "e": optax.MaskedNode(),
    }
    # Default mode: splits float32, zeros residual on bf16, preserves None/MaskedNode.
    vis, res = axft.split_bf16_params(tree)
    assert vis["a"].dtype == jnp.bfloat16 and res["a"].dtype == jnp.int8
    assert vis["b"].dtype == jnp.bfloat16 and res["b"].dtype == jnp.int8
    assert vis["c"].dtype == jnp.bfloat16 and res["c"].dtype == jnp.int8
    assert jnp.all(res["c"] == 0)
    assert vis["d"] is None and res["d"] is None
    assert isinstance(vis["e"], optax.MaskedNode) and isinstance(
        res["e"], optax.MaskedNode
    )
    reconstructed = axft.reconstruct_split_params(vis, res)
    np.testing.assert_allclose(reconstructed["a"], tree["a"], rtol=1e-4, atol=1e-5)

    # Template mode: only bf16 template leaves split; fp32 template leaves stay fp32 with None residual.
    template = {
        "a": jnp.zeros((2,), dtype=jnp.bfloat16),
        "b": jnp.zeros((2,), dtype=jnp.float32),
        "c": jnp.zeros((1,), dtype=jnp.bfloat16),
        "d": None,
        "e": optax.MaskedNode(),
    }
    vis_t, res_t = axft.split_bf16_params(tree, template=template)
    assert vis_t["a"].dtype == jnp.bfloat16 and res_t["a"].dtype == jnp.int8
    assert vis_t["b"].dtype == jnp.float32 and res_t["b"] is None

    # Mask mode (dict or callable).
    vis_m, res_m = axft.split_bf16_params(
        tree, mask={"a": True, "b": False, "c": True, "d": False, "e": False}
    )
    assert vis_m["a"].dtype == jnp.bfloat16 and res_m["a"].dtype == jnp.int8
    assert vis_m["b"].dtype == jnp.float32 and res_m["b"] is None

    vis_fn, res_fn = axft.split_bf16_params(tree, mask=lambda leaf: leaf.size > 1)
    assert vis_fn["a"].dtype == jnp.bfloat16 and res_fn["a"].dtype == jnp.int8
    assert vis_fn["c"].dtype == jnp.bfloat16 and res_fn["c"] is None

    # Mutually exclusive template and mask.
    with pytest.raises(ValueError, match="mutually exclusive"):
        axft.split_bf16_params(tree, template=template, mask=lambda _: True)

    # Rejects complex and float16.
    with pytest.raises(TypeError, match="complex"):
        axft.split_bf16_params({"z": jnp.ones((2,), dtype=jnp.complex64)})
    with pytest.raises(TypeError, match="float16"):
        axft.split_bf16_params({"h": jnp.ones((2,), dtype=jnp.float16)})


def test_split_precision_config_report_and_fail_fast_guards(monkeypatch):
    # Invalid master_param_dtype under split.
    with pytest.raises(ValueError, match="float32"):
        axft.PrecisionConfig(master_params="split", master_param_dtype=jnp.bfloat16)

    plan = _bf16_plan(include_fp32_bias=True)
    prec = axft.bf16_split_master_precision(stochastic_rounding=True)
    assert prec.master_params == "split"
    assert prec.parameter_rounding == "stochastic"

    bundle = axft.adamw_from_plan(plan, total_steps=6, precision=prec)
    assert bundle.report.precision.mode == "master_split_bf16"
    assert bundle.report.precision.master_params is True
    assert bundle.report.precision.master_param_dtypes == ("int8",)
    assert bundle.report.precision.cast_back == "split_bf16_int8"

    # 64 bf16 elems -> 64 bytes of int8 residuals; 8 fp32 bias elems -> 0 bytes.
    est_with_master = axft.estimate_optimizer_state_memory(
        plan, bundle, include_master_params=True
    )
    assert est_with_master.by_category["master_params"] == 64

    # Direct-parameter step helpers fail fast under master_params="split".
    with pytest.raises(ValueError, match="split"):
        axft.make_update_step(lambda p, x: jnp.sum(p["w"] ** 2), bundle)
    with pytest.raises(ValueError, match="split"):
        axft.make_plan_update_step(plan, lambda m, x: jnp.sum(m["w"] ** 2), bundle)
    with pytest.raises(ValueError, match="split"):
        axft.make_loss_bundle_update_step(
            lambda p, x: axft.LossBundle(jnp.array(0.0)), bundle
        )
    with pytest.raises(ValueError, match="split"):
        axft.make_accumulating_loss_bundle_update_step(
            lambda p, x: axft.LossBundle(jnp.array(0.0)),
            bundle,
            accumulation=axft.AccumulationConfig(steps=2),
        )
    with pytest.raises(ValueError, match="split"):
        axft.make_plan_loss_bundle_update_step(
            plan, lambda m, x: axft.LossBundle(jnp.array(0.0)), bundle
        )
    with pytest.raises(ValueError, match="split"):
        axft.make_sam_step(
            plan=plan,
            base_optimizer=bundle,
            config=axft.SAMConfig(),
            loss_fn=lambda p, x: jnp.sum(p["w"] ** 2),
        )
    with pytest.raises(ValueError, match="split"):
        axft.make_stateful_sam_step(
            plan=plan,
            base_optimizer=bundle,
            config=axft.SAMConfig(),
            loss_fn=lambda p, ms, k, x: (jnp.sum(p["w"] ** 2), ms),
        )

    # RNG-free master step builders reject stochastic split rounding, accept nearest.
    with pytest.raises(ValueError, match="stochastic"):
        axft.make_master_update_step(lambda p, x: jnp.sum(p["w"] ** 2), bundle)
    with pytest.raises(ValueError, match="stochastic"):
        axft.make_loss_scaled_master_update_step(
            lambda p, x: jnp.sum(p["w"] ** 2), bundle
        )

    # Rejects ScheduleFreeConfig under split.
    with pytest.raises(ValueError, match="ScheduleFree"):
        axft.compile_optimizer(
            plan,
            method=axft.ScheduleFreeConfig(),
            total_steps=6,
            precision=axft.bf16_split_master_precision(),
        )

    # Rejects zero BF16 leaves, float16, complex.
    fp32_plan = _bf16_plan(dtype=jnp.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        axft.adamw_from_plan(
            fp32_plan, total_steps=4, precision=axft.bf16_split_master_precision()
        )
    fp16_plan = _bf16_plan(dtype=jnp.float16)
    with pytest.raises(ValueError, match="float16"):
        axft.adamw_from_plan(
            fp16_plan, total_steps=4, precision=axft.bf16_split_master_precision()
        )

    # Rejects BF16 QAT latent weights via group tags.
    qat_bf16_plan = TinyPlan(
        trainable={"w": jnp.ones((8, 8), dtype=jnp.bfloat16)},
        labels={"w": "latent"},
        group_specs={
            "latent": TinyGroup("latent", "backbone", 0, 1.0, True, ("quant.latent",))
        },
        frozen={"w": None},
    )
    with pytest.raises(ValueError, match="QAT latent"):
        axft.adamw_from_plan(
            qat_bf16_plan, total_steps=4, precision=axft.bf16_split_master_precision()
        )

    # Rejects BF16 QAT latent weights via passive weight+quantizer wrapper.
    @jax.tree_util.register_pytree_with_keys_class
    @dataclass(frozen=True)
    class _FakeQWrapper:
        weight: Any
        quantizer: Any

        def tree_flatten_with_keys(self):
            return (
                (
                    (jax.tree_util.GetAttrKey("weight"), self.weight),
                    (jax.tree_util.GetAttrKey("quantizer"), self.quantizer),
                ),
                None,
            )

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(children[0], children[1])

    wrapped_plan = TinyPlan(
        trainable={"layer": _FakeQWrapper(jnp.ones((4, 4), dtype=jnp.bfloat16), None)},
        labels={"layer": _FakeQWrapper("g", None)},
        group_specs={"g": TinyGroup("g", "backbone", 0, 1.0, True, ())},
        frozen={"layer": _FakeQWrapper(None, None)},
    )
    with pytest.raises(ValueError, match="QAT latent"):
        axft.adamw_from_plan(
            wrapped_plan, total_steps=4, precision=axft.bf16_split_master_precision()
        )

    # Rejects BF16 QAT latent weights via passive lignax.roles.
    fake_lignax = types.ModuleType("lignax")
    fake_lignax.roles = lambda tree: jax.tree.map(lambda _: "latent_weight", tree)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lignax", fake_lignax)
    with pytest.raises(ValueError, match="QAT latent"):
        axft.adamw_from_plan(
            plan, total_steps=4, precision=axft.bf16_split_master_precision()
        )


def test_split_master_end_to_end_steps_ema_projection_sam_and_checkpoints(tmp_path):
    w0 = jnp.linspace(-0.4, 0.4, 64, dtype=jnp.float32).reshape(8, 8)
    vis0, res0 = axft.split_bf16_params(
        {"w": w0, "bias": jnp.ones((8,), jnp.float32)}, mask={"w": True, "bias": False}
    )
    plan = TinyPlan(
        trainable={**vis0, "none_slot": None},
        labels={"w": "backbone_decay", "bias": "bias_no_decay", "none_slot": None},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "bias_no_decay": TinyGroup(
                "bias_no_decay", "bias", 0, 1.0, False, ("bias",)
            ),
        },
        frozen={"w": None, "bias": None, "none_slot": None},
    )
    res_with_none = {**res0, "none_slot": None}

    def project_fn(params):
        return {
            **params,
            "w": jnp.clip(params["w"], -0.35, 0.35),
        }

    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(name="adamw", base_lr=1e-2, weight_decay=0.05),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
        accumulation=axft.AccumulationConfig(steps=2),
        precision=axft.bf16_split_master_precision(
            loss_scale="dynamic", stochastic_rounding=True
        ),
        ema=axft.EMAConfig(enabled=True, decay=0.9),
        project_params_fn=project_fn,
    )

    # Fail-closed when master_residuals omitted.
    raw_state = bundle.init(plan.trainable)
    with pytest.raises(ValueError, match="master_residuals"):
        bundle.update(ones_like_trainable(plan.trainable), raw_state, plan.trainable)

    step_state = axft.init_finetune_step_state(
        bundle,
        plan.trainable,
        master_params=res_with_none,
        rng_seed=11,
    )
    # EMA starts from the reconstruction, including the contribution of the residuals.
    np.testing.assert_allclose(
        step_state.optimizer_state.ema_params["w"],
        axft.reconstruct_split_params(plan.trainable, res_with_none)["w"],
        rtol=1e-6,
        atol=1e-6,
    )

    def loss_fn(model, model_state, key, x):
        del key
        val = jnp.sum(
            (model["w"].astype(jnp.float32) @ x + model["bias"][:, None]) ** 2
        )
        return val, model_state

    step_fn = axft.make_finetune_update_step(loss_fn, bundle)
    x = jnp.ones((8, 4), dtype=jnp.float32)

    # Verify zero top-level lax.cond in traced split step.
    jaxpr = jax.make_jaxpr(step_fn)(plan.trainable, step_state, plan.frozen, x).jaxpr
    assert not any(eqn.primitive.name == "cond" for eqn in jaxpr.eqns)

    jit_step = jax.jit(step_fn)
    params = plan.trainable
    for micro_idx in range(4):
        prev_params, prev_state = params, step_state
        params, step_state, info = jit_step(params, step_state, plan.frozen, x)
        assert bool(info.update_applied) == (micro_idx % 2 == 1)
        assert params["w"].dtype == jnp.bfloat16
        assert step_state.master_params["w"].dtype == jnp.int8
        assert step_state.master_params["bias"] is None
        if info.update_applied:
            # At 0.35 one BF16 ULP is 2**-9. Stochastic residual rounding
            # can move the projected value by at most one residual code.
            projected = axft.reconstruct_split_params(params, step_state.master_params)
            peak = float(jnp.max(jnp.abs(projected["w"])))
            assert peak <= 0.35 + 2**-9 / 254
            if micro_idx == 1:
                assert peak == pytest.approx(0.35, abs=2**-9 / 254)
        else:
            np.testing.assert_array_equal(params["w"], prev_params["w"])
            np.testing.assert_array_equal(
                step_state.master_params["w"], prev_state.master_params["w"]
            )
            np.testing.assert_array_equal(
                jax.random.key_data(step_state.rng.stochastic_rounding),
                jax.random.key_data(prev_state.rng.stochastic_rounding),
            )

    # Non-finite gradient leaves visible, residuals, and opt_state intact.
    prev_params = params
    prev_state = step_state
    bad_x = jnp.full((8, 4), jnp.nan, dtype=jnp.float32)
    next_params, next_state, bad_info = jit_step(params, step_state, plan.frozen, bad_x)
    assert not bool(bad_info.update_applied)
    np.testing.assert_array_equal(
        np.asarray(next_params["w"]),
        np.asarray(prev_params["w"]),
    )
    np.testing.assert_array_equal(
        np.asarray(next_state.master_params["w"]),
        np.asarray(prev_state.master_params["w"]),
    )

    # Diagnostics: low_precision_update_metrics (split 24-bit spacing) + codec_state_health.
    tiny_updates = {
        "w": jnp.full_like(params["w"], 1e-4, dtype=jnp.float32),
        "bias": jnp.zeros_like(params["bias"]),
        "none_slot": None,
    }
    metrics_bf16 = axft.low_precision_update_metrics(params, tiny_updates)
    metrics_split = axft.low_precision_update_metrics(
        params,
        tiny_updates,
        master_residuals=step_state.master_params,
    )
    assert float(metrics_split["below_half_spacing_fraction"]) < float(
        metrics_bf16["below_half_spacing_fraction"]
    )
    health = axft.codec_state_health(
        step_state.optimizer_state, master_residuals=step_state.master_params
    )
    assert "split_residual_saturation_fraction" in health

    # Array checkpoint save & restore requires master_params + rng.
    ckpt_dir = tmp_path / "split_ckpt"
    ckpt = axft.make_step_state_checkpoint(
        bundle, step_state, model_checkpoint_id="split-test"
    )
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=1024 * 1024,
        max_arrays=128,
        max_shards=128,
        max_array_bytes=16 * 1024 * 1024,
        max_total_bytes=64 * 1024 * 1024,
    )
    axft.save_array_state_checkpoint(ckpt_dir, ckpt, limits=limits)
    restored = axft.load_array_state_checkpoint(
        ckpt_dir,
        bundle,
        template=ckpt,
        model_checkpoint_id="split-test",
        limits=limits,
    )
    np.testing.assert_array_equal(
        np.asarray(restored.master_params["w"]),
        np.asarray(step_state.master_params["w"]),
    )

    # SAM with split master (Pass 1 on visible BF16, Pass 2 commits to 24-bit split).
    sam_bundle = axft.adamw_from_plan(
        plan,
        total_steps=6,
        base_lr=1e-2,
        schedule="constant",
        precision=axft.bf16_split_master_precision(stochastic_rounding=False),
    )
    sam_state = axft.init_finetune_step_state(
        sam_bundle, plan.trainable, master_params=res_with_none
    )
    sam_step = axft.make_finetune_sam_step(
        plan=plan,
        base_optimizer=sam_bundle,
        config=axft.SAMConfig(rho=0.05),
        loss_fn=loss_fn,
    )
    sam_params2, sam_state2, sam_info = jax.jit(sam_step)(
        plan.trainable, sam_state, plan.frozen, x
    )
    assert bool(sam_info.update_applied)
    assert sam_params2["w"].dtype == jnp.bfloat16
    assert sam_state2.master_params["w"].dtype == jnp.int8


@pytest.mark.parametrize(
    "builder",
    [
        lambda p: axft.muon_adam_from_plan(
            p, total_steps=4, precision=axft.bf16_split_master_precision()
        ),
        lambda p: axft.galore_adamw_from_plan(
            p,
            total_steps=4,
            galore=axft.GaLoreConfig(rank=2, min_matrix_size=0),
            precision=axft.bf16_split_master_precision(),
            state_quantization=axft.StateQuantizationConfig(
                enabled=True, codec=SplitCodec()
            ),
        ),
        lambda p: axft.apollo_adamw_from_plan(
            p,
            total_steps=4,
            apollo=axft.APOLLOConfig(rank=2),
            precision=axft.bf16_split_master_precision(),
            state_quantization=axft.StateQuantizationConfig(
                enabled=True, codec=SplitCodec()
            ),
        ),
        lambda p: axft.compile_optimizer(
            p,
            method=axft.DionConfig(rank_fraction=0.5),
            total_steps=4,
            precision=axft.bf16_split_master_precision(),
        ),
    ],
    ids=["muon_adam", "galore_split", "apollo_split", "dion"],
)
def test_split_master_works_across_optimizer_families(builder):
    plan = _bf16_plan()
    bundle = builder(plan)
    step_state = axft.init_finetune_step_state(bundle, plan.trainable)
    step_fn = axft.make_finetune_update_step(
        lambda m, ms, k, x: (jnp.sum(m["w"].astype(jnp.float32) * x), ms),
        bundle,
    )
    next_params, next_state, info = jax.jit(step_fn)(
        plan.trainable,
        step_state,
        plan.frozen,
        jnp.ones((8, 8), dtype=jnp.float32),
    )
    assert bool(info.update_applied)
    assert next_params["w"].dtype == jnp.bfloat16
    assert next_state.master_params["w"].dtype == jnp.int8
    assert jnp.all(
        jnp.isfinite(
            axft.reconstruct_split_params(next_params, next_state.master_params)["w"]
        )
    )


def test_split_master_rejects_incompatible_standalone_optimizer_states():
    plan = _bf16_plan()
    prec = axft.bf16_split_master_precision()
    bundle = axft.adamw_from_plan(plan, total_steps=4, precision=prec)
    for bad_tx in (
        auxinax.adamw_hyperball(1e-2),
        auxinax.soda_adam(1e-2, total_steps=4),
        auxinax.pion(1e-2),
    ):
        bad_opt_state = bad_tx.init(plan.trainable)
        with pytest.raises(ValueError, match="split"):
            axft.init_finetune_step_state(
                bundle, plan.trainable, optimizer_state=bad_opt_state
            )
