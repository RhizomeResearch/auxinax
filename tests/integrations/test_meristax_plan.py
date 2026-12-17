from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.finetune as mxft
import meristax.finetune.vision as mxftv
import numpy as np
import pytest

import auxinax.finetune as axft
from auxinax import apply_updates
from auxinax.integrations import meristax
from tests.finetune.helpers import ARRAY_LIMITS, fingerprint_process, tiny_plan


@pytest.mark.integration
@pytest.mark.parametrize("nesterov", [False, True])
def test_float_to_qat_starts_fresh_adam_and_replays_overflow(tmp_path, nesterov):
    import lignax
    import meristax.quantize as mxq

    model = eqx.nn.Linear(16, 3, key=jax.random.key(42), dtype=jnp.float16)
    full = mxft.TrainableSpec(mode="full")
    floating = mxft.prepare_finetune(model, trainable=full)
    warm = axft.adamw_from_plan(
        floating, total_steps=8, schedule="constant", clip_global_norm=None
    )
    initial = axft.init_finetune_step_state(warm, floating.trainable)

    def warm_loss(m, state, key):
        return jnp.sum(m(jnp.ones(16, jnp.float16)).astype(jnp.float32)), state

    train = eqx.filter_jit(axft.make_finetune_update_step(warm_loss, warm))
    params, state, _ = train(floating.trainable, initial, floating.frozen)
    params, state, _ = train(params, state, floating.frozen)
    assert int(state.counters.successful_update) == 2
    assert int(state.accumulation.microsteps_in_window) == 0
    current = floating.combine(params)
    spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(lignax.ScaleLevel(lignax.Block(-1, 16), symmetric=False),),
        ),
        range=lignax.Learned(init="minmax", grad_scale="lsq"),
    )
    prepared = lignax.prepare(
        current, mxq.weight_plan(current, spec, min_in_features=16)
    )
    qat = mxft.prepare_finetune(prepared, trainable=full)
    settings = {
        "optimizer": axft.OptimizerConfig(
            name="adamw",
            base_lr=1e-3,
            weight_decay=0.1,
            eps=1e-6,
            b1=0.9,
            b2=0.999,
            nesterov=nesterov,
        ),
        "schedule": axft.ScheduleConfig(kind="constant", total_steps=8),
        "precision": axft.fp16_mixed_precision(static_loss_scale=8.0),
        "gradient_policy": axft.GradientPolicy(clip_global_norm=None),
        "accumulation": axft.AccumulationConfig(steps=2),
    }

    def transfer(rules):
        return axft.transfer_optimizer_state(
            old_plan=floating,
            old_bundle=warm,
            old_state=state.optimizer_state,
            new_plan=qat,
            new_bundle=axft.compile_optimizer(qat, group_rules=rules, **settings),
            counter_policy="continue_global_step",
        )

    # Factorized AdamW shares its bias correction with the existing bias.
    _, _, shared = transfer(axft.qat_group_rules())
    assert shared.reset_ids == ("logical/bias",)
    assert any("bias-correction" in warning for warning in shared.warnings)

    # Independent quantizer groups can start fresh and retain the bias history.
    bundle, opt_state, report = transfer(
        axft.qat_group_rules(freeze_scales_after_steps=4)
    )
    assert report.preserved_ids == ("logical/bias",)
    assert set(report.new_ids) == {
        "logical/weight.weight",
        "logical/weight.quantizer.raw_scale",
        "logical/weight.quantizer.raw_zero_point",
    }
    assert all(row["weight_decay"] == 0 for row in bundle.report.group_table())
    start = axft.init_finetune_step_state(
        bundle,
        qat.trainable,
        optimizer_state=opt_state,
        counters=state.counters,
        rng=state.rng,
    )

    def controlled_loss(m, model_state, key, factor):
        q = m.weight.quantizer
        # A tiny gradient exposes epsilon handling. The latent FP16 gradient
        # can overflow independently of the finite FP32 loss.
        loss = jnp.sum(q.raw_scale) + 1e-7 * jnp.sum(q.raw_zero_point)
        return loss + factor * jnp.sum(m.weight.weight.astype(jnp.float32)), model_state

    step = eqx.filter_jit(axft.make_finetune_update_step(controlled_loss, bundle))
    params, partial, _ = step(qat.trainable, start, qat.frozen, jnp.float32(0))
    params, saved, info = step(params, partial, qat.frozen, jnp.float32(0))
    assert bool(info.update_applied)
    q0, q1 = qat.trainable.weight.quantizer, params.weight.quantizer
    for before, after, gradient in (
        (q0.raw_scale, q1.raw_scale, 1.0),
        (q0.raw_zero_point, q1.raw_zero_point, 1e-7),
    ):
        correction = 1 + 0.9 / 1.9 if nesterov else 1
        delta = 1e-3 * correction * gradient / (gradient + 1e-6)
        np.testing.assert_allclose(
            np.asarray(before - after), delta, rtol=0.01, atol=1e-6
        )

    path = tmp_path / "qat.axarr"
    checkpoint = axft.make_step_state_checkpoint(
        bundle, saved, model_checkpoint_id="qat"
    )
    axft.save_array_state_checkpoint(path, checkpoint, limits=ARRAY_LIMITS)
    restored = axft.step_state_from_checkpoint(
        axft.load_array_state_checkpoint(
            path,
            bundle,
            model_checkpoint_id="qat",
            applied_updates=3,
            limits=ARRAY_LIMITS,
            template=axft.make_step_state_checkpoint(
                bundle, start, model_checkpoint_id="qat"
            ),
        )
    )

    def finish(state):
        p, state, _ = step(params, state, qat.frozen, jnp.float32(0))
        p, state, overflow = step(p, state, qat.frozen, jnp.float32(1e5))
        assert bool(jnp.isfinite(overflow.value)) and not bool(overflow.grads_finite)
        assert int(state.counters.successful_update) == 3
        assert float(state.loss_scale.loss_scale) == 4.0
        assert eqx.tree_equal(p, params)
        for _ in range(2):
            p, state, _ = step(p, state, qat.frozen, jnp.float32(0))
        active = p.weight.quantizer.raw_scale
        assert int(state.counters.successful_update) == 4
        assert not jnp.array_equal(active, q1.raw_scale)
        for _ in range(2):
            p, state, _ = step(p, state, qat.frozen, jnp.float32(0))
        np.testing.assert_array_equal(p.weight.quantizer.raw_scale, active)
        converted = lignax.convert(qat.combine(p))
        logits = mxq.call_resolved(converted, lambda m: m(jnp.ones(16, jnp.float16)))
        return logits, state

    assert eqx.tree_equal(finish(saved), finish(restored))


@pytest.mark.integration
def test_default_no_decay_tags_mirror_meristax():
    from auxinax.finetune.groups import QUANT_PARAM_TERMS

    parameters = pytest.importorskip("meristax.core.parameters")

    # Quantizer parameters default to zero decay via specificity-gated routing in
    # compile_groups rather than no_decay_rules(priority=1), so priority=0 user
    # overrides remain unshadowed while every other no-decay tag mirrors Meristax.
    meristax_non_quant = tuple(
        tag for tag in parameters.DEFAULT_NO_DECAY_TAGS if tag not in QUANT_PARAM_TERMS
    )
    assert axft.DEFAULT_NO_DECAY_TAGS == meristax_non_quant


@pytest.mark.integration
def test_real_meristax_plan_compiles_and_updates_finitely():
    key = jax.random.PRNGKey(0)
    model = eqx.nn.MLP(4, 2, 8, 2, key=key)
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
    )
    optimizer = meristax.adamw_from_meristax_plan(
        plan,
        total_steps=10,
        base_lr=1e-3,
        schedule="constant",
        weight_decay=0.0,
        clip_global_norm=None,
    )
    opt_state = optimizer.init(plan.trainable)
    x = jnp.ones((4,), dtype=jnp.float32)

    def loss_fn(trainable):
        prediction = plan.combine(trainable)(x)
        return jnp.mean(jnp.square(prediction))

    loss, grads = jax.value_and_grad(loss_fn)(plan.trainable)
    updates, _ = optimizer.update(grads, opt_state, plan.trainable)
    updated = apply_updates(plan.trainable, updates, stochastic=False)

    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(updated))


def test_meristax_integration_accepts_structural_plan_without_importing_meristax():
    bundle = meristax.adamw_from_meristax_plan(
        tiny_plan(),
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )

    assert bundle.report.trainable_params == 14


def test_meristax_compiler_integration_does_not_require_combine():
    source = tiny_plan()
    plan = SimpleNamespace(
        trainable=source.trainable,
        frozen=source.frozen,
        labels=source.labels,
        group_specs=source.group_specs,
        identities=source.identities,
    )

    bundle = meristax.adamw_from_meristax_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )

    assert bundle.report.trainable_params == 14


def test_meristax_update_integration_requires_combine():
    source = tiny_plan()
    plan = SimpleNamespace(
        trainable=source.trainable,
        frozen=source.frozen,
        labels=source.labels,
        group_specs=source.group_specs,
        identities=source.identities,
    )

    optimizer = meristax.adamw_from_meristax_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )

    with pytest.raises(TypeError, match="combine"):
        meristax.make_meristax_update_step(plan, lambda _: 0.0, optimizer)


class _TinyVision(eqx.Module):
    weight: jax.Array

    def features(self, image):
        return image @ self.weight

    def feature_metadata(self, image, *, endpoint, endpoint_options):
        del image, endpoint, endpoint_options
        return {
            "grid_size": (2, 2),
            "tokens_include_prefix": False,
            "patch_size": (1, 1),
        }


@pytest.mark.integration
@pytest.mark.parametrize("task", ("classification", "dense"))
@pytest.mark.parametrize("trainability", ("head", "full"))
def test_safe_checkpoint_resumes_meristax_probe_plans(tmp_path, task, trainability):
    backbone = _TinyVision(jnp.ones((2, 3), dtype=jnp.float32))
    key = jax.random.key(0)
    spec = mxft.FeatureSpec(
        endpoint="features",
        output_layout="BNC",
        token_selection="patches",
        pooling="mean_patch" if task == "classification" else "none",
        return_metadata=True,
    )
    if task == "classification":
        model = mxft.make_linear_probe(
            backbone, in_features=3, out_features=2, key=key, feature_spec=spec
        )
    else:
        model = mxftv.make_dense_probe(
            backbone, in_features=3, out_features=3, key=key, feature_spec=spec
        )
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode=trainability))
    bundle = axft.adamw_from_plan(
        plan, total_steps=4, schedule="constant", clip_global_norm=None
    )
    image = jnp.ones((4, 2), dtype=jnp.float32)

    def loss_fn(trainable):
        output = plan.combine(trainable)(image)
        return jnp.mean(jnp.square(output))

    grads = jax.grad(loss_fn)(plan.trainable)
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(grads, state, plan.trainable)
    trainable = apply_updates(plan.trainable, updates, stochastic=False)
    assert plan.combine(trainable)(image).shape == (
        (2,) if task == "classification" else (3, 2, 2)
    )

    checkpoint = axft.make_state_checkpoint(
        bundle,
        state,
        model_checkpoint_id="training-model-1",
        counters={"successful_update": 1},
    )
    template = axft.make_state_checkpoint(
        bundle,
        bundle.init(plan.trainable),
        model_checkpoint_id="training-model-1",
        counters={"successful_update": 0},
    )
    path = tmp_path / "optimizer.axarr"
    axft.save_array_state_checkpoint(path, checkpoint, limits=ARRAY_LIMITS)
    restored = axft.load_array_state_checkpoint(
        path,
        bundle,
        template=template,
        model_checkpoint_id="training-model-1",
        applied_updates=1,
        limits=ARRAY_LIMITS,
    )

    next_grads = jax.grad(loss_fn)(trainable)
    expected, _ = jax.jit(bundle.update)(next_grads, state, trainable)
    actual, _ = jax.jit(bundle.update)(next_grads, restored.state, trainable)
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        assert jnp.allclose(left, right, rtol=1e-6, atol=1e-7)


@pytest.mark.integration
def test_meristax_fingerprints_survive_restart(tmp_path):
    first = fingerprint_process("meristax", 1, tmp_path)
    other_directory = tmp_path / "reader"
    other_directory.mkdir()
    second = fingerprint_process("meristax", 42, other_directory)
    assert set(first) == {"pooled", "pointwise", "eomt", "pmt"}
    assert first == second


@pytest.mark.parametrize(
    ("kind", "custom_vjp"), [("lora_pro", False), ("lora_fa", False), ("lora_fa", True)]
)
@jax.default_matmul_precision("highest")
def test_adapter_method_binds_real_factors_and_gradient_ownership(kind, custom_vjp):
    model = eqx.nn.MLP(4, 2, 4, 0, key=jax.random.key(42))
    target = mxft.TargetSpec(predicate=mxft.is_linear)
    if kind == "lora_fa":
        model = mxft.apply_lora_fa(
            model,
            mxft.LoRAFAConfig(
                target=target,
                rank=2,
                alpha=4.0,
                A_init="gaussian",
                custom_vjp=custom_vjp,
            ),
            key=jax.random.key(0),
        )
    else:
        model = mxft.apply_lora(
            model, mxft.LoRAConfig(target=target, rank=2), key=jax.random.key(0)
        )
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="peft", method_name="lora_fa" if kind == "lora_fa" else "lora"
        ),
    )
    method = meristax.adapter_method_from_plan(plan, kind)
    if kind == "lora_fa":
        assert method.gradient_input == ("corrected" if custom_vjp else "raw")
    # Non-negligible epsilon makes a missed or doubled correction visible on the first update.
    config = axft.OptimizerConfig(base_lr=0.03, weight_decay=0.0, eps=0.01)
    bundle = meristax.from_meristax_plan(plan, method=method, optimizer=config)
    grad = eqx.filter_grad(lambda p: jnp.sum(plan.combine(p)(jnp.arange(4.0))))(
        plan.trainable
    )
    updates, _ = jax.jit(bundle.update)(
        grad, bundle.init(plan.trainable), plan.trainable
    )
    if kind == "lora_fa":
        a = np.asarray(model.layers[0].frozen_A, np.float64)
        raw = np.outer(np.ones(2), a @ np.arange(4)) * 2.0
        corrected = raw @ np.linalg.inv(a @ a.T + 1e-6 * np.eye(2)) / 4.0
        expected = (
            -0.03 * corrected / (np.abs(corrected) + 0.01 / np.sqrt(1 - config.b2))
        )
        np.testing.assert_allclose(
            updates.layers[0].lora_fa_B, expected, rtol=2e-5, atol=1e-7
        )
    else:
        assert jnp.any(updates.layers[0].lora_B != 0)


def _vit_batch():
    mxvm = pytest.importorskip("meristax.vision.models")

    model = mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[2],
        num_classes=4,
        key=jax.random.key(0),
    )
    images = jax.random.normal(jax.random.key(1), (4, 3, 32, 32))
    targets = jnp.array([0, 1, 2, 3])
    return model, images, targets


def _learned_vit(model):
    lignax = pytest.importorskip("lignax")
    mxq = pytest.importorskip("meristax.quantize")
    lsq_plus = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Block(axis=-1, size=16),
                    scale_dtype="float32",
                    symmetric=False,
                ),
            ),
        ),
        range=lignax.Learned(init="minmax", grad_scale="lsq"),
        rounding="stochastic",
    )
    return lignax.prepare(model, mxq.weight_plan(model, lsq_plus, min_in_features=16))


def _qlora_plan(model, seed):
    lignax = pytest.importorskip("lignax")
    mxq = pytest.importorskip("meristax.quantize")
    nf4 = lignax.presets.make_nf4(block_size=16)
    q_model = lignax.convert(
        lignax.prepare(model, mxq.weight_plan(model, nf4, min_in_features=16))
    )
    qlora = mxft.apply_lora(
        q_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jax.random.key(seed)
    )
    return mxft.prepare_finetune(
        qlora, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
    )


def _quantized_vit_loss(
    m, model_state, forward_key, batch_x, batch_y, *, quantization_key
):
    import meristax.quantize as mxq
    import optax

    del forward_key
    logits = jax.vmap(
        lambda x: mxq.call_resolved(
            m, lambda mod: mod(x, inference=True), key=quantization_key
        )
    )(batch_x)
    return (
        optax.softmax_cross_entropy_with_integer_labels(logits, batch_y).mean(),
        model_state,
    )


def _assert_frozen_inputs_dynamic(step, trainable, state, frozen, images, targets):
    traced, _, _ = eqx.filter_make_jaxpr(step)(
        trainable, state, frozen, images, targets
    )
    captured = {id(x) for x in traced.consts}
    assert not any(
        id(x) in captured for x in jax.tree.leaves(frozen) if eqx.is_array(x)
    )


@pytest.mark.integration
def test_learned_vit_routes_quantizers_to_adam_and_exposes_schedule_free_scales():
    model, images, targets = _vit_batch()
    qat_model = _learned_vit(model)
    qat_plan = mxft.prepare_finetune(
        qat_model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.8),
    )

    freeze_rules = (
        axft.GroupRule(
            tag="quant.scale", freeze_after_fraction=0.75, name="freeze_scale"
        ),
        axft.GroupRule(
            tag="quant.zero_point", freeze_after_fraction=0.75, name="freeze_zp"
        ),
    )
    muon_bundle = axft.compile_optimizer(
        qat_plan,
        recipe=axft.full_ft_adamw(total_steps=8, base_lr=1e-3),
        method=axft.MuonConfig(),
        precision=axft.PrecisionConfig(moment_dtype=jnp.bfloat16),
        group_rules=freeze_rules,
    )
    scale_rows = [
        row
        for row in muon_bundle.report.group_table()
        if "quant_scale" in row["label"] or "quant_zero_point" in row["label"]
    ]
    assert scale_rows
    for row in scale_rows:
        assert row["optimizer"] == "adamw"
        assert row["weight_decay"] == 0.0
        assert row["state_policy"] == "adamw_fp32_moments"
        assert row["freeze_after_steps"] == 6

    step = eqx.filter_jit(
        axft.make_finetune_update_step(
            _quantized_vit_loss, muon_bundle, pass_quantization_key=True
        )
    )
    step_state = axft.init_finetune_step_state(
        muon_bundle, qat_plan.trainable, rng_seed=7
    )
    trainable, step_state, info = step(
        qat_plan.trainable, step_state, qat_plan.frozen, images, targets
    )
    assert bool(info.update_applied)
    assert jnp.isfinite(info.value)
    assert info.quantization_key is not None
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(trainable))

    # Learned quantizer parameters work with Schedule-Free.
    e2e_plan = mxft.prepare_finetune(
        qat_model, trainable=mxft.quant_scales_trainable_spec()
    )
    sf_bundle = axft.compile_optimizer(
        e2e_plan,
        recipe=axft.full_ft_adamw(total_steps=4, base_lr=1e-3),
        method=axft.ScheduleFreeConfig(),
    )
    sf_state = sf_bundle.init(e2e_plan.trainable)
    eval_scales = sf_bundle.eval_params(
        e2e_plan.trainable, sf_state, view="schedule_free"
    )
    assert jax.tree.leaves(eval_scales)


@pytest.mark.integration
def test_qlora_pro_step_matches_explicit_frozen_base_gradients():
    model, images, targets = _vit_batch()
    qlora_plan = _qlora_plan(model, seed=2)
    lp_method = meristax.adapter_method_from_plan(qlora_plan, "lora_pro")
    lp_bundle = meristax.from_meristax_plan(qlora_plan, method=lp_method)
    lp_state = lp_bundle.init(qlora_plan.trainable)
    assert lp_bundle.report.estimated_state_bytes > 0
    assert lp_state is not None

    state = axft.init_finetune_step_state(lp_bundle, qlora_plan.trainable)
    frozen = qlora_plan.frozen
    dynamic_inputs = (qlora_plan.trainable, state, frozen, images, targets)
    dynamic = axft.make_finetune_update_step(
        _quantized_vit_loss, lp_bundle, pass_quantization_key=True
    )
    _assert_frozen_inputs_dynamic(dynamic, *dynamic_inputs)
    params, _, info = eqx.filter_jit(dynamic)(*dynamic_inputs)

    def objective(trainable, frozen, x, y, key):
        return _quantized_vit_loss(
            eqx.combine(trainable, frozen), None, None, x, y, quantization_key=key
        )[0]

    # Match the step's dynamic inputs. Constant folding the frozen backbone
    # or the batch changes GPU dot precision before the optimizer sees the gradient.
    value, grads = eqx.filter_jit(eqx.filter_value_and_grad(objective))(
        qlora_plan.trainable, frozen, images, targets, info.quantization_key
    )
    updates, _ = lp_bundle.update(grads, lp_state, qlora_plan.trainable)
    expected = lp_bundle.apply_updates(qlora_plan.trainable, updates, stochastic=False)
    assert bool(info.update_applied)
    assert jnp.allclose(info.value, value)
    for actual, ref in zip(
        jax.tree.leaves(params), jax.tree.leaves(expected), strict=True
    ):
        assert jnp.allclose(actual, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.integration
def test_donated_qat_step_reports_grid_flips_without_retaining_frozen_arrays():
    import gc
    import weakref

    lignax = pytest.importorskip("lignax")
    model, images, targets = _vit_batch()
    qat_model = _learned_vit(model)
    qat_plan = mxft.prepare_finetune(
        qat_model, trainable=mxft.TrainableSpec(mode="full")
    )
    qat_bundle = axft.compile_optimizer(
        qat_plan,
        recipe=axft.qat_adamw(
            total_steps=6,
            base_lr=1e-2,
            caution=True,
            latent_weight_decay=0.0,
            scale_lr_multiplier=0.5,
        ),
        project_params_fn=lignax.clip_latent,
        project_params_takes_frozen=True,
    )
    assert qat_bundle.report.warnings == ()

    raw_step = axft.make_finetune_update_step(
        _quantized_vit_loss, qat_bundle, pass_quantization_key=True
    )
    step_state = axft.init_finetune_step_state(
        qat_bundle, qat_plan.trainable, rng_seed=3
    )
    frozen_arrays, frozen_static = eqx.partition(qat_plan.frozen, eqx.is_array)

    _assert_frozen_inputs_dynamic(
        raw_step, qat_plan.trainable, step_state, qat_plan.frozen, images, targets
    )

    def _run_donated(tr, st, fr_arr, bx, by, *, _static=frozen_static):
        return raw_step(tr, st, eqx.combine(fr_arr, _static), bx, by)

    donated_step = jax.jit(_run_donated, donate_argnums=(0, 1))
    codes_before = lignax.quantized_codes(qat_plan.trainable, qat_plan.frozen)
    assert codes_before
    trainable_next, step_state, info = donated_step(
        qat_plan.trainable, step_state, frozen_arrays, images, targets
    )
    assert bool(info.update_applied)
    assert jnp.isfinite(info.value)
    flips = lignax.grid_flip_fraction(codes_before, trainable_next, qat_plan.frozen)
    health = lignax.quantizer_health(trainable_next, qat_plan.frozen)
    assert flips and all(bool(jnp.isfinite(v)) for v in jax.tree.leaves(flips))
    assert health and all(bool(jnp.isfinite(v)) for v in jax.tree.leaves(health))

    # Verify OptimizerBundle retains no strong reference to qat_plan.frozen.
    frozen_ref = weakref.ref(qat_plan.frozen)
    del (
        qat_plan,
        frozen_arrays,
        frozen_static,
        codes_before,
        _run_donated,
        donated_step,
    )
    gc.collect()
    assert frozen_ref() is None
    assert qat_bundle.project_params_takes_frozen is True


@pytest.mark.integration
def test_scale_only_recipe_rejects_latent_weights_and_accepts_fixed_codes():
    lignax = pytest.importorskip("lignax")
    mxq = pytest.importorskip("meristax.quantize")
    model, images, targets = _vit_batch()
    qat_model = _learned_vit(model)
    qat_plan_full = mxft.prepare_finetune(
        qat_model, trainable=mxft.TrainableSpec(mode="full")
    )
    with pytest.raises(ValueError, match="qat_scale_only:forbid_latent"):
        axft.compile_optimizer(
            qat_plan_full, recipe=axft.qat_scale_only_adamw(total_steps=4)
        )

    fixed_model = mxq.prepare_fixed_codes(
        lignax.convert(qat_model), train_zero_points=True
    )
    e2e_plan = mxft.prepare_finetune(
        fixed_model,
        trainable=mxft.quant_scales_trainable_spec(train_norm=True, train_bias=True),
    )
    e2e_bundle = axft.compile_optimizer(
        e2e_plan,
        recipe=axft.qat_scale_only_adamw(
            total_steps=4, base_lr=1e-3, zero_point_lr_multiplier=0.5
        ),
    )
    e2e_step = eqx.filter_jit(
        axft.make_finetune_update_step(
            _quantized_vit_loss, e2e_bundle, pass_quantization_key=True
        )
    )
    e2e_state = axft.init_finetune_step_state(
        e2e_bundle, e2e_plan.trainable, rng_seed=5
    )
    e2e_params, e2e_state, e2e_info = e2e_step(
        e2e_plan.trainable, e2e_state, e2e_plan.frozen, images, targets
    )
    assert bool(e2e_info.update_applied)
    assert jnp.isfinite(e2e_info.value)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(e2e_params))


@pytest.mark.integration
def test_qlora_step_keeps_frozen_inputs_dynamic_and_warns_on_closure_capture():
    import warnings

    model, images, targets = _vit_batch()
    qlora_plan = _qlora_plan(model, seed=9)
    qlora_recipe = axft.lora_adamw(total_steps=4, base_lr=1e-3, eps=1e-8)
    qlora_bundle = axft.compile_optimizer(
        qlora_plan,
        recipe=qlora_recipe,
        group_rules=(
            *qlora_recipe.group_rules,
            *axft.qat_group_rules(latent_weight_decay=None),
        ),
    )
    assert qlora_bundle.optimizer_config.eps == 1e-8
    qlora_dyn = axft.make_finetune_update_step(
        _quantized_vit_loss, qlora_bundle, pass_quantization_key=True
    )
    qlora_ss = axft.init_finetune_step_state(qlora_bundle, qlora_plan.trainable)
    _assert_frozen_inputs_dynamic(
        qlora_dyn, qlora_plan.trainable, qlora_ss, qlora_plan.frozen, images, targets
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meristax.make_meristax_update_step(
            qlora_plan, lambda m: jnp.asarray(0.0), qlora_bundle
        )
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert caught[0].filename == __file__
    assert "make_finetune_update_step" in str(caught[0].message)

    qlora_dyn_bundle = axft.compile_optimizer(
        qlora_plan,
        recipe=qlora_recipe,
        project_params_fn=lambda p, f: p,
        project_params_takes_frozen=True,
    )
    with warnings.catch_warnings(record=True) as caught_err:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="make_finetune_update_step"):
            meristax.make_meristax_update_step(
                qlora_plan, lambda m: jnp.asarray(0.0), qlora_dyn_bundle
            )
    assert caught_err == []


@pytest.mark.integration
@pytest.mark.parametrize("source", ("mixed_precision_qat", "ptq_qlora", "cloq_qlora"))
def test_calibrated_meristax_models_train_with_generic_recipes(source):
    import optax

    lignax = pytest.importorskip("lignax")
    mxq = pytest.importorskip("meristax.quantize")
    mxvm = pytest.importorskip("meristax.vision.models")

    model = mxvm.VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=4,
        key=jax.random.key(0),
    )
    images = jax.random.normal(jax.random.key(1), (8, 3, 16, 16))
    targets = jnp.arange(8) % 4

    def forward(m, batch):
        return jax.vmap(lambda image: m(image, inference=True))(batch)

    w4, w8 = lignax.presets.w4_per_channel, lignax.presets.w8_per_channel
    lora = mxft.LoRAConfig(rank=4, alpha=8.0)
    if source == "mixed_precision_qat":
        candidates = {"w4": w4, "w8": w8}
        table = mxq.score_sensitivity(
            model, candidates, fn=forward, batches=[images], min_in_features=16
        )
        # W4 alone takes 58,368 bits and W8 alone 107,520.
        choice = lignax.allocate.allocate_lp_hull(table, budget=80_000)
        assert set(choice.choices.values()) == {"w4", "w8"}
        prepared = lignax.prepare(
            model, mxq.allocation_to_quant_plan(model, choice, table, candidates)
        )
        trainable = mxft.TrainableSpec(mode="full")
        recipe = axft.full_ft_adamw(total_steps=8, base_lr=1e-3)
    else:
        if source == "ptq_qlora":
            quantized, _ = mxq.quantize_ptq(
                model,
                forward,
                [images],
                weights=mxq.WeightPTQConfig(w4, min_in_features=16),
            )
            prepared = mxft.apply_lora(quantized, lora, key=jax.random.key(2))
        else:
            prepared, _ = mxq.apply_cloq(
                model,
                mxq.weight_plan(model, w4, min_in_features=16),
                lora,
                fn=forward,
                batches=[images],
                key=jax.random.key(2),
            )
        trainable = mxft.TrainableSpec(mode="peft", method_name="lora")
        recipe = axft.lora_adamw(total_steps=8, base_lr=1e-3)
    plan = mxft.prepare_finetune(prepared, trainable=trainable)
    bundle = axft.compile_optimizer(
        plan,
        recipe=recipe,
        group_rules=(
            *recipe.group_rules,
            *axft.qat_group_rules(latent_weight_decay=None),
        ),
    )

    def loss_fn(m, model_state, forward_key, batch_x, batch_y, *, quantization_key):
        del forward_key
        logits = mxq.call_resolved(
            m, lambda resolved: forward(resolved, batch_x), key=quantization_key
        )
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch_y)
        return loss.mean(), model_state

    step = eqx.filter_jit(
        axft.make_finetune_update_step(loss_fn, bundle, pass_quantization_key=True)
    )
    params = plan.trainable
    state = axft.init_finetune_step_state(bundle, params)
    losses = []
    for _ in range(8):
        params, state, info = step(params, state, plan.frozen, images, targets)
        assert bool(info.update_applied)
        losses.append(float(info.value))
    assert losses[-1] < losses[0]


@pytest.mark.integration
@pytest.mark.parametrize("mode", ("full_muon", "full_prism", "lora_muon"))
def test_meristax_compute_linear_muon_prism_and_rng_quantization_stream(mode):
    pytest.importorskip("lignax")
    lc = pytest.importorskip("lignax.compute")
    mxq = pytest.importorskip("meristax.quantize")
    mxvm = pytest.importorskip("meristax.vision.models")
    optax = pytest.importorskip("optax")

    import auxinax as ax

    model = mxvm.VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=4,
        key=jax.random.key(0),
    )
    plan_c = mxq.compute_plan(
        model, lc.presets.nvfp4, min_in_features=16, min_out_features=16
    )
    comp_model = mxq.prepare_compute(model, plan_c, backend="emulated")
    if mode == "lora_muon":
        comp_model = mxft.apply_lora(
            comp_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jax.random.key(9)
        )
        trainable_spec = mxft.TrainableSpec(mode="peft", method_name="lora")
    else:
        trainable_spec = mxft.TrainableSpec(mode="full")

    plan = mxft.prepare_finetune(comp_model, trainable=trainable_spec)

    # Structural _auxinax_layer_kind routes ComputeLinear weights cleanly.
    conv_spec = ax.equinox_convolution_spec(plan.trainable, mode="fourier")
    prism_spec = ax.get_equinox_prism_spec(plan.trainable)
    if mode == "lora_muon":
        assert conv_spec.blocks[0].blocks[0].attn.qkv.base.weight is None
        assert prism_spec.blocks[0].blocks[0].attn.qkv.base.weight is None
        assert conv_spec.blocks[0].blocks[0].mlp.fc1.weight is None
        assert prism_spec.blocks[0].blocks[0].mlp.fc1.weight is None
    else:
        assert conv_spec.blocks[0].blocks[
            0
        ].mlp.fc1.weight == ax.MatrixDimensionNumbers(1, 0)
        assert prism_spec.blocks[0].blocks[
            0
        ].mlp.fc1.weight == ax.MatrixDimensionNumbers(1, 0)

    method = axft.PrismConfig() if mode == "full_prism" else axft.MuonConfig()
    recipe = (
        axft.lora_adamw(total_steps=6, base_lr=1e-3)
        if mode == "lora_muon"
        else axft.full_ft_adamw(total_steps=6, base_lr=1e-3)
    )
    bundle = axft.compile_optimizer(
        plan,
        recipe=recipe,
        method=method,
        convolution_spec="fourier",
    )

    images = jax.random.normal(jax.random.key(1), (4, 3, 16, 16), dtype=jnp.float32)
    targets = jnp.arange(4) % 4

    def loss_fn(m, model_state, forward_key, batch_x, batch_y, *, quantization_key):
        del forward_key
        bound = mxq.bind_compute_keys(m, quantization_key)
        logits = jax.vmap(lambda img: bound(img, inference=True))(batch_x)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch_y)
        return loss.mean(), model_state

    step = eqx.filter_jit(
        axft.make_finetune_update_step(loss_fn, bundle, pass_quantization_key=True)
    )
    params = plan.trainable
    state = axft.init_finetune_step_state(bundle, params)
    for _ in range(4):
        params, state, info = step(params, state, plan.frozen, images, targets)
        assert bool(info.update_applied)
        assert jnp.isfinite(info.value)
