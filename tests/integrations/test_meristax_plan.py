from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.finetune as mxft
import meristax.finetune.vision as mxftv
import pytest

import auxinax.finetune as axft
from auxinax import apply_updates
from auxinax.integrations import meristax
from tests.finetune.helpers import ARRAY_LIMITS, fingerprint_process, tiny_plan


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


@pytest.mark.parametrize("kind", ["lora_pro", "lora_fa"])
def test_adapter_method_binds_real_factors_and_gradient_ownership(kind):
    import equinox as eqx

    model = eqx.nn.MLP(4, 2, 4, 0, key=jax.random.key(42))
    target = mxft.TargetSpec(predicate=mxft.is_linear)
    if kind == "lora_fa":
        model = mxft.apply_lora_fa(
            model, mxft.LoRAFAConfig(target=target, rank=2), key=jax.random.key(0)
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
        assert method.gradient_input == "corrected"
    bundle = meristax.from_meristax_plan(plan, method=method)
    grad = eqx.filter_grad(lambda p: jnp.sum(plan.combine(p)(jnp.arange(4.0))))(
        plan.trainable
    )
    updates, _ = jax.jit(bundle.update)(
        grad, bundle.init(plan.trainable), plan.trainable
    )
    assert any(jnp.any(u != 0) for u in jax.tree.leaves(updates))


@pytest.mark.integration
def test_meristax_qat_e2eqp_and_qlora_plans_integrate_end_to_end():
    import optax

    lignax = pytest.importorskip("lignax")
    mxq = pytest.importorskip("meristax.quantize")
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
    qat_model = lignax.prepare(
        model, mxq.weight_plan(model, lsq_plus, min_in_features=16)
    )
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

    def qat_loss(m, model_state, forward_key, batch_x, batch_y, *, quantization_key):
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

    step = eqx.filter_jit(
        axft.make_finetune_update_step(
            qat_loss, muon_bundle, pass_quantization_key=True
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

    # QLoRA + LoRA-Pro compiles and produces finite updates over a frozen QArray base.
    nf4 = lignax.presets.make_nf4(block_size=16)
    q_model = lignax.convert(
        lignax.prepare(model, mxq.weight_plan(model, nf4, min_in_features=16))
    )
    qlora = mxft.apply_lora(
        q_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jax.random.key(2)
    )
    qlora_plan = mxft.prepare_finetune(
        qlora, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
    )
    lp_method = meristax.adapter_method_from_plan(qlora_plan, "lora_pro")
    lp_bundle = meristax.from_meristax_plan(qlora_plan, method=lp_method)
    lp_state = lp_bundle.init(qlora_plan.trainable)
    assert lp_bundle.report.estimated_state_bytes > 0
    assert lp_state is not None

    state = axft.init_finetune_step_state(lp_bundle, qlora_plan.trainable)
    frozen = qlora_plan.frozen
    dynamic_inputs = (qlora_plan.trainable, state, frozen, images, targets)
    dynamic = axft.make_finetune_update_step(
        qat_loss, lp_bundle, pass_quantization_key=True
    )
    traced, _, _ = eqx.filter_make_jaxpr(dynamic)(*dynamic_inputs)
    captured = {id(x) for x in traced.consts}
    assert not any(
        id(x) in captured for x in jax.tree.leaves(frozen) if eqx.is_array(x)
    )
    params, _, info = eqx.filter_jit(dynamic)(*dynamic_inputs)

    def objective(trainable):
        return qat_loss(
            qlora_plan.combine(trainable),
            None,
            None,
            images,
            targets,
            quantization_key=info.quantization_key,
        )[0]

    value, grads = eqx.filter_jit(eqx.filter_value_and_grad(objective))(
        qlora_plan.trainable
    )
    updates, _ = lp_bundle.update(grads, lp_state, qlora_plan.trainable)
    expected = lp_bundle.apply_updates(qlora_plan.trainable, updates, stochastic=False)
    assert bool(info.update_applied)
    assert jnp.allclose(info.value, value)
    for actual, ref in zip(
        jax.tree.leaves(params), jax.tree.leaves(expected), strict=True
    ):
        assert jnp.allclose(actual, ref, rtol=1e-5, atol=1e-6)
