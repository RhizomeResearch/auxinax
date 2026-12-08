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
    parameters = pytest.importorskip("meristax.core.parameters")

    assert axft.DEFAULT_NO_DECAY_TAGS == parameters.DEFAULT_NO_DECAY_TAGS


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
