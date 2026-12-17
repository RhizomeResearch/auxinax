"""Replay the NVLabs DoRA layer through a real Meristax trainable plan."""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.finetune as mxft
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import auxinax as ax


@pytest.mark.integration
@pytest.mark.parametrize("mode", ("detached", "full"))
@pytest.mark.parametrize("norm_impl", ("factored", "dense"))
@pytest.mark.parametrize("dtype", (jnp.bfloat16, jnp.float32))
def test_dora_replays_forward_gradients_optimizer_step_and_merge(
    mode, norm_impl, dtype
):
    trace = json.loads((Path(__file__).parents[1] / "reference/dora.json").read_text())
    expected = trace[mode]
    mesh = Mesh(np.array(jax.devices()[:2]), ("rows",))
    rows = NamedSharding(mesh, P("rows"))
    replicated = NamedSharding(mesh, P())

    def load(name, placement):
        return jax.device_put(jnp.asarray(trace[name], dtype=dtype), placement)

    key = jax.random.PRNGKey(0)
    base = eqx.nn.Linear(3, 4, key=key)
    base = eqx.tree_at(
        lambda m: (m.weight, m.bias), base, (load("weight", rows), load("bias", rows))
    )
    layer = mxft.apply_dora(
        base,
        mxft.DoRAConfig(
            rank=2,
            alpha=3.0,
            norm_gradient=mode,
            norm_impl=norm_impl,
            target=mxft.TargetSpec(include=("weight",)),
        ),
        key=key,
    )
    factors = lambda m: (m.lora_A, m.lora_B, m.magnitude)
    layer = eqx.tree_at(
        factors,
        layer,
        (load("A", replicated), load("B", rows), load("magnitude", rows)),
    )
    plan = mxft.prepare_finetune(
        layer, trainable=mxft.TrainableSpec(mode="peft", method_name="dora")
    )
    x = load("x", replicated)
    cotangent = load("cotangent", replicated)

    def loss(trainable):
        pred = jax.vmap(plan.combine(trainable))(x)
        return jnp.sum(pred * cotangent), pred

    (_, pred), grads = jax.jit(jax.value_and_grad(loss, has_aux=True))(plan.trainable)
    tx = ax.adamw(0.03, weight_decay=0.01)
    updates, _ = jax.jit(tx.update)(grads, tx.init(plan.trainable), plan.trainable)
    updated = ax.apply_updates(plan.trainable, updates, stochastic=False)
    folded = mxft.merge_dora(plan.combine(updated))
    atol = 0.012 if dtype == jnp.bfloat16 else 1e-6

    def compare(value, reference):
        np.testing.assert_allclose(
            value.astype(jnp.float32), reference, atol=atol, rtol=atol
        )

    compare(pred, expected["pred"])
    for actual, ref in zip(factors(grads), expected["grads"], strict=True):
        compare(actual, ref)
    for actual, ref in zip(factors(updated), expected["updated"], strict=True):
        compare(actual, ref)
    compare(folded.weight, expected["merged"])
    compare(jax.vmap(folded)(x), expected["folded"])
    assert updated.lora_B.sharding.is_equivalent_to(rows, 2)


@pytest.mark.integration
@pytest.mark.parametrize("use_qarray", (False, True))
def test_dora_compute_linear_and_qdora_optimizer_step(use_qarray):
    lignax = pytest.importorskip("lignax")
    lc = pytest.importorskip("lignax.compute")
    mxq = pytest.importorskip("meristax.quantize")

    key = jax.random.PRNGKey(10)
    base = eqx.nn.Linear(32, 32, use_bias=True, key=key)
    base = eqx.tree_at(
        lambda m: (m.weight, m.bias),
        base,
        (base.weight.astype(jnp.bfloat16), base.bias.astype(jnp.bfloat16)),
    )
    if use_qarray:
        q_w = lignax.quantize(
            base.weight, lignax.presets.nvfp4_2d, compute_dtype=jnp.bfloat16
        )
        comp = mxq.ComputeLinear(
            q_w, base.bias, policy=lc.presets.nvfp4, backend="emulated"
        )
    else:
        comp = mxq.ComputeLinear.from_linear(
            base, lc.presets.fp8_rowwise, backend="emulated"
        )

    layer = mxft.apply_dora(
        comp,
        mxft.DoRAConfig(
            rank=4,
            alpha=8.0,
            target=mxft.TargetSpec(include=("weight",)),
        ),
        key=jax.random.PRNGKey(11),
    )
    plan = mxft.prepare_finetune(
        layer, trainable=mxft.TrainableSpec(mode="peft", method_name="dora")
    )
    x = jax.random.normal(jax.random.PRNGKey(12), (4, 32), dtype=jnp.bfloat16)

    def loss_fn(trainable):
        bound = mxq.bind_compute_keys(plan.combine(trainable), jax.random.PRNGKey(13))
        y = bound(x, inference=True)
        return jnp.mean(y.astype(jnp.float32) ** 2)

    val, grads = jax.jit(jax.value_and_grad(loss_fn))(plan.trainable)
    assert jnp.isfinite(val)
    tx = ax.adamw(1e-2, weight_decay=0.01)
    updates, _ = jax.jit(tx.update)(grads, tx.init(plan.trainable), plan.trainable)
    updated = ax.apply_updates(plan.trainable, updates, stochastic=False)
    for leaf in jax.tree.leaves(updated):
        assert bool(jnp.all(jnp.isfinite(leaf)))
