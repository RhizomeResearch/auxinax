"""Flora window semantics and storage across the two public accumulation paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax as ax
import auxinax.finetune as ft
from tests.finetune.helpers import ARRAY_LIMITS, TinyGroup, TinyPlan


@pytest.mark.parametrize("shape", ((8, 4), (4, 8)))
@pytest.mark.parametrize("weighted", (True, False))
def test_flora_window_reconstructs_projected_sum_after_checkpoint(
    shape, weighted, tmp_path
):
    p = {"w": jnp.ones(shape)}
    plan = TinyPlan(p, {"w": "g"}, {"g": TinyGroup("g", "weight", None, 1.0, False)})
    config = ft.AccumulationConfig(
        steps=2, flora_rank=2, flora_min_dim=2, flora_seed=19
    )
    opts = {
        "optimizer": ft.OptimizerConfig(base_lr=0.1, weight_decay=0),
        "schedule": ft.ScheduleConfig(kind="constant", total_steps=4),
        "gradient_policy": ft.GradientPolicy(clip_global_norm=None),
    }
    bundle = ft.compile_optimizer(
        plan, accumulation=None if weighted else config, **opts
    )
    state = bundle.init(p)
    grads = [jax.random.normal(jax.random.PRNGKey(i), shape) for i in range(4)]
    if weighted:

        def loss(w, g, n):
            return ft.LossBundle(jnp.sum(w["w"] * g), n, {}, {}, None)

        step = jax.jit(
            ft.make_accumulating_loss_bundle_update_step(
                loss, bundle, accumulation=config
            )
        )
        acc = ft.init_accumulation_state(p, config)
    else:
        step = jax.jit(bundle.update)
        acc = None
    oracle = ft.compile_optimizer(plan, **opts)
    ref = p
    ref_state = oracle.init(ref)
    window_key = jax.random.PRNGKey(19)
    for i, g in enumerate(grads):
        if weighted:
            p, state, acc, info = step(
                p, state, acc, g, jnp.asarray(1.0 if i % 2 == 0 else 3.0)
            )
            assert bool(info.update_applied) == bool(i % 2)
            buffer = acc.grad_numerator
        else:
            delta, state = step({"w": g}, state, p)
            p = ax.apply_updates(p, delta, stochastic=False)
            buffer = state.acc_grads
        assert buffer.data["w"].size == 2 * max(shape)
        if i == 0:
            ckpt = ft.make_state_checkpoint(
                bundle, state, model_checkpoint_id="m", accumulation=acc
            )
            path = tmp_path / "flora.axarr"
            ft.save_array_state_checkpoint(path, ckpt, limits=ARRAY_LIMITS)
            template = ft.make_state_checkpoint(
                bundle,
                bundle.init(p),
                model_checkpoint_id="m",
                accumulation=ft.init_accumulation_state(p, config)
                if weighted
                else None,
            )
            restored = ft.load_array_state_checkpoint(
                path,
                bundle,
                template=template,
                model_checkpoint_id="m",
                limits=ARRAY_LIMITS,
            )
            state, acc = restored.state, restored.accumulation
        if i % 2:
            avg = (grads[i - 1] + g) / (4 if weighted else 2)
            key = jax.random.split(window_key, 1)[0]
            m, n = shape
            if m >= n:
                basis = jax.random.normal(key, (n, 2)) / 2**0.5
                restored = (avg @ basis) @ basis.T
            else:
                basis = jax.random.normal(key, (2, m)) / 2**0.5
                restored = basis.T @ (basis @ avg)
            update, ref_state = oracle.update({"w": restored}, ref_state, ref)
            ref = ax.apply_updates(ref, update, stochastic=False)
            window_key = jax.random.split(window_key)[0]
        np.testing.assert_allclose(p["w"], ref["w"], rtol=3e-6, atol=2e-6)
