"""Flora window semantics and storage across the two public accumulation paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax as ax
import auxinax.training as axt
from auxinax.training import flora
from tests.training.helpers import ARRAY_LIMITS, TinyGroup, TinyPlan


@pytest.mark.parametrize("shape", ((8, 4), (4, 8)))
@pytest.mark.parametrize("weighted", (True, False))
def test_flora_window_reconstructs_projected_sum_after_checkpoint(
    shape, weighted, tmp_path
):
    p = {"w": jnp.ones(shape)}
    plan = TinyPlan(p, {"w": "g"}, {"g": TinyGroup("g", "weight", None, 1.0, False)})
    config = axt.AccumulationConfig(
        steps=2, flora_rank=2, flora_min_dim=2, flora_seed=19
    )
    opts = {
        "optimizer": axt.OptimizerConfig(base_lr=0.1, weight_decay=0),
        "schedule": axt.ScheduleConfig(kind="constant", total_steps=4),
        "gradient_policy": axt.GradientPolicy(clip_global_norm=None),
    }
    bundle = axt.compile_optimizer(
        plan, accumulation=None if weighted else config, **opts
    )
    state = bundle.init(p)
    grads = [jax.random.normal(jax.random.PRNGKey(i), shape) for i in range(4)]
    if weighted:

        def loss(w, g, n):
            return axt.LossBundle(jnp.sum(w["w"] * g), n, {}, {}, None)

        step = jax.jit(
            axt.make_accumulating_loss_bundle_update_step(
                loss, bundle, accumulation=config
            )
        )
        acc = axt.init_accumulation_state(p, config)
    else:
        step = jax.jit(bundle.update)
        acc = None
    oracle = axt.compile_optimizer(plan, **opts)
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
            ckpt = axt.make_state_checkpoint(
                bundle, state, model_checkpoint_id="m", accumulation=acc
            )
            path = tmp_path / "flora.axarr"
            axt.save_array_state_checkpoint(path, ckpt, limits=ARRAY_LIMITS)
            template = axt.make_state_checkpoint(
                bundle,
                bundle.init(p),
                model_checkpoint_id="m",
                accumulation=axt.init_accumulation_state(p, config)
                if weighted
                else None,
            )
            restored = axt.load_array_state_checkpoint(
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


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg", "unsafe_rbg"])
def test_flora_projection_keys_follow_eligible_leaves(impl):
    config = axt.AccumulationConfig(
        steps=2, flora_rank=2, flora_min_dim=2, flora_seed=13
    )
    grads = (jnp.eye(4), None, jnp.ones(4), jnp.eye(4))
    with jax.default_prng_impl(impl):
        empty = flora.init_buffer(grads, config)
    # A resumed window must use its recorded stream even when the process
    # default or the previous call to the same compiled function differs.
    seed = jax.random.key(config.flora_seed, impl=impl)
    projected = jax.jit(flora.accumulate)(empty, grads)
    for i, key in zip((0, 3), jax.random.split(seed), strict=True):
        expected = jax.random.normal(key, (4, 2)) / np.sqrt(2.0)
        np.testing.assert_allclose(projected.data[i], expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(projected.data[2], grads[2])
    assert projected.data[1] is None


def test_flora_uses_the_initialized_layout_when_gradient_dtypes_differ():
    import optax

    config = axt.AccumulationConfig(steps=2, flora_rank=2, flora_min_dim=2)
    params = (jnp.eye(4), jnp.eye(4, dtype=jnp.complex64), jnp.eye(4))
    excluded = (False, False, True)
    tx = flora.flora_multisteps(optax.identity(), config, exclude_mask=excluded)
    with jax.enable_x64():
        grads = tuple(jnp.eye(4, dtype=jnp.float64) for _ in params)
        update = jax.jit(tx.update)
        _, state = update(grads, tx.init(params))
        delta, _ = update(grads, state)
    assert tuple(x.dtype for x in delta) == (jnp.float32, jnp.complex64, jnp.float32)
    for x in delta[1:]:
        np.testing.assert_array_equal(x, np.eye(4))


def test_external_flora_rejects_a_sketch_for_an_excluded_leaf():
    config = axt.AccumulationConfig(steps=2, flora_rank=2, flora_min_dim=2)
    grads = {"scale": jnp.eye(4)}
    buffer = flora.init_buffer(grads, config)
    with pytest.raises(ValueError, match="init_accumulation_state"):
        flora.accumulate(buffer, grads, exclude_mask={"scale": True})


@pytest.mark.parametrize("rank", [None, 1])
def test_external_window_configuration_is_checked_on_step_and_restore(rank, tmp_path):
    from dataclasses import replace

    p = {"w": jnp.ones((4, 4))}
    plan = TinyPlan(p, {"w": "g"}, {"g": TinyGroup("g", "weight", None, 1.0, False)})
    bundle = axt.compile_optimizer(plan, total_steps=8)
    two = axt.AccumulationConfig(steps=2, flora_rank=rank, flora_min_dim=2)
    four = replace(two, steps=4)

    def loss(p):
        return axt.LossBundle(
            p["w"].sum(),
            jnp.asarray(1.0),
            {"count": jnp.uint8(200)},
            {"count": jnp.uint8(1)},
            None,
        )

    state = bundle.init(p)
    template = jax.eval_shape(loss, p)
    empty = axt.init_accumulation_state(p, two, loss_template=template)
    step = jax.jit(
        axt.make_accumulating_loss_bundle_update_step(loss, bundle, accumulation=two)
    )
    with pytest.raises(ValueError, match="accumulation config"):
        step(p, state, axt.init_accumulation_state(p, four))
    _, _, pending, _ = step(p, state, empty)

    def checkpoint(window):
        return axt.make_state_checkpoint(
            bundle, state, model_checkpoint_id="m", accumulation=window
        )

    ckpt = checkpoint(pending)
    path = tmp_path / "window"
    axt.save_array_state_checkpoint(path, ckpt, limits=ARRAY_LIMITS)
    with pytest.raises(axt.OptimizerStateRestoreError, match="accumulation config"):
        axt.load_array_state_checkpoint(
            path,
            bundle,
            template=checkpoint(
                axt.init_accumulation_state(p, four, loss_template=template)
            ),
            model_checkpoint_id="m",
            limits=ARRAY_LIMITS,
        )

    def load(template_window):
        return axt.load_array_state_checkpoint(
            path,
            bundle,
            template=checkpoint(template_window),
            model_checkpoint_id="m",
            limits=ARRAY_LIMITS,
        )

    restored = load(empty)
    assert int(restored.accumulation.metric_sums["count"]) == 200
    _, _, _, info = step(p, state, restored.accumulation)
    assert float(info.loss_bundle.metrics_sums["count"]) == 200.0
    assert bool(info.update_applied)

    for window in (empty, pending):
        legacy = checkpoint(replace(window, config=None))
        axt.save_array_state_checkpoint(path, legacy, limits=ARRAY_LIMITS)
        if window is empty:
            # The placeholder's count cannot tell the reader whether a stored window is empty.
            restored = load(pending)
            assert int(restored.accumulation.microsteps_in_window) == 0
            assert restored.accumulation.config == two
            step(p, state, restored.accumulation)
        else:
            with pytest.raises(
                axt.OptimizerStateRestoreError, match="missing its config"
            ):
                load(empty)
