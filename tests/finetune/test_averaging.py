import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax.finetune as axft
from auxinax import apply_updates
from auxinax.finetune.averaging import make_averaging_eval_fn, wrap_with_averaging

from .helpers import ones_like_trainable, tiny_plan


@pytest.mark.parametrize(
    "family",
    [
        "adamw",
        "adamw8",
        "galore_adamw",
        "apollo_adamw",
        "schedule_free_adam",
        "hybrid_aurora_adam",
        "hybrid_prism_adam",
        "hybrid_kron_adam",
        "muon_adam",
    ],
)
@pytest.mark.parametrize("clip", [None, 0.5])
def test_compilers_preserve_accumulation_guards_and_eval_views(family, clip):
    plan = tiny_plan()
    kwargs = {}
    if family == "galore_adamw":
        kwargs["galore"] = axft.GaLoreConfig(rank=1, min_matrix_size=0)
    if family == "apollo_adamw":
        kwargs["apollo"] = axft.APOLLOConfig(rank=1)
    bundle = getattr(axft, f"{family}_from_plan")(
        plan,
        total_steps=8,
        clip_global_norm=clip,
        accumulation_steps=2,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
        swa=axft.SWAConfig(enabled=True, start_step=1),
        **kwargs,
    )
    params = plan.trainable
    state = bundle.init(params)
    update = jax.jit(bundle.update)
    grads = ones_like_trainable(params)
    expected_count = 0
    for _ in range(2):
        for microstep in range(2):
            updates, state = update(grads, state, params)
            params = apply_updates(params, updates, stochastic=False)
            if microstep == 1:
                expected_count += 1
            assert state.ema_count == expected_count
            assert state.swa_count == expected_count
    assert bundle.default_eval_view == "ema"
    assert bundle.eval_views[-2:] == ("ema", "swa")
    for view in bundle.eval_views:
        assert all(
            jnp.all(jnp.isfinite(a))
            for a in jax.tree.leaves(bundle.eval_params(params, state, view=view))
        )
    before = params
    nonfinite_grads = jax.tree.map(lambda a: a * jnp.inf, grads)
    for _ in range(2):
        updates, state = update(nonfinite_grads, state, params)
        params = apply_updates(params, updates, stochastic=False)
    for actual, previous in zip(
        jax.tree.leaves(params), jax.tree.leaves(before), strict=True
    ):
        assert jnp.array_equal(actual, previous)


def test_adamw_eval_params_identity_without_averaging():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
    )

    assert bundle.eval_params(plan.trainable) is plan.trainable
    with pytest.raises(ValueError, match="unknown eval params view"):
        bundle.eval_params(plan.trainable, view="ema")


def test_ema_view_updates_after_optimizer_step():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
    )
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(
        ones_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )
    params = apply_updates(plan.trainable, updates, stochastic=False)
    ema_params = bundle.eval_params(params, state, view="ema")

    assert bundle.default_eval_view == "ema"
    assert "ema" in bundle.eval_views
    assert not jnp.allclose(ema_params["head"]["w"], params["head"]["w"])
    assert not jnp.allclose(ema_params["head"]["w"], plan.trainable["head"]["w"])
    assert bundle.manifest()["ema"]["enabled"] is True


@pytest.mark.parametrize("decay", [0.0, 0.9999, 1 - 1e-10])
def test_debiased_ema_and_swa_preserve_complex_components(decay):
    ema = axft.EMAConfig(enabled=True, decay=decay, debias=True)
    swa = axft.SWAConfig(enabled=True, start_step=1)
    tx = wrap_with_averaging(optax.set_to_zero(), ema=ema, swa=swa, total_steps=2)
    evaluate = make_averaging_eval_fn(ema=ema, swa=swa)
    assert evaluate is not None
    samples = (1 + 4j, 2 - 1j)
    state = tx.init(jnp.complex64(0))
    update = jax.jit(tx.update)
    for count, value in enumerate(samples, 1):
        p = jnp.complex64(value)
        _, state = update(jnp.zeros_like(p), state, p)
        expected = np.average(
            samples[:count], weights=decay ** np.arange(count - 1, -1, -1)
        )
        np.testing.assert_allclose(evaluate(p, state, "ema"), expected, rtol=2e-6)
        np.testing.assert_allclose(evaluate(p, state, "swa"), np.mean(samples[:count]))


def test_fp16_averages_compute_from_the_full_observation_before_casting():
    ema = axft.EMAConfig(enabled=True, decay=0.5, state_dtype=jnp.float16)
    swa = axft.SWAConfig(enabled=True, start_step=1, state_dtype=jnp.float16)
    tx = wrap_with_averaging(optax.set_to_zero(), ema=ema, swa=swa, total_steps=2)
    state = tx.init(jnp.float32(0))
    update = jax.jit(tx.update)
    _, state = update(jnp.float32(0), state, jnp.float32(60000))
    _, state = update(jnp.float32(0), state, jnp.float32(-60001))
    assert state.swa_params.dtype == state.ema_params.dtype == jnp.float16
    assert float(state.swa_params) == -0.5
    assert float(state.ema_params) == float(np.float16(-15000.5))


def test_swa_view_starts_at_resolved_fraction():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=4,
        schedule="constant",
        clip_global_norm=None,
        swa=axft.SWAConfig(enabled=True, start_fraction=0.5),
    )
    state = bundle.init(plan.trainable)
    params = plan.trainable
    grads = ones_like_trainable(params)

    updates, state = bundle.update(grads, state, params)
    params = apply_updates(params, updates, stochastic=False)
    with pytest.raises(ValueError, match="no recorded averages"):
        bundle.eval_params(params, state, view="swa")

    updates, state = bundle.update(grads, state, params)
    params = apply_updates(params, updates, stochastic=False)
    swa_params = bundle.eval_params(params, state, view="swa")

    assert "swa" in bundle.eval_views
    assert not jnp.allclose(swa_params["head"]["w"], plan.trainable["head"]["w"])


@pytest.mark.parametrize(
    "family",
    [
        "adamw",
        "adamw8",
        "galore_adamw",
        "apollo_adamw",
        "schedule_free_adam",
        "hybrid_aurora_adam",
        "hybrid_prism_adam",
        "hybrid_kron_adam",
        "muon_adam",
    ],
)
def test_swa_start_fraction_counts_updates_not_schedule_intervals(family):
    plan = tiny_plan()
    kwargs = {}
    if family == "galore_adamw":
        kwargs["galore"] = axft.GaLoreConfig(rank=1, min_matrix_size=0)
    if family == "apollo_adamw":
        kwargs["apollo"] = axft.APOLLOConfig(rank=1)
    # Two intervals of three updates: half of the six-update run starts SWA at
    # update 3, so updates 3 through 6 are averaged.
    bundle = getattr(axft, f"{family}_from_plan")(
        plan,
        total_steps=2,
        schedule=axft.ScheduleConfig(kind="constant", steps_per_interval=3),
        clip_global_norm=None,
        swa=axft.SWAConfig(enabled=True, start_fraction=0.5),
        **kwargs,
    )
    params = plan.trainable
    state = bundle.init(params)
    update = jax.jit(bundle.update)
    grads = ones_like_trainable(params)
    for _ in range(6):
        updates, state = update(grads, state, params)
        params = apply_updates(params, updates, stochastic=False)

    assert bundle.report.total_steps == 6
    assert int(state.swa_count) == 4


def test_averaging_does_not_advance_on_withheld_accumulation_microstep():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        accumulation_steps=2,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
    )
    state = bundle.init(plan.trainable)
    grads = ones_like_trainable(plan.trainable)

    updates, state = bundle.update(grads, state, plan.trainable)
    params = apply_updates(plan.trainable, updates, stochastic=False)
    assert state.ema_count == 0
    with pytest.raises(ValueError, match="no recorded averages"):
        bundle.eval_params(params, state, view="ema")

    updates, state = bundle.update(grads, state, params)
    params = apply_updates(params, updates, stochastic=False)
    assert state.ema_count == 1
    assert not jnp.allclose(
        bundle.eval_params(params, state, view="ema")["head"]["w"],
        plan.trainable["head"]["w"],
    )


def test_schedule_free_keeps_named_eval_views_with_ema():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
        ema=axft.EMAConfig(enabled=True, decay=0.5),
    )
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(
        ones_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )
    params = apply_updates(plan.trainable, updates, stochastic=False)

    assert bundle.default_eval_view == "ema"
    assert {"optimizer", "schedule_free", "ema"} <= set(bundle.eval_views)
    assert bundle.manifest()["ema"]["source_view"] == "schedule_free_eval"
    assert (
        bundle.eval_params(params, state, view="schedule_free")["head"]["w"].shape
        == params["head"]["w"].shape
    )
    assert (
        bundle.eval_params(params, state, view="ema")["head"]["w"].shape
        == params["head"]["w"].shape
    )


def test_schedule_free_ema_defaults_to_schedule_free_eval_source():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
        ema=axft.EMAConfig(enabled=True, decay=0.0),
    )
    state = bundle.init(plan.trainable)
    params = plan.trainable
    for _ in range(2):
        updates, state = bundle.update(
            ones_like_trainable(params),
            state,
            params,
        )
        params = apply_updates(params, updates, stochastic=False)
    schedule_free_params = bundle.eval_params(params, state, view="schedule_free")
    ema_params = bundle.eval_params(params, state, view="ema")

    assert jnp.allclose(ema_params["head"]["w"], schedule_free_params["head"]["w"])
    assert float(jnp.max(jnp.abs(ema_params["head"]["w"] - params["head"]["w"]))) > 0.0


def test_schedule_free_ema_can_use_optimizer_source_explicitly():
    plan = tiny_plan()
    bundle = axft.schedule_free_adam_from_plan(
        plan,
        total_steps=10,
        schedule="wsd",
        clip_global_norm=None,
        ema=axft.EMAConfig(enabled=True, decay=0.0, source_view="optimizer"),
    )
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(
        ones_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )
    params = apply_updates(plan.trainable, updates, stochastic=False)
    ema_params = bundle.eval_params(params, state, view="ema")

    assert bundle.manifest()["ema"]["source_view"] == "optimizer"
    assert jnp.allclose(ema_params["head"]["w"], params["head"]["w"])


def test_adamw_rejects_schedule_free_averaging_source():
    plan = tiny_plan()

    with pytest.raises(ValueError, match="schedule_free_eval averaging requires"):
        axft.adamw_from_plan(
            plan,
            total_steps=10,
            schedule="constant",
            clip_global_norm=None,
            ema=axft.EMAConfig(enabled=True, source_view="schedule_free_eval"),
        )


def test_ema_tag_filters_average_included_groups_only():
    plan = tiny_plan()
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=10,
        schedule="constant",
        clip_global_norm=None,
        ema=axft.EMAConfig(enabled=True, decay=0.5, include_tags=("head",)),
    )
    state = bundle.init(plan.trainable)
    updates, state = bundle.update(
        ones_like_trainable(plan.trainable),
        state,
        plan.trainable,
    )
    params = apply_updates(plan.trainable, updates, stochastic=False)
    ema_params = bundle.eval_params(params, state, view="ema")

    assert not jnp.allclose(ema_params["head"]["w"], params["head"]["w"])
    assert jnp.allclose(
        ema_params["blocks"][0]["w"],
        params["blocks"][0]["w"],
    )
