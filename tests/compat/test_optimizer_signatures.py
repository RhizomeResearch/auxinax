import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import auxinax
import auxinax.finetune as axft
import auxinax.finetune.builders as builders_module
import auxinax.optim.adam as adam_module
import auxinax.optim.adam8 as adam8_module
import auxinax.optim.aurora as aurora_module
import auxinax.optim.hyperball as hyperball_module
import auxinax.optim.muon as muon_module
import auxinax.optim.normuon as normuon_module
import auxinax.optim.pion as pion_module
import auxinax.optim.prism as prism_module
import auxinax.optim.psgd as psgd_module
import auxinax.optim.rmnp as rmnp_module
import auxinax.optim.soda as soda_module
import auxinax.optim.trasmuon as trasmuon_module
import auxinax.schedules.schedulefree as schedulefree_module

HYBRID_PLAN_PARAMETERS = (
    "plan",
    "total_steps",
    "base_lr",
    "schedule",
    "weight_decay",
    "clip_global_norm",
    "accumulation_steps",
    "moment_dtype",
    "axis_name",
    "ema",
    "swa",
)


@pytest.mark.parametrize(
    "function",
    (
        auxinax.scale_by_kron,
        auxinax.kron,
        auxinax.kron_hyperball,
        auxinax.soda_kron,
        auxinax.schedule_free_kron,
    ),
)
def test_kron_default_schedule_preserves_annealing(function):
    schedule = (
        inspect.signature(function)
        .parameters["preconditioner_update_probability"]
        .default
    )
    assert callable(schedule)
    steps = jnp.asarray([0, 500, 1000, 5000])
    expected = np.clip(np.exp(-0.001 * (np.asarray(steps) - 500)), 0.03, 1.0)
    for evaluate in (schedule, jax.jit(schedule)):
        np.testing.assert_allclose(evaluate(steps), expected, rtol=1e-6)


def test_key_defaults_are_not_jax_arrays():
    modules = (
        adam_module,
        adam8_module,
        aurora_module,
        builders_module,
        hyperball_module,
        muon_module,
        normuon_module,
        pion_module,
        prism_module,
        psgd_module,
        rmnp_module,
        schedulefree_module,
        soda_module,
        trasmuon_module,
    )

    for module in modules:
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if not fn.__module__.startswith("auxinax."):
                continue
            parameter = inspect.signature(fn).parameters.get("key")
            if parameter is None or parameter.default is inspect.Parameter.empty:
                continue
            assert not isinstance(parameter.default, jax.Array), (
                f"{module.__name__}.{name} captures a JAX array as its key default"
            )


@pytest.mark.parametrize(
    "function, required_parameters",
    [
        pytest.param(
            auxinax.adamw,
            (
                "learning_rate",
                "b1",
                "b2",
                "eps",
                "mu_dtype",
                "weight_decay",
                "weight_decay_mask",
                "axis_name",
            ),
            id="auxinax.adamw",
        ),
        pytest.param(
            auxinax.adamw8,
            (
                "learning_rate",
                "b1",
                "b2",
                "eps",
                "weight_decay",
                "block_size",
                "min_size",
                "scale_dtype",
                "fallback_dtype",
                "stochastic_rounding",
                "caution",
                "partition_axis_names",
            ),
            id="auxinax.adamw8",
        ),
        pytest.param(
            auxinax.scale_by_adam,
            (
                "b1",
                "b2",
                "eps",
                "eps_root",
                "mu_dtype",
                "leaf_storage",
            ),
            id="auxinax.scale_by_adam",
        ),
        pytest.param(
            axft.adamw_from_plan,
            (
                "plan",
                "total_steps",
                "base_lr",
                "schedule",
                "weight_decay",
                "clip_global_norm",
                "accumulation_steps",
                "moment_dtype",
                "lora_b_lr_ratio",
                "axis_name",
                "ema",
                "swa",
            ),
            id="axft.adamw_from_plan",
        ),
        pytest.param(
            axft.adamw8_from_plan,
            (
                "plan",
                "total_steps",
                "base_lr",
                "schedule",
                "weight_decay",
                "clip_global_norm",
                "accumulation_steps",
                "lora_b_lr_ratio",
                "axis_name",
                "state_quantization",
                "ema",
                "swa",
            ),
            id="axft.adamw8_from_plan",
        ),
        pytest.param(
            axft.schedule_free_adam_from_plan,
            (
                "plan",
                "total_steps",
                "base_lr",
                "schedule",
                "weight_decay",
                "clip_global_norm",
                "accumulation_steps",
                "moment_dtype",
                "state_dtype",
                "lora_b_lr_ratio",
                "axis_name",
                "weighting_mode",
                "sf_b1",
                "schedule_free_plus",
                "ema",
                "swa",
            ),
            id="axft.schedule_free_adam_from_plan",
        ),
        pytest.param(
            axft.hybrid_aurora_adam_from_plan,
            HYBRID_PLAN_PARAMETERS,
            id="axft.hybrid_aurora_adam_from_plan",
        ),
        pytest.param(
            axft.hybrid_prism_adam_from_plan,
            HYBRID_PLAN_PARAMETERS,
            id="axft.hybrid_prism_adam_from_plan",
        ),
        pytest.param(
            axft.hybrid_kron_adam_from_plan,
            HYBRID_PLAN_PARAMETERS,
            id="axft.hybrid_kron_adam_from_plan",
        ),
        pytest.param(
            axft.make_sam_step,
            (
                "plan",
                "base_optimizer",
                "config",
                "loss_fn",
                "has_aux",
                "microbatch_axis",
                "microbatch_count",
                "microbatch_reduction",
            ),
            id="axft.make_sam_step",
        ),
        pytest.param(
            axft.make_adalora_controller,
            ("rank_groups", "total_steps", "config"),
            id="axft.make_adalora_controller",
        ),
        pytest.param(
            axft.reconfigure_optimizer,
            (
                "old_plan",
                "old_bundle",
                "old_state",
                "new_plan",
                "new_recipe",
                "new_bundle",
                "state_policy",
                "counter_policy",
            ),
            id="axft.reconfigure_optimizer",
        ),
        pytest.param(
            axft.optimizer_state_memory_summary,
            ("bundle", "state"),
            id="axft.optimizer_state_memory_summary",
        ),
        pytest.param(
            axft.estimate_optimizer_state_memory,
            ("plan", "bundle", "preconditioner_dtype"),
            id="axft.estimate_optimizer_state_memory",
        ),
    ],
)
def test_public_signature_keeps_required_parameters(function, required_parameters):
    parameters = inspect.signature(function).parameters
    for name in required_parameters:
        assert name in parameters, f"{function.__name__} is missing {name}"


# A wrapper takes every argument of the optimizer it wraps, except the ones its
# method replaces: SODA replaces weight decay, Schedule-Free replaces momentum,
# and Hyperball owns the fallback decay through ``fallback_weight_decay``.
# Neither SODA nor Schedule-Free composes with Magma, and Muon reads
# ``axis_name`` only for Magma. Kron's ``verbose`` is a host-side debug print.
_DECAY = {"weight_decay", "weight_decay_mask", "adam_weight_decay"}
_MAGMA = {"use_magma", "magma_p", "magma_tau"}
_MOMENTUM = {
    "b1",
    "nesterov",
    "adam_nesterov",
    "bias_correction",
    "momentum_accumulator",
}
_KRON_DEFAULTS = {"preconditioner_update_probability"}


@pytest.mark.parametrize(
    "wrapper, base, excluded, changed_defaults",
    [
        (
            auxinax.adamw_hyperball,
            auxinax.adamw,
            {"partition_axis_names"},
            {"weight_decay"},
        ),
        (
            auxinax.muon_hyperball,
            auxinax.muon,
            {"adam_weight_decay"},
            {"adam_nesterov"},
        ),
        (auxinax.rmnp_hyperball, auxinax.rmnp, {"adam_weight_decay"}, set()),
        (auxinax.prism_hyperball, auxinax.prism, set(), set()),
        (auxinax.aurora_hyperball, auxinax.aurora, set(), set()),
        (
            auxinax.riemannian_aurora_hyperball,
            auxinax.riemannian_aurora,
            set(),
            set(),
        ),
        (auxinax.kron_hyperball, auxinax.kron, {"verbose"}, _KRON_DEFAULTS),
        (
            auxinax.soda_adam,
            auxinax.adamw,
            _DECAY | _MAGMA | {"caution", "partition_axis_names"},
            set(),
        ),
        (auxinax.soda_muon, auxinax.muon, _DECAY | _MAGMA | {"axis_name"}, set()),
        (auxinax.soda_rmnp, auxinax.rmnp, _DECAY, set()),
        (auxinax.soda_prism, auxinax.prism, _DECAY | _MAGMA, set()),
        (
            auxinax.soda_kron,
            auxinax.kron,
            _DECAY | _MAGMA | {"verbose"},
            _KRON_DEFAULTS | {"learning_rate"},
        ),
        (
            auxinax.schedule_free_adam,
            auxinax.adamw,
            _MAGMA | {"nesterov", "caution", "partition_axis_names"},
            {"b1", "b2", "weight_decay"},
        ),
        (
            auxinax.schedule_free_prism,
            auxinax.prism,
            _MAGMA | _MOMENTUM,
            {"adam_b1", "adam_b2"},
        ),
        (
            auxinax.schedule_free_kron,
            auxinax.kron,
            _MAGMA | {"b1", "mu_dtype", "whiten_grad", "verbose"},
            _KRON_DEFAULTS | {"learning_rate"},
        ),
        (
            auxinax.schedule_free_aurora,
            auxinax.aurora,
            _MAGMA | _MOMENTUM,
            {"weight_decay", "adam_b1", "adam_b2"},
        ),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_wrapper_takes_the_arguments_of_its_base_optimizer(
    wrapper, base, excluded, changed_defaults
):
    wrapped = inspect.signature(wrapper).parameters
    based = inspect.signature(base).parameters

    missing = {name for name in based if name not in wrapped}
    changed = {
        name
        for name in based
        if name in wrapped
        and based[name].default is not wrapped[name].default
        and based[name].default != wrapped[name].default
    }

    assert missing == excluded & set(based)
    assert changed == changed_defaults


def test_adam8_removed_legacy_block_layout_parameter():
    assert "block_layout" not in inspect.signature(auxinax.adamw8).parameters
    assert (
        "block_layout" not in inspect.signature(adam8_module.scale_by_adam8).parameters
    )
