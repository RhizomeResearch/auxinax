import jax.numpy as jnp
import numpy as np
import pytest

import auxinax
from auxinax import schedules
from auxinax.optim.adam import scale_by_adam
from auxinax.optim.orthogonalization import orthogonalize_via_newton_schulz
from auxinax.optim.psgd import (
    GradClipMode,
    PreconditionerMode,
    precond_update_prob_schedule,
    scale_by_kron,
)
from auxinax.schedules.schedulefree import WeightingMode


def test_root_exports_direct_adam_and_kron_transforms():
    assert auxinax.scale_by_adam is scale_by_adam
    assert auxinax.scale_by_kron is scale_by_kron


def test_codec_and_split_exports_and_removed_legacy_adam8_symbols():
    import auxinax.finetune as axft
    import auxinax.optim.adam8 as adam8_mod
    import auxinax.optim.codecs as codecs_mod

    for name in (
        "Blockwise8Codec",
        "CompandedCodec",
        "PairedStateCodec",
        "SplitCodec",
        "StateCodec",
    ):
        assert getattr(auxinax, name) is getattr(codecs_mod, name)

    for name in (
        "bf16_split_master_precision",
        "codec_state_health",
        "reconstruct_split_params",
        "split_bf16_params",
    ):
        assert hasattr(axft, name)

    for removed in (
        "QuantizedBlocks",
        "ScaleByAdam8State",
        "BlockLayout",
        "CodebookQuantizer",
        "quantize_blocks",
        "dequantize_blocks",
        "quantized_nbytes",
        "estimate_quantized_moment_bytes",
    ):
        assert not hasattr(adam8_mod, removed)


def test_root_and_schedule_exports_public_config_helpers():
    assert auxinax.PreconditionerMode is PreconditionerMode
    assert auxinax.GradClipMode is GradClipMode
    assert auxinax.precond_update_prob_schedule is precond_update_prob_schedule
    assert auxinax.WeightingMode is WeightingMode
    assert schedules.PreconditionerMode is PreconditionerMode
    assert schedules.GradClipMode is GradClipMode
    assert schedules.precond_update_prob_schedule is precond_update_prob_schedule
    assert schedules.WeightingMode is WeightingMode


_LR = 0.1
# A constant step size: the SODA wrappers build their own schedule.
_SODA = {"total_steps": 10, "warmup_fraction": 0.0, "decay_fraction": 0.0}


def _matrix_and_bias():
    params = {
        "w": jnp.arange(12.0, dtype=jnp.float32).reshape(4, 3) / 10.0 + 0.5,
        "b": jnp.asarray([0.5, -1.0, 2.0], dtype=jnp.float32),
    }
    grads = {
        "w": jnp.cos(jnp.arange(12.0, dtype=jnp.float32)).reshape(4, 3),
        "b": jnp.asarray([3.0, -0.2, 0.01], dtype=jnp.float32),
    }
    return params, grads


@pytest.mark.parametrize(
    "optimizer, fallback",
    [
        pytest.param(
            auxinax.trasmuon(_LR, adam_eps=1e-2), {"eps": 1e-2}, id="trasmuon-eps"
        ),
        pytest.param(
            auxinax.trasmuon(_LR, adam_nesterov=True),
            {"nesterov": True},
            id="trasmuon-nesterov",
        ),
        pytest.param(
            auxinax.pion(_LR, adam_eps_root=1e-2),
            {"eps_root": 1e-2},
            id="pion-eps-root",
        ),
        pytest.param(
            auxinax.pion(_LR, adam_nesterov=True),
            {"nesterov": True},
            id="pion-nesterov",
        ),
        pytest.param(
            auxinax.rmnp(_LR, adam_nesterov=False), {"nesterov": False}, id="rmnp"
        ),
        pytest.param(
            auxinax.contramuon(_LR, adam_nesterov=False),
            {"nesterov": False},
            id="contramuon",
        ),
        pytest.param(
            auxinax.contranormuon(_LR, adam_nesterov=False),
            {"nesterov": False},
            id="contranormuon",
        ),
        pytest.param(
            auxinax.muon_hyperball(_LR, adam_eps=1e-2),
            {"eps": 1e-2, "nesterov": False},
            id="muon-hyperball-eps",
        ),
        pytest.param(
            auxinax.muon_hyperball(_LR, adam_nesterov=True),
            {"nesterov": True},
            id="muon-hyperball-nesterov",
        ),
        pytest.param(
            auxinax.rmnp_hyperball(_LR, adam_nesterov=False),
            {"nesterov": False},
            id="rmnp-hyperball",
        ),
        pytest.param(
            auxinax.prism_hyperball(_LR, adam_nesterov=False),
            {"nesterov": False},
            id="prism-hyperball",
        ),
        pytest.param(
            auxinax.soda_muon(_LR, **_SODA, adam_eps=1e-2),
            {"eps": 1e-2, "nesterov": True},
            id="soda-muon-eps",
        ),
        pytest.param(
            auxinax.soda_muon(_LR, **_SODA, adam_nesterov=False),
            {"nesterov": False},
            id="soda-muon-nesterov",
        ),
        pytest.param(
            auxinax.soda_prism(_LR, **_SODA, adam_nesterov=False),
            {"nesterov": False},
            id="soda-prism",
        ),
        pytest.param(
            auxinax.soda_rmnp(_LR, **_SODA, adam_nesterov=False),
            {"nesterov": False},
            id="soda-rmnp",
        ),
    ],
)
def test_fallback_leaves_follow_adamw_with_the_forwarded_arguments(optimizer, fallback):
    params, grads = _matrix_and_bias()
    adam = auxinax.adamw(_LR, weight_decay=0.0, **fallback)
    bias, bias_grad = {"b": params["b"]}, {"b": grads["b"]}
    expected, _ = adam.update(bias_grad, adam.init(bias), bias)

    updates, _ = optimizer.update(grads, optimizer.init(params), params)

    np.testing.assert_allclose(updates["b"], expected["b"], rtol=1e-6)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(auxinax.muon_hyperball, id="muon-hyperball"),
        pytest.param(
            lambda lr, **kw: auxinax.soda_muon(lr, **_SODA, **kw), id="soda-muon"
        ),
    ],
)
def test_muon_wrappers_use_the_given_orthogonalizer(make):
    params, grads = _matrix_and_bias()
    calls = []

    def recording(*args):
        calls.append(args[0].shape)
        return orthogonalize_via_newton_schulz(*args)

    custom, default = make(_LR, orthogonalize_fn=recording), make(_LR)
    updates, _ = custom.update(grads, custom.init(params), params)
    expected, _ = default.update(grads, default.init(params), params)

    assert calls == [(4, 3)]
    np.testing.assert_allclose(updates["w"], expected["w"], rtol=1e-6)
