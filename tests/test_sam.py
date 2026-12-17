import jax.numpy as jnp
import optax
import pytest

import auxinax
from auxinax.optim.sam import add_perturbation


def test_sam_perturbation_has_requested_global_l2_norm():
    grads = {"w": jnp.array([3.0, 4.0], dtype=jnp.float32), "b": None}
    perturbation, perturbation_norm = auxinax.sam_perturbation(
        grads,
        rho=0.2,
    )

    assert jnp.allclose(perturbation_norm, 0.2, atol=1e-6)
    assert jnp.allclose(auxinax.global_l2_norm(perturbation), 0.2, atol=1e-6)
    assert perturbation["b"] is None


@pytest.mark.parametrize("name", ["rho", "eta", "eps"])
def test_sam_rejects_nonfinite_hyperparameters(name):
    with pytest.raises(ValueError, match=name):
        auxinax.sam_perturbation(jnp.ones(2), **{name: float("nan")})


def test_sam_perturbation_respects_masked_leaves():
    grads = {
        "w": jnp.ones((2,), dtype=jnp.float32),
        "b": jnp.ones((2,), dtype=jnp.float32),
    }
    perturbation, _ = auxinax.sam_perturbation(
        grads,
        rho=0.1,
        mask={"w": True, "b": False},
    )

    assert not jnp.allclose(perturbation["w"], 0.0)
    assert jnp.allclose(perturbation["b"], 0.0)


def test_asam_perturbation_scales_with_parameter_magnitude():
    params = {
        "small": jnp.ones((2,), dtype=jnp.float32),
        "large": jnp.ones((2,), dtype=jnp.float32) * 10.0,
    }
    grads = {
        "small": jnp.ones((2,), dtype=jnp.float32),
        "large": jnp.ones((2,), dtype=jnp.float32),
    }
    perturbation, _ = auxinax.sam_perturbation(
        grads,
        params=params,
        rho=0.5,
        adaptive=True,
        eta=0.01,
    )
    perturbed = add_perturbation(params, perturbation)

    assert jnp.linalg.norm(perturbation["large"]) > jnp.linalg.norm(
        perturbation["small"]
    )
    assert jnp.all(perturbed["large"] > params["large"])


def test_asam_preserves_frozen_weights_and_excludes_masked_nonfinite_values():
    params = (jnp.array(2.0), jnp.array(jnp.nan), jnp.array(3.0), jnp.array(4.0))
    grads = (jnp.array(1.0), jnp.array(jnp.nan), None, optax.MaskedNode())
    perturbation, norm = auxinax.sam_perturbation(
        grads,
        params=params,
        adaptive=True,
        mask=(True, False, False, False),
        adaptive_mask=(True, True, True, True),
        rho=0.25,
    )
    assert jnp.allclose(norm, 0.5)
    assert perturbation[1] == 0
    assert perturbation[2] is None
    assert isinstance(perturbation[3], optax.MaskedNode)
    perturbed = add_perturbation(params, perturbation)
    assert perturbed[2:] == params[2:]


def test_complex_sam_uses_hermitian_norm_and_preserves_imaginary_direction():
    grads = {"w": jnp.asarray([1.0 + 2.0j], dtype=jnp.complex64)}

    perturbation, perturbation_norm = auxinax.sam_perturbation(grads, rho=0.25)

    assert jnp.allclose(auxinax.global_l2_norm(grads), jnp.sqrt(5.0))
    assert jnp.allclose(perturbation_norm, 0.25, atol=1e-6)
    assert perturbation["w"].dtype == jnp.complex64
    assert jnp.any(jnp.imag(perturbation["w"]) != 0.0)
