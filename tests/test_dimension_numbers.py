from dataclasses import dataclass
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest
from optax.transforms import _masking

import auxinax
from auxinax.optim.aurora import (
    AuroraDimensionNumbers,
    get_equinox_aurora_spec,
    scale_by_aurora,
    scale_by_riemannian_aurora,
)
from auxinax.optim.dimension_numbers import (
    MatrixDimensionNumbers,
    _compute_matrix_reshape,
    _get_dimension_numbers,
    _is_weight_wrapper,
    _make_matrix_partition_fns,
    _map_default_matrix_leaf,
    _mask_dimension_numbers,
    _unwrap_weight_path,
)
from auxinax.optim.hyperball import _default_rank2_hyperball_mask, apply_hyperball
from auxinax.optim.muon import scale_by_muon
from auxinax.optim.prism import (
    PrismDimensionNumbers,
    get_equinox_prism_spec,
    scale_by_prism,
)


def test_prism_dimension_numbers_is_compatibility_alias():
    assert PrismDimensionNumbers is MatrixDimensionNumbers


def test_public_matrix_dimension_aliases_are_exported():
    assert AuroraDimensionNumbers is MatrixDimensionNumbers
    assert auxinax.PrismDimensionNumbers is MatrixDimensionNumbers
    assert auxinax.AuroraDimensionNumbers is MatrixDimensionNumbers
    assert auxinax.scale_by_prism is scale_by_prism
    assert auxinax.scale_by_aurora is scale_by_aurora
    assert auxinax.scale_by_riemannian_aurora is scale_by_riemannian_aurora


def test_get_dimension_numbers_defaults_to_rank_two_leaves():
    params = {
        "matrix": jnp.ones((2, 3)),
        "vector": jnp.ones((3,)),
        "none": None,
    }

    dim_nums = cast(dict[str, Any], _get_dimension_numbers(None, params))

    assert dim_nums["matrix"] == MatrixDimensionNumbers()
    assert dim_nums["vector"] is None
    assert dim_nums["none"] is None


def test_bare_dimension_numbers_are_single_leaf_only():
    spec = MatrixDimensionNumbers(reduction_axis=1, output_axis=0)
    params = jnp.ones((2, 3), dtype=jnp.float32)

    assert _get_dimension_numbers(spec, params) == spec

    with pytest.raises(ValueError, match="bare MatrixDimensionNumbers"):
        _get_dimension_numbers(spec, {"w": params})


def test_mask_dimension_numbers_replaces_none_leaves():
    dim_nums = {"matrix": MatrixDimensionNumbers(), "vector": None}

    masked = cast(dict[str, Any], _mask_dimension_numbers(dim_nums))

    assert masked["matrix"] == MatrixDimensionNumbers()
    assert isinstance(masked["vector"], _masking.MaskedNode)


def test_matrix_partition_helper_builds_labels_masked_specs_and_default_mask():
    params = {
        "matrix": jnp.ones((2, 3)),
        "vector": jnp.ones((3,)),
        "none": None,
    }
    partition = _make_matrix_partition_fns(None, "matrix_opt")

    labels = cast(dict[str, Any], partition.labels(params))
    masked_specs = cast(dict[str, Any], partition.masked_specs(params))
    default_mask = cast(dict[str, Any], partition.default_mask(params))

    assert labels == {
        "matrix": "matrix_opt",
        "vector": "adam",
        "none": None,
    }
    assert masked_specs["matrix"] == MatrixDimensionNumbers()
    assert isinstance(masked_specs["vector"], _masking.MaskedNode)
    assert default_mask == {"matrix": True, "vector": False, "none": False}


def test_matrix_partition_helper_routes_masked_specs_to_fallback():
    params = {
        "matrix": jnp.ones((2, 3)),
        "vector": jnp.ones((3,)),
    }
    partition = _make_matrix_partition_fns(
        {
            "matrix": _masking.MaskedNode(),
            "vector": None,
        },
        "matrix_opt",
    )

    labels = cast(dict[str, Any], partition.labels(params))
    default_mask = cast(dict[str, Any], partition.default_mask(params))

    assert labels == {"matrix": "adam", "vector": "adam"}
    assert default_mask == {"matrix": False, "vector": False}


def test_compute_matrix_reshape_round_trips_high_rank_tensor():
    x = jnp.arange(2 * 3 * 4 * 5).reshape((2, 3, 4, 5))
    dim_nums = MatrixDimensionNumbers(reduction_axis=(1, 2), output_axis=3)

    reshape_fn, inverse_fn = _compute_matrix_reshape(x, dim_nums)
    matrix = reshape_fn(x)
    restored = inverse_fn(matrix)

    assert matrix.shape == (2, 12, 5)
    assert jax.numpy.array_equal(restored, x)


@pytest.mark.parametrize(
    ("dim_nums", "match"),
    [
        (
            MatrixDimensionNumbers(reduction_axis=99, output_axis=1),
            "out of bounds",
        ),
        (
            MatrixDimensionNumbers(reduction_axis=-4, output_axis=1),
            "out of bounds",
        ),
        (
            MatrixDimensionNumbers(reduction_axis=(0, -3), output_axis=1),
            "duplicate",
        ),
        (
            MatrixDimensionNumbers(reduction_axis=0, output_axis=(1, -2)),
            "duplicate",
        ),
        (
            MatrixDimensionNumbers(reduction_axis=0, output_axis=-3),
            "disjoint",
        ),
        (
            MatrixDimensionNumbers(reduction_axis=(), output_axis=1),
            "must not be empty",
        ),
        (
            MatrixDimensionNumbers(reduction_axis=0, output_axis=()),
            "must not be empty",
        ),
    ],
)
def test_compute_matrix_reshape_rejects_invalid_axis_specs(dim_nums, match):
    x = jnp.ones((2, 3, 4), dtype=jnp.float32)

    with pytest.raises(ValueError, match=match):
        _compute_matrix_reshape(x, dim_nums)


def test_explicit_dimension_spec_tree_works_without_params_at_update():
    params = {"w": jnp.ones((2, 3, 4), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"]) * 0.1}
    tx = scale_by_prism(
        ns_iters=2,
        grad_clip_max_amps=None,
        weight_dimension_numbers={
            "w": MatrixDimensionNumbers(reduction_axis=1, output_axis=2)
        },
    )

    updates, _ = tx.update(grads, tx.init(params))
    updates = cast(dict[str, jax.Array], updates)

    assert updates["w"].shape == params["w"].shape
    assert jnp.all(jnp.isfinite(updates["w"]))


def test_bare_dimension_spec_works_without_params_for_single_leaf_update():
    params = jnp.ones((2, 3, 4), dtype=jnp.float32)
    grads = jnp.ones_like(params) * 0.1
    tx = scale_by_prism(
        ns_iters=2,
        grad_clip_max_amps=None,
        weight_dimension_numbers=MatrixDimensionNumbers(
            reduction_axis=1,
            output_axis=2,
        ),
    )

    updates, _ = tx.update(grads, tx.init(params))
    updates = cast(jax.Array, updates)

    assert updates.shape == params.shape
    assert jnp.all(jnp.isfinite(updates))


@pytest.mark.parametrize("registered", (False, True))
def test_callable_dimension_specs_require_params_at_update(registered):
    params = {"w": jnp.ones((4, 4), dtype=jnp.float32)}
    grads = {"w": jnp.ones_like(params["w"]) * 0.1}

    def specs(model):
        return jax.tree.map(lambda _: MatrixDimensionNumbers(), model)

    resolver = jax.tree_util.Partial(specs) if registered else specs
    assert _get_dimension_numbers(resolver, params) == {"w": MatrixDimensionNumbers()}
    tx = scale_by_muon(ns_iters=2, weight_dimension_numbers=resolver)

    with pytest.raises(ValueError, match=r"params.*scale_by_muon"):
        tx.update(grads, tx.init(params))


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class _SyntheticQuantizer:
    base_scale: Any
    raw_scale: Any
    raw_zero_point: Any

    def tree_flatten_with_keys(self):
        return (
            (
                (jax.tree_util.GetAttrKey("base_scale"), self.base_scale),
                (jax.tree_util.GetAttrKey("raw_scale"), self.raw_scale),
                (jax.tree_util.GetAttrKey("raw_zero_point"), self.raw_zero_point),
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, _aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class _SyntheticFakeQuantized:
    weight: Any
    quantizer: Any

    def tree_flatten_with_keys(self):
        return (
            (
                (jax.tree_util.GetAttrKey("weight"), self.weight),
                (jax.tree_util.GetAttrKey("quantizer"), self.quantizer),
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, _aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class _CustomWeightWrapper:
    weight: Any
    scale: Any

    def tree_flatten_with_keys(self):
        return (
            (
                (jax.tree_util.GetAttrKey("weight"), self.weight),
                (jax.tree_util.GetAttrKey("scale"), self.scale),
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, _aux, children):
        return cls(*children)


class _CustomWrappedModule(eqx.Module):
    weight: Any
    w1: Any

    def __call__(self, x):
        return x


class _CompositeLoRALinear(eqx.Module):
    base: eqx.nn.Linear
    lora_a: jax.Array
    lora_b: jax.Array

    def __call__(self, x):
        return self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T


class _CompositeBlock(eqx.Module):
    proj: eqx.nn.Linear
    aux_w: jax.Array

    def __call__(self, x):
        return self.proj(x)


def test_weight_wrapper_discovery_and_sibling_exclusion():
    quant = _SyntheticQuantizer(
        base_scale=None,
        raw_scale=jnp.ones((4, 2), dtype=jnp.float32),
        raw_zero_point=jnp.zeros((4, 2), dtype=jnp.float32),
    )
    fq = _SyntheticFakeQuantized(
        weight=jnp.ones((4, 8), dtype=jnp.float32),
        quantizer=quant,
    )
    custom = _CustomWeightWrapper(
        weight=jnp.ones((4, 8), dtype=jnp.float32),
        scale=jnp.ones((4, 1), dtype=jnp.float32),
    )
    nested = _CustomWeightWrapper(weight=fq, scale=jnp.ones((4, 1), dtype=jnp.float32))
    scale_only = _SyntheticFakeQuantized(weight=None, quantizer=quant)

    assert _is_weight_wrapper(fq, jax.tree_util.GetAttrKey("w1"))
    assert _is_weight_wrapper(fq, None)
    assert _is_weight_wrapper(scale_only, jax.tree_util.GetAttrKey("weight"))
    assert _is_weight_wrapper(custom, jax.tree_util.GetAttrKey("weight"))
    assert _is_weight_wrapper(custom, jax.tree_util.DictKey("weight"))
    assert not _is_weight_wrapper(custom, jax.tree_util.GetAttrKey("w1"))

    inner, path = _unwrap_weight_path(nested)
    assert inner is fq.weight
    assert path == (
        jax.tree_util.GetAttrKey("weight"),
        jax.tree_util.GetAttrKey("weight"),
        jax.tree_util.GetAttrKey("weight"),
    )
    assert _unwrap_weight_path(scale_only) is None

    module = _CustomWrappedModule(weight=custom, w1=fq)
    assert not _is_weight_wrapper(module, jax.tree_util.GetAttrKey("weight"))

    specs = _get_dimension_numbers(None, module)
    assert specs.weight.weight == MatrixDimensionNumbers()
    assert specs.weight.scale is None
    assert specs.w1.weight == MatrixDimensionNumbers()
    assert specs.w1.quantizer.base_scale is None
    assert specs.w1.quantizer.raw_scale is None
    assert specs.w1.quantizer.raw_zero_point is None

    hb_mask = _default_rank2_hyperball_mask(module)
    assert hb_mask.weight.weight is True
    assert hb_mask.weight.scale is False
    assert hb_mask.w1.weight is True
    assert hb_mask.w1.quantizer.base_scale is None
    assert hb_mask.w1.quantizer.raw_scale is False
    assert hb_mask.w1.quantizer.raw_zero_point is False


def test_equinox_prism_and_aurora_specs_unwrap_wrapped_layers():
    key = jax.random.key(0)
    linear = eqx.nn.Linear(8, 4, key=key)
    quant_lin = _SyntheticQuantizer(
        base_scale=None,
        raw_scale=jnp.ones((4, 1), dtype=jnp.float32),
        raw_zero_point=None,
    )
    wrapped_linear = eqx.tree_at(
        lambda l: l.weight,
        linear,
        _SyntheticFakeQuantized(weight=linear.weight, quantizer=quant_lin),
    )

    conv = eqx.nn.Conv2d(4, 6, 3, key=key)
    quant_conv = _SyntheticQuantizer(
        base_scale=None,
        raw_scale=jnp.ones((6, 1, 1, 1), dtype=jnp.float32),
        raw_zero_point=None,
    )
    wrapped_conv = eqx.tree_at(
        lambda c: c.weight,
        conv,
        _SyntheticFakeQuantized(weight=conv.weight, quantizer=quant_conv),
    )

    scale_only_linear = eqx.tree_at(
        lambda l: l.weight,
        linear,
        _SyntheticFakeQuantized(weight=None, quantizer=quant_lin),
    )

    for get_spec in (get_equinox_prism_spec, get_equinox_aurora_spec):
        lin_spec = get_spec(wrapped_linear)
        assert lin_spec.weight.weight == MatrixDimensionNumbers(
            reduction_axis=1, output_axis=0
        )
        assert lin_spec.weight.quantizer.raw_scale is None
        assert lin_spec.weight.quantizer.base_scale is None
        assert lin_spec.bias is None

        conv_spec = get_spec(wrapped_conv)
        assert conv_spec.weight.weight == MatrixDimensionNumbers(
            reduction_axis=(1, 2, 3), output_axis=0
        )
        assert conv_spec.weight.quantizer.raw_scale is None
        assert conv_spec.bias is None

        so_spec = get_spec(scale_only_linear)
        assert so_spec.weight.weight is None
        assert so_spec.weight.quantizer.raw_scale is None
        assert so_spec.bias is None


def test_scale_only_wrapper_and_composite_modules_with_dion_and_hyperball():
    key = jax.random.key(1)
    linear = eqx.nn.Linear(8, 4, key=key)
    quant = _SyntheticQuantizer(
        base_scale=None,
        raw_scale=jnp.ones((4, 2), dtype=jnp.float32),
        raw_zero_point=optax.MaskedNode(),
    )
    wrapped_linear = eqx.tree_at(
        lambda l: l.weight,
        linear,
        _SyntheticFakeQuantized(weight=linear.weight, quantizer=quant),
    )
    lora = _CompositeLoRALinear(
        base=wrapped_linear,
        lora_a=jnp.ones((2, 8), dtype=jnp.float32),
        lora_b=jnp.ones((4, 2), dtype=jnp.float32),
    )
    block = _CompositeBlock(
        proj=wrapped_linear,
        aux_w=jnp.ones((4, 4), dtype=jnp.float32),
    )

    lora_specs = _get_dimension_numbers(None, lora)
    assert lora_specs.base.weight.weight == MatrixDimensionNumbers()
    assert lora_specs.base.weight.quantizer.raw_scale is None
    assert isinstance(
        lora_specs.base.weight.quantizer.raw_zero_point, _masking.MaskedNode
    )
    assert lora_specs.lora_a == MatrixDimensionNumbers()
    assert lora_specs.lora_b == MatrixDimensionNumbers()

    block_mask = _default_rank2_hyperball_mask(block)
    assert block_mask.proj.weight.weight is True
    assert block_mask.proj.weight.quantizer.raw_scale is False
    assert isinstance(
        block_mask.proj.weight.quantizer.raw_zero_point, _masking.MaskedNode
    )
    assert block_mask.aux_w is True

    # Scale-only wrapper (weight=None, 2D raw_scale) routes cleanly through dion & hyperball.
    scale_only = _SyntheticFakeQuantized(weight=None, quantizer=quant)
    for opt in (
        auxinax.dion(1e-2, key=jax.random.key(2)),
        auxinax.dion2(1e-2),
        auxinax.dion3(1e-2),
        apply_hyperball(1e-2),
    ):
        state = opt.init(scale_only)
        grads = _SyntheticFakeQuantized(
            weight=None,
            quantizer=_SyntheticQuantizer(
                base_scale=None,
                raw_scale=jnp.full((4, 2), 0.1, dtype=jnp.float32),
                raw_zero_point=optax.MaskedNode(),
            ),
        )
        updates, _ = opt.update(grads, state, scale_only)
        assert updates.weight is None
        assert updates.quantizer.base_scale is None
        assert isinstance(updates.quantizer.raw_zero_point, _masking.MaskedNode)
        assert updates.quantizer.raw_scale.shape == (4, 2)
        assert bool(jnp.all(jnp.isfinite(updates.quantizer.raw_scale)))

    # Verify _map_default_matrix_leaf on root wrapper preserves aux leaves.
    mapped = _map_default_matrix_leaf(
        scale_only, lambda x: x.ndim, excluded_value="excluded"
    )
    assert mapped.weight is None
    assert mapped.quantizer.base_scale is None
    assert mapped.quantizer.raw_scale == "excluded"
    assert isinstance(mapped.quantizer.raw_zero_point, _masking.MaskedNode)
