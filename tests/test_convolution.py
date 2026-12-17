"""Convolution optimizer directions in independent full-DFT and matrix coordinates."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax as ax
from auxinax.optim.apollo import apollo_adamw
from auxinax.optim.convolution import fourier_direction
from auxinax.optim.galore import galore_adamw


def _reference(momentum, groups, innovation=None):
    """Apply the quintic to singular values on the full complex spatial grid."""
    spatial = momentum.shape[2:]

    def fft(x):
        x = x.reshape(groups, -1, *x.shape[1:])
        return np.moveaxis(
            np.fft.fftn(x, axes=tuple(range(3, x.ndim)), norm="ortho"), (1, 2), (-2, -1)
        )

    blocks = fft(momentum)
    rows = blocks.shape[-2]
    if innovation is not None:
        blocks = np.concatenate((blocks, fft(innovation)), axis=-2)
    u, s, vh = np.linalg.svd(blocks, full_matrices=False)
    s = s / (np.linalg.norm(s, axis=-1, keepdims=True) + 1e-8)
    for _ in range(5):
        s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
    direction = np.moveaxis(
        ((u * s[..., None, :]) @ vh)[..., :rows, :], (-2, -1), (1, 2)
    )
    return np.fft.ifftn(
        direction, axes=tuple(range(3, 3 + len(spatial))), norm="ortho"
    ).real.reshape(momentum.shape)


@pytest.mark.parametrize(
    "shape,groups",
    [
        ((4, 3, 5), 1),
        ((6, 2, 2, 3), 2),
        ((4, 1, 2, 3, 4), 2),
        ((4, 1, 3), 4),
        ((4, 3, 5, 7), 2),
    ],
)
@pytest.mark.parametrize("family", ["muon", "normuon", "prism"])
def test_fourier_steps_match_full_dft_singular_values(shape, groups, family):
    layout = ax.ConvLayout(groups=groups)
    tx = getattr(ax, family)(
        0.03, weight_decay=0.1, **{f"{family}_weight_dimension_numbers": layout}
    )
    rng = np.random.default_rng(42)
    w = rng.normal(size=shape).astype("float32")
    state = tx.init(jnp.asarray(w))
    update = jax.jit(tx.update)
    m = np.zeros(shape)
    nu = 0
    for _ in range(3):
        g = rng.normal(size=shape).astype("float32")
        m = 0.95 * m + 0.05 * g
        direction = _reference(
            0.95 * m + 0.05 * g, groups, g - m if family == "prism" else None
        )
        if family == "normuon":
            nu = 0.95 * nu + 0.05 * np.mean(
                direction**2, axis=tuple(range(1, g.ndim)), keepdims=True
            )
            direction /= np.sqrt(nu) + 1e-8
        direction *= 0.2 / (np.sqrt(np.mean(direction**2)) + 1e-8)
        delta, state = update(jnp.asarray(g), state, jnp.asarray(w))
        np.testing.assert_allclose(
            delta, -0.03 * (direction + 0.1 * w), rtol=2e-4, atol=2e-6
        )
        w += np.asarray(delta)


def test_frequency_polar_matches_dense_circular_convolution():
    kernel = np.random.default_rng(8).normal(size=(3, 2, 5)).astype("float32")

    def operator(k):
        return np.block(
            [
                [
                    np.stack([np.roll(row, t) for t in range(5)], axis=1)
                    for row in channel
                ]
                for channel in k
            ]
        )

    def polar(x):
        u, _, vh = jnp.linalg.svd(x, full_matrices=False)
        return u @ vh

    shaped = fourier_direction(ax.ConvLayout(), jnp.asarray(kernel), polar)
    u, _, vh = np.linalg.svd(operator(kernel).astype(np.float64), full_matrices=False)
    np.testing.assert_allclose(
        operator(np.asarray(shaped)) / np.sqrt(5), u @ vh, atol=1e-6
    )


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("transposed", [False, True])
def test_equinox_grouped_operators_and_pointwise_delegation(n, transposed):
    layer = (eqx.nn.ConvTranspose if transposed else eqx.nn.Conv)(
        n,
        4,
        8,
        (2,) * n,
        stride=2,
        dilation=2,
        padding=((1, 2),) * n,
        groups=4,
        key=jax.random.key(1),
        **({"output_padding": 1} if transposed else {}),
    )
    x = jax.random.normal(jax.random.key(4), (4, *(7,) * n))
    specs = ax.equinox_convolution_spec(layer)
    assert specs.weight == ax.ConvLayout(groups=4)
    assert specs.bias is None
    pw = eqx.nn.Conv(n, 8, 2, 1, key=jax.random.key(2))
    assert ax.equinox_convolution_spec(pw).weight is None
    grads = eqx.filter_grad(lambda model: jnp.mean(model(x) ** 2))(layer)
    tx = ax.muon(0.02, muon_weight_dimension_numbers=specs)
    updates, _ = jax.jit(tx.update)(grads, tx.init(layer), layer)
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(updates.weight**2)), 0.004, atol=2e-7)
    assert bool(jnp.all(jnp.isfinite(updates.bias)))


@pytest.mark.parametrize("family", ["muon", "normuon", "prism"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("moment_dtype", [jnp.float32, jnp.bfloat16])
def test_explicit_mesh_matches_unsharded_with_low_precision_gradients(
    family, dtype, moment_dtype
):
    if len(jax.devices()) < 2:
        pytest.skip("requires a device mesh")
    layout = ax.ConvLayout(groups=2)
    mesh = jax.make_mesh((2,), ("model",), axis_types=(jax.sharding.AxisType.Explicit,))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("model"))
    w = jax.random.normal(jax.random.key(2), (8, 2, 2, 3)).astype(dtype)
    tx = getattr(ax, family)(
        0.01,
        mu_dtype=moment_dtype,
        key=jax.random.key(42),
        **{f"{family}_weight_dimension_numbers": layout},
    )
    expected, _ = jax.jit(tx.update)(w, tx.init(w), w)
    with jax.set_mesh(mesh):
        w = jax.device_put(w, sharding)
        result, _ = jax.jit(tx.update)(w, tx.init(w), w)
    assert result.sharding.is_equivalent_to(sharding, w.ndim)
    np.testing.assert_allclose(
        result.astype(jnp.float32), expected.astype(jnp.float32), rtol=0.01, atol=2e-5
    )


@pytest.mark.parametrize(
    "family", ["dion", "dion2", "dion3", "galore_adamw", "apollo_adamw", "pion"]
)
def test_grouped_matrix_adapter_matches_independent_group_optimizers(family):
    def factory(k):
        if family == "galore_adamw":
            return galore_adamw(0.01, rank=2, min_matrix_size=1)
        if family == "apollo_adamw":
            return apollo_adamw(0.01, rank=2)
        return getattr(ax, family)(
            0.01, **({"key": k} if family in ("dion", "pion") else {})
        )

    key = jax.random.key(23)
    # Transposed kernel packed on the input channel, stored as spatial, O/group, I.
    layout = ax.ConvLayout(
        input_axis=2, output_axis=1, packed_axis="input", groups=2, mode="flatten"
    )
    w = jax.random.normal(key, (3, 4, 6))
    matrices = jnp.stack(
        [jnp.transpose(x, (1, 2, 0)).reshape(4, 9) for x in jnp.split(w, 2, axis=2)]
    )
    np.testing.assert_array_equal(layout.matrices(w), matrices)
    tx = ax.grouped_convolution(factory, layout, key=key)
    state = tx.init(w)
    children = [factory(k) for k in jax.random.split(key, 2)]
    states = [child.init(m) for child, m in zip(children, matrices, strict=True)]
    for i in range(2):
        update, state = jax.jit(tx.update)(w + i, state, w)
        for group, child in enumerate(children):
            m = matrices[group]
            ref, states[group] = child.update(m + i, states[group], m)
            np.testing.assert_allclose(
                layout.matrices(update)[group], ref, rtol=1e-4, atol=2e-6
            )


@pytest.mark.parametrize(
    "layout",
    [
        ax.ConvLayout(groups=3),
        ax.ConvLayout(input_axis=0),
        ax.ConvLayout(output_axis=5),
    ],
)
def test_invalid_layout_rejected(layout):
    with pytest.raises(ValueError):
        layout.grouped_shape((4, 2, 3))


def test_groupwise_flatten_or_delegate_and_complex_policy():
    layout = ax.ConvLayout(groups=2)
    w = jnp.ones((4, 2, 3))
    with pytest.raises(ValueError, match="flatten"):
        ax.grouped_convolution(lambda k: optax.sgd(0.1), layout, key=jax.random.key(0))
    with pytest.raises(ValueError, match="real"):
        fourier_direction(layout, w.astype(jnp.complex64), lambda x: x)
    tx = ax.partition_convolutions(
        lambda k: optax.sgd(0.1),
        {"w": replace(layout, mode="flatten"), "b": None},
        fallback=optax.sgd(0.3),
        key=jax.random.key(0),
    )
    p = {"w": w, "b": jnp.ones(4)}
    delta, _ = tx.update(p, tx.init(p))
    np.testing.assert_allclose(delta["w"], -0.1)
    np.testing.assert_allclose(delta["b"], -0.3)


@pytest.mark.parametrize(
    "family",
    [
        "aurora",
        "trasmuon",
        "contramuon",
        "contranormuon",
        "rmnp",
        "prism",
        "pion",
        "adafactor",
        "kron",
        "shampoo",
        "soap",
        "muon_hyperball",
        "soda_muon",
    ],
)
def test_other_optimizer_families_train_grouped_kernels(family):
    kernel = jax.random.normal(jax.random.key(42), (8, 2, 3, 2))
    names = {"soda_muon": "muon", "muon_hyperball": "muon"}
    args = {"learning_rate": 0.001}
    if family in names:
        args["muon_weight_dimension_numbers"] = ax.ConvLayout(groups=2)
    elif family not in ("adafactor", "kron", "shampoo", "soap"):
        args[f"{family}_weight_dimension_numbers"] = ax.ConvLayout(
            groups=2, mode="flatten"
        )
    if family == "prism":
        args["mode"] = "bidirectional"
    if family == "soda_muon":
        args["total_steps"] = 20
    tx = getattr(ax, family)(**args)
    state = tx.init(kernel)
    update = jax.jit(tx.update)
    for i in range(3):
        delta, state = update(kernel + i, state, kernel)
    assert delta.shape == kernel.shape
    assert bool(jnp.all(jnp.isfinite(delta)))
    assert bool(jnp.any(delta != 0))


@pytest.mark.parametrize(
    "family",
    [
        "muon",
        "normuon",
        "prism",
        "muon_flatten",
        "normuon_flatten",
        "prism_flatten",
        "aurora_flatten",
        "contramuon_flatten",
        "rmnp_flatten",
        "trasmuon_flatten",
        "pion_flatten",
        "dion",
        "dion2",
        "dion3",
        "apollo",
        "galore",
    ],
)
@jax.default_matmul_precision("highest")
def test_two_axis_channel_sharding_preserves_grouped_kernel_updates(family):
    if len(jax.devices()) < 4:
        pytest.skip("requires a 2 by 2 mesh")
    key = jax.random.key(42)
    layout = ax.ConvLayout(groups=2)
    if family.endswith("_flatten"):
        family = family.removesuffix("_flatten")
        layout = replace(layout, mode="flatten")
    if family not in ("dion", "dion2", "dion3", "apollo", "galore"):
        tx = getattr(ax, family)(
            0.01,
            **{f"{family}_weight_dimension_numbers": layout},
            **(
                {
                    "polar_compute_dtype": jnp.float32,
                    "precision": jax.lax.Precision.HIGHEST,
                }
                if family == "aurora"
                else {}
            ),
        )
    else:

        def factory(k):
            if family == "apollo":
                return apollo_adamw(0.01, rank=2)
            if family == "galore":
                return galore_adamw(0.01, rank=2, min_matrix_size=1)
            return getattr(ax, family)(0.01, **({"key": k} if family == "dion" else {}))

        tx = ax.grouped_convolution(factory, replace(layout, mode="flatten"), key=key)
    w = jax.random.normal(key, (8, 4, 3, 2))
    step = jax.jit(tx.update)
    state = tx.init(w)
    ref = []
    for i in range(2):
        delta, state = step(w + i, state, w)
        ref.append(delta)
    mesh = jax.make_mesh(
        (2, 2), ("out", "in"), axis_types=(jax.sharding.AxisType.Explicit,) * 2
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("out", "in"))
    with jax.set_mesh(mesh):
        w = jax.device_put(w, sharding)
        state = tx.init(w)
        for i in range(2):
            actual, state = step(w + i, state, w)
            assert actual.sharding.is_equivalent_to(sharding, w.ndim)
            np.testing.assert_allclose(actual, ref[i], atol=2e-5, rtol=3e-4)


def test_packed_transpose_and_channel_last_fourier_match_channel_first():
    key = jax.random.key(3)
    # Two groups, three outputs and two inputs per group.
    g = jax.random.normal(key, (2, 3, 2, 2, 5))
    oi = g.reshape(6, 2, 2, 5)
    hwio = oi.transpose(2, 3, 1, 0)
    io = g.transpose(0, 2, 1, 3, 4).reshape(4, 3, 2, 5)

    def delta(w, layout):
        tx = ax.muon(1.0, muon_weight_dimension_numbers=layout)
        return jax.jit(tx.update)(w, tx.init(w), w)[0]

    expected = delta(oi, ax.ConvLayout(groups=2))
    np.testing.assert_allclose(
        delta(hwio, ax.ConvLayout(groups=2, input_axis=-2, output_axis=-1)).transpose(
            3, 2, 0, 1
        ),
        expected,
        atol=2e-6,
    )
    result = delta(
        io, ax.ConvLayout(groups=2, input_axis=0, output_axis=1, packed_axis="input")
    )
    np.testing.assert_allclose(
        result.reshape(2, 2, 3, 2, 5).transpose(0, 2, 1, 3, 4).reshape(oi.shape),
        expected,
        atol=2e-6,
    )


@pytest.mark.parametrize(
    "padding,mode", [(((4, 0),), "ZEROS"), ("SAME", "CIRCULAR"), ("SAME", "REFLECT")]
)
def test_kernel_update_for_boundary_conditions(padding, mode):
    layer = eqx.nn.Conv1d(
        2, 4, 3, padding=padding, padding_mode=mode, dilation=2, key=jax.random.key(1)
    )
    inputs = jax.random.normal(jax.random.key(5), (2, 9))
    grads = eqx.filter_grad(lambda m: jnp.mean(m(inputs) ** 2))(layer)
    tx = ax.muon(0.01, muon_weight_dimension_numbers=ax.equinox_convolution_spec(layer))
    result, _ = jax.jit(tx.update)(grads, tx.init(layer), layer)
    assert bool(jnp.all(jnp.isfinite(result.weight)))
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(result.weight**2)), 0.002, atol=2e-7)


def test_group_random_streams_match_individual_rbg_keys():
    key = jax.random.key(27, impl="rbg")
    layout = ax.ConvLayout(groups=3, mode="flatten")

    def factory(k):
        def init(_):
            return jax.random.normal(k, (2,))

        return optax.GradientTransformation(init, lambda g, s, p: (g, s))

    tx = ax.grouped_convolution(factory, layout, key=key)
    p = jnp.ones((3, 1, 2))
    expected = jnp.stack([factory(k).init(p) for k in jax.random.split(key, 3)])
    np.testing.assert_array_equal(jax.jit(tx.init)(p), expected)


@pytest.mark.parametrize("shape,expected", [((16, 1, 2), 2.0), ((4, 4, 3), 1.0)])
@pytest.mark.parametrize("scale", [ax.scale_by_muon_shape, ax.scale_by_rmnp_shape])
def test_flatten_width_scaling_uses_each_groups_output_and_patch_sizes(
    shape, expected, scale
):
    kernel = jnp.ones(shape)
    tx = scale(weight_dimension_numbers=ax.ConvLayout(groups=2, mode="flatten"))
    result, _ = tx.update(kernel, tx.init(kernel), kernel)
    np.testing.assert_array_equal(result, jnp.full(shape, expected))


@pytest.mark.parametrize("family", ["muon", "prism", "normuon"])
def test_plain_adamw_delegation_with_fourier_nesterov(family):
    p = {"kernel": jnp.ones((4, 2, 3)), "bias": jnp.ones(4)}
    tx = getattr(ax, family)(
        0.01,
        adam_nesterov=False,
        **{
            f"{family}_weight_dimension_numbers": {
                "kernel": ax.ConvLayout(),
                "bias": None,
            }
        },
    )
    plain = optax.adamw(0.01, weight_decay=0)
    state, reference = tx.init(p), plain.init(p["bias"])
    for g in (p["bias"], -2 * p["bias"]):
        delta, state = jax.jit(tx.update)({**p, "bias": g}, state, p)
        expected, reference = plain.update(g, reference, p["bias"])
        np.testing.assert_allclose(delta["bias"], expected, atol=1e-7)


def test_equinox_convolution_spec_unwraps_wrapped_layers_and_excludes_siblings():
    from dataclasses import dataclass

    @jax.tree_util.register_pytree_with_keys_class
    @dataclass(frozen=True)
    class _Quant:
        raw_scale: object

        def tree_flatten_with_keys(self):
            return (((jax.tree_util.GetAttrKey("raw_scale"), self.raw_scale),), None)

        @classmethod
        def tree_unflatten(cls, _aux, children):
            return cls(*children)

    @jax.tree_util.register_pytree_with_keys_class
    @dataclass(frozen=True)
    class _Wrapped:
        weight: object
        quantizer: object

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

    class _Model(eqx.Module):
        lin: eqx.nn.Linear
        conv1d: eqx.nn.Conv1d
        conv2d: eqx.nn.Conv2d
        conv_t2d: eqx.nn.ConvTranspose2d
        pw: eqx.nn.Conv2d
        scale_only: eqx.nn.Linear
        w1: object

        def __call__(self, x):
            return x

    key = jax.random.key(0)
    lin = eqx.nn.Linear(8, 4, key=key)
    lin = eqx.tree_at(
        lambda m: m.weight,
        lin,
        _Wrapped(lin.weight, _Quant(jnp.ones((4, 2), dtype=jnp.float32))),
    )
    conv1d = eqx.nn.Conv1d(4, 8, 3, groups=2, key=key)
    conv1d = eqx.tree_at(
        lambda m: m.weight,
        conv1d,
        _Wrapped(conv1d.weight, _Quant(jnp.ones((8, 1, 1), dtype=jnp.float32))),
    )
    conv2d = eqx.nn.Conv2d(4, 8, 3, groups=2, key=key)
    conv2d = eqx.tree_at(
        lambda m: m.weight,
        conv2d,
        _Wrapped(conv2d.weight, _Quant(jnp.ones((8, 1, 1, 1), dtype=jnp.float32))),
    )
    conv_t2d = eqx.nn.ConvTranspose2d(4, 8, 3, groups=2, key=key)
    conv_t2d = eqx.tree_at(
        lambda m: m.weight,
        conv_t2d,
        _Wrapped(conv_t2d.weight, _Quant(jnp.ones((8, 1, 1, 1), dtype=jnp.float32))),
    )
    pw = eqx.nn.Conv2d(4, 8, 1, key=key)
    pw = eqx.tree_at(
        lambda m: m.weight,
        pw,
        _Wrapped(pw.weight, _Quant(jnp.ones((8, 1), dtype=jnp.float32))),
    )
    so_lin = eqx.nn.Linear(8, 4, key=key)
    so_lin = eqx.tree_at(
        lambda m: m.weight,
        so_lin,
        _Wrapped(None, _Quant(jnp.ones((4, 2), dtype=jnp.float32))),
    )
    model = _Model(
        lin=lin,
        conv1d=conv1d,
        conv2d=conv2d,
        conv_t2d=conv_t2d,
        pw=pw,
        scale_only=so_lin,
        w1=_Wrapped(jnp.ones((4, 4)), _Quant(jnp.ones((4, 2)))),
    )

    specs = ax.equinox_convolution_spec(model, mode="fourier")
    assert specs.lin.weight.weight == ax.MatrixDimensionNumbers(1, 0)
    assert specs.lin.weight.quantizer.raw_scale is None
    assert specs.conv1d.weight.weight == ax.ConvLayout(groups=2, mode="fourier")
    assert specs.conv1d.weight.quantizer.raw_scale is None
    assert specs.conv2d.weight.weight == ax.ConvLayout(groups=2, mode="fourier")
    assert specs.conv2d.weight.quantizer.raw_scale is None
    assert specs.conv_t2d.weight.weight == ax.ConvLayout(groups=2, mode="fourier")
    assert specs.conv_t2d.weight.quantizer.raw_scale is None
    assert specs.pw.weight.weight is None
    assert specs.pw.weight.quantizer.raw_scale is None
    assert specs.scale_only.weight.weight is None
    assert specs.scale_only.weight.quantizer.raw_scale is None
    assert specs.w1.weight == ax.MatrixDimensionNumbers()
    assert specs.w1.quantizer.raw_scale is None


def test_structural_auxinax_layer_kind_protocol_and_generic_conv():
    import subprocess
    import sys
    from typing import Any, ClassVar

    class _MockLinear(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "linear"
        weight: Any
        bias: Any = None

    class _MockConv(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "conv"
        weight: Any
        bias: Any = None
        kernel_size: tuple[int, ...] = eqx.field(static=True, default=(3, 3))
        groups: int = eqx.field(static=True, default=1)
        in_channels: int = eqx.field(static=True, default=4)

    class _MockConvTranspose(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "conv_transpose"
        weight: Any
        kernel_size: tuple[int, ...] = eqx.field(static=True, default=(3, 3))
        groups: int = eqx.field(static=True, default=2)
        in_channels: int = eqx.field(static=True, default=4)

    class _UnknownKind(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "attention"
        weight: jax.Array

    class _Container(eqx.Module):
        lin: _MockLinear
        frozen_lin: _MockLinear
        conv: _MockConv
        dw_conv: _MockConv
        conv_t: _MockConvTranspose
        generic_conv: eqx.nn.Conv
        unknown: _UnknownKind
        cls_ref: Any = eqx.field(static=True, default=_MockLinear)

    key = jax.random.key(0)
    model = _Container(
        lin=_MockLinear(weight=jnp.ones((8, 4)), bias=jnp.zeros((8,))),
        frozen_lin=_MockLinear(weight=None, bias=None),
        conv=_MockConv(
            weight=jnp.ones((8, 2, 3, 3)),
            bias=jnp.zeros((8,)),
            kernel_size=(3, 3),
            groups=2,
            in_channels=4,
        ),
        dw_conv=_MockConv(
            weight=jnp.ones((4, 1, 3, 3)),
            kernel_size=(3, 3),
            groups=4,
            in_channels=4,
        ),
        conv_t=_MockConvTranspose(weight=jnp.ones((8, 2, 3, 3))),
        generic_conv=eqx.nn.Conv(2, 4, 8, 3, key=key),
        unknown=_UnknownKind(weight=jnp.ones((4, 4))),
    )

    conv_specs = ax.equinox_convolution_spec(model, mode="fourier")
    assert conv_specs.lin.weight == ax.MatrixDimensionNumbers(1, 0)
    assert conv_specs.lin.bias is None
    assert conv_specs.frozen_lin.weight is None
    assert conv_specs.conv.weight == ax.ConvLayout(groups=2, mode="fourier")
    assert conv_specs.conv.bias is None
    assert conv_specs.conv_t.weight == ax.ConvLayout(groups=2, mode="fourier")
    assert conv_specs.generic_conv.weight == ax.ConvLayout(groups=1, mode="fourier")
    # Unrecognized _auxinax_layer_kind falls through to default rank-2 matrix leaf.
    assert conv_specs.unknown.weight == ax.MatrixDimensionNumbers()
    # type-object static field is not treated as a layer instance.
    assert conv_specs.cls_ref is _MockLinear

    for get_spec in (ax.get_equinox_prism_spec, ax.get_equinox_aurora_spec):
        specs_skip = get_spec(model, skip_depthwise_conv=True)
        assert specs_skip.lin.weight == ax.MatrixDimensionNumbers(1, 0)
        assert specs_skip.lin.bias is None
        assert specs_skip.frozen_lin.weight is None
        assert specs_skip.conv.weight == ax.MatrixDimensionNumbers((1, 2, 3), 0)
        assert specs_skip.dw_conv.weight is None
        assert specs_skip.conv_t.weight == ax.MatrixDimensionNumbers((1, 2, 3), 0)
        assert specs_skip.generic_conv.weight == ax.MatrixDimensionNumbers((1, 2, 3), 0)
        assert specs_skip.unknown.weight is None

        specs_keep = get_spec(model, skip_depthwise_conv=False)
        assert specs_keep.dw_conv.weight == ax.MatrixDimensionNumbers((1, 2, 3), 0)

    # Missing required attributes raise ValueError eagerly (before skip_depthwise_conv).
    class _NoWeightLinear(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "linear"
        bias: jax.Array

    class _NoKernelConv(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "conv"
        weight: jax.Array
        groups: int = eqx.field(static=True, default=1)
        in_channels: int = eqx.field(static=True, default=4)

    class _NoInChannelsConv(eqx.Module):
        _auxinax_layer_kind: ClassVar[str] = "conv"
        weight: jax.Array
        kernel_size: tuple[int, ...] = eqx.field(static=True, default=(3, 3))
        groups: int = eqx.field(static=True, default=4)

    with pytest.raises(ValueError, match="weight"):
        ax.equinox_convolution_spec(_NoWeightLinear(bias=jnp.zeros((4,))))
    with pytest.raises(ValueError, match="weight"):
        ax.get_equinox_prism_spec(_NoWeightLinear(bias=jnp.zeros((4,))))
    with pytest.raises(ValueError, match="kernel_size"):
        ax.equinox_convolution_spec(_NoKernelConv(weight=jnp.ones((4, 4, 3, 3))))
    with pytest.raises(ValueError, match="in_channels"):
        ax.get_equinox_prism_spec(
            _NoInChannelsConv(weight=jnp.ones((4, 1, 3, 3))),
            skip_depthwise_conv=True,
        )

    # Base import stays free of meristax and lignax.
    subprocess.check_call(
        [
            sys.executable,
            "-c",
            "import sys, auxinax; assert 'meristax' not in sys.modules and 'lignax' not in sys.modules",
        ]
    )
