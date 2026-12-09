# Muon family

Muon updates each weight matrix with an orthogonalized version of its momentum instead of an elementwise rescaling. This
page covers `ax.muon` first, then the variants that change one part of it (`ax.normuon`, `ax.contramuon`,
`ax.contranormuon`, `ax.trasmuon`, `ax.rmnp`), the Newton-Schulz coefficient schedules they share, and the direct
`scale_by_*` transforms for building your own chain.

## Muon

`ax.muon` routes every 2D leaf to the Muon update and every other leaf to an AdamW fallback
([matrix routing](index.md#matrix-routing-and-the-adamw-fallback)). On a matrix it:

1. accumulates a first moment (`beta`) and, with `nesterov=True`, forms a bias-corrected lookahead;
1. replaces that matrix by an approximately orthogonal one with `ns_iters` quintic Newton-Schulz iterations, run in
   FP32;
1. scales the result by `sqrt(max(1, b / a))` for a leaf of shape `(a, b)`;
1. adds decoupled weight decay and applies the learning rate.

It is worth trying when most of the model's parameters are weight matrices. The matrix branch and the AdamW fallback
often need different learning rates; `adam_learning_rate` sets the fallback's.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax as ax

w_key, x_key = jr.split(jr.key(0))
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T
params = {"w": jnp.zeros((8, 4)), "b": jnp.zeros((8,))}


def loss_fn(params):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def fit(optimizer, params=params, steps=20):
    """Train for a few steps and return the final loss."""
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state):
        grads = jax.grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return ax.apply_updates(params, updates, stochastic=False), opt_state

    for _ in range(steps):
        params, opt_state = step(params, opt_state)
    return float(loss_fn(params))


start = float(loss_fn(params))
loss = fit(ax.muon(learning_rate=1e-2, weight_decay=1e-4))
print(f"Muon: {start:.3f} -> {loss:.3f}")
assert loss < start
```

| Argument                        | Default             | Meaning                                                                                    |
| ------------------------------- | ------------------- | ------------------------------------------------------------------------------------------ |
| `learning_rate`                 | required            | Scalar or schedule for the matrix branch, and for the fallback unless overridden.          |
| `ns_coeffs`                     | `ax.MUON_NS_COEFFS` | [Newton-Schulz coefficients](#newton-schulz-coefficients).                                 |
| `ns_iters`                      | `5`                 | Newton-Schulz iterations.                                                                  |
| `beta1`                         | `0.95`              | Momentum decay.                                                                            |
| `nesterov`                      | `True`              | Orthogonalize the Nesterov lookahead instead of the momentum.                              |
| `momentum_accumulator`          | `"ema"`             | `"ema"` or `"heavy_ball"`; see [momentum](#momentum-accumulator).                          |
| `preconditioning`               | `"frobenius"`       | [Normalization](#preconditioning) applied before the iterations.                           |
| `weight_decay`                  | `0.0`               | Decoupled decay on both branches, multiplied by the learning rate.                         |
| `weight_decay_mask`             | `None`              | Tree of booleans or function selecting the leaves that decay, on both branches.            |
| `mu_dtype`                      | `None`              | Storage dtype of the momentum, and of the fallback's moments. `None` stores FP32.          |
| `consistent_rms`                | `None`              | Replace the shape factor; see [shape scaling](#shape-scaling-and-consistent_rms).          |
| `muon_weight_dimension_numbers` | `None`              | Layouts for [high-rank tensors](#high-rank-tensors-and-layouts). `None` selects 2D leaves. |
| `adaptive`                      | `False`             | Multiply the orthogonalized update by its inner product with the momentum.                 |
| `use_magma`                     | `False`             | [Magma](adam.md#magma) on both branches, with `magma_p`, `magma_tau`, `axis_name`, `key`.  |
| `adam_*`                        |                     | [Fallback arguments](#adamw-fallback-arguments).                                           |

The signature also has `eps` and `orthogonalize_fn`, a replacement for `ax.orthogonalize_via_newton_schulz` with the
same arguments. `help(ax.muon)` shows the full signature.

## Switch to a variant

Each variant is one constructor with the same routing and the same fallback:

```python
variants = {
    "NorMuon": ax.normuon(1e-2),
    "ContraMuon": ax.contramuon(1e-2),
    "ContraNorMuon": ax.contranormuon(1e-2),
    "TrasMuon": ax.trasmuon(1e-2),
    "RMNP": ax.rmnp(1e-2),
}
for name, optimizer in variants.items():
    loss = fit(optimizer)
    print(f"{name}: {loss:.3f}")
    assert loss < start, name
```

In the table, "row" means a slice along the leaf's first axis and "column" a slice along its second, for the default 2D
layout.

| Optimizer          | What changes relative to Muon                                                                                                                                                                     | Extra state per matrix (FP32)                      |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `ax.muon`          | Reference point.                                                                                                                                                                                  | None beyond the momentum.                          |
| `ax.normuon`       | Divides the orthogonalized update by the square root of an EMA (`beta2`) of its mean square per row, then restores the update's Frobenius norm.                                                   | One value per row.                                 |
| `ax.contramuon`    | Subtracts `contra_coeff / 2` times the momentum divided by its largest singular value (estimated with `contra_power_iters` power iterations), then restores the update's Frobenius norm.          | None beyond the momentum.                          |
| `ax.contranormuon` | The ContraMuon correction followed by the NorMuon normalization.                                                                                                                                  | One value per row.                                 |
| `ax.trasmuon`      | Plain EMA momentum (no lookahead). After orthogonalization: per-row second-moment normalization, rescaling to unit RMS, and damping of columns whose momentum energy exceeds a running reference. | One value per row, two per column, one per matrix. |
| `ax.rmnp`          | No Newton-Schulz: each row of the momentum is divided by its L2 norm, so the cost is linear in the parameter count. Shape factor `sqrt(max(1, a / b))`. Heavy-ball momentum by default.           | None beyond the momentum.                          |

ContraMuon follows the update of its reference run: `muon - contra_coeff / 2 * momentum / sigma_max`, rescaled to the
Frobenius norm of the Muon update. The author's note writes the same direction as
`(1 + c) * muon - c * momentum / sigma_max` with `c = contra_coeff / (2 - contra_coeff)` and no rescaling. That run
applies the correction before a NorMuon normalization along the longer side of each matrix, which corresponds to
`ax.contranormuon(..., normalization_axis="auto")`. Auxinax starts the power iteration from the column of largest norm
instead of the all-ones vector, which lies in the null space of any momentum whose rows sum to zero.

All of them store one momentum per leaf, controlled by `mu_dtype`; the extra statistics stay FP32. `ax.muon` and
`ax.rmnp` bias-correct an EMA momentum; the NorMuon and Contra variants do so only with `bias_correction=True`, and
`ax.trasmuon` never does. Muon and its NorMuon, ContraMuon and TrasMuon variants use `beta1` and `ns_iters`.

| Optimizer                           | Arguments it adds (defaults)                                                                                                                                                                                                                                                                                                                                 |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ax.normuon`, `ax.contranormuon`    | `beta2=0.95`; `normalization_axis="row"` (`"column"`, or `"auto"`: rows for tall matrices, columns for wide ones); `normalization_rescale="preserve_update_norm"` (`"fixed_rms"` targets `normalization_rms=0.2`, `"none"` skips it); `bias_correction=False`                                                                                                |
| `ax.contramuon`, `ax.contranormuon` | `contra_coeff=0.4`, `contra_power_iters=5`, `bias_correction=False`                                                                                                                                                                                                                                                                                          |
| `ax.trasmuon`                       | `beta2=0.95`; `trigger=1.0` (energy ratio at which damping starts); `clip_alpha=1.0` (damping strength); `clip_min=0.1` (smallest damping factor); `energy_beta=0.95` and `clip_beta=0.9` (EMA decays of the reference energy and of the factors); `warmup_steps=0`, `update_period=1` and `mix=1.0` (when and how fast the applied factors follow that EMA) |
| `ax.rmnp`                           | `eps=1e-12` (floor of the row norm), `momentum_accumulator="heavy_ball"`                                                                                                                                                                                                                                                                                     |

`ax.trasmuon` has no `nesterov`, `consistent_rms` or `adam_eps` argument. Only `ax.muon` takes the Magma arguments and
`axis_name` ([argument support](index.md#argument-support)).

For the NorMuonH training-script convention, `normalization_rescale="track3"` applies the matrix aspect factor before
estimating variance and uses `eps` as a variance floor. `ax.track3_hyperball("normuon", ...)` sets the matching
momentum, polar iteration and projection arguments.
[Track 3 recipes](wrappers.md#transformer-routing-and-track-3-recipes)

## Newton-Schulz coefficients

One quintic Newton-Schulz iteration maps `X` to `a X + b (X Xᵀ) X + c (X Xᵀ)² X`. `ns_coeffs` chooses `(a, b, c)` for
each iteration. It is accepted by `ax.muon`, `ax.normuon`, `ax.contramuon`, `ax.contranormuon`, `ax.trasmuon` and their
direct transforms (`ax.rmnp` has no iteration):

| `ns_coeffs`                           | Coefficients                                                                                 |
| ------------------------------------- | -------------------------------------------------------------------------------------------- |
| `ax.MUON_NS_COEFFS` or `"standard"`   | `(3.4445, -4.7750, 2.0315)`, reused at every iteration. The default.                         |
| `"dion"`                              | A fixed five-iteration schedule. More than five steps raise `ValueError`.                    |
| `"polar_express"`                     | A schedule computed for the requested number of steps by `ax.polar_express_coeffs`.          |
| `(a, b, c)`                           | Your own triple, reused at every iteration.                                                  |
| A sequence of triples, shape `(n, 3)` | An ordered schedule. The first `ns_iters` rows are used, so `n` must be at least `ns_iters`. |

The accepted values are typed `ax.NsCoeffs` (`ax.MuonNsCoeffs` is the same alias). `ax.resolve_ns_coeffs` turns any of
these into the array the optimizers store, and `ax.orthogonalize_via_newton_schulz` runs the iteration on one array:

```python
matrix = jr.normal(jr.key(2), (8, 4))

schedule = ax.resolve_ns_coeffs("polar_express", 8)
assert schedule.shape == (8, 3)
assert len(ax.polar_express_coeffs(num_iters=8)) == 8

orthogonal = ax.orthogonalize_via_newton_schulz(matrix, schedule, ns_steps=8)
assert jnp.allclose(jnp.linalg.svd(orthogonal, compute_uv=False), 1.0, atol=1e-3)

# The default triple is tuned for few iterations: singular values land near one, not on it.
rough = ax.orthogonalize_via_newton_schulz(
    matrix, ax.resolve_ns_coeffs("standard", 5), ns_steps=5
)
singular_values = jnp.linalg.svd(rough, compute_uv=False)
assert jnp.all((singular_values > 0.6) & (singular_values < 1.25))

for name in ("standard", "dion", "polar_express"):
    assert fit(ax.muon(1e-2, ns_coeffs=name)) < start, name
```

### Preconditioning

The iteration needs its input scaled first. `preconditioning` selects how:

| Value         | Scaling                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------ |
| `"frobenius"` | Divide by the Frobenius norm. The default.                                                             |
| `"spectral"`  | Divide by the spectral norm.                                                                           |
| `"aol"`       | Rescale rows inside the first iteration by the inverse square root of the absolute row sums of `X Xᵀ`. |
| `"schatten"`  | Rescale inside the first iteration by the inverse square root of the Frobenius norm of `X Xᵀ`.         |

### Momentum accumulator

`"ema"` accumulates `beta * m + (1 - beta) * g` and bias-corrects where the optimizer uses bias correction.
`"heavy_ball"` accumulates `beta * m + g` with no bias correction. The two values form the `ax.MomentumAccumulator`
type. The argument exists on every optimizer of this family, and on PRISM, Aurora and Pion
([spectral optimizers](spectral.md)). Schedule-Free wrappers keep their own interpolation state and do not expose it.

### Shape scaling and `consistent_rms`

For a leaf of shape `(a, b)`, Muon and its Newton-Schulz variants multiply the direction by `sqrt(max(1, b / a))`, and
RMNP by `sqrt(max(1, a / b))`. Passing `consistent_rms=c` replaces that factor with `sqrt(max(a, b)) * c`, which gives
an exactly orthogonal direction an RMS of `c` whatever its shape. `ax.trasmuon` calibrates its own magnitude and has no
such argument.

```python
assert fit(ax.muon(1e-2, consistent_rms=0.2)) < start
```

## AdamW fallback arguments

Leaves without a matrix layout (here `b`) go to `ax.adamw`. The fallback shares `weight_decay_mask` and `mu_dtype` with
the matrix branch.

| Argument             | Default        | Meaning                                                                                                                                                 |
| -------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `adam_learning_rate` | `None`         | Fallback learning rate. `None` reuses `learning_rate`.                                                                                                  |
| `adam_weight_decay`  | `None`         | Fallback weight decay. `None` reuses `weight_decay`.                                                                                                    |
| `adam_b1`, `adam_b2` | `0.9`, `0.999` | Fallback moment decays.                                                                                                                                 |
| `adam_eps`           | `None`         | `None` reuses `eps`. `ax.rmnp` defaults it to `1e-8`.                                                                                                   |
| `adam_eps_root`      | `0.0`          | Passed to the fallback's `eps_root`.                                                                                                                    |
| `adam_nesterov`      | `None`         | `None` reuses `nesterov`, so with the defaults the fallback is NAdamW. `False` gives AdamW. `ax.trasmuon` has no `nesterov` and defaults it to `False`. |

Every constructor on this page takes these arguments.

```python
assert (
    fit(
        ax.muon(
            1e-2, adam_learning_rate=3e-3, adam_nesterov=False, adam_weight_decay=0.0
        )
    )
    < start
)
```

## Direct transforms

The wrappers above are built from lower-level transforms that you can chain yourself. `ax.scale_by_muon` keeps its state
in an `ax.MuonState` (`count`, `mu`, `ns_coeffs`, `key` and, with Magma, `magma_s`).

| Direction              | Shape factor                | Notes                                                                                       |
| ---------------------- | --------------------------- | ------------------------------------------------------------------------------------------- |
| `ax.scale_by_muon`     | `ax.scale_by_muon_shape`    | Its `weight_decay` is only for the Magma path; chain `optax.add_decayed_weights` otherwise. |
| `ax.scale_by_normuon`  | `ax.scale_by_normuon_shape` | `beta2=None` turns normalization off and `contra_coeff > 0` turns the Contra correction on. |
| `ax.scale_by_trasmuon` | none needed                 | Already calibrated to unit RMS.                                                             |
| `ax.scale_by_rmnp`     | `ax.scale_by_rmnp_shape`    |                                                                                             |

They return a positive, unscaled direction: chain the shape factor, weight decay and `optax.scale_by_learning_rate`
after them. They have no fallback and raise `ValueError` for a leaf without a matrix layout, so give them matrices only
and route the rest yourself, for example with `optax.partition`:

```python
matrix_branch = optax.chain(
    ax.scale_by_muon(ns_coeffs="polar_express"),
    ax.scale_by_muon_shape(),
    optax.add_decayed_weights(1e-4),
    optax.scale_by_learning_rate(1e-2),
)
optimizer = optax.partition(
    {"matrix": matrix_branch, "other": optax.sgd(1e-2)},
    param_labels={"w": "matrix", "b": "other"},
)
assert fit(optimizer) < start

try:
    matrix_branch.update(params, matrix_branch.init(params), params)  # `b` is a vector
except ValueError as error:
    assert "only supports leaves with matrix dimension specs" in str(error)
else:
    raise AssertionError("expected the vector leaf to be rejected")
```

Each direct transform takes `weight_dimension_numbers` in place of the wrapper's `<name>_weight_dimension_numbers`.
[Direct transforms](index.md#direct-scale_by_-transforms) lists the ones of the other families.

## High-rank tensors and layouts

By default only 2D leaves take the matrix update, in the layout
`ax.MatrixDimensionNumbers(reduction_axis=0, output_axis=1)`. To include a tensor of rank three or more, or to change
the layout of a matrix, pass a tree of layouts (or a function returning one) as `muon_weight_dimension_numbers`. The
variants name the argument after themselves: `normuon_…`, `contramuon_…`, `contranormuon_…`, `trasmuon_…` and
`rmnp_weight_dimension_numbers`. `None` in the tree sends a leaf to the fallback.

The shape factors and the row statistics of `ax.rmnp`, `ax.normuon` and `ax.trasmuon` depend on the layout. A weight
stored as `(out, in)`, as in Equinox `Linear` and in the example above, has its axes the other way round from the
default:

```python
layouts = {"w": ax.MatrixDimensionNumbers(reduction_axis=1, output_axis=0), "b": None}
assert fit(ax.rmnp(1e-2, rmnp_weight_dimension_numbers=layouts)) < start
```

[`MatrixDimensionNumbers`](index.md#matrixdimensionnumbers-for-high-rank-tensors) explains the tree and callable forms.
For convolution kernels, [convolutions](convolutions.md) covers `ax.ConvLayout` and the layouts derived from an Equinox
model, including the Fourier treatment that `ax.muon` and `ax.normuon` support.

## On a fine-tuning plan

`axft.MuonConfig` and `axft.NorMuonConfig` select these optimizers for the matrix groups of a plan; see
[fine-tuning optimizers](../finetuning/optimizers.md).

## Evidence

Muon's matrix update is checked against Optax's Muon over five steps on tall and wide weights, RMNP has layout and
shape-scaling checks, and the other variants have their own implementation tests. None has a qualified cross-framework
training trajectory. [Research profiles](../finetuning/research_profiles.md#other-optimizer-families) lists the pinned
upstream code, and [references](references.md#muon-family) the papers.

## Related pages

- [Choosing an optimizer](index.md): comparison table, routing, complex parameters and argument support.
- [Convolutions](convolutions.md): convolution kernels with Muon, NorMuon and the flatten layouts.
- [Wrappers](wrappers.md): `ax.muon_hyperball`, `ax.rmnp_hyperball`, `ax.soda_muon`, `ax.soda_rmnp`.
- [Low-rank and projected optimizers](low_rank.md): Dion, which orthogonalizes a low-rank part of the momentum.
- [Low precision](../low-precision.md): what `mu_dtype` stores.
