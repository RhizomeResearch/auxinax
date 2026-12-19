# Choosing an optimizer

Every optimizer in Auxinax is an `optax.GradientTransformation` with the same `init` / `update` shape, so trying another
one means changing a constructor. This page helps you pick where to start, compares what each optimizer does and stores,
and documents the conventions they share: which leaves get the matrix update, how to describe high-rank tensors, and
which arguments exist where.

## Where to start

Start with `ax.adamw`. It is the reference point for everything else, and the fallback that the matrix optimizers use
for biases and other non-matrix leaves.

- **Optimizer state does not fit.** `mu_dtype=jnp.bfloat16` halves AdamW's moments and `ax.adamw8` stores them at one
  byte per element. `ax.adafactor` factors the second moment, and GaLore and APOLLO keep the moments in a low-rank
  projection. See [Adam family](../reference/adam.md) and [low-rank and projected optimizers](../reference/low-rank.md).
- **Most parameters are weight matrices.** Try `ax.muon`, which orthogonalizes each matrix's momentum. Its variants
  (NorMuon, ContraMuon, TrasMuon, RMNP) are one-constructor swaps to run as experiments against it, and the Dion family
  does a cheaper partial orthogonalization. See [Muon family](../reference/muon.md).
- **You can afford more state and compute per step.** `ax.kron`, `ax.soap` and `ax.shampoo` fit a preconditioner per
  tensor axis. See [preconditioned optimizers](../reference/preconditioned.md).
- **You are exploring update geometry.** `ax.prism`, `ax.aurora` and `ax.pion` shape the singular values of the update
  or of the weight itself. See [spectral optimizers](../reference/spectral.md).

These are research optimizers. The [stability policy](../reference/stability.md) covers their API, state layout and
checkpoints for the 3.x series; it does not promise that a method matches its paper or trains your model well.
[Research profiles](../research/profiles.md) says what each implementation was checked against. Fixed-input reference
comparisons exist for Muon's matrix update (against Optax), Aurora, Kron, TrasMuon, Adafactor, Dion, Dion2, Dion3, Pion,
SOAP, both Shampoo profiles, GaLore, APOLLO and AdamW with Magma. The other matrix optimizers are covered by local tests
of routing, numerical invariants and finite updates. A reference comparison checks update equations over a few steps.
Measure convergence and throughput on your workload and tune the learning rate separately for each method.

Every factory builds an optimizer with the same interface, so trying them all on a small tree is a loop:

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

w_key, x_key, init_key = jr.split(jr.key(0), 3)
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T
params = {"w": 0.1 * jr.normal(init_key, (8, 4)), "b": jnp.zeros((8,))}


def loss_fn(params):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def fit(optimizer, steps=20):
    """Train `params` for a few steps and return the final loss."""
    opt_state = optimizer.init(params)

    @jax.jit
    def step(trained, opt_state):
        grads = jax.grad(loss_fn)(trained)
        updates, opt_state = optimizer.update(grads, opt_state, trained)
        return ax.apply_updates(trained, updates, stochastic=False), opt_state

    trained = params
    for _ in range(steps):
        trained, opt_state = step(trained, opt_state)
    return float(loss_fn(trained))


optimizers = {
    "adamw": ax.adamw(1e-2),
    "adamw8": ax.adamw8(1e-2),
    "adafactor": ax.adafactor(),
    "muon": ax.muon(1e-2),
    "normuon": ax.normuon(1e-2),
    "contramuon": ax.contramuon(1e-2),
    "contranormuon": ax.contranormuon(1e-2),
    "trasmuon": ax.trasmuon(1e-2),
    "rmnp": ax.rmnp(1e-2),
    "pion": ax.pion(1e-2),
    "prism": ax.prism(1e-2),
    "aurora": ax.aurora(1e-2),
    "riemannian_aurora": ax.riemannian_aurora(1e-2),
    "kron": ax.kron(1e-2),
    "soap": ax.soap(1e-2),
    "shampoo": ax.shampoo(1e-2),
    "dion": ax.dion(1e-2),
    "dion2": ax.dion2(1e-2),
    "dion3": ax.dion3(1e-2),
    "galore_adamw": ax.optim.galore.galore_adamw(1e-2, rank=2, min_matrix_size=0),
    "apollo_adamw": ax.optim.apollo.apollo_adamw(1e-2, rank=2),
}
start = float(loss_fn(params))
for name, optimizer in optimizers.items():
    assert fit(optimizer) < start, name
```

Always pass the current parameters as the third argument of `update`. Weight decay, matrix routing and several update
rules read them, and almost every optimizer here raises `ValueError` without them.

The loop shows that every method takes real steps here; it is not a benchmark. The matrix starts at a small random value
because `ax.pion` rotates a weight and cannot move one that is zero.

## Comparison

"Matrix leaves" means real 2D leaves unless you pass layouts ([matrix routing](#matrix-routing-and-the-adamw-fallback)).
"Dense" state has the shape of the parameter.

| Optimizer              | What it does                                                               | Special update on                                                                          | Other leaves                    | State it stores                                                                        | Guide                                            |
| ---------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `ax.adamw`             | Adam with decoupled weight decay, FP32 moment math                         | Every leaf                                                                                 | None                            | Two dense moments                                                                      | [Adam](../reference/adam.md)                     |
| `ax.adamw8`            | AdamW with 8-bit moments                                                   | Every leaf; quantized when it has at least `min_size` elements                             | None                            | Two moments at one byte per element, plus a scale per block                            | [Adam](../reference/adam.md)                     |
| `ax.adafactor`         | Factored second moments, relative step size                                | Every leaf; factored when its two largest axes are large enough                            | None                            | One vector per side of a factored leaf; dense second moment otherwise                  | [Adam](../reference/adam.md)                     |
| `ax.muon`              | Orthogonalizes the momentum with Newton-Schulz iterations                  | Matrix leaves                                                                              | AdamW                           | One dense momentum                                                                     | [Muon](../reference/muon.md)                     |
| `ax.normuon`           | Muon plus a per-row second-moment normalization                            | Matrix leaves                                                                              | AdamW                           | Dense momentum, one value per row                                                      | [Muon](../reference/muon.md)                     |
| `ax.contramuon`        | Muon minus a multiple of the spectrally normalized momentum                | Matrix leaves                                                                              | AdamW                           | Dense momentum                                                                         | [Muon](../reference/muon.md)                     |
| `ax.contranormuon`     | ContraMuon correction, then NorMuon normalization                          | Matrix leaves                                                                              | AdamW                           | Dense momentum, one value per row                                                      | [Muon](../reference/muon.md)                     |
| `ax.trasmuon`          | Muon with RMS calibration and trust-region damping of high-energy columns  | Matrix leaves                                                                              | AdamW                           | Dense momentum, per-row and per-column statistics                                      | [Muon](../reference/muon.md)                     |
| `ax.rmnp`              | Row-normalizes the momentum instead of orthogonalizing it                  | Matrix leaves                                                                              | AdamW                           | One dense momentum                                                                     | [Muon](../reference/muon.md)                     |
| `ax.pion`              | Approximates rotations of the weight on both sides                         | Matrix leaves                                                                              | AdamW (the only decayed leaves) | For an `(a, b)` matrix, one `(a, a)` and one `(b, b)` moment; twice that with `b2` set | [Spectral](../reference/spectral.md)             |
| `ax.prism`             | Anisotropic spectral shaping (`mode="original"` or `"bidirectional"`)      | Matrix leaves                                                                              | AdamW                           | One dense momentum                                                                     | [Spectral](../reference/spectral.md)             |
| `ax.aurora`            | Polar update with leverage-aware balancing for rectangular matrices        | Matrix leaves                                                                              | AdamW                           | One dense momentum                                                                     | [Spectral](../reference/spectral.md)             |
| `ax.riemannian_aurora` | Aurora's more expensive balanced-Stiefel variant                           | Matrix leaves                                                                              | AdamW                           | One dense momentum                                                                     | [Spectral](../reference/spectral.md)             |
| `ax.kron`              | PSGD with a Kronecker-factored preconditioner                              | Every leaf                                                                                 | None                            | Dense momentum, and a dense or diagonal factor per axis                                | [Preconditioned](../reference/preconditioned.md) |
| `ax.soap`              | Adam in the eigenbasis of per-axis statistics                              | Every leaf; vectors and axes above `max_precond_dim` keep the identity basis               | None                            | Two dense moments, and two `(d, d)` FP32 matrices per preconditioned axis of width `d` | [Preconditioned](../reference/preconditioned.md) |
| `ax.shampoo`           | Per-mode inverse-root preconditioning, `profile="scalable"` or `"paper"`   | Every leaf; the scalable profile grafts scalars and leaves with an axis above 4096 instead | None                            | Statistics and inverse roots per block; momentum buffers in the scalable profile       | [Preconditioned](../reference/preconditioned.md) |
| `ax.dion`              | Orthogonalizes a low-rank part of an error-feedback buffer                 | 2D leaves                                                                                  | AdamW                           | Dense buffer and a thin basis                                                          | [Low-rank](../reference/low-rank.md)             |
| `ax.dion2`             | Orthogonalizes the rows or columns with the largest L1 norm                | Leaves of rank two or more                                                                 | AdamW                           | Dense buffer                                                                           | [Low-rank](../reference/low-rank.md)             |
| `ax.dion3`             | Fractional row updates, restarted Gram Newton–Schulz and NorMuon scaling   | Leaves of rank two or more                                                                 | AdamW                           | Dense buffer, one value per row                                                        | [Low-rank](../reference/low-rank.md)             |
| `galore_adamw`         | AdamW in a low-rank projection given by the gradient's singular vectors    | 2D leaves with at least `min_matrix_size` elements                                         | Dense AdamW                     | One basis and two projected moments per projected leaf                                 | [Low-rank](../reference/low-rank.md)             |
| `apollo_adamw`         | Scales the gradient with factors estimated in a random low-rank projection | 2D leaves                                                                                  | Dense AdamW                     | One projection and two rank-sized moments per projected leaf                           | [Low-rank](../reference/low-rank.md)             |

`galore_adamw` and `apollo_adamw` live in `auxinax.optim.galore` and `auxinax.optim.apollo` and are not re-exported from
the top-level package. Every optimizer also stores a step counter, and most a PRNG key.

Everything else on this page is exported from `auxinax` itself. The same objects are grouped by family in the public
submodules of `auxinax.optim`: `adafactor`, `adam`, `adam8`, `apollo`, `aurora`, `cautious`, `codecs`, `convolution`,
`dimension_numbers`, `dion`, `galore`, `hyperball`, `magma`, `muon`, `normuon`, `orthogonalization`, `pion`, `prism`,
`psgd` (Kron), `rmnp`, `sam`, `shampoo`, `soap`, `soda` and `trasmuon`.

## Wrappers

These change how decay, schedules or the gradient itself are handled, on top of a base optimizer:

| Wrapper       | What it changes                                                                                                        | Entry points                                                                                                                                                                                                    | Guide                                                            |
| ------------- | ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Hyperball     | Replaces decoupled weight decay with a projection of each selected logical matrix onto the sphere of its initial norm. | `ax.track3_hyperball`, `ax.apply_hyperball`, `ax.adamw_hyperball`, `ax.muon_hyperball`, `ax.rmnp_hyperball`, `ax.kron_hyperball`, `ax.prism_hyperball`, `ax.aurora_hyperball`, `ax.riemannian_aurora_hyperball` | [Wrappers](../how-to/wrappers.md)                                |
| SODA          | Replaces tuned weight decay with an anchor to the initialization that decays as `1 / (k + 2)`.                         | `ax.soda`, `ax.soda_adam`, `ax.soda_muon`, `ax.soda_rmnp`, `ax.soda_prism`, `ax.soda_kron`                                                                                                                      | [Wrappers](../how-to/wrappers.md)                                |
| Schedule-Free | Replaces the learning-rate schedule with iterate averaging; evaluation uses the averaged parameters.                   | `ax.schedule_free`, `ax.schedule_free_adam`, `ax.schedule_free_prism`, `ax.schedule_free_aurora`, `ax.schedule_free_kron`, `ax.schedule_free_eval_params`                                                       | [Schedules](../how-to/schedules.md)                              |
| SAM and ASAM  | Evaluates the gradient at a perturbed point to favor flat minima.                                                      | `ax.sam_perturbation`, `ax.global_l2_norm`                                                                                                                                                                      | [Wrappers](../how-to/wrappers.md), [SAM steps](../how-to/sam.md) |

## Matrix routing and the AdamW fallback

The Muon family, `ax.prism`, `ax.aurora`, `ax.riemannian_aurora` and `ax.pion` are partitioned optimizers. At `init`
they label each leaf:

- a real 2D leaf goes to the matrix branch;
- every other leaf (vectors, scalars, tensors of rank three or more, and complex leaves) goes to an `ax.adamw` fallback.

No configuration is needed for the common case of matrices and biases. The fallback has its own arguments, prefixed
`adam_`; when left at `None`, `adam_learning_rate` reuses `learning_rate`. `weight_decay_mask` and `mu_dtype` apply to
both branches. [Muon family](../reference/muon.md#adamw-fallback-arguments) has the full table for that family.

The Dion family routes by rank in the same way but takes no layouts ([low-rank optimizers](../reference/low-rank.md)).
`ax.adamw`, `ax.adamw8`, `ax.adafactor`, `ax.kron`, `ax.soap` and `ax.shampoo` apply one rule to every leaf and have no
fallback.

## `MatrixDimensionNumbers` for high-rank tensors

To give a tensor of rank three or more the matrix update, or to change how a matrix is laid out, tell the optimizer
which axes form the two sides of the matrix. `ax.MatrixDimensionNumbers(reduction_axis=0, output_axis=1)` names them;
each can be one axis or a tuple of axes that are flattened together, and any axis named in neither is a batch axis whose
slices are updated as independent matrices.

A bare `MatrixDimensionNumbers` describes a single array. It is not broadcast over a PyTree: for structured parameters
pass a tree with the same structure, holding a spec or `None` (fallback) per leaf, or a function that builds that tree
from the parameters.

```python
kernel_key, _ = jr.split(jr.key(1))
conv_params = {"kernel": jr.normal(kernel_key, (3, 3, 4, 8)), "bias": jnp.zeros((8,))}
conv_grads = jax.tree.map(jnp.ones_like, conv_params)

# A matching tree: height, width and input channels form one side, output channels the other.
layouts = {
    "kernel": ax.MatrixDimensionNumbers(reduction_axis=(0, 1, 2), output_axis=3),
    "bias": None,
}
optimizer = ax.muon(1e-2, muon_weight_dimension_numbers=layouts)
updates, _ = optimizer.update(conv_grads, optimizer.init(conv_params), conv_params)
assert updates["kernel"].shape == (3, 3, 4, 8)


# A function of the parameters: the last axis is the output, every other axis is reduced.
def last_axis_out(tree):
    return jax.tree.map(
        lambda leaf: (
            ax.MatrixDimensionNumbers(tuple(range(leaf.ndim - 1)), leaf.ndim - 1)
            if leaf.ndim >= 2
            else None
        ),
        tree,
    )


optimizer = ax.normuon(1e-2, normuon_weight_dimension_numbers=last_axis_out)
updates, _ = optimizer.update(conv_grads, optimizer.init(conv_params), conv_params)

# A bare spec is rejected for a tree.
try:
    ax.muon(1e-2, muon_weight_dimension_numbers=ax.MatrixDimensionNumbers(0, 1)).init(
        conv_params
    )
except ValueError as error:
    assert "bare specs are not broadcast" in str(error)
else:
    raise AssertionError("expected a bare spec to be rejected")
```

With a function, pass `params` to `update`: the layouts are resolved from them.

| Name                                                                               | What it is                                                                                                        |
| ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `ax.MatrixDimensionNumbers`                                                        | The spec, a named tuple of `reduction_axis` and `output_axis`.                                                    |
| `ax.MuonDimensionNumbers`, `ax.PrismDimensionNumbers`, `ax.AuroraDimensionNumbers` | Aliases of `ax.MatrixDimensionNumbers`, kept so code can name the optimizer it configures.                        |
| `ax.WeightDimNumOrFn`                                                              | Type alias of what the argument accepts: a spec, an `ax.ConvLayout`, a tree of them, or a function returning one. |

The argument is named after the optimizer ([argument support](#argument-support)). For convolution kernels, prefer
`ax.ConvLayout` and `ax.equinox_convolution_spec`, which know about groups and channel packing and can build the tree
from an Equinox model; see [convolutions](../how-to/convolutions.md).

## Direct `scale_by_*` transforms

Each partitioned optimizer is assembled from a lower-level transform that computes only the matrix direction:

| Family                               | Direct transforms                                                                                                                                                                             |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Muon](../reference/muon.md)         | `ax.scale_by_muon`, `ax.scale_by_normuon`, `ax.scale_by_trasmuon`, `ax.scale_by_rmnp`, with the shape factors `ax.scale_by_muon_shape`, `ax.scale_by_normuon_shape`, `ax.scale_by_rmnp_shape` |
| [Spectral](../reference/spectral.md) | `ax.scale_by_prism`, `ax.scale_by_aurora`, `ax.scale_by_riemannian_aurora`, `ax.scale_by_pion`                                                                                                |

Use them to build a chain with your own fallback, decay or learning-rate handling. They differ from the wrappers in two
ways:

- **No fallback.** A direct matrix transform raises `ValueError` for any updated leaf without a matrix layout, instead
  of silently treating it some other way. Give it matrices only (or layouts for every leaf) and route the rest yourself,
  for example with `optax.partition`. [Muon family](../reference/muon.md#direct-transforms) has a worked chain.
- **`weight_dimension_numbers`** replaces the wrapper's prefixed argument and takes the same values.

`ax.scale_by_adam` and `ax.scale_by_kron` apply to every leaf and have no such restriction. `ax.apply_hyperball` and
`ax.scale_by_pion` are terminal: they return the final parameter delta and must not be followed by a learning-rate
transform ([wrappers](../how-to/wrappers.md), [spectral optimizers](../reference/spectral.md)).

## Complex parameters

For a real loss,
[JAX returns the conjugate of the steepest ascent direction](https://docs.jax.dev/en/latest/301/cookbook.html#complex-numbers-and-differentiation)
on complex leaves. [Fine-tuning steps](../how-to/training-steps.md) handle this conversion. If you call
`optimizer.update` yourself, conjugate the result of `jax.grad` once. Conjugation leaves real gradients unchanged.

```python
z = jnp.full((2, 2), 1j, dtype=jnp.complex64)


def energy(z):
    return jnp.sum(jnp.abs(z) ** 2)


optimizer = ax.kron(0.1, preconditioner_update_probability=0.0)
grads = jax.tree.map(jnp.conj, jax.grad(energy)(z))
delta, _ = optimizer.update(grads, optimizer.init(z), z)
assert energy(ax.apply_updates(z, delta, stochastic=False)) < energy(z)
```

Choose the transform according to the leaves it will receive.

| Surface                                                                                         | Complex-parameter policy                        |
| ----------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `ax.adamw` (`caution=False`, plain dtype `mu_dtype`), `ax.scale_by_adam`, with or without Magma | Supported                                       |
| `ax.kron`, `ax.scale_by_kron` without a state codec                                             | Supported with complex64 factors                |
| Muon family, `ax.prism`, `ax.aurora`, `ax.riemannian_aurora`, `ax.pion` wrappers                | Complex leaves route to the AdamW fallback      |
| Direct transforms for the Muon family, PRISM, Aurora and Pion                                   | Rejected                                        |
| SAM / ASAM and global-norm clipping                                                             | Supported with Hermitian magnitude              |
| Plain fine-tuning AdamW (`caution=False`, without `StateQuantizationConfig`), including masters | Supported; complex leaves keep complex masters  |
| Any optimizer or plan with a `StateCodec` (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`)   | Rejected (`ValueError`)                         |
| `ax.adamw8`, APOLLO, GaLore, SODA, Schedule-Free and Hyperball                                  | Rejected before real-only state or update casts |
| `ax.adafactor`, `ax.soap`, `ax.shampoo`, `ax.adamw(caution=True)`, `ax.cautious_preconditioner` | Rejected at `init` (and `update` for cautious)  |
| `ax.dion`, `ax.dion2`, `ax.dion3`                                                               | Complex matrices rejected at `init`             |

## Gradient clipping arguments

`ax.prism`, `ax.aurora`, `ax.riemannian_aurora` and `ax.kron` have built-in protection against gradient spikes, as do
their direct transforms and their Hyperball, SODA and Schedule-Free wrappers:

| Argument                      | Default            | Meaning                                                                                                                                                                                    |
| ----------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `raw_global_grad_clip`        | `None`             | Threshold on the global L2 norm of the incoming gradients, checked before the optimizer step. `None` disables the check.                                                                   |
| `permissive_spike_protection` | `True`             | What happens above the threshold. `True` rescales the gradients to the threshold and proceeds. `False` skips the step: the update is zero and the optimizer state is kept.                 |
| `grad_clip_max_amps`          | `(2.0, 10.0)`      | Clipping of the optimizer's output, per tensor: scale it so its RMS is at most the first value, then clamp each element to the second. A single float sets the RMS bound and keeps `10.0`. |
| `grad_clip_mode`              | `"per_tensor_rms"` | `ax.kron` family only. `"global_rms"` applies one scale to all tensors so their joint RMS is at most the first value of `grad_clip_max_amps`, with no element clamp.                       |

When `raw_global_grad_clip` is set, a nonfinite norm rejects the step even in permissive mode. Every branch returns zero
and keeps its optimizer state. Finite gradients retain their input dtype after clipping. `ax.kron` accepts a clipped
step in permissive mode only while the refit probability is `1.0`. On PRISM and Aurora `grad_clip_max_amps=None`
disables output clipping, which otherwise runs before weight decay.

The Adam family, the Muon family, `ax.pion`, `ax.soap`, `ax.shampoo`, the Dion family, GaLore and APOLLO take none of
these arguments. Chain `optax.clip_by_global_norm` in front of them, or on a fine-tuning plan set the clipping in the
builder or with `axft.GradientPolicy` ([gradient policy](../how-to/configuration.md#gradient-policy)).

## Argument support

Which shared arguments each factory accepts, read from the signatures:

| Optimizer                                                                   | `mu_dtype` | `use_magma`      | `axis_name` | `weight_decay_mask` | Layout argument                                                                |
| --------------------------------------------------------------------------- | ---------- | ---------------- | ----------- | ------------------- | ------------------------------------------------------------------------------ |
| `ax.adamw`                                                                  | yes        | yes              | yes         | yes                 |                                                                                |
| `ax.adamw8`                                                                 |            | `quantize=False` | yes         | yes                 |                                                                                |
| `ax.adafactor`                                                              |            |                  |             |                     |                                                                                |
| `ax.muon`                                                                   | yes        | yes              | yes         | yes                 | `muon_weight_dimension_numbers`                                                |
| `ax.normuon`, `ax.contramuon`, `ax.contranormuon`, `ax.trasmuon`, `ax.rmnp` | yes        |                  |             | yes                 | `<name>_weight_dimension_numbers`, for example `rmnp_weight_dimension_numbers` |
| `ax.pion`                                                                   | yes        |                  |             | yes                 | `pion_weight_dimension_numbers`                                                |
| `ax.prism`                                                                  | yes        | yes              | yes         | yes                 | `prism_weight_dimension_numbers`                                               |
| `ax.aurora`, `ax.riemannian_aurora`                                         | yes        | yes              | yes         | yes                 | `aurora_weight_dimension_numbers`                                              |
| `ax.kron`                                                                   | yes        | yes              | yes         | yes                 |                                                                                |
| `ax.soap`, `ax.shampoo`                                                     |            |                  |             |                     |                                                                                |
| `ax.dion`, `ax.dion2`, `ax.dion3`                                           |            |                  |             |                     |                                                                                |
| `galore_adamw`, `apollo_adamw`                                              | yes        |                  |             | yes                 |                                                                                |

Notes on the columns:

- **`use_magma`** comes with `magma_p`, `magma_tau` and `key` ([Magma](../reference/adam.md#magma)). Passing
  `use_magma=True` together with a `StateCodec` (including quantized `ax.adamw8`) raises `ValueError`.
- **`axis_name`** names a mapped device axis for cross-device reductions. On `ax.adamw`, `ax.adamw8` (`quantize=False`),
  and `ax.muon` only Magma reads it (`caution=True` rejects `axis_name`). The Dion family uses `replica_axis_name`
  instead, and `ax.adamw(caution=True)`, `ax.adamw8(caution=True)`, and `ax.cautious_preconditioner` use
  `partition_axis_names`. See [multi-device training](../how-to/distributed.md).
- **`weight_decay_mask`** is a tree of booleans, or a function of the parameters returning one; `True` leaves decay.
  Optimizers without it decay every leaf they decay at all.

You can check any argument the same way this table was built:

```python
import inspect


def accepts(factory, argument):
    return argument in inspect.signature(factory).parameters


assert accepts(ax.muon, "use_magma") and not accepts(ax.normuon, "use_magma")
assert accepts(ax.kron, "grad_clip_mode") and not accepts(ax.prism, "grad_clip_mode")
assert accepts(ax.aurora, "raw_global_grad_clip") and not accepts(
    ax.muon, "raw_global_grad_clip"
)
assert not accepts(ax.dion, "mu_dtype") and accepts(
    ax.optim.galore.galore_adamw, "mu_dtype"
)
```

## Low-precision state

`mu_dtype` (`MomentStorage`) accepts either a JAX floating dtype or an immutable `ax.StateCodec` (`ax.CompandedCodec`,
`ax.SplitCodec`, `ax.Blockwise8Codec`, `ax.PairedStateCodec`, or `auxinax.integrations.lignax.LignaxQSpecCodec`). It
controls how momentum-like state is stored, not how it is computed: reductions, moments and matrix iterations run in
FP32 whatever the parameter or state storage format. `mu_dtype=jnp.bfloat16` stores the selected state in BF16 with
stochastic rounding; `ax.CompandedCodec()` stores 8-bit groupwise companded EMA moments (1.06 B/elem); `ax.SplitCodec()`
stores 24-bit `bf16+int8` moments (3 B/elem, supported on both EMA and heavy-ball/Lie-algebra/projected accumulators);
`ax.Blockwise8Codec()` backs `ax.adamw8`. Heavy-ball accumulators, `ax.pion`, `galore_adamw`, and `apollo_adamw` reject
EMA-only 8-bit codecs and accept `ax.SplitCodec` (deterministic only for GaLore and APOLLO).
[Low precision](low-precision.md) has the full compatibility table, together with `ax.apply_updates`, split `bf16+int8`
master parameters, and stochastic rounding of BF16 parameters.

## Related pages

- [Getting started](../getting-started.md): the training loop these optimizers plug into.
- [Convolutions](../how-to/convolutions.md): layouts for convolution kernels.
- [Fine-tuning optimizers](../how-to/optimizers.md): selecting any of these on a plan with `method=`.
- [References](../research/references.md): papers and upstream implementations.
