# Low-rank and projected optimizers

These optimizers work on a reduced view of each weight matrix: a low-rank factorization, a subset of rows or columns, or
a projection of the gradient. The Dion family (`ax.dion`, `ax.dion2`, `ax.dion3`) reduces the cost of Muon-style
orthogonalization. GaLore and APOLLO reduce the memory of AdamW's moments. Read this page when full-size
orthogonalization or two full-size moments per matrix is what you cannot afford.

## Dion

`ax.dion` orthogonalizes a rank-`r` approximation of the momentum instead of the whole matrix. It keeps a dense FP32
buffer of accumulated gradients and a thin basis. Each step runs a power iteration on the buffer, orthogonalizes the
left factor with a QR decomposition, applies the resulting low-rank direction, and subtracts a `(1 - mu)` fraction of
the low-rank part from the buffer so that what was not applied stays for later steps (error feedback).

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

w_key, x_key = jr.split(jr.key(0))
inputs = jr.normal(x_key, (256, 64))
targets = inputs @ jr.normal(w_key, (128, 64)).T / 8
params = {"w": jnp.zeros((128, 64)), "b": jnp.zeros((128,))}
tree_state_nbytes = (
    ax.optim.adam8.tree_state_nbytes
)  # array bytes held by an optimizer state


def loss_fn(params):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def fit(optimizer, steps=20):
    """Train `params` for a few steps. Returns the final loss and the optimizer state."""
    opt_state = optimizer.init(params)

    @jax.jit
    def step(trained, opt_state):
        grads = jax.grad(loss_fn)(trained)
        updates, opt_state = optimizer.update(grads, opt_state, trained)
        return ax.apply_updates(trained, updates, stochastic=False), opt_state

    trained = params
    for _ in range(steps):
        trained, opt_state = step(trained, opt_state)
    return float(loss_fn(trained)), opt_state


start = float(loss_fn(params))
loss, dion_state = fit(ax.dion(learning_rate=1e-2, rank_fraction=0.25))
print(f"Dion: {start:.3f} -> {loss:.3f}")
assert loss < start

matrix_state = dion_state[0].inner_states["matrix"].inner_state["w"]
print(matrix_state.momentum.shape, matrix_state.basis.shape)
```

```text
(128, 64) (64, 16)
```

The rank is `rank_fraction` times the shorter side, here `0.25 * 64 = 16`.

## Switch to Dion2 or Dion3

Dion2 and Dion3 keep the full-size buffer but orthogonalize only a subset of its rows or columns each step:

```python
variants = {
    "Dion2": ax.dion2(1e-2, fraction=0.25),
    "Dion3": ax.dion3(1e-2, fraction=0.25),
    "Dion2, four row shards": ax.dion2(1e-2, selection_axis="rows", selection_shards=4),
}
for name, optimizer in variants.items():
    loss, _ = fit(optimizer)
    print(f"{name}: {loss:.3f}")
    assert loss < start, name
```

| Optimizer  | What it selects each step                                                                                                                   | What it keeps for later                                                                            | State per matrix (FP32)                             |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `ax.dion`  | The rank-`r` part of the buffer found by `power_iters` power iterations, `r = rank_fraction * min(rows, columns)`.                          | The buffer minus `(1 - mu)` times that low-rank part, and the right factor as the next basis.      | Dense buffer and a `(min(rows, columns), r)` basis. |
| `ax.dion2` | The `fraction` of slices with the largest L1 norm along `selection_axis`. They are orthogonalized with five Polar Express iterations.       | Selected slices scaled by `ef_decay`; unselected slices in full.                                   | Dense buffer.                                       |
| `ax.dion3` | The `fraction` of rows with the largest L1 norm, orthogonalized using restarted Gram Newton–Schulz, then normalized using per-row variance. | Selected rows scaled by `mu`; unselected rows in full. Variance is updated for selected rows only. | Dense buffer and one variance per row.              |

What the three share:

- **Routing.** 2D leaves take the Dion update; vectors and scalars use an AdamW fallback with FP32 moments (`adam_b1`,
  `adam_b2`). Dion2 and Dion3 also take leaves of rank three or more, treating the leading axes as a batch of
  independent matrices. `ax.dion` sends those to the fallback. There is no `*_weight_dimension_numbers` argument; for
  convolution kernels use `ax.partition_convolutions` ([convolutions](convolutions.md)).
- **Defaults.** `learning_rate=0.01` and `weight_decay=0.01`. The decay is a float, applies to every leaf including the
  fallback's, and is multiplied by the learning rate. There is no `weight_decay_mask`, `mu_dtype` or Magma.
- **Shape factor.** The matrix direction is multiplied by `sqrt(rows / columns)`. On Dion2 and Dion3,
  `adjust_lr="rms_norm"` uses `0.2 * sqrt(max(rows, columns))` instead and `adjust_lr=None` uses one.
- **Precision.** Gradients are cast to FP32 and all state is FP32. Complex and empty matrices are rejected.

| Argument                 | On               | Default     | Meaning                                                                                                                        |
| ------------------------ | ---------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `rank_fraction`          | `dion`           | `0.25`      | Rank as a fraction of the shorter side, in `(0, 1]`. The Microsoft reference defaults to full rank.                            |
| `rank_multiple_of`       | `dion`           | `1`         | Round the rank up to a multiple of this.                                                                                       |
| `power_iters`            | `dion`           | `1`         | Power-iteration passes per step.                                                                                               |
| `mu`                     | `dion`, `dion3`  | `0.95`      | Damping of the applied part of the buffer.                                                                                     |
| `key`                    | `dion`           | `None`      | PRNG key for the random initial basis. `None` seeds it from `42`.                                                              |
| `fraction`               | `dion2`, `dion3` | `0.25`      | Fraction of slices selected each step, in `(0, 1]`.                                                                            |
| `ef_decay`               | `dion2`          | `0.95`      | Factor applied to the selected slices of the buffer.                                                                           |
| `selection_axis`         | `dion2`          | `"shorter"` | `"rows"`, `"columns"`, or `"shorter"` to pick among the slices of the shorter axis.                                            |
| `muon_beta2`             | `dion3`          | `0.95`      | Decay of the per-row variance.                                                                                                 |
| `selection_shards`       | `dion2`, `dion3` | `1`         | Number of contiguous partitions of the selection axis that each get their own top-k quota.                                     |
| `use_gram_newton_schulz` | `dion3`          | `True`      | Use the restarted Gram recurrence on rectangular selections. False selects Dion2's standard Polar Express path.                |
| `use_symmetric_kernels`  | `dion3`          | `True`      | Use triangular CUDA products on eligible local matrices. False requests dense XLA contractions.                                |
| `polar_dtype`            | `dion3`          | `"float32"` | Storage precision within the polynomial. `"float16"` selects the authors' working precision. Norms and accumulations use FP32. |
| `replica_axis_name`      | all three        | `None`      | Mapped data-parallel axis to average over. See below.                                                                          |

`help(ax.dion)`, `help(ax.dion2)` and `help(ax.dion3)` show the full signatures.

### Dion3 orthogonalization

For a rectangular selection, Dion3 forms a Gram matrix on its shorter axis, applies two Polar Express iterations,
rebuilds the rectangular iterate and its Gram, then applies the remaining three iterations. Square selections use the
direct polynomial with the same coefficients. The row-selection, error-feedback and variance rules apply with either
backend. To use the paper's Algorithm 3 working precision and normalization offset, set
`ax.dion3(polar_dtype="float16", eps=1e-7)`. Auxinax defaults to FP32 and `eps=1e-8`. The reference communicates
selected buffers in BF16. Auxinax keeps them in FP32 around the polynomial.

On NVIDIA GPUs with compute capability 8.0 or later, the symmetric kernel schedules one block per lower-triangular tile,
accumulates in FP32 and writes both halves. It is eligible when both dimensions of the selected matrix are at least 256.
Global multi-device meshes use partitionable XLA contractions. With explicit mesh axes, run init and update inside
`with jax.set_mesh(mesh)`. Independent matrices in a manual `jax.shard_map` can use the triangular kernel per device.
The two controls and precision setting are also available on `axft.Dion3Config`. JAX 0.12.1 deprecates the Pallas Triton
backend used by this kernel. Installations without that module use dense XLA contractions. `use_symmetric_kernels=False`
selects that portable path explicitly. [JAX Pallas changelog](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html)
[Dion3 paper, sections 4–6](https://arxiv.org/html/2608.11612v1) and
[H100 timing and memory](../../benchmarks/finetuning/README.md#dion3-fractional-updates-and-gram-newtonschulz).

### Sharded and replicated training

For globally sharded parameters under `jax.jit`, initialize on the mesh and pass global gradients; nothing else is
needed. Two arguments exist for the other cases ([multi-device training](../distributed.md)):

- `selection_shards` controls Dion2 and Dion3 selection. The default, `1`, is an exact global top-k. Setting it to the
  number of partitions of the selection axis (with `selection_axis="rows"` on Dion2) gives each contiguous partition its
  own quota, which reproduces the reference implementation's shard-local selection. Changing the count can change which
  slices are updated.
- `replica_axis_name` is for a mapped step where each replica holds its own local gradient and the weights are
  replicated. Pass the unreduced local gradients. `ax.dion` then averages its two thin factors across replicas instead
  of the gradient whenever that is the smaller payload; Dion2 and Dion3 average the gradient before selecting. Leave it
  unset for ordinary global arrays.

## What the Dion family saves

Dion does not shrink the optimizer state: each of the three keeps one dense FP32 buffer per matrix, as Muon keeps one
momentum. What changes is the work per step and, for `ax.dion` on replicated weights, what has to be communicated. On
the original standard-NS [two-L40S benchmark](../../benchmarks/finetuning/README.md#two-l40s-gpus) (one replicated
512-by-512 matrix, rank and selection fraction 1/8, one shared learning rate on a quadratic):

| Method      | Persistent optimizer KiB per replica | XLA temporary KiB | All-reduce operands per step |
| ----------- | -----------------------------------: | ----------------: | ---------------------------- |
| `muon`      |                               1024.0 |            3072.8 | one of shape (512, 512)      |
| `dion`      |                               1152.0 |            4096.5 | two of shape (512, 64)       |
| `dion2`     |                               1024.0 |             290.8 | one of shape (512, 512)      |
| `dion3`     |                               1026.0 |             291.0 | one of shape (512, 512)      |
| `adafactor` |                                  4.0 |            1027.0 | one of shape (512, 512)      |

The benchmark page also reports step times and steps to a loss target. It is one quadratic at one shared learning rate,
so read the table as a cost profile and not as a ranking.

## GaLore and APOLLO

GaLore and APOLLO are AdamW variants that keep their moments in a rank-`r` projection of each matrix's gradient. They
are importable from their modules, `auxinax.optim.galore` and `auxinax.optim.apollo`, and are not re-exported from the
top-level package. Both return a complete optimizer: the learning rate and weight decay are applied inside, so do not
chain `optax.scale_by_learning_rate` after them.

```python
galore_adamw = ax.optim.galore.galore_adamw
apollo_adamw = ax.optim.apollo.apollo_adamw

_, adamw_state = fit(ax.adamw(1e-2))
projected = {
    "GaLore": galore_adamw(1e-2, rank=8),
    "APOLLO": apollo_adamw(1e-2, rank=8),
    "APOLLO-Mini": apollo_adamw(1e-2, mini=True),
}
print("AdamW", tree_state_nbytes(adamw_state))
for name, optimizer in projected.items():
    loss, state = fit(optimizer)
    assert loss < start, name
    print(name, tree_state_nbytes(state))
```

```text
AdamW 66572
GaLore 11268
APOLLO 11276
APOLLO-Mini 2316
```

|                          | `galore_adamw`                                                                                    | `apollo_adamw`                                                                                                  |
| ------------------------ | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Projection               | Top singular vectors of the gradient, recomputed by SVD every `update_interval` updates.          | A Gaussian random matrix, redrawn every `projection_refresh_interval` updates. No SVD.                          |
| Update                   | Adam step in the projected coordinates, mapped back to the full matrix and multiplied by `scale`. | The raw gradient, scaled per channel (or per tensor) by the ratio of projected Adam step to projected gradient. |
| Projected leaves         | 2D leaves with at least `min_matrix_size` elements.                                               | Every 2D leaf.                                                                                                  |
| Other leaves             | Dense AdamW moments.                                                                              | Dense AdamW moments.                                                                                            |
| State per projected leaf | One basis and two moments in projected coordinates.                                               | One projection, two moments of shape `(rank, longer side)`, and one scalar norm.                                |

Both project and accumulate in FP32 and emit FP32 updates for BF16 and FP16 gradients; `mu_dtype` (default FP32) is a
plain cast of the stored moments. Both default to `eps=1e-6` and `weight_decay=0.0`, accept `weight_decay_mask`, and
reject complex parameters. `update` needs `params` when weight decay is nonzero.

| `galore_adamw` argument  | Default               | Meaning                                                                                                                        |
| ------------------------ | --------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `rank`                   | required              | Projection rank, capped at the shorter side.                                                                                   |
| `update_interval`        | `200`                 | Updates between SVD refreshes of the basis.                                                                                    |
| `scale`                  | `1.0`                 | Multiplier of the reconstructed update.                                                                                        |
| `projection`             | `"std"`               | `"std"` is the authors' side; `"auto"` picks the side with the smaller state; `"left"`, `"right"` and `"two_sided"` force one. |
| `state_on_basis_refresh` | `"reuse_coordinates"` | What happens to the moments at a refresh: keep them, `"reset"` them to zero, or `"transport"` them into the new basis.         |
| `min_matrix_size`        | `4096`                | Smaller 2D leaves keep dense moments.                                                                                          |
| `canonicalize_basis`     | `False`               | Fix the sign of each singular vector, for reproducible bases.                                                                  |

| `apollo_adamw` argument       | Default     | Meaning                                                                                                                      |
| ----------------------------- | ----------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `rank`                        | `256`       | Projection rank, capped at the shorter side.                                                                                 |
| `projection_refresh_interval` | `200`       | Updates between redraws of the projection. `None` keeps the initial draw.                                                    |
| `projection_seed`             | `0`         | Seed of the projection draws.                                                                                                |
| `scaling`                     | `"channel"` | `"channel"` or `"tensor"`: one scaling factor per channel, or one per matrix.                                                |
| `mini`                        | `False`     | APOLLO-Mini: rank one, tensor scaling, and a default `scale` of 128.                                                         |
| `scale`                       | `None`      | The update is multiplied by `sqrt(scale)`. `None` means `1.0`, or `128.0` with `mini=True`.                                  |
| `norm_growth_limiter`         | `1.01`      | Largest factor by which the update norm may grow from one step to the next. `disable_norm_growth_limiter=True` turns it off. |

`help(galore_adamw)` and `help(apollo_adamw)` show the full signatures, including the Adam arguments `b1`, `b2` and
`eps_root`.

### The memory trade

The gradient is still computed at full size and the weights are still updated at full size. What shrinks is the
persistent moment state. The two modules export estimators that need no allocation:

```python
shape = (4096, 1024)
dense_adamw = 2 * 4096 * 1024 * 4
galore_bytes = ax.optim.galore.projected_state_nbytes(shape, rank=128)
apollo_bytes = ax.optim.apollo.apollo_state_nbytes(shape, rank=256)
mini_bytes = ax.optim.apollo.apollo_state_nbytes(shape, mini=True)
print(dense_adamw, galore_bytes, apollo_bytes, mini_bytes)
```

```text
33554432 4718592 9437188 36868
```

GaLore pays for it with an SVD of each projected gradient at every refresh, and between refreshes its update is confined
to the current subspace. APOLLO needs no decomposition and keeps a full-rank update, but uses the moments only to scale
the gradient. [Memory](../finetuning/memory.md) shows how to estimate and measure the state of a whole plan, including
these methods.

## On a fine-tuning plan

`axft.DionConfig`, `axft.Dion2Config`, `axft.Dion3Config`, `axft.GaLoreConfig` and `axft.APOLLOConfig` select these
methods with `axft.compile_optimizer(plan, method=...)`; see [fine-tuning optimizers](../finetuning/optimizers.md). The
reference traces each one is checked against, and where they deviate from upstream, are in research profiles:
[Adafactor and the Dion family](../finetuning/research_profiles.md#adafactor-and-the-dion-family) and
[tensor and projected optimizers](../finetuning/research_profiles.md#tensor-and-projected-optimizers).

## Related pages

- [Choosing an optimizer](index.md): comparison table and shared conventions.
- [Muon family](muon.md): full-matrix orthogonalization, and NorMuon, which Dion3 borrows its normalization from.
- [Adam family](adam.md): Adafactor, the other way to shrink second-moment state.
- [Multi-device training](../distributed.md): meshes, mapped axes and sharded resume.
- [References](references.md): Dion, Dion3, GaLore and APOLLO papers and upstream code.
