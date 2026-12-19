# Low-rank and projected optimizers

Choose the method according to which part of training is expensive.

- If Muon-style orthogonalization dominates the step, start with `ax.dion3(fraction=0.25)`. Try `ax.dion2` for slice
  selection without per-row normalization, or `ax.dion` for low-rank communication between replicas.
- If AdamW moments dominate device memory, compare the [state estimates](#the-memory-trade) for GaLore and APOLLO. Start
  with FP32 moments and a rank well below the shorter matrix dimension. Measure held-out loss, peak memory and step time
  over at least one projection refresh.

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
from auxinax.optim.codecs import tree_state_nbytes

w_key, x_key = jr.split(jr.key(0))
inputs = jr.normal(x_key, (256, 64))
targets = inputs @ jr.normal(w_key, (128, 64)).T / 8
params = {"w": jnp.zeros((128, 64)), "b": jnp.zeros((128,))}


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

Multiply the shorter side by `rank_fraction`, round up to a multiple of `rank_multiple_of` and cap the result at the
shorter side. Here `0.25 * 64 = 16`. For reproducible initialization, pass a typed JAX key such as `key=jr.key(42)`. A
[legacy key](https://docs.jax.dev/en/latest/jax.random.html) requires the same default PRNG implementation that
generated it.

## Switch to Dion2 or Dion3

Dion2 and Dion3 keep the full buffer. Each step orthogonalizes the selected rows or columns.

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

| Optimizer  | What it selects each step                                                                                                                   | What it keeps for later                                                                               | State per matrix (FP32)                             |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `ax.dion`  | The rank-`r` part of the buffer found by `power_iters` power iterations.                                                                    | The buffer minus `(1 - mu)` times that low-rank part, and the right factor as the next basis.         | Dense buffer and a `(min(rows, columns), r)` basis. |
| `ax.dion2` | The `fraction` of slices with the largest L1 norm along `selection_axis`. They are orthogonalized with five Polar Express iterations.       | Selected slices scaled by `ef_decay` and unselected slices in full.                                   | Dense buffer.                                       |
| `ax.dion3` | The `fraction` of rows with the largest L1 norm, orthogonalized using restarted Gram Newton–Schulz, then normalized using per-row variance. | Selected rows scaled by `mu` and unselected rows in full. Variance is updated for selected rows only. | Dense buffer and one variance per row.              |

All three share the following conventions.

- **Routing.** Matrix leaves take the Dion update. Vectors and scalars use an AdamW fallback with FP32 moments
  (`adam_b1`, `adam_b2`). Dion2 and Dion3 treat the leading axes of higher-rank tensors as a batch of independent
  matrices. `ax.dion` sends those tensors to AdamW. For convolution kernels use
  [`ax.partition_convolutions`](../how-to/convolutions.md).
- **Defaults.** `learning_rate=0.01` and `weight_decay=0.01`. The decay is a float, applies to every leaf including the
  fallback's, and is multiplied by the learning rate. There is no `weight_decay_mask`, `mu_dtype` or Magma.
- **Shape factor.** The matrix direction is multiplied by `sqrt(rows / columns)`. On Dion2 and Dion3,
  `adjust_lr="rms_norm"` uses `0.2 * sqrt(max(rows, columns))` instead and `adjust_lr=None` uses one.
- **Precision.** The matrix state and gradient accumulation use FP32. Power-of-two rescaling protects the QR
  factorization and polar normalization from overflow when finite BF16 gradients have large magnitudes. Dion2 and Dion3
  rescale L1 scores by a common factor to preserve the ranking. Complex and empty matrices are rejected.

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
The same controls are available on `axft.Dion3Config`. The Pallas Triton backend is
[deprecated](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html). Installations without
`jax.experimental.pallas.triton` use dense XLA contractions. Set `use_symmetric_kernels=False` to select this path
explicitly. Compare the [Dion3 paper, sections 4–6](https://arxiv.org/html/2608.11612v1) with the
[H100 timing and memory measurements](../../benchmarks/finetuning/README.md#dion3-fractional-updates-and-gram-newtonschulz).

### Sharded and replicated training

For globally sharded parameters under `jax.jit`, initialize on the mesh and pass global gradients. The following
arguments control [multi-device training](../how-to/distributed.md).

- `selection_shards` controls Dion2 and Dion3 selection. The default, `1`, is an exact global top-k. Setting it to the
  number of partitions of the selection axis (with `selection_axis="rows"` on Dion2) gives each contiguous partition its
  own quota, which reproduces the reference implementation's shard-local selection. Changing the count can change which
  slices are updated.
- `replica_axis_name` is for a mapped step where each replica holds its own local gradient and the weights are
  replicated. Pass the unreduced local gradients. `ax.dion` then averages its two thin factors across replicas instead
  of the gradient whenever that is the smaller payload. Dion2 and Dion3 average the gradient before selecting. Leave it
  unset for ordinary global arrays.

## What the Dion family saves

Each variant retains one dense FP32 buffer per matrix. The savings come from the reduced orthogonalization work and, for
`ax.dion` on replicated weights, a smaller communication payload. The original standard Newton–Schulz
[two-L40S benchmark](../../benchmarks/finetuning/README.md#two-l40s-gpus) used one replicated 512-by-512 matrix, rank
and selection fraction 1/8 and a shared learning rate on a quadratic.

| Method      | Persistent optimizer KiB per replica | XLA temporary KiB | All-reduce operands per step |
| ----------- | -----------------------------------: | ----------------: | ---------------------------- |
| `muon`      |                               1024.0 |            3072.8 | one of shape (512, 512)      |
| `dion`      |                               1152.0 |            4096.5 | two of shape (512, 64)       |
| `dion2`     |                               1024.0 |             290.8 | one of shape (512, 512)      |
| `dion3`     |                               1026.0 |             291.0 | one of shape (512, 512)      |
| `adafactor` |                                  4.0 |            1027.0 | one of shape (512, 512)      |

The benchmark page also reports step times and steps to a loss target. Repeat the comparison on your own model and
learning-rate schedule.

## GaLore and APOLLO

Both methods keep AdamW moments in a rank-`r` projection of each eligible gradient. Import them from
`auxinax.optim.galore` and `auxinax.optim.apollo`. Each optimizer applies the learning rate and weight decay internally.
Chaining `optax.scale_by_learning_rate` would apply the schedule twice.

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
APOLLO 11284
APOLLO-Mini 2324
```

|                          | `galore_adamw`                                                                                    | `apollo_adamw`                                                                                                  |
| ------------------------ | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Projection               | Top singular vectors of the gradient, recomputed by SVD every `update_interval` updates.          | A Gaussian random matrix, redrawn every `projection_refresh_interval` updates. No SVD.                          |
| Update                   | Adam step in the projected coordinates, mapped back to the full matrix and multiplied by `scale`. | The raw gradient, scaled per channel (or per tensor) by the ratio of projected Adam step to projected gradient. |
| Projected leaves         | 2D leaves with at least `min_matrix_size` elements.                                               | Every 2D leaf.                                                                                                  |
| Other leaves             | Dense AdamW moments.                                                                              | Dense AdamW moments.                                                                                            |
| State per projected leaf | One or two bases and two moments in projected coordinates.                                        | One projection, two moments of shape `(rank, longer side)`, and one scalar norm.                                |

Both project and accumulate in FP32 and emit FP32 updates for BF16 and FP16 gradients. Apply updates to FP32 masters
before rounding the visible weights. `mu_dtype` controls storage of both moments. It defaults to FP32, accepts real
floating dtypes for deterministic casts and supports deterministic codecs such as `SplitCodec()`. Both optimizers reject
complex parameters, EMA-only codecs and stochastic codecs.

The defaults `b1=0.9`, `b2=0.999`, `eps=1e-6`, `eps_root=0` and `weight_decay=0` follow the
[GaLore](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/adamw.py) and
[APOLLO](https://github.com/zhuhanqing/APOLLO/blob/830f7646472497c742ffd5863e18e5156a46a5cc/apollo_torch/apollo.py)
implementations. For projection step `t` starting at one, Adam normalizes the uncorrected moments as
`m / (sqrt(v + eps_root) + eps)` and scales the step size by `sqrt(1 - b2**t) / (1 - b1**t)`.

For a proposed delta `d` and learning rate `lr`, the new weight on a decayed entry is
`(p + d) * (1 - lr * weight_decay)`. Pass `params` to `update` whenever decay is nonzero or scheduled. A boolean
`weight_decay_mask` tree or a callable of `params` can select whole leaves or individual entries under `jax.jit`.

### GaLore basis changes

| `galore_adamw` argument  | Default               | Meaning                                                                                                                        |
| ------------------------ | --------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `rank`                   | required              | Projection rank, capped at the shorter side.                                                                                   |
| `update_interval`        | `200`                 | Updates between SVD refreshes of the basis.                                                                                    |
| `scale`                  | `1.0`                 | Multiplier of the reconstructed update.                                                                                        |
| `projection`             | `"std"`               | `"std"` projects the shorter side. `"auto"` projects the longer side. Other choices are `"left"`, `"right"` and `"two_sided"`. |
| `state_on_basis_refresh` | `"reuse_coordinates"` | Keep the stored moment coordinates across refreshes, matching the authors' code.                                               |
| `min_matrix_size`        | `4096`                | Smaller 2D leaves keep dense moments.                                                                                          |
| `canonicalize_basis`     | `False`               | Choose each singular vector's sign from its largest-magnitude component.                                                       |

Projecting the longer side with `projection="auto"` minimizes the number of moment entries among one-sided projections.
The basis grows as the projected side grows. Compare total bytes for the chosen storage dtypes with
`projected_state_nbytes`.

For experiments with basis changes, set `state_on_basis_refresh="reset"` to clear projected moments and restart their
Adam bias correction at each refresh. The learning-rate schedule and dense fallback keep their global clocks. With
`"transport"`, the first moment passes through the overlap between bases. The second moment uses squared overlaps, a
diagonal approximation that drops correlations between coordinates. The fine-tuning manifest marks both policies as
experimental and records the reset rule as update equation version 3. Sign canonicalization cannot make the basis of a
repeated singular value unique.

### APOLLO scaling and stability

| `apollo_adamw` argument       | Default     | Meaning                                                                                                            |
| ----------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------ |
| `rank`                        | `256`       | Projection rank, capped at the shorter side.                                                                       |
| `projection_refresh_interval` | `200`       | Updates between redraws of the projection. `None` keeps the initial draw.                                          |
| `projection_seed`             | `0`         | Seed of the projection draws.                                                                                      |
| `scaling`                     | `"channel"` | `"channel"` computes a scale per channel. `"tensor"` computes one per matrix.                                      |
| `mini`                        | `False`     | Use rank one, tensor scaling and a default `scale` of 128.                                                         |
| `scale`                       | `None`      | The update is multiplied by `sqrt(scale)`. `None` means `1.0`, or `128.0` with `mini=True`.                        |
| `norm_growth_limiter`         | `1.01`      | Growth bound on the scaled gradient norm. `disable_norm_growth_limiter=True` disables the bound and norm tracking. |

Channel scaling reduces over the rank dimension. Tensor scaling reduces over both dimensions. In each case the factor is
`norm(projected_adam_direction) / (norm(projected_gradient) + 1e-8)` using L2 norms. The first step records the full
scaled gradient norm. Subsequent steps apply the [Fira](https://arxiv.org/abs/2410.01623) growth limiter from
[APOLLO's update](https://github.com/zhuhanqing/APOLLO/blob/830f7646472497c742ffd5863e18e5156a46a5cc/apollo_torch/apollo.py#L149-L194),
capping this norm at `(previous_norm + 1e-8) * norm_growth_limiter`. By default the `sqrt(scale)` multiplier follows the
limiter. Use `scale_front=True` to apply it before tracking the norm.

Keep the limiter enabled unless measuring an ablation. A nearly zero projection can otherwise amplify a large full
gradient even when Adam's projected moments are finite. Stable norm calculations cost extra reductions. To reproduce
projection draws from scratch, preserve the parameter tree order, seed and JAX PRNG implementation. When a projected
group can redraw, its state carries one typed key. With Threefry this adds eight bytes for the group to the per-matrix
estimates below. A strict restore uses the saved stream even if the new optimizer was initialized with another seed.
Changing the group or leaf order in a new training stage can change future projections.

### The memory trade

Use the estimators below to compare the per-matrix state cost before allocating the model. Include the projection and
both moments. A rank close to the shorter dimension can cost more memory than dense AdamW.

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

Both optimizers still compute full gradients and update full weights. Measure SVD workspace and latency on GaLore
refresh steps as well as ordinary steps. Between refreshes GaLore confines its adaptive update to the current subspace.
APOLLO scales the raw gradient and avoids an SVD. See [Memory](../how-to/memory.md) for whole-plan estimates and
measurement.

## On a fine-tuning plan

`axft.DionConfig`, `axft.Dion2Config`, `axft.Dion3Config`, `axft.GaLoreConfig` and `axft.APOLLOConfig` select these
methods with [`axft.compile_optimizer(plan, method=...)`](../how-to/optimizers.md). Read about the upstream comparison
traces and intentional differences in
[Adafactor and the Dion family](../research/profiles.md#adafactor-and-the-dion-family) and
[tensor and projected optimizers](../research/profiles.md#tensor-and-projected-optimizers).

## Related pages

- [Choosing an optimizer](../concepts/optimizer-routing.md): comparison table and shared conventions.
- [Muon family](muon.md): full-matrix orthogonalization, and NorMuon, which Dion3 borrows its normalization from.
- [Adam family](adam.md): Adafactor, the other way to shrink second-moment state.
- [Multi-device training](../how-to/distributed.md): meshes, mapped axes and sharded resume.
- [References](../research/references.md): Dion, Dion3, GaLore and APOLLO papers and upstream code.
