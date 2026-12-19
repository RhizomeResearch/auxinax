# Preconditioned optimizers

These optimizers learn a matrix preconditioner from gradient statistics and multiply the gradient by it. Storing one
preconditioner for a whole tensor is unaffordable, so each keeps one small factor per tensor axis (a
*Kronecker-factored* preconditioner). They need more state and more linear algebra per step than AdamW; this page says
how much, and which arguments bound it.

Unlike the [Muon family](muon.md) and the [spectral optimizers](spectral.md), these three manage every leaf themselves:
there is no AdamW fallback and no `*_weight_dimension_numbers` argument.
[Choosing an optimizer](../concepts/optimizer-routing.md) compares them with the rest of the library.

| Optimizer    | Idea                                                                     | Try it when                                                              |
| ------------ | ------------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| `ax.kron`    | Fit the preconditioner directly with small multiplicative updates (PSGD) | You want a learned preconditioner at roughly AdamW's memory              |
| `ax.soap`    | Run Adam in the eigenbasis of Shampoo's per-axis statistics              | AdamW works and you can afford two square matrices per axis              |
| `ax.shampoo` | Multiply each axis by an inverse root of its gradient statistics         | You need Shampoo itself, as a baseline or to reproduce the original rule |

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

w_key, x_key, init_key = jr.split(jr.key(0), 3)
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T

params = {"w": 0.5 * jr.normal(init_key, (8, 4)), "b": jnp.zeros((8,))}


def loss_fn(params, inputs, targets):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def run(name, optimizer, params=params, loss_fn=loss_fn, steps=20):
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(params, inputs, targets)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return ax.apply_updates(params, updates, stochastic=False), opt_state, loss

    losses = []
    for _ in range(steps):
        params, opt_state, loss = step(params, opt_state)
        losses.append(float(loss))
    assert losses[-1] < losses[0], name
    print(f"{name}: loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    return params


_ = run("PSGD Kron", ax.kron(learning_rate=3e-2))
_ = run("SOAP", ax.soap(learning_rate=3e-2))
_ = run("Shampoo", ax.shampoo(learning_rate=3e-2))
```

## What they cost

Count the state before you choose. This measures the default configurations on a 256×128 matrix and a 256-vector:

```python
layer = {"w": jnp.zeros((256, 128)), "b": jnp.zeros((256,))}
n_params = sum(leaf.size for leaf in jax.tree.leaves(layer))

for name, optimizer in {
    "adamw": ax.adamw(1e-3),
    "kron": ax.kron(1e-3),
    "soap": ax.soap(1e-3),
    "shampoo": ax.shampoo(1e-3),
}.items():
    n_state = sum(leaf.size for leaf in jax.tree.leaves(optimizer.init(layer)))
    print(
        f"{name:8s} {n_state:7d} state elements = {n_state / n_params:.2f} x parameters"
    )
```

```text
adamw      66051 state elements = 2.00 x parameters
kron       49927 state elements = 1.51 x parameters
soap      229889 state elements = 6.96 x parameters
shampoo   262657 state elements = 7.95 x parameters
```

The numbers follow from the factor shapes. For one `m×n` matrix, with every element stored in FP32 by default:

| Optimizer    | State                                                                                                                            | Work beyond AdamW                                                                                                                                                 |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ax.adamw`   | `2mn`: two moments                                                                                                               | None                                                                                                                                                              |
| `ax.kron`    | `mn` momentum, plus per axis of size `d` a `d×d` factor, or a `d`-vector when `d² > max_skew_triangular × mn`                    | Every step: one product with each factor, twice. With probability `preconditioner_update_probability`: a Gram matrix and a few `d×d` products per factor          |
| `ax.soap`    | `2mn` Adam moments, plus two `d×d` matrices (statistics and eigenbasis) per axis: `2(m² + n²)`                                   | Every step: a Gram matrix per axis and a rotation into and out of the eigenbasis. Every `precondition_frequency` steps: a QR decomposition per axis               |
| `ax.shampoo` | Two `mn` momentum buffers, plus two `b×b` matrices (statistics and inverse root) per axis of every block, where `b ≤ block_size` | Every step: a Gram matrix and a product per block axis. Every `precondition_frequency` steps (default: every step): a symmetric eigendecomposition per block axis |

With the default `max_skew_triangular=1.0`, Kron gives a rectangular matrix a dense factor on its short axis only, which
is why it stores less than AdamW here. Vectors are not exempt: SOAP runs plain Adam on them, but scalable Shampoo
preconditions the 256-vector above in two 128×128 blocks. `axft.estimate_optimizer_state_memory` reports bytes for a
whole fine-tuning plan before anything is allocated ([memory](../how-to/memory.md)).

## PSGD Kron

Start with `ax.kron(learning_rate=1e-3)`. The optimizer fits a factor per logical axis so that `P = QᴴQ` whitens the
gradient. It applies the fitted preconditioner to momentum when `b1 > 0` and to the gradient otherwise. The fit ignores
length-one axes. For example, `(1, 3, 1, 4)` and `(3, 4)` have the same factors. A scalar has one scalar factor. By
default a vector has one diagonal factor.

`preconditioner_update_probability` controls the cost of refitting. The standalone schedule sees one-based steps, holds
the probability at 1 for 500 updates, then decays it exponentially to 0.03. The plan builder
`hybrid_kron_adam_from_plan` accepts a fixed probability and defaults to 1. Use a fixed 1 to reproduce a short reference
run. For longer runs, compare quality and throughput after the probability has decayed.

For a comparison with
[Li's standalone defaults](https://github.com/lixilinx/psgd_torch/blob/5060d946587d3f79893ec8db74ccca685874c91b/psgd.py#L537-L540),
set `b1=0` and `preconditioner_update_probability=1.0`. The reference has no factor size cap. Auxinax uses diagonal
factors for dimensions above `max_size_triangular=8192`. Match the factor shapes before comparing updates. The
[reference checks](../../tests/reference/README.md#psgd-kron) also match the random probes across frameworks.

```python
often_then_rarely = ax.precond_update_prob_schedule(
    max_prob=1.0, min_prob=0.1, decay=0.01, flat_start=10
)
_ = run(
    "Kron, custom refit schedule",
    ax.kron(learning_rate=3e-2, preconditioner_update_probability=often_then_rarely),
)
_ = run(
    "Kron, fit on momentum",
    ax.kron(learning_rate=1e-2, whiten_grad=False, memory_save_mode="one_diag"),
)
```

| Argument                            | Default                             | Meaning                                                                                                                                                                          |
| ----------------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `learning_rate`                     | `0.001`                             | Step size; a number or an Optax schedule                                                                                                                                         |
| `b1`                                | `0.9`                               | Momentum decay; `0` removes the momentum buffer                                                                                                                                  |
| `weight_decay`                      | `0.0`                               | Decoupled weight decay                                                                                                                                                           |
| `preconditioner_update_probability` | `ax.precond_update_prob_schedule()` | Probability of refitting the factors on a step; a number or a function of the step. The schedule's defaults are `max_prob=1.0`, `min_prob=0.03`, `decay=0.001`, `flat_start=500` |
| `preconditioner_lr`                 | `0.1`                               | Relative step in \[0, 1), divided by a Lipschitz estimate                                                                                                                        |
| `preconditioner_mode`               | `ax.PreconditionerMode.Q0P5EQ1P5`   | Update rule for dense factors; see the table below                                                                                                                               |
| `preconditioner_init_scale`         | `None`                              | Initial scale of `Q`. `None` estimates it from the first gradient                                                                                                                |
| `max_size_triangular`               | `8192`                              | An axis larger than this gets a diagonal factor                                                                                                                                  |
| `max_skew_triangular`               | `1.0`                               | An axis of size `d` gets a diagonal factor when `d²` exceeds this times the tensor's element count                                                                               |
| `memory_save_mode`                  | `None`                              | `"one_diag"` makes the largest axis diagonal, `"all_diag"` every axis                                                                                                            |
| `whiten_grad`                       | `True`                              | `True` fits the factors on raw gradients. `False` fits them on the momentum, needs `b1 > 0`, and wants a smaller learning rate                                                   |
| `track_lipschitz`                   | `True`                              | Keep a running Lipschitz estimate per factor (`beta_lipschitz=0.9`) to set the fit's step. `False` uses the current step's estimate alone                                        |
| `precond_dtype`                     | `None`                              | FP32 by default. Choose BF16 for stochastic rounding. Complex factors stay complex64.                                                                                            |
| `grad_clip_mode`                    | `ax.GradClipMode.PER_TENSOR_RMS`    | With `grad_clip_max_amps=(2.0, 10.0)`: clip each preconditioned tensor's RMS and entries. `ax.GradClipMode.GLOBAL_RMS` scales all tensors by one factor                          |

For complex parameters use plain momentum storage. Pass
[Euclidean gradients](../concepts/optimizer-routing.md#complex-parameters) to `update`. The factors use conjugate
transposes and stay in complex64 even with BF16 storage for the real leaves.

The first accepted step sets the overall factor scale to `(max_layer mean(abs(g)**4) + damping**4)**(-1/8)` unless you
supply a scale in `[2**-63, 2**63]`. Each scanned layer contributes a separate candidate. With zero signal and zero
damping the fallback is the identity. Each refit perturbs its input with Gaussian noise scaled by
`damping + eps * abs(g)`. The default damping is `1e-9`. When fitting on momentum, try reducing the parameter learning
rate by `sqrt((1 + b1) / (1 - b1))`.

A [raw gradient spike](../concepts/optimizer-routing.md) skips the whole step unless `permissive_spike_protection=True`
and the refit probability is 1. In that case the clipped gradient enters the fit. Post-fit RMS clipping is separate.
Global RMS uses a single rescaling and omits the per-entry clamp. Decay accepts a schedule and a boolean tree prefix or
elementwise masks. A skipped step preserves the key, factors, moments and schedule position. With raw clipping enabled a
nonfinite norm always skips the step. Clipping preserves the gradient dtype, which determines the noise distribution and
machine epsilon.

Keep the default damping unless the experiment calls for another value. Without damping, fitting on a null space can
increase the factors without limit. The range for an explicit gain keeps its square in the normal FP32 range. Automatic
initialization also caps gain at `2**63`. With very small damping or large explicit initialization it also limits the
product of peak factor components after refits. This safeguard can affect whitening near the FP32 underflow limit. The
saved Lipschitz estimate saturates at FP32 maximum if the physical bound exceeds its range. Subsequent EQ updates can
then differ from a rescaled reference even when the direction remains finite.

All replicas agree on whether to refit. At each refit, each tensor with more than one factor has its own 1% chance of
rebalancing. Each scanned layer counts as a tensor. Rebalancing equalizes the largest absolute entries of the factors
and preserves their product up to rounding.

### Preconditioner modes

Auxinax implements three
[PSGD KronWhiten updates](https://github.com/lixilinx/psgd_torch/blob/5060d946587d3f79893ec8db74ccca685874c91b/psgd.py#L279-L482)
for `Q`. Set `preconditioner_mode` to an `ax.PreconditionerMode` member or its string. The alternate upstream spelling
`"Q0p5EQ1p5"` also selects the default. Diagonal factors use an elementwise multiplicative rule in every mode.

| String        | Enum member | Update of a dense factor                                                                            | Cost per refit                        |
| ------------- | ----------- | --------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `"Q0.5EQ1.5"` | `Q0P5EQ1P5` | Gradient step, then one online orthogonal-Procrustes rotation that pulls `Q` back towards symmetric | Matrix products only. The default     |
| `"EQ"`        | `EQ`        | `Q <- Q - step * triu(A Aᴴ - B Bᴴ) Q`, which keeps `Q` upper triangular                             | One triangular solve per dense factor |
| `"QUAD"`      | `QUAD`      | Two half steps, from the left and from the right, then symmetrization                               | Matrix products only                  |

With `precond_dtype=jnp.bfloat16`, `QUAD` keeps a symmetric dense factor by copying its stochastically rounded lower
triangle to the upper one. This shares one rounding outcome per pair without biasing either entry. A stacked diagonal
factor still stores one vector per layer.

The default projects the updated factor towards Hermitian form with one second-order Procrustes step.
`update_preconditioner_first=False` uses the incoming factors for the current direction and commits the fit for the next
step. Both `precond_update_precision` and `precond_grads_precision` default to `"highest"`. This keeps FP32 fit and
application results close when distributing scanned layers across GPUs. It can cost throughput on large dense factors.
For a speed comparison on NVIDIA GPUs, try `precond_update_precision="tensorfloat32"` and `precond_grads_precision=None`
(backend default). Compare updates and factors on your target mesh and measure time to the same validation score before
adopting that setting.

A four-GPU check used a 2 × 2 mesh, a stack of four FP32 matrices of shape `(16, 8)`, a refit on each of three steps,
and both automatic and explicit sharding. It compared each step with an unsharded run at the same precision. On H100
with JAX 0.11.2 and B200 with 0.12.1, the largest absolute update difference was `4.77e-7` with both settings at
`"highest"` and `1.80e-3` with the faster settings above. Only the first configuration passed all direction, factor and
Lipschitz checks at `rtol=3e-5, atol=2e-6`. In a separate single-GPU timing control, refitting on four 1024 × 1024 BF16
gradients took about 5 ms at the default precision and 2.5 ms with the faster settings. This measures a refit step on
one workload. The schedule, shapes and diagonal-factor choices determine how much that costs over a training run.

The [CPU reference checks](../../tests/reference/README.md#psgd-kron) compare all three modes to PyTorch with shared
random draws. Use [`KronConfig(preconditioner_mode="EQ")`](../how-to/optimizers.md#switch-method-with-method) to try the
triangular update in a fine-tuning plan. See
[distributed training](../how-to/distributed.md#axis-arguments-of-the-core-optimizers) for sharding.

One way to check a fit is to draw matrix gradients `A @ Z @ B.T`, where `Z` has independent standard normal entries.
After fitting, compute the singular values of `Q.T @ Q @ A` on the left and the analogous product with `B` on the right.
The pairwise products give the population standard deviations after preconditioning, before momentum or clipping. A
ratio of largest to smallest near one indicates good whitening.

On 24 × 24 gradients with a ratio of 4,096, the default schedule gave median ratios of 2.56 for `Q0.5EQ1.5`, 3.25 for
`EQ` and 3.14 for `QUAD` after 4,096 updates in FP32. With BF16 gradients and FP32 factors the medians were 4.08, 3.55
and 4.56 respectively. Each median pools four seeds on CPU and RTX 4080 with JAX 0.11.2 and 0.12.1. The same fit on
isotropic gradients increased the ratio from one to about two. Use this check to diagnose a fit. Compare time to the
same validation score before choosing a rule for a model.

### Scanned layers

A model that runs its blocks with `jax.lax.scan` stores each weight with a leading depth axis. By default Kron would
treat depth as one more tensor axis. `scanned_layers` is a boolean tree, shaped like the parameters, that marks those
leaves: Kron then keeps one set of factors per layer and maps the fit over the depth axis.

```python
deep = {
    "blocks": 0.5 * jr.normal(jr.key(2), (3, 4, 4)),
    "head": 0.5 * jr.normal(jr.key(3), (8, 4)),
}


def deep_loss(params, inputs, targets):
    hidden, _ = jax.lax.scan(
        lambda h, w: (jnp.tanh(h @ w.T), None), inputs, params["blocks"]
    )
    return jnp.mean((hidden @ params["head"].T - targets) ** 2)


scanned = ax.kron(
    learning_rate=3e-2,
    scanned_layers={"blocks": True, "head": False},
    lax_map_scanned_layers=True,  # jax.lax.map instead of jax.vmap over depth
    lax_map_batch_size=2,  # layers processed at a time
)
factors = scanned.init(deep)[0].Qs_preconditioners["blocks"]
assert [q.shape for q in factors] == [(3, 4, 4), (3, 4, 4)]
_ = run("Kron, scanned layers", scanned, deep, deep_loss)
```

`lax_map_scanned_layers=False` (the default) maps with `jax.vmap`. `True` uses `jax.lax.map`, which processes
`lax_map_batch_size` layers (default `8`) at a time to save memory.

`ax.scale_by_kron` returns the unscaled direction. Follow it with `optax.scale_by_learning_rate`.

Reference: *Stochastic Hessian Fittings with Lie Groups* (Li, 2024,
[arXiv:2402.11858](https://arxiv.org/abs/2402.11858)) and the author's
[PSGD implementation](https://github.com/lixilinx/psgd_torch/tree/5060d946587d3f79893ec8db74ccca685874c91b); BibTeX in
[references](../research/references.md).

## SOAP

`ax.soap` accumulates a Gram matrix of the gradient for each axis, as Shampoo does, but uses only its eigenvectors: it
rotates the gradient into that basis, runs Adam there, and rotates the step back. The basis is refreshed every
`precondition_frequency` updates with one QR decomposition per axis. One-dimensional leaves use plain Adam unless
`precondition_1d=True`, and an axis longer than `max_precond_dim` is left unrotated.

The first call only builds the eigenbasis from the first gradient and returns a zero update:

```python
soap = ax.soap(learning_rate=3e-2)
soap_state = soap.init(params)
grads = jax.grad(loss_fn)(params, inputs, targets)

first, soap_state = soap.update(grads, soap_state, params)
second, soap_state = soap.update(grads, soap_state, params)
assert float(jnp.abs(first["w"]).max()) == 0.0
assert float(jnp.abs(second["w"]).max()) > 0.0

_ = run(
    "SOAP, cautious",
    ax.soap(learning_rate=3e-2, precondition_frequency=5, caution=True),
)
```

Every argument after `learning_rate` is keyword-only. The default `weight_decay` is nonzero, so `update` needs `params`.

| Argument                 | Default | Meaning                                                                                                                                |
| ------------------------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `learning_rate`          | `3e-3`  | Step size; a number or an Optax schedule                                                                                               |
| `b1`, `b2`               | `0.95`  | Adam moment decays in the rotated basis                                                                                                |
| `eps`                    | `1e-8`  | Adam denominator constant                                                                                                              |
| `weight_decay`           | `0.01`  | Decoupled weight decay, applied after the step                                                                                         |
| `precondition_frequency` | `10`    | Updates between eigenbasis refreshes                                                                                                   |
| `max_precond_dim`        | `10000` | Longest axis that gets a statistics matrix and a basis. It fixes the state shapes, so set it before `init`                             |
| `merge_dims`             | `False` | Merge adjacent axes while their product stays within `max_precond_dim`, trading fewer, larger factors                                  |
| `precondition_1d`        | `False` | Also give vectors a full `d×d` basis                                                                                                   |
| `shampoo_beta`           | `None`  | Decay of the Gram statistics; `None` uses `b2`                                                                                         |
| `normalize_grads`        | `False` | Rescale each leaf's direction to unit root-mean-square                                                                                 |
| `correct_bias`           | `True`  | Adam bias correction                                                                                                                   |
| `caution`                | `False` | Zero the entries whose sign disagrees with the gradient and rescale the rest ([Cautious Optimizers](https://arxiv.org/abs/2411.16085)) |

SOAP and Shampoo reject complex parameters, keep their statistics in FP32, and return FP32 updates for BF16 or FP16
gradients. With moving averages they can apply part of the averaging weight before forming the Gram. This avoids
overflow when only the weighted statistic fits in FP32. See the [SOAP paper](https://arxiv.org/abs/2409.11321) (Vyas et
al.) and the [authors' code](https://github.com/nikhilvyas/SOAP/tree/a1e553530fde97d0e6b307d7c82ac6d38b072340).

Repeated eigenvalues allow several valid bases. This is common on the larger axis of a rectangular matrix, where the
first Gram can have a multidimensional null space. Adam scales coordinates independently, so two solvers can produce
different SOAP steps from the same Gram. For cross-framework checks, compare the Gram first and align the initial bases
before comparing the optimizer trajectory.

## Shampoo

`ax.shampoo` multiplies each axis of the gradient by an inverse root of that axis's Gram statistics: the inverse fourth
root for a matrix, computed by symmetric eigendecomposition. Large axes are cut into blocks of at most `block_size`, and
each block has its own factors. `learning_rate` is required, and the other arguments are keyword-only.

```python
_ = run("Shampoo, paper profile", ax.shampoo(learning_rate=3e-2, profile="paper"))
_ = run(
    "Shampoo, amortized roots",
    ax.shampoo(learning_rate=3e-2, block_size=64, precondition_frequency=5),
)
```

`profile` chooses a consistent set of defaults. An argument left at `None` takes its profile's value, and any explicit
value overrides it:

| Argument                     | `profile="scalable"` (default)                              | `profile="paper"`                        |
| ---------------------------- | ----------------------------------------------------------- | ---------------------------------------- |
| `block_size`                 | `128`                                                       | Whole axis; set a number to bound memory |
| `beta2` (statistics)         | `0.999`, an exponential moving average                      | `1.0`, a cumulative sum                  |
| `momentum`, `nesterov`       | `0.9`, `True`                                               | `0.0`, `False`                           |
| `grafting`                   | `"sgd"`: the step takes the norm of the raw gradient        | `"none"`                                 |
| `start_preconditioning_step` | `5`; earlier steps apply the grafting direction             | `0`                                      |
| `merge_dims`                 | `True`, up to `merge_max_dim=4096` elements per merged axis | `False`                                  |
| `max_precond_dim`            | `4096`; a leaf with a longer axis is not preconditioned     | No limit                                 |
| `min_precond_ndim`           | `1`; scalars are not preconditioned                         | `0`                                      |
| Damping by `matrix_epsilon`  | Relative to each factor's largest eigenvalue                | An absolute diagonal prior               |

`precondition_frequency=1` and `weight_decay=0.0` in both profiles. `grafting="adagrad"` rescales to the norm of an
Adagrad step instead and adds one accumulator per leaf. Weight decay is added to the direction before momentum, so it is
not decoupled. Leaves the scalable profile does not precondition use the grafting direction with momentum.

Merging can cost memory: the scalable profile turns a 64×64 matrix into one 4,096-vector, and then into thirty-two
128×128 blocks. Compare with `merge_dims=False` for your shapes. References: the
[scalable Shampoo paper](https://arxiv.org/abs/2002.09018), its
[Google implementation](https://github.com/google-research/precondition/tree/f0fb8a789643f54b8be7c12a7263024107abc1a1),
and [Gupta, Koren and Singer](https://proceedings.mlr.press/v80/gupta18a.html) for the paper profile.

## Related pages

- [Research profiles](../research/profiles.md#tensor-and-projected-optimizers): the reference traces behind SOAP and
  both Shampoo profiles, and their numerical caveats.
- [Wrappers](../how-to/wrappers.md) and [schedules](../how-to/schedules.md): `ax.kron_hyperball`, `ax.soda_kron` and
  `ax.schedule_free_kron`.
- [Fine-tuning optimizers](../how-to/optimizers.md): `axft.KronConfig`, `axft.SOAPConfig` and `axft.ShampooConfig` on a
  plan.
- [Multi-device training](../how-to/distributed.md): where factors are placed for sharded parameters.
