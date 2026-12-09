# Spectral and geometric optimizers

These optimizers treat a weight as a matrix and control its *spectrum* (its singular values) instead of scaling entries
one by one. PRISM and Aurora shape the singular values of the update; Pion rotates the weight itself so that its
singular values never change. Read this page when [Muon](muon.md) already trains your model and you want to try a
different matrix geometry.

All four route parameters the way Muon does: real rank-2 leaves go to the matrix update and every other leaf goes to an
AdamW fallback. [Shared conventions](index.md) covers that routing, `ax.MatrixDimensionNumbers` for higher-rank tensors,
complex parameters and the clipping arguments. Every optimizer on this page also accepts `momentum_accumulator="ema"`
(the default) or `"heavy_ball"`.

| Optimizer              | Matrix update                                                                      | State per managed matrix                    | Try it when                                                 |
| ---------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------- | ----------------------------------------------------------- |
| `ax.prism`             | Momentum orthogonalized together with the innovation (gradient minus momentum)     | One momentum buffer                         | You want an orthogonalized step that damps noisy directions |
| `ax.aurora`            | Polar factor of the momentum, rebalanced along the long side of a rectangular leaf | One momentum buffer                         | Most managed matrices are far from square                   |
| `ax.riemannian_aurora` | The same balanced target, solved iteratively                                       | One momentum buffer                         | You need a reference for Aurora on moderate matrix sizes    |
| `ax.pion`              | Left and right rotations of the weight                                             | Two square moments, rows×rows and cols×cols | The spectrum set at initialization should survive training  |

## PRISM

`ax.prism` keeps a momentum `M` and the innovation `D = gradient - M`, which measures how much the new gradient
disagrees with the running direction. It orthogonalizes the two together and keeps the momentum part, so directions with
a large innovation receive a smaller step. With `gamma=0` the innovation drops out and the update is the orthogonalized
momentum.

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


_ = run("PRISM", ax.prism(learning_rate=3e-2))
```

`w` is updated by PRISM and `b` by AdamW. The matrix is initialized randomly on purpose: Pion, below, cannot train a
zero matrix.

### Switch to bidirectional PRISM

`mode="original"` shapes one side of the matrix with Newton-Schulz iterations. `mode="bidirectional"` shapes both sides,
Shampoo-style, with a separate inverse-root iteration:

```python
_ = run(
    "PRISM bidirectional",
    ax.prism(learning_rate=3e-2, mode="bidirectional", gamma_l=1.0, gamma_r=0.5),
)
```

Each mode reads its own arguments and ignores the other's:

|                           | `mode="original"` (default)                                       | `mode="bidirectional"`                                                                                |
| ------------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Update                    | Momentum rows of the orthogonalized stack `[M; gamma * D]`        | `L^(-1/4) M R^(-1/4)`, with `L = M Mᵀ + gamma_l² D Dᵀ` and `R = Mᵀ M + gamma_r² Dᵀ D`                 |
| Iteration                 | Quintic Newton-Schulz: `ns_iters`, `ns_coeffs`, `preconditioning` | Matmul-only inverse fourth root in FP32: `inv_steps`, `inv_eps`, `inv_scale`, `eps_gram`, `precision` |
| Innovation damping        | `gamma`                                                           | `gamma_l` (left, rows) and `gamma_r` (right, columns); each defaults to `gamma`                       |
| Work per matrix, per step | Newton-Schulz on a matrix with twice as many rows as the momentum | Two Gram matrices, rows×rows and cols×cols, and their matrix products for `inv_steps` iterations      |
| Convolution kernels       | Fourier or flatten [layouts](convolutions.md)                     | Flatten layouts only                                                                                  |

### Arguments

| Argument                         | Default             | Mode          | Meaning                                                                                                                                 |
| -------------------------------- | ------------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `learning_rate`                  | required            | both          | Step size of the PRISM branch; a number or an Optax schedule                                                                            |
| `b1`                             | `0.95`              | both          | Momentum decay                                                                                                                          |
| `gamma`                          | `1.0`               | both          | Innovation damping; larger values shrink the step where gradient and momentum disagree                                                  |
| `weight_decay`                   | `0.0`               | both          | Decoupled decay on both branches; restrict it with `weight_decay_mask`                                                                  |
| `ns_iters`                       | `5`                 | original      | Newton-Schulz iterations                                                                                                                |
| `ns_coeffs`                      | `ax.MUON_NS_COEFFS` | original      | Coefficient preset, triple or per-step schedule, as for [Muon](muon.md)                                                                 |
| `preconditioning`                | `"frobenius"`       | original      | Normalization before Newton-Schulz, as for Muon                                                                                         |
| `inv_steps`                      | `6`                 | bidirectional | Inverse-root iterations; four tuned coefficient sets, the last one repeated for further steps                                           |
| `inv_eps`                        | `1e-5`              | bidirectional | Ridge added to the normalized Gram matrices inside the iteration                                                                        |
| `inv_scale`                      | `1.001`             | bidirectional | Divides the iteration coefficients; values above 1 converge more conservatively                                                         |
| `eps_gram`                       | `1e-6`              | bidirectional | Ridge added to both Gram matrices when they are formed                                                                                  |
| `gamma_l`, `gamma_r`             | `None`              | bidirectional | Per-side damping; `None` uses `gamma`                                                                                                   |
| `nesterov`, `shape_nesterov`     | `True`              | both          | Nesterov lookahead. `shape_nesterov=True` shapes the lookahead; `False` shapes the raw momentum and applies the lookahead to the result |
| `adam_learning_rate`             | `None`              | both          | Fallback learning rate; `None` uses `learning_rate`. `adam_b1=0.9`, `adam_b2=0.999`, `adam_eps=1e-8` tune the fallback                  |
| `prism_weight_dimension_numbers` | `None`              | both          | Which leaves PRISM manages; `None` selects real rank-2 leaves                                                                           |

References: *PRISM: Structured Optimization via Anisotropic Spectral Shaping* (Yang, 2026,
[arXiv:2602.03096](https://arxiv.org/abs/2602.03096)) and *Bidirectional-PRISM: Kronecker-Factored Optimization via
Anisotropic Spectral Shaping* ([Cesista, 2026](https://leloykun.github.io/ponder/shampoo-prism/)). BibTeX is in
[references](references.md).

## Aurora

`ax.aurora` replaces the momentum of a matrix with its polar factor, the nearest matrix whose singular values are all
one. For a rectangular matrix it also rescales rows between polar passes, pushing every row on the long side towards the
same norm, so that no row of a tall or wide layer is left with a vanishing share of the step. A square matrix receives
the plain polar factor. The result is multiplied by `sqrt(max(1, rows / cols))`.

```python
_ = run("Aurora", ax.aurora(learning_rate=3e-2))
```

Aurora deliberately takes no `ns_coeffs`: it keeps the fixed quintic polar iteration of its reference implementation.
Tune `polar_ns_iters` and the balancing arguments instead. Its default `weight_decay` is `0.025`, not zero, and it
shares PRISM's `nesterov` and `shape_nesterov` arguments.

| Argument                          | Default        | Meaning                                                                                                                     |
| --------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `learning_rate`                   | required       | Step size of the Aurora branch; a number or an Optax schedule                                                               |
| `b1`                              | `0.95`         | Momentum decay                                                                                                              |
| `weight_decay`                    | `0.025`        | Decoupled decay on both branches                                                                                            |
| `pp_iterations`                   | `2`            | Polar passes per rectangular matrix; the row multipliers are updated between passes                                         |
| `pp_beta`                         | `0.5`          | Exponent of the row-multiplier update                                                                                       |
| `polar_ns_iters`                  | `12`           | Iterations of each polar pass                                                                                               |
| `polar_compute_dtype`             | `jnp.bfloat16` | Dtype of the polar matrix products. The Frobenius normalization runs in FP32, and the result is FP32 (`polar_output_dtype`) |
| `guard_nonfinite`                 | `True`         | Replace a leaf's update with zeros when any entry of it is not finite                                                       |
| `adam_learning_rate`              | `None`         | Fallback learning rate; `None` uses `learning_rate`                                                                         |
| `aurora_weight_dimension_numbers` | `None`         | Which leaves Aurora manages; `None` selects real rank-2 leaves                                                              |

### Switch to Riemannian Aurora

`ax.riemannian_aurora` solves for the same balanced target on the manifold of semi-orthogonal matrices with equal row
norms (the balanced Stiefel manifold) instead of alternating a fixed number of rescalings. Each of its `outer_steps`
runs a conjugate-gradient solve and `retraction_steps` further polar passes, so with the defaults a rectangular matrix
costs seven polar factorizations per step where Aurora uses two. Use it as a reference on moderate matrix sizes.

```python
_ = run(
    "Riemannian Aurora",
    ax.riemannian_aurora(learning_rate=3e-2, outer_steps=3, cg_steps=20),
)
```

It takes Aurora's arguments except `pp_iterations` and `pp_beta`, plus:

| Argument           | Default | Meaning                                                                       |
| ------------------ | ------- | ----------------------------------------------------------------------------- |
| `outer_steps`      | `3`     | Projected-gradient steps towards the balanced solution                        |
| `cg_steps`         | `20`    | Conjugate-gradient iterations for the row-norm multipliers in each outer step |
| `riemannian_eta`   | `0.1`   | Step size of each outer step                                                  |
| `retraction_steps` | `2`     | Row-normalize-then-polar passes that return each outer step to the manifold   |

Reference: *Aurora: A Leverage-Aware Optimizer for Rectangular Matrices*
([Dewulf et al., 2026](https://tilderesearch.com/blog/aurora)); BibTeX in [references](references.md).

## Pion

`ax.pion` does not add an update to a matrix. It multiplies the weight on the left and on the right by matrices that are
orthogonal up to a second-order approximation, `W <- E_out W E_in`. Rotations cannot change singular values, so a
managed matrix keeps the spectrum it was initialized with. Try it when that spectrum is part of your design, for example
an orthogonal or carefully scaled initialization that you do not want training to erode.

```python
trained = run("Pion", ax.pion(learning_rate=3e-2))

before = jnp.linalg.svd(params["w"], compute_uv=False)
after = jnp.linalg.svd(trained["w"], compute_uv=False)
print("singular values before:", " ".join(f"{float(s):.4f}" for s in before))
print("singular values after: ", " ".join(f"{float(s):.4f}" for s in after))
assert jnp.allclose(before, after, atol=1e-4)
assert not jnp.allclose(params["w"], trained["w"], atol=1e-2)

_ = run("Pion with second moments", ax.pion(learning_rate=3e-2, b2=0.99))
_ = run("Pion alternating", ax.pion(learning_rate=3e-2, alternating=True))
```

```text
Pion: loss 4.422 -> 3.680
singular values before: 1.7180 1.6285 1.3299 0.6012
singular values after:  1.7180 1.6285 1.3299 0.6012
```

The weight moved and the loss fell, but the singular values agree to the approximation error of the update, which
shrinks with the learning rate. Three consequences follow:

- **Initialization matters.** Pion cannot repair a zero, rank-deficient or badly scaled matrix. Leaves that need to
  change magnitude (biases, normalization scales, gates) belong on the AdamW fallback, where they go by default.
- **Weight decay applies only to the AdamW fallback.** `ax.pion(..., weight_decay=...)` never decays a Pion-managed
  matrix, because additive decay would change its spectrum.
- **State is square.** A managed `(rows, cols)` matrix stores a `cols×cols` and a `rows×rows` moment, and twice that
  with a numeric `b2`. Route large embedding tables and output heads to the fallback with a
  `pion_weight_dimension_numbers` tree that holds `None` for them.

| Argument                        | Default  | Meaning                                                                                                                                                               |
| ------------------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `learning_rate`                 | required | Rotation step size; a number or an Optax schedule                                                                                                                     |
| `b1`                            | `0.9`    | Decay of the two first moments                                                                                                                                        |
| `b2`                            | `None`   | `None` uses first moments only. A number in `[0, 1)` allocates second moments and normalizes each direction by them                                                   |
| `rms_constant`                  | `0.2`    | The first-order step has root-mean-square `learning_rate * rms_constant`                                                                                              |
| `alternating`                   | `False`  | `False` rotates both sides every step. `True` rotates one side per step, starting with the right (column) side                                                        |
| `weight_decay`                  | `0.0`    | Decoupled decay on the AdamW fallback only                                                                                                                            |
| `adam_learning_rate`            | `None`   | Fallback learning rate; `None` uses `learning_rate`. `adam_b1=0.9`, `adam_b2=0.999`, `adam_eps=1e-8`, `adam_eps_root=0.0` and `adam_nesterov=False` tune the fallback |
| `pion_weight_dimension_numbers` | `None`   | Which leaves Pion manages; `None` selects real rank-2 leaves                                                                                                          |

Reference: *Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation* (Shi et al., 2026,
[arXiv:2605.12492](https://arxiv.org/abs/2605.12492)); BibTeX in [references](references.md). The
[research profiles](../finetuning/research_profiles.md#tensor-and-projected-optimizers) page records the pinned author
traces and what lies outside this implementation.

## Equinox models

For an Equinox model, `ax.get_equinox_prism_spec` and `ax.get_equinox_aurora_spec` build the dimension tree from the
layer types: `Linear` weights and `Conv` / `ConvTranspose` kernels (flattened to output channels by everything else) are
managed, and biases, depthwise kernels and every other leaf, including a raw 2D array outside those layers, go to AdamW.
Pass `skip_depthwise_conv=False` to include depthwise kernels. Both helpers need Equinox
([installation](../getting-started.md#installation)) and return the same kind of tree, so either one also works for
`pion_weight_dimension_numbers`.

```python docs-test:requires=equinox
import equinox as eqx

net = eqx.nn.MLP(in_size=4, out_size=8, width_size=16, depth=1, key=jr.key(2))
net_params = eqx.filter(net, eqx.is_inexact_array)


def net_loss(net_params, inputs, targets):
    return jnp.mean((jax.vmap(eqx.combine(net_params, net))(inputs) - targets) ** 2)


spec = ax.get_equinox_prism_spec(net)
print(spec.layers[0].weight, spec.layers[0].bias)

_ = run(
    "PRISM, spec tree",
    ax.prism(3e-3, prism_weight_dimension_numbers=spec),
    net_params,
    net_loss,
)
aurora = ax.aurora(3e-3, aurora_weight_dimension_numbers=ax.get_equinox_aurora_spec)
_ = run("Aurora, callable", aurora, net_params, net_loss)
```

The first form passes the tree as a value. The second passes the helper itself: Auxinax calls it with the parameters
given to `init` and `update`, so the optimizer can be built before the model exists. These helpers flatten every
convolution into one matrix and ignore feature groups; [convolution kernels](convolutions.md) describes the group-aware
and Fourier layouts.

## Direct transforms

`ax.scale_by_prism`, `ax.scale_by_aurora` and `ax.scale_by_riemannian_aurora` are the matrix branches on their own. They
return a positive, unscaled direction, so chain a learning-rate scale after them. `ax.scale_by_pion` takes the learning
rate itself and returns the finished parameter delta: nothing may follow it, and its `update` requires `params`.

None of them has a fallback. A leaf without a matrix spec raises instead of being skipped, so apply them to a tree of
matrices or inside your own `optax.partition`, here with plain SGD for the bias:

```python
import optax

labels = {"w": "matrix", "b": "rest"}
for name, direction in {
    "scale_by_prism": ax.scale_by_prism(gamma=1.0),
    "scale_by_aurora": ax.scale_by_aurora(pp_iterations=2),
    "scale_by_riemannian_aurora": ax.scale_by_riemannian_aurora(outer_steps=3),
}.items():
    matrix_branch = optax.chain(direction, optax.scale_by_learning_rate(3e-2))
    _ = run(
        name,
        optax.partition({"matrix": matrix_branch, "rest": optax.sgd(1e-2)}, labels),
    )
_ = run(
    "scale_by_pion",
    optax.partition(
        {"matrix": ax.scale_by_pion(3e-2), "rest": optax.sgd(1e-2)}, labels
    ),
)
```

## Related pages

- [Choosing an optimizer](index.md): comparison table and the conventions shared by every matrix optimizer.
- [Muon family](muon.md): the Newton-Schulz coefficient presets that `mode="original"` accepts.
- [Wrappers](wrappers.md) and [schedules](../schedules.md): Hyperball, SODA and Schedule-Free variants of PRISM and
  Aurora.
- [Fine-tuning optimizers](../finetuning/optimizers.md): `axft.PrismConfig` and `axft.AuroraConfig` on a plan.
