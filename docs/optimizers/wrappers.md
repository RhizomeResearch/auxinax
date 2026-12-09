# Wrappers and composition

The transforms on this page do not compute a direction of their own. They change what happens around another optimizer:
Hyperball and SODA both replace tuned weight decay, and `ax.sam_perturbation` builds the perturbed point of a
sharpness-aware step. The last section explains how Auxinax transforms combine with `optax.chain`.

| Wrapper   | What it does                                                               | Extra state                |
| --------- | -------------------------------------------------------------------------- | -------------------------- |
| Hyperball | Keeps each selected leaf at the L2 norm it had at initialization           | One scalar per leaf        |
| SODA      | Pulls parameters towards their initialization with a weight of `1/(k + 2)` | One copy of the parameters |
| SAM       | Evaluates the gradient at a nearby point of higher loss                    | None; two gradients a step |

## Hyperball

Weight decay keeps weight norms from growing, and its coefficient interacts with the learning rate. Hyperball removes
that coupling: it normalizes the optimizer's direction, steps by `learning_rate` times the leaf's initial norm, and
projects the leaf back onto the sphere of that norm. The learning rate becomes a relative step size, and the norm of a
managed leaf never changes.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax as ax

w_key, x_key, init_key = jr.split(jr.key(0), 3)
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T

params = {"w": 0.5 * jr.normal(init_key, (8, 4)), "b": jnp.zeros((8,))}


def loss_fn(params, inputs, targets):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def run(name, optimizer, params=params, steps=20):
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


trained = run(
    "AdamW + Hyperball", ax.adamw_hyperball(learning_rate=3e-2, weight_decay=1e-2)
)

initial_norm = jnp.linalg.norm(params["w"])
print(f"norm of w: {initial_norm:.4f} -> {jnp.linalg.norm(trained['w']):.4f}")
assert jnp.allclose(jnp.linalg.norm(trained["w"]), initial_norm, rtol=1e-5)
assert jnp.linalg.norm(trained["b"]) > 0.0
```

```text
AdamW + Hyperball: loss 4.422 -> 2.792
norm of w: 2.7810 -> 2.7810
```

The matrix `w` is on the sphere. The bias `b` is not selected, so it receives an ordinary `-learning_rate * direction`
step and its norm is free.

### Switch base optimizer

Every Hyperball wrapper takes the arguments of its base optimizer plus the Hyperball arguments below:

```python
for name, optimizer in {
    "Muon": ax.muon_hyperball(learning_rate=3e-2),
    "RMNP": ax.rmnp_hyperball(learning_rate=3e-2),
    "PSGD Kron": ax.kron_hyperball(learning_rate=3e-2),
    "PRISM": ax.prism_hyperball(learning_rate=3e-2, mode="bidirectional"),
    "Aurora": ax.aurora_hyperball(learning_rate=3e-2),
    "Riemannian Aurora": ax.riemannian_aurora_hyperball(learning_rate=3e-2),
}.items():
    trained = run(f"{name} + Hyperball", optimizer)
    assert jnp.allclose(jnp.linalg.norm(trained["w"]), initial_norm, rtol=1e-5)
```

| Wrapper                          | Base direction                                  | Leaves on the sphere by default | Default `weight_decay` |
| -------------------------------- | ----------------------------------------------- | ------------------------------- | ---------------------- |
| `ax.adamw_hyperball`             | Adam                                            | Leaves of rank 2 or more        | `1e-4`                 |
| `ax.kron_hyperball`              | [PSGD Kron](preconditioned.md)                  | Leaves of rank 2 or more        | `0.0`                  |
| `ax.muon_hyperball`              | [Muon](muon.md), Adam fallback                  | Leaves routed to Muon           | `0.0`                  |
| `ax.rmnp_hyperball`              | [RMNP](muon.md), Adam fallback                  | Leaves routed to RMNP           | `0.0`                  |
| `ax.prism_hyperball`             | [PRISM](spectral.md), Adam fallback             | Leaves routed to PRISM          | `0.0`                  |
| `ax.aurora_hyperball`            | [Aurora](spectral.md), Adam fallback            | Leaves routed to Aurora         | `0.025`                |
| `ax.riemannian_aurora_hyperball` | [Riemannian Aurora](spectral.md), Adam fallback | Leaves routed to Aurora         | `0.025`                |

`ax.hyperball_riemannian_aurora` is an alias of `ax.riemannian_aurora_hyperball`. In every wrapper, `weight_decay` is no
longer decoupled decay. It is the Hyperball coefficient: `weight_decay * parameter` is added to the direction before
normalization, so it tilts the step towards the origin without shrinking the leaf. The wrappers disable the base
optimizer's own decay.

| Argument                | Default | Meaning                                                                                                                                                          |
| ----------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hyperball_mask`        | `None`  | Boolean tree, or function of the parameters, selecting the leaves kept on the sphere. `None` gives the default in the table above                                |
| `weight_decay_mask`     | `None`  | Leaves, or elements, that receive the decay term. `None` is all of them                                                                                          |
| `fallback_weight_decay` | `False` | `True` gives the leaves that are not selected ordinary decoupled decay with the same coefficient. `False` leaves them undecayed                                  |
| `caution`               | `False` | Before normalizing, zero the entries whose sign disagrees with the gradient and rescale the rest. Pass `grad=grads` to `update` to test against the raw gradient |
| `cautious_weight_decay` | `False` | Add the decay term only to entries where the parameter and the direction have the same sign                                                                      |
| `hyperball_eps`         | `1e-12` | Smallest norm used as a divisor. `ax.apply_hyperball` calls this argument `eps`; a wrapper's own `eps`, where it has one, belongs to the base optimizer          |

The matrix wrappers take `adam_learning_rate` for the leaves that are not selected; `ax.apply_hyperball` calls it
`fallback_learning_rate`. Both default to `learning_rate`. A wrapper takes every other argument of the optimizer it
wraps, with one exception: `adam_weight_decay` is absent, because `fallback_weight_decay` decides whether those leaves
decay.

### Compose it yourself

`ax.apply_hyperball`, also exported as `ax.scale_by_hyperball`, is the projection on its own. It is a *terminal*
transform: it consumes a positive, unscaled direction and returns the finished parameter delta.

```python
custom = optax.chain(
    ax.scale_by_adam(), ax.apply_hyperball(learning_rate=3e-2, weight_decay=0.01)
)
trained = run("scale_by_adam -> apply_hyperball", custom)
assert jnp.allclose(jnp.linalg.norm(trained["w"]), initial_norm, rtol=1e-5)
```

- **It must end the chain.** Do not follow it with `optax.scale_by_learning_rate` or any other scaling: the learning
  rate is already applied, and a later transform would move the leaf off the sphere.
- **Feed it a direction.** The transform before it must not apply a learning rate or weight decay of its own.
- **A zero leaf stays zero.** A selected leaf initialized to zeros has a sphere of radius zero and never trains. Exclude
  such leaves with `hyperball_mask`.
- **`update` requires `params`,** and Hyperball rejects complex parameters.

Reference: *Fantastic Pretraining Optimizers and Where to Find Them 2.1: Hyperball Optimization*
([Wen et al., 2025](https://tinyurl.com/muonh)); BibTeX in [references](references.md).

## SODA

`ax.soda(base_optimizer, state_dtype=None)` wraps a complete optimizer and adds an anchor to its update:

```text
update = base_update + (initial_params - params) / (k + 2)        k = 0, 1, 2, ...
```

The anchor pulls towards the initialization, not towards zero. It is not multiplied by the learning rate, and its weight
has no hyperparameter. It is meant to replace tuned weight decay, so give the base optimizer its learning-rate schedule
and no weight decay:

```python
_ = run("SODA around AdamW", ax.soda(ax.adamw(learning_rate=3e-2, weight_decay=0.0)))
```

The prebuilt wrappers do that for you. Each takes `learning_rate` and `total_steps`, builds a warmup-stable-decay
schedule ([schedules](../schedules.md)) that peaks at `learning_rate`, sets the base optimizer's weight decay to zero
and turns Magma off:

```python
for name, optimizer in {
    "soda_adam": ax.soda_adam(learning_rate=3e-2, total_steps=20),
    "soda_muon": ax.soda_muon(learning_rate=3e-2, total_steps=20),
    "soda_prism": ax.soda_prism(
        learning_rate=3e-2, total_steps=20, mode="bidirectional"
    ),
    "soda_kron": ax.soda_kron(learning_rate=3e-2, total_steps=20),
    "soda_rmnp": ax.soda_rmnp(learning_rate=3e-2, total_steps=20, warmup_fraction=0.2),
}.items():
    _ = run(name, optimizer)
```

| Argument                 | Default  | Meaning                                                                                           |
| ------------------------ | -------- | ------------------------------------------------------------------------------------------------- |
| `learning_rate`          | required | Peak of the internal schedule; a number                                                           |
| `total_steps`            | required | Length of the internal schedule                                                                   |
| `warmup_fraction`        | `0.1`    | Fraction of `total_steps` spent in linear warmup                                                  |
| `decay_fraction`         | `0.1`    | Fraction of `total_steps` spent in linear decay at the end                                        |
| `state_dtype`            | `None`   | Dtype of the stored initialization; `None` keeps each parameter's dtype                           |
| base optimizer arguments |          | As for `ax.adamw`, `ax.muon`, `ax.prism`, `ax.kron` and `ax.rmnp`, without weight decay and Magma |

SODA stores one copy of the initialization, its `update` requires `params`, and it rejects complex parameters. Do not
wrap [Pion](spectral.md#pion), and think before wrapping a Hyperball optimizer: the anchor is added after the base
update, so it changes the spectrum or the norm that those methods hold fixed. Reference: *Optimistic Dual Averaging
Unifies Modern Optimizers* (Pethick et al., 2026, [arXiv:2605.11172](https://arxiv.org/abs/2605.11172)); BibTeX in
[references](references.md).

## Sharpness-aware minimization

A sharpness-aware (SAM) step takes the gradient at `params + perturbation`, where the perturbation is the gradient
rescaled to norm `rho`, and applies that gradient at `params`. `ax.sam_perturbation(grads, rho=...)` returns the
perturbation and its global L2 norm; the optimizer is unchanged. A two-pass step on a PyTree:

```python
optimizer = ax.adamw(learning_rate=3e-2)


@jax.jit
def sam_step(params, opt_state):
    loss, grads = jax.value_and_grad(loss_fn)(params, inputs, targets)
    perturbation, perturbation_norm = ax.sam_perturbation(grads, rho=0.05)
    perturbed = jax.tree.map(lambda p, e: p + e, params, perturbation)
    sharp_grads = jax.grad(loss_fn)(perturbed, inputs, targets)
    updates, opt_state = optimizer.update(sharp_grads, opt_state, params)
    return (
        ax.apply_updates(params, updates, stochastic=False),
        opt_state,
        loss,
        perturbation_norm,
    )


sam_params, opt_state = params, optimizer.init(params)
losses = []
for _ in range(20):
    sam_params, opt_state, loss, perturbation_norm = sam_step(sam_params, opt_state)
    losses.append(float(loss))
assert losses[-1] < losses[0]
assert jnp.allclose(perturbation_norm, 0.05, rtol=1e-4)
print(
    f"SAM: loss {losses[0]:.3f} -> {losses[-1]:.3f}, parameter norm {ax.global_l2_norm(sam_params):.3f}"
)
```

| Argument        | Default | Meaning                                                                                                               |
| --------------- | ------- | --------------------------------------------------------------------------------------------------------------------- |
| `rho`           | `0.05`  | Norm of the perturbation                                                                                              |
| `adaptive`      | `False` | ASAM: scale each entry by `abs(param) + eta`, so the perturbation follows parameter magnitude. Requires `params=`     |
| `eta`           | `0.0`   | Offset of the adaptive scale                                                                                          |
| `mask`          | `None`  | Boolean tree of the leaves to perturb; the others get a zero perturbation and do not count in the norm                |
| `adaptive_mask` | `None`  | Boolean tree of the included leaves that use the adaptive scale; the others use a scale of one. Needs `adaptive=True` |
| `eps`           | `1e-12` | Added to the gradient norm before dividing                                                                            |

`ax.global_l2_norm(tree)` is the norm used here: the L2 norm over every leaf, accumulated in FP32, with `None` leaves
skipped. Both functions take `axis_name`, `partition_axis_names` and `replicated_axis_names` for
[multi-device training](../distributed.md). On a fine-tuning plan, use the [plan-aware SAM step](../finetuning/sam.md)
instead: it selects the leaves to perturb from the plan and has variants for stateful models and precision policies.

## Composing with `optax.chain`

Every Auxinax optimizer is an Optax transform, and what may follow it in a chain depends on what it returns:

| Kind                | Examples                                                                                              | Returns                      | In a chain                                                                   |
| ------------------- | ----------------------------------------------------------------------------------------------------- | ---------------------------- | ---------------------------------------------------------------------------- |
| Complete optimizer  | `ax.adamw`, `ax.muon`, `ax.prism`, `ax.kron`, `ax.soap`, every `*_hyperball` and `soda_*` wrapper     | Parameter delta              | Put gradient transforms such as clipping before it and nothing after it      |
| Direction transform | `ax.scale_by_adam`, `ax.scale_by_muon`, `ax.scale_by_prism`, `ax.scale_by_aurora`, `ax.scale_by_kron` | Positive, unscaled direction | Follow with weight decay, then a learning-rate scale or `ax.apply_hyperball` |
| Terminal transform  | `ax.apply_hyperball`, `ax.scale_by_pion`                                                              | Parameter delta              | Must be last                                                                 |

```python
clipped_muon = optax.chain(optax.clip_by_global_norm(1.0), ax.muon(learning_rate=3e-2))
by_hand = optax.chain(
    ax.scale_by_adam(),
    optax.add_decayed_weights(1e-4),
    optax.scale_by_learning_rate(3e-2),
)
_ = run("clip -> Muon", clipped_muon)
_ = run("scale_by_adam -> decay -> learning rate", by_hand)
```

Pass `params` to every `update`. These transforms raise without them:

| Transform                                                                              | Why it needs `params`                  |
| -------------------------------------------------------------------------------------- | -------------------------------------- |
| `ax.apply_hyperball` and every `*_hyperball` wrapper                                   | Projects the parameter onto its sphere |
| `ax.soda` and every `soda_*` wrapper                                                   | Computes the anchor                    |
| `ax.pion`, `ax.scale_by_pion`                                                          | Rotates the parameter                  |
| Matrix optimizers with a fallback (`ax.muon`, `ax.rmnp`, `ax.prism`, `ax.aurora`, ...) | Resolves which leaves are matrices     |
| Anything with nonzero weight decay, including the defaults of `ax.adamw` and `ax.soap` | Decays the parameter                   |
| `ax.sam_perturbation(adaptive=True)`                                                   | Scales by parameter magnitude          |

Schedule-Free wrappers (`ax.schedule_free`, `ax.schedule_free_adam` and others) also wrap a base optimizer and need
`params`; they are documented with the [schedules](../schedules.md).

## Related pages

- [Choosing an optimizer](index.md): the comparison table, fallback routing and the complex-parameter policy.
- [Adam family](adam.md): `ax.cautious_preconditioner` and Magma, two further ways to mask an update.
- [SAM and ASAM on a plan](../finetuning/sam.md) and [fine-tuning optimizers](../finetuning/optimizers.md).
