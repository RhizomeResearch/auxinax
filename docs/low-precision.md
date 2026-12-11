# Low precision

Storing parameters in BF16 (`bfloat16`) halves their memory, but a BF16 number carries only eight significant bits, so a
small update can be rounded away. This page covers the core tools for training in BF16 without a fine-tuning plan:
`ax.apply_updates` with stochastic rounding, and BF16 optimizer state through `mu_dtype`. For float32 master parameters,
FP16 and loss scaling, use a [precision policy](finetuning/precision.md) instead.

## The vanishing update

Near `1.0`, adjacent BF16 values are `0.0078125` apart. An update of `0.001` is less than half that spacing, so
round-to-nearest returns the old weight, at every step. Stochastic rounding instead moves the weight up one spacing with
probability `0.001 / 0.0078125`, about 13%, which makes the result correct on average:

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

weights = {"w": jnp.ones((10_000,), dtype=jnp.bfloat16)}
updates = {"w": jnp.full((10_000,), 1e-3)}


def mean(tree):
    return float(tree["w"].astype(jnp.float32).mean())


nearest = ax.apply_updates(weights, updates, stochastic=False)
rounded = ax.apply_updates(weights, updates, key=jr.key(0))
print(f"spacing at 1.0:   {float(jnp.finfo(jnp.bfloat16).eps)}")
print(f"round to nearest: {mean(nearest):.4f}")
print(f"stochastic:       {mean(rounded):.4f}")
assert mean(nearest) == 1.0 and abs(mean(rounded) - 1.001) < 2e-4
```

```text
spacing at 1.0:   0.0078125
round to nearest: 1.0000
stochastic:       1.0010
```

## Train in BF16

Cast the parameters once, split a rounding key at every step, and apply updates with `ax.apply_updates`. Everything else
is an ordinary training step. Here the parameters, the forward pass and the gradients are BF16:

```python
w_key, x_key = jr.split(jr.key(0))
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T
params = {
    "w": jnp.zeros((8, 4), dtype=jnp.bfloat16),
    "b": jnp.zeros((8,), dtype=jnp.bfloat16),
}


def loss_fn(params, inputs, targets):
    predictions = inputs.astype(jnp.bfloat16) @ params["w"].T + params["b"]
    return jnp.mean((predictions.astype(jnp.float32) - targets) ** 2)


def train(stochastic, mu_dtype=None, steps=1000):
    optimizer = ax.adamw(learning_rate=1e-3, weight_decay=0.0, mu_dtype=mu_dtype)

    @jax.jit
    def train_step(params, opt_state, key):
        key, rounding_key = jr.split(key)
        grads = jax.grad(loss_fn)(params, inputs, targets)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = ax.apply_updates(
            params, updates, key=rounding_key, stochastic=stochastic
        )
        return params, opt_state, key

    trained, opt_state, key = params, optimizer.init(params), jr.key(42)
    for _ in range(steps):
        trained, opt_state, key = train_step(trained, opt_state, key)
    assert trained["w"].dtype == jnp.bfloat16
    return float(loss_fn(trained, inputs, targets))


start = float(loss_fn(params, inputs, targets))
nearest_loss, stochastic_loss = train(stochastic=False), train(stochastic=True)
print(
    f"start {start:.2f}, round to nearest {nearest_loss:.2f}, stochastic {stochastic_loss:.2f}"
)
assert stochastic_loss < nearest_loss < start
```

```text
start 4.65, round to nearest 2.95, stochastic 0.94
```

With round-to-nearest the run stalls once the weights are large enough that an update of about `0.001` falls below half
a spacing. With stochastic rounding it keeps descending.

## Equinox and Meristax models

`ax.apply_updates` needs an update tree with the structure of the parameters. `ax.apply_updates_prefix` accepts an
update tree that is a prefix of the model: where the update is `None`, the whole model subtree at that position is
returned untouched, including activation functions and other non-array leaves. That makes it the function to use on an
Equinox module when only part of it trains:

```python docs-test:requires=equinox
import equinox as eqx


def to_bf16(tree):
    return jax.tree.map(
        lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x, tree
    )


model = to_bf16(
    {
        "backbone": eqx.nn.MLP(4, 16, 16, depth=1, key=jr.key(0)),
        "head": eqx.nn.Linear(16, 8, key=jr.key(1)),
    }
)
head_optimizer = ax.adamw(learning_rate=1e-3)
head_state = head_optimizer.init(model["head"])


def head_loss(head, backbone):
    predictions = jax.vmap(lambda x: head(backbone(x)))(inputs.astype(jnp.bfloat16))
    return jnp.mean((predictions.astype(jnp.float32) - targets) ** 2)


@eqx.filter_jit
def head_step(model, head_state, key):
    key, rounding_key = jr.split(key)
    grads = eqx.filter_grad(head_loss)(model["head"], model["backbone"])
    head_updates, head_state = head_optimizer.update(grads, head_state, model["head"])
    updates = {"backbone": None, "head": head_updates}  # a prefix of the model
    return ax.apply_updates_prefix(model, updates, key=rounding_key), head_state, key


before, key = model, jr.key(7)
for _ in range(200):
    model, head_state, key = head_step(model, head_state, key)
assert eqx.tree_equal(model["backbone"], before["backbone"])
assert model["head"].weight.dtype == jnp.bfloat16
head_start, head_final = (
    float(head_loss(m["head"], m["backbone"])) for m in (before, model)
)
print(f"{head_start:.2f} -> {head_final:.2f}")
assert head_final < head_start
```

To train a whole Equinox model, initialize and update the optimizer on `eqx.filter(model, eqx.is_inexact_array)` and
pass the model itself to `ax.apply_updates_prefix`. For a Meristax model, select the optimized leaves with
`meristax.core.parameters.trainable_mask(model)` instead, so that buffers such as VeRA's random bases or LoRA-FA's
frozen `A` stay out of the optimizer, and pass `weight_decay_mask=meristax.core.parameters.weight_decay_mask` to
optimizers that decay weights. [Getting started](getting-started.md#train-an-equinox-or-meristax-model) has that step in
float32; cast the model and its inputs to BF16 and pass a rounding key to make it a BF16 step.

### Wrapped weights and quantized-payload guards

Standalone optimizers and update helpers protect quantized models against silent corruption without adding any optional
imports:

- **Fail-fast trainability guards:** Every standalone optimizer `init` and active leaf of `ax.apply_updates` /
  `ax.apply_updates_prefix` rejects non-inexact active leaves (such as unpartitioned `int8`/`uint8` quantized weight
  payloads, boolean arrays, or typed PRNG keys) with `TypeError` naming the exact PyTree path and dtype. Frozen
  `None`/`optax.MaskedNode`-updated integer leaves and static subtrees in `ax.apply_updates_prefix` pass through
  untouched, so QLoRA prefix updates work directly. When `lignax` is already imported in the process, optimizer `init`
  also rejects active `"quant.frozen"` float buffers with `ValueError` while allowing `"quant.scale"` and
  `"quant.zero_point"` leaves.
- **Wrapped `.weight` discovery:** `ax.equinox_convolution_spec`, `ax.get_equinox_prism_spec`,
  `ax.get_equinox_aurora_spec`, and the default matrix, Hyperball, and Dion partitioners automatically unwrap
  `.weight`-wrapping PyTree containers (such as QAT fake-quantized weights) and exclude sibling quantizer scale leaves
  from matrix orthogonalization or sphere constraints.

```python
qlora_model = {
    "lora_b": jnp.zeros((4, 2), dtype=jnp.float32),
    "q_base": jnp.ones((4, 4), dtype=jnp.int8),
}
delta = {"lora_b": jnp.full((4, 2), 0.1), "q_base": None}
updated_qlora = ax.apply_updates_prefix(qlora_model, delta, stochastic=False)
assert jnp.array_equal(updated_qlora["q_base"], qlora_model["q_base"])

try:
    ax.adamw(1e-3).init(qlora_model)
except TypeError as exc:
    assert "q_base" in str(exc) and "int8" in str(exc)
```

## Reference

Both functions share one signature and one rule per leaf:

```text
ax.apply_updates(params, updates, key=None, stochastic=True)
ax.apply_updates_prefix(model, updates, key=None, stochastic=True)
```

| Leaf                                     | Result                                                                                                                |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| BF16 parameter                           | Parameter and update are added in float32, then rounded to BF16: stochastically, or to nearest if `stochastic=False`. |
| Any other dtype (float32, FP16, ...)     | `(param + update).astype(param.dtype)`, as in `optax.apply_updates`. `stochastic` has no effect.                      |
| Update is `None` or `optax.MaskedNode()` | The parameter, or with `apply_updates_prefix` the whole subtree, is returned unchanged.                               |

`stochastic=True` is the default and raises `ValueError` without a `key`. Pass `stochastic=False` for deterministic
updates, as the float32 examples in these guides do.

### Rounding rule

A float32 value between two adjacent BF16 values rounds away from zero with probability equal to its distance from the
BF16 value closer to zero, measured in BF16 spacings, and toward zero otherwise. The expected result is therefore the
float32 value itself. The implementation adds 16 random bits to the float32 bit pattern and truncates. It uses integer
operations only, which keeps the whole pipeline fusible by XLA.

| Input                                              | Result                                                |
| -------------------------------------------------- | ----------------------------------------------------- |
| Exactly representable in BF16                      | Unchanged; it never moves.                            |
| `+0.0`, `-0.0`                                     | Unchanged, sign included.                             |
| `inf`, `-inf`                                      | Unchanged.                                            |
| `NaN`                                              | Stays `NaN`.                                          |
| Finite, beyond the largest finite BF16 (`3.39e38`) | May round to infinity, the next value away from zero. |

### PRNG keys

`ax.apply_updates` splits the key you pass into one key per leaf. Give it a fresh key at every call: keep one key in
your training state, split it inside the step as above, and save it with your checkpoints so that a resumed run
continues the same stream. With a fixed key, the same elements round up at every step:

```python
fixed, fresh, stream = weights, weights, jr.key(0)
for _ in range(100):
    stream, step_key = jr.split(stream)
    fixed = ax.apply_updates(fixed, updates, key=jr.key(0))
    fresh = ax.apply_updates(fresh, updates, key=step_key)
print(
    f"largest weight: fixed key {float(fixed['w'].max()):.2f}, fresh keys {float(fresh['w'].max()):.2f}"
)
assert float(fixed["w"].max()) > 1.5 > float(fresh["w"].max())
```

One hundred updates of `0.001` should bring every weight near `1.1`. With fresh keys the weights end between `1.02` and
`1.20`; the fixed key leaves most of them at `1.0` and moves the rest to `1.78`.

## Optimizer state in BF16

Optimizers store their moments in float32 by default, even for BF16 parameters. When memory is the constraint, pass
`mu_dtype=jnp.bfloat16` to store them in BF16: moments are still computed in float32 and are rounded stochastically when
stored, with a key the optimizer keeps in its own state (seed it with the optimizer's `key=` argument).

```python
bf16_state_loss = train(stochastic=True, mu_dtype=jnp.bfloat16)
print(f"BF16 parameters and moments: {bf16_state_loss:.2f}")
assert bf16_state_loss < nearest_loss
```

| Optimizers                                                            | Stored in `mu_dtype`                                         | Not affected                                  |
| --------------------------------------------------------------------- | ------------------------------------------------------------ | --------------------------------------------- |
| `ax.adamw`                                                            | First and second moments, `mu` and `nu`.                     |                                               |
| `ax.muon`, `ax.prism`, `ax.aurora`, `ax.riemannian_aurora`, `ax.rmnp` | Matrix momentum `mu`.                                        |                                               |
| `ax.kron`                                                             | Momentum `mu`.                                               | Preconditioner factors: set `precond_dtype`.  |
| `ax.normuon`, `ax.contramuon`, `ax.contranormuon`                     | Matrix momentum `mu`.                                        | Second-moment statistics stay float32.        |
| `ax.trasmuon`                                                         | Matrix momentum `mu`.                                        | Row, energy and clip statistics stay float32. |
| `ax.pion`                                                             | `m_in` and `m_out`, and `v_in` and `v_out` when `b2` is set. |                                               |

Matrix optimizers also apply `mu_dtype` to both moments of their AdamW fallback for non-matrix leaves. The Hyperball,
SODA and Schedule-Free variants forward `mu_dtype` to their base optimizer. `ax.schedule_free_kron` is the exception: it
runs Kron without momentum, so it has no `mu_dtype`; use `precond_dtype` there, and `state_dtype` for the Schedule-Free
`z` sequence. `ax.adamw8` has no `mu_dtype` either: leaves of at least `min_size` elements store 8-bit moments, and
`fallback_dtype` (default float32) sets the dtype of the remaining, unquantized moments.

## When to use a precision policy instead

The functions on this page round BF16 parameters only, and leave the rounding key and its checkpointing to you. With a
fine-tuning plan, `axft.PrecisionConfig` and its presets cover the rest: float32 master parameters (which keep small
updates themselves, so their cast back to BF16 uses round-to-nearest), dynamic loss scaling for FP16, and, with
`axft.bf16_master_free_precision()`, the same stochastic rounding driven by a stream that is checkpointed and advances
only with applied updates, so a resumed run continues exactly. [Precision policies](finetuning/precision.md) describes
the modes and the steps that honor them.

## Hyperball projection

Dion3 accepts `polar_dtype="float16"` in both the direct constructor and the fine-tuning config. The reference Gram
iteration rounds between polynomial products. Auxinax retains FP32 accumulation, initial normalization, row scores,
variance, feedback and parameter deltas. The default polynomial dtype is FP32.
[Dion3 precision and backend selection](optimizers/low_rank.md#dion3-orthogonalization)

Hyperball computes logical radii and deltas in FP32, including for scanned layers and grouped convolutions. FP32 masters
preserve the radius most closely. With direct BF16 storage, `ax.apply_updates` adds the FP32 delta before stochastic or
deterministic rounding. Visible norms then include the parameter rounding error.

## Related pages

- [Precision policies](finetuning/precision.md): `axft.PrecisionConfig`, BF16 and FP16 presets, diagnostics.
- [Choosing an optimizer](optimizers/index.md): `mu_dtype` and the other shared optimizer arguments.
- [Memory](finetuning/memory.md): estimating optimizer state, 8-bit moments.
- [Multi-device training](distributed.md): rounding and sharded parameters.
- [`examples/finetuning/low_precision.py`](../examples/finetuning/low_precision.py): the BF16 modes compared on one
  model.
