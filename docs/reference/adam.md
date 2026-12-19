# Adam family

AdamW is the baseline every other optimizer in Auxinax falls back to, and the place to start when you have no reason to
pick something else. This page covers `ax.adamw` and the options that change what it stores (`mu_dtype`, 8-bit moments),
`ax.adafactor` for when even one moment per parameter is too much, and two modifiers that apply to Adam-style updates:
Magma masking and cautious updates.

## AdamW

`ax.adamw` updates and bias-corrects its moments in FP32 for real parameters, including FP16 and BF16 weights. It also
stores the moments in FP32 by default. Decoupled weight decay uses an FP32 coefficient so the product retains small
contributions before the learning rate is applied.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax as ax

w_key, x_key, init_key = jr.split(jr.key(0), 3)
inputs = jr.normal(x_key, (64, 128))
targets = inputs @ jr.normal(w_key, (256, 128)).T / 16
params = {"w": 0.02 * jr.normal(init_key, (256, 128)), "b": jnp.zeros((256,))}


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
loss, opt_state = fit(ax.adamw(learning_rate=1e-3, weight_decay=1e-2))
print(f"AdamW: {start:.3f} -> {loss:.3f}")
assert loss < start
```

The variants below are one constructor each:

```python
variants = {
    "NAdamW": ax.adamw(1e-3, nesterov=True),
    "decay on the matrix only": ax.adamw(
        1e-3, weight_decay=1e-2, weight_decay_mask={"w": True, "b": False}
    ),
    "decay mask from a function": ax.adamw(
        1e-3,
        weight_decay=1e-2,
        weight_decay_mask=lambda tree: jax.tree.map(lambda leaf: leaf.ndim > 1, tree),
    ),
}
for name, optimizer in variants.items():
    loss, _ = fit(optimizer)
    assert loss < start, name
```

| Argument               | Default        | Meaning                                                                                                                                     |
| ---------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `learning_rate`        | required       | Scalar or Optax schedule.                                                                                                                   |
| `b1`, `b2`             | `0.9`, `0.999` | Decay rates of the first and second moments.                                                                                                |
| `eps`                  | `1e-8`         | Added to the denominator outside the square root.                                                                                           |
| `weight_decay`         | `1e-4`         | Decoupled decay, scalar or schedule. It is multiplied by the learning rate, as in PyTorch.                                                  |
| `weight_decay_mask`    | `None`         | Tree of booleans (or a prefix of one), or a function of the parameters returning it. `True` leaves decay.                                   |
| `mu_dtype`             | `None`         | Storage dtype or `StateCodec` (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `PairedStateCodec`) for both moments. `None` stores FP32. |
| `nesterov`             | `False`        | `True` gives NAdamW.                                                                                                                        |
| `caution`              | `False`        | Keyword-only. Enable [Cautious AdamW (`C-AdamW`)](#cautious-updates) before decoupled decay.                                                |
| `partition_axis_names` | `None`         | Keyword-only. Mapped shard axes for cautious acceptance counts; requires `caution=True`.                                                    |
| `use_magma`            | `False`        | Enable [Magma](#magma), with `magma_p`, `magma_tau`. Mutually exclusive with `caution=True`.                                                |
| `axis_name`            | `None`         | Mapped axis that Magma reduces its alignment statistics over. Unused without Magma; rejected with `caution=True`.                           |
| `key`                  | `None`         | PRNG key for BF16 moment rounding and Magma masks. `None` seeds the state from `42`.                                                        |

`help(ax.adamw)` documents the remaining argument (`eps_root`) and the update equations.

### Store moments in BF16 or with a `StateCodec`

`mu_dtype=jnp.bfloat16` halves moment memory with stochastic rounding. To choose the storage layout for each moment,
pass a `StateCodec` to `mu_dtype`. Options include `ax.CompandedCodec()` (FlashOptim 8-bit groupwise softsign/sqrt
moments, ~1.0625 B/elem), `ax.SplitCodec()` (24-bit `bf16+int8` moments, 3 B/elem), `ax.Blockwise8Codec()` (flat
blockwise 8-bit codebook moments), or `ax.PairedStateCodec(mu=..., nu=...)` to mix codecs per role. Arithmetic stays
FP32 in every case:

```python
tree_state_nbytes = (
    ax.optim.codecs.tree_state_nbytes
)  # array bytes held by an optimizer state

_, fp32_state = fit(ax.adamw(1e-3))
loss, bf16_state = fit(ax.adamw(1e-3, mu_dtype=jnp.bfloat16))
assert loss < start
comp_loss, comp_state = fit(
    ax.adamw(1e-3, mu_dtype=ax.CompandedCodec(group_size=32, min_size=4096))
)
assert comp_loss < start
split_loss, split_state = fit(ax.adamw(1e-3, mu_dtype=ax.SplitCodec()))
assert split_loss < start
print(
    bf16_state[0].mu["w"].dtype,
    tree_state_nbytes(fp32_state),
    tree_state_nbytes(bf16_state),
    tree_state_nbytes(comp_state),
    tree_state_nbytes(split_state),
)
```

[Low precision](../concepts/low-precision.md) explains what `mu_dtype` stores for every optimizer that accepts it, and
how to round BF16 parameters or pair codecs with custom `LignaxQSpecCodec` formats.

**After a gradient spike**, a shared scale can round a small second moment to zero while its first moment survives.
Dividing that momentum by `eps` alone can produce a large finite update. With `b2 > 0`, Auxinax discards this
unsupported momentum before adding the next gradient in that coordinate. The step count stays unchanged. This applies to
encoded and lower-precision second moments. FP32 remains the default. For spiky gradients, compare with FP32 or
`SplitCodec` using [the replay benchmark](../../benchmarks/optimizer_state/adamw8.py). Four-bit moments remain
experimental.

### Build your own chain with `scale_by_adam`

`ax.scale_by_adam` is the direction without decay or learning rate, for use in `optax.chain`. It takes the same `b1`,
`b2`, `eps`, `mu_dtype`, `nesterov` and Magma arguments as `ax.adamw`:

```python
custom = optax.chain(
    optax.clip_by_global_norm(1.0),
    ax.scale_by_adam(b2=0.95),
    optax.add_decayed_weights(jnp.float32(1e-2)),
    optax.scale_by_learning_rate(1e-3),
)
loss, _ = fit(custom)
assert loss < start
```

`scale_by_adam` also has `weight_decay` and `weight_decay_mask`, which fold the decay into the direction before Magma
masks it. `ax.adamw` uses them only when `use_magma=True`; in your own chain, prefer `optax.add_decayed_weights` as
above unless you are combining decay with Magma. A Python float can cause the multiplication to run in the weight's
storage dtype. Use an explicit FP32 value for a constant or for each value returned by a decay schedule.

## AdamW with 8-bit moments

`ax.adamw8` is a convenience wrapper around `ax.adamw(..., mu_dtype=ax.Blockwise8Codec(...))` storing each large moment
tensor as one byte per element in an `ax.optim.codecs.EncodedStateLeaf`. Try it when optimizer state, not activations,
is what does not fit (for ND-sharded workloads, prefer `ax.CompandedCodec()` which avoids flat reshaping across shards):

```python
loss, state8 = fit(ax.adamw8(learning_rate=1e-3, weight_decay=1e-2, caution=True))
assert loss < start
print(
    type(state8[0].mu["w"]).__name__, state8[0].mu["b"].dtype, tree_state_nbytes(state8)
)
```

```text
EncodedStateLeaf float32 67724
```

A leaf with at least `min_size` elements is flattened and cut into blocks of `block_size` elements. Each block stores
8-bit codes into a fixed 256-entry codebook (a signed one for the first moment, an unsigned one for the second)
quantized via a zero-gather FP32-exponent algebraic encoder (without `jnp.searchsorted`), plus one scale (the block's
largest magnitude).

| What                                           | Precision                                                |
| ---------------------------------------------- | -------------------------------------------------------- |
| Moments of leaves with `size >= min_size`      | 8-bit codes plus one `scale_dtype` scale per block       |
| Moments of smaller leaves                      | `fallback_dtype` (FP32 by default)                       |
| Per-block scales                               | `scale_dtype` (FP32 by default)                          |
| Moment update, bias correction, emitted update | FP32: moments are dequantized, updated, then requantized |

| Argument                        | Default       | Meaning                                                                                               |
| ------------------------------- | ------------- | ----------------------------------------------------------------------------------------------------- |
| `block_size`                    | `2048`        | Elements per block. Each block has its own scale.                                                     |
| `min_size`                      | `4096`        | Leaves with fewer elements keep unquantized moments.                                                  |
| `stochastic_rounding`           | `False`       | Round to one of the two neighboring codes at random, weighted by distance, instead of to the nearest. |
| `quantize`                      | `True`        | `False` keeps every moment in `fallback_dtype`.                                                       |
| `scale_dtype`, `fallback_dtype` | `jnp.float32` | Dtypes of the block scales and of unquantized moments.                                                |
| `caution`                       | `False`       | Keyword-only. Enable cautious updates (`C-AdamW`) on 8-bit moments.                                   |
| `partition_axis_names`          | `None`        | Keyword-only. Mapped shard axes for cautious acceptance counts; requires `caution=True`.              |

FP16 and BF16 block scales round before codes are assigned. A finite scale outside the storage range saturates, which
limits the largest recoverable moment in that block. FP32 scales retain more range.

`learning_rate`, `b1`, `b2`, `eps`, `eps_root`, `weight_decay`, `weight_decay_mask` and `nesterov` mean what they do on
`ax.adamw`; `key` seeds the stochastic rounding. `adamw8` has no `mu_dtype`, rejects complex parameters, and raises
`ValueError` for `use_magma=True` when `quantize=True` (Magma is incompatible with `StateCodec`; it works when
`quantize=False`). For 8-bit and companded state on a fine-tuning plan and for measuring what they save, see
[memory](../how-to/memory.md).

## Adafactor

`ax.adafactor` keeps no first moment by default and replaces the second moment of a large matrix with one vector per
side. Try it when the model is large enough that AdamW's two full-size moments are a real cost. For a matrix of shape
`(m, n)` the factored statistics take `m + n` FP32 values:

```python
loss, factored_state = fit(ax.adafactor())
assert loss < start
print(
    factored_state[0].v_row["w"].shape,
    factored_state[0].v_col["w"].shape,
    tree_state_nbytes(factored_state),
)
```

```text
(128,) (256,) 2580
```

Behavior that differs from AdamW:

- **Relative step size.** With `learning_rate=None` the step is `min(0.01, 1 / sqrt(t))`, with `t` starting at one. Pass
  a scalar or schedule to override it.
- **Parameter scaling.** The step is multiplied by each tensor's RMS, floored at `parameter_scale_floor`. A tensor
  initialized at zero therefore starts with steps scaled by the floor; set `multiply_by_parameter_scale=False` if that
  is too slow. With scaling on, `update` requires `params`.
- **Weight decay.** `weight_decay` is the fraction of the parameter subtracted each step, independent of the learning
  rate.
- **Precision.** Gradients and statistics use FP32, including for BF16 and FP16 parameters. Choose a positive, normal
  FP32 value for `eps`. The row scaling uses separate square roots to keep zero-gradient rows finite next to a large
  row. The second moments themselves must fit in FP32. Complex parameters are rejected.
- **Very small gradients.** To avoid overflow, the factored update divides each weighted square by the longer axis
  length before summing. Hardware can flush terms below `1.18e-38` to zero, even if their sum would fit. Keep `eps` well
  above that minimum times the axis length. The default `1e-30` leaves room for typical matrices.

| Argument                      | Default | Meaning                                                                                  |
| ----------------------------- | ------- | ---------------------------------------------------------------------------------------- |
| `learning_rate`               | `None`  | `None` selects the relative step size.                                                   |
| `factored`                    | `True`  | `False` stores dense second moments.                                                     |
| `min_dim_size_to_factor`      | `128`   | A leaf is factored along its two largest axes when both have at least this many entries. |
| `decay_rate`                  | `0.8`   | Controls Optax's second-moment decay schedule.                                           |
| `clipping_threshold`          | `1.0`   | Clip each tensor's update RMS to this value. `None` disables it.                         |
| `multiply_by_parameter_scale` | `True`  | Scale the step by the parameter RMS.                                                     |
| `parameter_scale_floor`       | `1e-3`  | Lower bound of that RMS.                                                                 |
| `momentum`                    | `None`  | A value in `[0, 1)` adds a dense FP32 first moment.                                      |
| `weight_decay`                | `0.0`   | Per-step fraction of the parameter.                                                      |
| `eps`                         | `1e-30` | Positive normal FP32 floor added to the second moment.                                   |

Adafactor takes no `mu_dtype`, `weight_decay_mask` or Magma arguments. The implementation is checked against Optax's
Adafactor; see [research profiles](../research/profiles.md#adafactor-and-the-dion-family) for the evidence and
[references](../research/references.md#adafactor) for the paper.

## Magma

Magma (momentum-aligned gradient masking) randomly drops whole-tensor updates and damps the ones it keeps. For each
parameter tensor and each step it:

1. computes the cosine between the raw gradient and the current first moment, divides it by `magma_tau`, applies a
   sigmoid, and folds the result into a per-tensor score with an EMA of decay 0.9 (scores start at 0.5);
1. draws one Bernoulli sample with keep probability `magma_p`;
1. emits either zero or the complete proposed update multiplied by the score.

Moments and scores advance on every step, including the dropped ones.

```python
loss, magma_state = fit(
    ax.adamw(1e-3, weight_decay=1e-2, use_magma=True, key=jr.key(0))
)
assert loss < start
scores = magma_state[0].magma_s
assert scores["w"].shape == () and 0.5 < float(scores["w"]) < 1.0
```

| Argument    | Default | Meaning                                                                                                                                         |
| ----------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_magma` | `False` | Enable one mask and one FP32 alignment score per parameter tensor.                                                                              |
| `magma_p`   | `0.5`   | Probability of keeping a tensor's update. At `0` weights stay fixed while moments advance; at `1` every update is kept and scaled by its score. |
| `magma_tau` | `2.0`   | Positive, finite temperature of the alignment sigmoid.                                                                                          |
| `key`       | `None`  | PRNG key for the mask draws. `None` seeds the state from `42`.                                                                                  |

For a given gradient and state, the expected update is the proposed update times `magma_p * score`, so an optimizer with
Magma moves less per step than the same optimizer without it. Choose the learning rate on the target workload; the
paper's [learning-rate ablation](https://arxiv.org/html/2602.15322v1#A3.SS5) discusses this.

These optimizers accept `use_magma`:

| Optimizer                                                  | What is masked                                                    |
| ---------------------------------------------------------- | ----------------------------------------------------------------- |
| `ax.adamw`, `ax.scale_by_adam`                             | Every leaf.                                                       |
| `ax.muon`, `ax.prism`, `ax.aurora`, `ax.riemannian_aurora` | Matrix leaves and AdamW fallback leaves, each with its own score. |
| `ax.kron`                                                  | Every leaf.                                                       |

The mask applies to the update after weight decay has been added, so a dropped step skips the decay too. The Hyperball
wrappers of these optimizers take `use_magma` as well: the mask applies to the inner direction and the Hyperball
projection runs after it. The `soda_*` wrappers build their base optimizer with Magma off. `ax.adamw8` raises
`ValueError` for `use_magma=True` when `quantize=True` (supporting Magma only when `quantize=False`), and the remaining
optimizers have no such argument ([argument support](../concepts/optimizer-routing.md#argument-support)).

On a fine-tuning plan, grouped AdamW supports Magma and derives a distinct mask stream for each group; see
[fine-tuning optimizers](../how-to/optimizers.md). The equations, the replayed reference trace and the compiled memory
cost are in [research profiles](../research/profiles.md#magma).

## Cautious updates

`ax.adamw(..., caution=True)` builds Cautious AdamW (`C-AdamW`), wrapping `ax.scale_by_adam` in
`ax.cautious_preconditioner` prior to decoupled weight decay and learning-rate scaling so neither decay nor step-size
scaling is masked. Inside a manual `jax.shard_map`, pass the sharded parameter axes as `partition_axis_names=` (do not
pass `axis_name`, which belongs to Magma and is rejected when `caution=True`). `caution=True` is mutually exclusive with
`use_magma=True` and rejects complex parameters or complex `mu_dtype`.

For custom chains or per-leaf selective masking (for example leaving 1-element quantizer scales uncautious inside a
single shared preconditioner), call `ax.cautious_preconditioner(inner, *, partition_axis_names=None, mask=None)`
directly. It wraps a transform that produces a positive direction (one you still have to negate and scale), zeroes
entries whose sign disagrees with the gradient, divides each masked tensor by the fraction of entries it kept, and emits
zero when every entry disagrees:

```python
loss, _ = fit(ax.adamw(1e-3, weight_decay=1e-2, caution=True))
assert loss < start

masked_cautious_adamw = optax.chain(
    ax.cautious_preconditioner(
        ax.scale_by_adam(),
        mask={"w": True, "b": False},
    ),
    optax.add_decayed_weights(jnp.float32(1e-2)),
    optax.scale_by_learning_rate(1e-3),
)
loss, _ = fit(masked_cautious_adamw)
assert loss < start
```

The wrapped transform owns all the state (`ScaleByAdamState` is unchanged). In `mask=`, static `False`, `None`, or
`optax.MaskedNode` leaves (or prefix subtrees) bypass masking at trace time with zero collectives, static `True` masks
the subtree, a traced 0-D `jnp.bool_` array selects with `jnp.where`, and a callable `mask(params)` requires `params` at
`update`. The comparison uses
[HeavyBall's sign-bit rule](https://github.com/HomebrewML/HeavyBall/blob/44b4bb46483da14d81f2417c2bb39e0c9da42fb3/heavyball/utils.py#L3432-L3435).
Positive zero agrees with a positive direction, and negative zero with a negative direction. A strict positive-product
test would drop both. This detail matters with sparse gradients and values that round to zero. Complex parameters,
gradients, and directions are rejected at `init` and `update`. For local shards inside a named map, pass the mesh axes
that partition the tensor as `partition_axis_names` so the kept fraction is counted over the whole tensor
([multi-device training](../how-to/distributed.md)). `ax.soap(caution=True)` applies the same rule inside SOAP
([preconditioned optimizers](preconditioned.md)).

## Related pages

- [Choosing an optimizer](../concepts/optimizer-routing.md): comparison table and the conventions shared by all
  optimizers.
- [Low precision](../concepts/low-precision.md): `mu_dtype`, stochastic rounding and `ax.apply_updates`.
- [Fine-tuning optimizers](../how-to/optimizers.md): AdamW, 8-bit AdamW, Adafactor and Magma on a plan.
- [Memory](../how-to/memory.md): estimating and measuring optimizer state.
- [References](../research/references.md): papers for AdamW, Adafactor, Magma and cautious updates.
