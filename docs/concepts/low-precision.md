# Low precision

Storing parameters in BF16 (`bfloat16`) halves their memory, but a BF16 number carries only eight significant bits, so a
small update can be rounded away. This page covers the core tools for training in BF16 without a fine-tuning plan:
`ax.apply_updates` with stochastic rounding, and BF16 optimizer state through `mu_dtype`. For float32 master parameters,
FP16 and loss scaling, use a [precision policy](../how-to/precision.md) instead.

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
optimizers that decay weights. [Getting started](../getting-started.md#train-an-equinox-or-meristax-model) has that step
in float32; cast the model and its inputs to BF16 and pass a rounding key to make it a BF16 step.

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
either `mu_dtype=jnp.bfloat16` (stochastically rounded BF16 moments, 2 B/elem) or an immutable `ax.StateCodec` instance
to `mu_dtype`:

### State codecs

- **`ax.CompandedCodec(group_size=32, scale_dtype=jnp.bfloat16, min_size=4096)`** — FlashOptim 8-bit groupwise companded
  EMA moments (signed softsign `mu`, pre-absmax square-root `nu`, ~1.0625 B/elem) along the rightmost divisible logical
  axis with zero padding and ND GSPMD sharding support.
- **`ax.SplitCodec(stochastic_rounding=False)`** — HeavyBall/FlashOptim 24-bit half-shifted ULP `bf16+int8` moments (3
  B/elem), shape-agnostic and compatible with both EMA and heavy-ball accumulators (as well as `pion`, `galore_adamw`,
  and `apollo_adamw`).
- **`ax.Blockwise8Codec(block_size=2048, min_size=4096)`** — BitsAndBytes-style flat blockwise 8-bit codebook moments
  using a zero-gather FP32-exponent algebraic encoder (the backend of `ax.adamw8`).
- **`ax.PairedStateCodec(mu=..., nu=...)`** — Mix distinct codecs for first and second moments (for example companded
  `mu` with 24-bit split `nu`).

Moments are still decoded, updated, and bias-corrected in float32 before re-encoding into an
`ax.optim.codecs.EncodedStateLeaf`:

```python
bf16_state_loss = train(stochastic=True, mu_dtype=jnp.bfloat16)
companded_loss = train(
    stochastic=True,
    mu_dtype=ax.CompandedCodec(group_size=4, min_size=8),
)
split_loss = train(
    stochastic=True,
    mu_dtype=ax.SplitCodec(stochastic_rounding=False),
)
paired_loss = train(
    stochastic=True,
    mu_dtype=ax.PairedStateCodec(
        mu=ax.CompandedCodec(group_size=4, min_size=8),
        nu=ax.SplitCodec(),
    ),
)
print(
    f"BF16={bf16_state_loss:.2f}, Companded={companded_loss:.2f}, "
    f"Split={split_loss:.2f}, Paired={paired_loss:.2f}"
)
assert companded_loss < nearest_loss and split_loss < nearest_loss
assert paired_loss < nearest_loss
```

| Optimizers                                                            | Stored in `mu_dtype`                                         | Codec support                                | Not affected                                  |
| --------------------------------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------- | --------------------------------------------- |
| `ax.adamw`                                                            | First and second moments, `mu` and `nu`.                     | Any `StateCodec` (rejects `use_magma=True`). |                                               |
| `ax.muon`, `ax.prism`, `ax.aurora`, `ax.riemannian_aurora`, `ax.rmnp` | Matrix momentum `mu`.                                        | EMA codecs on `"ema"`; `SplitCodec` on all.  |                                               |
| `ax.kron`                                                             | Momentum `mu`.                                               | Any `StateCodec` (rejects `use_magma=True`). | Preconditioner factors: set `precond_dtype`.  |
| `ax.normuon`, `ax.contramuon`, `ax.contranormuon`                     | Matrix momentum `mu`.                                        | EMA codecs on `"ema"`; `SplitCodec` on all.  | Second-moment statistics stay float32.        |
| `ax.trasmuon`                                                         | Matrix momentum `mu`.                                        | EMA codecs on `"ema"`; `SplitCodec` on all.  | Row, energy and clip statistics stay float32. |
| `ax.pion`                                                             | `m_in` and `m_out`, and `v_in` and `v_out` when `b2` is set. | `SplitCodec` (deterministic or stochastic).  |                                               |
| `ax.optim.galore.galore_adamw`, `ax.optim.apollo.apollo_adamw`        | Projected subspace moments.                                  | Deterministic `SplitCodec` only.             | Projection bases stay float32.                |

When a low-precision variance rounds to zero, Adam, GaLore, APOLLO and Pion with positive `b2` drop any finite momentum
left at that coordinate before processing the new gradient. The
[spike replay](../designs/03-low-precision-storage-and-codecs.md#vanishing-second-moments) compares accuracy and memory.
Use a floating dtype that can store zero and negative values for direct or fallback moments. E8M0 is a scale format.

Pion returns FP32 updates even for BF16 parameters. Independent rounding can perturb paired entries of a matrix moment.
Pion restores skew-symmetry in the first moments and symmetry in the second moments after reading BF16 or encoded state.
Its [quadratic rotation](../reference/spectral.md#pion) still incurs truncation error.

Matrix optimizers also apply `mu_dtype` to both moments of their AdamW fallback for non-matrix leaves. The Hyperball,
SODA and Schedule-Free variants forward `mu_dtype` to their base optimizer (`state_dtype` on SODA and Schedule-Free
remains float-only). `ax.schedule_free_kron` has no `mu_dtype`; use `precond_dtype` and `state_dtype`. `ax.adamw8` is a
thin wrapper around `ax.adamw(..., mu_dtype=ax.Blockwise8Codec(...))` that also supports `caution=True` and
`partition_axis_names`.

### Custom `lignax` `QSpec` state codecs

For FP8, MXFP8, NVFP4, or bit-packed NF4 optimizer-state experiments, `auxinax.integrations.lignax.LignaxQSpecCodec`
loads Lignax only when you build the codec. Use a dynamic range and `encoding.row_ndim=1` for both moments. A codebook
must contain zero exactly, so the first optimizer step starts with zero moments. NF4 uses index 7. Other custom formats
must encode and decode zero with code 0.

```python docs-test:requires=lignax
import warnings

import lignax

from auxinax.integrations.lignax import LignaxQSpecCodec

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    mxfp8_codec = LignaxQSpecCodec(lignax.presets.mxfp8, min_size=64)
    nf4_packed_codec = LignaxQSpecCodec(lignax.presets.nf4, min_size=64, packed=True)

big_params = {"w": jnp.ones((64, 64), dtype=jnp.float32)}
big_grads = {"w": jnp.full((64, 64), 0.05, dtype=jnp.float32)}
for codec in (mxfp8_codec, nf4_packed_codec):
    tx = ax.adamw(1e-3, mu_dtype=codec)
    st = tx.init(big_params)
    upd, st = jax.jit(tx.update)(big_grads, st, big_params)
    assert isinstance(st[0].mu["w"], ax.optim.codecs.EncodedStateLeaf)
    assert jnp.all(jnp.isfinite(upd["w"]))
```

Keep `row_ndim=1` for both moment specs. Use the same live codec on restore. If your device count changes, check that
each shard still contains complete quantization groups. Include fallback leaves, scales, counters and temporary decode
buffers when comparing a packed representation to the built-in companded codec. Smaller stored moments can increase peak
training memory. The [codec design](../designs/03-low-precision-storage-and-codecs.md) includes measured hardware
tradeoffs.

## When to use a precision policy instead

The functions on this page round BF16 parameters only, and leave the rounding key and its checkpointing to you. With a
fine-tuning plan, `axft.PrecisionConfig` and its presets cover the rest: float32 master parameters (which keep small
updates themselves, so their cast back to BF16 uses round-to-nearest), dynamic loss scaling for FP16, and, with
`axft.bf16_master_free_precision()`, the same stochastic rounding driven by a stream that is checkpointed and advances
only with applied updates, so a resumed run continues exactly. [Precision policies](../how-to/precision.md) describes
the modes and the steps that honor them.

## Hyperball projection

Dion3 accepts `polar_dtype="float16"` in both the direct constructor and the fine-tuning config. The reference Gram
iteration rounds between polynomial products. Auxinax retains FP32 accumulation, initial normalization, row scores,
variance, feedback and parameter deltas. The default polynomial dtype is FP32.
[Dion3 precision and backend selection](../reference/low-rank.md#dion3-orthogonalization)

Hyperball computes logical radii and deltas in FP32, including for scanned layers and grouped convolutions. FP32 masters
preserve the radius most closely. With direct BF16 storage, `ax.apply_updates` adds the FP32 delta before stochastic or
deterministic rounding. Visible norms then include the parameter rounding error.

## Quantization-aware training

Auxinax supports Quantization-Aware Training (QAT), QLoRA, and EfficientQAT `E2E-QP` without pulling `lignax` or
`meristax` into `import auxinax`. Choose the tier that matches your stack:

### Pure JAX with Lignax (Tier 2)

For standalone JAX models, use `lignax.partition` and `lignax.combine` to keep frozen quantized buffers out of
`jax.grad` and optimizer state, pass `lignax.decay_mask(trainable, decay_latent=False)` (ParetoQ zero latent decay) to
`ax.adamw` or `optax.multi_transform`, and clip latent weights with `lignax.clip_latent(trainable, frozen)` after
`ax.apply_updates`. When donating `(trainable, opt_state)` via `jax.jit(..., donate_argnums=(0, 1))`, snapshot compact
codes with `lignax.quantized_codes(trainable, frozen)` **before** the step and pass them to `lignax.grid_flip_fraction`
afterward so donated buffers are never read after deletion:

```python docs-test:requires=lignax
from functools import partial

import lignax
import optax

tier2_spec = lignax.QSpec(
    encoding=lignax.Encoding(
        format=lignax.IntFormat(bits=4, signed=True),
        scales=(
            lignax.ScaleLevel(
                granularity=lignax.Block(axis=-1, size=8),
                scale_dtype="float32",
                symmetric=False,
            ),
        ),
    ),
    range=lignax.Learned(init="minmax", grad_scale="lsq"),
    rounding="nearest",
)
tier2_plan = lignax.QuantPlan([lignax.Rule("w", spec=tier2_spec)])
tier2_model = lignax.prepare(
    {"w": 0.1 * jr.normal(jr.key(10), (16, 16)), "b": jnp.zeros((16,))},
    tier2_plan,
)
tier2_trainable, tier2_frozen = lignax.partition(tier2_model)
tier2_decay = lignax.decay_mask(tier2_trainable, decay_latent=False)
# Mask cautious updates off quantizer scales/zero-points while keeping latent weights cautious.
tier2_caution_mask = lignax.decay_mask(tier2_trainable, min_ndim=0, decay_latent=True)
tier2_tx = optax.chain(
    ax.cautious_preconditioner(ax.scale_by_adam(eps=1e-8), mask=tier2_caution_mask),
    optax.add_decayed_weights(jnp.float32(0.05), mask=tier2_decay),
    optax.scale_by_learning_rate(1e-2),
)
tier2_state = tier2_tx.init(tier2_trainable)
tier2_x = jr.normal(jr.key(11), (16, 16))
tier2_y = jr.normal(jr.key(12), (16, 16))


def tier2_loss(trainable, frozen):
    resolved = lignax.resolve(lignax.combine(trainable, frozen))
    return jnp.mean((tier2_x @ resolved["w"].T + resolved["b"] - tier2_y) ** 2)


@partial(jax.jit, donate_argnums=(0, 1))
def tier2_step(trainable, opt_state, frozen):
    loss, grads = jax.value_and_grad(tier2_loss)(trainable, frozen)
    updates, opt_state = tier2_tx.update(grads, opt_state, trainable)
    trainable = ax.apply_updates(trainable, updates, stochastic=False)
    trainable = lignax.clip_latent(trainable, frozen)
    return trainable, opt_state, loss


codes_before = lignax.quantized_codes(tier2_trainable, tier2_frozen)
tier2_trainable, tier2_state, tier2_val = tier2_step(
    tier2_trainable, tier2_state, tier2_frozen
)
flips = lignax.grid_flip_fraction(codes_before, tier2_trainable, tier2_frozen)
health = lignax.quantizer_health(tier2_trainable, tier2_frozen)
assert jnp.isfinite(tier2_val) and jnp.isfinite(flips["global_flip_fraction"])
assert float(health["nonfinite_scale_count"]) == 0.0
```

### Meristax plans with `auxinax.finetune` (Tier 1)

On Meristax models, compile with `axft.qat_adamw` (ParetoQ zero latent decay, `eps=1e-8`, optional `caution=True`), bind
`project_params_fn=lignax.clip_latent` with `project_params_takes_frozen=True`, and run `axft.make_finetune_update_step`
so `plan.frozen` passes dynamically without embedding frozen blockwise scales as XLA constants. The QAT example below
uses [LSQ](https://arxiv.org/abs/1902.08153) gradient scaling on an asymmetric weight grid. Its rounded zero points
differ from the real activation offsets in [LSQ+](https://arxiv.org/abs/2004.09576).

Use `axft.lora_adamw(..., eps=1e-8)` for the frozen NF4 model below. To train adapters and learned grid parameters
together, attach LoRA to the prepared model before conversion. Set `train_quant_scales=True` and `train_head=False` on
the PEFT spec. [Group rules](../how-to/optimizers.md#qat-cautious-adamw-and-e2e-qp-recipes) can then adjust the grid's
rate or freeze it. They do not select trainable parameters.

When moving from Stage-1 QAT to Stage-2 EfficientQAT `E2E-QP` (`meristax.quantize.prepare_fixed_codes` +
`meristax.finetune.quant_scales_trainable_spec`), compile with `axft.qat_scale_only_adamw` and initialize fresh
optimizer moments via `bundle.init`:

```python docs-test:requires=lignax,meristax,equinox
import equinox as eqx
import lignax
import optax

import auxinax.finetune as axft
import meristax.finetune as mxft
import meristax.quantize as mxq
import meristax.vision.models as mxvm


def _make_demo_vit():
    return mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=4,
        key=jr.key(20),
    )


vit = _make_demo_vit()
batch_x = jr.normal(jr.key(21), (4, 3, 32, 32))
batch_y = jnp.array([0, 1, 2, 3])

# Keep latent weights free of decay and scale the grid gradients with the LSQ rule.
asymmetric_w4 = lignax.QSpec(
    encoding=lignax.Encoding(
        format=lignax.IntFormat(bits=4, signed=True),
        scales=(
            lignax.ScaleLevel(
                granularity=lignax.Block(axis=-1, size=16),
                scale_dtype="float32",
                symmetric=False,
            ),
        ),
    ),
    range=lignax.Learned(init="minmax", grad_scale="lsq"),
    rounding="stochastic",
)
qat_vit = lignax.prepare(vit, mxq.weight_plan(vit, asymmetric_w4, min_in_features=16))
qat_plan = mxft.prepare_finetune(qat_vit, trainable=mxft.TrainableSpec(mode="full"))
qat_bundle = axft.compile_optimizer(
    qat_plan,
    recipe=axft.qat_adamw(
        total_steps=4, base_lr=1e-3, caution=True, scale_lr_multiplier=0.5
    ),
    project_params_fn=lignax.clip_latent,
    project_params_takes_frozen=True,
)


def qat_loss(m, model_state, forward_key, x, y, *, quantization_key):
    del forward_key
    logits = jax.vmap(
        lambda img: mxq.call_resolved(
            m, lambda mod: mod(img, inference=True), key=quantization_key
        )
    )(x)
    return (
        optax.softmax_cross_entropy_with_integer_labels(logits, y).mean(),
        model_state,
    )


raw_qat_step = axft.make_finetune_update_step(
    qat_loss, qat_bundle, pass_quantization_key=True
)
frozen_arrays, frozen_static = eqx.partition(qat_plan.frozen, eqx.is_array)
donated_qat_step = jax.jit(
    lambda tr, st, fr_arr, x, y: raw_qat_step(
        tr, st, eqx.combine(fr_arr, frozen_static), x, y
    ),
    donate_argnums=(0, 1),
)
qat_state = axft.init_finetune_step_state(qat_bundle, qat_plan.trainable, rng_seed=0)
qat_codes_before = lignax.quantized_codes(qat_plan.trainable, qat_plan.frozen)
qat_trainable, qat_state, qat_info = donated_qat_step(
    qat_plan.trainable, qat_state, frozen_arrays, batch_x, batch_y
)
qat_flips = lignax.grid_flip_fraction(qat_codes_before, qat_trainable, qat_plan.frozen)
assert bool(qat_info.update_applied) and jnp.isfinite(qat_flips["global_flip_fraction"])

# Stage 2 (E2E-QP): convert to fixed codes and initialize fresh optimizer moments for scales.
fixed_vit = mxq.prepare_fixed_codes(lignax.convert(qat_plan.combine(qat_trainable)))
e2e_plan = mxft.prepare_finetune(
    fixed_vit,
    trainable=mxft.quant_scales_trainable_spec(train_norm=True, train_bias=True),
)
e2e_bundle = axft.compile_optimizer(
    e2e_plan, recipe=axft.qat_scale_only_adamw(total_steps=4, base_lr=5e-4)
)
e2e_step = eqx.filter_jit(
    axft.make_finetune_update_step(qat_loss, e2e_bundle, pass_quantization_key=True)
)
e2e_state = axft.init_finetune_step_state(e2e_bundle, e2e_plan.trainable, rng_seed=1)
_, _, e2e_info = e2e_step(
    e2e_plan.trainable, e2e_state, e2e_plan.frozen, batch_x, batch_y
)
assert bool(e2e_info.update_applied) and jnp.isfinite(e2e_info.value)

# Freeze the converted NF4 backbone and the head. Only adapters receive optimizer state.
nf4 = lignax.presets.make_nf4(block_size=16)
qlora_base = _make_demo_vit()
qlora_vit = mxft.apply_lora(
    lignax.convert(
        lignax.prepare(qlora_base, mxq.weight_plan(qlora_base, nf4, min_in_features=16))
    ),
    mxft.LoRAConfig(rank=4, alpha=8.0),
    key=jr.key(22),
)
qlora_plan = mxft.prepare_finetune(
    qlora_vit,
    trainable=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False),
)
qlora_recipe = axft.lora_adamw(total_steps=4, base_lr=1e-3, eps=1e-8)
qlora_bundle = axft.compile_optimizer(qlora_plan, recipe=qlora_recipe)
assert qlora_bundle.optimizer_config.eps == 1e-8
```

### Switching from float training to QAT

Finish the current accumulation window. Prepare learned ranges on the current weights and rebuild the plan. Use
`axft.transfer_optimizer_state(..., counter_policy="continue_global_step")` between compatible plans. Check
`report.preserved_ids`, `report.reset_ids`, `report.new_ids` and `report.warnings` before resuming. New quantizer
moments need a fresh Adam bias correction even when the schedule continues. A shared counter can require resetting other
leaves in the same group. Keep `state.counters` and the RNG streams when initializing the new step state. See the
[migration and freeze test](../../tests/integrations/test_meristax_plan.py) for an executable example.

The [observed step experiment](../../benchmarks/finetuning/observed.py) is for researchers testing delayed scaling. It
requires a transformation that observes actual backward operands. A forward-only state reducer cannot supply those
observations. Its
[acceptance rules](../designs/01-quantization-routing-and-steps.md#53-observing-both-sides-of-differentiation)
distinguish a finite range rejection from an overflow that should reduce the loss scale.

## Related pages

- [Precision policies](../how-to/precision.md): `axft.PrecisionConfig`, BF16 and FP16 presets, diagnostics.
- [Choosing an optimizer](optimizer-routing.md): `mu_dtype` and the other shared optimizer arguments.
- [Memory](../how-to/memory.md): estimating optimizer state, 8-bit moments.
- [Multi-device training](../how-to/distributed.md): rounding and sharded parameters.
- [`examples/finetuning/low_precision.py`](../../examples/finetuning/low_precision.py): the BF16 modes compared on one
  model.
