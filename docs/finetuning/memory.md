# Memory and diagnostics

Optimizer state can be larger than the parameters it trains: AdamW keeps two moments per parameter, and matrix
preconditioners keep factors on top. This page shows how to estimate that state from a plan before allocating it, how to
measure an initialized state, how to shrink it (8-bit or BF16 moments), and how to move it to host memory between uses.
Every figure here counts optimizer state only; model activations, gradients and compiler temporaries are outside all of
these reports.

## Estimate before training

Compile the bundle, then ask for an estimate. Nothing is allocated:

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.finetune as axft
import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=4,
    key=jr.key(0),
)
labels = jnp.arange(16) % 4
images = jr.normal(jr.key(1), (16, 3, 16, 16)) + labels[:, None, None, None]


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
recipe = axft.full_ft_adamw(total_steps=20, base_lr=3e-3)
optim = axft.compile_optimizer(plan, recipe=recipe)

estimate = axft.estimate_optimizer_state_memory(plan, optim)
print(
    optim.report.trainable_bytes,
    optim.report.estimated_state_bytes,
    estimate.total_bytes,
)
print(estimate.by_category)
print(estimate.by_group["head_decay"], len(estimate.leaves))
print(estimate.warnings[0])
```

```text
128400 256800 256800
{'first_moment': 128400, 'second_moment': 128400}
1024 66
static estimates exclude wrapper counters, finite guards, RNG keys, schedule-free averaging state, and accumulation buffers.
```

There are two estimates, and they answer different questions:

- `optim.report.estimated_state_bytes` is one integer in the compile report. For single-step, unmixed, unfrozen AdamW
  without enabled `StateQuantizationConfig` (and without forced-FP32 quantizer-scale overrides over non-FP32 moments) it
  counts the two moments per trainable parameter analytically. For all other bundles—any enabled
  `StateQuantizationConfig` codec (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `LignaxQSpecCodec`), Kron,
  Muon/NorMuon/Aurora/PRISM, Schedule-Free, GaLore, APOLLO, Dion, Adafactor, SOAP, Shampoo, paired adapters, or any
  bundle using accumulation, Flora, convolution routes, mixed group optimizers, `freeze_after_steps`, or forced-FP32
  quantizer-scale moments over non-FP32 `moment_dtype`—it traces the final wrapped initializer with `jax.eval_shape`,
  counting every state leaf including outer guards and counters.
- `axft.estimate_optimizer_state_memory(plan, optim)` shares that exact analytic-vs-traced rule and returns an
  `OptimizerStateMemoryEstimate` with a breakdown by category, by plan group and by placement, and one row per state
  leaf. It raises `ValueError` when `plan` is not the plan the bundle was compiled from.

Plain single-step unmixed AdamW without codecs uses a per-leaf model. Its warnings identify the excluded wrapper state.
Kron always traces the initializer, including when you compare factor dtypes. At the configured precision and without
optional master copies, a traced bundle's `optim.report.estimated_state_bytes` matches `estimate.total_bytes` and
`measured.total_bytes`. The shape trace needs no device allocation for the state. It counts each wrapper, key and
counter once. A model field named `projection` or `v` keeps the category of the optimizer slot that holds it.

## Measure an initialized state

`axft.optimizer_state_memory_summary(optim, opt_state)` walks a real state and returns an `OptimizerStateMemorySummary`:

```python docs-test:requires=meristax,equinox
opt_state = optim.init(plan.trainable)
summary = axft.optimizer_state_memory_summary(optim, opt_state)
print(summary.total_bytes, summary.estimated_state_bytes)
print(summary.by_category)
```

```text
256830 256800
{'counter': 20, 'finite_guard': 2, 'first_moment': 128400, 'rng': 8, 'second_moment': 128400}
```

`summary.bytes_by_addressable_device` sums JAX buffer sizes on each local device, including replicas. The total and
breakdowns use logical array bytes, computed as element count times dtype itemsize. For example, 128 × 256 native INT4
codes count as 32,768 logical bytes. A backend that packs them already stores 16,384 bytes of codes, so explicitly
packing them may save no device memory. Count scales separately. Neither measure includes allocator overhead, scratch
buffers or activations. Profile peak usage during an update before choosing a codec.

`by_placement` splits the logical bytes into `unsharded`, `replicated` and `globally_sharded`
([distributed training](../distributed.md)). In measured and traced states, `by_group` counts only leaves whose path
names a compiled plan group. Shared counters and slots indexed by position can make the breakdown partial. The analytic
AdamW estimate uses the plan labels directly.

## Compare optimizers

Because the estimate needs only a plan and a bundle, comparing candidates costs a compile each:

```python docs-test:requires=meristax,equinox
import auxinax as ax

companded = axft.StateQuantizationConfig(
    enabled=True,
    codec=ax.CompandedCodec(group_size=32, min_size=256),
)
blockwise = axft.StateQuantizationConfig(
    enabled=True,
    codec=ax.Blockwise8Codec(block_size=256, min_size=256),
)
bundles = {
    "AdamW": optim,
    "AdamW, BF16 moments": axft.adamw_from_plan(
        plan, total_steps=20, base_lr=3e-3, moment_dtype=jnp.bfloat16
    ),
    "AdamW, Companded": axft.adamw_from_plan(
        plan, total_steps=20, base_lr=3e-3, state_quantization=companded
    ),
    "AdamW, 8-bit blocks": axft.adamw8_from_plan(
        plan, total_steps=20, base_lr=3e-3, state_quantization=blockwise
    ),
    "Kron": axft.compile_optimizer(plan, recipe=recipe, method=axft.KronConfig()),
    "GaLore, rank 4": axft.compile_optimizer(
        plan, recipe=recipe, method=axft.GaLoreConfig(rank=4)
    ),
}
for name, bundle in bundles.items():
    static = axft.estimate_optimizer_state_memory(plan, bundle)
    measured = axft.optimizer_state_memory_summary(bundle, bundle.init(plan.trainable))
    print(
        f"{name:21}{bundle.report.estimated_state_bytes:8}{static.total_bytes:8}{measured.total_bytes:8}"
    )
```

```text
AdamW                  256800  256800  256830
AdamW, BF16 moments    128400  128400  128430
AdamW, Companded       112446  112446  112446
AdamW, 8-bit blocks    110142  110142  110142
Kron                   181643  181643  181643
GaLore, rank 4         144210  144210  144210
```

The columns are the report's integer, the estimate and the measurement, in bytes, for 128,400 bytes of trainable
parameters. Three things to read from it:

- The measurement exceeds a static estimate by the counters, guards and keys the warning lists. A traced estimate
  (Companded, 8-bit blocks, Kron and GaLore here) matches both the compile report and the measurement.
- For Kron, `preconditioner_bytes` is 52,900 and `preconditioner_aux_bytes` 209, and `preconditioner_factors` lists each
  factor with its shape and storage kind.
- The ranking on this toy model does not transfer. Factor and projection sizes depend on each layer's shape, so run the
  comparison on your own plan.

For a plain, single-step Kron bundle, `preconditioner_dtype=jnp.bfloat16` prices only the real factors in BF16. The
trace still counts complex64 factors, momentum, bounds and wrapper state in their original dtypes. A conflicting
override requires a single optimizer with no freeze rules, accumulation, Flora, state quantization or convolution
routes. `include_master_params=True` adds a `"master_params"` category when the bundle's
[precision policy](precision.md) keeps FP32 masters or 1 B/elem split `int8` residuals (`master_params="split"`); when
it does and you leave the keyword off, `warnings` says that masters are excluded. For a measured state, pass
`master_params=` to the summary.

The per-leaf model also leaves out what wrappers add: an EMA or SWA average ([averaging](averaging.md)) stores one more
copy of the trainable parameters, and gradient accumulation stores one gradient-sized buffer. A traced estimate counts
them. Where the estimate and the measurement disagree, the measurement is the fact.

`axft.estimate_optimizer_state(groups, precision=None, state_quantization=None)` computes the Adam-style figure from
compiled groups alone for real parameters. Pass `trainable=` for a plan with complex leaves to count the complex first
moments and real squared magnitudes; `estimate_optimizer_state(optim.report.groups)` returns 256,800 here. With an
enabled `state_quantization` it also needs `trainable=` and `labels=`.

For reference figures on a larger layer, [research profiles](research_profiles.md) compares a rank-8 adapter on a
512-by-768 layer: 49,422 bytes for LoRA-FA, 122,910 for LoRA with AdamW and 3,186,702 for LoRA-Pro, counting optimizer
state, the finite-gradient guard and FP32 masters for BF16 factors.
[`benchmarks/finetuning/memory.py`](../../benchmarks/finetuning/memory.py) produces those numbers, and compiled
temporaries are reported separately ([benchmark notes](../../benchmarks/finetuning/README.md)).

## Store moments in 8 bits

`axft.StateQuantizationConfig` compresses optimizer moments with any `ax.StateCodec` across AdamW, Muon/NorMuon, Aurora,
PRISM, Kron, Schedule-Free, GaLore, and APOLLO plans (keeping `optimizer.name` intact, so `caution=True` and factorized
AdamW state work directly with codecs). The default codec is `"companded"` (`ax.CompandedCodec`, 1.0625 B/elem with ND
GSPMD sharding); `"split"` selects 24-bit `ax.SplitCodec`, and `"blockwise"` (or `axft.adamw8_from_plan`) selects
`ax.Blockwise8Codec` ([how the codecs work](../optimizers/adam.md#adamw-with-8-bit-moments)). The `state_policy` column
of the group table shows which groups are eligible:

```python docs-test:requires=meristax,equinox
adamw8 = bundles["AdamW, 8-bit blocks"]
for row in adamw8.report.group_table()[:5]:
    print(row["label"], row["state_policy"])

comp_state = bundles["AdamW, Companded"].init(plan.trainable)
health = axft.codec_state_health(comp_state)
print("nonfinite scales:", int(health["nonfinite_scale_count"]))
```

Eligibility has two levels. A group keeps unquantized FP32 moments when it matches `QUANT_PARAM_TERMS` (`"quant.scale"`,
`"quant.zero_point"`) or when any of `keep_fp32_tags` appears in its label, its role, or its tags, which is why
`embed_decay` stays FP32. Inside an eligible group, each codec decides eligibility per leaf (`min_size` and shape
divisibility); when a codec's `fallback_dtype` is `None` (the default), non-encoded leaves inherit
`precision.moment_dtype`. `StateLeafSummary` reports `codec_id`, `group_axis`, and `fallback_reason` for every leaf.

| `StateQuantizationConfig` field | Default                                                                  | Meaning                                                                                                  |
| ------------------------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| `enabled`                       | `False`                                                                  | Enable codec moment compression; `adamw8_from_plan` requires `enabled=True` with `Blockwise8Codec`       |
| `codec`                         | `"companded"`                                                            | `"companded"`, `"split"`, `"blockwise"`, or any `ax.StateCodec` (`PairedStateCodec`, `LignaxQSpecCodec`) |
| `keep_fp32_tags`                | `("bias", "norm", "embed", "embedding", "prompt", "ia3", "scale_shift")` | Groups whose label, role or tags contain one of these keep FP32 moments                                  |

BF16 moments are the simpler non-codec option: `moment_dtype=jnp.bfloat16` on `adamw_from_plan`, or
`PrecisionConfig(moment_dtype=jnp.bfloat16)` in a recipe, stores AdamW's two moments in BF16 and halves them
([precision policies](precision.md)). Host offloading (`offload_optimizer_state` / `restore_offloaded_optimizer_state`)
treats each `EncodedStateLeaf` atomically against its total `nbytes` and restores each child buffer onto its own
reference sharding.

## Check that updates survive low precision

Memory saved by BF16 or FP16 parameters is wasted when updates round away. `axft.low_precision_update_metrics` reports,
for one update, how much of it a round-to-nearest store would discard:

```python docs-test:requires=meristax,equinox
grads = eqx.filter_grad(
    lambda trainable: loss_fn(plan.combine(trainable), images, labels)
)(plan.trainable)
updates, _ = optim.update(grads, opt_state, plan.trainable)

metrics = axft.low_precision_update_metrics(
    plan.trainable, updates, storage_dtype=jnp.bfloat16
)
print(sorted(metrics))
assert (
    float(
        axft.low_precision_update_metrics(plan.trainable, updates)[
            "below_half_spacing_fraction"
        ]
    )
    == 0.0
)
assert 0.0 < float(metrics["below_half_spacing_fraction"]) < 0.1
```

```text
['below_half_spacing_fraction', 'param_rms', 'update_rms', 'update_to_param_ratio']
```

`below_half_spacing_fraction` is the fraction of nonzero update elements smaller than half the spacing between
representable `storage_dtype` values at their parameter. `storage_dtype=None` uses each leaf's own dtype. All four
values are FP32 scalars and the function is JIT-compatible, so you can log it from inside a step; inside `shard_map` it
covers the local shard only. With master parameters, pass the masters and the visible dtype to see how much of each
update only the masters retain. A high fraction calls for masters or stochastic rounding
([precision policies](precision.md)).

For the cost of a sharpness-aware step, `axft.sam_cost_report(plan, config)` reports two forward-backward evaluations
and the bytes of the perturbation ([SAM and ASAM](sam.md)).

## Move state to host memory

While nothing updates the optimizer, such as during a long evaluation, you can move its state off the accelerator. The
move is explicit: no training step offloads or restores anything.

```python docs-test:requires=meristax,equinox
policy = axft.StateOffloadPolicy(enabled=True, min_bytes=1024)
print(axft.state_offload_manifest(policy, opt_state))

opt_state = axft.offload_optimizer_state(
    opt_state, policy=policy
)  # eligible leaves are now NumPy arrays
# ... evaluate, or run anything else that needs the device memory ...
opt_state = axft.restore_offloaded_optimizer_state(opt_state, policy=policy)

step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
trainable, opt_state, loss = step(plan.trainable, opt_state, images, labels)
```

```text
{'schema_version': 1, 'enabled': True, 'target': 'host', 'min_bytes': 1024, 'preserve_sharding': True, 'eligible_leaves': 18, 'eligible_bytes': 245760}
```

| Function                                                               | What it does                                                                                                                                                                                                                                          |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `offload_optimizer_state(state, policy=...)`                           | With an enabled `"host"` policy, fetches every array leaf of at least `min_bytes` with one `jax.device_get` and returns the same tree with NumPy leaves. With `policy=None` it offloads every array leaf; a disabled policy returns `state` unchanged |
| `restore_offloaded_optimizer_state(state, reference=None, policy=...)` | Puts the eligible leaves back with `jax.device_put`. With `reference=`, a tree of the same structure, each leaf goes to its reference leaf's sharding when `preserve_sharding` is true. `policy=None` restores every array leaf                       |
| `state_offload_manifest(policy, state=None)`                           | Returns the policy as a dictionary, plus `eligible_leaves` and `eligible_bytes` when you pass a state                                                                                                                                                 |
| `with_state_offload(bundle, policy=None)`                              | Returns a copy of the bundle with `offload_policy` set (default `StateOffloadPolicy(enabled=True)`). It records the policy in `bundle.manifest()["state_offload"]` and moves nothing                                                                  |

| `StateOffloadPolicy` field | Default  | Meaning                                                                                                                           |
| -------------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `enabled`                  | `False`  | A disabled policy makes both functions return the state unchanged. Both functions default to an enabled policy when you pass none |
| `target`                   | `"host"` | For `offload_optimizer_state`: `"host"` fetches to NumPy, `"device"` calls `jax.device_put`                                       |
| `min_bytes`                | `0`      | Leaves smaller than this stay where they are                                                                                      |
| `preserve_sharding`        | `True`   | On restore, use the reference leaf's sharding; otherwise the default device                                                       |

Offloading copies; the device buffers are released only when nothing references the original state any more, which is
why the example rebinds `opt_state`. On a mesh, pass a `reference` to the restore so that each leaf returns to its
sharding rather than to the default device.

## Pitfalls

- **A bare `StateOffloadPolicy()` is disabled.** `offload_optimizer_state(state)` and
  `restore_offloaded_optimizer_state(state)` move every array leaf, but a policy you build yourself needs
  `enabled=True`, or both calls return the state unchanged.
- **`with_state_offload` is a record, not a switch.** It adds the policy to the bundle's manifest; you still call the
  two functions yourself.
- **The report's integer is one number.** For plain single-step unquantized AdamW it counts the moments only; for
  codec-enabled and other traced bundles it counts the full wrapped state tree. Use `estimate_optimizer_state_memory`
  for the breakdown by category, group and placement, and the measured summary for what is allocated.
- **None of these reports sees activations.** Peak memory during an update also includes compiler temporaries, which the
  benchmark linked above reports.

## Reference

Fields of the two results. Both also have `to_dict()` for logs.

| Field                                                           | Estimate | Summary | Content                                                                     |
| --------------------------------------------------------------- | -------- | ------- | --------------------------------------------------------------------------- |
| `schema_version`, `optimizer`                                   | yes      | yes     | Schema of the record and the optimizer family name                          |
| `total_bytes`                                                   | yes      | yes     | Logical bytes of all counted state                                          |
| `estimated_state_bytes`                                         | no       | yes     | The report's integer, for comparison                                        |
| `moment_bytes`, `preconditioner_aux_bytes`                      | yes      | no      | Moment bytes; bytes of preconditioner bookkeeping such as Lipschitz scalars |
| `preconditioner_bytes`, `preconditioner_factors`                | yes      | yes     | Factor bytes, and one `StateLeafSummary` per factor                         |
| `by_category`, `by_group`, `by_placement`                       | yes      | yes     | Bytes per category, per plan group, per placement                           |
| `replicated_bytes`, `globally_sharded_bytes`, `unsharded_bytes` | yes      | yes     | The three placement totals                                                  |
| `leaves`                                                        | yes      | yes     | One `StateLeafSummary` per state leaf                                       |
| `warnings`                                                      | yes      | no      | What the estimate excludes or prices differently                            |
| `bytes_by_addressable_device`                                   | no       | yes     | JAX buffer bytes per local device, replicas included                        |

A `StateLeafSummary` has `path`, `category`, `shape`, `dtype`, `bytes`, `group` (`None` when unknown), `storage`
(`"array"`, `"encoded"`, `"matrix_factor"`, `"diagonal_factor"` or `"scalar_lipschitz"`), `placement` (including
`"mixed_placement"` when multi-buffer encoded leaves shard values and replicate reduced scales), `codec_id`,
`group_axis`, and `fallback_reason`. Categories are `first_moment`, `second_moment`, `preconditioner`,
`preconditioner_aux`, `accumulation`, `counter`, `rng`, `finite_guard`, `master_params` and `other`.

## Related pages

- [Choosing an optimizer](optimizers.md): the builders and `method=` configs compared here.
- [Precision policies](precision.md): BF16 parameters, masters and moment dtypes.
- [Adapter fine-tuning](adapters.md): LoRA-FA and LoRA-Pro, whose state differs most from AdamW's.
- [Distributed training](../distributed.md): shardings and placements.
- Scripts: [`meristax_adamw8.py`](../../examples/finetuning/meristax_adamw8.py) and
  [`state_memory_report.py`](../../examples/finetuning/state_memory_report.py).
