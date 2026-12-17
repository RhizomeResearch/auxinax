# Multi-device training

Auxinax optimizers are pure functions over PyTrees, so a single-device training step scales out with the usual JAX
tools. Two things need care when you do: which reductions (gradient norms, clipping, finite checks) must cross devices,
and where optimizer state is placed. Read this page when you move a working loop to several devices; every example also
runs on one.

## The two layouts

Inside a mapped program (`jax.pmap`, `jax.shard_map`), what the optimizer needs depends on what each device holds when
`update` runs.

| Layout                                                       | Each device holds                       | Global norms                                 | Axis arguments                         |
| ------------------------------------------------------------ | --------------------------------------- | -------------------------------------------- | -------------------------------------- |
| Data parallelism: the batch is split, gradients are averaged | All parameters and the full gradient    | Already global on every device               | None                                   |
| Partitioned parameters: a leaf is split across a named axis  | A slice of the parameters and gradients | Squared norms must be summed across the axis | `axis_name`, or `partition_axis_names` |

Clipping, the Hyperball and SAM norms and the nonfinite guard all depend on this choice. A third setup needs no
decision: under plain `jax.jit` on arrays placed with `NamedSharding`, code sees whole arrays and the compiler inserts
the communication. There, an axis name that no `pmap`, `shard_map` or `vmap` binds raises
`NameError: unbound axis name`.

## Data parallelism

Average the gradients across devices, then update as on one device. Leave every axis argument unset:

```python
import functools

import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

w_key, x_key = jr.split(jr.key(0))
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T
params = {"w": jnp.zeros((8, 4)), "b": jnp.zeros((8,))}
n_devices = jax.local_device_count()
optimizer = ax.adamw(learning_rate=1e-2)  # no axis_name: gradients are averaged


def loss_fn(params, inputs, targets):
    return jnp.mean((inputs @ params["w"].T + params["b"] - targets) ** 2)


@functools.partial(jax.pmap, axis_name="data")
def data_parallel_step(params, opt_state, inputs, targets):
    loss, grads = jax.value_and_grad(loss_fn)(params, inputs, targets)
    grads = jax.lax.pmean(grads, "data")
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return (
        ax.apply_updates(params, updates, stochastic=False),
        opt_state,
        jax.lax.pmean(loss, "data"),
    )


def replicate(tree):
    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (n_devices, *leaf.shape)), tree
    )


def split_batch(batch):
    return batch.reshape(n_devices, -1, *batch.shape[1:])


dp_params, dp_state = replicate(params), replicate(optimizer.init(params))
losses = []
for _ in range(20):
    dp_params, dp_state, loss = data_parallel_step(
        dp_params, dp_state, split_batch(inputs), split_batch(targets)
    )
    losses.append(float(loss[0]))
print(f"{n_devices} device(s): {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < losses[0]
```

## Partitioned parameters

When each participant of a mapped program holds a slice of a leaf, pass the partitioning axis so that norms are summed
over it. Passing a data axis over replicated gradients is the opposite mistake: the same squared norm is summed once per
device, the norm comes out too large by the square root of the device count, and clipping is too strong by that factor.
A named `jax.vmap` binds an axis the same way `pmap` does, which shows both cases on one device:

```python
grads = {"w": jnp.arange(1.0, 9.0)}
replicas = {
    "w": jnp.broadcast_to(grads["w"], (4, 8))
}  # four participants, the same gradient on each
shards = {
    "w": grads["w"].reshape(4, 2)
}  # four participants, a quarter of the gradient on each


def norms(tree, mapped_axis, **axes):
    return jax.vmap(
        lambda local: ax.global_l2_norm(local, **axes), axis_name=mapped_axis
    )(tree)


exact = float(ax.global_l2_norm(grads))
print(f"exact norm                      {exact:.2f}")
print(f"replicated, no axis             {float(norms(replicas, 'data')[0]):.2f}")
print(
    f"replicated, axis_name='data'    {float(norms(replicas, 'data', axis_name='data')[0]):.2f}"
)
print(
    f"partitioned, no axis            {[round(float(n), 2) for n in norms(shards, 'model')]}"
)
print(
    f"partitioned, axis_name='model'  {float(norms(shards, 'model', axis_name='model')[0]):.2f}"
)
assert jnp.allclose(norms(replicas, "data", axis_name="data"), 2 * exact)
assert jnp.allclose(norms(shards, "model", axis_name="model"), exact)
```

```text
exact norm                      14.28
replicated, no axis             14.28
replicated, axis_name='data'    28.57
partitioned, no axis            [2.24, 5.0, 7.81, 10.63]
partitioned, axis_name='model'  14.28
```

On a mesh with both kinds of axes, name them separately. The functions that take all three arguments resolve them in
this order:

1. `partition_axis_names`, when given, are the axes reduced over. They must be disjoint from `replicated_axis_names`.
1. Otherwise `axis_name` is used, minus any `replicated_axis_names`.
1. With nothing left, the norm is local.

```python
both = dict(axis_name=("data", "model"), replicated_axis_names="data")
on_mesh = jax.vmap(
    jax.vmap(lambda local: ax.global_l2_norm(local, **both), axis_name="model"),
    axis_name="data",
)({"w": jnp.broadcast_to(shards["w"], (3, 4, 2))})
assert jnp.allclose(on_mesh, exact)
```

## Axis arguments of the core optimizers

| Argument                                                     | Accepted by                                                             | Reduced across the axis                                                                                      |
| ------------------------------------------------------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `axis_name`                                                  | `ax.adamw`, `ax.adamw8` (`quantize=False`), `ax.muon`                   | Magma statistics and mask, with `use_magma=True` only.                                                       |
| `axis_name`                                                  | `ax.prism`, `ax.aurora`, `ax.riemannian_aurora`                         | The gradient norm of `raw_global_grad_clip`, and Magma.                                                      |
| `axis_name`                                                  | `ax.kron`                                                               | Clipping norms, whitening statistics and the key used to decide and perform each refit.                      |
| `axis_name`                                                  | Hyperball variants, `ax.scale_by_hyperball`, `ax.apply_hyperball`       | Norms and cautious-mask counts within each logical matrix.                                                   |
| `axis_name`, `partition_axis_names`, `replicated_axis_names` | `ax.global_l2_norm`, `ax.sam_perturbation`                              | The squared norm, as resolved above.                                                                         |
| `partition_axis_names`                                       | `ax.cautious_preconditioner`, `ax.adamw` / `ax.adamw8` (`caution=True`) | The count of entries kept by the sign mask, so the rescaling uses the whole tensor.                          |
| `replica_axis_name`                                          | `ax.dion`, `ax.dion2`, `ax.dion3`                                       | Averages gradients across replicas. Dion averages its thin factors when smaller. Supply unreduced gradients. |
| `selection_shards`                                           | `ax.dion2`, `ax.dion3`                                                  | Nothing: gives each contiguous partition of the selection axis its own top-k quota. `1` is a global top-k.   |
| `polyak_axis_name`                                           | `ax.schedule_free` and the `ax.schedule_free_*` optimizers              | Polyak statistics of partitioned parameters: gradient L1 norm and correction summed, loss averaged.          |

For Kron, prefer global arrays under `jax.jit`. Eager initialization places each dense factor's rows along the
corresponding parameter axis. A leading scanned axis carries independent factors and Lipschitz estimates. On an
automatic mesh, the compiler can partition the columns of a factor instead. Moving that factor to a new plan's initial
layout preserves its values exactly, but the next reduction can round differently. For reproducible comparisons, use
explicit mesh axes or set output shardings and check the returned factor layouts on both runs.

When comparing one device with a sharded run, start with the default FP32 factors. Hold the parameters fixed, replay the
same gradients and refit keys, and compare the update directions before applying the learning rate. With BF16 factors, a
small change in a reduction can cross a stochastic rounding threshold even with identical keys. On six successive refits
of a 1,024 × 1,024 BF16 weight, the largest relative L2 difference between one B200 and a 2 × 2 mesh was 1.26e−6 with
FP32 factors and 3.59e−4 with BF16 factors. These maxima cover all three Kron modes and both automatic and explicit
meshes on JAX 0.11.2 and 0.12.1. Use them as an example of the sensitivity to storage precision. Set tolerances for your
own workload.

On a manually mapped `axis_name`, keep optimizer clocks and refit schedules synchronized. All participants use the first
replica's key for the refit, including its random decision. The fit averages corresponding local Gram matrices. This
requires matching factor shapes and coordinates across participants. Use global arrays to compute the full Gram matrix
of a split layer.

On a global multi-device mesh Dion3 uses partitionable XLA contractions for Gram Newton–Schulz. A manual `shard_map`
over independent whole matrices can dispatch the triangular GEMM on each GPU.
[Dion3 kernel eligibility](optimizers/low_rank.md#dion3-orthogonalization)

For manual Hyperball sharding, pass only mesh axes splitting a logical matrix. An axis distributing independent layers
or experts owns distinct radii. For grouped kernels sharded along the packed channel axis, pass global arrays under
`jax.jit` so the layout sees the full group count and JAX infers the reductions.

`ax.soda_adam`, `ax.soda_prism`, `ax.soda_kron` and the `ax.schedule_free_*` optimizers forward `axis_name` to their
base optimizer. The other core optimizers (`ax.normuon`, `ax.contramuon`, `ax.contranormuon`, `ax.trasmuon`, `ax.rmnp`,
`ax.pion`, `ax.soap`, `ax.shampoo`, `ax.adafactor`) take no axis argument: use them on global arrays or on replicated
gradients.

## Plan-level controls

A compiled fine-tuning optimizer clips and guards the whole trainable tree, so its axes are set once, on
`axft.GradientPolicy(axis_name=..., partition_axis_names=..., replicated_axis_names=...)`. The fields resolve as above
for global-norm clipping, the finite-update guard and
[stochastic parameter rounding](finetuning/precision.md#distributed-training). A nonfinite value on one shard rejects
the update across its partition axes. Each parameter shard draws independent rounding noise. Replicas share the draw.
Declare replica axes even if you have already averaged their gradients. Group optimizers that take an `axis_name` also
receive that argument. `axft.SAMConfig` and `axft.ASAMConfig` carry the same three fields for the perturbation norm
([SAM](finetuning/sam.md)).

`axft.ShardingPolicy` describes the mesh to the compiler. It is a declaration: it does not create a mesh, move arrays or
change where `optim.init` puts state, which always follows the parameters you pass (next section).

| Field                        | Default          | Meaning                                                                                                 |
| ---------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------- |
| `mesh_axes`                  | `()`             | Names of the mesh axes. While empty, no clipping axes are derived and the estimate reports `unsharded`. |
| `data_axes`                  | `("data",)`      | Axes that replicate parameters.                                                                         |
| `parameter_axes`             | `()`             | Axes that partition parameters.                                                                         |
| `state_placement`            | `"follow_param"` | `"follow_param"`, `"replicate_small_follow_large"` or `"explicit"`. Read by the memory estimate only.   |
| `small_state_threshold`      | `4096`           | Bytes up to which `"replicate_small_follow_large"` counts a state leaf as replicated in the estimate.   |
| `allow_host_materialization` | `False`          | Recorded in the GaLore method metadata.                                                                 |

What the policy does:

- **Derives the clipping axes.** With `mesh_axes` set and a gradient policy that has an `axis_name` but neither explicit
  field, the compiler fills `partition_axis_names` from `parameter_axes` and `replicated_axis_names` from `data_axes`.
- **Labels the memory estimate.** `axft.estimate_optimizer_state_memory(plan, optim).by_placement` reports bytes as
  `unsharded`, `replicated` or `globally_sharded` ([memory](finetuning/memory.md)).
- **Flags GaLore refreshes.** With `parameter_axes` set, every projected matrix counts as partitioned, as a matrix that
  is already placed on several devices does without a policy. Compiling then raises unless
  `GaLoreConfig.allow_gathered_svd` (default `True`) permits the all-gather its SVD may need.
- **Guards restores.** The policy is part of the bundle manifest. A strict restore (the default) into a bundle compiled
  with a different policy raises `OptimizerStateRestoreError`.

```python docs-test:requires=meristax,equinox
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
plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
optim = axft.adamw_from_plan(
    plan,
    total_steps=10,
    gradient_policy=axft.GradientPolicy(axis_name=("data", "model")),
    sharding=axft.ShardingPolicy(
        mesh_axes=("data", "model"), parameter_axes=("model",)
    ),
)
policy = optim.gradient_policy
print(
    policy.partition_axis_names,
    policy.replicated_axis_names,
    policy.resolve_partition_axes(),
)
print(sorted(axft.estimate_optimizer_state_memory(plan, optim).by_placement))
assert policy.resolve_partition_axes() == "model"
```

A data-parallel step over a plan is the `pmap` step above with `plan.combine(trainable)` in the loss and a bundle
compiled without axis arguments.

## State placement and resume

Optimizer state follows parameter sharding: `init` creates each moment with the sharding of its parameter, and `update`
keeps it. Place the parameters, and the state needs no further instruction. The mesh below spans every local device, so
it also runs on a host with one:

```python
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

devices = np.asarray(jax.devices())
mesh = Mesh(devices, ("model",))
row_sharded = NamedSharding(mesh, P("model", None))
weights = {"w": jax.device_put(jnp.zeros((2 * mesh.size, 4)), row_sharded)}
features, labels = (
    jr.normal(jr.key(1), (16, 4)),
    jr.normal(jr.key(2), (16, 2 * mesh.size)),
)
opt_state = optimizer.init(weights)


def moment_specs(state):
    return [
        leaf.sharding.spec
        for leaf in jax.tree.leaves(state)
        if leaf.shape == weights["w"].shape
    ]


@jax.jit
def sharded_step(weights, opt_state):
    grads = jax.grad(lambda w: jnp.mean((features @ w["w"].T - labels) ** 2))(weights)
    updates, opt_state = optimizer.update(grads, opt_state, weights)
    return ax.apply_updates(weights, updates, stochastic=False), opt_state


assert moment_specs(opt_state) == [P("model", None)] * 2  # right after init
weights, opt_state = sharded_step(weights, opt_state)
assert (
    weights["w"].sharding.spec == P("model", None)
    and moment_specs(opt_state) == [P("model", None)] * 2
)
```

State that is smaller than its parameter is placed by the axes it indexes: Adafactor and SOAP partition each statistic
along the parameter axis it belongs to, Shampoo partitions its batch of equal-sized blocks when the batch divides the
mesh, and projected moments (GaLore, APOLLO) follow the axis that is not contracted. Eager `init` applies these rules.
For fully replicated optimizer state on an automatic mesh, pass the desired output placement explicitly, for example
`jax.jit(tx.init, out_shardings=NamedSharding(mesh, PartitionSpec()))(params)`. An initializer that only uses parameter
shapes can otherwise allocate its outputs on a single GPU until the first update. Use per-leaf output shardings when
state is partitioned.

To compile initialization, call `jax.jit(tx.init)` inside `jax.set_mesh(mesh)` on a mesh with explicit axes. Entering
the mesh does not assign partitions to arrays created earlier. A new head can start without a partition while the
backbone retains its layout. Use `jax.device_put` for each parameter you want to partition. Check the state layout
immediately because the first update can repartition an accidentally replicated buffer and hide the mistake.

```python
grid = devices.reshape(2, -1) if devices.size % 2 == 0 else devices.reshape(1, -1)
explicit_mesh = Mesh(
    grid, ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit)
)
factored = ax.adafactor(min_dim_size_to_factor=2)
with jax.set_mesh(explicit_mesh):
    matrix = jax.device_put(
        jnp.ones((8, 4)), NamedSharding(explicit_mesh, P("data", "model"))
    )
    factored_state = jax.jit(factored.init)(matrix)
layouts = {
    leaf.shape: leaf.sharding.spec
    for leaf in jax.tree.leaves(factored_state)
    if leaf.ndim == 1
}
print(layouts[(8,)], layouts[(4,)])
assert layouts[(8,)] == P("data") and layouts[(4,)] == P("model")
```

On eight H100 GPUs, placing an Adafactor statistic this way at initialization kept it at 32 KiB per GPU instead of 256
KiB before the first update ([benchmarks](../benchmarks/finetuning/README.md)).

To resume a sharded run, use the array checkpoints of `auxinax.finetune`: each restored array takes the placement of its
template leaf, so a checkpoint can be loaded onto another mesh, partition or a single device. Eager `init` leaves scalar
counters uncommitted on one device so that `jax.jit` can move them next to sharded weights, and the loader keeps that
property. After changing a mesh or a restore path, run the next compiled update before trusting the state.
[State and checkpoints](finetuning/state_and_checkpoints.md) has the procedure.

## Qualify a setup on CPU

JAX can split a CPU host into several devices, which is enough to check placement, collectives and restore logic before
taking accelerator time:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 python train.py
# Auxinax's own sharding and checkpoint suite, from a checkout:
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
    tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py
```

In your own script, compare a few steps of loss with a single-device run, print `leaf.sharding` for parameters and state
after `init` and after the first compiled update, then save, restore and take one more step.

A CPU mesh checks parameter and state placement, float32 masters, finite updates and restore. It says nothing about
throughput, peak memory or convergence: accelerator performance and sharding behavior are workload-dependent and must be
verified on the target hardware. [`benchmarks/finetuning/README.md`](../benchmarks/finetuning/README.md) has the
commands and reference measurements on two L40S and eight H100 GPUs.

## Pitfalls

- **A data axis passed as `axis_name` over replicated gradients** clips too hard by the square root of the device count.
  Average the gradients and leave the axis unset, or declare it in `replicated_axis_names`.
- **No axis over partitioned parameters** clips each shard by its own norm.
- **Unsynchronized replicas.** Without `jax.lax.pmean` on the gradients, replicas drift apart, and each can take its own
  accept-or-reject decision in the nonfinite guard.
- **Axis names outside a mapped program** raise `NameError`. Global arrays under `jax.jit` need none.
- **`ShardingPolicy` does not place anything.** Put the parameters on the mesh with `jax.device_put`.
- **Comparing runs across meshes bit for bit.** Reduction order changes float32 sums. With BF16 parameters, compare the
  float32 masters: two close masters can round to different BF16 values.
- **GaLore on partitioned matrices** may gather a full gradient for its SVD. Set `allow_gathered_svd=False` to reject
  that configuration at compile time.

## Related pages

- [Fine-tuning configuration](finetuning/configuration.md#gradient-policy): every `GradientPolicy` field.
- [State and checkpoints](finetuning/state_and_checkpoints.md): array checkpoints and sharded resume.
- [Precision policies](finetuning/precision.md#distributed-training): rounding and masters on several devices.
- [Research profiles](finetuning/research_profiles.md): sharding notes for SOAP, Shampoo and GaLore.
- [Choosing an optimizer](optimizers/index.md) and [low-rank optimizers](optimizers/low_rank.md).
