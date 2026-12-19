# Auxinax optimizers and training for JAX

Auxinax is an optimization library for JAX. It provides recent research optimizers (Muon, SOAP, PSGD Kron, PRISM,
Aurora, Dion, Schedule-Free and more) as drop-in [Optax](https://github.com/google-deepmind/optax) transformations, and
a training compiler that turns a description of *what* to train into a grouped optimizer, a training step and resumable
checkpoints.

It is designed to work in tandem with [Meristax](https://github.com/RhizomeResearch/meristax), a library of JAX/Equinox
models with pretrained weights. Meristax decides what trains: heads, blocks, LoRA and other adapters, layer-wise
learning-rate decay. Auxinax decides how. Neither imports the other, so the optimizers also work on any PyTree and the
training tools on any Equinox model.

The name comes from auxin, the plant hormone that sets up concentration gradients across tissues and so decides where,
and in which direction, a plant grows. Auxinax shapes gradients to decide how parameters move.

## Highlights

- **Standard and research optimizers behind one interface.** AdamW, Adafactor and 8-bit AdamW next to Muon and its
  variants, PRISM, Aurora, Pion, PSGD Kron, SOAP, Shampoo and the Dion family. All are Optax transformations
  ([choosing an optimizer](docs/concepts/optimizer-routing.md)).
- **Switch method with one argument.** Start from a standard AdamW recipe, then pass `method=axt.MuonConfig()` or
  `axt.SOAPConfig()` to compare a research optimizer under the same schedule, clipping and per-layer rates
  ([switching optimizers](docs/how-to/optimizers.md)).
- **Plan-aware training with Meristax.** Linear probes, full fine-tuning with layer-wise decay, LoRA, LoRA+, LoRA-FA,
  LoRA-Pro, AdaLoRA, SAM, EMA and SWA, compiled from a plan into one jittable step
  ([training plans](docs/concepts/training.md)). For large frozen backbones,
  [pass frozen arrays through JIT](docs/how-to/training-steps.md#the-composite-step).
- **See the run before it starts.** Every compiled optimizer reports each group's effective learning rate, weight decay
  and estimated state size, and exports a manifest for your experiment log.
- **Low precision that keeps training.** BF16 and FP16 parameters with float32 masters, 24-bit `bf16+int8` split masters
  (`bf16_split_master_precision`), or stochastic rounding, loss scaling, immutable `StateCodec` moment compression
  (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, lazy `LignaxQSpecCodec`), and float32 math for the numerically
  sensitive parts of every optimizer ([low precision](docs/concepts/low-precision.md),
  [precision policies](docs/how-to/precision.md)).
- **Built for scale.** Sharding-preserving optimizer state, partition-aware norms and clipping, 8-bit and low-rank
  optimizer state, host offload ([multi-device training](docs/how-to/distributed.md), [memory](docs/how-to/memory.md)).
- **Checkpoints that refuse the wrong model.** Optimizer state is saved with a plan fingerprint and restored strictly,
  including a non-executable array format ([state and checkpoints](docs/how-to/state-and-checkpoints.md)).

These are research optimizers. Each method's reference implementation, tested equations and known deviations are
recorded in [research profiles](docs/research/profiles.md); validate them on your workload before relying on them.

## Installation

For a checkout, use `uv pip install .` in your environment. For a published 3.x release, use the following constraint.

```bash
pip install "auxinax>=3,<4"
```

Auxinax requires Python 3.12+, JAX 0.11.2+ and Optax `>=0.2.8,<0.3.0`. Helpers that read layer types from an Equinox
model need the optional extra: `pip install "auxinax[equinox]>=3,<4"`.

For the model example, add Meristax 3.x. See [installation](docs/getting-started.md#installation) for the source and
package options.

## Quickstart

### Train a Meristax model from scratch

For a short run with validation, see the [regression example](examples/training/meristax_from_scratch.py). The image
classifier below uses the same plan and optimizer interface. The model here is a tiny randomly initialized ViT so the
example runs offline on CPU. Keep the same plan and optimizer workflow for a pretrained backbone.

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.training as axt
import meristax.training as mxt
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


# Meristax: what trains. Here, everything, with layer-wise learning-rate decay.
plan = mxt.prepare_training(
    model,
    trainable=mxt.TrainableSpec(mode="full"),
    labels=mxt.LLRDConfig(decay=0.75),
)

# Auxinax: how it trains. AdamW, warmup then cosine decay, gradient clipping, one group per plan label.
recipe = axt.OptimizerRecipe(
    optimizer=axt.OptimizerConfig(base_lr=3e-3),
    schedule=axt.ScheduleConfig(total_steps=20),
)
optim = axt.compile_optimizer(plan, recipe=recipe)
print(optim.report)  # every group's effective learning rate and weight decay


def train(optim):
    step = eqx.filter_jit(axt.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    for _ in range(20):
        trainable, opt_state, loss = step(trainable, opt_state, images, labels)
    return plan.combine(optim.eval_params(trainable, opt_state)), float(loss)


trained, loss = train(optim)
assert bool(jnp.isfinite(loss))
```

### Switch to a research optimizer

Pass the same plan and recipe to another method. Inspect each bundle's estimated state size before training.

```python docs-test:requires=meristax,equinox
for method in (axt.MuonConfig(), axt.SOAPConfig(), axt.KronConfig()):
    candidate = axt.compile_optimizer(plan, recipe=recipe, method=method)
    print(type(method).__name__, candidate.report.estimated_state_bytes)
```

Call `train(candidate)` to run a selected configuration. The [controlled comparison](docs/research/index.md) measures
held-out error and logical storage with a shared input fixture. Tune each method on your own workload.

Adapters work the same way: wrap the model with `mxt.apply_lora`, compile with `axt.lora_adamw(...)`, then add
`lora_plus=axt.LoRAPlusConfig()` for LoRA+ or a LoRA-Pro `method=`. The [tutorial](docs/tutorials/lora.md) runs that end
to end, with checkpoints.

### Use an optimizer on any PyTree

Every optimizer is an Optax transformation, so it also drops into an existing training loop:

```python
import jax
import jax.numpy as jnp

import auxinax as ax

params = {"w": jnp.ones((8, 4)), "b": jnp.zeros((8,))}
grads = jax.tree.map(jnp.ones_like, params)

optimizer = ax.adamw(learning_rate=1e-3, weight_decay=0.01)

opt_state = optimizer.init(params)
updates, opt_state = optimizer.update(grads, opt_state, params)
params = ax.apply_updates(params, updates, stochastic=False)
```

[Getting started](docs/getting-started.md) walks through all three, including training an Equinox model without a plan.

## What's inside

### Optimizers

| Family                  | Optimizers                                                                      | On a plan (`method=`)                                                      | Guide                                              |
| ----------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | -------------------------------------------------- |
| Adam                    | `adamw`, `adamw8` (8-bit moments), `adafactor`; Magma masking; cautious updates | default, `AdafactorConfig`                                                 | [Adam family](docs/reference/adam.md)              |
| Orthogonalized momentum | `muon`, `normuon`, `contramuon`, `contranormuon`, `trasmuon`, `rmnp`            | `MuonConfig`, `NorMuonConfig`                                              | [Muon family](docs/reference/muon.md)              |
| Spectral and geometric  | `prism`, `aurora`, `riemannian_aurora`, `pion`                                  | `PrismConfig`, `AuroraConfig`                                              | [Spectral optimizers](docs/reference/spectral.md)  |
| Preconditioned          | `kron` (PSGD), `soap`, `shampoo`                                                | `KronConfig`, `SOAPConfig`, `ShampooConfig`                                | [Preconditioned](docs/reference/preconditioned.md) |
| Low-rank and projected  | `dion`, `dion2`, `dion3`, GaLore, APOLLO                                        | `DionConfig`, `Dion2Config`, `Dion3Config`, `GaLoreConfig`, `APOLLOConfig` | [Low-rank optimizers](docs/reference/low-rank.md)  |
| Wrappers                | Hyperball fixed-radius updates and Track 3 recipes, SODA, SAM                   | SAM and ASAM steps                                                         | [Wrappers](docs/how-to/wrappers.md)                |
| Schedules               | Warmup-stable-decay, power decay, cosine annealing, Schedule-Free wrappers      | `ScheduleFreeConfig`, `ScheduleConfig`                                     | [Schedules](docs/how-to/schedules.md)              |
| Convolutions            | Fourier and flattened kernel layouts for matrix optimizers (Muon-C)             | `convolution_spec="fourier"`                                               | [Convolution kernels](docs/how-to/convolutions.md) |

In the short CIFAR-10 runs recorded in this repository (600 updates, three seeds, learning rate selected per method),
Muon with Fourier kernel handling reached 72.2% held-out top-1 on a small residual network trained from scratch, against
46.6% for AdamW. The [benchmark notes](benchmarks/training/README.md#cifar-10-convolution-comparisons) give the setup,
the other methods and tasks, and the limits of that comparison.

### Training

| You want to                                            | Use                                                                          | Guide                                                                 |
| ------------------------------------------------------ | ---------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Compile a plan into an optimizer                       | `axt.compile_optimizer`, recipes such as `axt.lora_adamw`                    | [Choosing and switching optimizers](docs/how-to/optimizers.md)        |
| Set per-group rates, schedules, clipping, accumulation | `axt.GroupRule`, `axt.ScheduleConfig`, `axt.GradientPolicy`                  | [Groups, schedules and gradient policy](docs/how-to/configuration.md) |
| Train adapters                                         | LoRA+, LoRA-FA, LoRA-Pro, AdaLoRA rank allocation                            | [Adapter fine-tuning](docs/how-to/adapters.md)                        |
| Get a jittable training step                           | `axt.make_plan_update_step`, `axt.make_train_step`                           | [Training steps](docs/how-to/training-steps.md)                       |
| Improve generalization                                 | `axt.make_sam_step`, `axt.EMAConfig`, `axt.SWAConfig`                        | [SAM](docs/how-to/sam.md), [averaging](docs/how-to/averaging.md)      |
| Train in BF16 or FP16                                  | `axt.bf16_split_master_precision()`, `axt.bf16_mixed_precision()`            | [Precision policies](docs/how-to/precision.md)                        |
| Save, resume, change stage (LP-FT)                     | `axt.make_state_checkpoint`, `axt.reconfigure_optimizer`                     | [State and checkpoints](docs/how-to/state-and-checkpoints.md)         |
| Measure and reduce optimizer memory                    | `axt.StateQuantizationConfig`, `ax.CompandedCodec`, `axt.codec_state_health` | [Memory and diagnostics](docs/how-to/memory.md)                       |

## Documentation

Start with the [guides](docs/index.md), [API map](docs/reference/api/index.md) or
[standalone scripts](examples/README.md). Every public Python example runs in the CPU test suite. Check
[checkpoint compatibility](docs/reference/compatibility.md) before resuming an existing run.

The package ships a small agent skill. With the wheel installed in your project's `.venv`, run
`uvx library-skills scan --json` to inspect the available skills and `uvx library-skills --skill auxinax` to select the
local version. Use `uvx library-skills --check` to detect drift.

## Contributing

Run the CI checks from the Auxinax checkout. If the development dependencies are ahead of PyPI, build the local wheels
using the [release checklist](docs/dev/release-checklist.md#candidate-wheels).

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
uv run pytest
```

[`AGENTS.md`](AGENTS.md) describes the repository conventions, and the
[release checklist](docs/dev/release-checklist.md) lists the full release gates.

## Citing

If you use Auxinax in your research, please cite the papers behind the algorithms you use.
[References](docs/research/references.md) lists them with BibTeX entries.

## License

Auxinax is released under the [MIT License](LICENSE).
