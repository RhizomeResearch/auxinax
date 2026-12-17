# Auxinax: Research Optimizers and Fine-Tuning for JAX

Auxinax is an optimization library for JAX. It provides recent research optimizers (Muon, SOAP, PSGD Kron, PRISM,
Aurora, Dion, Schedule-Free and more) as drop-in [Optax](https://github.com/google-deepmind/optax) transformations, and
a fine-tuning compiler that turns a description of *what* to train into a grouped optimizer, a training step and
resumable checkpoints.

It is designed to work in tandem with [Meristax](https://github.com/RhizomeResearch/meristax), a library of JAX/Equinox
models with pretrained weights. Meristax decides what trains: heads, blocks, LoRA and other adapters, layer-wise
learning-rate decay. Auxinax decides how. Neither imports the other, so the optimizers also work on any PyTree and the
fine-tuning tools on any Equinox model.

The name comes from auxin, the plant hormone that sets up concentration gradients across tissues and so decides where,
and in which direction, a plant grows. Auxinax shapes gradients to decide how parameters move.

> Auxinax was published as `rollfast` until 1.7.1. See [migrating to 2.0](docs/migrating-to-2.0.md) to switch an
> existing project.

## Highlights

- **Standard and research optimizers behind one interface.** AdamW, Adafactor and 8-bit AdamW next to Muon and its
  variants, PRISM, Aurora, Pion, PSGD Kron, SOAP, Shampoo and the Dion family. All are Optax transformations
  ([choosing an optimizer](docs/optimizers/index.md)).
- **Switch method with one argument.** Start from a standard AdamW recipe, then pass `method=axft.MuonConfig()` or
  `axft.SOAPConfig()` to compare a research optimizer under the same schedule, clipping and per-layer rates
  ([switching optimizers](docs/finetuning/optimizers.md)).
- **Plan-aware fine-tuning with Meristax.** Linear probes, full fine-tuning with layer-wise decay, LoRA, LoRA+, LoRA-FA,
  LoRA-Pro, AdaLoRA, SAM, EMA and SWA, compiled from a plan into one jittable step
  ([fine-tuning](docs/finetuning/index.md)). For large frozen backbones,
  [pass frozen arrays through JIT](docs/finetuning/training_steps.md#the-composite-step).
- **See the run before it starts.** Every compiled optimizer reports each group's effective learning rate, weight decay
  and estimated state size, and exports a manifest for your experiment log.
- **Low precision that keeps training.** BF16 and FP16 parameters with float32 masters, 24-bit `bf16+int8` split masters
  (`bf16_split_master_precision`), or stochastic rounding, loss scaling, immutable `StateCodec` moment compression
  (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, lazy `LignaxQSpecCodec`), and float32 math for the numerically
  sensitive parts of every optimizer ([low precision](docs/low-precision.md),
  [precision policies](docs/finetuning/precision.md)).
- **Built for scale.** Sharding-preserving optimizer state, partition-aware norms and clipping, 8-bit and low-rank
  optimizer state, host offload ([multi-device training](docs/distributed.md), [memory](docs/finetuning/memory.md)).
- **Checkpoints that refuse the wrong model.** Optimizer state is saved with a plan fingerprint and restored strictly,
  including a non-executable array format ([state and checkpoints](docs/finetuning/state_and_checkpoints.md)).

These are research optimizers. Each method's reference implementation, tested equations and known deviations are
recorded in [research profiles](docs/finetuning/research_profiles.md); validate them on your workload before relying on
them.

## Installation

For Auxinax 3.0 before publication, use the [source installation](docs/getting-started.md#installation), including
matching sibling checkouts for joint training. After publication, install the matching major release.

```bash
pip install "auxinax>=3,<4"
```

Auxinax requires Python 3.12+, JAX 0.11.2+ and Optax `>=0.2.8,<0.3.0`. Helpers that read layer types from an Equinox
model need the optional extra: `pip install "auxinax[equinox]>=3,<4"`.

To fine-tune Meristax models, install Meristax 3.x next to Auxinax: `pip install "auxinax>=3,<4" "meristax>=3,<4"`.

## Quickstart

### Fine-tune a Meristax model

Build a plan with Meristax, compile it with Auxinax, and train. The model here is a tiny randomly initialized ViT so the
example runs offline in seconds; a pretrained backbone such as `mxvm.dinov2_vits14_reg(pretrained=True)` follows the
same steps.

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


# Meristax: what trains. Here, everything, with layer-wise learning-rate decay.
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)

# Auxinax: how it trains. AdamW, warmup then cosine decay, gradient clipping, one group per plan label.
recipe = axft.full_ft_adamw(total_steps=20, base_lr=3e-3)
optim = axft.compile_optimizer(plan, recipe=recipe)
print(optim.report)  # every group's effective learning rate and weight decay


def train(optim):
    step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))
    trainable, opt_state = plan.trainable, optim.init(plan.trainable)
    for _ in range(20):
        trainable, opt_state, loss = step(trainable, opt_state, images, labels)
    return plan.combine(optim.eval_params(trainable, opt_state)), float(loss)


finetuned, loss = train(optim)
```

### Switch to a research optimizer

The plan, the recipe and the loop stay as they are. `method=` changes the update rule:

```python docs-test:requires=meristax,equinox
muon = axft.compile_optimizer(
    plan, recipe=recipe, method=axft.MuonConfig()
)  # orthogonalized momentum
soap = axft.compile_optimizer(
    plan, recipe=recipe, method=axft.SOAPConfig()
)  # Adam in Shampoo's eigenbasis
kron = axft.compile_optimizer(
    plan, recipe=recipe, method=axft.KronConfig()
)  # PSGD Kronecker preconditioning

for name, candidate in {
    "AdamW": optim,
    "Muon": muon,
    "SOAP": soap,
    "PSGD Kron": kron,
}.items():
    _, loss = train(candidate)
    print(f"{name:10s} final loss {loss:.3f}")
```

Sixteen synthetic images make this a smoke test, not a comparison: tune the learning rate for each method on your own
task.

Adapters work the same way: wrap the model with `mxft.apply_lora`, compile with `axft.lora_adamw(...)`, then add
`lora_plus=axft.LoRAPlusConfig()` for LoRA+ or a LoRA-Pro `method=`. The [tutorial](docs/finetuning/tutorial.md) runs
that end to end, with checkpoints.

### Use an optimizer on any PyTree

Every optimizer is an Optax transformation, so it also drops into an existing training loop:

```python
import jax
import jax.numpy as jnp

import auxinax as ax

params = {"w": jnp.ones((8, 4)), "b": jnp.zeros((8,))}
grads = jax.tree.map(jnp.ones_like, params)

optimizer = ax.adamw(learning_rate=1e-3, weight_decay=0.01)
# optimizer = ax.muon(learning_rate=1e-3)   # matrices get Muon, vectors fall back to AdamW
# optimizer = ax.soap(learning_rate=1e-3)

opt_state = optimizer.init(params)
updates, opt_state = optimizer.update(grads, opt_state, params)
params = ax.apply_updates(params, updates, stochastic=False)
```

[Getting started](docs/getting-started.md) walks through all three, including training an Equinox model without a plan.

## What's inside

### Optimizers

| Family                  | Optimizers                                                                      | On a plan (`method=`)                                                      | Guide                                                  |
| ----------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------ |
| Adam                    | `adamw`, `adamw8` (8-bit moments), `adafactor`; Magma masking; cautious updates | default, `AdafactorConfig`                                                 | [Adam family](docs/optimizers/adam.md)                 |
| Orthogonalized momentum | `muon`, `normuon`, `contramuon`, `contranormuon`, `trasmuon`, `rmnp`            | `MuonConfig`, `NorMuonConfig`                                              | [Muon family](docs/optimizers/muon.md)                 |
| Spectral and geometric  | `prism`, `aurora`, `riemannian_aurora`, `pion`                                  | `PrismConfig`, `AuroraConfig`                                              | [Spectral optimizers](docs/optimizers/spectral.md)     |
| Preconditioned          | `kron` (PSGD), `soap`, `shampoo`                                                | `KronConfig`, `SOAPConfig`, `ShampooConfig`                                | [Preconditioned](docs/optimizers/preconditioned.md)    |
| Low-rank and projected  | `dion`, `dion2`, `dion3`, GaLore, APOLLO                                        | `DionConfig`, `Dion2Config`, `Dion3Config`, `GaLoreConfig`, `APOLLOConfig` | [Low-rank optimizers](docs/optimizers/low_rank.md)     |
| Wrappers                | Hyperball fixed-radius updates and Track 3 recipes, SODA, SAM                   | SAM and ASAM steps                                                         | [Wrappers](docs/optimizers/wrappers.md)                |
| Schedules               | Warmup-stable-decay, power decay, cosine annealing, Schedule-Free wrappers      | `ScheduleFreeConfig`, `ScheduleConfig`                                     | [Schedules](docs/schedules.md)                         |
| Convolutions            | Fourier and flattened kernel layouts for matrix optimizers (Muon-C)             | `convolution_spec="fourier"`                                               | [Convolution kernels](docs/optimizers/convolutions.md) |

In the short CIFAR-10 runs recorded in this repository (600 updates, three seeds, learning rate selected per method),
Muon with Fourier kernel handling reached 72.2% held-out top-1 on a small residual network trained from scratch, against
46.6% for AdamW. The [benchmark notes](benchmarks/finetuning/README.md#cifar-10-convolution-comparisons) give the setup,
the other methods and tasks, and the limits of that comparison.

### Fine-tuning

| You want to                                            | Use                                                                            | Guide                                                                     |
| ------------------------------------------------------ | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| Compile a plan into an optimizer                       | `axft.compile_optimizer`, recipes such as `axft.lora_adamw`                    | [Choosing and switching optimizers](docs/finetuning/optimizers.md)        |
| Set per-group rates, schedules, clipping, accumulation | `axft.GroupRule`, `axft.ScheduleConfig`, `axft.GradientPolicy`                 | [Groups, schedules and gradient policy](docs/finetuning/configuration.md) |
| Train adapters                                         | LoRA+, LoRA-FA, LoRA-Pro, AdaLoRA rank allocation                              | [Adapter fine-tuning](docs/finetuning/adapters.md)                        |
| Get a jittable training step                           | `axft.make_plan_update_step`, `axft.make_finetune_update_step`                 | [Training steps](docs/finetuning/training_steps.md)                       |
| Improve generalization                                 | `axft.make_sam_step`, `axft.EMAConfig`, `axft.SWAConfig`                       | [SAM](docs/finetuning/sam.md), [averaging](docs/finetuning/averaging.md)  |
| Train in BF16 or FP16                                  | `axft.bf16_split_master_precision()`, `axft.bf16_mixed_precision()`            | [Precision policies](docs/finetuning/precision.md)                        |
| Save, resume, change stage (LP-FT)                     | `axft.make_state_checkpoint`, `axft.reconfigure_optimizer`                     | [State and checkpoints](docs/finetuning/state_and_checkpoints.md)         |
| Measure and reduce optimizer memory                    | `axft.StateQuantizationConfig`, `ax.CompandedCodec`, `axft.codec_state_health` | [Memory and diagnostics](docs/finetuning/memory.md)                       |

## Documentation

| Topic          | Guides                                                                                                                                                                                                                       |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Start here     | [Documentation index](docs/index.md), [Getting started](docs/getting-started.md), [Fine-tuning tutorial](docs/finetuning/tutorial.md)                                                                                        |
| Optimizers     | [Choosing an optimizer](docs/optimizers/index.md), [Schedules](docs/schedules.md), [Convolution kernels](docs/optimizers/convolutions.md), [References](docs/optimizers/references.md)                                       |
| Fine-tuning    | [Overview](docs/finetuning/index.md), [Plans](docs/finetuning/plans.md), [Switching optimizers](docs/finetuning/optimizers.md), [Adapters](docs/finetuning/adapters.md), [Training steps](docs/finetuning/training_steps.md) |
| Infrastructure | [Low precision](docs/low-precision.md), [Multi-device training](docs/distributed.md), [State and checkpoints](docs/finetuning/state_and_checkpoints.md), [Memory](docs/finetuning/memory.md)                                 |
| Project        | [Stability policy](docs/stability.md), [Research profiles](docs/finetuning/research_profiles.md), [Changelog](CHANGELOG.md), [Migration](docs/finetuning/compatibility.md), [Examples](examples/README.md)                   |

Every Python example in this README and in the guides runs as part of the test suite.

## Contributing

Before Lignax and Meristax are published, [build their wheels](docs/release-checklist.md#candidate-wheels) from matching
checkouts and export `UV_FIND_LINKS` before the first `uv sync` or `uv run`. Then run the same checks as CI.

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
uv run pytest
```

[`AGENTS.md`](AGENTS.md) describes the repository conventions, and the [release checklist](docs/release-checklist.md)
lists the full release gates.

## Citing

If you use Auxinax in your research, please cite the papers behind the algorithms you use.
[References](docs/optimizers/references.md) lists them with BibTeX entries.

## License

Auxinax is released under the [MIT License](LICENSE).
