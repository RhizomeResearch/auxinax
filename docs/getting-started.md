# Getting Started

Auxinax has two layers. The base package, `auxinax`, is a set of [Optax](https://github.com/google-deepmind/optax)
gradient transformations: you call `init` and `update` exactly as you would with `optax.adamw`. On top of it,
`auxinax.finetune` compiles a fine-tuning plan (which parameters train, in which groups, at which learning rates) into a
grouped optimizer with schedules, clipping, checkpoints and reports. This page gets a training step running with each.

## Installation

Auxinax 3.0 needs Python 3.12 or newer, JAX 0.11.2 or newer and Optax `>=0.2.8,<0.3.0`. To use the base package from
source before publication, run these commands from the Auxinax checkout.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
.venv/bin/python examples/adamw_quickstart.py
```

For joint development, put matching Lignax 0.3 and Meristax 3.0 checkouts alongside Auxinax. In the same environment,
install them explicitly along with the test dependencies. Use this interpreter directly to avoid resolving the
unpublished releases from the index.

```bash
uv pip install --python .venv/bin/python -e . -e ../lignax -e ../meristax --group dev
.venv/bin/python -m pytest tests/integrations tests/test_meristax_integration.py
```

See the [release checklist](release-checklist.md#candidate-wheels) to test packaged wheels. Once the corresponding
versions are published, choose the PyPI install that matches your workload.

| You want                                                                                 | Install                                              |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Optimizers and schedules on your own PyTrees                                             | `pip install "auxinax>=3,<4"`                        |
| Convolution layouts and matrix specs derived from an Equinox model                       | `pip install "auxinax[equinox]>=3,<4"`               |
| Plan-aware fine-tuning of [Meristax](https://github.com/RhizomeResearch/meristax) models | `pip install "auxinax>=3,<4" "meristax>=3,<4"`       |
| Lignax optimizer slots on your own PyTrees                                               | `pip install "auxinax>=3,<4" "lignax>=0.3.0,<0.4.0"` |

Auxinax never imports Meristax at import time, and Meristax never imports Auxinax. `auxinax.finetune` reads a plan
through a small structural contract, so the two libraries only have to agree on that contract
([fine-tuning plans](finetuning/plans.md)).

The guides use these aliases throughout:

```python
import auxinax as ax
import auxinax.finetune as axft
```

and, for the model side, `import meristax.finetune as mxft` and `import meristax.vision.models as mxvm`.

## Train a PyTree

An Auxinax optimizer is an `optax.GradientTransformation`. `init` takes the parameters, `update` takes gradients, state
and parameters and returns updates of the same structure. Apply them with `ax.apply_updates`:

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import auxinax as ax

w_key, x_key = jr.split(jr.key(0))
inputs = jr.normal(x_key, (64, 4))
targets = inputs @ jr.normal(w_key, (8, 4)).T

params = {"w": jnp.zeros((8, 4)), "b": jnp.zeros((8,))}


def loss_fn(params, inputs, targets):
    predictions = inputs @ params["w"].T + params["b"]
    return jnp.mean((predictions - targets) ** 2)


def fit(optimizer, params, steps=200):
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(params, inputs, targets)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = ax.apply_updates(params, updates, stochastic=False)
        return params, opt_state, loss

    for _ in range(steps):
        params, opt_state, loss = step(params, opt_state)
    return params, float(loss)


start = float(loss_fn(params, inputs, targets))
_, adamw_loss = fit(ax.adamw(learning_rate=1e-2, weight_decay=1e-4), params)
print(f"AdamW: {start:.3f} -> {adamw_loss:.4f}")
```

Two things differ from plain Optax:

- **`ax.apply_updates` rounds explicitly.** It defaults to `stochastic=True`, which needs a PRNG key and rounds BF16
  parameters stochastically so that small updates are not lost. Pass `stochastic=False` for the usual round-to-nearest
  behavior, as above. [Low precision](low-precision.md) explains when the stochastic path matters.
- **Always pass `params` to `update`.** Weight decay, Hyperball, Schedule-Free and the matrix optimizers read them.

## Switch optimizer

Every optimizer has the same shape, so changing method is changing one constructor. Matrix optimizers such as Muon route
2D leaves (`w`) to their matrix update and everything else (`b`) to an AdamW fallback, with no configuration:

```python
candidates = {
    "Muon": ax.muon(learning_rate=1e-2),
    "SOAP": ax.soap(learning_rate=1e-2),
    "PRISM": ax.prism(learning_rate=1e-2),
    "PSGD Kron": ax.kron(learning_rate=1e-2),
    "Schedule-Free Adam": ax.schedule_free_adam(learning_rate=1e-2, total_steps=200),
}
for name, optimizer in candidates.items():
    _, final = fit(optimizer, params)
    print(f"{name}: {final:.4f}")
```

These numbers are not a benchmark: every method runs at the same untuned learning rate on a toy problem, and each one
has its own sensible range. [Choosing an optimizer](optimizers/index.md) compares them, including what state each one
stores and where to start tuning. Schedule-Free optimizers train one sequence and evaluate another; see
[schedules](schedules.md#schedule-free-optimizers) before using one for validation.

## Train an Equinox or Meristax model

Models in [Meristax](https://github.com/RhizomeResearch/meristax) are Equinox modules that take one unbatched example.
Without a fine-tuning plan, select the trainable leaves with Meristax's parameter masks and use the optimizer directly.
`ax.apply_updates_prefix` applies an update tree that covers only part of the model and leaves the rest untouched:

```python docs-test:requires=meristax,equinox
import equinox as eqx
import optax

import meristax.vision.models as mxvm
from meristax.core.parameters import trainable_mask, weight_decay_mask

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


def classification_loss(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


optimizer = ax.adamw(
    learning_rate=3e-3, weight_decay=0.05, weight_decay_mask=weight_decay_mask
)
opt_state = optimizer.init(eqx.filter(model, trainable_mask(model)))


@eqx.filter_jit
def train_step(model, opt_state, images, labels):
    trainable, frozen = eqx.partition(model, trainable_mask(model))
    loss, grads = jax.value_and_grad(
        lambda t: classification_loss(eqx.combine(t, frozen), images, labels)
    )(trainable)
    updates, opt_state = optimizer.update(grads, opt_state, trainable)
    return ax.apply_updates_prefix(model, updates, stochastic=False), opt_state, loss


losses = []
for _ in range(20):
    model, opt_state, loss = train_step(model, opt_state, images, labels)
    losses.append(float(loss))
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
```

`trainable_mask` keeps buffers out of the optimizer, and `weight_decay_mask` exempts biases, norms and position
embeddings from decay. The model above is tiny and randomly initialized so the example runs offline in seconds; a
pretrained backbone such as `mxvm.dinov2_vits14_reg(pretrained=True)` trains the same way.

## Fine-tune with a plan

For anything beyond "train every parameter at one rate", describe the fine-tuning on the model side with a Meristax plan
and let Auxinax compile it. The plan decides what trains and how leaves are grouped; Auxinax turns each group into an
optimizer branch with the right learning rate and weight decay:

```python docs-test:requires=meristax,equinox
import auxinax.finetune as axft
import meristax.finetune as mxft

plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),  # layer-wise learning-rate decay
)

recipe = axft.full_ft_adamw(total_steps=20, base_lr=3e-3)
optim = axft.compile_optimizer(plan, recipe=recipe)
print(optim.report)

step = eqx.filter_jit(axft.make_plan_update_step(plan, classification_loss, optim))
trainable, opt_state = plan.trainable, optim.init(plan.trainable)
for _ in range(20):
    trainable, opt_state, loss = step(trainable, opt_state, images, labels)
finetuned = plan.combine(trainable)
```

Moving that run to another method is one more argument. The recipe keeps its schedule, clipping and group rates:

```python docs-test:requires=meristax,equinox
muon = axft.compile_optimizer(plan, recipe=recipe, method=axft.MuonConfig())
soap = axft.compile_optimizer(plan, recipe=recipe, method=axft.SOAPConfig())
kron = axft.compile_optimizer(plan, recipe=recipe, method=axft.KronConfig())
print({row["label"]: row["optimizer"] for row in muon.report.group_table()})
```

The [fine-tuning overview](finetuning/index.md) explains the pieces, and the [tutorial](finetuning/tutorial.md) runs a
LoRA fine-tune from plan to resumed checkpoint.

## Where to go next

| If you want to                                           | Read                                                                             |
| -------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Pick an optimizer and understand its state and options   | [Choosing an optimizer](optimizers/index.md)                                     |
| Use learning-rate schedules or Schedule-Free training    | [Schedules](schedules.md)                                                        |
| Train in BF16 or FP16                                    | [Low precision](low-precision.md), [precision policies](finetuning/precision.md) |
| Train on several devices                                 | [Multi-device training](distributed.md)                                          |
| Fine-tune a pretrained model with LoRA, LLRD, EMA or SAM | [Fine-tuning](finetuning/index.md)                                               |
| Save and resume optimizer state                          | [State and checkpoints](finetuning/state_and_checkpoints.md)                     |
| Know what is stable across 3.x releases                  | [Stability policy](stability.md)                                                 |

Runnable scripts for most of these live in [`examples/`](../examples/README.md).
