# Auxinax

Use [AdamW on a PyTree](getting-started.md) to start training with JAX and Optax. For a model with a frozen backbone,
multiple parameter groups or a checkpoint to resume, start with a [training plan](concepts/training.md). Auxinax accepts
Meristax plans and [custom plans](concepts/plans.md#writing-a-plan-by-hand).

## Start here

| Your goal                   | Suggested path                                                                                                                                                                                     |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ship a baseline             | [Install](getting-started.md#installation) → [Train with warmup and clipping](tutorials/adamw.md) → [Save and resume](how-to/state-and-checkpoints.md)                                             |
| Train from scratch          | [Prepare a full plan](concepts/training.md) → [Run the regression example](../examples/training/meristax_from_scratch.py) → [Inspect update counters](how-to/training-steps.md#the-composite-step) |
| Adapt a model               | [LoRA tutorial](tutorials/lora.md) → [Choose a recipe](how-to/optimizers.md) → [Select evaluation weights](how-to/averaging.md)                                                                    |
| Run a controlled comparison | [Understand matrix routing](concepts/optimizer-routing.md) → [Compare optimizers](research/index.md) → [Check the evidence](research/profiles.md)                                                  |
| Reduce training memory      | [Measure state](how-to/memory.md) → [Choose a precision policy](how-to/precision.md) → [Check placement](how-to/distributed.md)                                                                    |

## Find a guide

- [Tutorials](tutorials/index.md) walk through complete training runs with offline data.
- [How-to guides](how-to/index.md) cover grouping, training steps, adapters, schedules and checkpointing.
- [Concepts](concepts/index.md) explain what an optimizer owns and which decisions affect its state.
- [Reference](reference/index.md) covers optimizer families, the [API map](reference/api/index.md) and
  [3.x guarantees](reference/stability.md).
- [Research](research/index.md) connects algorithms to runnable comparisons, papers and implementation differences.
- [Troubleshooting](troubleshooting.md) starts from symptoms such as a skipped update or a restore failure.

## Optimizers

Use the [optimizer comparison](concepts/optimizer-routing.md#comparison) to choose between Adam-style updates, matrix
orthogonalization, low-rank projection and tensor preconditioning. A method can have a stable public API and still
require an experiment to establish whether it works for your model.

## Training

The [plan](concepts/plans.md) defines which parameters train. Inspect the compiled group table before launching a run.
Choose the [step](how-to/training-steps.md) that carries the required model state, precision policy and RNG streams.

## Infrastructure

Find [standalone examples](../examples/README.md), [distributed execution](how-to/distributed.md) and
[checkpoint compatibility](reference/compatibility.md).

## Project policies

Consult the [stability policy](reference/stability.md) and [changelog](../CHANGELOG.md) when upgrading.
