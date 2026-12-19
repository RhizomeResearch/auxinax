# Auxinax 3.0.0 Documentation

Auxinax provides research optimizers and schedules as Optax transformations, and a fine-tuning compiler that turns a
plan from [Meristax](https://github.com/RhizomeResearch/meristax) (or any object with the same fields) into a grouped
optimizer, a training step and resumable checkpoints. This page maps the guides by task. Every Python example in the
guides runs as part of the test suite.

## Start here

- [Getting started](getting-started.md): installation, a first training loop on a PyTree, on a Meristax model, and with
  a fine-tuning plan.
- [Fine-tuning tutorial](finetuning/tutorial.md): a LoRA fine-tune from plan to resumed checkpoint, then the same run
  with LoRA+, LoRA-Pro, Muon and Schedule-Free AdamW.
- [Examples](../examples/README.md): standalone scripts, one feature each.

## Optimizers

Start with [choosing an optimizer](optimizers/index.md), which compares every optimizer and explains the conventions
they share: how matrix optimizers route leaves, the AdamW fallback, and the common arguments.

| Guide                                                       | Covers                                                                                    |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| [Adam family](optimizers/adam.md)                           | AdamW, 8-bit AdamW, Adafactor, Magma update masking, cautious updates                     |
| [Muon family](optimizers/muon.md)                           | Muon, NorMuon, ContraMuon, ContraNorMuon, TrasMuon, RMNP, Newton-Schulz coefficients      |
| [Spectral and geometric optimizers](optimizers/spectral.md) | PRISM, Aurora, Riemannian Aurora, Pion                                                    |
| [Preconditioned optimizers](optimizers/preconditioned.md)   | PSGD Kron, SOAP, Shampoo                                                                  |
| [Low-rank and projected optimizers](optimizers/low_rank.md) | Dion, Dion2, Dion3, GaLore, APOLLO                                                        |
| [Wrappers and composition](optimizers/wrappers.md)          | Hyperball, SODA, SAM perturbations, chaining with Optax                                   |
| [Convolution kernels](optimizers/convolutions.md)           | Fourier and flattened layouts for matrix optimizers on convolutional models               |
| [Schedules](schedules.md)                                   | Warmup-stable-decay, power decay, cosine annealing, per-interval schedules, Schedule-Free |
| [References](optimizers/references.md)                      | The papers behind each method, with BibTeX                                                |

## Fine-tuning

Start with the [fine-tuning overview](finetuning/index.md), which shows the plan, the compiled optimizer and the step in
one screen, then pick a topic:

| Guide                                                                  | Covers                                                                           |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| [Plans and the plan contract](finetuning/plans.md)                     | What Auxinax reads from a plan, validation, fingerprints, writing a plan by hand |
| [Choosing and switching optimizers](finetuning/optimizers.md)          | Recipes, builders, every `method=` config and its restrictions                   |
| [Adapter fine-tuning](finetuning/adapters.md)                          | LoRA+, LoRA-FA, LoRA-Pro, AdaLoRA, DoRA                                          |
| [Groups, schedules and gradient policy](finetuning/configuration.md)   | Group rules, per-group rates and decay, schedules, clipping, accumulation        |
| [Training steps](finetuning/training_steps.md)                         | Step factories, update status, loss bundles, stateful models                     |
| [SAM and ASAM](finetuning/sam.md)                                      | Sharpness-aware steps and their cost                                             |
| [EMA, SWA and evaluation views](finetuning/averaging.md)               | Averaged weights and choosing which parameters to evaluate                       |
| [Precision policies](finetuning/precision.md)                          | BF16 and FP16 with master parameters, loss scaling, stochastic rounding          |
| [Optimizer state and checkpoints](finetuning/state_and_checkpoints.md) | Saving and restoring, array storage, stage transitions such as LP-FT             |
| [Memory and diagnostics](finetuning/memory.md)                         | State-size estimates, 8-bit state, host offload                                  |
| [Query models and stateful updates](finetuning/query_models.md)        | Segmentation and query models with mutable state                                 |

## Infrastructure

- [Low precision](low-precision.md): stochastic rounding and BF16 optimizer state with the core API.
- [Multi-device training](distributed.md): data-parallel and partitioned layouts, axis names, sharding policies.

## Project policies

- [Stability policy](stability.md): what the 3.x public API covers, deprecations, supported runtime, checkpoints.
- [Research profiles](finetuning/research_profiles.md): the reference implementation, tested equations and known
  deviations of each research method.
- [Compatibility and migration](finetuning/compatibility.md): moving to the current fine-tuning APIs and resuming 2.x
  runs. Earlier renames: [Rollfast 1.x to Auxinax 2.0](migrating-to-2.0.md), [Rollfast 0.x to 1.0](migrating-to-1.0.md).
- [Changelog](../CHANGELOG.md) and per-release notes under [`releases/`](releases/3.0.0.md).

## Maintainer notes

These pages record verification evidence and procedures rather than usage:

- [Release checklist](release-checklist.md): the gates a release must pass.
- [Fine-tuning audit](dev/finetuning_audit.md) and [test-suite audit](dev/testing_audit.md): historical snapshots of API
  and test decisions.
- [Benchmark notes](../benchmarks/finetuning/README.md) and [reference traces](../tests/reference/README.md).

### How the guides are tested

`tests/test_docs_snippets.py` runs the `python` code fences of `README.md` and of every guide, page by page, each page
in one namespace. A fence tagged `docs-test:requires=meristax,equinox` runs only when those packages are installed, and
one tagged `docs-test:skip` never runs. The same test checks that relative links and heading anchors resolve.

```bash
uv run pytest tests/test_docs_snippets.py -q
```
