# Examples

Run a script from the checkout with `JAX_PLATFORMS=cpu uv run python examples/adamw_quickstart.py`. Use
`JAX_PLATFORMS=cpu uv run pytest tests/test_examples.py` for the entire directory. Each script uses local fixtures. The
[guides](../docs/index.md) explain the patterns and their trade-offs.

Scripts named `meristax_*`, and `training/state_memory_report.py`, need
[Meristax](https://github.com/RhizomeResearch/meristax) installed
([installation](../docs/getting-started.md#installation)). They build a randomly initialized model, so none of them
downloads weights.

## Core optimizers

| Script                                           | Shows                                                                | Guide                                                             |
| ------------------------------------------------ | -------------------------------------------------------------------- | ----------------------------------------------------------------- |
| [`adamw_quickstart.py`](adamw_quickstart.py)     | AdamW on a small PyTree with a weight-decay mask                     | [Getting started](../docs/getting-started.md)                     |
| [`compare_optimizers.py`](compare_optimizers.py) | AdamW, Muon and AdamW8 with paired inputs and a validation split     | [Research](../docs/research/index.md)                             |
| [`schedule_free_eval.py`](schedule_free_eval.py) | Schedule-Free Adam: training parameters and averaged eval parameters | [Schedules](../docs/how-to/schedules.md#schedule-free-optimizers) |

## Training

| Script                                                                               | Shows                                                                                         | Guide                                                                      |
| ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [`training/meristax_from_scratch.py`](training/meristax_from_scratch.py)             | Train a randomly initialized regressor and measure held-out error                             | [Training overview](../docs/concepts/training.md)                          |
| [`training/meristax_linear_probe.py`](training/meristax_linear_probe.py)             | Head-only plan compiled from the linear-probe recipe                                          | [Training overview](../docs/concepts/training.md)                          |
| [`training/meristax_full_ft_llrd.py`](training/meristax_full_ft_llrd.py)             | Full fine-tuning with layer-wise rate decay, clipping and accumulation                        | [Groups, schedules and gradient policy](../docs/how-to/configuration.md)   |
| [`training/meristax_lora.py`](training/meristax_lora.py)                             | LoRA with a LoRA+ rate ratio                                                                  | [Adapter fine-tuning](../docs/how-to/adapters.md)                          |
| [`training/meristax_schedule_free_lora.py`](training/meristax_schedule_free_lora.py) | Schedule-Free Adam on a LoRA plan, evaluated at the averaged parameters                       | [Adapter fine-tuning](../docs/how-to/adapters.md)                          |
| [`training/meristax_adalora.py`](training/meristax_adalora.py)                       | AdaLoRA rank allocation with the controller loop                                              | [Adapter fine-tuning](../docs/how-to/adapters.md)                          |
| [`training/meristax_hybrid_aurora.py`](training/meristax_hybrid_aurora.py)           | Aurora for matrices with an Adam fallback                                                     | [Choosing and switching optimizers](../docs/how-to/optimizers.md)          |
| [`training/meristax_adamw8.py`](training/meristax_adamw8.py)                         | AdamW with blockwise 8-bit moments and the measured state size                                | [Memory and diagnostics](../docs/how-to/memory.md)                         |
| [`training/state_memory_report.py`](training/state_memory_report.py)                 | Measured optimizer-state memory for PSGD Kron, by category                                    | [Memory and diagnostics](../docs/how-to/memory.md)                         |
| [`training/meristax_ema.py`](training/meristax_ema.py)                               | EMA weights as an evaluation view                                                             | [EMA, SWA and evaluation views](../docs/how-to/averaging.md)               |
| [`training/meristax_sam.py`](training/meristax_sam.py)                               | One SAM step and its cost report                                                              | [SAM and ASAM](../docs/how-to/sam.md)                                      |
| [`training/meristax_asam.py`](training/meristax_asam.py)                             | ASAM configuration and cost report                                                            | [SAM and ASAM](../docs/how-to/sam.md)                                      |
| [`training/meristax_lpft_transition.py`](training/meristax_lpft_transition.py)       | Carrying optimizer state from a linear probe into full fine-tuning                            | [Optimizer state and checkpoints](../docs/how-to/state-and-checkpoints.md) |
| [`training/low_precision.py`](training/low_precision.py)                             | BF16 precision modes compared, and an exact resume from a step-state checkpoint (no Meristax) | [Precision policies](../docs/how-to/precision.md)                          |
| [`training/array_checkpoint.py`](training/array_checkpoint.py)                       | Saving and restoring optimizer state in the non-executable array format (no Meristax)         | [Optimizer state and checkpoints](../docs/how-to/state-and-checkpoints.md) |

[`benchmarks/training/`](../benchmarks/training/README.md) holds the memory, throughput and convergence scripts and
their recorded results.
