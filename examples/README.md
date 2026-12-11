# Examples

Standalone scripts, each showing one feature. Run them from the repository root, for example
`uv run python examples/adamw_quickstart.py`. The guides under [`docs/`](../docs/index.md) embed the same patterns with
explanation; every code block there is executed by the test suite.

Scripts named `meristax_*`, and `finetuning/state_memory_report.py`, need
[Meristax](https://github.com/RhizomeResearch/meristax) installed
([installation](../docs/getting-started.md#installation)). They build a randomly initialized model, so none of them
downloads weights.

## Core optimizers

| Script                                           | Shows                                                                | Guide                                                      |
| ------------------------------------------------ | -------------------------------------------------------------------- | ---------------------------------------------------------- |
| [`adamw_quickstart.py`](adamw_quickstart.py)     | AdamW on a small PyTree with a weight-decay mask                     | [Getting started](../docs/getting-started.md)              |
| [`schedule_free_eval.py`](schedule_free_eval.py) | Schedule-Free Adam: training parameters and averaged eval parameters | [Schedules](../docs/schedules.md#schedule-free-optimizers) |

## Fine-tuning

| Script                                                                                   | Shows                                                                                         | Guide                                                                          |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| [`finetuning/meristax_linear_probe.py`](finetuning/meristax_linear_probe.py)             | Head-only plan compiled from the linear-probe recipe                                          | [Fine-tuning overview](../docs/finetuning/index.md)                            |
| [`finetuning/meristax_full_ft_llrd.py`](finetuning/meristax_full_ft_llrd.py)             | Full fine-tuning with layer-wise rate decay, clipping and accumulation                        | [Groups, schedules and gradient policy](../docs/finetuning/configuration.md)   |
| [`finetuning/meristax_lora.py`](finetuning/meristax_lora.py)                             | LoRA with a LoRA+ rate ratio                                                                  | [Adapter fine-tuning](../docs/finetuning/adapters.md)                          |
| [`finetuning/meristax_schedule_free_lora.py`](finetuning/meristax_schedule_free_lora.py) | Schedule-Free Adam on a LoRA plan, evaluated at the averaged parameters                       | [Adapter fine-tuning](../docs/finetuning/adapters.md)                          |
| [`finetuning/meristax_adalora.py`](finetuning/meristax_adalora.py)                       | AdaLoRA rank allocation with the controller loop                                              | [Adapter fine-tuning](../docs/finetuning/adapters.md)                          |
| [`finetuning/meristax_hybrid_aurora.py`](finetuning/meristax_hybrid_aurora.py)           | Aurora for matrices with an Adam fallback                                                     | [Choosing and switching optimizers](../docs/finetuning/optimizers.md)          |
| [`finetuning/meristax_adamw8.py`](finetuning/meristax_adamw8.py)                         | AdamW with blockwise 8-bit moments and the measured state size                                | [Memory and diagnostics](../docs/finetuning/memory.md)                         |
| [`finetuning/state_memory_report.py`](finetuning/state_memory_report.py)                 | Measured optimizer-state memory for PSGD Kron, by category                                    | [Memory and diagnostics](../docs/finetuning/memory.md)                         |
| [`finetuning/meristax_ema.py`](finetuning/meristax_ema.py)                               | EMA weights as an evaluation view                                                             | [EMA, SWA and evaluation views](../docs/finetuning/averaging.md)               |
| [`finetuning/meristax_sam.py`](finetuning/meristax_sam.py)                               | One SAM step and its cost report                                                              | [SAM and ASAM](../docs/finetuning/sam.md)                                      |
| [`finetuning/meristax_asam.py`](finetuning/meristax_asam.py)                             | ASAM configuration and cost report                                                            | [SAM and ASAM](../docs/finetuning/sam.md)                                      |
| [`finetuning/meristax_lpft_transition.py`](finetuning/meristax_lpft_transition.py)       | Carrying optimizer state from a linear probe into full fine-tuning                            | [Optimizer state and checkpoints](../docs/finetuning/state_and_checkpoints.md) |
| [`finetuning/low_precision.py`](finetuning/low_precision.py)                             | BF16 precision modes compared, and an exact resume from a step-state checkpoint (no Meristax) | [Precision policies](../docs/finetuning/precision.md)                          |
| [`finetuning/array_checkpoint.py`](finetuning/array_checkpoint.py)                       | Saving and restoring optimizer state in the non-executable array format (no Meristax)         | [Optimizer state and checkpoints](../docs/finetuning/state_and_checkpoints.md) |

[`benchmarks/finetuning/`](../benchmarks/finetuning/README.md) holds the memory, throughput and convergence scripts and
their recorded results.
