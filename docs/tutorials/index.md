# Tutorials

Run the examples in order within a page. Each tutorial uses deterministic local inputs. See
[installation](../getting-started.md#installation) for the dependencies of each path.

| Build                                                           | Dependencies         | Check before continuing                                                                  |
| --------------------------------------------------------------- | -------------------- | ---------------------------------------------------------------------------------------- |
| [A regression baseline](adamw.md)                               | Base installation    | Held-out mean squared error decreases with clipped AdamW and warmup.                     |
| [A LoRA fine-tune](lora.md)                                     | Meristax and Equinox | Only the intended groups train and the restored optimizer produces the same next update. |
| [Low-precision fine-tuning](../how-to/precision.md)             | Meristax and Equinox | Compare FP32 masters with stochastic rounding and split masters.                         |
| [A resumable training loop](../how-to/state-and-checkpoints.md) | Meristax and Equinox | Restore the correct model identity, counters, RNG streams and accumulation state.        |

For a base-only checkpoint example, run [array checkpoint storage](../../examples/finetuning/array_checkpoint.py).
