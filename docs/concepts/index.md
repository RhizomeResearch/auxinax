# Concepts

An optimizer run has three distinct decisions. Changing any of them can change the next parameter update even if the
model weights are identical.

1. **Which leaves train?** A [plan](plans.md) pairs each trainable leaf with an identity and group. Separate trainable
   arrays from frozen arrays before initializing the optimizer. A stopped gradient alone does not prevent weight decay.
1. **How does a gradient become a delta?** [Matrix routing](optimizer-routing.md) determines the transformation for each
   leaf. The [fine-tuning compiler](fine-tuning.md) adds group policies, schedules and accumulation.
1. **Which values survive the step?** [Low precision](low-precision.md) changes the representation of parameters and
   moments. A small update can change a master weight while the visible BF16 weight stays unchanged.

## Follow one update

A microbatch contributes a gradient to an accumulation window. At the boundary, the optimizer either commits an update
or discards the window. The default schedule, moments and averages advance on a commit. An attempt-based schedule can
advance even if the optimizer rejects a window. See
[schedule clocks](../how-to/configuration.md#schedule-clocks-and-skipped-attempts).

The training parameters feed the next step. A separate [evaluation view](../how-to/averaging.md#evaluation-views) may
produce better validation predictions. To resume, restore the training parameters with their
[matching state](../how-to/state-and-checkpoints.md#what-restore-checks), including partial windows and random streams.
