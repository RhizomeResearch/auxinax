# Compare optimizer behavior

Start with [the matched regression example](../../examples/compare_optimizers.py). The experiment separates two
questions about the same model. What happens when you change the update applied to a weight matrix? What happens when
you compress the optimizer state?

## Baseline and controls

Run `uv run python examples/compare_optimizers.py` from the checkout. The script uses a fixed synthetic linear mapping,
96 training inputs, 32 held-out inputs and 16 full-batch updates per method. Each run starts with identical FP32 weights
and bias, a common learning rate and zero weight decay. It prints held-out mean squared error and logical state bytes.

| Arm                                                     | Controlled change                                      | Inspect                                                          |
| ------------------------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------------------- |
| [AdamW](../reference/adam.md#adamw)                     | Baseline with two FP32 moments                         | Held-out error and state bytes                                   |
| [Muon](../reference/muon.md#muon)                       | Orthogonalize matrix momentum, keep the bias on AdamW  | Both leaves should move despite following different update rules |
| [AdamW8](../reference/adam.md#adamw-with-8-bit-moments) | Compress eligible moments, keep the small bias in FP32 | The matrix meets the 4,096-element compression threshold         |

The smoke test checks finite error, parameter movement and a reduction in state storage. It establishes no ordering of
convergence rates. Logical bytes omit activations, temporary buffers and allocator overhead.

## Extend the comparison

- To study partial orthogonalization, add [Dion3](../reference/low-rank.md#switch-to-dion2-or-dion3). Match the matrix
  layout and fallback policy, sweep the selected fraction and retain the full Muon baseline.
- To test sensitivity to storage precision, change one [state codec](../concepts/low-precision.md#state-codecs) at a
  time. Compare against FP32 and verify the restored optimizer's next update.
- For a model adaptation experiment, use the same [fine-tuning recipe](../how-to/optimizers.md#start-from-a-recipe),
  record each bundle manifest, and compare equal numbers of
  [committed updates](../how-to/training-steps.md#writing-your-own-loop). Report skipped attempts and wall time
  separately.

For a workload study, use paired seeds, tune each method on a validation split under an equal search budget, then score
the selected configurations once on an independent test split. Measure throughput and peak memory on the target
accelerator after warmup. Keep compiler settings, mesh and model precision fixed.

Read [research profiles](profiles.md) for equation-level checks and implementation differences. The
[references](references.md) list primary papers and pinned upstream implementations.
