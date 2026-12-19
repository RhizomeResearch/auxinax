# Troubleshooting

Start with the first observable mismatch. Inspect the group report before compiling a large step, then check one update
and one save/restore cycle on a small batch.

| Symptom                                          | Check                                                                         | Correction                                                                                                                                                                   |
| ------------------------------------------------ | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A frozen weight changes                          | Does the trainable partition contain that array?                              | Partition before initializing the optimizer. Weight decay can move a leaf with a zero gradient. See [plan validation](concepts/plans.md#validation).                         |
| Training loss is finite but the schedule stalls  | Read `update_applied`, `accumulating` and `window_discarded`.                 | Count only committed updates. Check scaled gradients for overflow before changing the schedule. See [rejected updates](how-to/training-steps.md#when-an-update-is-rejected). |
| A convolution uses AdamW unexpectedly            | Inspect the packed channel axis, number of groups and matrix dimensions.      | Supply a [convolution layout](how-to/convolutions.md) and inspect the effective route.                                                                                       |
| BF16 weights stop moving                         | Compare the FP32 delta with half a spacing at the current weight.             | Keep masters or use an explicit rounding stream. See [precision diagnostics](how-to/precision.md#diagnostics).                                                               |
| Validation differs after a reload                | Compare the model identity and selected parameter view.                       | Restore the corresponding EMA, SWA or Schedule-Free state with its [bound view](how-to/averaging.md#bind-a-view-to-a-checkpoint).                                            |
| The next step differs after a successful restore | Check the data cursor, counters, RNG streams and partial accumulation window. | Restore both the model and [composite step state](how-to/state-and-checkpoints.md#composite-step-state) against a matching template.                                         |
| Clipping changes with replica count              | Check whether the norm includes replicated axes.                              | Declare partition and replica axes separately. See [distributed pitfalls](how-to/distributed.md#pitfalls).                                                                   |

If the issue persists, reduce it to one step with synthetic inputs. Include shapes, dtypes, library versions, mesh, seed
and expected behavior. Remove private data and paths before sharing the reproduction.
