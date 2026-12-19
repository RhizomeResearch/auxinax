# How-to guides

These guides use small CPU inputs so you can test the same boundaries before changing your training workload.

## Configure a run

| Task                                                                              | Guide                                          |
| --------------------------------------------------------------------------------- | ---------------------------------------------- |
| Select an optimizer and keep common recipe settings when switching                | [Recipes and builders](optimizers.md)          |
| Assign rates, exempt biases from decay, clip gradients or accumulate microbatches | [Groups and gradient policy](configuration.md) |
| Schedule an Optax transformation or configure Schedule-Free                       | [Learning-rate schedules](schedules.md)        |
| Describe convolution axes and choose Fourier or flattened routing                 | [Convolution kernels](convolutions.md)         |
| Compose Hyperball, SODA and custom Optax chains                                   | [Wrappers](wrappers.md)                        |

## Train and evaluate

| Task                                                                       | Guide                               |
| -------------------------------------------------------------------------- | ----------------------------------- |
| Count committed updates, skip invalid batches or normalize several losses  | [Training steps](training-steps.md) |
| Train LoRA+, LoRA-FA, LoRA-Pro, AdaLoRA or DoRA                            | [Adapters](adapters.md)             |
| Add a sharpness-aware update and account for its extra gradient evaluation | [SAM and ASAM](sam.md)              |
| Evaluate EMA, SWA or Schedule-Free parameters                              | [Averaging](averaging.md)           |
| Carry mutable state in segmentation and query models                       | [Query models](query-models.md)     |

## Fit the workload and resume it

| Task                                                          | Guide                                             |
| ------------------------------------------------------------- | ------------------------------------------------- |
| Train with BF16 or FP16 while retaining small updates         | [Precision](precision.md)                         |
| Measure logical memory, compress moments or offload state     | [Memory and diagnostics](memory.md)               |
| Partition state, synchronize replicas and check CPU placement | [Distributed training](distributed.md)            |
| Restore a run or transfer state across stages                 | [State and checkpoints](state-and-checkpoints.md) |
