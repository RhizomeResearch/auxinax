# Fine-Tuning Benchmark Smoke Scripts

These scripts emit JSON with environment metadata and small local measurements. They are meant to prevent undocumented
performance claims in the Auxinax fine-tuning integration; they are not substitutes for task-specific reports on target
hardware.

Run from the Auxinax repo root:

```bash
PYTHONPATH=src uv run python benchmarks/finetuning/memory.py
PYTHONPATH=src uv run python benchmarks/finetuning/throughput.py
PYTHONPATH=src uv run python benchmarks/finetuning/convergence.py
```

`update_paths.py` times one jitted, donated training step for every exported optimizer and the main fine-tuning update
paths, and appends one JSON line per case to `--output`. The `multi` suite shards matrices and the batch over all
visible devices. To find update paths that stall in CUDA-graph control flow, run it once with default flags and once
with `XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN`, then compare `ms_per_call`:

```bash
PYTHONPATH=src uv run python benchmarks/finetuning/update_paths.py --size small --suites optim,finetune,multi \
    --output update_paths.jsonl
```

Each payload records Python/JAX/Auxinax versions, devices, warmup iterations, measured iterations, and whether metrics
are model-only or end-to-end. For publishable comparisons, rerun these patterns with the target Meristax model, real
batch shape, dtype, sharding, and enough warmup/measured iterations for the hardware.

For periodic matrix optimizers, `refresh_ms_median` and `steady_ms_median` report synchronized step timings separately.
Each category includes a sample count. Run a small CPU mesh comparison with

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run python benchmarks/finetuning/update_paths.py \
    --size tiny --suites optim,multi --only soap,shampoo --output /tmp/auxinax-refresh.jsonl
```

The benchmark uses a refresh period of ten for these cases. Report compile time, temporary buffer estimates and refresh
measurements alongside steady-step time when comparing device meshes.

`optimizer_state_bytes` counts persistent optimizer leaves. `training_state_bytes` includes the other state carried by
the step, such as masters and accumulation buffers. `state_bytes_by_addressable_device` counts local shard bytes
including replicas. `compiled_step_bytes` comes from XLA memory analysis and includes arguments, outputs, donation
aliases and temporaries. Its combined value subtracts aliases once. `allocator_stats_after_case` records each local
device's JAX allocator counters after synchronization. Backends without allocator counters report `null`. On a GPU
backend that exposes `peak_bytes_in_use`, run one case in a fresh process for a peak attributable to that case,
including initialization and compilation. For example, use `--suites multi --only soap`. Earlier cases in the same
process contribute to the high-water mark. Use a device profiler for allocation lifetimes and driver workspaces.

`memory.py` also compares ordinary LoRA, LoRA-FA and LoRA-Pro for a rank-eight adapter on a 512 by 768 weight with BF16
factors and FP32 master parameters. Each adapter row reports `compiled_optimizer_update_bytes` for the FP32 optimizer
call with donated state, excluding the forward and backward passes. `convergence.py` reports the loss after the final
update on small deterministic quadratics, including a shared rectangular input for SOAP and Shampoo.

## Two L40S GPUs

Run each replicated matrix case in its own process to keep allocator high-water marks independent:

```bash
for method in muon dion dion2 dion3 adafactor; do
    JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python \
        benchmarks/finetuning/replicated_matrix.py "$method"
done
```

On two PCIe-connected L40S GPUs with JAX 0.11.1 and Optax 0.2.8, the default workload regressed one replicated
512-by-512 FP32 matrix against distinct targets on the two devices. All five runs used 64 steps, LR 0.03 and no decay.
Dion rank and Dion2/3 selection fraction were 1/8. Adafactor disabled parameter RMS scaling because the initial weights
were zero. The target was 80% of initial mean squared error. The synchronized clock includes reading the loss, excludes
compilation and follows three warmup steps on a separate copy of the initial state.

| Method    | Median step (ms) | Steps to target | Time to target (ms) | Final/initial loss | Persistent optimizer KiB per replica | XLA temporary KiB | Biggest device allocator peak MiB |
| --------- | ---------------: | --------------: | ------------------: | -----------------: | -----------------------------------: | ----------------: | --------------------------------: |
| muon      |             0.98 |               5 |                 5.7 |              0.067 |                               1024.0 |            3072.8 |                             132.0 |
| dion      |             0.93 |              19 |                18.6 |              0.450 |                               1152.0 |            4096.5 |                             134.0 |
| dion2     |             0.85 |              29 |                25.7 |              0.578 |                               1024.0 |             290.8 |                             103.3 |
| dion3     |             0.85 |              29 |                26.2 |              0.581 |                               1026.0 |             291.0 |                             103.3 |
| adafactor |             0.78 |               1 |                 1.3 |              0.121 |                                  4.0 |            1027.0 |                              98.0 |

Original Dion issued two FP32 all-reduces of shape (512, 64). Each other case issued one of shape (512, 512). That gives
256 KiB and 1,024 KiB of logical reduction operands per replica, respectively. Physical link traffic depends on the
collective algorithm. The script emits the collective shapes from optimized HLO. This quadratic uses one common LR and
has no validation dataset. Model-training comparisons require their own hyperparameter tuning and loss target.

The model-sharded benchmark uses eight 2,048-by-2,048 FP32 weights, row-sharded across the two GPUs, and a batch of 256
split over examples. The total training-state column counts global logical bytes. Temporary buffers and the combined
estimate come from XLA's device executable, with donated aliases counted once. Timings are steady-state pipelined calls
and accumulation uses four calls per optimizer update.

| Method         | Training state (MiB) | XLA temporary (MiB) | Combined XLA estimate (MiB) | ms/call |
| -------------- | -------------------: | ------------------: | --------------------------: | ------: |
| `dion`         |                160.1 |               120.0 |                       282.2 |   25.79 |
| `dion2`        |                128.1 |               112.1 |                       242.3 |   11.75 |
| `dion2_local`  |                128.1 |               112.1 |                       242.2 |   11.77 |
| `dion3`        |                128.2 |               120.1 |                       250.4 |   11.99 |
| `dion3_local`  |                128.2 |               120.1 |                       250.3 |   11.97 |
| `adamw_accum4` |                384.2 |               132.0 |                       390.3 |    7.59 |
| `adamw_flora4` |                256.7 |               208.4 |                       402.9 |    7.87 |

Here rank-eight Flora saved about 127.5 MiB of persistent state. Its reconstruction increased the complete step's
compiled memory requirement. For these weights and this batch, dense accumulation had the lower combined estimate.

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python \
    benchmarks/finetuning/update_paths.py --size small --suites multi \
    --only dion,dion2,dion2_local,dion3,dion3_local,adamw_accum4,adamw_flora4 --output matrix.jsonl
```

## APOLLO projection refresh on one H100

Sixteen FP32 matrices of shape 512 by 512 used rank 32 and refreshed every fifth update. Each implementation ran in two
fresh processes on an H100 80 GB with JAX 0.10.2 and Optax 0.2.8. Each process synchronized 60 measured optimizer
updates after six warm-up calls. Matrix `i` was filled with `i + 0.125` and its fixed gradient was
`sin(0.1 * (i + 0.125))`. The learning rate was 0.001. GPU preallocation and the persistent compilation cache were
disabled.

| Measurement                  | Separate draws per matrix | Draws batched by projection shape |
| ---------------------------- | ------------------------: | --------------------------------: |
| Initialization compile time  |               1.32–1.34 s |                       0.43–0.44 s |
| Update compile time          |               3.19–4.59 s |                       1.15–1.19 s |
| Median refresh update        |            1.159–1.165 ms |                    0.995–1.013 ms |
| Median ordinary update       |            1.009–1.015 ms |                    0.956–0.977 ms |
| XLA update temporary storage |              51,600 bytes |                      51,600 bytes |
| Peak JAX allocator usage     |         132,119,808 bytes |                 132,119,808 bytes |

These timings cover an optimizer update with fixed gradients and undonated buffers. The allocator peak includes
initialization and compilation. Projection keys still use the parameter's flattened index and the refresh step.

With eight 2048 by 2048 matrices, rank 256 and donated optimizer state, a separate pair of runs measured 7.14 s and 6.17
s to compile the update, respectively. Refresh time went from 1.139 ms to 1.104 ms. Both executables used 33,594,960
temporary bytes and reached 622,894,848 bytes of peak allocator usage.

## Compiled Adafactor initialization on eight H100s

On JAX 0.11.1 and Optax 0.2.8, a 65,536-by-128 BF16 classifier weight was partitioned over its class axis on eight H100
80 GB GPUs (driver 580.196.07). NumPy seed 42 produced the weights, 64 fixed BF16 input vectors and their class labels.
Each compiled step differentiated mean cross-entropy, applied Adafactor at learning rate 0.01, and donated weights and
optimizer state. Initialization ran under `jax.jit` on an explicit mesh. Baseline and updated code each ran twice in
fresh processes in A/B/B/A order, with GPU preallocation and persistent compilation caching disabled. Each process
synchronized six warm-up steps and 40 measured steps.

| Measurement                             |            Before | With explicit factor placement |
| --------------------------------------- | ----------------: | -----------------------------: |
| Initial class-axis statistic per GPU    |           256 KiB |                         32 KiB |
| Class-axis statistic after warm-up      |    32 KiB per GPU |                 32 KiB per GPU |
| Median training step                    |    0.587–0.593 ms |                 0.537–0.561 ms |
| XLA temporary bytes per steady step     |         3,150,384 |                      3,150,384 |
| Largest peak allocator usage on one GPU | 142,606,336 bytes |              142,606,336 bytes |

The earlier implementation repartitioned the statistic on the first update. The new initializer allocates each shard
directly. Both runs ended at loss 9.84874. The measured peak includes initialization, compilation and training.
