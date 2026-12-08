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
