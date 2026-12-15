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

## CIFAR-10 convolution comparisons

`convolutions.py` compares critical-grid Fourier and grouped flatten updates for Muon, NorMuon and original PRISM, an
AdamW baseline, and an 8-by-8 padded/cropped Muon baseline. The latter uses FreqMuon's full FFT and two-step complex
polynomial with the same momentum, RMS calibration and decay as the critical-grid experiment.
[FreqMuon reference implementation](https://github.com/leloykun/ortho-conv-cifar10/blob/23902bb238236df44c6d915c42b56b568eaaab9a/freqmuon.py)

Supply an NPZ with `train_x` and `test_x` as uint8 NHWC arrays in the official CIFAR-10 split order and `train_y` and
`test_y` as integer class IDs. For example, convert a local copy of the official binary archive once.

```python
import tarfile
import numpy as np

data = {}
with tarfile.open("cifar-10-binary.tar.gz") as archive:
    for split, names in [
        ("train", [f"data_batch_{i}.bin" for i in range(1, 6)]),
        ("test", ["test_batch.bin"]),
    ]:
        rows = np.concatenate(
            [
                np.frombuffer(
                    archive.extractfile("cifar-10-batches-bin/" + n).read(), np.uint8
                ).reshape(-1, 3073)
                for n in names
            ]
        )
        data[split + "_x"] = rows[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        data[split + "_y"] = rows[:, 0]
np.savez("cifar10.npz", **data)
```

```bash
python benchmarks/finetuning/convolutions.py --data cifar10.npz --arch resnet --method muon-fourier --lr .003 --test
python benchmarks/finetuning/convolutions.py --data cifar10.npz --arch depthwise --task source --method adamw \
  --lr .003 --seed 19 --steps 800 --save source.npz
python benchmarks/finetuning/convolutions.py --data cifar10.npz --arch depthwise --task transfer --pretrained source.npz \
  --method normuon-fourier --lr .003 --steps 600 --test
```

Both networks have three residual blocks and a trainable classifier. The depthwise variant uses depthwise spatial
kernels followed by pointwise channel mixing. Both use BF16 convolution activations, FP32 master weights and FP32
optimizer state, uniform sampling with replacement and random horizontal flips. Spatial kernel directions use target RMS
0.2 across geometry variants. The classifier, biases and pointwise kernels use a common AdamW branch. The AdamW baseline
applies its native scaling to every parameter.

The scratch task uses ten classes. The source task trains on class IDs 0–4. Transfer reuses its backbone and trains a
fresh head and all backbone weights on classes 5–9. Ten percent of each training split is reserved for validation using
split seed 42. The held-out official test split is scored only with `--test`. Time-to-target uses the first validation
check crossing `--target`. Training seconds cover batch selection, transfers and synchronized updates. Compilation and
validation are timed outside that interval. Peak bytes come from the JAX device allocator in a fresh trial process.

`convolution_sharding.py` measures donated optimizer updates alone. Run each comparison in a fresh process. For example,
partition the output and input channels over four physical devices with

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python benchmarks/finetuning/convolution_sharding.py \
  --method muon --mode fourier --mesh 2 2 --groups 4
```

The default kernel has 256 outputs, 256 total inputs and 3-by-3 taps. Each run has five warmup updates and 50
synchronized timing samples. Its JSON includes the median time, logical optimizer bytes, per-device XLA buffer
estimates, allocator high-water mark and collective instructions in the compiled executable.

### H100 results

The table gives held-out CIFAR-10 top-1 accuracy in percent, with mean and sample standard deviation over paired seeds
0, 1 and 2. Each evaluation used 600 updates, batch size 128 and width 32. For each architecture, task and method, we
selected the best final validation accuracy at 200 updates with seed 19. The learning-rate grid was 0.001, 0.003, 0.01
and 0.03. We extended the initial two-rate grid equally after most matrix methods selected its upper bound. Each
architecture used one shared source checkpoint trained for 800 steps with AdamW, seed 19 and LR 0.003. Trials ran in
separate processes on single 80 GB H100s, using JAX 0.11.1, Optax 0.2.8 and NVIDIA driver 580.196.07.

The training and test arrays were decoded in order from the pinned CIFAR-10 Parquet splits.
[Dataset revision](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text)

| Method          | Residual scratch | Residual transfer | Depthwise scratch | Depthwise transfer |
| --------------- | ---------------: | ----------------: | ----------------: | -----------------: |
| adamw           |     46.62 ± 1.77 |      79.91 ± 0.18 |      48.62 ± 0.65 |       79.13 ± 0.04 |
| muon-padded     |     65.30 ± 0.99 |      88.23 ± 0.65 |      54.12 ± 0.41 |       81.51 ± 0.40 |
| muon-flatten    |     69.46 ± 0.52 |      89.63 ± 0.42 |      53.87 ± 1.10 |       81.32 ± 0.73 |
| muon-fourier    |     72.16 ± 0.80 |      90.40 ± 0.77 |      54.43 ± 1.64 |       81.69 ± 0.42 |
| normuon-flatten |     68.75 ± 1.02 |      89.35 ± 0.65 |      53.32 ± 0.61 |       81.53 ± 0.86 |
| normuon-fourier |     71.95 ± 0.60 |      90.26 ± 0.23 |      55.74 ± 0.62 |       82.09 ± 0.40 |
| prism-flatten   |     70.33 ± 1.45 |      90.12 ± 0.51 |      54.77 ± 1.06 |       81.15 ± 2.44 |
| prism-fourier   |     70.34 ± 1.63 |      89.71 ± 0.41 |      52.82 ± 3.12 |       82.13 ± 1.25 |

On the dense scratch model, critical-grid Muon improved mean accuracy by 2.70 percentage points over grouped flattening.
Flattened Muon reached 55% validation accuracy sooner in training time (median 0.223 s versus 0.268 s), with 100-step
evaluation intervals. All three seeds reached this target for both geometries. On the depthwise scratch model, Fourier
NorMuon improved mean accuracy by 2.42 points over flattened NorMuon. PRISM's preferred geometry varied by workload. The
measurements cover short classification and transfer runs on these two small architectures. Eleven of the 32
method/task/architecture combinations selected the largest LR tested.

The trial file includes both learning-rate grids, all evaluations and per-trial throughput, memory, selected LR and time
to target. Filter to `stage=evaluation` and `selected_lr=True` to reproduce the table. Compile times can include
persistent JAX cache hits. Trials shared the host with other GPU jobs. [Trial measurements](convolution_trials.csv)

For an explicitly channel-sharded 256-by-64-by-3-by-3 kernel with four groups, the four-H100 measurements were:

| Method  | Geometry | Median update (ms) | Logical state (KiB) | XLA temporary (MiB/device) | Max allocator peak (MiB/device) |
| ------- | -------- | -----------------: | ------------------: | -------------------------: | ------------------------------: |
| Muon    | Flatten  |              0.349 |               576.0 |                       0.67 |                           129.3 |
| Muon    | Fourier  |              0.484 |               576.0 |                      33.69 |                           145.5 |
| NorMuon | Flatten  |              0.337 |               577.0 |                       0.53 |                           129.2 |
| NorMuon | Fourier  |              0.494 |               577.0 |                      33.69 |                           145.4 |
| PRISM   | Flatten  |              0.454 |               576.0 |                       1.69 |                           131.9 |
| PRISM   | Fourier  |              0.563 |               576.0 |                      35.01 |                           145.4 |

The compiled single-device Fourier Muon update requested a 32 MiB cuBLASLt workspace for complex matrix products. The
direct short-kernel DFT reduced four-device Muon update time from 0.564 ms to 0.484 ms relative to `rfftn` on the same
critical grid. Single-device time fell from 0.266 ms to 0.205 ms. The cuBLAS workspace remained. The file includes both
transform implementations, both mesh sizes and collective instruction counts.
[Kernel sharding measurements](convolution_sharding.csv)

The earlier Dion3 measurements above used standard Newton–Schulz. The accelerated backend measurements below record both
latency and temporary storage.

## Hyperball and learned row gains

`hyperball.py` compares the Track 3 matrix recipes and an experimental row-sphere decoder on the same tokens. The
two-block causal Transformer uses four attention heads, BF16 forward operations, sinusoidal positions and FP32
parameters by default. The row-gain arm factors each hidden matrix into unit output rows and trainable gains. It uses a
whole-matrix Muon direction, subtracts its radial component per row, and applies the exact scalar polar retraction. The
gains receive auxiliary Adam updates. This initializes the effective matrix identically across arms. Pass
`--storage bf16` to measure direct BF16 updates with deterministic parameter rounding.

Run each seed and optimizer in a fresh process for comparable allocator peak memory. The final 10% of the corpus is held
out, and every arm evaluates the same 16 held-out batches. Throughput excludes compilation and validation and includes
training batch transfers. Device memory is the maximum allocator high-water mark over local GPUs, including
initialization and warm-up. Optimizer-state bytes are logical bytes counted once across replicas.

```bash
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt -o /tmp/shakespeare.txt
for seed in 0 1 2; do
    for method in adam muon normuon row-gain; do
        XLA_PYTHON_CLIENT_PREALLOCATE=false python benchmarks/finetuning/hyperball.py \
            /tmp/shakespeare.txt --method "$method" --seed "$seed" --batch 64 --width 128 --length 64 --steps 150
    done
done
python benchmarks/finetuning/hyperball_reductions.py --count 16 --width 256
```

The reduction microbenchmark compares independent `psum` operations with packing only local sums into a vector. Both
paths perform the two successive normalizations and check agreement of the resulting weights.

Eight H100 SXM GPUs, JAX 0.11.1 and 614,400 training tokens per run gave these results. Loss is held-out cross-entropy
in nats, reported as mean ± sample standard deviation over three seeds. Throughput is the median run.

| Hidden matrix update          | Validation loss |  Tokens/s | State bytes | Peak MiB/device |
| ----------------------------- | --------------: | --------: | ----------: | --------------: |
| Track 3 AdamH                 | 2.5810 ± 0.0245 | 1,376,291 |   2,621,508 |          210.50 |
| Track 3 MuonH                 | 2.0967 ± 0.0208 |   923,106 |   1,572,932 |          210.50 |
| Track 3 NorMuonH              | 2.0902 ± 0.0104 |   818,084 |   1,581,124 |          210.50 |
| Row sphere with learned gains | 2.0616 ± 0.0050 | 1,101,383 |   1,587,228 |          210.50 |

These runs compare complete recipes at a common learning rate of 0.018. The row-gain arm uses five Muon iterations and
the two Track 3 Muon variants use twelve. Direct BF16 AdamH finished at 2.5599 on seed zero, compared with 2.5962 for
FP32 storage. The loss ranking describes this decoder and token budget. [Individual trials](hyperball_trials.csv)

Packing the two successive rounds of local statistics across 16 matrices took 0.864 ms at width 256 and 0.922 ms at
width 1024. Independent reductions took 0.950 and 0.995 ms respectively. The width-1024 executable requested 1,408
temporary bytes per GPU for packing and 10,368 for independent reductions.

## Dion3 fractional updates and Gram Newton–Schulz

`dion3.py` times the full compiled optimizer update with fixed FP32 gradients and weights. Each row uses one H100 SXM,
five warmups and the median of 100 synchronized calls. Temporary storage is the compiled XLA executable's per-device
allocation. Pass `--case gram-symmetric` (or another named backend) in a fresh process to record the GPU allocator
high-water mark, including compilation and warmup. State size, selected fraction, dtype and emitted symmetric
custom-call count are in the [raw trials](dion3_trials.csv).

```bash
python benchmarks/finetuning/dion3.py --rows 2048 --columns 4096 --fraction 0.25 --polar-dtype float16 --repeats 100
```

| Matrix      | Fraction | Polar   | Standard dense ms / MiB | Gram dense ms / MiB | Gram symmetric ms / MiB |
| ----------- | -------: | ------- | ----------------------: | ------------------: | ----------------------: |
| 1024 × 2048 |     0.25 | FLOAT32 |           0.356 / 36.01 |       0.307 / 38.01 |            0.333 / 4.25 |
| 2048 × 4096 |     0.25 | FLOAT32 |           0.892 / 25.01 |       0.696 / 25.01 |           0.648 / 25.01 |
| 2048 × 4096 |     0.25 | FLOAT16 |           0.481 / 12.51 |       0.392 / 16.01 |           0.354 / 12.01 |
| 4096 × 8192 |     0.25 | FLOAT16 |           1.083 / 82.02 |       0.855 / 64.02 |           1.068 / 48.02 |
| 1024 × 2048 |      1.0 | FLOAT16 |           0.374 / 44.00 |       0.438 / 48.00 |           0.476 / 14.00 |

All eligible rectangular Gram runs emitted 16 triangular GEMMs. At 4096 × 8192 in FP16 the dense Gram backend had the
lowest median latency. The symmetric backend used 16 MiB less temporary storage with identical persistent state. In
separate fresh processes with preallocation disabled, the allocator high-water mark was 768 MiB for dense Gram and
688.05 MiB for symmetric Gram. The isolated timings were 0.839 ms and 1.058 ms, respectively.

On four H100s, row-sharded and column-sharded 512 × 384 BF16 weights matched the selected rows of a single-device
reference across three changing gradients, with FP32 and FP16 polynomial storage. The global update preserved weight
placement. Independent 512 × 320 matrices mapped across four GPUs dispatched the triangular kernel locally and matched
the dense update. Eight-H100 runs on JAX 0.11.1 and 0.12.1 covered automatically sharded inputs outside an active mesh
context, manual per-device kernels, ragged and diagonal tiles, and the pinned optimizer traces.

A separate single-seed training check used the same two-block byte decoder at width 512, BF16 forward operations, FP32
weights, 100 updates of 16 × 32 tokens, fraction 0.5 and hidden-matrix LR 0.01. Embeddings and the output head used Adam
at 0.001. Held-out loss started at 6.0013. It reached 2.7947 and 2.7895 for FP32 Gram with symmetric and dense products,
and 2.7878 and 2.7884 for FP16. The symmetric training executables contained 180 triangular custom calls. This short run
checks training behavior with the kernels active. The paper's large-model accuracy claims require a different training
budget.

## Dense four-microbatch windows on H100

The following measurements time an optimizer update and parameter application on one H100 SXM with fixed BF16 gradients
and FP32 weights. Each row gives the median of two order-reversed trials on the same GPU. Each fresh process warmed up
for 32 microsteps, then timed 32 complete windows with donated state, synchronous execution and GPU preallocation
disabled. Times include all four microsteps. Allocator peaks include compilation and warmup. JAX was 0.11.2 and Optax
was 0.2.8.

| Optimizer                 | Matrix count × width | Earlier ms | Updated ms | Earlier peak MiB | Updated peak MiB |
| ------------------------- | -------------------- | ---------: | ---------: | ---------------: | ---------------: |
| AdamW                     | 8 × 512              |      2.454 |      1.677 |            142.0 |             94.0 |
| AdamW8                    | 8 × 512              |     10.818 |      5.031 |            141.0 |             93.0 |
| Adafactor                 | 8 × 512              |      3.988 |      2.558 |            169.6 |            137.1 |
| APOLLO                    | 8 × 512              |      2.886 |      2.560 |            153.4 |            138.7 |
| Muon                      | 2 × 128              |      1.641 |      1.114 |            256.5 |            160.6 |
| Dion                      | 2 × 128              |      2.988 |      1.587 |            176.5 |            144.8 |
| GaLore                    | 2 × 128              |      1.129 |      1.011 |            256.5 |            256.4 |
| SOAP                      | 2 × 128              |      1.572 |      1.171 |            209.2 |            146.7 |
| Shampoo                   | 2 × 128              |      3.688 |      1.752 |            177.1 |            129.3 |
| Kron                      | 2 × 128              |      1.520 |      1.219 |            144.8 |            144.8 |
| Schedule-Free with Polyak | 2 × 128              |      1.594 |      1.672 |              0.9 |              0.8 |

For 20 square FP32 matrices of width 1,024 plus biases, AdamW took 7.21–7.38 ms per window before the change and
4.04–4.09 ms afterward. The final parameter checksum agreed. Peak allocation fell from 480.4 to 452.4 MiB and the
compiled executable's temporary allocation fell from 36.0 to 0.036 MiB. Persistent state occupied 240.2 MiB in both
versions.

A 12-block Meristax ViT on two H100s provides a separate end-to-end comparison. With BF16 compute, Fashion-MNIST inputs,
and four microbatches of 16, the parent and updated versions reached 718–734 and 651–693 images/s for full training,
1,328–1,396 and 1,054–1,202 for a frozen backbone, and 532–718 and 584–659 for LoRA. The worst-device peaks were 1,822,
192 and 1,595 MiB respectively for both versions. With batches already on the devices, the respective ranges were
736–766 and 746–755, 1,490–1,557 and 1,490–1,522, and 750–776 and 699–702 images/s. These are two short trials per
configuration. Optimizer-only savings did not yield higher throughput throughout the training loop.

## Split BF16 masters and state codecs on H100

A 12-block Meristax `VisionTransformer` (`img_size=64`, `patch_size=8`, `dim=256`, `depths=[12]`, `num_heads=4`,
`9,546,245` trainable parameters) was transfer fine-tuned on CIFAR-10 classes 5–9 for 1,500 updates at batch size 128
from a shared 1,000-step FP32 source checkpoint trained on classes 0–4 (70.04% validation, 70.48% held-out test;
CIFAR-10 Parquet revision `0b2714987fa478483af9968de7c934580d0bb9a2`). Each arm ran five paired seeds (`0..4`) in
isolated fresh processes with `XLA_PYTHON_CLIENT_PREALLOCATE=false` on single 80 GB H100 SXM GPUs using JAX 0.12.1,
Optax 0.2.9 and NVIDIA driver 570.211.01. Accuracy is mean ± sample standard deviation in percent; zero updates were
skipped and all five `codec_state_health` indicators were `0.0` across all 35 runs.

| Storage & moment configuration        | Val visible (%) | Val reconstructed (%) | Test visible (%) |        Val loss | B/param | Peak MiB | Median ms | Images/s |
| ------------------------------------- | --------------: | --------------------: | ---------------: | --------------: | ------: | -------: | --------: | -------: |
| FP32 masters + FP32 moments           |    82.76 ± 0.35 |          82.76 ± 0.36 |     81.96 ± 0.30 | 0.4820 ± 0.0071 |   14.01 |  2,078.0 |     13.36 |  7,773.5 |
| Master-free BF16 (stochastic)         |    82.64 ± 0.53 |          82.64 ± 0.53 |     81.97 ± 0.23 | 0.4814 ± 0.0066 |    6.01 |  1,987.2 |     13.94 |  7,653.5 |
| Master-free BF16 (nearest, control)   |    80.58 ± 0.26 |          80.58 ± 0.26 |     79.38 ± 0.12 | 0.5328 ± 0.0051 |    6.01 |  1,987.5 |     13.56 |  8,038.9 |
| Split BF16 (nearest) + Companded      |    82.70 ± 0.34 |          82.78 ± 0.34 |     82.04 ± 0.31 | 0.4800 ± 0.0066 |    5.20 |  1,998.5 |     13.81 |  7,488.9 |
| Split BF16 (stochastic) + Companded   |    82.76 ± 0.37 |          82.78 ± 0.35 |     82.01 ± 0.28 | 0.4800 ± 0.0067 |    5.20 |  1,998.5 |     14.03 |  7,241.1 |
| Split BF16 (nearest) + SplitCodec     |    82.72 ± 0.44 |          82.74 ± 0.43 |     82.04 ± 0.29 | 0.4819 ± 0.0071 |    9.03 |  2,033.3 |     13.77 |  7,557.6 |
| Split BF16 (nearest) + Blockwise8 dyn |    82.54 ± 0.41 |          82.55 ± 0.39 |     81.83 ± 0.33 | 0.4828 ± 0.0065 |    5.08 |  1,996.7 |     14.11 |  7,413.8 |

Default `bf16_split_master_precision()` + `CompandedCodec` reduced resident parameter-plus-state storage by 62.9%
(127.53 to 47.31 MiB) and lowered end-to-end allocator peak HBM by 79.5 MiB relative to FP32 masters while staying
within -0.056 pp visible (+0.020 pp reconstructed, +0.080 pp held-out test) of FP32 masters and outperforming
master-free BF16 stochastic rounding (+0.064 pp).

On synthetic gradient-only ViT-Base (`86.4M` params, `9 MiB` max FP32 leaf) on one H100 SXM, every tested mode emitted
zero top-level `jax.lax.cond`, and 50-step `make_finetune_update_step` median latencies with default XLA flags versus
`--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN` showed no CUDA-graph capture stall
(`4.42 / 4.51 ms` for FP32 masters, `4.94 / 4.87 ms` for split BF16 + BF16 moments, `5.63 / 5.75 ms` for split BF16 +
`CompandedCodec`, `5.33 / 5.24 ms` for split BF16 + `SplitCodec`, and `5.66 / 5.83 ms` for split BF16 +
`Blockwise8Codec`). Across synthetic `mlp_16x1024`, `mlp_16x2048` and `vit_base` (`bfloat16` and `float32` gradients),
`master_params="split"` (`0.00–0.01x`), `CompandedCodec` (`+0.03–0.63x` paired-delta; `0.07–1.78x` donated `opt_step`)
and `Blockwise8Codec(quantizer="symmetric_int8", stochastic_rounding=False)` (`0.00–0.88x`) stayed below
`2.0 * max_leaf_fp32_bytes` across every step form, while `SplitCodec` stayed at `0.00–0.01x` on donated `opt_step` and
`make_master_update_step` (with XLA's unpressured 80 GB H100 scheduler overlapping multi-leaf intermediates across
`make_finetune_update_step` rollback when total working memory is under 1.3% of HBM). On four H100s over NVLink,
`jax.jit(tx.init)` passed 20/20 compiled factor-placement checks across `auto`/`explicit` 1D and 2×2 meshes, and GSPMD,
`shard_map` and 4→2 / 4→1 cross-mesh array-checkpoint restores matched within `4.08e-6`.
