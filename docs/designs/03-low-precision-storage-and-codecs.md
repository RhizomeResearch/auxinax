# Low-Precision Storage and State Codecs

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-15

______________________________________________________________________

## Overview

Auxinax Spec `01` ([01-quantization-routing-and-steps.md](01-quantization-routing-and-steps.md)) and Spec `02`
([02-qat-recipes-cautious-adamw-and-dynamic-projection.md](02-qat-recipes-cautious-adamw-and-dynamic-projection.md))
shipped zero-optional-dependency quantization routing, QAT/`E2E-QP` recipes, `C-AdamW`, dynamic `frozen`-threaded
feasibility projection, and 0-child PyTree checkpointing.

This specification (`03-low-precision-storage-and-codecs.md`, referred to as Spec `03`) defines the unified
low-precision parameter and optimizer-state storage layer for Auxinax `3.0.0`. Because `auxinax 3.0.0` is unreleased on
PyPI, Spec `03` establishes an explicit pre-PyPI `3.0.0` checkpoint-continuation reset: retaining `SCHEMA_VERSION = 1`
(`array_storage._VERSION = 1`), removing internal Rollfast `1.x` and pre-PyPI `2.x` manifest and checkpoint backfill
shims (updating the [stability policy](../reference/stability.md#checkpoints),
[checkpoint compatibility](../reference/compatibility.md#choosing-a-checkpoint-reader),
[3.0.0 release notes](../dev/releases/3.0.0.md), and Specs `01`/`02` in lockstep while keeping
`tests/compat/public_api_v2.json` for historical API diffing), and unifying low-precision state and master-weight
storage across two audiences:

- **Tier 1 (Engineers using `auxinax.finetune`):** One-line low-memory parameter and moment policies—3-byte `bf16+int8`
  split master weights (`PrecisionConfig(master_params="split")` / `bf16_split_master_precision()`) and 1.0625-byte
  companded 8-bit EMA moments (`StateQuantizationConfig(enabled=True)`)—integrated across step builders, `SAM`/`ASAM`,
  `EMA`/`SWA`, array checkpoints, memory diagnostics, and atomic host offload without rewriting optimizer names or
  fragmenting configuration.
- **Tier 2 (Researchers using `auxinax.optim` and optional `auxinax.integrations.lignax`):** An immutable `StateCodec`
  and flat-buffer `EncodedStateLeaf` interface accepted via `mu_dtype` across standalone optimizers and wrappers (and
  via `StateQuantizationConfig(codec=...)` in fine-tuning plans), supporting `CompandedCodec` (1.0625 B/elem),
  HeavyBall-style 24-bit elementwise `SplitCodec` (3 B/elem), `Blockwise8Codec` (replacing `QuantizedBlocks`), custom
  user codecs, and lazy `LignaxQSpecCodec` (`FP8`/`MXFP8`/`NVFP4`/`NF4`) without modifying `lignax v0.3.0` or adding
  `lignax` to Auxinax's base import path.

### Cross-Library Ownership and Glossary

| Term / Symbol                                                                                                | Owner                           | Role                                                                                                                                                                                                                                             |
| :----------------------------------------------------------------------------------------------------------- | :------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Format` / `Encoding` / `QSpec` / `QArray` / `FakeQuantized` / `quantize` / `tree_nbytes` / `roles`          | `lignax` (`>=0.3.0`, unchanged) | Shared quantization grids, sub-byte packing, QAT `FakeQuantized(weight, quantizer)` latent wrappers, and model hygiene consumed by both `meristax` and `auxinax`. Zero changes required in `lignax v0.3.0` for Spec `03`.                        |
| `meristax` / `FineTunePlan` tags (`"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`) | `meristax`                      | Sibling Equinox model and fine-tuning plan library emitting parameter tags that separate QAT latent weights (which reject split masters) and learned quantizer scales/zero-points (forced FP32) from unquantized BF16 weights and LoRA adapters. |
| `_storage.py` (`_stochastic_round_bf16`, `_store_float_leaf`, `split_bf16_int8_*`)                           | `auxinax` (private)             | Shared leaf-level BF16 stochastic rounding, float-leaf storage, and FTZ/DAZ-safe integer-ALU `uint32` `bf16+int8` ULP split encode/decode primitives (ECC: error-compensation code residuals). Zero `lignax` imports.                            |
| `StateCodec` / `PairedStateCodec` / `EncodedStateLeaf` / `tree_state_nbytes`                                 | `auxinax.optim.codecs`          | Public immutable codec interface and flat-buffer PyTree container (`buffers: tuple[jax.Array, ...]`, `codec_id`, `role`, `logical_shape`, `metadata_items`, `nbytes`, JSON-canonical `metadata()`) with no mutable global registry.              |
| `CompandedCodec` / `SplitCodec` / `Blockwise8Codec`                                                          | `auxinax.optim.codecs`          | First-party codecs: FlashOptim `G = 32` companded 8-bit EMA moments, HeavyBall/FlashOptim 24-bit `bf16+int8` elementwise ECC moments, and BitsAndBytes `G = 2048` blockwise 8-bit moments (`adamw8`).                                            |
| `_FactorizedAdamWState` / `use_magma`                                                                        | `auxinax.finetune` / `optim`    | `_FactorizedAdamWState` is Auxinax's single-tree per-leaf-masked AdamW compiler fast path avoiding `MultiTransformState`. `use_magma` enables momentum-gradient cosine-agreement damping, which requires unencoded FP32 `mu`.                    |
| `_MasterStoragePolicy` / `bf16_split_master_precision` / `split_bf16_params` / `reconstruct_split_params`    | `auxinax.finetune`              | Unified master-weight storage policy covering `none`, `full_fp32`, and `split_bf16_int8` (2 B visible BF16 + 1 B `int8` residual in `FineTuneStepState.master_params`) with FP32 split/reconstruct utilities.                                    |
| `LignaxQSpecCodec`                                                                                           | `auxinax.integrations.lignax`   | Sole lazy PEP 562 `lignax`-importing bridge wrapping `lignax.quantize` / `QArray.dequantize` / `QSpec.to_dict()` into `StateCodec` + flat `EncodedStateLeaf.buffers` for researcher `FP8`/`MXFP8`/`NVFP4`/`NF4` moments.                         |
| `FlashOptim` / `HeavyBall` / `8-bit Optimizers`                                                              | References                      | FlashOptim (`arXiv:2602.23349`, `databricks/flashoptim@43548cee`: companded `G = 32` moments & 24-bit ULP split); HeavyBall (`HomebrewML/HeavyBall@44b4bb46`: `bf16+8` ECC); Dettmers et al. (`arXiv:2110.02861`).                               |

## The Problem

The following six issues motivated the storage and codec redesign. They include limitations of the previous AdamW8
implementation. The [implementation contracts](#implementation-contracts) describe the current behavior.

1. **Standard mixed-precision storage consumes 14 B/param while existing low-precision options leave an accuracy or
   family gap:** Standard BF16 AdamW with FP32 masters and FP32 moments holds 2 B visible BF16 + 4 B FP32 master + 8 B
   FP32 moments = **14 B/param** (~98 GB on a 7B model before gradients and activations). Master-free BF16 stochastic
   rounding drops parameter storage to 2 B/param, but limits weights to 7 mantissa bits (sensitive to small learning
   rates). Split storage retains a signed, quantized residual for smaller updates. Pairing it with two 1.0625-byte
   companded moments lowers storage on eligible leaves from **14 to 5.125 B/param**. The 24 bits count the BF16 high
   half plus the residual byte. Encoding is lossy. Use a separate FP32 master for exact FP32 storage. Stochastic modes
   can replay from checkpointed keys on a matching execution layout.

1. **Whole-tree FP32 barriers and split-master invariants create HBM spikes and silent numerical bugs if wired
   naively:**

   - Cross-leaf barriers (`use_magma=True`, `adam8.py`'s `jnp.searchsorted` / `reshape(-1)`, unconsumed full-tree FP32
     `mu` retention on matrix transforms that do not read raw `mu`, and post-candidate `_tree_all_finite` /
     `_select_tree` rollback in `_commit_update` which holds both old and candidate encoded state live across all leaves
     regardless of `gradient_policy.nonfinite`) inflate peak HBM and make raw `temp_size_in_bytes` impossible to
     interpret without a paired baseline delta or an unguarded step check.
   - Storing 1 B `int8` residuals (`None` on `>= float32` leaves) directly inside `FineTuneStepState.master_params`
     breaks `init_finetune_step_state` (which passes `master_params` to `bundle.init`), `_check_master_params`, both
     composite (`make_finetune_update_step`, `make_finetune_sam_step`) and standalone (`make_master_update_step`,
     `make_loss_scaled_master_update_step`, `make_stateful_loss_scaled_master_update_step`, `make_stateful_sam_step`)
     master step builders, `serialization.py` (which only enforces `master_params` for `master_params="always"`),
     `PrecisionReport` / `diagnostics.py` byte counts (4x over-report), and decoupled weight decay / `EMA` / `SWA`
     updates across all plan optimizer families unless reconstructed to 24-bit weights inside the optimizer update path.
   - Applying `bf16+int8` split storage to BF16 QAT latent weights (`FakeQuantized`) feeds 7-mantissa-bit visible
     weights into `>= 6-bit` forward quantizers, causing quantization-bin aliasing.

1. **Tensor flattening and `axis=-1` assumptions break ND GSPMD sharding, ConvNets, and cross-mesh checkpoints:**
   Flattening tensors via `reshape(-1)` triggers cross-device GSPMD All-Gathers on ND-sharded matrices; hardcoding
   `axis=-1` fails on `Conv2d` `(out, in, 3, 3)` kernels (causing `32/3 ≈ 10.7x` padding inflation on `3x3` kernels or
   fallback to `fallback_dtype` on spatial convolution kernels whose trailing dimension is not divisible by 32); and
   choosing the grouping axis or padding from runtime *local shard extent* breaks `array_storage.py`'s cross-mesh
   checkpoint restore guarantee, causes `jax.eval_shape` estimates to disagree with compiled `tx.init`, and straddles
   shard boundaries whenever `local_extent % 32 != 0`.

1. **Fragmented configuration, scattered BF16 branches, and broken `QuantizedBlocks` persistence/offload plumbing:**

   - Six separate `if dtype == jnp.bfloat16` stochastic-rounding store branches sit scattered across `utils.py`,
     `adam.py`, `_matrix_runtime.py`, `psgd.py`, `pion.py`, and `schedulefree.py`.
   - `StateQuantizationConfig` hardcodes AdamW8-specific flat knobs (`bits=8`, `block_size=2048`, `scale_dtype=float32`,
     bitsandbytes codebook IDs), collides with `bf16_master_free_precision()`
     (`precision.moment_dtype != fallback_dtype`), and triggers a rewrite `optimizer.name = "adamw8"` inside
     `compile_optimizer` that breaks `C-AdamW` (`caution=True`), non-AdamW families, and single-tree
     `_FactorizedAdamWState`.
   - `offload.py` flattens `QuantizedBlocks` down to raw arrays (splitting small scale tensors from value buffers across
     `min_bytes` thresholds), `diagnostics._summarize_leaf` checks placement only on `.values` (hiding accidentally
     replicated scales), `_checkpoint_tree.py` discards PyTree `aux_data`, `match_tree_schema` fails on JSON
     `tuple -> list` round-trips, and `array_storage.py:_schema_without_scalar_values` strips **every** dict key named
     `"value"` anywhere inside `state_schema`.

1. **High researcher friction and integration pitfalls when experimenting with `lignax.QSpec` optimizer moments:**
   Writing an ad-hoc `lignax.quantize` moment wrapper hits `Block(-1, 32)`/`Block(-1, 16)` crashes on 1D biases and
   `Conv2d` kernels, step-0 corruption on `CodebookFormat` (`NF4` code `0` represents `-1.0`, while `0.0` is code `7`),
   deferred checkpoint crashes on non-serializable custom estimators, silent non-finite clamping (`float8_e8m0fnu`
   clamping `+inf` to `0xFE`, `fp8_e4m3fn`/`fp4_e2m1fn` clamping `±inf`), nested `QArray` PyTree leakage into Auxinax
   state walkers, missing PRNG key plumbing for `rounding="stochastic"`, and different counts for host and device
   storage of native 4-bit arrays.

1. **Pre-PyPI `1.x`/`2.x` checkpoint-continuation shims carry dead complexity into the `3.0.0` baseline:** More than a
   dozen internal Rollfast `1.x` and pre-PyPI `2.x` manifest backfills, duplicate manifest alias keys, and
   `QuantizedBlocks` special cases remain in `serialization.py`, `_checkpoint_tree.py`, and `config.py`.

## Goals

- **Zero base-dependency regression and zero `lignax v0.3.0` edits:** Keep `import auxinax` and
  `import auxinax.finetune` dependent strictly on `jax` and `optax`, require zero modifications to `../lignax`, and
  isolate all `lignax` imports behind lazy PEP 562 `auxinax.integrations.lignax`.
- **Reset `SCHEMA_VERSION = 1` baseline for `3.0.0`:** Retain `SCHEMA_VERSION = 1` (`array_storage._VERSION = 1`),
  remove pre-PyPI `1.x`/`2.x` manifest/checkpoint backfill shims and duplicate alias keys while preserving active `3.0`
  named-field dataclass schemas, fix scalar-only `"value"` stripping in array checkpoints, and synchronize stability,
  compatibility, and companion specs.
- **Unified leaf storage and immutable flat-buffer state codecs:** Consolidate BF16 stochastic rounding, float-leaf
  storage, and FTZ/DAZ-safe `uint32` `bf16+int8` split encode/decode into one private module; ship immutable
  `StateCodec`, `PairedStateCodec`, and flat-buffer `EncodedStateLeaf` replacing `QuantizedBlocks`; collapse
  `scale_by_adam8` into per-leaf-masked `scale_by_adam` (adding `caution` and `partition_axis_names` to `adamw8` while
  retaining `_FactorizedAdamWState`); and integrate `EncodedStateLeaf` atomically across checkpoints, traced memory
  estimation, state diagnostics, staged migration, and host offload.
- **First-party `CompandedCodec`, `SplitCodec`, and `Blockwise8Codec` with consistent Tier-1/Tier-2 ergonomics:** Ship
  mesh-invariant, zero-padding `CompandedCodec` (`G = 32`, BF16 scale, signed softsign `int8` `mu`, `sqrt` `uint8`
  `nu`), 24-bit elementwise `SplitCodec`, and zero-gather algebraic `Blockwise8Codec`; expose them via widened
  standalone `mu_dtype` and refactored codec-first `StateQuantizationConfig(enabled, codec, keep_fp32_tags)` without
  mutating `optimizer.name = "adamw8"` and while forcing `QUANT_PARAM_TERMS` moments to FP32 unconditionally.
- **3-byte `bf16+int8` split master parameters with universal 24-bit decay and `EMA`/`SWA`:** Ship
  `PrecisionConfig(master_params="split")` (supporting both deterministic `"nearest"` FlashOptim and `"stochastic"`
  HeavyBall residual rounding), `bf16_split_master_precision`, `split_bf16_params`, `reconstruct_split_params`, and
  `OptimizerBundle.apply_split_updates`, providing 24-bit parameter reconstruction across all supported fine-tuning
  optimizer families, `EMA`/`SWA`, and `SAM`/`ASAM` while failing fast on unsupported transforms and BF16 QAT latents.
- **Lazy `LignaxQSpecCodec` for researcher quantization experiments:** Package `QSpec` validation, `NF4` zero-code
  initialization, `zero_point` and E8M0 scale initialization, non-finite scale poisoning, PRNG forwarding, optional
  4-bit bit-packing, and flat `EncodedStateLeaf.buffers` storage behind `auxinax.integrations.lignax`.
- **Reference-grounded numerical parity and hardware ship gates:** Pin CPU reference traces in `tests/reference/`
  against `HomebrewML/HeavyBall@44b4bb46` and `databricks/flashoptim@43548cee`, and verify paired-delta transient HBM,
  unguarded single-pass transient HBM, zero top-level `jax.lax.cond`, and multi-seed ViT fine-tuning validation accuracy
  on GPU, qualifying `"companded"` as `StateQuantizationConfig.codec`'s default for `3.0.0`.

## Non-Goals

- **Upstream changes or base Lignax dependency.** The codec uses the public Lignax 0.3 API. Install Lignax separately
  for this integration. The base package depends only on JAX and Optax.
- **Speculative latent-free quantized-grid parameter-update hooks:** Direct latent-free integer/float grid parameter
  updates (`lignax.grids(model)`) wait until `lignax` defines its dynamic-`frozen` grid API.
- **Retrofitting codecs onto non-EMA/factored/paired or incompatible state:** `shampoo`, `adafactor`, `lora_fa`,
  `lora_pro`, `dion`/`dion2`/`dion3`, `soap`, `ScheduleFreeState.z`, `SodaState.z0` (which stays in plain float
  `state_dtype`), `QUANT_PARAM_TERMS`, complex parameters, and `use_magma=True` remain on plain float moments in `3.0.0`
  (failing fast when given an incompatible `StateCodec`).
- **Pre-PyPI `1.x`/`2.x` checkpoint continuation:** Internal Rollfast `1.x` and pre-PyPI `2.x` checkpoint/manifest
  backfill shims are removed under the `3.0.0` `SCHEMA_VERSION = 1` reset rather than carried forward.
- **Distributed FP8/FP4 gradient compression and delayed scaling.** Communication codecs and delayed FP8 `amax` buffers
  are outside the optimizer storage codecs. The
  [experimental Auxinax step](01-quantization-routing-and-steps.md#53-observing-both-sides-of-differentiation) manages
  history for observations supplied by Lignax.
- **Gating researcher `LignaxQSpecCodec` configs on the `<= 2.0x` HBM ceiling or shipping Pallas CUDA kernels by
  default:** Arbitrary `QSpec`s are exempt from the fused HBM ship gate; custom Pallas CUDA kernels are only considered
  if XLA fails the paired-delta HBM gate after removing whole-tree Python/HLO barriers.

## Open Questions

None. Resolved architectural decisions are documented in [Technical Plan (Architecture)](#technical-plan-architecture)
and [Alternatives Considered](#alternatives-considered).

## Critical User Journeys (CUJs)

### CUJ 1: Tier-1 Engineer Fine-Tuning a BF16 ViT or QLoRA Model at ~5.125 B/param With `EMA`, Checkpoints, and Atomic Offload

- **Given**: A Meristax BF16 ViT full-fine-tuning plan or a QLoRA plan (frozen `QArray` base weights + trainable BF16
  `lora_A`/`lora_B` adapters initialized with `lora_B = 0`). The engineer compiles
  `compile_optimizer(plan, recipe=full_ft_adamw(total_steps=1000), optimizer=OptimizerConfig(name="adamw", caution=True), precision=bf16_split_master_precision(), state_quantization=StateQuantizationConfig(enabled=True), ema=EMAConfig(enabled=True, state_dtype=jnp.bfloat16))`
  (or initializes from FP32 pretrained weights via
  `visible, residuals = split_bf16_params(fp32_trainable, template=plan.trainable)` passed into
  `init_finetune_step_state(bundle, visible, master_params=residuals)`).
- **When**: The engineer runs `make_finetune_update_step(loss_fn, bundle)` (or `make_finetune_sam_step`) under
  `jax.jit(..., donate_argnums=(0, 1))` on a 4-device mesh, saves an array checkpoint with
  `save_array_state_checkpoint`, restores it onto a 2-device mesh template, offloads and restores optimizer state with
  `offload_optimizer_state` / `restore_offloaded_optimizer_state`, and calls
  `reconstruct_split_params(visible, step_state.master_params)` at the end of training.
- **Then**:
  - `bundle.init(visible)` initializes single-tree `_FactorizedAdamWState` with `CompandedCodec` (`G = 32`, BF16 scales)
    on eligible leaves and FP32 on biases/norms/`< 4096` leaves; `FineTuneStepState.master_params` holds 1 B `int8`
    residuals on BF16 leaves and `None` on `>= float32` leaves (`PrecisionReport.mode == "master_split_bf16"`). Total
    parameter-plus-moment storage is **~5.125 B/param** (plus `+2 B/param` = **~7.125 B/param** with BF16 `EMA`, or
    `+4 B/param` = **~9.125 B/param** with default FP32 `EMA`).
  - `lora_B = 0` accumulates sub-BF16 initial updates without FTZ/DAZ `NaN`s, step-0 and per-step `EMA` average 24-bit
    reconstructed parameters, paired-delta transient HBM overhead stays `<= 2.0x` largest single leaf FP32 bytes, and
    ViT validation accuracy matches `bf16_mixed_precision()` within run-to-run noise.
  - Cross-mesh checkpoint restore onto 2 devices passes strict `match_tree_schema` (with `EncodedStateLeaf`
    JSON-canonical `metadata()` preserved intact in the manifest hash), `offload_optimizer_state` moves
    `(values, scales)` atomically per leaf and restores per-child shardings, and `reconstruct_split_params` recovers the
    decoded weights in FP32 for export.

### CUJ 2: Fail-Closed Guards on QAT Latents, Incompatible Optimizers, and Quantizer Scale FP32 Protection

- **Given**: Three configurations: (a) a QAT plan with BF16 `"quant.latent"` (`FakeQuantized`) weights paired with
  `bf16_split_master_precision()`; (b) a plan using `Dion3Config()`, `SOAPConfig()`, `ShampooConfig()`, or
  `ScheduleFreeConfig()` paired with incompatible `StateQuantizationConfig` or `master_params="split"` (as well as
  custom step wrappers holding `ScheduleFreeState`, `HyperballState`, `SodaState`, or `ScaleByPionState` under
  `master_params="split"`); and (c) a valid FP32-latent QAT plan with `"quant.scale"` / `"quant.zero_point"` groups and
  `StateQuantizationConfig(enabled=True, codec=CompandedCodec(fallback_dtype=jnp.bfloat16))`.
- **When**: The engineer calls `compile_optimizer(...)` (or builds a split-master step wrapper) on each configuration
  and inspects `bundle.report`.
- **Then**:
  - Configuration (a) raises `ValueError` at compile time naming the offending BF16 QAT latent groups and explaining
    `>= 6-bit` forward grid aliasing (directing the caller to keep QAT latents in FP32 or use `bf16_mixed_precision()`).
  - Configuration (b) raises `ValueError` immediately at compile/init/step-build time naming the unsupported optimizer
    family or `Schedule-Free` / `Pion` / `Hyperball` / `Soda` state restriction—never a late `TypeError` inside
    `canonicalize_dtype` or `jit`.
  - Configuration (c) keeps `"quant.scale"` and `"quant.zero_point"` moments in `jnp.float32` even with a BF16 fallback.
    Inspect the group policy in `OptimizerReport.state_policies` and each leaf's `StateLeafSummary.fallback_reason` in
    the [memory report](../../tests/finetune/test_state_memory_diagnostics.py).

### CUJ 3: Tier-2 Standalone Researcher Composing `CompandedCodec`, `SplitCodec`, and `Blockwise8Codec` Across Optimizers and ConvNets

- **Given**: A standalone JAX/Equinox model containing Linear `(out, in)`, Conv2d `(512, 256, 3, 3)`, depthwise Conv2d
  `(512, 1, 7, 7)`, and 1D bias/norm leaves.
- **When**: The researcher runs `auxinax.muon(lr, mu_dtype=CompandedCodec())`,
  `auxinax.adamw(lr, caution=True, mu_dtype=CompandedCodec())`, `auxinax.adamw8(lr, caution=True)`, and
  `auxinax.optim.galore.galore_adamw(lr, rank=8, mu_dtype=SplitCodec())` across 1-device and 4-device CPU meshes and
  replays pinned `HeavyBall` / `FlashOptim` CPU traces.
- **Then**:
  - `CompandedCodec` selects axis `1` (`in`) on Linear and standard Conv2d, axis `0` (`out`) on depthwise Conv2d, and
    `fallback_dtype` on biases/norms (`size < 4096`) with zero padding, zero cross-rank All-Gathers, identical grouping
    across 1- and 4-device meshes, and `values.shape == param.shape`.
  - `adamw8(lr, caution=True)` runs through unified `scale_by_adam` with `Blockwise8Codec` (zero-gather FP32-exponent
    algebraic encoder) and matches pinned codebook behavior; `galore_adamw(..., mu_dtype=SplitCodec())` uses 24-bit
    elementwise state while `galore_adamw(..., mu_dtype=CompandedCodec())` raises `ValueError`.
  - Standalone `auxinax.muon_hyperball`, `soda_muon`, and `schedule_free_adam` forward `mu_dtype` without breaking
    `tests/compat/test_optimizer_signatures.py`.

### CUJ 4: Researcher Prototyping `MXFP8` and `NF4` Moments via Lazy `auxinax.integrations.lignax.LignaxQSpecCodec`

- **Given**: An environment with `lignax>=0.3.0` installed (and a separate base environment with only `jax` and `optax`
  installed). The researcher builds `codec = LignaxQSpecCodec(mu_spec=lignax.presets.mxfp8, nu_spec=lignax.presets.nf4)`
  (with default `packed=False`, or opt-in `packed=True` for explicit packing in byte lanes) and passes it either to
  `auxinax.adamw(lr, mu_dtype=codec)` or to
  `compile_optimizer(plan, state_quantization=StateQuantizationConfig(enabled=True, codec=codec))`.
- **When**: The researcher imports `auxinax` (and `auxinax.finetune`), initializes and steps the optimizer, inspects
  `optimizer_state_memory_summary` and `bundle.report`, and round-trips an array checkpoint.
- **Then**:
  - In a fresh process, `import auxinax`, `import auxinax.finetune`, `import auxinax.integrations`, and
    `import auxinax.integrations.lignax` keep `"lignax"`, `"meristax"`, and `"equinox"` absent from `sys.modules`;
    calling `LignaxQSpecCodec(...)` without `lignax` installed raises an `ImportError` naming `lignax>=0.3.0,<0.4.0`.
  - `LignaxQSpecCodec.__init__` validates dynamic `AbsMax`/`MinMax` ranges and `QSpec.to_dict()` eagerly; `tx.init`
    initializes `NF4` leaves with zero-code `7` (`0.0`, never `-1.0`) directly from `Encoding.layout` without FP32
    temporaries; leaves smaller than `min_size` and incompatible `Conv2d` trailing axes fall back to `fallback_dtype`
    with explicit `StateLeafSummary.fallback_reason`; `EncodedStateLeaf.buffers` stores flat JAX arrays for logical byte
    accounting (`packed=False` default or `packed=True` opt-in); non-finite inputs poison group scales with `NaN`; and
    restoring an `MXFP8` checkpoint into an `NVFP4` template fails strict schema validation.

## Technical Plan (Architecture)

### Implementation Contracts

The per-directory `EGM.md` contracts document the module signatures, private helpers, error types, and per-package
invariants implementing this specification; this document focuses on cross-cutting architecture, numerical equations,
and behavioral contracts:

- [src/auxinax/EGM.md](../../src/auxinax/EGM.md): `src/auxinax/_storage.py` float-leaf storage and DAZ/FTZ-safe
  `bf16+int8` split primitives, top-level `StateCodec` re-exports, and the base import firewall.
- [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md): `src/auxinax/optim/codecs.py` (`EncodedStateLeaf`,
  `StateCodec`, `PairedStateCodec`, `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `_scale_sharding_like`,
  `_widen_scale_f32`), unified `scale_by_adam(..., leaf_storage=...)`, `adamw8` collapse, and `MomentStorage` routing
  across all standalone optimizers.
- [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md): `mu_dtype: MomentStorage` forwarding on
  `schedule_free_{adam,aurora,prism}` and float-only storage for `ScheduleFreeState.z`.
- [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md): clean `3.0.0` `SCHEMA_VERSION = 1` baseline,
  `master_params="split"` / `_MasterStoragePolicy` / `_with_split_master_params`, codec-first `StateQuantizationConfig`,
  `"encoded_state_leaf"` checkpoints, `codec_state_health`, traced state estimation, atomic host offload, and stage
  migration.
- [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md): lazy PEP 562 `auxinax.integrations` loader
  and `LignaxQSpecCodec` contracts.

All components introduced or modified by Spec `03` obey six hard cross-cutting contracts:

1. **Import firewall and zero `lignax v0.3.0` edits:** `import auxinax`, `import auxinax.finetune`,
   `import auxinax.integrations`, and `import auxinax.integrations.lignax` load neither `lignax`, `meristax`, nor
   `equinox` into `sys.modules`. Only instantiating `LignaxQSpecCodec(...)` imports `lignax` at call time. Zero files in
   `../lignax` are modified.
1. **Pre-PyPI `3.0.0` `SCHEMA_VERSION = 1` baseline:** `SCHEMA_VERSION = 1` (`src/auxinax/finetune/config.py`) and
   `_VERSION = 1` (`src/auxinax/finetune/array_storage.py`) stay at `1`, while internal Rollfast `1.x` and pre-PyPI
   `2.x` manifest backfill shims and duplicate manifest alias keys are removed in one sweep (preserving active `3.0`
   named-field dataclass schemas).
1. **CUDA-graph-safe control flow and per-leaf PRNG fusion:** No top-level `jax.lax.cond` appears in any codec,
   split-master, or step-commit path. A deterministic encoded leaf needs no key. A BF16 fallback can still require
   stochastic rounding. Stochastic paths pre-split PRNG keys once across the leaf list and draw elementwise noise via
   leaf-keyed pure-`uint32` Threefry-2x32 (`_elementwise_threefry_u32` with `AxisType.Explicit` `out_sharding`) so XLA
   GPU fuses each leaf locally without cross-leaf `iota_2x32_shape` horizontal-fusion HBM blowups.
1. **Per-leaf tuple splitting on arbitrary model containers:** Any `jax.tree.map` returning multiple values per leaf
   (such as `(adam_update, next_mu, next_nu)` or `(next_visible, next_residual)`) is unpacked exclusively with
   `auxinax.utils._unzip_leaf_tuple_tree(..., like=<mapped tree>, is_leaf=<same predicate>)`, tested against
   tuple-shaped parameter containers whose length matches the returned arity.
1. **Quantizer-scale FP32 protection (Spec `01` invariant):** Groups matching `QUANT_PARAM_TERMS` (`"quant.scale"`,
   `"quant.zero_point"`) force `jnp.float32` moments unconditionally even when `StateQuantizationConfig` is active or
   `codec.fallback_dtype` is `jnp.bfloat16`.
1. **Non-finite preservation and `while_loop` treedef stability:** Every codec and split primitive preserves `NaN` and
   `±inf` in its floating scale or BF16 payload (never clamping non-finite values into finite integer/BF16 ranges), and
   every `EncodedStateLeaf` normalizes `aux_data` to canonical hashable primitives (`str`, `int`, `bool`, `tuple`) so
   `tx.init` and `tx.update` emit identical `PyTreeDef`s under `jax.lax.while_loop`.

### System Overview and Data Flow

```text
  visible_params (BF16 / FP32)         FineTuneStepState.master_params (int8 residuals | None)
             │                                                │
             ├───────► forward/backward (2 B BF16 only)       │
             │                │                               │
             │             grads                              │
             ▼                ▼                               ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ OptimizerBundle.update(grads, opt_state, visible_params,                │
  │                        master_residuals=residuals, frozen=frozen)       │
  │                                                                         │
  │  1. Outer guard, accumulation, & clip_by_global_norm (3 B/param outside │
  │     accumulate_gradients / flora_multisteps while_loop)                 │
  │                                                                         │
  │  2. Stateless _with_split_master_params intermediary (inside            │
  │     _chain_with_clipping after clipping, and inside wrap_with_averaging)│
  │     pops master_residuals (fail-closed if omitted under "split"),       │
  │     computes pure elementwise w24 = reconstruct_split_params(p, r),     │
  │     passes w24 as params to inner.update (17 of 18 plan families        │
  │     and EMA/SWA receive the decoded weights; zero master_residuals      │
  │     leaked into auxinax.optim or optax.multi_transform)                 │
  │                                                                         │
  │  3. Inner preconditioner (scale_by_adam / FirstMomentRuntime / Matrix): │
  │     per-leaf decode(EncodedStateLeaf) -> FP32 EMA -> encode()           │
  └───────────────────────────┬─────────────────────────────────────────────┘
                              │ updates (delta_f32), candidate_opt_state
                              ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ _MasterStoragePolicy.commit_per_leaf (inside _commit_update / apply_*)  │
  │  per-leaf: w24_next = split_bf16_int8_decode(p_bf16, r_int8) + delta    │
  │  optional FP32 project_params_fn(w24_next, frozen)                      │
  │  (next_bf16, next_int8) = split_bf16_int8_encode(w24_next, sr, key)     │
  │  _commit_update selects (visible, residuals, opt_state)                 │
  └───────────────────────────┬─────────────────────────────────────────────┘
                              ▼
     _checkpoint_tree.py ("encoded_state_leaf")  │  offload.py (atomic leaf,
     array_storage.py (scalar-only value strip)  │  per-child sharding put)
```

### 1. Leaf-Storage Primitives and Half-Shifted ULP Split Math (`src/auxinax/_storage.py`)

See [src/auxinax/EGM.md](../../src/auxinax/EGM.md) for the full helper signatures and invariants.
`src/auxinax/_storage.py` is a private, zero-`lignax`-import module consolidating BF16 stochastic rounding / float-leaf
storage (`_store_float_leaf`, `_stochastic_round_bf16`, `_needs_bf16_stochastic_key`) and half-shifted ULP `bf16+int8`
split encode/decode primitives (`split_bf16_int8_encode`, `split_bf16_int8_decode`, `split_bf16_int8_add_update`).

- **Numerical parity & exact widening:** Designed for parity with `databricks/flashoptim@43548cee` (`_compute_ecc_bits`,
  `_apply_error_correction`) and `HomebrewML/HeavyBall@44b4bb46` (`_ULPState`, `_log_ulp`, `_scale_by_exp2`), verified
  against pinned CPU reference traces in `tests/reference/split_bf16_int8.json`.
- **Encoding near the limits of FP32.** Convert the visible high half to BF16 with nearest rounding. Compute the
  residual in integer units from the FP32 word and the shifted BF16 word, correcting for sign. Multiply by `127 / 32768`
  for the usual half-ULP interval. Use `127 / 65536` when rounding up across an exponent boundary doubles the ULP. The
  smallest normal and its subnormal neighbors have the same spacing. This avoids arithmetic on tiny FP32 residuals that
  hardware could flush to zero.
- **Rounding and decoding.** Deterministic rounding breaks ties away from zero. Stochastic rounding takes
  $\lfloor z\rfloor + \mathbf{1}[u < z - \lfloor z\rfloor]$ with a uniform FP32 draw from the supplied key. Decode with
  integer arithmetic on IEEE-754 sign and magnitude, including subnormal results. The
  [storage tests](../../tests/test_split_storage.py) compare reference traces and bit patterns in eager and compiled
  execution.
- **Zero updates.** Preserve both stored values for a zero delta. A residual of +127 can decode to an exact BF16
  midpoint, where a fresh encoding could choose the adjacent high word. Stochastic residual rounding can also drift on
  re-encoding. When a projection is active, compare the projected candidate to the original reconstructed master so
  genuine constraint corrections still apply.
- **Special values.** Zero round-trips. When the rounded high half is infinite or NaN, retain that sentinel and store a
  zero residual so the finite guard can detect it. A finite FP32 value just above the largest BF16 can still round to a
  finite high half.

### 2. Public Immutable `StateCodec`, `PairedStateCodec`, Flat `EncodedStateLeaf`, and Built-In Codecs (`src/auxinax/optim/codecs.py`)

See [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md) for complete signatures, validation errors, sharding
helpers (`_scale_sharding_like`, `_reshard_for_grouping`, `_widen_scale_f32`), and optimizer-runtime integration.

- **Flat `EncodedStateLeaf` container:** Replaces `QuantizedBlocks` with a single frozen PyTree node
  (`register_pytree_with_keys`) holding strictly flat array children `buffers: tuple[jax.Array, ...]`, static
  JSON-canonical `metadata()` (`codec_id`, `role`, `logical_shape`, sorted `metadata_items`), and physical `nbytes`,
  while omitting `.shape` and `.dtype` so array checks never misclassify encoded leaves.
- **Immutable `StateCodec` & `PairedStateCodec`:** Frozen, hashable codec interface (`codec_id`, `ema_only`,
  `fallback_dtype`, `needs_prng_key`, `inspect_leaf`, `init_leaf`, `encode_leaf`, `decode_leaf`, `to_dict`) with no
  mutable global registry. `PairedStateCodec(mu, nu)` pairs distinct per-role codecs without bare-tuple ambiguity.
- **Scale bounds.** `CompandedCodec` and `Blockwise8Codec` store one for a zero peak and propagate nonfinite peaks. For
  a positive finite peak, clamp the scale before rounding to its storage dtype. The floor is the greater of that dtype's
  smallest positive subnormal and FP32's smallest positive normal. This permits FP16 scales down to `2**-24`. The
  ceiling is the largest finite scale. For a companded second moment, also cap the scale below `2**64` so decoding can
  square it in FP32. `codec_state_health` counts stored scales at or below this floor. The
  [codec tests](../../tests/test_codecs.py) check both FP16 scales at the floor and the next representable scale.
- **First-party codecs:**
  - **`CompandedCodec`** (`group_size=32`, default `scale_dtype=jnp.bfloat16`, `min_size=4096`, `ema_only=True`):
    selects the rightmost non-forbidden logical axis divisible by `group_size` (zero padding, cross-mesh portable).
    *Role `"mu"`* (`int8`, softsign): $s_{\text{raw}} = \max |m_g|$, $u = \text{clip}(m_g / s_{\text{f32}}, -1, 1)$,
    $y = 2u / (1 + |u|)$, $q = \text{where}(\text{isfinite}(y), \lfloor 127 y + 0.5 \rfloor, 0)$; decode
    $m = \frac{q/127}{2 - |q/127|} s_{\text{f32}}$. *Role `"nu"`* (`uint8`, pre-absmax square root):
    $v_{\text{sqrt}} = \sqrt{\max(v_{\text{f32}}, 0)}$ for finite inputs, $s_{\text{raw}} = \max v_{\text{sqrt},g}$,
    $u = \text{clip}(v_{\text{sqrt},g} / s_{\text{f32}}, 0, 1)$,
    $q = \text{where}(\text{isfinite}(u), \lfloor 255 u + 0.5 \rfloor, 0)$; decode $v = ((q / 255) s_{\text{f32}})^2$.
    Verified against `tests/reference/flashoptim_companded.json`.
  - **`SplitCodec`** (`stochastic_rounding=False`, `min_size=0`, `ema_only=False`): 24-bit elementwise
    `(bf16_hi, int8_lo)` moments (3 B/elem) via `_storage.py`, clamping decoded `"nu"` to $\ge 0$ while preserving
    non-finite values.
  - **`Blockwise8Codec`** (`block_size=2048`, `min_size=4096`, `scale_dtype=jnp.float32`, `ema_only=True`): flat
    BitsAndBytes-style dynamic / `symmetric_int8` 8-bit codebook moments using a zero-gather, zero-transcendental
    FP32-exponent algebraic encoder (`_encode_dynamic_codebook`) in place of `jnp.searchsorted`, with bit-exact
    checkpoint decoding via `_dynamic_codebook`. Keep a leading partition when every shard owns complete flat blocks. A
    split last axis can retain sharding when each row is one block and those partitions are compatible with the code and
    scale layouts. Padding and incompatible block boundaries can require redistribution. Check the actual code and scale
    placements in `tests/test_multidevice_cpu.py`.
- **Compiled initialization** derives placement separately for each leaf. A parameter traced with an empty abstract mesh
  has no partition to inherit. This lets a newly attached head and a partitioned backbone initialize together without
  losing the backbone's layout. See [state placement and resume](../how-to/distributed.md#state-placement-and-resume).
- **Unified `scale_by_adam` & matrix runtimes:** `scale_by_adam` accepts `mu_dtype: MomentStorage` plus per-leaf
  `leaf_storage` so `adamw8` collapses into a thin `Blockwise8Codec` wrapper gaining `caution=True` and
  `partition_axis_names`; matrix and momentum runtimes (`_matrix_runtime.py`, `utils.py`, `psgd.py`) fuse per-leaf
  decode -> EMA -> encode with `keep_mu_f32=False` where raw FP32 `mu` is unneeded and `0` PRNG splits when
  deterministic.

#### Vanishing second moments

For [Adam](https://arxiv.org/abs/1412.6980) starting from zero with $0 < \beta_2 < 1$, each term in the second moment is
nonnegative. An exact zero means every preceding gradient at that coordinate was zero. In compressed storage a zero can
also mean that an outlier set the group scale or the variance underflowed. If a surviving first moment then meets a
silent gradient, dividing by the small stabilizer can produce a large, finite update. A finiteness check alone cannot
catch this.

[Li et al.](https://arxiv.org/abs/2309.01507) address this failure with a second-moment grid excluding zero.
[TorchAO's four-bit implementation](https://github.com/pytorch/ao/blob/main/torchao/optim/subclass_4bit.py#L35-L37) also
uses a strictly positive unsigned codebook. Auxinax keeps its zero-inclusive grids and exact zero initialization. When
an encoded or reduced-precision second moment decodes to zero and `b2 > 0`, discard only the old finite first moment at
that coordinate. Add the fresh gradient normally and keep the bias-correction clock. With `b2 = 0` the second moment
describes only the preceding gradient, so the implication fails. Preserve nonfinite values for rejection. This is a
local recovery rule, separate from the [FlashOptim](https://arxiv.org/abs/2602.23349) companding functions and
[their implementation](https://github.com/databricks/flashoptim).

[Adam](../../src/auxinax/optim/adam.py), [GaLore and APOLLO](../../src/auxinax/optim/_projected_adam.py) share the rule.
GaLore applies it before moving moments to a new basis. [Pion](../../src/auxinax/optim/pion.py) applies it only when
second moments are enabled, after restoring symmetry and before normalizing the rotation.
[Coordinate tests](../../tests/test_adam.py) cover exact zeros, fresh gradients and exceptions. Verify the
[dense fallback](../../tests/test_projected_adam.py), [basis transport](../../tests/test_optimizer_performance.py) and
[Pion rotation](../../tests/test_pion.py) separately.

Run `python benchmarks/optimizer_state/adamw8.py --packed` with matching Auxinax and Lignax checkouts. The
[replay](../../benchmarks/optimizer_state/adamw8.py) holds two 4096 × 64 weights and a 1024-element bias fixed. It
compares eight synchronized updates to FP32 AdamW using the same gradients, first Gaussian, then with a single
1000-standard-deviation spike at update four followed by a zero gradient and three tiny gradients. The norm ratio is the
largest per-step update norm divided by that step's FP32 norm. The control bypasses only the recovery rule. The cosine
is the worst step after recovery. Relative L2 uses the concatenated eight updates. Values below are for the stress
stream on RTX 4080 with JAX 0.12.1 and seed 42.

| State                            | Persistent bytes | Control norm ratio | Guarded norm ratio | Minimum cosine | Relative L2 |
| -------------------------------- | ---------------: | -----------------: | -----------------: | -------------: | ----------: |
| FP32                             |        4,202,508 |                  1 |                  1 |              1 |           0 |
| Split                            |        3,153,932 |             1.0000 |             1.0000 |         1.0000 |    0.000007 |
| Companded                        |        1,122,316 |             48,800 |             1.0001 |        0.99992 |    0.007235 |
| Blockwise dynamic 8-bit          |        1,058,828 |              5,859 |             1.0004 |        0.99961 |    0.015455 |
| Experimental packed INT4 / UINT4 |          679,948 |            572,886 |             1.0117 |        0.95160 |    0.228451 |

The extra comparison can cost time or temporary memory. In two runs of 32 timed ordinary updates each, the companded
median shifted from 78 to 83–84 µs. Compiler temporary storage for the packed pair went from 133,680 to 1,124,152 bytes.
These values exclude allocator peaks, the training graph and communication. Four-bit storage still had substantial
direction error, including on the Gaussian stream (relative L2 0.213). Keep FP32 as the default, use companding as the
first compression candidate and compare with Split for spiky inputs. Measure actual memory and time to target quality
before adopting a codec.

### 3. Standalone `mu_dtype` Validator, Codec-First `StateQuantizationConfig`, and Optimizer Compatibility Matrix

See [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md),
[src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md), and
[src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for validation rules and serialization details.

- **Centralized validator (`_resolve_moment_storage`):** Routes all standalone `mu_dtype` (and `soda` / `schedule_free`
  `state_dtype`) parameters through one validator enforcing bare-tuple rejection (`TypeError` -> `PairedStateCodec`),
  rejection of direct and fallback moment dtypes lacking negative values or zero (including E8M0), heavy-ball rejection
  of `ema_only` codecs (`ValueError`), and clear optimizer/codec mismatch diagnostics.
- **Codec-first `StateQuantizationConfig`:**
  `StateQuantizationConfig(enabled=False, codec="companded", keep_fp32_tags=...)` accepts the shorthands `"companded"`,
  `"split"`, `"blockwise"` or a `StateCodec` instance. Built-in manifest IDs accepted by `from_dict` are `"companded"`,
  `"split"`, `"blockwise8"` and `"paired"`. A codec with `fallback_dtype=None` inherits `precision.moment_dtype`.
  Quantizer parameters always keep FP32 moments and enabled codecs also protect groups matching `keep_fp32_tags`. The
  optimizer name stays unchanged, allowing `caution=True` and `_FactorizedAdamWState` with codecs.

#### 3.1 Optimizer, Codec, and Split-Master Compatibility Matrix (`3.0.0`)

Use `adamw(lr, mu_dtype=codec)` for a standalone optimizer or pass
`state_quantization=StateQuantizationConfig(enabled=True, codec=codec)` to `adamw_from_plan` or `compile_optimizer`. The
[standalone `adamw8`](../../src/auxinax/optim/adam8.py) constructs `Blockwise8Codec` from its block and quantizer
settings. It has no `mu_dtype` argument. With `quantize=False` it stores both moments in `fallback_dtype` (FP32 by
default). The [`adamw8_from_plan` builder](../../src/auxinax/finetune/builders.py) enables `Blockwise8Codec` by default
and requires that same enabled codec when supplied explicitly. For a manually configured `"adamw8"` group,
`compile_optimizer` requires enabled state quantization and takes the codec from that configuration.

| Optimizer / Method                                                              | Surface (`optim` / `finetune`)            | 8-Bit EMA Codecs (`Companded`, `Blockwise8`, `LignaxQSpec`) | `SplitCodec` (24-Bit Elementwise)                               | `master_params="split"`                                    | Notes / Buffers Kept FP32                                                                                                                                                                                                                                       |
| :------------------------------------------------------------------------------ | :---------------------------------------- | :---------------------------------------------------------- | :-------------------------------------------------------------- | :--------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `adamw`                                                                         | Both                                      | Supported                                                   | Supported                                                       | Supported                                                  | Plans keep `QUANT_PARAM_TERMS` and matching codec exemptions in FP32. `use_magma=True` rejects a `StateCodec`.                                                                                                                                                  |
| `adamw8`, `adamw8_from_plan`                                                    | Both                                      | `Blockwise8Codec` only                                      | Use `adamw` or `adamw_from_plan`                                | Supported                                                  | The same plan exemptions and Magma restriction apply.                                                                                                                                                                                                           |
| `muon`, `normuon` (`muon_adam`, `normuon_adam`)                                 | Both                                      | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | Supported                                                  | `NorMuon` row/col `nu` stays FP32; matrix `mu` and AdamW fallback moments use codec.                                                                                                                                                                            |
| `contramuon`, `contranormuon`, `trasmuon`                                       | `optim`                                   | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | N/A (standalone `optim`)                                   | `ContraMuon` has `nu=None`; `ContraNorMuon` keeps NorMuon row/col `nu` in FP32.                                                                                                                                                                                 |
| `aurora`, `prism` (`aurora_adam`, `prism_adam`), `riemannian_aurora`            | Both (`riemannian_aurora`: `optim`)       | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | Supported (`riemannian_aurora`: N/A)                       | Matrix `mu` and AdamW fallback moments use codec.                                                                                                                                                                                                               |
| `rmnp`                                                                          | `optim`                                   | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | N/A (standalone `optim`)                                   | Default `momentum_accumulator="heavy_ball"` rejects 8-bit EMA codecs with `ValueError`.                                                                                                                                                                         |
| `kron` (`kron_adam`)                                                            | Both                                      | Supported (momentum `mu`)                                   | Supported (momentum `mu`)                                       | Supported                                                  | Preconditioner `Q` factors follow `precond_dtype`. [QUAD](../reference/preconditioned.md#preconditioner-modes) mirrors BF16 dense factors after stochastic rounding. Rejects `use_magma=True` with `StateCodec`. `scanned_layers` passes `forbidden_axes=(0,)`. |
| `schedule_free_adam`, `schedule_free_{prism,aurora,kron}`                       | Both (`schedule_free_adam`) / `schedules` | Inner moments only (`z` stays float)                        | Inner moments only (`z` stays float)                            | Rejected (`ValueError`)                                    | `state_dtype` rejects `StateCodec` (`ValueError`); `schedule_free_kron` has no `mu_dtype`.                                                                                                                                                                      |
| `*_hyperball`, `soda_*`                                                         | `optim`                                   | Inner moments only                                          | Inner moments only                                              | N/A (standalone `optim`; step wrappers reject)             | Hyperball radii stay FP32; `SodaState.z0` keeps plain float `state_dtype`; step wrappers reject `HyperballState`/`SodaState`.                                                                                                                                   |
| `galore_adamw`, `apollo_adamw`, `pion`                                          | Both (`pion`: `optim`)                    | Rejected (`ValueError`)                                     | Supported (`galore`/`apollo`: deterministic only; `pion`: both) | Supported (`galore`/`apollo`) / N/A (`pion`, step rejects) | Rotated/Lie buffers fail fast on 8-bit EMA codecs; `galore`/`apollo` reject `SplitCodec(stochastic_rounding=True)` (`ValueError`) and receive 24-bit weights via `_with_split_master_params`.                                                                   |
| `dion`, `dion2`, `dion3`, `soap`, `shampoo`, `adafactor`, `lora_fa`, `lora_pro` | Both                                      | Rejected (`ValueError`)                                     | Rejected (`ValueError`)                                         | Supported                                                  | Sparse error-feedback, heavy-ball `shampoo`, factored/paired adapters stay FP32 moments in `3.0.0`; all receive 24-bit weights via `_with_split_master_params`.                                                                                                 |

For APOLLO, charge each optimizer or partition with scheduled redraws and projected matrices one typed PRNG key.
Projection seed and step determine future draws in a fixed leaf order. Restore the key with the projection and moments.
Compare a resumed update at a refresh boundary using a template initialized with another key. The
[low-rank examples](../reference/low-rank.md#the-memory-trade) separate the shared state from per-matrix costs.

### 4. Unified `_MasterStoragePolicy`, Stateless 24-Bit Split-Master Intermediary, and Split Parameter Helpers

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for full helper signatures, step-builder guards,
and validation errors.

- **Policy & public utilities:** `PrecisionConfig.master_params` adds `"split"` (`bf16_split_master_precision`,
  reporting `mode="master_split_bf16"`, `master_param_dtypes=("int8",)`, `cast_back="split_bf16_int8"`, allowing
  `parameter_rounding in {"nearest", "stochastic"}`). `make_master_params` allocates `int8` residuals on BF16 leaves
  (`None` on `>= float32`), `split_bf16_params` / `reconstruct_split_params` convert FP32 checkpoints to/from 24-bit
  split pairs (`template` and `mask` mutually exclusive), and `OptimizerBundle.apply_split_updates` performs leaf-local
  decode -> add -> optional FP32 projection -> re-encode. Stochastic parameter rounding uses
  `GradientPolicy.resolve_partition_axes()` just like the finite vote. Explicit partitions take precedence. Otherwise,
  exclude replicated axes from `axis_name`. Split residuals fold in each partition index in order. Master-free BF16 uses
  the combined index. In each mode, [check the rounding draws](../../tests/finetune/test_precision_modes.py) on
  identical inputs across replicas and shards, with explicit and inferred partitions. Forward and backward passes use
  the visible parameters. For [SAM or ASAM with split masters](../../tests/test_split_storage.py), use
  `make_finetune_sam_step` with `accumulation.steps=1`. Perturb the visible BF16 weights, evaluate the second loss at
  the visible dtype, then commit its gradient to the split weights.
- **Standalone weight decay.** When chaining Optax decay, supply a strong FP32 coefficient, including each scheduled
  value. Otherwise a weak scalar can multiply in FP16 or BF16 before the FP32 addition. Keep Optax's mask and schedule
  state intact. Check zero gradients with both [full and compressed Adam moments](../../tests/test_adam.py) in eager and
  compiled execution.
- **Universal 24-bit weight decay & `EMA`/`SWA`:** `OptimizerBundle.update` pops `"master_residuals"` (failing closed if
  omitted under `"split"`). One stateless `_with_split_master_params` intermediary inside `_chain_with_clipping` (after
  clipping and inside accumulation loops) and inside `wrap_with_averaging` reconstructs 24-bit weights elementwise for
  all 17 supported plan families and `EMA`/`SWA` without leaking `master_residuals` into `auxinax.optim`; step-0
  `EMA`/`SWA` buffers seed from 24-bit reconstructed weights.
- **Fail-fast guards:** Rejects FP16/complex/zero-BF16 plans, `ScheduleFreeConfig`, non-split standalone states
  (`ScheduleFreeState`, `HyperballState`, `SodaState`, `ScaleByPionState`), direct parameter updates (including
  `make_sam_step`, `make_stateful_sam_step` and `LossBundle` helpers), RNG-free master helpers under stochastic
  rounding, and active BF16 QAT latent weights (via `QUANT_LATENT_TERMS`, `.weight`+`.quantizer` wrappers, or passive
  `lignax.roles`).

### 5. Pre-PyPI `3.0.0` Schema Reset, Checkpoint Metadata, Atomic Offload, Diagnostics, and Migration

See [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) for manifest fields, schema validation, and
diagnostic/migration contracts.

- **Pre-PyPI `3.0.0` `SCHEMA_VERSION = 1` baseline:** Retains `SCHEMA_VERSION = 1` and `array_storage._VERSION = 1`
  while stripping internal Rollfast `1.x` and pre-PyPI `2.x` manifest/schema backfill shims and duplicate alias keys
  (keeping `_FIELD_SCHEMA_DATACLASSES` for `RNGStreams` and `StepCounters`).
- **Encoded checkpoint schema & `ml_dtypes` storage:** `_checkpoint_tree.py` encodes `EncodedStateLeaf` under
  `"encoded_state_leaf"` with type-strict JSON `metadata` matching (`1 != True`), `array_storage.py` strips `"value"`
  only on `"scalar"` nodes and supports `ml_dtypes` raw NPY serialization, and `serialization.py` requires
  `master_params` under `master_params in {"always", "split"}` plus `rng` when `parameter_rounding == "stochastic"`.
- **Registered containers.** Describe one level at a time and record dynamic child keys. This keeps nested dict keys,
  missing leaves and codec roles visible to the schema check. Restore from the same one-level definition. Empty
  registered nodes retain their type. Keep static class data in the trusted template. Drafts that flattened nested state
  can be incompatible even when all arrays have matching shapes.
- **Atomic offload, diagnostics, traced estimation, & migration:** `offload.py` moves `EncodedStateLeaf` atomically
  against `leaf.nbytes` preserving per-child reference shardings; `diagnostics.py` tracks
  `StateLeafSummary.{codec_id, group_axis, fallback_reason}`, `mixed_placement` with 3-bucket byte conservation,
  halo/fallback compile warnings, `low_precision_update_metrics(..., master_residuals=...)`, and JIT-safe SPMD-aware
  `codec_state_health`; `_uses_traced_state_estimate` runs whenever `state_quantization.enabled` is `True` (including
  `kron_adam`); and `state_migration.py` matches `EncodedStateLeaf` metadata strictly (`strict=True` raises;
  `strict=False` resets with explicit mismatch reasons).

### 6. Lazy PEP 562 `auxinax.integrations.lignax` and `LignaxQSpecCodec` (`src/auxinax/integrations/`)

See [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md) for lazy-loading and validation contracts.

- `auxinax.integrations.__init__` uses PEP 562 `__getattr__`/`__dir__` over `__all__ = ("lignax", "meristax")` so
  importing `auxinax.integrations` or `auxinax.integrations.lignax` never imports `lignax`, `meristax`, or `equinox`.
- `LignaxQSpecCodec(mu_spec, nu_spec=None, *, min_size=4096, fallback_dtype=None, packed=False)` imports `lignax` lazily
  inside `__init__`, eagerly rejects `Fixed`/`Learned` range estimators and unserializable specs, emits a stateless
  `UserWarning` when a signed `mu_spec` is reused for `nu`, initializes exact step-0 zeros (`NF4` `zero_code=7` with
  zeroed trailing pad lanes when `packed=True`; `0x7F` E8M0 unit scales; `zero_point` zeros), keeps shapes
  mesh-invariant with `_scale_sharding_like`, clamps finite `nu >= 0`, poisons per-group scales (`NaN` / `0xFF` E8M0) on
  non-finite inputs, and stores flat `(values, scale[, zero_point][, global_scale])` buffers in `EncodedStateLeaf`.

Both moment specs require `encoding.row_ndim == 1`. Require an exact zero level for either codebook and a numeric zero
code for other formats. A nearest nonzero level would bias the first update and can make a variance negative. Return
independent copies of both spec descriptors from `to_dict()`. Flattening a convolution tail changes block and shard
boundaries. This codec leaves the logical optimizer layout intact and rejects such encodings at construction. The
[adapter checkpoint test](../../tests/integrations/test_lignax_codec.py) compares FP32, companded and packed NF4 moments
after saving on two devices and loading on two or four. With coordinate-varying gradients, check physical payload and
scale bytes, fallback leaves, restored values and placement, and exact next-update state. Auxinax can replicate scale
metadata whose shape does not divide the target mesh. Separately, Lignax rejects an explicit incompatible QArray
partition. Include scalar clocks separately in whole-state byte totals. A matching shape alone cannot identify a live
codec.

A separate fresh-process check on four logical CPU devices (JAX 0.12.1) used a frozen 1,024 × 256 packed INT4 embedding
and a 64 × 256 NF4 G64 projection. Train rank-32 BF16 LoRA with FP32 masters. Save after eight accepted updates on two
row shards. Restore with the live bundle on two row shards or four column shards. Match each of the next four losses,
parameter and step digests and held-out predictions against an in-memory continuation on that same destination. All six
continuations matched. Changing the destination can change the BF16 trajectory.

| Moments        | Optimizer bytes | Step bytes including masters | Compiled temporary bytes per device on four devices |
| -------------- | --------------: | ---------------------------: | --------------------------------------------------: |
| FP32           |          81,950 |                      122,984 |                                             130,624 |
| Companded G32  |          33,822 |                       74,856 |                                             142,784 |
| Packed NF4 G64 |          25,630 |                       66,664 |                                             150,976 |

The two 32 × 256 moments use the selected codec. The two 64 × 32 moments stay in FP32 below the 4,096-element cutoff.
Optimizer totals include 30 bytes of clocks, flags and a key, counted once. Step bytes exclude model weights. Temporary
storage grew as persistent state shrank. Measure actual GPU peaks at matched task quality before drawing a memory
conclusion.

Check manifest counters against the saved values after materialization, even when the restore template has a different
initial step. Replicas of a destination slice can share one immutable stitched host buffer. Each participant exchanges
success or failure after reading and again after restoration so a rank-local error stops all participants.

### 7. Public API, Checkpoint Schema Summary, and Hardware Ship Gates

#### 7.1 Public API and Checkpoint Schema Summary

| Surface                                  | New / Updated Public Symbols                                                                                                                                                                                                                                                                                                                                                                                                                                 | Removed / Replaced Pre-3.0 Symbols                                                                                                                                                     |
| :--------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auxinax.optim.codecs` & `auxinax.optim` | `auxinax.optim.codecs` exports `StateCodec`, `PairedStateCodec`, `EncodedStateLeaf`, `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `MomentStorage`, `tree_state_nbytes` (`auxinax.optim.__all__` remains submodule-only, adding `"codecs"`; top-level `auxinax` re-exports user-constructed codec types `StateCodec`, `PairedStateCodec`, `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`; `_is_encoded_state_leaf` stays internal to `optim.codecs`) | Replaces `QuantizedBlocks`, `BlockLayout`, `CodebookQuantizer`, `quantize_blocks`, `dequantize_blocks`, `quantized_nbytes`, `estimate_quantized_moment_bytes` (`adam8.py`)             |
| `auxinax.optim.adam` / `adam8`           | `scale_by_adam(..., leaf_storage=None)` and `adamw` accept `mu_dtype: MomentStorage`. Both `adamw` and the blockwise wrapper `adamw8` accept `caution=False` and `partition_axis_names=None`. `adam8.py` keeps codebook constants and re-exports `tree_state_nbytes`.                                                                                                                                                                                        | Both use `ScaleByAdamState`. `scale_by_adam8` delegates to `scale_by_adam`.                                                                                                            |
| `auxinax.finetune`                       | `PrecisionConfig(master_params="split")`, `PrecisionMode` (`"master_split_bf16"`), `bf16_split_master_precision`, `split_bf16_params`, `reconstruct_split_params`, `OptimizerBundle.apply_split_updates`, codec-first `StateQuantizationConfig(enabled, codec, keep_fp32_tags)`, `codec_state_health`, `StateLeafSummary.{codec_id, group_axis, fallback_reason}`                                                                                            | Strips pre-PyPI `1.x`/`2.x` manifest/schema backfills, duplicate manifest alias keys, `_LEGACY_CHECKPOINT_ERROR`, and analytic `adamw8` estimators (keeps `_FIELD_SCHEMA_DATACLASSES`) |
| `auxinax.integrations`                   | Lazy PEP 562 `auxinax.integrations.{meristax, lignax}`, `LignaxQSpecCodec`                                                                                                                                                                                                                                                                                                                                                                                   | Replaces eager `meristax` import in `integrations/__init__.py`                                                                                                                         |

#### 7.2 Hardware Ship Gates

Run the local checks on one consumer GPU with at least 16 GB of VRAM. For release qualification use a data-center GPU
with at least 80 GB of HBM, such as a Hopper H100 or H200. The historical results below identify the GPUs actually
measured.

1. **Transient HBM Gate (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `master_params="split"`):** On a synthetic
   gradient-only ViT-Base/Large parameter tree (eliminating forward/backward activation noise) with
   `gradient_dtype=bfloat16` and `float32`:
   - *Paired-delta gate (`make_finetune_update_step`, `donate_argnums=(0, 1)`, `nonfinite="skip"`):*
     `temp_size_in_bytes(codec_or_split_step) - temp_size_in_bytes(matched_baseline_step) <= 2.0 * max_leaf_fp32_bytes`,
     where `matched_baseline_step` uses `moment_dtype=jnp.bfloat16, state_quantization.enabled=False` when evaluating
     moment codecs and `master_params="never"` when evaluating `master_params="split"`. (Because
     `make_finetune_update_step` runs post-candidate `_tree_all_finite` rollback unconditionally regardless of
     `gradient_policy.nonfinite`, paired delta cancels baseline rollback double-buffering.)
   - *Unguarded single-pass absolute gate (`make_master_update_step`, `donate_argnums=(0, 1, 2)` when
     `master_params is not None` or `(0, 2)` when `None`, and gradient-only donated `opt_step`, `nonfinite="none"`):*
     `temp_size_in_bytes <= 2.0 * max_leaf_fp32_bytes` above donated I/O aliasing, confirming zero whole-model FP32
     moment or master-parameter temporaries.
   - Zero top-level `jax.lax.cond` verified via HLO/jaxpr inspection (`tests/test_optimizer_performance.py`).
   - If the default codec (`CompandedCodec`) or `master_params="split"` fails after removing Python/HLO barriers, author
     a Pallas CUDA kernel (dual-tested across `jax==0.11.2` and newest JAX) or defer before tagging `3.0.0`.
     `LignaxQSpecCodec` is explicitly exempt from the `<= 2.0x` gate.
1. **ViT Fine-Tuning Convergence Gate:** On a Meristax ViT fine-tuning workload on Nebius GPU (`>= 3` seeds),
   `bf16_split_master_precision()` + `CompandedCodec` must stay within `<= 0.2` percentage points (or 1 standard
   deviation across seeds) of `bf16_mixed_precision()` (FP32 masters + FP32 moments) and match or beat
   `bf16_master_free_precision()` (2 B BF16 stochastic rounding) on validation accuracy. Passing both GPU gates
   qualifies `"companded"` as `StateQuantizationConfig.codec`'s default.

#### 7.3 Qualification Outcomes (RTX 4080 & Nebius H100 SXM 80 GB)

The following historical measurements used the then-current 0.11.1 minimum. Current minimum-version checks use JAX
0.11.2. Hardware qualification ran on a workstation RTX 4080 (`16 GB` VRAM, `jax==0.12.1`) and a Nebius
`8× NVIDIA H100 80GB HBM3` node (NVIDIA driver `570.211.01`, CUDA 12.8, tested on both `jax==0.12.1 / optax==0.2.9` and
`test-minimum` `jax==0.11.1 / optax==0.2.8`):

- **CUDA & 4-H100 NVLink Parity:** Single-GPU sweeps uncovered an XLA GPU (`jax 0.11.1`–`0.12.1`) `uint8` clamp-add
  comparison miscompilation in `Blockwise8Codec._encode_dynamic_codebook`
  (`where(u8 < 255, u8 + 1, u8).astype(i32) == 255` inverted under `jax.jit`). Keeping clamped upper-bin indices in
  `int32` before the final `uint8` cast resolved the failure (`105/105` passing on
  `tests/test_optimizer_performance.py`, `tests/test_codecs.py`, and `tests/test_adam8.py` on both `jax 0.12.1` and
  `jax 0.11.1`, guarded by `test_blockwise8_dynamic_stochastic_matches_eager_and_jit`). On four H100s,
  `jax.jit(tx.init)` passed `20/20` compiled factor-placement checks across `auto_4`, `explicit_4`, `auto_2x2`, and
  `explicit_2x2` meshes for `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `LignaxQSpecCodec(mxfp8)`, and
  `LignaxQSpecCodec(nf4, packed=True)`; GSPMD, `shard_map`, and 4→2 / 4→1 cross-mesh array checkpoint restore agreed
  within `0.0`–`4.08e-6`; and Dion2/3 auto-sharded BF16 row/column selections agreed within `0.0`–`1.86e-6`.

- **Gate 1 (Transient HBM, Compile Scaling, & CUDA-Graph Safety on H100 SXM 80 GB and RTX 4080 16 GB):** Every tested
  mode emitted zero top-level `jax.lax.cond` (`has_top_level_cond=False`). On ViT-Base (`86.4M` params, `9 MiB` max FP32
  leaf), 50-step `make_finetune_update_step` median timings with default XLA flags vs.
  `--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN` showed zero ~390 ms CUDA-graph capture
  stall (`fp32_master_fp32_moments`: `4.42` / `4.51 ms`; `master_free_sr_bf16`: `7.39` / `5.50 ms`;
  `split_nearest_bf16`: `4.94` / `4.87 ms`; `split_nearest_companded_bf16`: `5.63` / `5.75 ms`;
  `split_sr_companded_bf16`: `5.88` / `6.34 ms`; `split_nearest_split_nearest`: `5.33` / `5.24 ms`;
  `split_nearest_bw8_dyn_nearest`: `5.66` / `5.83 ms`). Removing per-leaf scalar `jax.random.bits` via `_key_to_words`,
  moving elementwise rounding to 12-round Weyl-premixed Threefry-2x32-12 (keeping per-leaf vertical fusion above XLA
  GPU's `HorizontalInputFusion` threshold), wrapping leaf codec/storage/Adam kernels in shape-cached `@jax.jit`, and
  replacing depth-$L$ finiteness / `jnp.where` chains with `_tree_inexact_all_finite` and direct `jax.lax.select` cut
  152-leaf `vit_base` lowering from `32–45 s` to `0.32–0.65 s` and qualified full 296-leaf `vit_large/bf16` (`304.3M`
  params, `16 MiB` max FP32 leaf) on RTX 4080 (`0.58–1.09 s` lower; `19.18 s` total cold compile and `33.14 ms` live
  step for `split_nearest_companded`; `29.93 s` total and `33.79 ms` live step for `split_sr_companded`). Across four
  synthetic gradient-only trees on H100 (`mlp_16x1024/bf16` \[`4 MiB` max leaf\], `mlp_16x2048/bf16` \[`16 MiB`\],
  `vit_base/bf16` \[`9 MiB`\], `vit_base/f32` \[`9 MiB`\]) and four trees on RTX 4080 (`mlp_16x1024/bf16`,
  `mlp_16x2048/bf16`, `vit_base/bf16`, and `vit_large/bf16` \[`16 MiB`\]):

  | Storage / Codec Mode                                         |                H100 Paired-Delta (`make_finetune_update_step`) |    H100 `opt_step` (`none` / `skip`) | H100 `make_master_update_step` | RTX 4080 (`16 GB`, incl. `vit_large`) Paired-Delta / `opt_step` |
  | :----------------------------------------------------------- | -------------------------------------------------------------: | -----------------------------------: | -----------------------------: | --------------------------------------------------------------: |
  | `master_params="split"` + BF16 (`nearest` / `sr`)            |                                                       `+0.00x` |          `0.00–0.01x` / `0.00–0.01x` |                   `0.00–0.01x` |                                    `+0.00–0.01x` / `0.00–0.05x` |
  | `CompandedCodec` (`bf16`/`fp16` scale, `nearest`/`sr` split) |                                                  `+0.03–0.63x` |          `0.07–1.05x` / `0.08–1.78x` |                   `0.09–1.05x` |                                    `+0.03–1.10x` / `0.06–0.13x` |
  | `Blockwise8Codec(symmetric_int8, sr=False)`                  |                                                  `+0.00–0.02x` |          `0.00–0.01x` / `0.00–0.01x` |                   `0.01–0.88x` |                                    `+0.00–0.07x` / `0.00–0.03x` |
  | `SplitCodec` (`nearest` / `sr`)                              | `+0.00x` (`16x1024` nearest); `+32.00–73.15x` (80 GB rollback) |          `0.00–0.01x` / `0.00–0.01x` |                   `0.00–0.01x` |                      `+32.00–144.86x` (rollback) / `0.00–0.02x` |
  | `Blockwise8Codec(dynamic, sr=False\|True)`                   |                                                 `+0.52–73.15x` |          `1.01–8.01x` / `0.50–4.00x` |                  `2.01–18.08x` |                                  `+0.00–14.24x` / `0.51–30.26x` |
  | `LignaxQSpecCodec` (`mxfp8` / `nf4` packed, exempt)          |                               `+0.06–25.19x` / `+34.84–85.06x` | `1.80–3.41x` / `5.36–8.06x` (`none`) |    `2.46–3.90x` / `5.36–8.08x` |                                       `n/a` / `4.02x` (`mxfp8`) |

  `CompandedCodec` (default), `master_params="split"`, and `Blockwise8Codec(symmetric_int8, sr=False)` pass `<= 2.0x`
  across every tree (including `vit_large` on RTX 4080: `+0.16x` / `+1.10x` paired-delta and `0.07–0.09x` `opt_step` for
  `CompandedCodec`, `+0.00–0.01x` / `0.01x` for `master_params="split"`, `+0.07x` / `0.02–0.03x` for symmetric
  `Blockwise8Codec`) and every step form on both RTX 4080 and H100 (`Blockwise8Codec(symmetric_int8, sr=True)` also
  stays at `0.00–0.02x` on H100 everywhere except `+25.16x` paired-delta on `vit_base/f32` and `4.02x`
  `make_master_update_step` on `mlp_16x2048/bf16`). `SplitCodec` achieves `0.00–0.02x` across all trees (including
  `vit_large` at `0.01x`) on unguarded `opt_step` and `make_master_update_step` (confirming leaf-local fusion with zero
  algorithmic whole-model barrier), while XLA GPU's instruction scheduler overlaps multi-leaf FP32 intermediates across
  `make_finetune_update_step`'s post-candidate `_tree_all_finite` rollback (`+32.00–144.86x`).
  `Blockwise8Codec(dynamic)` similarly overlaps `2048`-block reductions under unpressured HBM scheduling.

- **Gate 2 (5-Seed Meristax 12-Block ViT Transfer Fine-Tuning on H100):** 35 isolated fresh-process trials (`5` paired
  seeds `0..4` × `7` arms) on a 12-block Meristax `VisionTransformer` (`img_size=64`, `patch_size=8`, `dim=256`,
  `depths=[12]`, `num_heads=4`, `9,546,245` trainable params) fine-tuned for 1,500 updates (`batch_size=128`) on
  CIFAR-10 classes 5–9 from a shared 1,000-step FP32 source checkpoint pretrained on classes 0–4 (`source_val=70.04%`,
  `source_test=70.48%`). Zero skipped updates and `0.0` across all five `codec_state_health` metrics occurred in all 35
  runs:

  | Arm                                  | Val visible (%) | Val reconstructed (%) | Test visible (%) |          Val loss | Resident (B/param / MiB) | Allocator peak (MiB) | Median step (ms) |
  | :----------------------------------- | --------------: | --------------------: | ---------------: | ----------------: | -----------------------: | -------------------: | ---------------: |
  | `bf16_mixed_fp32`                    |  `82.76 ± 0.35` |        `82.76 ± 0.36` |   `81.96 ± 0.30` | `0.4820 ± 0.0071` |       `14.01` / `127.53` |            `2,078.0` |          `13.36` |
  | `bf16_master_free_sr`                |  `82.64 ± 0.53` |        `82.64 ± 0.53` |   `81.97 ± 0.23` | `0.4814 ± 0.0066` |         `6.01` / `54.70` |            `1,987.2` |          `13.94` |
  | `bf16_master_free_nearest` (control) |  `80.58 ± 0.26` |        `80.58 ± 0.26` |   `79.38 ± 0.12` | `0.5328 ± 0.0051` |         `6.01` / `54.70` |            `1,987.5` |          `13.56` |
  | `bf16_split_nearest_companded`       |  `82.70 ± 0.34` |        `82.78 ± 0.34` |   `82.04 ± 0.31` | `0.4800 ± 0.0066` |         `5.20` / `47.31` |            `1,998.5` |          `13.81` |
  | `bf16_split_sr_companded`            |  `82.76 ± 0.37` |        `82.78 ± 0.35` |   `82.01 ± 0.28` | `0.4800 ± 0.0067` |         `5.20` / `47.31` |            `1,998.5` |          `14.03` |
  | `bf16_split_nearest_split_codec`     |  `82.72 ± 0.44` |        `82.74 ± 0.43` |   `82.04 ± 0.29` | `0.4819 ± 0.0071` |         `9.03` / `82.18` |            `2,033.3` |          `13.77` |
  | `bf16_split_nearest_blockwise8`      |  `82.54 ± 0.41` |        `82.55 ± 0.39` |   `81.83 ± 0.33` | `0.4828 ± 0.0065` |         `5.08` / `46.22` |            `1,996.7` |          `14.11` |

  `bf16_split_nearest_companded` stayed within `-0.056 pp` visible (`+0.020 pp` reconstructed, `+0.080 pp` held-out
  test) of `bf16_mixed_fp32` and beat `bf16_master_free_sr` (`+0.064 pp`) while cutting resident parameter-plus-state
  memory by `62.9%` (`14.01 -> 5.20 B/param`) and reducing end-to-end allocator peak HBM by `79.5 MiB`
  (`2,078.0 -> 1,998.5 MiB`). `bf16_split_sr_companded` tied `bf16_mixed_fp32` (`+0.000 pp` visible, `+0.120 pp` vs.
  `bf16_master_free_sr`). All three first-party codecs lowered real ViT training peak HBM below `bf16_mixed_fp32`.

- **Disposition:** Keep `"companded"` (`CompandedCodec`) as `StateQuantizationConfig.codec`'s default and keep
  `SplitCodec` and `Blockwise8Codec` as pure-JAX/XLA codecs with zero custom Pallas CUDA kernels.

## Alternatives Considered

### Alternative A: Placing `Split` (`bf16+int8`) and `Companded` (`G = 32`) Inside `lignax.formats`

- **Pros**: Houses all numeric quantization and bit-packing formats in one repository (`lignax`), giving `auxinax` a
  single format library.
- **Cons**: `meristax` has no consumer for either format because neither is a forward-pass activation/weight
  quantization grid or an export format (`Split` spans asymmetric `(bf16, int8)` parameter/residual pairs across
  separate trees, and `Companded` encodes softsign EMA means and `sqrt(nu)` variances coupled to optimizer-step fusion).
  Placing them in `lignax` would either violate Auxinax's `jax` + `optax`-only base import firewall or force non-QAT
  Auxinax users to install `lignax` and `ml_dtypes` just to run low-memory BF16 training.
- **Reason for Rejection**: Cross-library primitives belong in `lignax` only when shared by both `meristax` and
  `auxinax`, whereas single-consumer optimizer codecs and split masters belong in `auxinax` with zero optional
  dependencies.

### Alternative B: Retaining `QuantizedBlocks`, Duplicated `scale_by_adam8`, Flat `StateQuantizationConfig` Fields, and Pre-PyPI `1.x`/`2.x` Shims

- **Pros**: Produces a smaller diff in `src/auxinax/optim/adam8.py`, `src/auxinax/finetune/config.py`, and
  `src/auxinax/finetune/serialization.py` while keeping internal Rollfast `1.x` and pre-PyPI `2.x` checkpoint
  normalization helpers intact.
- **Cons**: Keeps ~150 lines of duplicated AdamW update logic lacking `caution=True` and `partition_axis_names`,
  preserves `QuantizedBlocks` special cases across five `finetune` modules, keeps flat `bits=8` / `block_size=2048`
  fields that contradict 24-bit elementwise `SplitCodec` and 4-bit/8-bit `LignaxQSpecCodec`, retains
  `compile_optimizer`'s `optimizer.name = "adamw8"` rewrite (blocking non-AdamW families and `_FactorizedAdamWState`),
  and locks pre-PyPI `1.x`/`2.x` backfill shims into `3.0.0`.
- **Reason for Rejection**: Because `3.0.0` is unreleased on PyPI, establishing a reset `3.0.0` baseline unified on flat
  `EncodedStateLeaf`, per-leaf-masked `scale_by_adam`, and codec-first `StateQuantizationConfig` removes permanent `3.x`
  maintenance debt prior to publication.

### Alternative C: Bumping `SCHEMA_VERSION` and `array_storage._VERSION` to `2` Before First PyPI Publication

- **Pros**: Marks the schema transition away from pre-PyPI `QuantizedBlocks` snapshots with a new version integer.
- **Cons**: Launches Auxinax's first PyPI `3.0.0` release at `SCHEMA_VERSION = 2` while churning `v1` version assertions
  across checkpoint and manifest suites without external `v1` PyPI checkpoints to migrate.
- **Reason for Rejection**: Keeping `SCHEMA_VERSION = 1` and `array_storage._VERSION = 1` under an explicit pre-PyPI
  `3.0.0` reset (documented across the [stability policy](../reference/stability.md#checkpoints),
  [checkpoint compatibility](../reference/compatibility.md#choosing-a-checkpoint-reader), and
  [3.0.0 release notes](../dev/releases/3.0.0.md)) provides a uniform `v1` baseline for `3.0.0`.

### Alternative D: Shipping Only HeavyBall 3-Byte `Split` Without FlashOptim 1-Byte `Companded` (or Vice Versa)

- **Pros**: Halves first-party codec implementation, pinned upstream reference-trace generation, and GPU qualification
  work.
- **Cons**: Shipping only HeavyBall `bf16+int8` `Split` requires 3 B/elem on moments—6 B/param across AdamW `(mu, nu)`,
  which is 50% larger than existing 2 B BF16 stochastic moments (4 B/param) and ~2.8x larger than FlashOptim `Companded`
  (2.125 B/param). Shipping only `Companded` leaves parameter storage stuck between 4 B FP32 masters and 7-mantissa-bit
  master-free BF16, and provides no shape-agnostic 24-bit elementwise codec for rank-changing `galore_adamw` /
  `apollo_adamw` subspace projections.
- **Reason for Rejection**: Pairing 3-byte `Split` (for master weights and 24-bit elementwise state) with 1.0625-byte
  `Companded` (for EMA moments) reaches ~5.125 B/param total AdamW parameter-plus-state storage while covering projected
  optimizers.

### Alternative E: Adding a Separate `state_codec=` Keyword Across 39 Standalone Optimizer and Wrapper Signatures

- **Pros**: Keeps `mu_dtype` typed strictly as `DTypeLike | None` rather than widening it to
  `MomentStorage = DTypeLike | StateCodec | None`.
- **Cons**: Requires threading and conflict-checking a new `state_codec=` keyword across 39 public optimizers and
  wrappers (all `mu_dtype`-accepting base transforms and wrappers, excluding `schedule_free_kron`), introduces
  overlapping controls (`mu_dtype=jnp.bfloat16` vs. `state_codec=CompandedCodec()`), and churns signature compatibility
  checks in `tests/compat/test_optimizer_signatures.py`.
- **Reason for Rejection**: Widening `mu_dtype` to `MomentStorage` backed by one shared `_resolve_moment_storage`
  validator reuses existing parameter plumbing across all standalone optimizers and wrappers with zero wrapper signature
  bloat.

### Alternative F: Flattening Tensors (`reshape(-1)`), Hardcoding `axis=-1`, or Shard-Dependent Axis/Padding Selection in `CompandedCodec`

- **Pros**: `reshape(-1)` compresses arbitrary tensor shapes with `size >= 32`; hardcoding `axis=-1` matches 2D Linear
  `(out, in)` layouts directly; shard-aware padding avoids fallback on odd dimensions.
- **Cons**: `reshape(-1)` triggers cross-device GSPMD All-Gathers on ND-sharded weights; hardcoding `axis=-1` fails on
  `Conv2d` `(O, I, 3, 3)` kernels (causing `32/3 ≈ 10.7x` padding inflation on `3x3` kernels or fallback to
  `fallback_dtype` on spatial convolution kernels whose trailing dimension is not divisible by 32); and choosing the
  group axis or padding from runtime local shard extent makes state shapes vary with mesh topology—breaking cross-mesh
  array checkpoint restore, `jax.eval_shape` byte-estimate parity, and `with_reference_sharding` whenever a shard splits
  a 32-element group.
- **Reason for Rejection**: Selecting the rightmost non-forbidden logical axis with `dim % 32 == 0` as a pure function
  of `(param.shape, forbidden_axes)` with zero padding keeps state shapes mesh-invariant, compresses `Conv2d` channel
  axes without padding, avoids topology-dependent checkpoint layouts, and lets tensor-parallel callers exclude sharded
  axes via `CompandedCodec(forbidden_axes=...)` while `_scale_sharding_like` prevents JAX init divisibility crashes.

### Alternative G: Deterministic-Only or Stochastic-Only `int8` Residual Rounding for `Split` Storage

- **Pros**: Deterministic-only rounding (FlashOptim round-half-away-from-zero) removes PRNG keys from `Split`
  altogether; stochastic-only rounding (HeavyBall `floor(scaled + U(0, 1))`) reduces stalling on small updates by
  default.
- **Cons**: Deterministic-only rounding truncates updates smaller than
  $0.5 \text{ ULP}_{\text{bf16+int8}} \approx 2^{-16} |p|$ at schedule tails with no unbiased opt-in, whereas
  stochastic-by-default rounding forces `rng` plumbing onto every `master_params="split"` step and standalone
  `SplitCodec` call while giving up FlashOptim's deterministic bit-reproducibility across reruns and meshes.
- **Reason for Rejection**: Driving `master_params="split"` residual rounding from `PrecisionConfig.parameter_rounding`
  (`"nearest"` default matching FlashOptim with zero RNG key; `"stochastic"` opt-in matching HeavyBall via
  `rng.stochastic_rounding`) and `SplitCodec(stochastic_rounding: bool = False)` supports both regimes without adding
  new config enum fields.

### Alternative H: Decaying 16-Bit `visible_params` Inside `bundle.tx.update` or Threading `master_residuals` Into Standalone `auxinax.optim`

- **Pros**: Decaying 16-bit `visible_params` needs no `extra_args` plumbing; threading `master_residuals` directly into
  individual decay functions avoids reconstructing `params_24` before `inner.update`.
- **Cons**: Decaying 16-bit `visible_params` discards the `int8` residual's lower 8 mantissa bits during
  $-\alpha_t \lambda \theta_t$ (introducing up to $\pm 0.5 \text{ ULP}_{\text{bf16}}$ drift per step relative to FP32
  masters, HeavyBall, and FlashOptim). Threading `master_residuals` through `optax.multi_transform`, `optax.partition`,
  `auto_partition_matrix_update`, and standalone `src/auxinax/optim/` fails because `optax.multi_transform` does not
  slice `extra_args`, `auto_partition_matrix_update` rejects `extra_args`, and 11+ optimizer families embed weight decay
  internally.
- **Reason for Rejection**: Placing one stateless `_with_split_master_params` intermediary inside `_chain_with_clipping`
  (after `clip_by_global_norm` and inside `accumulate_gradients` / `flora_multisteps`) and inside `wrap_with_averaging`
  provides 24-bit weights to all 17 of 18 `OptimizerName` plan families (every family except `schedule_free_adam`) and
  `EMA`/`SWA` with zero `master_residuals` leakage into `src/auxinax/optim/`, tested directly under the GPU Paired-Delta
  Transient HBM Ship Gate.

### Alternative I: Including a Speculative Latent-Free Grid-Projector Slot in `src/auxinax/_storage.py`

- **Pros**: Pre-allocates an internal hook in `_storage.py` for future direct latent-free quantized-grid parameter
  updates.
- **Cons**: Upstream `lignax.grids(model)` does not exist in `lignax v0.3.0`, and blockwise quantized grids depend on
  dynamic `frozen` scale arrays—a stateless `(x_f32, key) -> stored` signature without dynamic `frozen` threading would
  force closures over frozen scales and recreate Spec `02`'s multi-gigabyte XLA constant-embedding failure.
- **Reason for Rejection**: Defer any grid-projector slot until upstream `lignax.grids(model)` ships with its concrete
  dynamic-scale contract.

### Alternative J: Retrofitting `mu_dtype` and PRNG `key` Onto `shampoo`, `adafactor`, `lora_fa`, `lora_pro`, `dion*`, or `soap` in `3.0.0`

- **Pros**: Allows `StateCodec` to be accepted across every stateful optimizer in `auxinax.optim`.
- **Cons**: `shampoo` uses unnormalized heavy-ball accumulation ($m_t = \beta m_{t-1} + g_t$) incompatible with
  FlashOptim's unit-variance companding calibration and currently carries neither `mu_dtype` nor `key`; `adafactor`
  already factors second moments into row/column vectors; `lora_fa` and `lora_pro` target small adapters typically below
  `min_size = 4096`; `dion*` relies on low-rank error-feedback buffers that degrade under lossy compression; and `soap`
  rotates moments into new Kronecker eigenbases `Q` at each renewal interval without transporting codec group scales
  into the rotated coordinates.
- **Reason for Rejection**: Restricting `StateCodec` in `3.0.0` to optimizers where elementwise or grouped moment
  encoding is mathematically well-defined and raising `ValueError` elsewhere avoids silent divergence.

### Alternative K: Cutting `auxinax.integrations.lignax.LignaxQSpecCodec` in Favor of a Bare `FunctionalStateCodec`

- **Pros**: Eliminates `src/auxinax/integrations/lignax.py` and keeps all `lignax` usage in external user scripts.
- **Cons**: Pushes eight `QSpec`-to-optimizer invariants—`NF4` zero-code `7` (`0.0` vs. code `0 == -1.0`)
  initialization, `zero_point` and `0x7F` E8M0 scale initialization, non-finite scale poisoning, `Block` shape and
  `min_size` fallbacks on 1D biases and `Conv2d` kernels, asymmetric `(mu_spec, nu_spec)` pairing, stochastic PRNG key
  forwarding, `QSpec.to_dict()` checkpoint schema checks, and flat `EncodedStateLeaf.buffers` extraction from
  `QArray`—onto every researcher script.
- **Reason for Rejection**: Lazy PEP 562 `auxinax.integrations.lignax` adds zero import overhead for non-`lignax` users
  while packaging all `QSpec` invariants into one tested adapter.

### Alternative L: Silently Skipping BF16 QAT Latent Weights (`FakeQuantized`) Under `master_params="split"`

- **Pros**: Allows `compile_optimizer(plan, precision=bf16_split_master_precision())` to build on models containing BF16
  `FakeQuantized` latent weights by leaving those weights master-free.
- **Cons**: Feeding 7-mantissa-bit visible BF16 latent weights into a `>= 6-bit` forward fake-quantizer causes
  quantization-bin aliasing, and silently dropping 24-bit master accumulation on QAT latents when the caller requested
  split masters hides a misconfigured training run.
- **Reason for Rejection**: Failing fast with `ValueError` enforces FP32 latent weights for QAT (`FakeQuantized`) while
  allowing QLoRA setups (frozen integer `QArray` base weights + BF16 LoRA adapters) to use `master_params="split"`.

## Risks & Limits

- **Target-GPU XLA fusion and transient HBM ceiling:** Whether per-leaf decode/update/encode for `CompandedCodec`,
  `SplitCodec`, `Blockwise8Codec`, and `_with_split_master_params` stays fused in registers/SRAM depends on XLA GPU
  backend fusion and latency-hiding heuristics. Mitigated by eliminating tree-wide FP32 barriers (`keep_mu_f32=False`
  when raw `mu` is unused, rejecting `use_magma=True` with codecs, keeping `_with_split_master_params` strictly after
  `clip_by_global_norm` and inside `accumulate_gradients`) and qualifying both paired-delta
  (`make_finetune_update_step`) and unguarded single-pass (`opt_step` / `make_master_update_step`) HBM on RTX 4080 (16
  GB) and H100 SXM (80 GB) (Section 7.3). Default `CompandedCodec` and `master_params="split"` stay strictly within
  `<= 2.0 * max_leaf_fp32_bytes` across every tested tree and step form; on unpressured 80 GB H100 HBM (where working
  memory is `< 1.3%` of device memory), XLA's latency-hiding scheduler may overlap multi-leaf intermediates across
  `make_finetune_update_step`'s post-candidate rollback for `SplitCodec` (despite `0.00–0.01x` on unguarded `opt_step`
  and `make_master_update_step` and `+0.00x` on 16 GB RTX 4080) and across `2048`-block reductions for
  `Blockwise8Codec(quantizer="dynamic")`.
- **Updates smaller than the residual grid under deterministic `"nearest"` `Split` rounding:** With
  `parameter_rounding="nearest"` (FlashOptim default), parameter updates smaller than
  $0.5 \text{ ULP}_{\text{bf16+int8}} \approx 2^{-16} |p|$ round to zero at extreme learning-rate tails. Mitigated by
  supporting opt-in unbiased stochastic `int8` residual rounding via
  `bf16_split_master_precision(stochastic_rounding=True)` (`parameter_rounding="stochastic"`) and
  `SplitCodec(stochastic_rounding=True)`.
- **`SAM`/`ASAM` Pass-1 BF16 perturbation precision:** Under `master_params="split"`, `SAM`/`ASAM` computes Pass-1
  ascent perturbations on 2 B BF16 `visible_params` (keeping `master_residuals` immutable across Pass 1 and committing
  Pass 2 into 24-bit `(visible_params, master_residuals)`). Very small perturbation radii `rho` below BF16 half-ULP
  quantize on Pass 1; workloads requiring sub-BF16 Pass-1 ascent resolution should use `bf16_mixed_precision()`.
- **Groups crossing shard boundaries.** Choose groups and fallback from the global shape and forbidden axes so a reorder
  of the mesh preserves logical groups. When a plan leaf already has a named partition, the compiler warns if its local
  extent cuts a `CompandedCodec` group of the configured size. It checks both roles of a paired codec. Prefer complete
  groups per shard or exclude that axis. Scales may replicate and values may need communication. `LignaxQSpecCodec` has
  no such warning. On explicit meshes it can reshard a conflicting axis or replicate the input for a codebook. This
  differs from a packed model weight, whose `lignax.validate_sharding` contract rejects splits through a scale group or
  packing unit.
- **Sub-byte memory accounting.** `EncodedStateLeaf.nbytes`, state estimates and summary totals count logical
  `size * dtype.itemsize`. For native INT4 or UINT4 this is one byte per element. With `packed=True` count the actual
  UINT8 shape including each row's padding. XLA may already pack native sub-byte arrays on device.
  `optimizer_state_memory_summary(...).bytes_by_addressable_device` reads each
  [JAX device buffer size](https://github.com/jax-ml/jax/blob/main/jax/_src/array.py) and includes local replicas.
  Measure peak memory separately with the allocator. Arbitrary research `QSpec` configurations remain outside the
  transient HBM gate.
- **Subspace-projection codec boundary:** `galore_adamw` and `apollo_adamw` accept deterministic
  `SplitCodec(stochastic_rounding=False)` but reject `SplitCodec(stochastic_rounding=True)` (since neither carries a
  PRNG key) and grouped/blocked codecs (`CompandedCodec`, `Blockwise8Codec`, blocked `LignaxQSpecCodec`) with
  `ValueError` because reduced subspace shapes `(r, n)` may violate `min_size` or `dim % 32 == 0`.
- **Unpublished dependencies.** The [development group](../../pyproject.toml) requires `lignax>=0.3.0,<0.4.0` and
  `meristax>=3.0.0,<4.0.0`. The only package extra is `equinox`. Use
  [adjacent source checkouts](../getting-started.md#installation) for development and
  [candidate wheels](../dev/release-checklist.md#candidate-wheels) for clean integration checks until both releases are
  available on the index.
- **Custom codec template requirement on array checkpoints:** Array checkpoints (`array_storage.py`, validating
  JSON-canonical `EncodedStateLeaf.metadata()`) do not reconstruct custom `StateCodec` instances dynamically from JSON
  metadata, so callers must pass a matching template `OptimizerBundle` / `opt_state` to `load_array_state_checkpoint`.

______________________________________________________________________

## Non-Functional Requirements

- **Zero Base-Import & Lazy Integration Firewall:** Fresh-process `import auxinax`, `import auxinax.finetune`,
  `import auxinax.integrations`, and `import auxinax.integrations.lignax` with `lignax`, `meristax`, and `equinox`
  installed must leave `"lignax"`, `"meristax"`, and `"equinox"` absent from `sys.modules`. Isolated base installs
  (`uv run --no-project --isolated --with-editable . python -c "import auxinax"`) must succeed with `jax` and `optax`
  only.
- **CUDA-Graph Safety, Transient HBM, & Batched PRNG:** Zero top-level `jax.lax.cond` primitives may be introduced in
  any codec, split-master, or step-commit path (`tests/test_optimizer_performance.py`). Default `CompandedCodec`,
  `master_params="split"`, and `Blockwise8Codec(quantizer="symmetric_int8", stochastic_rounding=False)` stay within
  `<= 2.0 * max_leaf_fp32_bytes` across both paired-delta (`make_finetune_update_step`) and unguarded single-pass
  (`opt_step` / `make_master_update_step`) executables on RTX 4080 and H100 SXM, and `SplitCodec` stays within
  `<= 2.0 * max_leaf_fp32_bytes` on unguarded `opt_step` / `make_master_update_step` (Section 7.3). Stochastic codecs
  (`SplitCodec(stochastic_rounding=True)`, stochastic `LignaxQSpecCodec`) must batch/pre-split PRNG keys once across the
  leaf list per update rather than calling `jax.random.split` per leaf.
- **Multi-Device SPMD, Compiled Factor Placement, & Cross-Mesh Restore:** `jax.jit(tx.init)` inside `jax.set_mesh(mesh)`
  must place every `EncodedStateLeaf.buffers` child (`values`, `scale`, `zero_point`, `global_scale`, `residual`,
  `code`) and every `master_params="split"` `int8` residual directly on its target sharding (`with_reference_sharding` /
  `_scale_sharding_like`) immediately after initialization. `CompandedCodec` and deterministic `Split`
  (`parameter_rounding="nearest"`) must match across 1-device, 4-device global GSPMD
  (`XLA_FLAGS=--xla_force_host_platform_device_count=4`), and manual `shard_map` CPU meshes (with
  `jax.lax.axis_index(partition_axes)` key folding for stochastic split rounding under `shard_map`), and 4-device array
  checkpoints must restore onto 1-device and reshaped 2x2 meshes across all logical `CompandedCodec` and `Split`
  layouts.
- **Dual-Version CI Matrix:** All code, `EncodedStateLeaf` PyTree registrations, `ml_dtypes` `.view(np.uint8)` NPY
  serialization, and `ty` annotations (`"lignax.**"` in `allowed-unresolved-imports`) must pass across both
  `.gitlab-ci.yml`'s `test-minimum` (`jax==0.11.2`, `optax==0.2.8`) and newest CI dependency resolutions, alongside
  `ruff check`, `ruff format --check`, `mdformat --check --wrap 120`, `tests/compat/`, `tests/test_docs_snippets.py`,
  and `tests/test_examples.py`.

## Additional Resources

- [Spec 01: Quantization-Aware Parameter Routing, Wrapped-Layer Discovery, and Step Hooks](01-quantization-routing-and-steps.md)
- [Spec 02: QAT Recipes, Cautious AdamW, and Dynamic Feasibility Projection](02-qat-recipes-cautious-adamw-and-dynamic-projection.md)
- Package contracts and verification suites: [src/auxinax/EGM.md](../../src/auxinax/EGM.md),
  [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md),
  [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md),
  [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md), and
  [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md)
- [Public Stability Policy](../reference/stability.md), [Checkpoint Compatibility Guide](../reference/compatibility.md),
  and [Reference Trace Methodology](../../tests/reference/README.md)
- References:
  - Ozkara et al., [Stochastic Rounding for LLM Training](https://arxiv.org/abs/2502.20566) and
    [AdamW-SR](https://github.com/amazon-science/adamw-sr). Compare cast-back error separately from rounding of the
    first and second moments.
  - Li, Chen and Zhu, [Memory Efficient Optimizers with 4-bit States](https://arxiv.org/abs/2309.01507), their
    [implementation](https://github.com/thu-ml/low-bit-optimizers) and
    [TorchAO optimizers](https://github.com/pytorch/ao/blob/main/torchao/optim/README.md). For the local packed
    experiment, match the sign, grid, group axis and scale precision of each moment before comparing errors.
  - FlashOptim: *FlashOptim: Optimizers for Memory Efficient Training*
    ([arXiv:2602.23349](https://arxiv.org/abs/2602.23349)), pinned source
    [`databricks/flashoptim@43548ceebbbdb869c4ea9db7b21bba1cf9ae7004`](https://github.com/databricks/flashoptim/tree/43548ceebbbdb869c4ea9db7b21bba1cf9ae7004)
  - HeavyBall: pinned source
    [`HomebrewML/HeavyBall@44b4bb46483da14d81f2417c2bb39e0c9da42fb3`](https://github.com/HomebrewML/HeavyBall/tree/44b4bb46483da14d81f2417c2bb39e0c9da42fb3)
    (`heavyball/utils.py:_ULPState`, `_log_ulp`, `_scale_by_exp2`, `ECCConfig("bf16+8")`)
  - Dettmers et al., *8-bit Optimizers via Block-wise Quantization* (ICLR 2022,
    [arXiv:2110.02861](https://arxiv.org/abs/2110.02861))
  - Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NeurIPS 2023,
    [arXiv:2305.14314](https://arxiv.org/abs/2305.14314))
  - Zamirai et al., *Revisiting BFloat16 Training* ([arXiv:2010.06192](https://arxiv.org/abs/2010.06192))

## Future Improvements

- **Direct quantized parameter updates.** See the
  [QAT comparison](02-qat-recipes-cautious-adamw-and-dynamic-projection.md#future-improvements). Keep the second-moment
  experiments below independent of parameter rounding.
- **Adaptive log-space state.** [Adaptive log quantization](https://arxiv.org/abs/2608.22322),
  [optimizer code](https://github.com/yanfeiwong/adafactor-8bit) and
  [traces](https://github.com/yanfeiwong/al-quantization) motivate testing dynamic ranges in factored and projected
  states. Verify exact zeros, tails and scale metadata on each topology. Require less update error at equal total bytes
  before extending the codec family. Eight-bit results alone cannot justify a four-bit recipe.
- **Replayed dither.** [BReD](https://arxiv.org/abs/2611.33951) and
  [the reference implementation](https://github.com/ZhanHeshen/BReD) address recurrent EMA rounding error. Decoding
  needs the dither from the prior write. The current decoder gets no key. Include any replay counter in checkpoint
  bytes, verify stable global indices after resharding and check that rejected steps preserve it. Compare long zero and
  small-gradient sequences against ordinary stochastic rounding.
- **Rounding the preconditioner.** [ZIP-SR and ZE-EDEN](https://arxiv.org/abs/2610.12444) target the error in the next
  Adam direction. The [packed replay](../../benchmarks/optimizer_state/adamw8.py) is a baseline. No matching reference
  implementation was verified. Check each published rule independently on the cell next to zero, where a small state
  error can cause a large update. Require lower direction error and a benefit in time to target quality against
  companded moments with checkpointing and finite guards enabled.
- **Basis-rotated and error-feedback state codecs (`soap`, `dion*`):** Evaluate eigenbasis scale transport for
  Kronecker-rotated `soap` moments and error-feedback-compatible low-bit compression for `dion*` once reference
  convergence guarantees exist.
- **Fused bit-packed Pallas CUDA kernels for 4-bit moments:** Extend `LignaxQSpecCodec(packed=True)`'s pure-JAX storage
  bit-packing with fused Pallas CUDA unpack/update/pack kernels if researchers need sub-byte transient HBM ceilings on
  `NF4` and `NVFP4` optimizer states.
- **Standalone Lignax fine-tuning.** Evaluate a `lignax_finetune_plan` helper in `auxinax.integrations.lignax` for
  pure-JAX/Lignax fine-tuning without Meristax.
- **Distributed FP8/FP4 gradient compression and delayed scaling.** Evaluate communication codecs separately. Before
  promoting delayed FP8, verify checkpoint recovery of the observer state and stable projection labels across Auxinax,
  Lignax and Meristax.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
