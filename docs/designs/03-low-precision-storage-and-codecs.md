# Low-Precision Storage and State Codecs

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-14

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
shims (updating `docs/stability.md`, `docs/finetuning/compatibility.md`, `docs/releases/3.0.0.md`, and Specs `01`/`02`
in lockstep while keeping `tests/compat/public_api_v2.json` for historical API diffing), and unifying low-precision
state and master-weight storage across two audiences:

- **Tier 1 (Engineers using `auxinax.finetune`):** One-line low-memory parameter and moment policies—3-byte `bf16+int8`
  split master weights (`PrecisionConfig(master_params="split")` / `bf16_split_master_precision()`) and 1.0625-byte
  companded 8-bit EMA moments (`StateQuantizationConfig(enabled=True)`)—integrated across step builders, `SAM`/`ASAM`,
  `EMA`/`SWA`, array checkpoints, memory diagnostics, and atomic host offload without rewriting optimizer names or
  fragmenting configuration.
- **Tier 2 (Researchers using `auxinax.optim` and optional `auxinax.integrations.lignax`):** An immutable `StateCodec`
  and flat-buffer `EncodedStateLeaf` interface accepted via `mu_dtype` across standalone optimizers and wrappers (and
  via `StateQuantizationConfig(codec=...)` in fine-tuning plans), supporting `CompandedCodec` (1.0625 B/elem),
  HeavyBall-style 24-bit elementwise `SplitCodec` (3 B/elem), `Blockwise8Codec` (replacing `QuantizedBlocks`), custom
  user codecs, and lazy `LignaxQSpecCodec` (`FP8`/`MXFP8`/`NVFP4`/`NF4`) without modifying `lignax v0.1.2` or adding
  `lignax` to Auxinax's base import path.

### Cross-Library Ownership and Glossary

| Term / Symbol                                                                                                | Owner                           | Role                                                                                                                                                                                                                                             |
| :----------------------------------------------------------------------------------------------------------- | :------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Format` / `Encoding` / `QSpec` / `QArray` / `FakeQuantized` / `quantize` / `tree_nbytes` / `roles`          | `lignax` (`>=0.1.2`, unchanged) | Shared quantization grids, sub-byte packing, QAT `FakeQuantized(weight, quantizer)` latent wrappers, and model hygiene consumed by both `meristax` and `auxinax`. Zero changes required in `lignax v0.1.2` for Spec `03`.                        |
| `meristax` / `FineTunePlan` tags (`"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`) | `meristax`                      | Sibling Equinox model and fine-tuning plan library emitting parameter tags that separate QAT latent weights (which reject split masters) and learned quantizer scales/zero-points (forced FP32) from unquantized BF16 weights and LoRA adapters. |
| `_storage.py` (`_stochastic_round_bf16`, `_store_float_leaf`, `split_bf16_int8_*`)                           | `auxinax` (private)             | Shared leaf-level BF16 stochastic rounding, float-leaf storage, and FTZ/DAZ-safe integer-ALU `uint32` `bf16+int8` ULP split encode/decode primitives (ECC: error-compensation code residuals). Zero `lignax` imports.                            |
| `StateCodec` / `PairedStateCodec` / `EncodedStateLeaf` / `tree_state_nbytes`                                 | `auxinax.optim.codecs`          | Public immutable codec interface and flat-buffer PyTree container (`buffers: tuple[jax.Array, ...]`, `codec_id`, `role`, `logical_shape`, `metadata_items`, `nbytes`, JSON-canonical `metadata()`) with no mutable global registry.              |
| `CompandedCodec` / `SplitCodec` / `Blockwise8Codec`                                                          | `auxinax.optim.codecs`          | First-party codecs: FlashOptim `G = 32` companded 8-bit EMA moments, HeavyBall/FlashOptim 24-bit `bf16+int8` elementwise ECC moments, and BitsAndBytes `G = 2048` blockwise 8-bit moments (`adamw8`).                                            |
| `_FactorizedAdamWState` / `use_magma`                                                                        | `auxinax.finetune` / `optim`    | `_FactorizedAdamWState` is Auxinax's single-tree per-leaf-masked AdamW compiler fast path avoiding `MultiTransformState`. `use_magma` enables momentum-gradient cosine-agreement damping, which requires unencoded FP32 `mu`.                    |
| `_MasterStoragePolicy` / `bf16_split_master_precision` / `split_bf16_params` / `reconstruct_split_params`    | `auxinax.finetune`              | Unified master-weight storage policy covering `none`, `full_fp32`, and `split_bf16_int8` (2 B visible BF16 + 1 B `int8` residual in `FineTuneStepState.master_params`) with FP32 split/reconstruct utilities.                                    |
| `LignaxQSpecCodec`                                                                                           | `auxinax.integrations.lignax`   | Sole lazy PEP 562 `lignax`-importing bridge wrapping `lignax.quantize` / `QArray.dequantize` / `QSpec.to_dict()` into `StateCodec` + flat `EncodedStateLeaf.buffers` for researcher `FP8`/`MXFP8`/`NVFP4`/`NF4` moments.                         |
| `FlashOptim` / `HeavyBall` / `8-bit Optimizers`                                                              | References                      | FlashOptim (`arXiv:2602.23349`, `databricks/flashoptim@43548cee`: companded `G = 32` moments & 24-bit ULP split); HeavyBall (`HomebrewML/HeavyBall@44b4bb46`: `bf16+8` ECC); Dettmers et al. (`arXiv:2110.02861`).                               |

## The Problem

Six concrete memory, precision, distributed-sharding, and maintainability gaps limit low-precision training in Auxinax
after Specs `01` and `02`:

1. **Standard mixed-precision storage consumes 14 B/param while existing low-precision options leave an accuracy or
   family gap:** Standard BF16 AdamW with FP32 masters and FP32 moments holds 2 B visible BF16 + 4 B FP32 master + 8 B
   FP32 moments = **14 B/param** (~98 GB on a 7B model before gradients and activations). Master-free BF16 stochastic
   rounding drops parameter storage to 2 B/param, but limits weights to 7 mantissa bits (sensitive to small learning
   rates and unable to support deterministic replay). Existing `adamw8` (`G = 2048` dynamic codebook) applies strictly
   to AdamW, duplicates ~150 lines of `scale_by_adam` without `caution=True`, relies on `jnp.searchsorted` (which
   materializes intermediate index buffers on GPU), and leaves matrix and hybrid optimizers (`muon`, `normuon`,
   `aurora`, `prism`, `kron`) stuck on 2 B BF16 or 4 B FP32 moments. Pairing 3-byte `bf16+int8` split masters with
   1.0625-byte companded moments reduces AdamW parameter-plus-state storage from **14 B/param to ~5.125 B/param** (a 63%
   reduction) while retaining ~24-bit parameter precision.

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
   state walkers, missing PRNG key plumbing for `rounding="stochastic"`, and 2x HBM vs. packed byte discrepancies on
   unpacked 4-bit `ml_dtypes` arrays.

1. **Pre-PyPI `1.x`/`2.x` checkpoint-continuation shims carry dead complexity into the `3.0.0` baseline:** More than a
   dozen internal Rollfast `1.x` and pre-PyPI `2.x` manifest backfills, duplicate manifest alias keys, and
   `QuantizedBlocks` special cases remain in `serialization.py`, `_checkpoint_tree.py`, and `config.py`.

## Goals

- **Zero base-dependency regression and zero `lignax v0.1.2` edits:** Keep `import auxinax` and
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
  `nu`), 24-bit elementwise `SplitCodec`, and register-binary-search `Blockwise8Codec`; expose them via widened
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
  unguarded single-pass transient HBM, zero top-level `jax.lax.cond`, and ViT fine-tuning validation accuracy on GPU
  before switching `StateQuantizationConfig.codec`'s default to `"companded"` and tagging `3.0.0`.

## Non-Goals

- **Upstream `lignax` changes or base `lignax` dependency:** No edits to `../lignax` (`v0.1.2`), no `lignax` in base
  `[project.dependencies]`, and `[project.optional-dependencies].lignax` stays commented until `lignax 0.1.2` publishes.
- **Speculative latent-free quantized-grid parameter-update hooks:** Direct latent-free integer/float grid parameter
  updates (`lignax.grids(model)`) wait until `lignax` defines its dynamic-`frozen` grid API.
- **Retrofitting codecs onto non-EMA/factored/paired or incompatible state:** `shampoo`, `adafactor`, `lora_fa`,
  `lora_pro`, `dion`/`dion2`/`dion3`, `soap`, `ScheduleFreeState.z`, `SodaState.z0` (which stays in plain float
  `state_dtype`), `QUANT_PARAM_TERMS`, complex parameters, and `use_magma=True` remain on plain float moments in `3.0.0`
  (failing fast when given an incompatible `StateCodec`).
- **Pre-PyPI `1.x`/`2.x` checkpoint continuation:** Internal Rollfast `1.x` and pre-PyPI `2.x` checkpoint/manifest
  backfill shims are removed under the `3.0.0` `SCHEMA_VERSION = 1` reset rather than carried forward.
- **Distributed FP8/FP4 gradient compression and delayed-scaling `amax` history:** Owned by upstream `lignax` and
  `meristax` low-precision compute work.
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
    `(values, scales)` atomically per leaf and restores per-child shardings, and `reconstruct_split_params` recovers
    24-bit FP32 weights for export.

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
  - Configuration (c) compiles while forcing `"quant.scale"` and `"quant.zero_point"` moments unconditionally to
    `jnp.float32` (never downgraded to `fallback_dtype=jnp.bfloat16`), and records `fallback_reason` per leaf in
    `StateLeafSummary` and `OptimizerReport.state_policies`.

### CUJ 3: Tier-2 Standalone Researcher Composing `CompandedCodec`, `SplitCodec`, and `Blockwise8Codec` Across Optimizers and ConvNets

- **Given**: A standalone JAX/Equinox model containing Linear `(out, in)`, Conv2d `(512, 256, 3, 3)`, depthwise Conv2d
  `(512, 1, 7, 7)`, and 1D bias/norm leaves.
- **When**: The researcher runs `auxinax.muon(lr, mu_dtype=CompandedCodec())`,
  `auxinax.adamw(lr, caution=True, mu_dtype=CompandedCodec())`, `auxinax.adamw8(lr, caution=True)`, and
  `auxinax.galore_adamw(lr, mu_dtype=SplitCodec())` across 1-device and 4-device CPU meshes and replays pinned
  `HeavyBall` / `FlashOptim` CPU traces.
- **Then**:
  - `CompandedCodec` selects axis `1` (`in`) on Linear and standard Conv2d, axis `0` (`out`) on depthwise Conv2d, and
    `fallback_dtype` on biases/norms (`size < 4096`) with zero padding, zero cross-rank All-Gathers, identical grouping
    across 1- and 4-device meshes, and `values.shape == param.shape`.
  - `adamw8(lr, caution=True)` runs through unified `scale_by_adam` with `Blockwise8Codec` (register binary search) and
    matches pinned codebook behavior; `galore_adamw(..., mu_dtype=SplitCodec())` uses 24-bit elementwise state while
    `galore_adamw(..., mu_dtype=CompandedCodec())` raises `ValueError`.
  - Standalone `auxinax.muon_hyperball`, `soda_muon`, and `schedule_free_adam` forward `mu_dtype` without breaking
    `tests/compat/test_optimizer_signatures.py`.

### CUJ 4: Researcher Prototyping `MXFP8` and `NF4` Moments via Lazy `auxinax.integrations.lignax.LignaxQSpecCodec`

- **Given**: An environment with `lignax>=0.1.2` installed (and a separate base environment with only `jax` and `optax`
  installed). The researcher builds `codec = LignaxQSpecCodec(mu_spec=lignax.presets.mxfp8, nu_spec=lignax.presets.nf4)`
  (with default `packed=False`, or opt-in `packed=True` for bit-packed 4-bit HBM storage) and passes it either to
  `auxinax.adamw(lr, mu_dtype=codec)` or to
  `compile_optimizer(plan, state_quantization=StateQuantizationConfig(enabled=True, codec=codec))`.
- **When**: The researcher imports `auxinax` (and `auxinax.finetune`), initializes and steps the optimizer, inspects
  `optimizer_state_memory_summary` and `bundle.report`, and round-trips an array checkpoint.
- **Then**:
  - In a fresh process, `import auxinax`, `import auxinax.finetune`, `import auxinax.integrations`, and
    `import auxinax.integrations.lignax` keep `"lignax"`, `"meristax"`, and `"equinox"` absent from `sys.modules`;
    calling `LignaxQSpecCodec(...)` without `lignax` installed raises an `ImportError` naming `lignax>=0.1.2,<0.2.0`.
  - `LignaxQSpecCodec.__init__` validates dynamic `AbsMax`/`MinMax` ranges and `QSpec.to_dict()` eagerly; `tx.init`
    initializes `NF4` leaves with zero-code `7` (`0.0`, never `-1.0`) directly from `Encoding.layout` without FP32
    temporaries; 1D biases and incompatible `Conv2d` trailing axes fall back automatically to `fallback_dtype` with
    explicit `StateLeafSummary.fallback_reason`; `EncodedStateLeaf.buffers` stores flat JAX arrays matching live HBM
    byte accounting (`packed=False` default or `packed=True` opt-in); non-finite inputs poison group scales with `NaN`;
    and restoring an `MXFP8` checkpoint into an `NVFP4` template fails strict schema validation.

## Technical Plan (Architecture)

### Implementation Contracts

All components introduced or modified by Spec `03` obey six hard cross-cutting contracts:

1. **Import firewall and zero `lignax v0.1.2` edits:** `import auxinax`, `import auxinax.finetune`,
   `import auxinax.integrations`, and `import auxinax.integrations.lignax` load neither `lignax`, `meristax`, nor
   `equinox` into `sys.modules`. Only instantiating `LignaxQSpecCodec(...)` imports `lignax` at call time. Zero files in
   `../lignax` are modified.
1. **Pre-PyPI `3.0.0` `SCHEMA_VERSION = 1` baseline:** `SCHEMA_VERSION = 1` (`src/auxinax/finetune/config.py`) and
   `_VERSION = 1` (`src/auxinax/finetune/array_storage.py`) stay at `1`, while internal Rollfast `1.x` and pre-PyPI
   `2.x` manifest backfill shims and duplicate manifest alias keys are removed in one sweep (preserving active `3.0`
   named-field dataclass schemas).
1. **CUDA-graph-safe control flow and batched PRNG:** No top-level `jax.lax.cond` appears in any codec, split-master, or
   step-commit path. Deterministic codecs (`needs_prng_key(role) == False`) skip `jax.random.split` entirely; stochastic
   codecs pre-split PRNG keys once across the leaf list before running per-leaf maps to avoid per-leaf Threefry compile
   growth on GPU.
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
  │     and EMA/SWA receive exact 24-bit weights; zero master_residuals     │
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
  │  _commit_optimizer_result selects (visible, residuals, opt_state)       │
  └───────────────────────────┬─────────────────────────────────────────────┘
                              ▼
     _checkpoint_tree.py ("encoded_state_leaf")  │  offload.py (atomic leaf,
     array_storage.py (scalar-only value strip)  │  per-child sharding put)
```

### 1. Leaf-Storage Primitives and Half-Shifted ULP Split Math (`src/auxinax/_storage.py`)

`src/auxinax/_storage.py` is a private, zero-`lignax`-import module housing two leaf-level numeric primitives (without
any speculative latent-free grid-projector slot until `lignax.grids(model)` ships):

#### 1.1 Consolidated Float-Leaf Storage (`_stochastic_round_bf16`, `_store_float_leaf`, `_needs_bf16_stochastic_key`)

- Moves the existing integer-ALU `uint32` BF16 stochastic rounder (`_stochastic_round_bf16`, preserving `±inf` and
  setting quiet `NaN` bit `0x00400000`) from `src/auxinax/utils.py` into `_storage.py` (re-exported privately by
  `utils.py` so existing internal imports and tests keep working).
- Exposes `_store_float_leaf(x_f32, target_dtype, *, key=None, stochastic=False, preserve_complex=True)` to replace the
  six scattered `if dtype == jnp.bfloat16` stochastic-rounding store branches across `utils.py`, `adam.py`,
  `_matrix_runtime.py`, `psgd.py` (both `mu_dtype` and `precond_dtype`), `pion.py`, and `schedulefree.py`. Deterministic
  BF16 callers (`galore.py`, `apollo.py`, and `stochastic=False` parameter casts) pass `stochastic=False`; complex
  leaves promote to `jnp.complex64` rather than truncating imaginary parts.

#### 1.2 Half-Shifted ULP `bf16+int8` Split Encode/Decode (`split_bf16_int8_encode`, `split_bf16_int8_decode`, `split_bf16_int8_add_update`)

- Designed for numerical parity with `databricks/flashoptim@43548cee` (`_compute_ecc_bits`, `_apply_error_correction`)
  and `HomebrewML/HeavyBall@44b4bb46` (`_ULPState`, `_log_ulp`, `_scale_by_exp2`), to be verified against pinned CPU
  reference traces in `tests/reference/split_bf16_int8.json`.
- **Exact widening and log-ULP extraction:** Widen `bf16_hi` back to FP32 via `uint16 -> uint32 << 16` bitcast (so XLA
  cannot fold `f32 -> bf16 -> f32` into identity). Extract the biased 8-bit exponent $\text{exp} \in [0, 255]$ from
  `bf16_hi` and compute the half-shifted log-ULP $\ell_s = \text{where}(\text{exp} = 0, -133, \text{exp} - 134) - 1$;
  for all finite BF16 values ($\text{exp} \le 254$), $\ell_s \in [-134, 119]$ (non-finite $\text{exp} = 255$ is masked
  separately).
- **FTZ/DAZ-safe two-step scaling:** Apply
  $\text{scale}(x, s) = (x \cdot 2^{\lfloor s/2 \rfloor}) \cdot 2^{s - \lfloor s/2 \rfloor}$ for both encode
  ($s = -\ell_s$) and decode ($s = +\ell_s$). Every scale factor stays in $[2^{-67}, 2^{67}]$ ($2^{67}$ and $2^{-67}$
  sit well inside normal FP32), so $\ell_s = -134$ at `bf16 == 0.0` (such as `lora_B = 0`) never overflows FP32 or
  flushes subnormals under x86/GPU DAZ/FTZ.
- **Encode, decode, and fused add-update contracts:**
  - `split_bf16_int8_encode(x_f32, *, stochastic: bool = False, key: jax.Array | None = None) -> tuple[jax.Array, jax.Array]`:
    casts `bf16_hi = x_f32.astype(jnp.bfloat16)`, computes residual
    $e = \text{where}(\text{isfinite}(\text{hi}), x_{\text{f32}} - \text{hi}, 0)$, scales
    $z = \text{clip}(\text{scale}(e, -\ell_s), -1, 1) \cdot 127$, rounds deterministically via round-half-away-from-zero
    (`stochastic=False`, matching FlashOptim) or stochastically via $\lfloor z + U(0, 1) \rfloor$ (`stochastic=True`,
    matching HeavyBall `_ULPState`), clips to $[-127, 127]$, masks non-finite entries to `0`, and casts to `int8`.
  - `split_bf16_int8_decode(bf16_hi, int8_lo) -> jax.Array`: returns
    $\text{where}(\text{isfinite}(\text{hi}), \text{hi} + \text{scale}(\text{int8\_lo} / 127, \ell_s), \text{hi})$.
  - `split_bf16_int8_add_update(bf16_hi, int8_lo, delta, *, stochastic: bool = False, key: jax.Array | None = None) -> tuple[jax.Array, jax.Array]`:
    composes
    `split_bf16_int8_encode(split_bf16_int8_decode(bf16_hi, int8_lo) + delta.astype(jnp.float32), stochastic=stochastic, key=key)`
    in one leaf-local call.
- **Key numerical invariants:**
  - `x_f32 == 0.0` encodes to `(0.0_bf16, 0_i8)` and decodes to `0.0_f32`.
  - `|x_f32| in (bf16_max, f32_max]` sets `bf16_hi = ±inf`, `int8_lo = 0`, and decodes to `±inf` (avoiding
    `inf + 0 * inf = NaN`).
  - `NaN` propagates in `bf16_hi` with `int8_lo = 0` so `_tree_all_finite` catches overflow on the failing step.
  - `stochastic=True` requires `key is not None` (`ValueError` otherwise).

### 2. Public Immutable `StateCodec`, `PairedStateCodec`, Flat `EncodedStateLeaf`, and Built-In Codecs (`src/auxinax/optim/codecs.py`)

#### 2.1 `EncodedStateLeaf` (Single Flat-Buffer PyTree Container Replacing `QuantizedBlocks`)

- Declared `@dataclass(frozen=True, eq=False)` and registered via `jax.tree_util.register_pytree_with_keys` (no
  `__jax_array__`, deliberately omitting `.shape` and `.dtype` so `hasattr(leaf, "dtype")` array checks never
  misclassify it as a `jax.Array`).
- **Dynamic children:** `buffers: tuple[jax.Array, ...]` (strictly flat `jax.Array` / `np.ndarray` / `ShapeDtypeStruct`
  items—never nested third-party PyTrees—emitted with `SequenceKey(i)` keys).
- **Static `aux_data`:** `codec_id: str`, `role: Literal["mu", "nu"]`, `logical_shape: tuple[int, ...]`, and
  `metadata_items: tuple[tuple[str, Any], ...]` (normalized recursively into immutable hashable JSON-canonical values:
  `str`, `int`, `bool`, finite `float`, `None`, nested `tuple`s inside `aux_data` that serialize as JSON `list`s in
  `metadata()`).
- **Methods, properties, and helpers:**
  - `metadata() -> dict[str, Any]`: returns a strictly JSON-canonical dict (`list`, `dict`, `str`, `int`, `bool`, finite
    `float`, `None`—zero Python `tuple`s) validated eagerly at construction so `match_tree_schema` matches identically
    before and after JSON round-trips.
  - `nbytes -> int`: sums `int(buf.size * buf.dtype.itemsize)` across `self.buffers` (physical live HBM bytes).
  - Module-level predicate `_is_encoded_state_leaf(x: Any) -> bool` (not re-exported in top-level `auxinax.__all__`)
    shared by `_state_tree.py`, `adam.py`, `_matrix_runtime.py`, `diagnostics.py`, `state_migration.py`, `offload.py`,
    and `psgd.py`.
  - `tree_state_nbytes(tree) -> int` moves from `adam8.py` into `optim/codecs.py` (re-exported in `adam8.py` and
    `auxinax.optim`) and sums `EncodedStateLeaf.nbytes` and array leaf byte sizes.

#### 2.2 `StateCodec`, `PairedStateCodec`, and Divisibility-Safe Scale Sharding

- Every codec is a frozen, hashable `@dataclass(frozen=True)` with no mutable global registry:
  - `codec_id: str`
  - `ema_only: bool` (`True` for lossy 8-bit EMA codecs; `False` for 24-bit elementwise `SplitCodec`)
  - `fallback_dtype: DTypeLike | None` (`None` inherits `precision.moment_dtype` in `compile_optimizer` and resolves to
    `jnp.float32` in standalone `auxinax.optim`)
  - `needs_prng_key(role: Literal["mu", "nu"]) -> bool`
  - `inspect_leaf(param, *, role, forbidden_axes=(), resolved_fallback=jnp.float32) -> CodecLeafPlan` (pure static
    metadata query reporting whether the leaf encodes or falls back and the exact `fallback_reason`:
    `"below_min_size" | "incompatible_shape" | "non_real_dtype" | None`, plus `group_axis` when applicable)
  - `init_leaf(param, *, role, forbidden_axes=(), resolved_fallback=jnp.float32) -> jax.Array | EncodedStateLeaf`
  - `encode_leaf(x_f32, template_leaf, *, role, key=None) -> jax.Array | EncodedStateLeaf`
  - `decode_leaf(stored_leaf, *, role) -> jax.Array`
  - `to_dict() -> dict[str, Any]` (JSON-canonical manifest descriptor)
- `PairedStateCodec(mu: StateCodec, nu: StateCodec)` delegates every method by `role`
  (`ema_only = mu.ema_only or nu.ema_only`, `needs_prng_key(r)` delegates to `mu`/`nu`), replacing bare
  `(mu_codec, nu_codec)` tuples so `mu_dtype` never faces tuple-container ambiguity.
- **Divisibility-safe scale sharding (`_scale_sharding_like(param, scale_shape, *, reduced_axes=())`):** Constraining
  `scales` with raw `_tensor_factors.factor_sharding` crashes JAX sharding divisibility at `tx.init` whenever
  `(param.shape[group_axis] // D) % group_size != 0` (since `scales.shape[group_axis]` is not divisible by shard count
  $D$), on size-1 `Channel` reduced axes, or on `nvfp4` `(1, 1, ...)` `global_scale`. Instead, `optim/codecs.py`
  provides `_scale_sharding_like(param, scale_shape, *, reduced_axes=())`, which inherits `PartitionSpec[i]` from
  `param`'s sharding only when `i not in reduced_axes`, `scale_shape[i] > 1`, and `scale_shape[i]` is divisible by the
  product of mesh axis sizes named in `spec[i]`; otherwise it sets `spec[i] = None` (and places 0D or all-singleton
  `global_scale` buffers on `PartitionSpec()`).

#### 2.3 First-Party Codecs (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`)

- **`CompandedCodec(group_size: int = 32, scale_dtype: DTypeLike = jnp.bfloat16, min_size: int = 4096, fallback_dtype: DTypeLike | None = None, forbidden_axes: tuple[int, ...] = ())`**
  (`ema_only = True`, `needs_prng_key = False`):
  - Validates `group_size` as any `int` `>= 2` (default `32`, rejecting `bool`),
    `scale_dtype in {jnp.bfloat16, jnp.float16, jnp.float32}`, `min_size >= 0`, and valid integer `forbidden_axes`
    (negative axes normalized against `param.ndim` during `inspect_leaf` / `init_leaf`).
  - **Pure logical-shape axis selection (zero padding, cross-mesh portable):** If `param.size < min_size`,
    `param.ndim == 0`, or `param.size == 0`, returns a plain `resolved_fallback` array
    (`fallback_reason="below_min_size"`). Otherwise picks the rightmost axis `ax` not in `forbidden_axes` (union of
    codec-configured `self.forbidden_axes` and call-site `forbidden_axes`, such as `psgd.kron`'s `scanned_layers` axis
    `0`) such that `param.shape[ax] % group_size == 0` (`values.shape == param.shape`; `scales.shape` replaces
    `param.shape[ax]` with `param.shape[ax] // group_size`). If no non-forbidden axis divides `group_size`, falls back
    to `resolved_fallback` (`fallback_reason="incompatible_shape"`). During `tx.init` and `encode_leaf`, constrains
    `values` via `with_reference_sharding` and `scales` via `_scale_sharding_like(param, scales.shape)`. Exposing
    optional `forbidden_axes` allows tensor-parallel callers whose trailing axis is sharded to non-multiples of `32` to
    group along an unsharded axis deterministically across meshes.
  - **FlashOptim (`databricks/flashoptim@43548cee`) companding equations:**
    - *Role `"mu"` (`int8` `[-127, 127]`, softsign):* reshape axis `ax` to `(n_groups, G)`; compute group absmax
      $s_{\text{raw}} = \max |m_g|$; store finite-safe scale
      $s_{\text{stored}} = \text{where}(\text{isfinite}(s_{\text{raw}}), \text{clip}(\text{where}(s_{\text{raw}} > 0, s_{\text{raw}}, 1), s_{\text{floor}}, s_{\max}), s_{\text{raw}})$
      cast to `scale_dtype` where
      $s_{\text{floor}} = \max(\text{smallest\_normal}(\text{scale\_dtype}), \text{tiny}(\text{f32}))$ (preventing
      FTZ/DAZ zero division while propagating `NaN`/`±inf` into `scales`); normalize
      $u = \text{clip}(m_g / s_{\text{f32}}, -1, 1)$; apply softsign $y = 2u / (1 + |u|)$; quantize
      $q = \text{where}(\text{isfinite}(y), \lfloor 127 y + 0.5 \rfloor, 0)$ as `int8` (matching
      `databricks/flashoptim@43548cee`'s `tl.floor(mom_out + 0.5).to(tl.int8)` for reference-trace parity). Decode:
      $y = q / 127$, $u = y / (2 - |y|)$, $m = u \cdot s_{\text{f32}}$.
    - *Role `"nu"` (`uint8` `[0, 255]`, pre-absmax square root, no softsign):* clamp $v_+ = \max(v_{\text{f32}}, 0)$
      (preserving `NaN`/`+inf`), take $v_{\text{sqrt}} = \sqrt{v_+}$ **before** group absmax
      $s_{\text{raw}} = \max v_{\text{sqrt},g}$ (squaring scale dynamic range to match FlashOptim), store
      $s_{\text{stored}}$ identically, normalize $u = \text{clip}(v_{\text{sqrt},g} / s_{\text{f32}}, 0, 1)$, quantize
      $q = \text{where}(\text{isfinite}(u), \lfloor 255 u + 0.5 \rfloor, 0)$ as `uint8`. Decode:
      $v_{\text{sqrt}} = (q / 255) \cdot s_{\text{f32}}$, $v = v_{\text{sqrt}}^2$.
    - Default `scale_dtype=jnp.bfloat16` avoids FP16 underflow on small gradient norms (`1e-12` flushes to `0.0` in
      FP16), while `scale_dtype=jnp.float16` reproduces `databricks/flashoptim`'s FP16-scale kernel trace in
      `tests/reference/flashoptim_companded.json`.
- **`SplitCodec(stochastic_rounding: bool = False, min_size: int = 0, fallback_dtype: DTypeLike | None = None)`**
  (`ema_only = False`, `needs_prng_key = stochastic_rounding`):
  - Stores `buffers = (bf16_hi, int8_lo)` (3 B/elem) via `split_bf16_int8_encode` / `split_bf16_int8_decode`, zero
    block/axis/sharding restrictions; clamps decoded `"nu"` via `jnp.maximum(v_f32, 0.0)`.
- **`Blockwise8Codec(block_size: int = 2048, min_size: int = 4096, scale_dtype: DTypeLike = jnp.float32, fallback_dtype: DTypeLike | None = None, stochastic_rounding: bool = False, quantizer: Literal["dynamic", "symmetric_int8"] = "dynamic")`**
  (`ema_only = True`, `needs_prng_key = stochastic_rounding`):
  - Drops the unused pre-3.0 `block_layout` parameter, replaces `QuantizedBlocks` with `EncodedStateLeaf`
    (`buffers = (values, scales)`), preserves BitsAndBytes dynamic signed/unsigned and symmetric `int8` codebooks
    (`DYNAMIC_SIGNED_CODEBOOK_ID`, `DYNAMIC_UNSIGNED_CODEBOOK_ID`, `SYMMETRIC_INT8_CODEBOOK_ID`), and replaces
    `jnp.searchsorted` with an unrolled 8-step branchless binary search in registers (zero GPU index-buffer spill).
  - Because `Blockwise8Codec` reshapes leaves via `reshape(-1)` into `(blocks, 2048)` for BitsAndBytes parity, its
    sharding relies on GSPMD inference (which can All-Gather on ND-sharded tensors); ND-sharded SPMD workloads should
    use `CompandedCodec` instead.

#### 2.4 Per-Leaf Fused `scale_by_adam`, `adamw8` Collapse, and Matrix/Momentum Runtimes

- `scale_by_adam` accepts `mu_dtype: MomentStorage = None` and an optional per-leaf override prefix tree
  `leaf_storage: Any | None = None` (`None` inherits `mu_dtype`, while an explicit `DTypeLike` or `StateCodec` overrides
  individual leaves—supporting three simultaneous leaf targets inside single-tree `_FactorizedAdamWState`: encoded
  leaves, small non-exempt leaves falling back to `precision.moment_dtype`, and `QUANT_PARAM_TERMS`/`keep_fp32_tags`
  leaves forced to `jnp.float32`). When a `StateCodec` is active:
  - Rejects `use_magma=True` (`ValueError`) and complex parameters (`ValueError`).
  - **PRNG key seeding and splitting schedule:** `scale_by_adam(..., key=...)` stores `ScaleByAdamState.key`
    (initialized via existing `_fresh_prng_key(key)` defaulting to `jax.random.PRNGKey(42)` when `key is None`). During
    `update`, keys split once per step into `(mu_key, nu_key, next_key)` plus batched per-leaf keys only when
    `codec.needs_prng_key("mu")`, `codec.needs_prng_key("nu")`, `use_magma=True`, or BF16 float moments are active—
    performing `0` splits (`next_state.key == state.key`) otherwise (migrating
    `test_adam8_preserves_parent_and_stochastic_leaf_keys` to match).
  - Executes one per-leaf callback `(g, mu_stored, nu_stored, k_mu, k_nu) -> (adam_update_f32, mu_next, nu_next)`
    unpacked via `_unzip_leaf_tuple_tree(..., like=updates, is_leaf=_is_state_or_aux_leaf)` where
    `_is_state_or_aux_leaf(x)` (`_is_aux_leaf(x) or _is_encoded_state_leaf(x)`) treats `EncodedStateLeaf` atomically
    without modifying `utils._is_aux_leaf` (preserving `transforms.py:_select_state_tree` freeze behavior).
- `scale_by_adam8` and `adamw8` (`src/auxinax/optim/adam8.py`) collapse into thin wrappers constructing
  `Blockwise8Codec(...)` and delegating directly to `scale_by_adam` / `adamw` (returning `ScaleByAdamState` and gaining
  `caution: bool = False` and `partition_axis_names: AxisName | None = None`, the standalone `auxinax.optim` SPMD
  collective reduction axis-name argument corresponding to `partition_axes` in `auxinax.finetune`).
- `_prepare_first_moment_runtime` (`utils.py`, paired with codec-aware `_init_first_moment_tree` for `muon`, `normuon`,
  `trasmuon`, and `rmnp`) and `prepare_matrix_runtime_step` (`_matrix_runtime.py`, for `aurora` and `prism`) accept
  `StateCodec`, run per-leaf `decode -> EMA -> encode`, and accept `keep_mu_f32: bool = True`
  (`use_magma or has_fourier_conv` for `muon`; `False` for `normuon`, `trasmuon`, and `rmnp`;
  `not shape_nesterov or use_magma` for `aurora`; `True` for `prism`). When `keep_mu_f32=False`, they return a
  structure-matched `None`-leaf tree `jax.tree.map(lambda _: None, updates)` (preventing `jax.tree.map` `PyTreeDef`
  mismatches) while keeping `direction` / `target_for_shape` as the orthogonalization input tree. `psgd.kron` rejects
  `use_magma=True` with `StateCodec`, passes `forbidden_axes=(0,)` when `scanned_layers` is active, and routes
  `verbose=True` byte/element reporting through `tree_state_nbytes` and `EncodedStateLeaf.logical_shape`.

### 3. Standalone `mu_dtype` Validator, Codec-First `StateQuantizationConfig`, and Optimizer Compatibility Matrix

#### 3.1 Centralized Standalone Validator (`_resolve_moment_storage`)

- Every standalone optimizer and schedule wrapper accepting `mu_dtype` (and `soda` / `schedule_free` `state_dtype`)
  routes through
  `_resolve_moment_storage(mu_dtype, *, allow_ema_codec: bool, allow_split_codec: bool, preserve_none: bool = False, caller: str)`
  (`preserve_none=True` keeps `state_dtype=None` in `soda` and `schedule_free` so parameter leaf dtypes are preserved).
- Passing a raw 2-tuple raises `TypeError` directing callers to `PairedStateCodec(mu=..., nu=...)`; passing a
  `StateCodec` to an ineligible optimizer raises `ValueError` naming both the optimizer and the codec (never an opaque
  `TypeError` from `canonicalize_dtype`).
- All `MomentumAccumulator` transforms (`muon`, `normuon`, `trasmuon`, `aurora`, `prism`, `pion`, `rmnp`) enforce
  `allow_ema_codec=(momentum_accumulator == "ema")` (so `momentum_accumulator="heavy_ball"` rejects 8-bit EMA codecs
  with `ValueError` uniformly).

#### 3.2 Refactored Codec-First `StateQuantizationConfig` (`src/auxinax/finetune/config.py`)

Replaces the legacy AdamW8-only flat fields (`bits`, `block_size`, `block_layout`, `scale_dtype`, `min_size`,
`fallback_dtype`, `stochastic_rounding`) with direct codec composition:

```text
@dataclass(frozen=True)
class StateQuantizationConfig:
    enabled: bool = False
    codec: StateCodec | Literal["companded", "split", "blockwise"] = "companded"
    keep_fp32_tags: tuple[str, ...] = (
        "bias", "norm", "embed", "embedding", "prompt", "ia3", "scale_shift",
    )
```

- `resolved_codec() -> StateCodec`: resolves `"companded" -> CompandedCodec()`, `"split" -> SplitCodec()`,
  `"blockwise" -> Blockwise8Codec()`, or returns the supplied `StateCodec` instance (including `LignaxQSpecCodec` or a
  custom `StateCodec`).
- `to_dict()` / `from_dict()`: serializes
  `{"schema_version": SCHEMA_VERSION, "enabled": ..., "codec": codec.to_dict(), "keep_fp32_tags": ...}` with zero
  misleading `bits=8` or bitsandbytes codebook keys on `CompandedCodec` / `SplitCodec`. `from_dict()` uses a closed
  dispatch table over string shorthands and built-in `codec_id` dicts (`"companded"`, `"split"`, `"blockwise8"`,
  `"paired"`), and raises `ValueError` for `"lignax_qspec"` or custom `codec_id`s with an actionable message directing
  callers to reconstruct `LignaxQSpecCodec(QSpec.from_dict(...))` or instantiate their custom `StateCodec` directly.
- `fallback_dtype` inheritance: when `codec.fallback_dtype is None`, `compile_optimizer` resolves non-encoded leaves to
  `precision.moment_dtype` (eliminating the `bf16_master_free_precision()` collision), while
  `group_forces_fp32_moments(group)` (`QUANT_PARAM_TERMS`) and `keep_fp32_tags` leaves remain unconditionally forced to
  `jnp.float32`.
- **No `optimizer.name = "adamw8"` rewrite:** `compile_optimizer` keeps `optimizer.name` intact (enabling
  `OptimizerConfig(name="adamw", caution=True)` + `StateQuantizationConfig(enabled=True)` and retaining single-tree
  `_FactorizedAdamWState` via `scale_by_adam(..., leaf_storage=...)`). `adamw8_from_plan` explicitly constructs
  `StateQuantizationConfig(enabled=True, codec=Blockwise8Codec(...))` so it matches standalone `adamw8`.
  `FineTuneOptimizerRecipe` and eligible `*_from_plan` builders accept optional `state_quantization`.

#### 3.3 Optimizer, Codec, and Split-Master Compatibility Matrix (`3.0.0`)

| Optimizer / Method                                                              | Surface (`optim` / `finetune`)            | 8-Bit EMA Codecs (`Companded`, `Blockwise8`, `LignaxQSpec`) | `SplitCodec` (24-Bit Elementwise)                               | `master_params="split"`                                    | Notes / Buffers Kept FP32                                                                                                                                                                     |
| :------------------------------------------------------------------------------ | :---------------------------------------- | :---------------------------------------------------------- | :-------------------------------------------------------------- | :--------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `adamw`, `adamw8`                                                               | Both                                      | Supported                                                   | Supported                                                       | Supported                                                  | `QUANT_PARAM_TERMS` & `keep_fp32_tags` forced FP32; rejects `use_magma=True` with `StateCodec`.                                                                                               |
| `muon`, `normuon` (`muon_adam`, `normuon_adam`)                                 | Both                                      | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | Supported                                                  | `NorMuon` row/col `nu` stays FP32; matrix `mu` and AdamW fallback moments use codec.                                                                                                          |
| `contramuon`, `contranormuon`, `trasmuon`                                       | `optim`                                   | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | N/A (standalone `optim`)                                   | `ContraMuon` has `nu=None`; `ContraNorMuon` keeps NorMuon row/col `nu` in FP32.                                                                                                               |
| `aurora`, `prism` (`aurora_adam`, `prism_adam`), `riemannian_aurora`            | Both (`riemannian_aurora`: `optim`)       | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | Supported (`riemannian_aurora`: N/A)                       | Matrix `mu` and AdamW fallback moments use codec.                                                                                                                                             |
| `rmnp`                                                                          | `optim`                                   | `ema` only (`heavy_ball`: `ValueError`)                     | Supported                                                       | N/A (standalone `optim`)                                   | Default `momentum_accumulator="heavy_ball"` rejects 8-bit EMA codecs with `ValueError`.                                                                                                       |
| `kron` (`kron_adam`)                                                            | Both                                      | Supported (momentum `mu`)                                   | Supported (momentum `mu`)                                       | Supported                                                  | Preconditioner `Q` factors follow `precond_dtype`; rejects `use_magma=True` with `StateCodec`; `scanned_layers` passes `forbidden_axes=(0,)`.                                                 |
| `schedule_free_adam`, `schedule_free_{prism,aurora,kron}`                       | Both (`schedule_free_adam`) / `schedules` | Inner moments only (`z` stays float)                        | Inner moments only (`z` stays float)                            | Rejected (`ValueError`)                                    | `state_dtype` rejects `StateCodec` (`ValueError`); `schedule_free_kron` has no `mu_dtype`.                                                                                                    |
| `*_hyperball`, `soda_*`                                                         | `optim`                                   | Inner moments only                                          | Inner moments only                                              | N/A (standalone `optim`; step wrappers reject)             | Hyperball radii stay FP32; `SodaState.z0` keeps plain float `state_dtype`; step wrappers reject `HyperballState`/`SodaState`.                                                                 |
| `galore_adamw`, `apollo_adamw`, `pion`                                          | Both (`pion`: `optim`)                    | Rejected (`ValueError`)                                     | Supported (`galore`/`apollo`: deterministic only; `pion`: both) | Supported (`galore`/`apollo`) / N/A (`pion`, step rejects) | Rotated/Lie buffers fail fast on 8-bit EMA codecs; `galore`/`apollo` reject `SplitCodec(stochastic_rounding=True)` (`ValueError`) and receive 24-bit weights via `_with_split_master_params`. |
| `dion`, `dion2`, `dion3`, `soap`, `shampoo`, `adafactor`, `lora_fa`, `lora_pro` | Both                                      | Rejected (`ValueError`)                                     | Rejected (`ValueError`)                                         | Supported                                                  | Sparse error-feedback, heavy-ball `shampoo`, factored/paired adapters stay FP32 moments in `3.0.0`; all receive 24-bit weights via `_with_split_master_params`.                               |

### 4. Unified `_MasterStoragePolicy`, Stateless 24-Bit Split-Master Intermediary, and Split Parameter Helpers

#### 4.1 `PrecisionConfig`, `PrecisionReport`, and Recipe Updates (`config.py`, `_precision.py`, `recipes.py`)

- `PrecisionConfig.master_params` widens to `Literal["auto", "always", "never", "split"] = "auto"`.
- `PrecisionConfig.__post_init__` relaxes `parameter_rounding == "stochastic"` to allow
  `master_params in {"never", "split"}` (for `"never"`, rounds BF16 weights stochastically; for `"split"`, rounds `int8`
  residuals stochastically via HeavyBall `_ULPState`). Rejects `master_param_dtype != jnp.float32` when
  `master_params == "split"`.
- Adds `"master_split_bf16"` to `PrecisionMode` (`config.py`), updates `precision_report` (`_precision.py`) to emit
  `PrecisionReport(mode="master_split_bf16", master_params=True, master_param_dtypes=("int8",), cast_back="split_bf16_int8")`
  counting 1 B/elem on `bfloat16` leaves and 0 B on `>= float32` leaves (matching
  `estimate_optimizer_state_memory(..., include_master_params=True)` in `diagnostics.py`), and exports
  `bf16_split_master_precision(*, moment_dtype: Any = jnp.float32, loss_scale: Literal["none", "static", "dynamic"] = "none", stochastic_rounding: bool = False)`
  in `recipes.py`.

#### 4.2 Internal `_MasterStoragePolicy` and Public Split Utilities (`src/auxinax/finetune/_precision.py` & `step.py`)

Encapsulates `none`, `full_fp32`, and `split_bf16_int8` behind one policy object consumed by `init_finetune_step_state`,
`make_master_params`, `_resolve_master_params`, `_check_master_params`, `_commit_update`, `_make_stateful_master_step`,
`_make_sam_core`, and the standalone master step builders:

- `bundle.init(trainable)` ALWAYS receives `trainable` (never `int8` residuals).
- `make_master_params(trainable, precision)` under `"split"` allocates `zeros_like_preserving_sharding(leaf, jnp.int8)`
  on `bfloat16` leaves and `None` on `>= float32` leaves (`_check_master_params` validates exact shape, `int8` dtype on
  BF16 leaves, and `None` on `>= float32` leaves).
- `init_finetune_step_state(..., master_params: PyTree | None = None)` accepts optional step-0 `master_params` (such as
  precomputed `int8` residuals from `split_bf16_params`), validates them through `_check_master_params`, and seeds
  step-0 `EMA`/`SWA` buffers from `reconstruct_split_params(visible, master_params)` when `master_params="split"` so
  step-0 residuals are not discarded.
- Under manual `shard_map`, `_MasterStoragePolicy.commit_per_leaf` folds `jax.lax.axis_index(partition_axes)` into the
  stochastic rounding key when `master_params="split"` and `parameter_rounding="stochastic"`, matching existing BF16
  stochastic-rounding shard decorrelation.
- Forward/backward autodiff runs directly on 2 B BF16 `visible_params` (zero `_cast_tree_like` copy and zero FP32 master
  copy in the backward graph); for `SAM`/`ASAM`, Pass 1 perturbs `visible_params` and Pass 2 commits against
  `(unperturbed_visible_bf16, int8_residual)`.
- Public utilities exported from `auxinax.finetune`:
  - `split_bf16_params(fp32_params, *, template: PyTree | None = None, mask: PyTree[bool] | Callable[[jax.Array], bool] | None = None, stochastic: bool = False, key: jax.Array | None = None) -> tuple[PyTree, PyTree]`:
    `template` and `mask` are mutually exclusive (`ValueError` if both are passed). With `template`, real `float32`
    leaves whose corresponding `template` leaf has `dtype == jnp.bfloat16` split into `(bf16_visible, int8_residual)`
    while `>= float32` template leaves stay unchanged with `None` residuals. With `mask`, leaves marked `True` split and
    `False` stay unchanged with `None`. With neither, all real `float32` leaves split, existing `bfloat16` leaves map to
    `(leaf, zeros_like_preserving_sharding(leaf, jnp.int8))`, and `float64` leaves remain unchanged with `None`. In all
    modes, `None` and `optax.MaskedNode` are preserved and `complex*` or `float16` leaves raise `TypeError`.
  - `reconstruct_split_params(visible_params, master_residuals) -> PyTree`: reconstructs 24-bit FP32 weights on BF16
    leaves for export, PTQ, or evaluation.
  - `OptimizerBundle.apply_split_updates(visible, residuals, updates, *, key=None, stochastic=None, frozen=_UNSET) -> tuple[PyTree, PyTree]`:
    decodes `(visible, residuals)` per leaf in FP32, adds `updates`, applies `_apply_validated_projection` in FP32 when
    `project_params_fn` is set, and re-encodes `(next_bf16, next_int8)` per leaf using `stochastic` resolved from
    `precision_config.parameter_rounding`.

#### 4.3 Universal 24-Bit Weight Decay and `EMA`/`SWA` via Stateless `_with_split_master_params` Intermediary

- `OptimizerBundle.update(grads, state, params, **extra_args)` (and `update_with_status`) pops `"master_residuals"`
  using the exact isolation pattern Spec `02` established for `"frozen"`:
  - When `precision_config.master_params == "split"`, omitting `master_residuals` raises `ValueError` immediately
    (fail-closed).
  - Otherwise `master_residuals` is popped and discarded so inner `optax` transforms never receive unexpected kwargs.
- **Single stateless intermediary (`builders.py` & `averaging.py`):** Rather than threading `master_residuals` into
  `optax.multi_transform`, `optax.partition`, `auto_partition_matrix_update`, or standalone `src/auxinax/optim/`
  transforms (`builders.py` does not call `optax.add_decayed_weights` directly, and standalone optimizers embed decay
  and parameter-reading logic internally), `builders.py` wraps `base_tx` inside `_chain_with_clipping` (strictly *after*
  `clip_by_global_norm` and *inside* `accumulate_gradients` / `flora_multisteps`) with one stateless
  `_with_split_master_params(inner, *, enabled: bool)` `GradientTransformationExtraArgs`:
  - Outer gradient accumulation loops hold only 3 B/param `(visible_params, master_residuals)` with zero FP32 weights
    crossing `while_loop` boundaries.
  - Inside the accumulation boundary, `_with_split_master_params` pops `master_residuals`, computes pure elementwise
    `params_24 = reconstruct_split_params(params, master_residuals)`, and passes `params_24` as `params` to
    `inner.update(updates, state, params_24)`. All 17 of 18 `OptimizerName` plan families (every family except
    `schedule_free_adam`) receive 24-bit weights matching `FlashAdamW` and `HeavyBall` 24-bit decay equations within
    reference-trace floating-point tolerances, with zero `master_residuals` edits to `src/auxinax/optim/`.
  - `wrap_with_averaging` (`averaging.py`) applies the same leaf-local
    `reconstruct_split_params(params, master_residuals) + base_u` before optional `project_params_fn` and `EMA`/`SWA`
    updates; under `jax.jit`, XLA CSE merges the pure elementwise decode across decay, averaging, and commit, verified
    directly by the GPU Paired-Delta Transient HBM Ship Gate.

#### 4.4 Fail-Fast Validation Guards for `master_params="split"`

Rejects at `PrecisionConfig` / `validate_precision` / `compile_optimizer` / step-build time with `ValueError`:

- Any `float16` or complex trainable leaf; zero `bfloat16` trainable leaves (matching
  `parameter_rounding="stochastic"`).
- `ScheduleFreeConfig` in `compile_optimizer`, and `ScheduleFreeState`, `HyperballState`, `SodaState`, or
  `ScaleByPionState` via a shared `_validate_split_optimizer_state(opt_state)` check in `init_finetune_step_state` and
  all master-aware step builders.
- Direct-parameter step helpers (`make_update_step`, `make_plan_update_step`, `make_loss_bundle_update_step`,
  `make_accumulating_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`, `make_sam_step`,
  `make_stateful_sam_step`) fail fast via `_check_direct_precision` when
  `bundle.precision_config.master_params == "split"`.
- Any active BF16 QAT latent leaf: both on `plan.trainable` inside `compile_optimizer` (checking `QUANT_LATENT_TERMS`
  `{"quant.latent", "latent_weight"}` **and** passive wrapper detection) and on standalone parameter trees outside
  plans, reusing a generalized passive `lignax.roles` check in `src/auxinax/utils.py` and
  `src/auxinax/optim/dimension_numbers.py`'s `_is_weight_wrapper(node, parent_key=None)` (matching strictly
  `{GetAttrKey("weight"), GetAttrKey("quantizer")}`, never false-positiving on generic `.weight` wrappers).
- RNG-free standalone master step builders (`make_master_update_step`, `make_loss_scaled_master_update_step`) support
  `master_params="split"` when `parameter_rounding == "nearest"` and reject `parameter_rounding == "stochastic"` via
  existing `_require_rng_free_rounding`.

### 5. Pre-PyPI `3.0.0` Schema Reset, Checkpoint Metadata, Atomic Offload, Diagnostics, and Migration

#### 5.1 Pre-PyPI `3.0.0` `SCHEMA_VERSION = 1` Shim Sweep

- Retains `SCHEMA_VERSION = 1` (`config.py`) and `_VERSION = 1` (`array_storage.py`) while removing internal Rollfast
  `1.x` and pre-PyPI `2.x` manifest and tree-schema backfill shims, duplicate manifest alias keys, legacy
  update-equation string normalizers (`_validate_update_equations`, which bridged pre-3.0 manifest equation
  descriptors), legacy `QuantizedBlocks` branches, and `_LEGACY_CHECKPOINT_ERROR` (failing deterministically on any
  non-matching `_CHECKPOINT_FORMAT`).
- **Retains `_FIELD_SCHEMA_DATACLASSES`** in `_checkpoint_tree.py` (`RNGStreams` \[`FineTuneStepState.rng`\] and
  `StepCounters`; `AccumulationState` and `FineTuneStepState` continue serializing via `"registered_pytree"`), removing
  only `_matches_zero_array_dataclass_pair`, `_is_valid_zero_array_schema`, and the zero-array `dataclass` branch in
  `restore_tree`. Exact canonical manifest keys and symbol removals are itemized in
  [Detailed Implementation Plan](#detailed-implementation-plan).

#### 5.2 Checkpoint Schema and Manifest Hash Fix (`_checkpoint_tree.py`, `array_storage.py`, `serialization.py`)

- Adds a dedicated `"encoded_state_leaf"` kind to `describe_tree`, `match_tree_schema`, and `restore_tree` recording
  `{"kind": "encoded_state_leaf", "type": ..., "codec_id": ..., "role": ..., "logical_shape": list(...), "metadata": node.metadata(), "children": [...]}`.
  `match_tree_schema` checks `"metadata"` using type-strict recursive equality (`type(a) is type(b)`, so `1 != True` and
  `0 != False`). `restore_tree` rebuilds exclusively from the trusted local `template`'s `aux_data` and restored child
  arrays (never calling untrusted constructors).
- Fixes `array_storage.py:_schema_without_scalar_values` to omit `"value"` **strictly when
  `schema.get("kind") == "scalar"`**, never inside codec `metadata` dicts.
- `serialization.py` (`make_state_checkpoint` and `_validate_checkpoint_schema`) requires `master_params` when
  `precision.master_params in {"always", "split"}` and requires `FineTuneStepState.rng` (`RNGStreams`) when
  `precision.parameter_rounding == "stochastic"` (`opt_state` already carries `ScaleByAdamState.key` for stochastic
  moment codecs).

#### 5.3 Atomic Offload, State Diagnostics, Traced Estimation, and Migration

- **`offload.py`:** All four functions (`offload_optimizer_state` host/device paths,
  `restore_offloaded_optimizer_state`, `state_offload_manifest`) traverse with `is_leaf=_is_offload_leaf`
  (`EncodedStateLeaf` or array-like), measuring `leaf.nbytes >= policy.min_bytes` atomically, issuing one batched async
  `jax.device_get` over all eligible child buffers, and restoring each child array onto its corresponding `reference`
  child's `sharding` (`values.sharding` vs. `scales.sharding`) when `reference` is provided (or `policy` device
  placement otherwise).
- **`diagnostics.py` & `state_estimation.py`:**
  - During `compile_optimizer`, `OptimizerBundle` records a lightweight static per-parameter-path codec-plan lookup map
    `(codec_id, group_axis, fallback_reason)` (covering `"below_min_size"`, `"incompatible_shape"`, `"non_real_dtype"`,
    `"quant_param_terms"`, and `"keep_fp32_tags"`), allowing `optimizer_state_memory_summary` and
    `estimate_optimizer_state_memory` to report `fallback_reason` accurately even when fallback leaves are plain
    `jax.Array`s.
  - `_summarize_leaf` inspects placement across **all** children of `EncodedStateLeaf`, distinguishing expected
    reduced-axis or halo scale replication under `_scale_sharding_like` from unintended full-leaf replication
    (`"mixed_placement"`, while `OptimizerStateMemorySummary` sums bytes per child buffer into `replicated_bytes`,
    `globally_sharded_bytes`, and `unsharded_bytes` so those three buckets always sum to `total_bytes`).
    `StateLeafSummary` (in `diagnostics.py`) adds `codec_id: str | None`, `group_axis: int | None`, and structured
    `fallback_reason: str | None`. `OptimizerReport.warnings` emits an actionable warning when any large (`>= min_size`,
    non-exempt) leaf falls back due to shape or when a sharded `group_axis` has `local_extent % group_size != 0`.
  - Adds JIT-safe, SPMD-aware `codec_state_health(state, *, master_residuals=None, partition_axes=None)` reporting
    non-finite scale/value counts, `zero_scale_fraction` (`scales == 0.0`), `floor_clamped_scale_fraction`
    (`scales <= s_floor`), `all_zero_group_fraction`, and optional `split_residual_saturation_fraction` (`|r| == 127`
    when `master_residuals` is supplied), and updates `low_precision_update_metrics(..., master_residuals=None)` for
    split residuals.
  - Unconditionally enables `_uses_traced_state_estimate` whenever `state_quantization.enabled` is `True`, requires
    `not bundle.quantization_config.enabled` inside `diagnostics.py`'s `is_plain_kron` guard so codec-enabled
    `kron_adam` never bypasses traced estimation, updates `builders.estimate_optimizer_state` to trace per-leaf
    `resolved_codec.init_leaf` via `jax.eval_shape` + `tree_state_nbytes`, and deletes the duplicate analytic `adamw8`
    byte estimators (`AdamW8MomentEstimate`, `estimate_adamw8_moment_leaves`, `_estimate_adamw8_moment_leaves`).
- **`state_migration.py`:** Updates the local `normalize_adamw_core` check in `_migrate_state_tree` for codec-enabled
  `_FactorizedAdamWState`, checks `EncodedStateLeaf` buffer count, shapes, and dtypes inside `_compatible_leaf`
  alongside `(codec_id, role, logical_shape, metadata())`, and on codec or FP32-vs-codec transitions between stages
  fails under `strict=True` and resets mismatched moments appending an explicit reason to `StateTransferReport.warnings`
  under `strict=False` (no silent lossy transcoding).

### 6. Lazy PEP 562 `auxinax.integrations.lignax` and `LignaxQSpecCodec` (`src/auxinax/integrations/`)

#### 6.1 Lazy PEP 562 Integrations Package (`src/auxinax/integrations/__init__.py`)

- Converts eager `from . import meristax` to PEP 562 `__getattr__` + `__dir__` + `if TYPE_CHECKING:` over
  `__all__ = ("lignax", "meristax")`, so importing `auxinax.integrations.lignax` does not load
  `auxinax.finetune`/`meristax` and vice versa.
- Adds `"lignax.**"` to `[tool.ty.analysis].allowed-unresolved-imports` in `pyproject.toml`, keeping
  `[project.optional-dependencies].lignax` commented next to `meristax` until `lignax 0.1.2` publishes on PyPI.

#### 6.2 `LignaxQSpecCodec` (`src/auxinax/integrations/lignax.py`)

- **Constructor:**
  `LignaxQSpecCodec(mu_spec: QSpec, nu_spec: QSpec | None = None, *, min_size: int = 4096, fallback_dtype: DTypeLike | None = None, packed: bool = False)`.
- **Lazy import & eager validation:** Imports `lignax` inside `__init__` (raising `ImportError` naming
  `lignax>=0.1.2,<0.2.0` if absent—never advising the commented `auxinax[lignax]` extra). Eagerly rejects `Fixed` and
  `Learned` range estimators (`ValueError`), calls `spec.to_dict()` up front (catching `(TypeError, ValueError)` and
  raising `ValueError` on non-JSON-serializable custom estimators), and emits a stateless `UserWarning` when
  `nu_spec is None` and `mu_spec` uses a signed format (as signed formats halve resolution on non-negative `nu`, with
  zero hidden mutable warn-once state).
- **`init_leaf`:** Checks `size >= min_size`, real dtype, `forbidden_axes` against axes reduced by
  `spec.encoding.scales` (`fallback_reason="incompatible_shape"` if any forbidden axis is reduced), and logical
  `lignax.spec.compute_blocked_view` validity (keeping state shapes purely logical and mesh-invariant). Allocates flat
  `EncodedStateLeaf.buffers` directly from `spec.encoding.layout(param.shape, "float32", packed=packed)` without
  materializing FP32 zeros:
  - Fills `values` with the format's zero-code index (`argmin(|levels|)` for `CodebookFormat` so `NF4` starts at code
    `7 == 0.0`, lane-packed with zeroed trailing pad lanes when `packed=True`; `0` otherwise).
  - Initializes `scale` / `global_scale` with `1.0` (using `uint8(0x7F)` bitcast for `float8_e8m0fnu` for `jax==0.11.1`
    compatibility) and allocates `zero_point` (zeros in `layout.zero_point.dtype`) whenever
    `layout.zero_point is not None`.
  - Keeps `packed` a pure function of `(spec, param.shape)` (never mutating `packed` or `values.shape` based on runtime
    device shard count `D`), constraining `values` via `with_reference_sharding` when `packed=False` and via
    `_scale_sharding_like(param, values.shape)` when `packed=True` (replicating `axis=-1` if packed trailing extent is
    not divisible by `D`, preserving cross-mesh checkpoint portability and `eval_shape` byte parity), and constraining
    `scale` / `zero_point` via `_scale_sharding_like` (`PartitionSpec()` on `global_scale`).
- **`encode_leaf` / `decode_leaf` and non-finite scale poisoning:**
  - `encode_leaf` calls `lignax.quantize(x_f32, spec, key=key)` (with
    `needs_prng_key(role) = (spec.rounding == "stochastic")`), calls `.pack()` when `packed=True`, and checks
    per-group/tensor finiteness on `x_f32`: whenever any element in a group is non-finite, it poisons that group's
    `scale` (or `global_scale`) entry with `NaN` (`uint8(0xFF)` bitcast for `float8_e8m0fnu`, `jnp.nan` for floating
    scale dtypes) so `lignax v0.1.2`'s finite clamping on `e8m0`/`fp8`/`fp4` cannot mask overflow from
    `_tree_all_finite` under Contract 6. Active non-`None` `QArray` arrays
    `(values, scale, [zero_point], [global_scale])` are stored flat in `EncodedStateLeaf.buffers`.
  - `decode_leaf` re-wraps those arrays into a transient `QArray(..., packed=packed, pad_last=pad_last)` (zero-copy) and
    calls `.dequantize()`.
  - Live HBM byte accounting matches physical `EncodedStateLeaf.nbytes` (`1 B/elem + scales` at default `packed=False`,
    or `0.5 B/elem + scales` for 4-bit formats with `packed=True`), with tests verifying `ml_dtypes`
    `fp8`/`fp4`/`int4`/`e8m0` `.view(np.uint8)` NPY checkpoint round-trips.

### 7. Public API, Checkpoint Schema Summary, and Hardware Ship Gates

#### 7.1 Public API and Checkpoint Schema Summary

| Surface                                  | New / Updated Public Symbols                                                                                                                                                                                                                                                                                                                                                                                                                                 | Removed / Replaced Pre-3.0 Symbols                                                                                                                                                     |
| :--------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auxinax.optim.codecs` & `auxinax.optim` | `auxinax.optim.codecs` exports `StateCodec`, `PairedStateCodec`, `EncodedStateLeaf`, `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `MomentStorage`, `tree_state_nbytes` (`auxinax.optim.__all__` remains submodule-only, adding `"codecs"`; top-level `auxinax` re-exports user-constructed codec types `StateCodec`, `PairedStateCodec`, `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`; `_is_encoded_state_leaf` stays internal to `optim.codecs`) | Replaces `QuantizedBlocks`, `BlockLayout`, `CodebookQuantizer`, `quantize_blocks`, `dequantize_blocks`, `quantized_nbytes`, `estimate_quantized_moment_bytes` (`adam8.py`)             |
| `auxinax.optim.adam` / `adam8`           | `scale_by_adam(..., leaf_storage=None)` & `adamw`/`adamw8` accepting `mu_dtype: MomentStorage`, `caution=False`, `partition_axis_names=None`; `adam8.py` keeps codebook constants and re-exports `tree_state_nbytes`                                                                                                                                                                                                                                         | Replaces `ScaleByAdam8State` (unified into `ScaleByAdamState`); removes duplicated `scale_by_adam8` loop                                                                               |
| `auxinax.finetune`                       | `PrecisionConfig(master_params="split")`, `PrecisionMode` (`"master_split_bf16"`), `bf16_split_master_precision`, `split_bf16_params`, `reconstruct_split_params`, `OptimizerBundle.apply_split_updates`, codec-first `StateQuantizationConfig(enabled, codec, keep_fp32_tags)`, `codec_state_health`, `StateLeafSummary.{codec_id, group_axis, fallback_reason}`                                                                                            | Strips pre-PyPI `1.x`/`2.x` manifest/schema backfills, duplicate manifest alias keys, `_LEGACY_CHECKPOINT_ERROR`, and analytic `adamw8` estimators (keeps `_FIELD_SCHEMA_DATACLASSES`) |
| `auxinax.integrations`                   | Lazy PEP 562 `auxinax.integrations.{meristax, lignax}`, `LignaxQSpecCodec`                                                                                                                                                                                                                                                                                                                                                                                   | Replaces eager `meristax` import in `integrations/__init__.py`                                                                                                                         |

#### 7.2 Hardware Ship Gates

Executed during local workstation iteration (single consumer Ada/Ampere GPU, `>= 16 GB` VRAM) and qualified on cloud
data-center GPUs (Nebius Hopper H100/H200, `>= 80 GB` HBM) before tagging `3.0.0`:

1. **Transient HBM Gate (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `master_params="split"`):** On a synthetic
   gradient-only ViT-Base/Large parameter tree (eliminating forward/backward activation noise) with
   `gradient_dtype=bfloat16` and `float32`:
   - *Paired-delta gate (`make_finetune_update_step`, `donate_argnums=(0, 1)`, `nonfinite="skip"`):*
     `temp_size_in_bytes(codec_or_split_step) - temp_size_in_bytes(matched_baseline_step) <= 2.0 * max_leaf_fp32_bytes`,
     where `matched_baseline_step` uses `moment_dtype=jnp.bfloat16, state_quantization.enabled=False` when evaluating
     moment codecs and `master_params="never"` when evaluating `master_params="split"`. (Because
     `make_finetune_update_step` runs post-candidate `_tree_all_finite` rollback unconditionally regardless of
     `gradient_policy.nonfinite`, paired delta cancels baseline rollback double-buffering.)
   - *Unguarded single-pass absolute gate (`make_master_update_step`, `donate_argnums=(0, 1)`, `nonfinite="none"`):*
     `temp_size_in_bytes <= 2.0 * max_leaf_fp32_bytes` above donated I/O aliasing, confirming zero whole-model FP32
     moment or master-parameter temporaries.
   - Zero top-level `jax.lax.cond` verified via HLO/jaxpr inspection (`tests/test_optimizer_performance.py`).
   - If a first-party codec fails after removing Python/HLO barriers, author a Pallas CUDA kernel (dual-tested across
     `jax==0.11.1` and newest JAX) or cut the failing codec before tagging `3.0.0`. `LignaxQSpecCodec` is explicitly
     exempt from the `<= 2.0x` gate.
1. **ViT Fine-Tuning Convergence Gate:** On a Meristax ViT fine-tuning workload on Nebius GPU (`>= 3` seeds),
   `bf16_split_master_precision()` + `CompandedCodec` must stay within `<= 0.2` percentage points (or 1 standard
   deviation across seeds) of `bf16_mixed_precision()` (FP32 masters + FP32 moments) and match or beat
   `bf16_master_free_precision()` (2 B BF16 stochastic rounding) on validation accuracy. `StateQuantizationConfig.codec`
   switches its default to `"companded"` only once both GPU gates pass.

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
  `3.0.0` reset (documented across `docs/stability.md`, `docs/finetuning/compatibility.md`, and
  `docs/releases/3.0.0.md`) provides a uniform `v1` baseline for `3.0.0`.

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
  altogether; stochastic-only rounding (HeavyBall `floor(scaled + U(0, 1))`) prevents sub-24-bit update stalling by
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
- **Cons**: Upstream `lignax.grids(model)` does not exist in `lignax v0.1.2`, and blockwise quantized grids depend on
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
  backend fusion heuristics. Mitigated by eliminating tree-wide FP32 barriers (`keep_mu_f32=False` when raw `mu` is
  unused, rejecting `use_magma=True` with codecs, keeping `_with_split_master_params` strictly after
  `clip_by_global_norm` and inside `accumulate_gradients`) and enforcing both the paired-delta
  (`make_finetune_update_step`) and unguarded single-pass (`make_master_update_step`) GPU HBM ship gates
  (`<= 2.0 * max_leaf_fp32_bytes`) before switching `StateQuantizationConfig.codec`'s default to `"companded"`, with a
  Pallas CUDA kernel fallback or pre-tag deferral if any first-party codec spills.
- **Sub-24-bit update truncation under deterministic `"nearest"` `Split` rounding:** With `parameter_rounding="nearest"`
  (FlashOptim default), parameter updates smaller than $0.5 \text{ ULP}_{\text{bf16+int8}} \approx 2^{-16} |p|$ round to
  zero at extreme learning-rate tails. Mitigated by supporting opt-in unbiased stochastic `int8` residual rounding via
  `bf16_split_master_precision(stochastic_rounding=True)` (`parameter_rounding="stochastic"`) and
  `SplitCodec(stochastic_rounding=True)`.
- **`SAM`/`ASAM` Pass-1 BF16 perturbation precision:** Under `master_params="split"`, `SAM`/`ASAM` computes Pass-1
  ascent perturbations on 2 B BF16 `visible_params` (keeping `master_residuals` immutable across Pass 1 and committing
  Pass 2 into 24-bit `(visible_params, master_residuals)`). Very small perturbation radii `rho` below BF16 half-ULP
  quantize on Pass 1; workloads requiring sub-BF16 Pass-1 ascent resolution should use `bf16_mixed_precision()`.
- **GSPMD boundary halo when sharding `group_axis` to non-multiples of `32`:** Because `CompandedCodec` and
  `LignaxQSpecCodec` select grouping and fallback purely from logical `(param.shape, forbidden_axes)` so `eval_shape`,
  `tx.init`, and cross-mesh checkpoints remain mesh-invariant, sharding a grouped axis across $D$ devices such that
  `(param.shape[group_axis] // D) % group_size != 0` replicates `scales` along that axis via `_scale_sharding_like`
  (avoiding JAX init divisibility crashes) while incurring a local GSPMD boundary halo on `values`. Mitigated by
  emitting an actionable `OptimizerReport.warnings` diagnostic advising operators to exclude the sharded axis via
  `CompandedCodec(forbidden_axes=...)`, shard along an ungrouped axis, or keep `local_extent % group_size == 0`.
- **Unpacked sub-byte live HBM footprint in `LignaxQSpecCodec`:** `lignax.quantize(x_f32, spec)` returns unpacked
  (`packed=False`) `QArray` buffers storing 4-bit `ml_dtypes` (`int4`, `fp4_e2m1fn`) at `1 B/elem` plus scales in live
  JAX/XLA HBM. Callers seeking `0.5 B/elem` resident HBM for 4-bit moments can opt into
  `LignaxQSpecCodec(..., packed=True)` (keeping shapes mesh-invariant and replicating `axis=-1` via
  `_scale_sharding_like` if packed trailing extent is not divisible by the shard count), and arbitrary researcher
  `QSpec` configurations are exempt from the `<= 2.0x` transient HBM ship gate. Live bytes are reported directly by
  `EncodedStateLeaf.nbytes` and `optimizer_state_memory_summary`.
- **Subspace-projection codec boundary:** `galore_adamw` and `apollo_adamw` accept deterministic
  `SplitCodec(stochastic_rounding=False)` but reject `SplitCodec(stochastic_rounding=True)` (since neither carries a
  PRNG key) and grouped/blocked codecs (`CompandedCodec`, `Blockwise8Codec`, blocked `LignaxQSpecCodec`) with
  `ValueError` because reduced subspace shapes `(r, n)` may violate `min_size` or `dim % 32 == 0`.
- **Unpublished `lignax 0.1.2` PyPI sequencing:** Because CI resolves gitignored `uv.lock` fresh against PyPI,
  `[project.optional-dependencies].lignax` remains commented in `pyproject.toml` alongside `meristax` until
  `lignax 0.1.2` publishes on PyPI; integration suites install sibling `../lignax` into an isolated virtual environment
  matching the existing `Meristax` integration workflow.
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
  any codec, split-master, or step-commit path (`tests/test_optimizer_performance.py`). First-party codecs
  (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`) and `master_params="split"` must meet both the paired-delta
  (`make_finetune_update_step`) and unguarded single-pass (`make_master_update_step`) GPU transient HBM ceilings
  (`<= 2.0 * max_leaf_fp32_bytes`). Stochastic codecs (`SplitCodec(stochastic_rounding=True)`, stochastic
  `LignaxQSpecCodec`) must batch/pre-split PRNG keys once across the leaf list per update rather than calling
  `jax.random.split` per leaf.
- **Multi-Device SPMD, Compiled Factor Placement, & Cross-Mesh Restore:** `jax.jit(tx.init)` inside `jax.set_mesh(mesh)`
  must place every `EncodedStateLeaf.buffers` child (`values`, `scale`, `zero_point`, `global_scale`, `residual`,
  `code`) and every `master_params="split"` `int8` residual directly on its target sharding (`with_reference_sharding` /
  `_scale_sharding_like`) immediately after initialization. `CompandedCodec` and deterministic `Split`
  (`parameter_rounding="nearest"`) must match across 1-device, 4-device global GSPMD
  (`XLA_FLAGS=--xla_force_host_platform_device_count=4`), and manual `shard_map` CPU meshes (with
  `jax.lax.axis_index(partition_axes)` key folding for stochastic split rounding under `shard_map`), and 4-device array
  checkpoints must restore onto 1-device and reshaped 2x2 meshes across all logical `CompandedCodec` and `Split`
  layouts.
- **Dual-Version CI Matrix & Incremental Rollout:** All code, `EncodedStateLeaf` PyTree registrations, `ml_dtypes`
  `.view(np.uint8)` NPY serialization, and `ty` annotations (`"lignax.**"` in `allowed-unresolved-imports`) must pass
  across both `.gitlab-ci.yml`'s `test-minimum` (`jax==0.11.1`, `optax==0.2.8`) and newest CI dependency resolutions,
  alongside `ruff check`, `ruff format --check`, `mdformat --check --wrap 120`, `tests/compat/`, and
  `tests/test_docs_snippets.py`. Delivery partitions into five independently green, reversible rollout checkpoints
  detailed in [Detailed Implementation Plan](#detailed-implementation-plan).

## Additional Resources

- [Spec 01: Quantization-Aware Parameter Routing, Wrapped-Layer Discovery, and Step Hooks](01-quantization-routing-and-steps.md)
- [Spec 02: QAT Recipes, Cautious AdamW, and Dynamic Feasibility Projection](02-qat-recipes-cautious-adamw-and-dynamic-projection.md)
- Package contracts and verification suites: [src/auxinax/EGM.md](../../src/auxinax/EGM.md),
  [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md),
  [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md),
  [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md), and
  [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md)
- [Public Stability Policy](../stability.md), [Checkpoint Compatibility Guide](../finetuning/compatibility.md), and
  [Reference Trace Methodology](../../tests/reference/README.md)
- References:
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

- **Direct latent-free quantized-grid parameter updates:** Once upstream `lignax` ships `lignax.grids(model)` with its
  dynamic frozen-scale contract, extend `_MasterStoragePolicy` to round updates directly onto discrete quantized grids
  without holding FP32 latent weights.
- **Basis-rotated and error-feedback state codecs (`soap`, `dion*`):** Evaluate eigenbasis scale transport for
  Kronecker-rotated `soap` moments and error-feedback-compatible low-bit compression for `dion*` once reference
  convergence guarantees exist.
- **Fused bit-packed Pallas CUDA kernels for 4-bit moments:** Extend `LignaxQSpecCodec(packed=True)`'s pure-JAX storage
  bit-packing with fused Pallas CUDA unpack/update/pack kernels if researchers need sub-byte transient HBM ceilings on
  `NF4` and `NVFP4` optimizer states.
- **PyPI `lignax` extra and optional Tier-2 `lignax_finetune_plan`:** Uncomment `[project.optional-dependencies].lignax`
  in `pyproject.toml` once `lignax 0.1.2` publishes on PyPI, and evaluate a standalone `lignax_finetune_plan` helper in
  `auxinax.integrations.lignax` for pure-JAX/Lignax fine-tuning without Meristax.
- **Distributed FP8/FP4 gradient compression and delayed-scaling `amax` history:** Coordinate distributed gradient
  communication codecs and delayed-scaling `amax` history buffers with upstream `lignax` and `meristax` low-precision
  compute modules.

______________________________________________________________________

## Detailed Implementation Plan

### Incremental Rollout Checkpoints

Work proceeds through five ordered checkpoints; each leaves `pytest`, `ruff check`, `ruff format --check`, `ty check`,
`mdformat --check`, and `tests/test_docs_snippets.py` passing before the next begins:

1. **Pre-PyPI `3.0.0` `SCHEMA_VERSION = 1` reset and shim removal:**
   - Retain `SCHEMA_VERSION = 1` (`config.py`), `_VERSION = 1` (`array_storage.py`), and `_FIELD_SCHEMA_DATACLASSES`
     (`RNGStreams` and `StepCounters` in `_checkpoint_tree.py`).
   - Deduplicate `OptimizerBundle.manifest()` to its 9 canonical keys and strip internal Rollfast `1.x` and pre-PyPI
     `2.x` backfill shims across `config.py`, `_checkpoint_tree.py`, `array_storage.py`, and `serialization.py`.
   - Fix `array_storage._schema_without_scalar_values` to remove `"value"` strictly on `kind == "scalar"` entries.
   - Update `test_configs.py`, `test_serialization.py`, `test_array_storage.py`, `docs/stability.md`,
     `docs/finetuning/compatibility.md`, and `docs/finetuning/state_and_checkpoints.md` (manifest compatibility error
     snippet) in this checkpoint.
1. **Leaf storage primitives, `StateCodec` / `EncodedStateLeaf`, and unified `Blockwise8Codec` AdamW:**
   - Create `src/auxinax/_storage.py` and `src/auxinax/optim/codecs.py` (`StateCodec`, `PairedStateCodec`,
     `EncodedStateLeaf`, `_is_encoded_state_leaf`, `_is_state_or_aux_leaf`, `tree_state_nbytes`, `_scale_sharding_like`,
     `MomentStorage`, `_resolve_moment_storage`, register-search `Blockwise8Codec`), add `"codecs"` to
     `auxinax.optim.__all__`, and re-export codec classes in `src/auxinax/__init__.py`.
   - Collapse `scale_by_adam8` into `scale_by_adam(..., leaf_storage=...)` (deleting `QuantizedBlocks`,
     `ScaleByAdam8State`, `BlockLayout`, `CodebookQuantizer`, and `QuantizedBlocks`-coupled helpers in `adam8.py`),
     refactor `StateQuantizationConfig(enabled, codec, keep_fp32_tags)` (holding `"blockwise"` temporarily as default
     until GPU qualification flips it to `"companded"`, removing the `optimizer.name = "adamw8"` rewrite, and pinning
     `adamw8_from_plan` to `Blockwise8Codec`).
   - Wire `EncodedStateLeaf` across `builders.py`, `_checkpoint_tree.py`, `array_storage.py`, `_state_tree.py`,
     `diagnostics.py`, `state_estimation.py`, `state_migration.py`, and `offload.py`.
   - In the same checkpoint, update `tests/compat/public_api_v3.json`, `tests/compat/test_optimizer_signatures.py`,
     `tests/test_api.py`, `tests/test_adam8.py`, `tests/test_optimizer_performance.py`, runnable fences in
     `docs/finetuning/memory.md` and `docs/optimizers/adam.md`, `benchmarks/finetuning/memory.py`,
     `benchmarks/optimizer_state/adamw8.py`, and `examples/finetuning/meristax_adamw8.py` (with tests/fences asserting
     the temporary `"blockwise"` default until Checkpoint 4).
1. **`Split` (`bf16+int8`) master policy, `SplitCodec`, and stateless 24-bit intermediary:**
   - Add `SplitCodec`, `_MasterStoragePolicy`, `PrecisionConfig(master_params="split")`, `bf16_split_master_precision`,
     `split_bf16_params`, `reconstruct_split_params`, `OptimizerBundle.apply_split_updates`, `_with_split_master_params`
     inside `_chain_with_clipping` (`builders.py`), `averaging.py` (`requires_split_residuals` +
     `_reseed_averaging_state`), and `step.py` (`_check_direct_precision` `ValueError` +
     `_validate_split_optimizer_state`), pinned against `tests/reference/split_bf16_int8.json`.
   - Update `tests/compat/public_api_v3.json` and `tests/test_api.py` for the four new `auxinax.finetune` exports in
     this checkpoint.
1. **Logical-axis `CompandedCodec`, standalone `MomentStorage` widening, and target-GPU qualification:**
   - Implement `CompandedCodec` (`G = 32`, pure logical rightmost non-forbidden `dim % 32 == 0` axis, zero padding,
     `_scale_sharding_like`), add `_init_first_moment_tree` and structure-matched `None`-leaf `keep_mu_f32` in
     `utils.py` (`_prepare_first_moment_runtime`) and `_matrix_runtime.py` (`prepare_matrix_runtime_step`), and widen
     `mu_dtype: MomentStorage` across standalone optimizers and wrappers (`muon`, `normuon`, `trasmuon`, `aurora`,
     `prism`, `rmnp`, `psgd`, `pion`, `_projected_adam`, `galore`, `apollo`, `hyperball`, `soda`, `schedulefree`).
   - Pin against `tests/reference/flashoptim_companded.json`, pass workstation and Nebius GPU HBM and ViT convergence
     gates, and flip `StateQuantizationConfig.codec` default from `"blockwise"` to `"companded"` (updating default
     assertions in `test_configs.py`, `test_adamw8_from_plan.py`, and doc fences in lockstep).
1. **Lazy PEP 562 `auxinax.integrations.lignax`, `LignaxQSpecCodec`, docs, and cross-repo intake alignment:**
   - Add `"lignax.**"` to `pyproject.toml`, convert `src/auxinax/integrations/__init__.py` to PEP 562 lazy loading, and
     implement `src/auxinax/integrations/lignax.py` (`LignaxQSpecCodec`) and `tests/integrations/test_lignax_codec.py`.
   - Update `tests/compat/public_api_v3.json` (`auxinax.integrations`), `EGM.md` files, `docs/designs/SITEMAP.md`,
     remaining user docs (`docs/releases/3.0.0.md`, `README.md`, `docs/low-precision.md`, etc.), Specs `01`/`02` (with
     prior author approval), and the sibling cross-repository intake documents listed in
     [Cross-Repository Intake and Contract Alignment](#cross-repository-intake-and-contract-alignment).

### Target Files to Create/Modify

#### 1. [pyproject.toml](../../pyproject.toml) (Modify)

- **Type / Scope**: Build & Type-Check Configuration
- **Proposed Changes**: Add `"lignax.**"` alongside `"equinox.**"` and `"meristax.**"` in
  `[tool.ty.analysis].allowed-unresolved-imports` so `ty check` passes without `lignax` installed; add commented
  `# lignax = ["lignax>=0.1.2,<0.2.0"]` under `[project.optional-dependencies]` next to `meristax` until `lignax 0.1.2`
  publishes on PyPI.

#### 2. `src/auxinax/_storage.py` (Create)

- **Type / Scope**: Internal Core Python Module (Zero Optional Dependencies)
- **Proposed Changes**:
  - Consolidate leaf-level float storage: `_stochastic_round_bf16(x_f32, key)`,
    `_store_float_leaf(x_f32, target_dtype, *, key=None, stochastic=False, preserve_complex=True)` (serving all six BF16
    stochastic-rounding store modules: `utils.py`, `adam.py`, `_matrix_runtime.py`, `psgd.py`, `pion.py`, and
    `schedulefree.py`), and `_needs_bf16_stochastic_key`.
  - Implement FTZ/DAZ-safe `uint32` integer-ALU `split_bf16_int8_encode(x_f32, *, stochastic=False, key=None)`,
    `split_bf16_int8_decode(bf16_hi, int8_lo)`, and
    `split_bf16_int8_add_update(bf16_hi, int8_lo, delta, *, stochastic=False, key=None)` using exact `uint16 -> uint32`
    bitcast widening, two-step `_scale_by_exp2` split-exponent scaling (preventing subnormal flush at `ls = -134`), and
    zeroing residuals on `NaN`/`+/-Inf` while preserving the visible BF16 sentinel.

#### 3. [src/auxinax/utils.py](../../src/auxinax/utils.py) (Modify)

- **Type / Scope**: Core Utility Module
- **Proposed Changes**:
  - Delegate BF16 stochastic rounding inside `apply_updates`, `apply_updates_prefix`, and
    `_prepare_first_moment_runtime` to `src/auxinax/_storage.py` (privately re-exporting `_stochastic_round_bf16`).
  - Add codec-aware
    `_init_first_moment_tree(params, moment_storage, *, forbidden_axes=(), resolved_fallback=jnp.float32)` for
    `_prepare_first_moment_runtime` callers (`muon`, `normuon`, `trasmuon`, `rmnp`, replacing `_zeros_like_tree` on
    `StateCodec` leaves).
  - Widen `_prepare_first_moment_runtime` `mu_dtype` to `MomentStorage` with `keep_mu_f32: bool = True`, running
    per-leaf `decode -> EMA -> encode` using `_is_state_or_aux_leaf` and returning a structure-matched `None`-leaf tree
    `jax.tree.map(lambda _: None, updates)` when `keep_mu_f32=False` (leaving `_is_aux_leaf` unchanged so
    `transforms.py:_select_state_tree` still freezes `EncodedStateLeaf`).
  - Generalize `_check_lignax_frozen_leaves` into a passive `sys.modules.get("lignax")` + `lignax.roles` checker
    accepting a configurable forbidden role set so `finetune/_precision.py` reuses it for `"latent_weight"` detection.

#### 4. [src/auxinax/__init__.py](../../src/auxinax/__init__.py) (Modify)

- **Type / Scope**: Top-Level Package Exports
- **Proposed Changes**: Re-export user-constructed codec types `Blockwise8Codec`, `CompandedCodec`, `PairedStateCodec`,
  `SplitCodec`, and `StateCodec` from `.optim.codecs` in sorted `__all__` (keeping `_is_encoded_state_leaf` private and
  keeping `EncodedStateLeaf`, `MomentStorage`, and `tree_state_nbytes` in `auxinax.optim.codecs`), while keeping
  `__version__` synchronized with `pyproject.toml` and preserving the `jax` + `optax`-only base import firewall.

#### 5. `src/auxinax/optim/codecs.py` (Create)

- **Type / Scope**: Public Optimizer Codec Module
- **Proposed Changes**:
  - **Container & shared helpers:** Implement immutable `StateCodec`, `PairedStateCodec` (`codec_id="paired"`,
    `to_dict={"codec_id": "paired", "mu": mu.to_dict(), "nu": nu.to_dict()}`), flat-buffer PyTree
    `EncodedStateLeaf(buffers, codec_id, role, logical_shape, metadata_items)` (eager JSON-canonical `list`-only
    `metadata()`, physical `nbytes`), internal `_is_encoded_state_leaf` and `_is_state_or_aux_leaf`, moved
    `tree_state_nbytes`, divisibility-safe `_scale_sharding_like(param, scale_shape, *, reduced_axes=())`,
    `MomentStorage = jax.typing.DTypeLike | StateCodec | None`, and
    `_resolve_moment_storage(mu_dtype, *, allow_ema_codec: bool, allow_split_codec: bool, preserve_none: bool = False, caller: str)`.
  - **`CompandedCodec(group_size=32, scale_dtype=jnp.bfloat16, min_size=4096, fallback_dtype=None, forbidden_axes=())`:**
    Validates `group_size` as any `int >= 2` (rejecting `bool`) and
    `scale_dtype in {jnp.bfloat16, jnp.float16, jnp.float32}`; `codec_id="companded"`,
    `buffers=(values[i8|u8], scales[scale_dtype])`,
    `metadata={"group_axis": int, "group_size": int, "scale_dtype": str, "zero_code": 0}`, step-0 init
    `(values=0, scales=1.0)`,
    `to_dict={"codec_id": "companded", "group_size": int, "scale_dtype": str, "min_size": int, "fallback_dtype": str | None, "forbidden_axes": list[int]}`;
    selects rightmost non-forbidden axis with `dim % group_size == 0` and zero padding, using signed softsign `int8`
    `mu` (`floor(127 * y + 0.5)`) and pre-absmax `sqrt(nu)` `uint8` `nu`.
  - **`SplitCodec(stochastic_rounding=False, min_size=0, fallback_dtype=None)`:** `codec_id="split"`,
    `buffers=(bf16_hi[bf16], int8_lo[i8])`, `metadata={"stochastic_rounding": bool}`, step-0 init `(0, 0)`,
    `to_dict={"codec_id": "split", "stochastic_rounding": bool, "min_size": int, "fallback_dtype": str | None}`.
  - **`Blockwise8Codec(block_size=2048, min_size=4096, scale_dtype=jnp.float32, fallback_dtype=None, stochastic_rounding=False, quantizer="dynamic")`:**
    Drops unused `block_layout`; `codec_id="blockwise8"`, `buffers=(values[u8|i8], scales[scale_dtype])`,
    `metadata={"block_size": int, "quantizer": str, "codebook_id": str, "scale_dtype": str, "zero_code": int}`, step-0
    init `values=127` (dynamic signed) or `0` (dynamic unsigned / symmetric) with `scales=1.0`,
    `to_dict={"codec_id": "blockwise8", "block_size": int, "min_size": int, "scale_dtype": str, "fallback_dtype": str | None, "stochastic_rounding": bool, "quantizer": str}`;
    replaces `jnp.searchsorted` with an 8-iteration unrolled register binary search (`hi = lo + (1 << (7 - step))`,
    `lo = where(x >= midpoints[hi - 1], hi, lo)`, `NaN -> 0`, matching `jnp.searchsorted(midpoints, x, side="right")`).

#### 6. [src/auxinax/optim/__init__.py](../../src/auxinax/optim/__init__.py) (Modify)

- **Type / Scope**: Optimizer Subpackage Exports
- **Proposed Changes**: Preserve `auxinax.optim.__all__`'s submodule-only export convention by adding
  `from . import codecs as codecs` and `"codecs"` in sorted `__all__`.

#### 7. [src/auxinax/optim/adam.py](../../src/auxinax/optim/adam.py) (Modify)

- **Type / Scope**: Core Adam / AdamW Optimizer Module
- **Proposed Changes**:
  - Widen `mu_dtype` to `MomentStorage` and add optional per-leaf override prefix tree `leaf_storage: Any | None = None`
    on `scale_by_adam` (forwarding `mu_dtype: MomentStorage`, `caution`, and `partition_axis_names` on `adamw`).
  - Update the `caution=True` complex-dtype guard in `adamw` (`adam.py:414`) to check `utils.canonicalize_dtype` only
    when `not isinstance(mu_dtype, StateCodec)` (checking `mu_dtype.fallback_dtype` when set).
  - Delegate BF16 float moment storage to `_storage._store_float_leaf`.
  - Keep existing `_fresh_prng_key(key)` (`jax.random.PRNGKey(42)` when `key is None`) for `ScaleByAdamState.key`; split
    once into `(mu_key, nu_key, next_key)` plus batched leaf keys strictly when `codec.needs_prng_key("mu")`,
    `codec.needs_prng_key("nu")`, `use_magma=True`, or BF16 float moments are active, performing `0` splits
    (`next_state.key == state.key`) otherwise.
  - Fuse per-leaf decode, FP32 EMA update, bias scaling, and re-encode inside one `jax.tree.map` unpacked via
    `_unzip_leaf_tuple_tree(..., like=updates, is_leaf=_is_state_or_aux_leaf)`.

#### 8. [src/auxinax/optim/adam8.py](../../src/auxinax/optim/adam8.py) (Modify)

- **Type / Scope**: 8-Bit Blockwise AdamW Wrapper Module
- **Proposed Changes**:
  - Delete `QuantizedBlocks`, `ScaleByAdam8State`, `BlockLayout`, `CodebookQuantizer`, `quantize_blocks`,
    `dequantize_blocks`, `quantized_nbytes`, `estimate_quantized_moment_bytes`, and the duplicated ~150-line
    `scale_by_adam8` update loop from `adam8.py` and its `__all__`.
  - Retain codebook constants (`DYNAMIC_SIGNED_CODEBOOK_ID`, `DYNAMIC_UNSIGNED_CODEBOOK_ID`,
    `SYMMETRIC_INT8_CODEBOOK_ID`) and re-export `tree_state_nbytes` from `optim/codecs.py`.
  - Reimplement `scale_by_adam8` (removing `block_layout`, retaining `quantize: bool = True` routing `quantize=False` to
    `scale_by_adam(..., mu_dtype=fallback_dtype)`, retaining
    `quantizer: Literal["dynamic", "symmetric_int8"] = "dynamic"`, raising `ValueError` on `use_magma=True` when
    `quantize=True`) and `adamw8` (removing `block_layout`, retaining
    `(learning_rate, b1, b2, eps, weight_decay, block_size, min_size, scale_dtype, fallback_dtype, stochastic_rounding, ...)`
    and adding `caution: bool = False` and `partition_axis_names: AxisName | None = None`) as thin wrappers around
    `scale_by_adam` / `adamw` with `Blockwise8Codec`.

#### 9. [src/auxinax/optim/\_matrix_runtime.py](../../src/auxinax/optim/_matrix_runtime.py) (Modify)

- **Type / Scope**: Shared Matrix-Optimizer Runtime
- **Proposed Changes**: Widen `init_matrix_momentum_state` and `prepare_matrix_runtime_step` (`MatrixRuntimeStep`)
  `mu_dtype` to `MomentStorage` (validating `allow_ema_codec=(momentum_accumulator == "ema")`), add
  `keep_mu_f32: bool = True` on `prepare_matrix_runtime_step` returning a structure-matched `None`-leaf tree
  `jax.tree.map(lambda _: None, updates)` when `False` while keeping `direction`/`target_for_shape` as the
  orthogonalization input tree, fuse per-leaf decode -> EMA -> encode using `_is_state_or_aux_leaf`, delegate float
  storage to `_storage._store_float_leaf`, and reject `use_magma=True` with `StateCodec` (`ValueError`).

#### 10. [src/auxinax/optim/muon.py](../../src/auxinax/optim/muon.py) (Modify)

- **Type / Scope**: Muon Optimizer Module
- **Proposed Changes**: Widen `mu_dtype` to `MomentStorage` on `scale_by_muon` and `muon` (enforcing
  `allow_ema_codec=(momentum_accumulator == "ema")`), initialize `mu` with `utils._init_first_moment_tree`, and call
  `utils._prepare_first_moment_runtime(..., keep_mu_f32=(use_magma or has_fourier_conv))`.

#### 11. [src/auxinax/optim/normuon.py](../../src/auxinax/optim/normuon.py) (Modify)

- **Type / Scope**: NorMuon, ContraMuon, and ContraNorMuon Optimizer Module
- **Proposed Changes**: Widen `mu_dtype` to `MomentStorage` on `scale_by_normuon`, `normuon`, `contramuon`, and
  `contranormuon` (enforcing `allow_ema_codec=(momentum_accumulator == "ema")`, keeping `ContraMuon` `nu=None` and
  `NorMuon`/`ContraNorMuon` low-rank row/column `nu` factors FP32), initialize `mu` with
  `utils._init_first_moment_tree`, and call `utils._prepare_first_moment_runtime(..., keep_mu_f32=False)`.

#### 12. [src/auxinax/optim/trasmuon.py](../../src/auxinax/optim/trasmuon.py) (Modify)

- **Type / Scope**: TrasMuon Optimizer Module
- **Proposed Changes**: Widen `mu_dtype` to `MomentStorage` on `scale_by_trasmuon` and `trasmuon` (enforcing
  `allow_ema_codec=(momentum_accumulator == "ema")`), initialize `mu` with `utils._init_first_moment_tree`, and call
  `utils._prepare_first_moment_runtime(..., keep_mu_f32=False)`.

#### 13. [src/auxinax/optim/aurora.py](../../src/auxinax/optim/aurora.py) (Modify)

- **Type / Scope**: Aurora and Riemannian Aurora Optimizer Module
- **Proposed Changes**: Widen `mu_dtype` to `MomentStorage` on `scale_by_aurora`, `aurora`,
  `scale_by_riemannian_aurora`, and `riemannian_aurora` (enforcing `allow_ema_codec=(momentum_accumulator == "ema")`),
  and call `prepare_matrix_runtime_step(..., keep_mu_f32=(not shape_nesterov or use_magma))`.

#### 14. [src/auxinax/optim/prism.py](../../src/auxinax/optim/prism.py) (Modify)

- **Type / Scope**: Prism Optimizer Module
- **Proposed Changes**: Widen `mu_dtype` to `MomentStorage` on `scale_by_prism` and `prism` (enforcing
  `allow_ema_codec=(momentum_accumulator == "ema")`), and call `prepare_matrix_runtime_step(..., keep_mu_f32=True)`
  (since `prism` always reads `runtime.mu_f32`).

#### 15. [src/auxinax/optim/rmnp.py](../../src/auxinax/optim/rmnp.py) (Modify)

- **Type / Scope**: RMNP Optimizer Module
- **Proposed Changes**: Widen `mu_dtype` to `MomentStorage` on `scale_by_rmnp` and `rmnp` (enforcing
  `allow_ema_codec=(momentum_accumulator == "ema")`, rejecting 8-bit EMA codecs under default `"heavy_ball"`),
  initialize `mu` with `utils._init_first_moment_tree`, and call
  `utils._prepare_first_moment_runtime(..., keep_mu_f32=False)`.

#### 16. [src/auxinax/optim/psgd.py](../../src/auxinax/optim/psgd.py) (Modify)

- **Type / Scope**: PSGD Kron Optimizer Module
- **Proposed Changes**: Widen `scale_by_kron` and `kron` `mu_dtype` to `MomentStorage` via `_resolve_moment_storage`,
  reject `use_magma=True` with `StateCodec` (`ValueError`), pass `forbidden_axes=(0,)` when `scanned_layers` is active,
  fuse per-leaf momentum decode/encode, route `verbose=True` byte reporting through `tree_state_nbytes` and element
  counting through `math.prod(leaf.logical_shape)` on `EncodedStateLeaf`, and delegate BF16 float storage (`mu_dtype`
  and `precond_dtype`) to `src/auxinax/_storage.py` (leaving Kronecker preconditioner factors `Q` untouched).

#### 17. [src/auxinax/optim/pion.py](../../src/auxinax/optim/pion.py) (Modify)

- **Type / Scope**: Pion Optimizer Module
- **Proposed Changes**: Widen `scale_by_pion` and `pion` `mu_dtype` to `MomentStorage` via
  `_resolve_moment_storage(..., allow_ema_codec=False, allow_split_codec=True, caller="pion")`, initialize active
  Lie-algebra moment trees `(m_in, [v_in], m_out, [v_out])` via
  `codec.init_leaf(jax.ShapeDtypeStruct(lie_shape, jnp.float32, sharding=factor_sharding(...)), role=...)`, split
  `state.key` across active moment trees when `codec.needs_prng_key(role)` is `True`, unpack `update_fn`'s
  `jax.tree.map` with `is_leaf=lambda x: _is_dimension_numbers_leaf(x) or _is_encoded_state_leaf(x)`, and delegate BF16
  float storage to `src/auxinax/_storage.py`.

#### 18. [src/auxinax/optim/\_projected_adam.py](../../src/auxinax/optim/_projected_adam.py) (Modify)

- **Type / Scope**: Shared Projected-Adam Helper Module
- **Proposed Changes**: Accept pre-decoded FP32 `(mu_f32, nu_f32)` or decode `EncodedStateLeaf` inside `moments(...)` so
  `galore.py` and `apollo.py` never invoke `.astype(jnp.float32)` directly on `EncodedStateLeaf`.

#### 19. [src/auxinax/optim/galore.py](../../src/auxinax/optim/galore.py) (Modify)

- **Type / Scope**: GaLore Optimizer Module
- **Proposed Changes**: Route `mu_dtype` through
  `_resolve_moment_storage(..., allow_ema_codec=False, allow_split_codec=True, caller="galore_adamw")`, reject
  `codec.needs_prng_key("mu") or codec.needs_prng_key("nu")` (`SplitCodec(stochastic_rounding=True)`) with `ValueError`,
  initialize subspace moments with `jax.ShapeDtypeStruct(subspace_shape, jnp.float32, sharding=subspace_sharding)`, read
  `logical_shape` on `EncodedStateLeaf` in `_fresh_basis`, handle `state_on_basis_refresh == "reset"` (buffer-level
  `jnp.where` against `codec.init_leaf`) and `"transport"` (decode -> rotate -> encode), and report `3 B/elem` in
  `projected_state_nbytes` for `SplitCodec`.

#### 20. [src/auxinax/optim/apollo.py](../../src/auxinax/optim/apollo.py) (Modify)

- **Type / Scope**: APOLLO Optimizer Module
- **Proposed Changes**: Route `mu_dtype` on `apollo_adamw(..., mini=...)` through
  `_resolve_moment_storage(..., allow_ema_codec=False, allow_split_codec=True, caller="apollo_adamw")`, reject
  `codec.needs_prng_key("mu") or codec.needs_prng_key("nu")` (`SplitCodec(stochastic_rounding=True)`) with `ValueError`,
  initialize subspace moments with `jax.ShapeDtypeStruct(subspace_shape, jnp.float32, sharding=subspace_sharding)`,
  decode/re-encode around `_projected_adam.moments`, and report `3 B/elem` in `apollo_state_nbytes` for `SplitCodec`.

#### 21. [src/auxinax/optim/hyperball.py](../../src/auxinax/optim/hyperball.py) (Modify)

- **Type / Scope**: Hyperball Wrapper Module
- **Proposed Changes**: Widen `mu_dtype` annotations to `MomentStorage` on `adamw_hyperball`, `muon_hyperball`,
  `rmnp_hyperball`, `kron_hyperball`, `prism_hyperball`, `_partitioned_aurora_hyperball`, `aurora_hyperball`, and
  `riemannian_aurora_hyperball` (`hyperball_riemannian_aurora`) so codecs forward to wrapped base optimizers without
  signature changes.

#### 22. [src/auxinax/optim/soda.py](../../src/auxinax/optim/soda.py) (Modify)

- **Type / Scope**: SODA Wrapper Module
- **Proposed Changes**: Widen `mu_dtype` annotations to `MomentStorage` across `soda_*` wrappers and validate
  `soda(..., state_dtype=...)` through
  `_resolve_moment_storage(..., allow_ema_codec=False, allow_split_codec=False, preserve_none=True, caller="soda")` so
  `SodaState.z0` preserves `state_dtype=None` leaf dtypes while failing fast with `ValueError` on any `StateCodec`.

#### 23. [src/auxinax/schedules/schedulefree.py](../../src/auxinax/schedules/schedulefree.py) (Modify)

- **Type / Scope**: Schedule-Free Wrapper Module
- **Proposed Changes**: Widen `mu_dtype` annotations to `MomentStorage` on `schedule_free_adam`, `schedule_free_prism`,
  and `schedule_free_aurora` (`schedule_free_kron` has no `mu_dtype`), validate `state_dtype` through
  `_resolve_moment_storage(..., allow_ema_codec=False, allow_split_codec=False, preserve_none=True, caller="schedule_free")`
  so `ScheduleFreeState.z` preserves `state_dtype=None` leaf dtypes while rejecting `StateCodec` with `ValueError`, and
  delegate BF16 float storage to `src/auxinax/_storage.py`.

#### 24. [src/auxinax/finetune/config.py](../../src/auxinax/finetune/config.py) (Modify)

- **Type / Scope**: Fine-Tuning Configuration & Schema Module
- **Proposed Changes**:
  - **Schema reset & manifest deduplication:** Retain `SCHEMA_VERSION = 1`; strip `_SCHEDULE_FIELDS_ADDED_AFTER_1_4`,
    `_PRECISION_FIELDS_ADDED_IN_1_3`, `_OPTIMIZER_FIELDS_ADDED_IN_3_0`, and `MuonConfig.from_dict` `ns_steps`/`beta`
    aliases; deduplicate `OptimizerBundle.manifest()` to its 9 canonical keys (`"plan_fingerprint"`, `"optimizer"`,
    `"schedule"`, `"accumulation"`, `"precision"`, `"sharding"`, `"state_offload"`, `"state_quantization"`, `"groups"`),
    dropping `"fingerprint"`, `"optimizer_config"`, `"schedule_config"`, `"accumulation_config"`, `"precision_config"`,
    `"sharding_config"`, `"offload_policy"`, `"quantization_metadata"`, and `"group_table"`.
  - **Optimizer & precision configs:** Permit `OptimizerConfig(name="adamw8", caution=True)`; extend
    `PrecisionConfig.master_params` to `Literal["auto", "always", "never", "split"]` (permitting
    `parameter_rounding="stochastic"` for `master_params in {"never", "split"}`) and `PrecisionMode` with
    `"master_split_bf16"`.
  - **Codec-first `StateQuantizationConfig`:** Refactor to
    `StateQuantizationConfig(enabled=False, codec="companded", keep_fp32_tags=("bias", "norm", "embed", "embedding", "prompt", "ia3", "scale_shift"))`
    (holding `"blockwise"` temporarily until Checkpoint 4 GPU qualification flips it to `"companded"`), with `to_dict()`
    returning
    `{"schema_version": SCHEMA_VERSION, "enabled": bool, "codec": resolved_codec.to_dict(), "keep_fp32_tags": list[str]}`
    (including when `enabled=False`) and closed `from_dict()` dispatch over `"companded"`, `"split"`, `"blockwise8"`,
    `"paired"`, and string shorthands (raising `ValueError` with explicit reconstruction guidance on `"lignax_qspec"`
    and custom codecs).
  - **`OptimizerBundle.apply_split_updates`:** Add
    `apply_split_updates(visible_params, master_residuals, updates, *, key=None, stochastic=None, frozen=_UNSET) -> tuple[Any, Any]`,
    raising `ValueError` when `self.precision_config.master_params != "split"`, resolving `stochastic=None` from
    `self.precision_config.parameter_rounding == "stochastic"`, delegating to `_MasterStoragePolicy.commit_per_leaf`
    (running `project_params_fn` with `frozen` and overflow preservation), and forwarding
    `self.sharding_policy.partition_axes` for stochastic key folding.

#### 25. [src/auxinax/finetune/\_precision.py](../../src/auxinax/finetune/_precision.py) (Modify)

- **Type / Scope**: Fine-Tuning Precision Policy & Split-Master Module
- **Proposed Changes**:
  - Implement `_MasterStoragePolicy` (`kind in {"none", "full_fp32", "split_bf16_int8"}`) owning `init_aux`,
    `optimizer_param_template`, `commit_per_leaf` (reconstructing 24-bit FP32 candidate leaf-locally, folding
    `jax.lax.axis_index(partition_axes)` into stochastic keys under `shard_map`, running optional
    `_apply_validated_projection` with `jnp.isfinite` overflow preservation, and re-splitting via
    `split_bf16_int8_encode`), `reconstruct_fp32`, and `aux_nbytes`.
  - Add public `split_bf16_params(fp32_params, *, template=None, mask=None, stochastic=False, key=None)` (mutually
    exclusive `template`/`mask`; `TypeError` on `complex*`/`float16`; `None`/`MaskedNode` preserved) and
    `reconstruct_split_params(visible_params, master_residuals)`.
  - Populate
    `PrecisionReport(mode="master_split_bf16", master_params=True, master_param_dtypes=("int8",), cast_back="split_bf16_int8")`
    with `1 B/elem` on BF16 leaves and `0 B` on `>= float32` leaves; add shared
    `_validate_split_optimizer_state(opt_state)` rejecting
    `ScheduleFreeState`/`HyperballState`/`SodaState`/`ScaleByPionState`; fail fast with `ValueError` on
    `float16`/complex leaves, zero-BF16 plans, or BF16 QAT latent weights (`QUANT_LATENT_TERMS`, `utils.py`'s passive
    `lignax.roles` checker, and `dimension_numbers._is_weight_wrapper(node, parent_key=None)`).

#### 26. [src/auxinax/finetune/builders.py](../../src/auxinax/finetune/builders.py) (Modify)

- **Type / Scope**: Fine-Tuning Optimizer Compiler Module
- **Proposed Changes**:
  - **Codec routing & factorized fast path:** Resolve `state_quantization` from explicit kwarg or
    `recipe.state_quantization` (explicit kwarg takes precedence); remove the `optimizer.name = "adamw8"` rewrite;
    inherit `precision.moment_dtype` when `codec.fallback_dtype is None`; enforce forced FP32 moments on
    `QUANT_PARAM_TERMS` and `keep_fp32_tags`; pass `state_quantization` into `_build_grouped_transform`,
    `_build_grouped_hybrid_transform`, `_build_projected_transform`, `_build_grouped_schedule_free_transform`, and
    `_build_factorized_adamw_transform`; pass per-leaf `leaf_storage` into `_FactorizedAdamWState` / `scale_by_adam`;
    reject `use_magma=True` with `state_quantization.enabled=True` and unsupported families (`shampoo`, `adafactor`,
    `lora_fa`, `lora_pro`, `dion*`, `soap`, grouped/stochastic codecs on `galore_adamw`/`apollo_adamw`).
  - **`*_from_plan` & `adamw8_from_plan`:** Add optional `state_quantization: StateQuantizationConfig | None = None` to
    `adamw_from_plan`, `muon_adam_from_plan`, `normuon_adam_from_plan`, `aurora_adam_from_plan`, `prism_adam_from_plan`,
    `kron_adam_from_plan`, `galore_adamw_from_plan`, `apollo_adamw_from_plan`, and `schedule_free_adam_from_plan`; pin
    `adamw8_from_plan` to `Blockwise8Codec` and raise `ValueError` if given `enabled=False` or a non-`Blockwise8Codec`
    codec.
  - **Stateless split-master intermediary:** Run passive QAT latent checks on `plan.trainable` under
    `master_params="split"`; wrap `base_tx` inside all six `_chain_with_clipping` sites (after `clip_by_global_norm` and
    inside `accumulate_gradients` / `flora_multisteps`) with `_with_split_master_params(inner, *, enabled: bool)`
    passing `params_24 = reconstruct_split_params(params, master_residuals)` as `params` to `inner.update`; wire
    `requires_split_residuals=(precision.master_params == "split")` into `_build_averaging`.
  - **Estimation, report strings, & codec-plan lookup:** Update `estimate_optimizer_state` when
    `state_quantization.enabled=True` to trace per-leaf `resolved_codec.init_leaf(leaf, role="mu"|"nu")` via
    `jax.eval_shape` + `tree_state_nbytes` (honoring `group_forces_fp32_moments` and `keep_fp32_tags`); include
    `state_quantization.enabled` in `_uses_traced_state_estimate` (updating line 855); update `_moment_precision` to
    `(f"{codec.codec_id}+{fallback_name}_fallback", "stochastic" if (codec.needs_prng_key("mu") or codec.needs_prng_key("nu")) else "nearest")`
    and `_state_policies` to `f"{codec.codec_id}_moments"` / `f"{fallback_name}_fallback_moments"`; and store a static
    codec-plan lookup map keyed by normalized dotted parameter path (`_format_tokens(param_path)`) on `OptimizerBundle`.

#### 27. [src/auxinax/finetune/recipes.py](../../src/auxinax/finetune/recipes.py) (Modify)

- **Type / Scope**: Fine-Tuning Recipe Presets Module
- **Proposed Changes**: Add public
  `bf16_split_master_precision(*, moment_dtype: Any = jnp.float32, loss_scale: Literal["none", "static", "dynamic"] = "none", stochastic_rounding: bool = False) -> PrecisionConfig`;
  add `state_quantization: StateQuantizationConfig | None = None` to `FineTuneOptimizerRecipe`; and add optional
  `state_quantization` parameter to `full_ft_adamw`, `lora_adamw`, `qat_adamw`, `qat_scale_only_adamw`,
  `full_ft_muon_adam`, and `lora_muon_adam`.

#### 28. [src/auxinax/finetune/averaging.py](../../src/auxinax/finetune/averaging.py) (Modify)

- **Type / Scope**: `EMA` / `SWA` Averaging Transform Module
- **Proposed Changes**: Add `requires_split_residuals: bool = False` to `wrap_with_averaging` (extending its existing
  `optax.GradientTransformationExtraArgs`) and `_build_averaging`; raise fail-closed `ValueError` when
  `requires_split_residuals=True` and `master_residuals` is `None`; forward `master_residuals` in `extra_args` into
  inner `tx.update(...)`; reconstruct FP32 `next_params = reconstruct_split_params(params, master_residuals) + base_u`,
  run optional `_apply_validated_projection` in FP32, and cast to `ema.state_dtype`/`swa.state_dtype`; and add
  `_reseed_averaging_state(opt_state, params_24)` for step-0 initialization.

#### 29. [src/auxinax/finetune/step.py](../../src/auxinax/finetune/step.py) (Modify)

- **Type / Scope**: Fine-Tuning Step Builders Module
- **Proposed Changes**:
  - Extend `init_finetune_step_state`'s existing `master_params` handling to validate via `_check_master_params`, pass
    `_MasterStoragePolicy.optimizer_param_template(...)` (`visible` BF16) into `bundle.init`, and invoke
    `_reseed_averaging_state(opt_state, reconstruct_split_params(visible, master_params))` only when
    `optimizer_state is None` and `bundle.precision_config.master_params == "split"`.
  - Invoke `_validate_split_optimizer_state(opt_state)` (rejecting `ScheduleFreeState`/`HyperballState`/`SodaState`/
    `ScaleByPionState`) in `init_finetune_step_state` and every master-aware step builder, and raise `ValueError` inside
    `_check_direct_precision` whenever `bundle.precision_config.master_params == "split"` across all seven
    direct-parameter step helpers (`make_update_step`, `make_plan_update_step`, `make_loss_bundle_update_step`,
    `make_accumulating_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`, `make_sam_step`,
    `make_stateful_sam_step`).
  - Route `_check_master_params`, composite and standalone master step builders, and `make_finetune_sam_step` (Pass-1
    ascent on `visible`, immutable `master_residuals`, Pass-2 commit via `_MasterStoragePolicy.commit_per_leaf`) through
    `_MasterStoragePolicy`, forwarding `master_residuals=step_state.master_params` in isolated `bundle_extra_args`
    strictly when `bundle.precision_config.master_params == "split"`.

#### 30. [src/auxinax/finetune/\_checkpoint_tree.py](../../src/auxinax/finetune/_checkpoint_tree.py) (Modify)

- **Type / Scope**: Checkpoint Tree Schema & Restore Helper
- **Proposed Changes**: Retain `_FIELD_SCHEMA_DATACLASSES` strictly as
  `{"auxinax.finetune.config.RNGStreams", "auxinax.finetune.config.StepCounters"}` (`AccumulationState` and
  `FineTuneStepState` remain `"registered_pytree"`); simplify `checkpoint_parts` to include `adalora_state`
  unconditionally; delete `_matches_zero_array_dataclass_pair`, `_is_valid_zero_array_schema`, and the zero-array
  `dataclass` restore branch (`restore_tree` lines 272–275); check `_is_encoded_state_leaf(node)` before
  `callable(getattr(node, "tree_flatten", None))` in `describe_tree` to emit
  `{"kind": "encoded_state_leaf", "type", "codec_id", "role", "logical_shape", "metadata", "children"}`; enforce
  type-strict recursive `"metadata"` equality (`type(a) is type(b)`) in `match_tree_schema`; and restore
  `kind == "encoded_state_leaf"` in `restore_tree` by restoring child `buffers` against `template.buffers` and
  reconstructing `EncodedStateLeaf` solely from `template`'s `aux_data`.

#### 31. [src/auxinax/finetune/array_storage.py](../../src/auxinax/finetune/array_storage.py) (Modify)

- **Type / Scope**: Array Checkpoint Persistence Module
- **Proposed Changes**: Keep `_VERSION = 1`; remove imports and call sites of `_LEGACY_CHECKPOINT_ERROR`,
  `_is_legacy_name`, and `_validate_update_equations` from `serialization.py` (failing deterministically on
  `format != _FORMAT`); update `"fingerprint"` and `"group_table"` manifest reads to `"plan_fingerprint"` and
  `"groups"`; fix `_schema_without_scalar_values` to strip `"value"` strictly when `schema.get("kind") == "scalar"`; and
  persist/restore `EncodedStateLeaf.buffers` (including `ml_dtypes` `fp8`/`fp4`/`int4`/`e8m0` `.view(np.uint8)` shards)
  and `int8`/`None` split master residuals across meshes.

#### 32. [src/auxinax/finetune/serialization.py](../../src/auxinax/finetune/serialization.py) (Modify)

- **Type / Scope**: Manifest & Checkpoint Validation Module
- **Proposed Changes**: Strip `_COMPATIBILITY_ALIASES`, `_OPTIONAL_COMPATIBILITY_DEFAULTS`,
  `_validate_update_equations`, `_LEGACY_CHECKPOINT_ERROR`, `_is_legacy_name`, legacy `group_table` `freeze_after_steps`
  backfill, and `_compatibility_view`'s `1.3`/`1.4`/`3.0`/legacy `kron` `b1` backfills (failing deterministically on
  non-matching `_CHECKPOINT_FORMAT`); set
  `_COMPATIBILITY_FIELDS = ("optimizer", "schedule", "gradient_policy", "accumulation", "precision", "sharding", "state_offload", "state_quantization", "method_config", "ema", "swa", "eval_params_kind", "eval_views", "default_eval_view", "has_project_params_fn")`
  and update manifest reads to `"plan_fingerprint"`, `"groups"`, `"sharding"`, and `"state_quantization"`; require
  `master_params` payload presence on save and restore when `precision.master_params in {"always", "split"}`; require
  `rng` payload presence when `precision.parameter_rounding == "stochastic"`; and validate codec metadata in
  `bundle.manifest()`.

#### 33. [src/auxinax/finetune/\_state_tree.py](../../src/auxinax/finetune/_state_tree.py) (Modify)

- **Type / Scope**: Optimizer State Tree Traversal Helper
- **Proposed Changes**: Replace `QuantizedBlocks` leaf checks with `_is_encoded_state_leaf` across state walkers and
  leaf extractors.

#### 34. [src/auxinax/finetune/diagnostics.py](../../src/auxinax/finetune/diagnostics.py) (Modify)

- **Type / Scope**: State Memory & Health Diagnostics Module
- **Proposed Changes**:
  - **Summaries & placement:** Add `codec_id: str | None = None`, `group_axis: int | None = None`, and
    `fallback_reason: str | None = None` to `StateLeafSummary` (and `to_dict()`); use `dataclasses.replace` in
    `_with_estimated_placement`; replace `QuantizedBlocks` handling with `EncodedStateLeaf`
    (`dtype=f"{leaf.codec_id}({','.join(b.dtype.name for b in leaf.buffers)})"`, `storage="encoded"`, `leaf.nbytes`,
    joining fallback leaves against `OptimizerBundle`'s normalized dotted-path codec-plan lookup map); distinguish
    expected `_scale_sharding_like` replication from unintended full replication (`"mixed_placement"`) while summing
    per-child buffer bytes into `replicated_bytes`/`globally_sharded_bytes`/`unsharded_bytes` so the three buckets
    always sum to `total_bytes`.
  - **Estimation & split accounting:** Delete `_estimate_adamw8_moment_leaves`, pass `state_quantization` to
    `_uses_traced_state_estimate` (line 275), require `not bundle.quantization_config.enabled` inside `is_plain_kron`,
    and count `1 B/elem` on BF16 leaves (`0 B` on `>= float32` leaves) for split master residuals.
  - **Health & update metrics:** Update
    `low_precision_update_metrics(params, updates, *, storage_dtype=None, master_residuals=None)` to reconstruct
    `params_24` on BF16 leaves with non-`None` residuals and use split spacing `2^ls / 127.0`
    (`half_spacing = 0.5 * spacing`); add JIT-safe, SPMD-aware
    `codec_state_health(state, *, master_residuals=None, partition_axes=None) -> dict[str, jax.Array]` returning float32
    scalars
    `{"nonfinite_value_count", "nonfinite_scale_count", "zero_scale_fraction", "floor_clamped_scale_fraction", "all_zero_group_fraction"}`
    plus `"split_residual_saturation_fraction"` (`|r| == 127`) when `master_residuals is not None` (`values=buffers[0]`,
    `scales=buffers[1]` on `companded`/`blockwise8`/`lignax_qspec`, skipping scale metrics on `split`, `zero_code` from
    `metadata()`, `s_floor = finfo(scales.dtype).smallest_normal`, returning `0.0` when empty, and reducing numerator
    and denominator via `lax.psum(..., partition_axes)` before dividing when `partition_axes` is set).

#### 35. [src/auxinax/finetune/state_estimation.py](../../src/auxinax/finetune/state_estimation.py) (Modify)

- **Type / Scope**: Pre-Init State Memory Estimation Module
- **Proposed Changes**: Delete duplicate analytic `adamw8` byte-estimation formulas (`AdamW8MomentEstimate`,
  `estimate_adamw8_moment_leaves`) so `builders.py` and `diagnostics.py` trace codec states directly via
  `jax.eval_shape` and `tree_state_nbytes`.

#### 36. [src/auxinax/finetune/state_migration.py](../../src/auxinax/finetune/state_migration.py) (Modify)

- **Type / Scope**: Staged Reconfiguration & State Transfer Module
- **Proposed Changes**: Update `_state_leaf_has_storage` (`QuantizedBlocks` -> `_is_encoded_state_leaf(leaf)`) and the
  local `normalize_adamw_core` boolean in `_migrate_state_tree` for codec-enabled `_FactorizedAdamWState`; keep
  `"adamw8"` in `_match_parameter_buffers`; match `EncodedStateLeaf` leaves strictly by
  `(codec_id, role, logical_shape, metadata())` plus buffer count, shapes, and dtypes inside `_compatible_leaf`, failing
  under `strict=True` and resetting mismatched moments while appending structured per-leaf reasons
  (`"reset <path>: codec mismatch (<src> -> <dst>)"`) to `StateTransferReport.warnings` via `_transfer_warnings` under
  `strict=False`.

#### 37. [src/auxinax/finetune/offload.py](../../src/auxinax/finetune/offload.py) (Modify)

- **Type / Scope**: Host-Memory State Offload Module
- **Proposed Changes**: Update all four traversal sites (`offload_optimizer_state` `target == "device"` and host paths,
  `restore_offloaded_optimizer_state`, and `state_offload_manifest`) to treat `EncodedStateLeaf` atomically
  (`is_leaf=_is_offload_leaf`), evaluating `min_bytes` against aggregate `leaf.nbytes`, issuing one batched async
  `jax.device_get` over eligible child buffers, and restoring each child buffer onto its corresponding `reference`
  child's `sharding` (`values.sharding` vs. `scales.sharding`) when `reference` is provided (or `policy` device
  placement otherwise).

#### 38. [src/auxinax/finetune/__init__.py](../../src/auxinax/finetune/__init__.py) (Modify)

- **Type / Scope**: Fine-Tuning Subpackage Exports
- **Proposed Changes**: Export `bf16_split_master_precision`, `codec_state_health`, `reconstruct_split_params`, and
  `split_bf16_params` in sorted `__all__`.

#### 39. [src/auxinax/integrations/__init__.py](../../src/auxinax/integrations/__init__.py) (Modify)

- **Type / Scope**: Integrations Package Lazy Loader
- **Proposed Changes**: Replace eager `from . import meristax` with PEP 562 lazy loading (`__getattr__`, `__dir__`,
  `if TYPE_CHECKING:`) over `__all__ = ("lignax", "meristax")` so importing `auxinax.integrations` or
  `auxinax.integrations.lignax` never loads `meristax`, `equinox`, or `auxinax.finetune` (and vice versa).

#### 40. `src/auxinax/integrations/lignax.py` (Create)

- **Type / Scope**: Lazy Optional `lignax` Codec Integration Module
- **Proposed Changes**:
  - **Init & validation:** Implement
    `LignaxQSpecCodec(mu_spec, nu_spec=None, *, min_size=4096, fallback_dtype=None, packed=False)`
    (`codec_id="lignax_qspec"`) importing `lignax` strictly inside `__init__` (raising `ImportError` naming
    `lignax>=0.1.2,<0.2.0` if missing); eagerly reject `Fixed`/`Learned` range estimators, catch
    `(TypeError, ValueError)` from `spec.to_dict()` and raise `ValueError`, and emit a stateless `UserWarning` when
    `nu_spec is None` and `mu_spec` is signed.
  - **Logical shape, granularity, & mesh-invariant `init_leaf`:** Extract reduced axes per granularity (`Tensor`: all
    axes; `Channel(axis)`: all except `axis`; `Block(axis, size)`: `(axis,)`; `Block2D(axes, sizes)`: `axes`) and fall
    back with `"incompatible_shape"` if any reduced axis lies in `forbidden_axes` or if logical shape is indivisible by
    block sizes (no runtime padding); allocate flat `EncodedStateLeaf.buffers`
    (`(values, scale, [zero_point], [global_scale])`,
    `metadata={"spec", "packed", "pad_last", "zero_code", "has_zero_point", "has_global_scale"}`) directly from
    `spec.encoding.layout(..., packed=packed)` using format zero-code (`argmin(|levels|)` so `NF4` starts at `7 == 0.0`,
    lane-packed when `packed=True`), `zero_point` zeros when present, and `uint8(0x7F)` bitcast for `float8_e8m0fnu`
    `1.0`; keep `packed` a pure function of `(spec, param.shape)` and constrain packed `values` via
    `_scale_sharding_like(param, values.shape)` (and scales via `_scale_sharding_like`, `PartitionSpec()` on
    `global_scale`) so shapes and `metadata()` stay mesh-invariant.
  - **Encode / decode & non-finite scale poisoning:** Clamp `nu` via `jnp.maximum(x_f32, 0.0)` preserving `NaN`; call
    `lignax.quantize(x_f32, spec, key=key)` (calling `.pack()` when `packed=True`), poison per-group `scale` /
    `global_scale` with `NaN` (`uint8(0xFF)` on E8M0) whenever `x_f32` contains non-finite entries, and zero-copy rewrap
    into `QArray(..., packed=packed, pad_last=pad_last).dequantize()` on decode.

#### 41. [src/auxinax/EGM.md](../../src/auxinax/EGM.md) (Modify)

- **Type / Scope**: Package Blueprint Documentation
- **Proposed Changes**: Document `src/auxinax/_storage.py`, top-level `StateCodec` re-exports, and the PEP 562 lazy
  `auxinax.integrations` import firewall invariant.

#### 42. [src/auxinax/optim/EGM.md](../../src/auxinax/optim/EGM.md) (Modify)

- **Type / Scope**: Optimizer Package Blueprint Documentation
- **Proposed Changes**: Document `src/auxinax/optim/codecs.py`, `_scale_sharding_like`, `MomentStorage` family support
  matrix, unified `scale_by_adam(..., leaf_storage=...)` replacing `scale_by_adam8` / `QuantizedBlocks`, and
  `keep_mu_f32` in `utils._prepare_first_moment_runtime` / `_matrix_runtime.prepare_matrix_runtime_step`.

#### 43. [src/auxinax/schedules/EGM.md](../../src/auxinax/schedules/EGM.md) (Modify)

- **Type / Scope**: Schedules Package Blueprint Documentation
- **Proposed Changes**: Document `mu_dtype: MomentStorage` forwarding on `schedule_free_{adam,prism,aurora}` and
  float-only storage for `ScheduleFreeState.z` via `_storage.py`.

#### 44. [src/auxinax/finetune/EGM.md](../../src/auxinax/finetune/EGM.md) (Modify)

- **Type / Scope**: Fine-Tuning Package Blueprint Documentation
- **Proposed Changes**: Document the pre-PyPI `3.0.0` `SCHEMA_VERSION = 1` baseline, `_MasterStoragePolicy`,
  `master_params="split"`, stateless `_with_split_master_params` 24-bit decay and `EMA`/`SWA`, codec-first
  `StateQuantizationConfig`, `"encoded_state_leaf"` checkpoint schema, `codec_state_health`, and atomic
  `EncodedStateLeaf` offload.

#### 45. [src/auxinax/integrations/EGM.md](../../src/auxinax/integrations/EGM.md) (Modify)

- **Type / Scope**: Integrations Package Blueprint Documentation
- **Proposed Changes**: Document PEP 562 lazy `auxinax.integrations` loading, `LignaxQSpecCodec` contracts, and its
  isolated-venv verification command against `../lignax`.

#### 46. [docs/designs/SITEMAP.md](SITEMAP.md) (Modify)

- **Type / Scope**: Design Specification Index
- **Proposed Changes**: Update the existing `03-low-precision-storage-and-codecs.md` entry status from `Draft` to
  `Implemented` and synchronize its component list and summary.

#### 47. [docs/designs/01-quantization-routing-and-steps.md](01-quantization-routing-and-steps.md) (Modify)

- **Type / Scope**: Companion Design Spec Sync (Checkpoint 5; Requires Prior Author Approval per `AGENTS.md`)
- **Proposed Changes**: Synchronize pre-PyPI `2.x` manifest backfill notes and `Future Improvements` to reflect
  `3.0.0`'s `SCHEMA_VERSION = 1` baseline and finalized `_storage.py`, `_MasterStoragePolicy`, and `StateCodec` names.

#### 48. [docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md](02-qat-recipes-cautious-adamw-and-dynamic-projection.md) (Modify)

- **Type / Scope**: Companion Design Spec Sync (Checkpoint 5; Requires Prior Author Approval per `AGENTS.md`)
- **Proposed Changes**: Synchronize `_OPTIMIZER_FIELDS_ADDED_IN_3_0` / `2.x` backfill notes and `Future Improvements`
  with `3.0.0`'s `SCHEMA_VERSION = 1` policy and finalized symbols.

#### 49. [docs/stability.md](../stability.md) (Modify)

- **Type / Scope**: Public Stability & Checkpoint Policy Documentation
- **Proposed Changes**: Document that `3.0.0` establishes a reset `SCHEMA_VERSION = 1` baseline prior to first PyPI
  publication (removing internal Rollfast `1.x` and pre-PyPI `2.x` checkpoint/manifest shims while keeping
  `tests/compat/public_api_v2.json` for historical API diffing) and list stability guarantees for `auxinax.optim.codecs`
  and lazy `auxinax.integrations.lignax`.

#### 50. [docs/finetuning/compatibility.md](../finetuning/compatibility.md) (Modify)

- **Type / Scope**: Checkpoint Compatibility Guide
- **Proposed Changes**: Replace pre-PyPI `2.x` checkpoint-backfill documentation with the `3.0.0` `SCHEMA_VERSION = 1`,
  `"encoded_state_leaf"`, and `master_split_bf16` checkpoint rules.

#### 51. [docs/finetuning/precision.md](../finetuning/precision.md) (Modify)

- **Type / Scope**: Fine-Tuning Precision Guide
- **Proposed Changes**: Document `PrecisionConfig(master_params="split")`, `bf16_split_master_precision`,
  `split_bf16_params`, `reconstruct_split_params`, QAT latent-weight rejection vs. QLoRA BF16 adapter support, and
  memory tables comparing standard BF16 mixed precision (`14 B/param`), BF16 split masters + companded moments
  (`~5.125 B/param`), and master-free BF16 + companded moments (`~4.125 B/param`).

#### 52. [docs/finetuning/configuration.md](../finetuning/configuration.md) (Modify)

- **Type / Scope**: Fine-Tuning Configuration Reference
- **Proposed Changes**: Update `StateQuantizationConfig(enabled, codec, keep_fp32_tags)` and `PrecisionConfig` tables
  and runnable Python fences.

#### 53. [docs/finetuning/memory.md](../finetuning/memory.md) (Modify)

- **Type / Scope**: Fine-Tuning Memory & Offload Guide
- **Proposed Changes**: Update runnable `StateQuantizationConfig(...)` fences in Checkpoint 2, and document
  `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `codec_state_health`,
  `StateLeafSummary.{codec_id, group_axis, fallback_reason}`, and atomic `EncodedStateLeaf` host offload.

#### 54. [docs/finetuning/optimizers.md](../finetuning/optimizers.md) (Modify)

- **Type / Scope**: Fine-Tuning Optimizers Guide
- **Proposed Changes**: Document which optimizer families compose with `StateQuantizationConfig` (without mutating
  `optimizer.name = "adamw8"`) and which families require float moments.

#### 55. [docs/finetuning/state_and_checkpoints.md](../finetuning/state_and_checkpoints.md) (Modify)

- **Type / Scope**: State & Checkpoints Guide
- **Proposed Changes**: Update the Checkpoint 1 manifest compatibility error snippet for canonical `"optimizer"`, and
  document `"encoded_state_leaf"` array checkpoint persistence, mandatory `master_params` saving under `"always"` and
  `"split"`, and `reconfigure_optimizer` strict codec matching and `strict=False` reset reporting.

#### 56. [docs/finetuning/training_steps.md](../finetuning/training_steps.md) (Modify)

- **Type / Scope**: Training Steps Guide
- **Proposed Changes**: Document `1 B/elem` `int8` residuals in `FineTuneStepState.master_params`, step-0
  `master_params` handoff on `init_finetune_step_state`, `OptimizerBundle.apply_split_updates`, and `SAM`/`ASAM` +
  `EMA`/`SWA` behavior under `master_params="split"`.

#### 57. [docs/low-precision.md](../low-precision.md) (Modify)

- **Type / Scope**: Low-Precision User Guide
- **Proposed Changes**: Add Tier-1 (`bf16_split_master_precision` + `StateQuantizationConfig`) and Tier-2
  (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, and `LignaxQSpecCodec` tagged `docs-test:requires=lignax`)
  end-to-end guides.

#### 58. [docs/optimizers/adam.md](../optimizers/adam.md) (Modify)

- **Type / Scope**: Adam / AdamW Optimizer Guide
- **Proposed Changes**: Migrate the runnable `adamw8` fence from `QuantizedBlocks` to `EncodedStateLeaf` in Checkpoint
  2, and document `mu_dtype: MomentStorage` on `adamw` and `caution=True` / `partition_axis_names` on unified `adamw8`.

#### 59. [docs/optimizers/index.md](../optimizers/index.md) (Modify)

- **Type / Scope**: Optimizers Overview Guide
- **Proposed Changes**: Add `auxinax.optim.codecs` overview and the per-family `MomentStorage` compatibility table.

#### 60. [docs/releases/3.0.0.md](../releases/3.0.0.md) (Modify)

- **Type / Scope**: Release Notes
- **Proposed Changes**: Record low-precision storage and state-codec additions (`StateCodec`, `EncodedStateLeaf`,
  `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `master_params="split"`, lazy `LignaxQSpecCodec`) and pre-PyPI
  removals (`QuantizedBlocks`, `ScaleByAdam8State`, `BlockLayout`, `CodebookQuantizer`, `QuantizedBlocks`-coupled
  helpers, `1.x`/`2.x` backfill shims).

#### 61. [README.md](../../README.md) (Modify)

- **Type / Scope**: Repository Landing Page
- **Proposed Changes**: Add concise low-precision training summary (`~5.125 B/param` split masters + companded moments)
  and lazy `LignaxQSpecCodec` overview.

#### 62. [examples/finetuning/meristax_adamw8.py](../../examples/finetuning/meristax_adamw8.py) (Modify)

- **Type / Scope**: Fine-Tuning Example Script (Updated in Checkpoint 2)
- **Proposed Changes**: Migrate `StateQuantizationConfig(enabled=True, block_size=2048, min_size=4096)` to the
  codec-first `StateQuantizationConfig(enabled=True, codec=Blockwise8Codec(block_size=2048, min_size=4096))` API.

#### 63. [tests/compat/public_api_v3.json](../../tests/compat/public_api_v3.json) (Modify)

- **Type / Scope**: Public API Snapshot (Updated in Lockstep Across Checkpoints 2, 3, and 5)
- **Proposed Changes**: Update `3.0.0` exported symbol snapshot for `auxinax`, `auxinax.optim` (adding `"codecs"`),
  `auxinax.optim.codecs`, `auxinax.optim.adam8`, `auxinax.finetune`, and `auxinax.integrations` (keeping
  `public_api_v2.json` unchanged).

#### 64. [tests/compat/test_public_imports.py](../../tests/compat/test_public_imports.py) (Modify)

- **Type / Scope**: Import Firewall Compatibility Test
- **Proposed Changes**: Verify in fresh subprocesses (with optional packages installed) that `import auxinax`,
  `import auxinax.finetune`, `import auxinax.integrations`, and `import auxinax.integrations.lignax` keep `"lignax"`,
  `"meristax"`, and `"equinox"` absent from `sys.modules`; also assert `"auxinax.finetune" not in sys.modules` after
  `import auxinax.integrations.lignax` and assert `"lignax"` and `"auxinax.integrations.lignax"` remain absent after
  `import auxinax.integrations.meristax`.

#### 65. [tests/compat/test_optimizer_signatures.py](../../tests/compat/test_optimizer_signatures.py) (Modify)

- **Type / Scope**: Optimizer Signature Compatibility Test (Updated in Checkpoint 2)
- **Proposed Changes**: Update signature checks for `scale_by_adam(..., leaf_storage=...)`, `scale_by_adam8` / `adamw8`
  (removing `block_layout` and adding `caution`, `partition_axis_names`), and widened `mu_dtype: MomentStorage` across
  wrappers.

#### 66. [tests/reference/README.md](../../tests/reference/README.md) (Modify)

- **Type / Scope**: Reference Trace Provenance Documentation
- **Proposed Changes**: Record pinned upstream commits (`databricks/flashoptim@43548ceebbbdb869c4ea9db7b21bba1cf9ae7004`
  and `HomebrewML/HeavyBall@44b4bb46483da14d81f2417c2bb39e0c9da42fb3`) and trace-generation commands for
  `split_bf16_int8.json` and `flashoptim_companded.json`.

#### 67. `tests/reference/split_bf16_int8.json` (Create)

- **Type / Scope**: Pinned Upstream Reference Trace
- **Proposed Changes**: Store deterministic FlashOptim (`_compute_ecc_bits`, `_apply_error_correction`) and HeavyBall
  (`_ULPState`, `_log_ulp`, `_scale_by_exp2`) 24-bit encode/decode and multi-step AdamW traces covering normal values,
  subnormals (`|x| < 2^-126`), power-of-two boundaries, zeros, and 24-bit decayed weights.

#### 68. `tests/reference/flashoptim_companded.json` (Create)

- **Type / Scope**: Pinned Upstream Reference Trace
- **Proposed Changes**: Store `databricks/flashoptim@43548cee` traces covering signed softsign `mu` and `sqrt(nu)`
  companded AdamW updates on 2D Linear and 4D Conv2d tensors for both `float16` and `bfloat16` group scales.

#### 69. `tests/test_split_storage.py` (Create)

- **Type / Scope**: Unit & Reference-Parity Test Suite
- **Proposed Changes**: Test `src/auxinax/_storage.py` (`split_bf16_int8_encode/decode/add_update`, subnormal FTZ/DAZ
  safety at `ls = -134`, `NaN`/`+/-Inf` preservation, FlashOptim deterministic replay against `split_bf16_int8.json`,
  and HeavyBall stochastic rounding unbiased expectation).

#### 70. `tests/test_codecs.py` (Create)

- **Type / Scope**: Codec Unit, Reference-Parity, & Optimizer Matrix Test Suite
- **Proposed Changes**:
  - **Container & codecs:** Test `EncodedStateLeaf` (eager JSON-canonical `metadata()` validation, tuple-container
    `_unzip_leaf_tuple_tree` safety with `_is_state_or_aux_leaf`), `CompandedCodec` (`flashoptim_companded.json` parity,
    Linear `(O, I)` -> axis `1`, Conv2d `(512, 256, 3, 3)` -> axis `1`, depthwise Conv2d `(512, 1, 7, 7)` -> axis `0`,
    `forbidden_axes` override and `psgd.kron` `scanned_layers` exclusion, `size < min_size` and indivisible fallbacks),
    `SplitCodec` (nearest and batched-PRNG stochastic), and `Blockwise8Codec` (8-step register binary search parity vs.
    `jnp.searchsorted`, including exact ties and `NaN -> 0`).
  - **Optimizer matrix & fail-fast guards:** Cover `muon` (including `ConvLayout(mode="fourier")`), `normuon`,
    `contramuon`, `contranormuon`, `trasmuon`, `aurora`, `riemannian_aurora`, `prism`, `rmnp`, `kron`, `pion` (with
    `b2=None` and `b2 > 0`), `galore_adamw` (including `state_on_basis_refresh in {"reset", "transport"}`),
    `apollo_adamw`, `*_hyperball`, `soda_*`, and `schedule_free_{adam,prism,aurora}`. Assert `ValueError` on
    `use_magma=True` with `StateCodec` (including `scale_by_kron`), `momentum_accumulator="heavy_ball"` with 8-bit EMA
    codecs, `StateCodec` in `soda`/`schedule_free` `state_dtype`, complex params, `SplitCodec(stochastic_rounding=True)`
    and grouped codecs on `galore_adamw`/`apollo_adamw`.

#### 71. [tests/test_adam.py](../../tests/test_adam.py) (Modify)

- **Type / Scope**: Adam Unit Test Suite
- **Proposed Changes**: Add tests for `scale_by_adam(..., mu_dtype=CompandedCodec()|SplitCodec(), leaf_storage=...)`,
  mixed encoded / BF16 fallback / forced FP32 leaf trees, and `adamw(..., caution=True, mu_dtype=CompandedCodec())`.

#### 72. [tests/test_adam8.py](../../tests/test_adam8.py) (Modify)

- **Type / Scope**: AdamW8 Unit Test Suite (Updated in Checkpoint 2)
- **Proposed Changes**: Migrate `QuantizedBlocks` assertions to `EncodedStateLeaf` + `Blockwise8Codec` and test
  `adamw8(..., caution=True, partition_axis_names=...)`.

#### 73. [tests/test_stochastic_rounding.py](../../tests/test_stochastic_rounding.py) (Modify)

- **Type / Scope**: Stochastic Rounding Unit Test Suite
- **Proposed Changes**: Verify consolidated `_storage._stochastic_round_bf16` parity across `apply_updates` and float
  moment storage.

#### 74. [tests/test_multidevice_cpu.py](../../tests/test_multidevice_cpu.py) (Modify)

- **Type / Scope**: 4-Device CPU SPMD & Sharding Test Suite
- **Proposed Changes**: Verify 4-device CPU GSPMD, compiled `jax.jit(tx.init)` inside `jax.set_mesh(mesh)` asserting
  immediate buffer shardings (`_scale_sharding_like`, including non-divisible `(dim // D) % group_size != 0` halo
  replication without JAX init crashes) before the first update, `jax.lax.axis_index(partition_axes)` key folding for
  stochastic split rounding, and manual `shard_map` parity for `CompandedCodec` (confirming mesh-invariant
  `EncodedStateLeaf` shapes and `OptimizerReport.warnings` when `local_extent % 32 != 0`), `SplitCodec`,
  `Blockwise8Codec`, and `master_params="split"`.

#### 75. [tests/test_optimizer_performance.py](../../tests/test_optimizer_performance.py) (Modify)

- **Type / Scope**: CUDA-Graph & Compilation Performance Guard Suite (Updated in Checkpoint 2)
- **Proposed Changes**: Assert zero top-level `jax.lax.cond` primitives in jaxpr/HLO across `CompandedCodec`,
  `SplitCodec`, `Blockwise8Codec`, and `master_params="split"` update paths; migrate
  `test_direct_quantized_zero_init_matches_quantization` to `Blockwise8Codec.init_leaf` vs.
  `Blockwise8Codec.encode_leaf(zeros)`; and migrate `test_adam8_preserves_parent_and_stochastic_leaf_keys` to
  `Blockwise8Codec` (`0` splits with `next_state.key == state.key` when `stochastic_rounding=False`, and `3` batched
  splits when `stochastic_rounding=True`).

#### 76. [tests/test_api.py](../../tests/test_api.py) (Modify)

- **Type / Scope**: Top-Level Public API Test Suite (Updated in Checkpoints 2 and 3)
- **Proposed Changes**: Assert presence of new public codec and split-master exports and absence of removed pre-3.0
  `QuantizedBlocks`, `ScaleByAdam8State`, `BlockLayout`, `CodebookQuantizer`, and `QuantizedBlocks`-coupled helpers.

#### 77. [tests/finetune/test_configs.py](../../tests/finetune/test_configs.py) (Modify)

- **Type / Scope**: Fine-Tuning Config Unit Test Suite
- **Proposed Changes**: Test `PrecisionConfig(master_params="split", parameter_rounding="nearest"|"stochastic")`
  validation, `OptimizerConfig(name="adamw8", caution=True)`, codec-first
  `StateQuantizationConfig(enabled, codec, keep_fp32_tags)` `to_dict()` (including `enabled=False`) and closed
  `from_dict()` round-trips (including `ValueError` on `"lignax_qspec"` / unknown `codec_id`), and removal of pre-PyPI
  `1.x`/`2.x` config shims.

#### 78. [tests/finetune/test_precision_modes.py](../../tests/finetune/test_precision_modes.py) (Modify)

- **Type / Scope**: Fine-Tuning Precision Policy Test Suite
- **Proposed Changes**: Test `bf16_split_master_precision`, `split_bf16_params` (`template`, `mask`, default, mutual
  exclusion, `complex*`/`float16` `TypeError`), `reconstruct_split_params`, `PrecisionReport` fields (`1 B/elem`
  `master_param_bytes` on BF16 leaves), `bf16_master_free_precision()` + `StateQuantizationConfig` fallback dtype
  inheritance, and fail-fast `ValueError` on `float16`, zero-BF16 plans,
  `ScheduleFreeState`/`HyperballState`/`SodaState`/`ScaleByPionState`, and BF16 QAT latent weights (tagged plans and
  passive wrapper detection without false-positiving on generic `.weight` wrappers) while allowing QLoRA BF16 adapters
  over frozen integer weights.

#### 79. [tests/finetune/test_master_params_step.py](../../tests/finetune/test_master_params_step.py) (Modify)

- **Type / Scope**: Master-Parameter Step Test Suite
- **Proposed Changes**: Test `master_params="split"` across composite and standalone master step builders (plus
  fail-fast `ValueError` on all seven direct-parameter step helpers via `_check_direct_precision`),
  `OptimizerBundle.apply_split_updates`, universal 24-bit decoupled weight decay parity via `_with_split_master_params`
  against FP32 masters across AdamW, hybrid (`muon_adam`, `kron_adam`), and projected/research (`galore`, `apollo`,
  `dion3`, `soap`) plans, `project_params_fn` running on 24-bit reconstructed FP32 candidates before re-split,
  non-collective multi-step accumulation (`accumulation.steps > 1`), `freeze_after_steps`, and non-finite rollback
  preserving `(visible_params, master_residuals)`.

#### 80. [tests/finetune/test_stateful_step.py](../../tests/finetune/test_stateful_step.py) (Modify)

- **Type / Scope**: Stateful Step Builder Test Suite
- **Proposed Changes**: Test `init_finetune_step_state` (including step-0 `master_params` handoff seeding step-0
  `EMA`/`SWA` via `_reseed_averaging_state` while leaving caller-supplied `optimizer_state` unmodified) and
  `make_finetune_update_step` under `bf16_split_master_precision(stochastic_rounding=False|True)` +
  `StateQuantizationConfig(enabled=True)`.

#### 81. [tests/finetune/test_stateful_sam_step.py](../../tests/finetune/test_stateful_sam_step.py) (Modify)

- **Type / Scope**: Stateful SAM / ASAM Step Test Suite
- **Proposed Changes**: Test `make_finetune_sam_step` under `master_params="split"`, verifying Pass-1 residual
  immutability and Pass-2 24-bit commit, and assert fail-fast `ValueError` on direct-parameter `make_stateful_sam_step`
  under `master_params="split"`.

#### 82. [tests/finetune/test_averaging.py](../../tests/finetune/test_averaging.py) (Modify)

- **Type / Scope**: `EMA` / `SWA` Averaging Test Suite
- **Proposed Changes**: Verify step-0 (`_reseed_averaging_state`) and per-step leaf-local 24-bit `EMA`/`SWA` parity
  against FP32 masters under `master_params="split"`, `master_residuals` pass-through to inner `tx.update`, FP32
  projection before `state_dtype` cast, and fail-closed `ValueError` when `master_residuals` is omitted on direct
  `bundle.tx.update` calls.

#### 83. [tests/finetune/test_adamw8_from_plan.py](../../tests/finetune/test_adamw8_from_plan.py) (Modify)

- **Type / Scope**: Plan-Aware Quantized AdamW Test Suite
- **Proposed Changes**: Verify `adamw8_from_plan` remains pinned to `Blockwise8Codec` (rejecting `enabled=False` or
  non-`Blockwise8Codec` with `ValueError`), update `_moment_precision` / `_state_policies` assertions to `codec_id`
  strings, and verify `StateQuantizationConfig(enabled=True)` composes with
  `OptimizerConfig(name="adamw", caution=True)` and retains single-tree `_FactorizedAdamWState` on `keep_fp32_tags`
  plans.

#### 84. [tests/finetune/test_factorized_compiler.py](../../tests/finetune/test_factorized_compiler.py) (Modify)

- **Type / Scope**: Factorized Compiler Fast-Path Test Suite
- **Proposed Changes**: Verify `_FactorizedAdamWState` per-leaf `leaf_storage` parity (including simultaneous encoded,
  BF16 fallback, and forced FP32 leaves) against `MultiTransformState`, and 24-bit weight decay under
  `master_params="split"` via `_with_split_master_params`.

#### 85. [tests/finetune/test_hybrid_from_plan.py](../../tests/finetune/test_hybrid_from_plan.py) (Modify)

- **Type / Scope**: Plan-Aware Hybrid Optimizer Test Suite
- **Proposed Changes**: Verify `StateQuantizationConfig(enabled=True, codec="companded"|"split")` across `muon_adam`,
  `normuon_adam`, `aurora_adam`, `prism_adam`, and `kron_adam` while forcing FP32 moments on `QUANT_PARAM_TERMS` groups.

#### 86. [tests/finetune/test_serialization.py](../../tests/finetune/test_serialization.py) (Modify)

- **Type / Scope**: Manifest & Pickle Checkpoint Test Suite
- **Proposed Changes**: Remove pre-PyPI `1.x`/`2.x` backfill tests; verify `SCHEMA_VERSION = 1` manifests with the 9
  canonical keys and 15-key `_COMPATIBILITY_FIELDS` (including strict `has_project_params_fn`), retained
  `_FIELD_SCHEMA_DATACLASSES` (`RNGStreams`, `StepCounters`), deterministic `_CHECKPOINT_FORMAT` rejection, mandatory
  `master_params` enforcement for `"always"` and `"split"`, mandatory `rng` enforcement for
  `parameter_rounding == "stochastic"`, and `EncodedStateLeaf` pickle checkpoint round-trips.

#### 87. [tests/finetune/test_array_storage.py](../../tests/finetune/test_array_storage.py) (Modify)

- **Type / Scope**: Array Checkpoint Persistence & Cross-Mesh Restore Test Suite
- **Proposed Changes**: Test `_schema_without_scalar_values` preserving `"value"` keys inside `"encoded_state_leaf"`
  `"metadata"`, JSON `tuple -> list` and type-strict `bool` vs. `int` canonical schema matching, cross-codec mismatch
  rejection (`CompandedCodec` vs. `Blockwise8Codec`), 4-device -> 1-device and 2x2 cross-mesh restore of
  `EncodedStateLeaf` and `int8` split master residuals, and `ml_dtypes` sub-byte/FP8 `.view(np.uint8)` NPY round-trips.

#### 88. [tests/finetune/test_state_memory_diagnostics.py](../../tests/finetune/test_state_memory_diagnostics.py) (Modify)

- **Type / Scope**: Memory Estimation & Diagnostics Test Suite
- **Proposed Changes**: Verify byte-exact equality among `bundle.report.estimated_state_bytes`,
  `builders.estimate_optimizer_state`, `estimate_optimizer_state_memory`, and initialized state bytes across
  `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, and codec-enabled `kron_adam` (`is_plain_kron` guard); test
  expected vs. unintended multi-child sharding mismatch detection in `_summarize_leaf`, 3-bucket `total_bytes` sum
  conservation, `StateLeafSummary.{codec_id, group_axis, fallback_reason}` preserved through
  `_with_estimated_placement`, `1 B/elem` `int8` residual accounting,
  `low_precision_update_metrics(..., master_residuals=...)`, and
  `codec_state_health(state, *, master_residuals=..., partition_axes=...)` metrics.

#### 89. [tests/finetune/test_state_migration.py](../../tests/finetune/test_state_migration.py) (Modify)

- **Type / Scope**: State Migration Test Suite
- **Proposed Changes**: Verify local `normalize_adamw_core` handling on codec-enabled `_FactorizedAdamWState`,
  same-codec verbatim transfer qualified by the next compiled optimizer update on at least two same-shaped parameters
  with distinct gradients, buffer shape/dtype mismatch rejection in `_compatible_leaf`, and `strict=True` failure /
  `strict=False` reset appending per-leaf mismatch reasons to `StateTransferReport.warnings` on codec-to-codec or
  codec-to-FP32 transitions.

#### 90. [tests/finetune/test_state_offload.py](../../tests/finetune/test_state_offload.py) (Modify)

- **Type / Scope**: Host-Memory Offload Test Suite
- **Proposed Changes**: Verify atomic `EncodedStateLeaf` offload across `min_bytes` (keeping small `scale` buffers
  paired with `values`), `state_offload_manifest` and `target == "device"` paths, and per-child sharding restoration
  from `reference` on a 4-device CPU mesh.

#### 91. `tests/integrations/test_lignax_codec.py` (Create)

- **Type / Scope**: Optional `lignax` Integration Test Suite
- **Proposed Changes**:
  - **Import isolation & validation:** Skip when `lignax` is absent; when run against editable sibling `../lignax` in an
    isolated venv, verify PEP 562 lazy import isolation, missing-`lignax` `ImportError` message, eager `Fixed`/`Learned`
    and `(TypeError, ValueError)` non-JSON estimator rejection, stateless signed-`nu` warning, and `forbidden_axes`
    rejection across `Tensor`/`Channel`/`Block`/`Block2D`.
  - **Init, numerics, sharding, & checkpoints:** Verify `NF4` step-0 zero-code `7 == 0.0` initialization without FP32
    allocation, asymmetric `MinMax` `zero_point` init, `0x7F` E8M0 unit-scale init, `_scale_sharding_like`
    (`PartitionSpec()` on `nvfp4` `global_scale`), non-finite `NaN` scale poisoning (`0xFF` on E8M0, `jnp.nan` on float
    scales), 1D bias and `Conv2d` trailing-axis automatic fallbacks with `fallback_reason`, asymmetric
    `(mu_spec=mxfp8, nu_spec=nf4)` pairing, stochastic PRNG key forwarding, mesh-invariant `packed=False` and
    `packed=True` HBM accounting / cross-mesh restore, and `MXFP8` vs. `NVFP4` array checkpoint schema mismatch
    rejection.

#### 92. [benchmarks/finetuning/memory.py](../../benchmarks/finetuning/memory.py) (Modify)

- **Type / Scope**: GPU Transient-HBM Qualification Benchmark (Updated in Checkpoint 2, Extended in Checkpoints 3–4)
- **Proposed Changes**: Migrate `StateQuantizationConfig(...)` calls to codec-first API in Checkpoint 2; add GPU
  qualification modes (`donate_argnums=(0, 1)`, synthetic gradient-only ViT-Base/Large tree) measuring both paired-delta
  `temp_size_in_bytes` on `make_finetune_update_step` (`GradientPolicy(nonfinite="skip")` against
  `matched_baseline_step`: `moment_dtype=jnp.bfloat16, state_quantization.enabled=False` for moment codecs and
  `master_params="never"` for `master_params="split"`) and unguarded single-pass absolute `temp_size_in_bytes` above
  donated I/O aliasing on `make_master_update_step` (`GradientPolicy(nonfinite="none")`) across `CompandedCodec`,
  `SplitCodec`, `Blockwise8Codec`, and `bf16_split_master_precision()`, asserting `<= 2.0 * max_leaf_fp32_bytes`.

#### 93. [benchmarks/finetuning/convergence.py](../../benchmarks/finetuning/convergence.py) (Modify)

- **Type / Scope**: GPU ViT Fine-Tuning Convergence Qualification Benchmark
- **Proposed Changes**: Add a `--profile vit` CLI option with lazy optional `meristax`/`equinox` imports inside that
  branch (keeping the default offline synthetic quadratic profile runnable without optional dependencies) running the
  Meristax ViT fine-tuning validation-accuracy qualification (`>= 3` seeds) comparing
  `bf16_split_master_precision() + CompandedCodec` against `bf16_mixed_precision()` (`<= 0.2` pp or 1 std) and
  `bf16_master_free_precision()` for workstation and Nebius GPU runs prior to switching `StateQuantizationConfig.codec`
  default to `"companded"`.

#### 94. [benchmarks/optimizer_state/adamw8.py](../../benchmarks/optimizer_state/adamw8.py) (Modify)

- **Type / Scope**: Optimizer-State Throughput & Footprint Microbenchmark (Updated in Checkpoint 2)
- **Proposed Changes**: Compare `Blockwise8Codec` (register binary search), `CompandedCodec`, and `SplitCodec` step
  latency and resident `EncodedStateLeaf` bytes (`tree_state_nbytes`).

### Verification Plan

- **Minimal Base-Dependency & Lazy Import Firewall:**
  - `uv run --no-project --isolated --with-editable . python -c "import auxinax"` (must succeed with only `jax` and
    `optax`).
  - `uv run pytest tests/compat/test_public_imports.py -q` (asserts `"lignax"`, `"meristax"`, and `"equinox"` stay out
    of `sys.modules` after importing `auxinax`, `auxinax.finetune`, `auxinax.integrations`, and
    `auxinax.integrations.lignax`; asserts `"auxinax.finetune" not in sys.modules` after
    `import auxinax.integrations.lignax`; and asserts `"lignax"` and `"auxinax.integrations.lignax"` stay absent after
    `import auxinax.integrations.meristax`).
- **Reference Parity & Core Codec / Split-Storage Unit Tests:**
  - `uv run pytest tests/test_split_storage.py tests/test_codecs.py tests/test_adam.py tests/test_adam8.py tests/test_stochastic_rounding.py tests/test_optimizer_performance.py -q`
  - Confirms replay against `tests/reference/split_bf16_int8.json` and `tests/reference/flashoptim_companded.json`,
    FTZ/DAZ subnormal safety, zero top-level `jax.lax.cond`, and batched PRNG key splitting.
- **4-Device CPU Sharding, Checkpoint, Offload, Migration, & Fine-Tuning Suites:**
  - `XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest tests/test_multidevice_cpu.py tests/finetune -q`
  - Confirms immediate compiled `jax.jit(tx.init)` sharding placement (`_scale_sharding_like`), 4-device -> 1-device /
    2x2 cross-mesh array checkpoint restore, atomic `EncodedStateLeaf` offload, 24-bit decay and `EMA`/`SWA` parity via
    `_with_split_master_params`, and byte-exact state estimation.
- **Isolated `LignaxQSpecCodec` Integration Suite:**
  - Install editable `.` and sibling `../lignax` (`--group dev`) into a separate virtual environment and run
    `<venv>/bin/python -m pytest tests/integrations/test_lignax_codec.py tests/compat/test_public_imports.py -q`.
- **Full Regression, Minimum-Version Matrix, Static Analysis, & Executable Docs:**
  - `uv run pytest`
  - External minimum-bound venv check matching `.gitlab-ci.yml` `test-minimum` (`jax==0.11.1`, `optax==0.2.8`, and
    `meristax`): `XLA_FLAGS=--xla_force_host_platform_device_count=4 <min-venv>/bin/python -m pytest` and
    `uv run ty check --python <min-venv>/bin/python`.
  - `uv run ruff check . && uv run ruff format --check . && uv run ty check`
  - `uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests`
  - `uv run pytest tests/test_docs_snippets.py -q` (verifies all runnable Markdown Python fences and all relative links
    / heading anchors).
- **Target-GPU Hardware Qualification (workstation GPU `>= 16 GB` VRAM iteration -> Nebius H100/H200 `>= 80 GB` HBM gate
  before tagging `3.0.0`):**
  - Run `benchmarks/finetuning/memory.py` with `JAX_PLATFORMS=cuda,cpu`, verifying both paired-delta
    (`make_finetune_update_step`, `GradientPolicy(nonfinite="skip")`) and unguarded single-pass absolute
    (`make_master_update_step`, `GradientPolicy(nonfinite="none")`, above donated I/O aliasing) transient HBM overhead
    `<= 2.0 * max_leaf_fp32_bytes` across `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, and
    `bf16_split_master_precision()`.
  - Run `benchmarks/finetuning/convergence.py --profile vit` on a Meristax ViT fine-tuning workload on Nebius GPU
    (`>= 3` seeds), verifying `bf16_split_master_precision() + CompandedCodec` stays within `0.2` pp or 1 std of
    `bf16_mixed_precision()` and matches or beats `bf16_master_free_precision()` on validation accuracy before switching
    `StateQuantizationConfig.codec`'s default to `"companded"`.

### Cross-Repository Intake and Contract Alignment

After all five rollout checkpoints and verification suites pass, synchronize the active git-ignored cross-repository
coordination notes in sibling `../lignax` so `auxinax`, `lignax`, and `meristax` stay aligned (these files sit outside
`auxinax`'s tracked tree and must never be linked with Markdown hyperlinks from tracked files per `AGENTS.md`):

- `../lignax/tmp/intake/cross_library_quantization_contract.md` (the shared cross-library quantization contract, which
  supersedes the frozen Dec 4 `../lignax/tmp/intake/lignax_scope_decisions.md` snapshot):
  1. Replace the pre-Spec-`03` `_LeafStorageSpec` / speculative grid-projector slot note in its §2.4 with
     `src/auxinax/_storage.py` and `auxinax.finetune._MasterStoragePolicy` (`master_params="split"`, stateless
     `_with_split_master_params` 24-bit weight decay and `EMA`/`SWA` across 17 of 18 `OptimizerName` plan families—all
     except `schedule_free_adam`—and fail-fast `ValueError` on BF16 `FakeQuantized` QAT latents, never skipping).
  1. Update the `StateCodec` / `EncodedStateLeaf` / `StateQuantizationConfig(enabled, codec, keep_fp32_tags)` contract:
     `CompandedCodec` logical rightmost non-forbidden `dim % 32 == 0` axis with `_scale_sharding_like` and zero padding
     (with `shampoo` excluded in `3.0.0`), `SplitCodec`, `Blockwise8Codec` replacing `QuantizedBlocks`, and lazy PEP 562
     `auxinax.integrations.lignax.LignaxQSpecCodec(mu_spec, nu_spec=None, *, min_size=4096, fallback_dtype=None, packed=False)`
     with non-finite `NaN` scale poisoning, `zero_point` allocation, `0x7F` E8M0 unit-scale initialization, and
     mesh-invariant `packed=True`.
  1. Record Auxinax `3.0.0`'s pre-PyPI `SCHEMA_VERSION = 1` (`array_storage._VERSION = 1`) checkpoint reset, zero
     changes required in `lignax v0.1.2`, `RNGStreams.stochastic_rounding` usage for `master_params="split"` +
     `parameter_rounding="stochastic"` (with `axis_index` folding under `shard_map`), and the paired-delta + unguarded
     single-pass GPU HBM qualification gates.
- `../lignax/tmp/intake/auxinax_from_lignax.md`:
  - Update Spec `03` status to implemented, replace stale `QuantizedBlocks` / `_LeafStorageSpec` /
    `LignaxQSpecCodec(spec)` signatures with the finalized public API from Spec `03` §7.1, and record zero edits
    required in `lignax v0.1.2`.
- `../lignax/tmp/egm/auxinax_lignax_v0_1_guide.md`:
  - Add a brief superseding pointer replacing its pre-Spec-`03` `LeafStorageSpec`, `OptimizerStateCodec`, and
    `master_params="bf16+int8"` terms with Spec `03` §7.1's finalized symbols (`_storage.py`, `StateCodec`,
    `master_params="split"`, and `LignaxQSpecCodec`).
- `../lignax/tmp/intake/meristax_from_lignax.md`:
  - Confirm `meristax` parameter tags (`"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`) and
    `FakeQuantized` / `QArray` wrapper invariants remain compatible with Auxinax Spec `03` (FP32 QAT latents vs. QLoRA
    BF16 LoRA adapters under `master_params="split"`, and unconditional FP32 moments on `QUANT_PARAM_TERMS`).

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
