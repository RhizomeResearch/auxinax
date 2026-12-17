# `auxinax.optim`

## Overview

Experimental and structured JAX/Optax gradient transformations and full optimizer wrappers, including first-order
(`adam`, `adam8`, `adafactor`), subspace-projected (`galore`, `apollo`), spectral/orthogonalized matrix (`dion`, `muon`,
`normuon`, `trasmuon`, `pion`, `prism`, `aurora`, `rmnp`, `orthogonalization`), tensor-preconditioned (`psgd`, `soap`,
`shampoo`), norm-constrained (`hyperball`), initialization-anchored (`soda`), sharpness-aware (`sam`), and
momentum-masked (`magma`) optimizers.

## Interface

- Exported Submodule Namespaces (`[__init__.py:__all__]`):

  - `adafactor`, `dion`, `adam`, `adam8`, `apollo`, `aurora`, `codecs`, `convolution`, `dimension_numbers`, `galore`,
    `hyperball`, `magma`, `muon`, `normuon`, `orthogonalization`, `pion`, `prism`, `psgd`, `rmnp`, `sam`, `shampoo`,
    `soap`, `cautious`, `soda`, `trasmuon`.

- State Codecs & Flat Encoded Storage (`[codecs.py]`):

  - `CodecRole`, `CodecLeafPlan`, `EncodedStateLeaf`, `StateCodec`, `PairedStateCodec`, `CompandedCodec`, `SplitCodec`,
    `Blockwise8Codec`, `MomentStorage`, `DYNAMIC_SIGNED_CODEBOOK_ID`, `DYNAMIC_UNSIGNED_CODEBOOK_ID`,
    `SYMMETRIC_INT8_CODEBOOK_ID`, `tree_state_nbytes` (`[codecs.py:__all__]`).
  - `EncodedStateLeaf` stores flat JAX array buffers (`buffers: tuple[jax.Array, ...]`) with static PyTree aux metadata
    (`codec_id`, `role`, `logical_shape`, sorted `metadata_items`, JSON-canonical `metadata()`, `nbytes`), registered
    via `jax.tree_util.register_pytree_with_keys` and deliberately omitting `.shape`/`.dtype` so array-assuming code
    never mistakes an encoded leaf for a plain tensor.
  - `CompandedCodec(group_size=32, scale_dtype=jnp.bfloat16, min_size=4096, fallback_dtype=None, forbidden_axes=())`
    stores 8-bit EMA moments (signed softsign `int8` `mu`, pre-absmax `sqrt` `uint8` `nu`) along the rightmost
    non-forbidden logical axis divisible by `group_size` using shape-cached `@jax.jit` inner kernels
    (`_companded_encode_kernel`, `_companded_decode_kernel`), preserving ND GSPMD shardings (`_scale_sharding_like`) and
    Explicit-mesh halo compatibility (`_reshard_for_grouping`) outside `@jax.jit`, widening BF16/FP16 scales via
    `_widen_scale_f32` to prevent XLA GPU downcast elision.
  - `SplitCodec(stochastic_rounding=False, min_size=0, fallback_dtype=None)` stores 24-bit half-shifted ULP
    `(bf16_hi, int8_lo)` moments for any accumulator (EMA or heavy-ball) via shape-cached `@jax.jit` encode/decode
    kernels (`_split_codec_decode_kernel`, `split_bf16_int8_encode`).
  - `Blockwise8Codec(block_size=2048, min_size=4096, scale_dtype=jnp.float32, fallback_dtype=None, stochastic_rounding=False, quantizer="dynamic")`
    stores flat blockwise 8-bit moments via shape-cached `@jax.jit` encode/decode kernels
    (`_blockwise8_encode_{nearest,sr}_kernel`, `_blockwise8_decode_kernel`) using a zero-gather, zero-transcendental
    FP32-exponent algebraic encoder (`_encode_dynamic_codebook`, keeping clamped upper-bin index arithmetic in `int32`
    before the final `uint8` cast to avoid XLA GPU `uint8` comparison miscompilation) instead of `jnp.searchsorted`
    (falling back on 0-element leaves via `below_min_size`), with bit-exact checkpoint decoding via `_dynamic_codebook`,
    zero-gather `_decode_dynamic_codebook_fast`, and elementwise 12-round Threefry-2x32-12 sampling
    (`_storage._uniform_f32_from_words_impl`) for stochastic rounding probabilities.
  - `PairedStateCodec(mu=..., nu=...)` routes `mu` and `nu` to distinct codecs (`ema_only` is `True` when either side is
    EMA-only; passing bare 2-tuples to `mu_dtype` raises `TypeError`).

- Dimension Routing & Orthogonalization (`[dimension_numbers.py]`, `[convolution.py]`, `[orthogonalization.py]`):

  - `ConvLayout` describes the channel axes and group packing of a 1D, 2D or 3D kernel. `equinox_convolution_spec` reads
    Conv and ConvTranspose metadata, including grouped and depthwise layers. It delegates bias and, by default,
    pointwise kernels. Both `equinox_convolution_spec` and `_make_equinox_matrix_spec` (`get_equinox_prism_spec`,
    `get_equinox_aurora_spec`) also recognize non-`type` instances exposing the zero-import structural attribute
    `_auxinax_layer_kind in ("linear", "conv", "conv_transpose")` (requiring a `.weight` attribute, treating
    `weight is None` as a partitioned/frozen leaf like `eqx.nn.Linear`, and validating non-`None` static metadata
    `kernel_size`/`groups` or `groups`/`in_channels` eagerly with `ValueError` before `skip_depthwise_conv`). For bare
    arrays, supply layouts explicitly.
  - Fourier Muon applies the polar iteration to each group's channel matrix at each spatial frequency and rescales the
    real kernel direction to `target_rms`. Fourier NorMuon uses a variance per output filter. Original PRISM includes
    the innovation in the frequency block. Kernels of up to 27 taps use cached DFT matrices and larger kernels use a
    real FFT on the stored spatial support.
    [Convolution modes and optimizer coverage](../../../docs/finetuning/research_profiles.md#convolution-kernels)
  - Flatten mode forms one `(outputs_per_group, inputs_per_group * taps)` matrix per group. `grouped_convolution` adapts
    a keyed matrix optimizer to this view with independent group state and keys. `partition_convolutions` combines these
    kernels, ordinary matrices and a caller-supplied fallback in one transform.
  - `MatrixDimensionNumbers(reduction_axis=0, output_axis=1)` (`[dimension_numbers.py:MatrixDimensionNumbers]`),
    `DimNumsTree`, `WeightDimNumOrFn`, `MaskOrFn`, `ReshapeFn`.
  - `MUON_NS_COEFFS`, `DION_NS_COEFFS`, `NS_COEFFS_PRESETS`, `MuonPreconditioning`, `NsCoeffTriple`, `NsCoeffs`,
    `MuonNsCoeffs`, `OrthogonalizeFn`, `polar_express_coeffs`, `resolve_ns_coeffs`, `quintic_newton_schulz`,
    `orthogonalize_via_newton_schulz` (`[orthogonalization.py]`).

- First-Order, Quantized & Subspace-Projected Optimizers (`[adafactor.py]`, `[adam.py]`, `[adam8.py]`, `[galore.py]`,
  `[apollo.py]`):

  - `adafactor` uses FP32 factored or dense second moments. With no learning rate override it uses
    `min(0.01, 1/sqrt(t))` starting at `t=1`. Its weight decay is a per-step fraction of the parameter.
  - `ScaleByAdamState`, `scale_by_adam`, `adamw` (`[adam.py]`). `adamw` accepts keyword-only `caution=False` (`C-AdamW`,
    wrapping `scale_by_adam` in `cautious_preconditioner` prior to decoupled decay while leaving `ScaleByAdamState`
    unchanged) and `partition_axis_names=None` (requires `caution=True`); `caution=True` rejects `use_magma=True`,
    `axis_name is not None`, and complex parameters/`mu_dtype` (`ValueError`).
  - `DYNAMIC_SIGNED_CODEBOOK_ID`, `DYNAMIC_UNSIGNED_CODEBOOK_ID`, `SYMMETRIC_INT8_CODEBOOK_ID`, `tree_state_nbytes`,
    `scale_by_adam8`, `adamw8` (`[adam8.py]`). `scale_by_adam8` and `adamw8` delegate to `scale_by_adam` / `adamw` with
    `mu_dtype=Blockwise8Codec(...)` (supporting `caution=True` and `partition_axis_names`).
  - `GaLoreLeafState`, `ScaleByGaLoreState`, `galore_adamw`, `projected_state_nbytes` (`[galore.py:__all__]`), plus
    module type aliases `Projection` and `StateOnRefresh` (`[galore.py:Projection]`, `[galore.py:StateOnRefresh]`).
  - `APOLLOLeafState`, `ScaleByAPOLLOState`, `apollo_adamw`, `apollo_state_nbytes` (`[apollo.py:__all__]`), plus module
    aliases/constants `Scaling`, `Orientation`, `REFERENCE_EPS`, and `SCALING_FACTOR_EPS` (`[apollo.py:Scaling]`,
    `[apollo.py:Orientation]`, `[apollo.py:REFERENCE_EPS]`, `[apollo.py:SCALING_FACTOR_EPS]`).
  - GaLore, APOLLO and SOAP share FP32 Adam moment arithmetic in `[_projected_adam.py]`.

- Matrix, Spectral & Preconditioned Optimizers (`[muon.py]`, `[normuon.py]`, `[trasmuon.py]`, `[pion.py]`, `[prism.py]`,
  `[aurora.py]`, `[rmnp.py]`, `[psgd.py]`):

  - `dion` tracks a residual and a right basis. `dion2` and `dion3` share selected-slice feedback. Their
    `selection_shards` setting gives each contiguous partition its own top-k quota. On a global mesh, each ranking sees
    a complete quota of scores. Dion3 also tracks a variance per row and updates it on selection (`[dion.py]`).
    `[_dion_polar.py]` implements the five-step Gram polynomial with a restart after two iterations, direct
    square-matrix iterations and FP32 accumulation. The triangular Pallas kernel runs on eligible local CUDA matrices.
    Global model-parallel contractions remain partitionable.
  - `MomentumAccumulator`, `MuonState`, `MuonDimensionNumbers`, `MuonNsCoeffs`, `scale_by_muon`, `scale_by_muon_shape`
    (`scale_by_shape`), `muon`, plus re-exported `orthogonalize_via_newton_schulz`, `polar_express_coeffs`, and
    `resolve_ns_coeffs` (`[muon.py:__all__]`). Muon, SODA Muon and Muon Hyperball configure momentum with `beta1` and
    the polynomial iteration count with `ns_iters`.
  - `NorMuonNormalizationAxis`, `NorMuonRescale`, `ScaleByNorMuonState`, `scale_by_normuon`, `scale_by_normuon_shape`,
    `normuon`, `contramuon`, `contranormuon` (`[normuon.py:__all__]`). `ScaleByNorMuonState.nu` is `None` when
    `beta2=None`. Track 3 uses uncorrected EMA lookahead, a 1e-7 polar norm offset, aspect scaling before the short-axis
    variance estimate and a variance floor before inverse-square-root scaling.
  - `ScaleByTrasMuonState`, `scale_by_trasmuon`, `trasmuon` (`[trasmuon.py:__all__]`).
  - `ScaleByPionState`, `scale_by_pion`, `pion` (`[pion.py]`).
  - `PrismDimensionNumbers`, `ScaleByPrismState`, `get_equinox_prism_spec`, `scale_by_prism`, `prism` (`[prism.py]`).
  - `AuroraDimensionNumbers`, `AuroraWeightDimNumOrFn`, `ScaleByAuroraState`, `get_equinox_aurora_spec`,
    `scale_by_aurora`, `scale_by_riemannian_aurora`, `aurora`, `riemannian_aurora` (`[aurora.py]`).
  - `ScaleByRmnpState`, `scale_by_rmnp`, `scale_by_rmnp_shape`, `rmnp` (`[rmnp.py:__all__]`).
  - `PreconditionerMode`, `GradClipMode`, `KronState`, `precond_update_prob_schedule`, `scale_by_kron`, `kron`
    (`[psgd.py]`).

- Wrappers & Perturbation Utilities (`[hyperball.py]`, `[soda.py]`, `[sam.py]`, `[magma.py]`):

  - `HyperballState`, `apply_hyperball` (`scale_by_hyperball`), `adamw_hyperball`, `muon_hyperball`, `rmnp_hyperball`,
    `kron_hyperball`, `prism_hyperball`, `aurora_hyperball`, `riemannian_aurora_hyperball`
    (`hyperball_riemannian_aurora`), `track3_hyperball` and `validate_hyperball_radii` (`[hyperball.py]`). Static
    auxiliary leaves own no radius. Each selected matrix or convolution group owns its FP32 initial radius. Wrappers
    pass the original gradient to cautious masking, whose counts reduce over that same matrix. Projected deltas stay
    FP32 until parameter application. A zero trial point keeps the previous weights.
  - `SodaState`, `soda`, `soda_adam`, `soda_prism`, `soda_kron`, `soda_muon`, `soda_rmnp` (`[soda.py:__all__]`).
  - `global_l2_norm`, `sam_perturbation`, `add_perturbation` (`[sam.py:__all__]`). ASAM uses an inclusion mask and an
    optional adaptive scaling mask. Absent gradient leaves preserve the corresponding parameters during perturbation.
  - `validate_magma_args`, `apply_magma_internal` (`[magma.py]`).

- `soap` and `shampoo` maintain FP32 per-mode statistics (`[soap.py]`, `[shampoo.py]`). SOAP refreshes its projected
  Adam basis by QR. Shampoo batches full and ragged blocks by shape and refreshes inverse roots with EIGH. Its scalable
  profile tests native shape eligibility before merging or allocating factors. Skipped tensors use grafting with one
  momentum buffer. Both share axis layout helpers in `_tensor_factors.py`. Shampoo floors inverse-root eigenvalues at
  the per-block FP32 resolution and respects the remaining diagonal prior after statistics decay.

- `cautious_preconditioner(inner, *, partition_axis_names=None, mask=None)` retains entries where the gradient and
  preconditioned direction have matching sign bits, then divides by the retained fraction across the parameter's shards.
  Optional `mask` supports prefix subtrees: static `False`/`None`/`MaskedNode` leaves pass `direction` through at trace
  time with zero collectives, static `True` masks the subtree, traced 0-D `jnp.bool_` selects via `jnp.where`, and a
  callable `mask(params)` requires `params` at `update`. Rejects complex trees at both `init` and `update` (both
  `updates` and `direction`). Chain weight decay and the negative learning-rate scale after the mask (`[cautious.py]`).

## Invariants

- Matrix routing, `.weight`-wrapper discovery, and standalone trainable-tree guards
  (`[dimension_numbers.py:_is_weight_wrapper]`, `[dimension_numbers.py:_unwrap_weight_path]`,
  `[dimension_numbers.py:_assign_layer_weight_spec]`, `[dimension_numbers.py:_map_default_matrix_leaf]`,
  `[dimension_numbers.py:_get_dimension_numbers]`, `[dimension_numbers.py:_make_matrix_labels]`,
  `[convolution.py:equinox_convolution_spec]`, `[hyperball.py:_default_rank2_hyperball_mask]`, `[dion.py:dion]`):
  Dimension-number wrappers select real rank-2 leaves by default. Duck-typed `.weight`-wrapper detection
  (`{GetAttrKey("weight"), GetAttrKey("quantizer")}` anywhere, or non-callable containers under a `.weight` slot)
  unwraps wrapped weights and excludes sibling quantizer leaves across `_get_dimension_numbers`,
  `equinox_convolution_spec`, `get_equinox_prism_spec`, `get_equinox_aurora_spec`, `_default_rank2_hyperball_mask`, and
  `dion`/`dion2`/`dion3` default routing—while preserving `None`/`optax.MaskedNode` (including scale-only `weight=None`
  wrappers) and traversing composite callable modules normally without importing `lignax`. Every standalone optimizer
  and wrapper `init` boundary calls `_require_trainable_tree` before state allocation to reject active non-inexact
  leaves (`TypeError`) and active `"quant.frozen"` leaves when `lignax` is loaded (`ValueError`). A bare
  `MatrixDimensionNumbers` or `ConvLayout` applies to a single array. For a PyTree, pass a matching spec tree or a
  resolver callable. The callable requires parameters at update time. An explicit matrix spec selects disjoint reduction
  and output axes and treats the remaining axes as independent batches. Direct matrix transforms require real operands.
  Complex parameters can use the Adam fallback in partitioned matrix wrappers. AdamW8, APOLLO, GaLore, Hyperball and
  SODA reject complex trees.

- Derived state placement (`[_tensor_factors.py:factor_sharding]`, `[_tensor_factors.py:auto_partition_matrix_update]`).
  Factors inherit the mesh axes of the parameter dimensions they index. The helpers read placement from concrete arrays
  or traced types during compiled initialization. Explicit-mesh updates can use automatic partitioning for intermediate
  contractions and restore the gradient and state layouts at the boundary.

- CUDA-graph-safe control flow (`[galore.py:_refresh_projected_leaves]`, `[apollo.py:_refresh_projections]`,
  `[pion.py:_alternate_sides]`, `[psgd.py:scale_by_kron]`, `[aurora.py:_solve_row_norm_multipliers]`): Update paths
  avoid top-level `jax.lax.cond`, using `jnp.where` for cheap elementwise selections, shared `_run_if` zero-or-one-trip
  `while_loop` gates for periodic refreshes (`galore`, `apollo`), alternating sides (`pion`), and probabilistic
  preconditioner updates (`scale_by_kron`), and keeping `lax.cond` inside unrolled-false `fori_loop` bodies (`aurora`).

- Working precision, `StateCodec` routing, and low-precision state (`[codecs.py:_resolve_moment_storage]`,
  `[codecs.py:_widen_scale_f32]`, `[_matrix_runtime.py]`, `[adam.py:scale_by_adam]`, `[adam8.py:scale_by_adam8]`,
  `[psgd.py:scale_by_kron]`, `[pion.py:scale_by_pion]`, `[galore.py:galore_adamw]`, `[apollo.py:apollo_adamw]`,
  `[orthogonalization.py:quintic_newton_schulz]`, `[aurora.py:_simple_quintic_polar]`): Reductions, norms, moment
  updates and bias correction for low-precision real parameters use `float32`. The quintic iteration uses `float32` for
  real matrices and `complex64` for Fourier channel matrices. Aurora's polar iteration defaults to BF16 arithmetic with
  an FP32 Frobenius norm and FP32 output. Adam stores both moments in FP32 by default for real parameters, and widens
  `mu_dtype: MomentStorage` to accept dtypes or `StateCodec` instances (`CompandedCodec`, `SplitCodec`,
  `Blockwise8Codec`, `PairedStateCodec`, or custom codecs) with fused decode -> shape-cached `@jax.jit` FP32 EMA
  (`_adam_codec_step_f32`) -> encode and zero PRNG splits for deterministic codecs. Complex Adam keeps a real
  squared-magnitude moment from initialization and rejects `StateCodec`. Matrix optimizers (`muon`, `normuon`,
  `contramuon`, `contranormuon`, `trasmuon`, `aurora`, `riemannian_aurora`, `prism`, `rmnp`), `kron` (forwarding
  `forbidden_axes=(0,)` for `scanned_layers` and rejecting complex leaves with a `StateCodec`), `hyperball`, and `soda`
  accept `StateCodec` on `mu_dtype` (while `soda` rejects `StateCodec` on `state_dtype`); heavy-ball accumulators reject
  `ema_only` codecs (`CompandedCodec`, `Blockwise8Codec`, `LignaxQSpecCodec`), and `use_magma=True` rejects `StateCodec`
  across all optimizers. `pion` accepts `SplitCodec` (deterministic or stochastic); `galore_adamw` and `apollo_adamw`
  accept deterministic `SplitCodec` (rejecting `ema_only` and stochastic codecs, using buffer-level `jnp.where` for
  `"reset"` and decode -> rotate -> encode for `"transport"`). `CompandedCodec` and `Blockwise8Codec` widen stored
  BF16/FP16 scales via `_widen_scale_f32` (`_widen_bf16_exact` for BF16, `optimization_barrier` for FP16) so XLA GPU
  cannot elide intermediate scale rounding before code assignment. Setting `mu_dtype` to BF16 enables stochastic moment
  storage via `_storage._store_float_leaf`; GaLore and APOLLO cast plain float moments deterministically. `adamw8` owns
  its rounding key in `ScaleByAdamState.key` when `stochastic_rounding=True`.

- Weight-decay, `params`, and terminal-wrapper ownership (`[adam.py:adamw]`, `[muon.py:scale_by_muon]`,
  `[muon.py:_build_unscaled_muon_branch]`, `[prism.py:_build_unscaled_prism_branch]`,
  `[aurora.py:_build_unscaled_aurora_branch]`, `[psgd.py:kron]`, `[pion.py:scale_by_pion]`, `[pion.py:pion]`,
  `[galore.py:galore_adamw]`, `[apollo.py:apollo_adamw]`, `[hyperball.py:apply_hyperball]`,
  `[hyperball.py:_partitioned_matrix_hyperball]`, `[soda.py:soda]`, `[sam.py:sam_perturbation]`): When `use_magma=True`,
  weight decay is fused inside `scale_by_*` prior to Magma masking (`adamw8` raises `ValueError` for `use_magma=True`
  when `quantize=True`, via `scale_by_adam`'s `StateCodec` guard); when `use_magma=False`, `scale_by_muon` rejects
  nonzero/scheduled `weight_decay` (`ValueError`) and outer wrappers chain `optax.add_decayed_weights` once, while
  `galore_adamw` and `apollo_adamw` fuse weight decay and `-learning_rate` per leaf (`params` required whenever weight
  decay is nonzero/scheduled). `scale_by_pion.update`, `apply_hyperball.update` (and all `*_hyperball` wrappers),
  `soda.update`, and `sam_perturbation(adaptive=True)` always require `params is not None`. `apply_hyperball` and
  `scale_by_pion` are terminal transforms returning scaled parameter deltas; `pion` omits weight decay on the Pion
  branch; `*_hyperball` wrappers disable inner branch weight decay so `apply_hyperball` owns sphere-projected decay;
  `soda_*` wrappers take `(learning_rate, total_steps, ...)` to build internal WSD schedules and force
  `weight_decay=0.0` and `use_magma=False`.

- Wrapper signatures (`[hyperball.py]`, `[soda.py]`, `[../schedules/schedulefree.py]`): a wrapper takes every argument
  of the optimizer it wraps except the ones its method replaces, and keeps the base defaults. The allowed exclusions and
  changed defaults are listed in `tests/compat/test_optimizer_signatures.py`; a new base argument must be forwarded or
  added to that list.

- Optional Equinox specs & PSGD tensor rank (`[aurora.py:get_equinox_aurora_spec]`, `[prism.py:get_equinox_prism_spec]`,
  `[psgd.py:_init_Q_exprs]`): The Aurora and PRISM spec helpers import Equinox on demand and raise `ImportError` with
  installation instructions if the package is missing. PSGD Kron requires tensor `ndim <= 13` (`ValueError`).

- SOAP, Shampoo, GaLore and APOLLO emit FP32 deltas for BF16 and FP16 gradients, including the dense fallback leaves.
  Callers can apply these to masters before rounding the visible weights. APOLLO batches equal-shaped Threefry draws
  with the original per-leaf, per-refresh folded keys and uses scalar draws for RBG.

## Side Effects

- Eager submodule imports, schedule closures & PyTree/cache registration (`[__init__.py:__all__]`,
  `[codecs.py:EncodedStateLeaf]`, `[apollo.py:APOLLOLeafState]`, `[galore.py:GaLoreLeafState]`,
  `[psgd.py:_DEFAULT_SCALE_BY_KRON_SCHEDULE]`, `[psgd.py:_DEFAULT_KRON_SCHEDULE]`,
  `[hyperball.py:_DEFAULT_KRON_HYPERBALL_SCHEDULE]`, `[soda.py:_DEFAULT_SODA_KRON_SCHEDULE]`): Importing `auxinax.optim`
  imports the submodules in `__all__`, creates default probability schedule closures and registers the three state types
  in JAX's PyTree registry. Blockwise8 dynamic codebooks and small-kernel DFT matrices are cached on demand
  (`[codecs.py:_dynamic_codebook_values]`, `[codecs.py:_dynamic_zero_code]`, `[convolution.py:_small_dft]`).

- Distributed SPMD collectives (`[_matrix_runtime.py:_tree_global_norm]`, `[magma.py:apply_magma_internal]`,
  `[psgd.py:scale_by_kron]`, `[hyperball.py:_norm]`, `[sam.py:global_l2_norm]`): Emits cross-device reductions
  (`dist_reduce` / `jax.lax.psum` / `jax.lax.pmean` / `jax.lax.pmax` / `jax.lax.pmin`) across `axis_name` or
  partition/replicated axes when configured. Magma reduces cosine statistics across shards of a block and shares replica
  zero's entire typed key for a single Bernoulli draw.

- Console logging (`[psgd.py:scale_by_kron]`, `[psgd.py:kron]`): Prints learning-rate guidance and
  preconditioner/momentum byte summaries to `stdout` on `jax.process_index() == 0` when `verbose=True`.

## Verification

- The top-level suites cover optimizer families, reference updates, complex policies, convolution layouts and compiled
  factor placement. Run them from the repository root with a 2-by-2 CPU mesh available.

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest tests/test_*.py
  ```
