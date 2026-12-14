# Replaying the upstream optimizer traces

Each JSON file names the repository and full commit used to produce its expected values. Run
`uv run pytest tests/test_research_profiles.py` to replay the saved inputs against Auxinax. To recapture a trace, check
out its named commit in a separate environment and use the gradients and initial weights in the file. The PyTorch
captures used version 2.10.0 on CPU with FP32 inputs. Scalable Shampoo used JAX 0.6.2 on CPU.

| Fixture              | Upstream call and capture                                                                                                                                                                                                                                                                                                                                |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SOAP and Shampoo     | Run the authors' `SOAP.step()` or Google's `distributed_shampoo(...).update` with LR 0.03 and refresh period two. For SOAP use decay 0.01. For Shampoo use EIGH, block size two, no shape merging, start step two and no decay. Record weights after each update.                                                                                        |
| GaLore and APOLLO    | Use the authors' `AdamW` with rank one, standard projection, LR 0.03, decay 0.01 and refresh gap two. Use scale two for GaLore and APOLLO channel scaling, and 128 for APOLLO-Mini tensor scaling. Record each basis as well as the updated parameters. APOLLO files store the projected rank on the first axis.                                         |
| LoRA-FA and LoRA-Pro | PEFT's `LoraFAOptimizer` uses scale two, LR 0.03 and decay 0.01. Its saved gradients are raw B gradients. For the authors' `lorapro_full_adjustment`, pass the saved A and B gradients, then subtract 0.03 times each adjusted factor gradient. Both start with zero B.                                                                                  |
| AdaLoRA              | Feed the stored gradients to `RankAllocator.update_and_mask` after applying an SGD step of 0.03 to each factor. Use the eight-step schedule and allocator settings in the replay test. Record the budget, whether masking ran and the singular values after masking.                                                                                     |
| Pion                 | For each gradient, increment the step and call `_lie_lie_generators` followed by `_apply_biside_update` with LR 0.03. The alternating trace selects `pion_update_side="alternate"` and enables second momentum.                                                                                                                                          |
| Schedule-Free Adam   | Use `AdamWScheduleFree(lr=0.03, weight_decay=0.01, foreach=False)`. Capture the training weights after each step, switch to eval to capture the averaged weights, then return to train.                                                                                                                                                                  |
| Cautious masking     | Pass each gradient and positive direction to HeavyBall's `_compilable_cautioning`. Preserve the sign of zero when serializing the inputs.                                                                                                                                                                                                                |
| Magma                | Wrap PyTorch AdamW (LR 0.03, decay 0.1, betas 0.9 and 0.999, epsilon 1e-8, foreach disabled) with the independent Magma wrapper. Set its per-parameter alignment to 0.5 before the first step. Use PyTorch seed 11, the stored FP32 gradients and default keep probability and temperature. Record each Bernoulli draw, score, both moments and weights. |

The replay tests document SVD sign alignment and tolerances for the upstream LoRA-Pro BF16 operand.
[Papers, implementation links and profile settings](../../docs/finetuning/research_profiles.md).

## Dion, Flora and DoRA

- The Dion fixture uses the saved weights, gradients and right basis with Microsoft's `dion_update` in QR mode, one
  power iteration, LR 0.03, feedback 0.95 and decay 0.01. Dion2 and Dion3 use `dion2_pre_orthogonalize`, `polar_express`
  and `dion2_post_orthogonalize` with fraction 0.5. Dion3 normalizes the selected rows with
  `_normuon_normalization_core` and beta 0.95. The `*_bf16_weights` fields record the original BF16 polar path. For an
  equation-level FP32 comparison, the other captures change the two explicit BF16 conversions (selected slices and polar
  input) to FP32. Every FP32 step checks weights and error feedback. The original BF16 deltas also serve as an
  independent direction check after subtracting decay.
- `dion_gram.json` captures the same Microsoft pre/post and NorMuon functions, using Dao-AILab's five FP16 polynomials
  with reset index two and `ns_epsilon=1e-8`. The inputs come from `dion.json`. Both orientations have four successive
  weights and variance vectors, including upstream BF16 transfer rounding. The fixture also records a direct FP32-input
  polar replay from PyTorch 2.10.0 on H100, without transport rounding, and coefficients for an independent FP64
  singular-value polynomial check.
- The Flora fixture uses the authors' `compressed_acc(steps=3, tau=2, min_dim_size_to_factor=2)` with its automatic side
  choice. Set the tall matrix's left projection key and the wide matrix's right projection key to the two subkeys of the
  saved seed, in that order. Run `accumulate_update` with zero-based microsteps, then `accumulate_build`. Use JAX's tree
  utilities in place of its removed top-level tree aliases. Replay the saved Gaussian draws alongside the gradients. JAX
  versions differ slightly in the FP32 normal transform for the same key. The checkpoint and window tests exercise
  sampling with the installed JAX version.
- The DoRA fixture uses the NVlabs `Linear` layer with rank two, alpha three, zero dropout, bias, and both `dora_simple`
  settings. Differentiate the inner product of predictions and the saved cotangent, apply PyTorch AdamW to A, B and
  magnitude at LR 0.03 and decay 0.01, then call `train(False)` to fold the weights. Replay with
  `uv run pytest tests/integrations/test_dora_reference.py`.

## Hyperball

`hyperball.json` replays five changing gradients through the pinned Track 3 AdamH, MuonH and NorMuonH scripts on CPU.
The fixture records the full source URL per profile, the initial FP32 matrix, gradients, learning rate and post-step
weights. An additional eager author step with two small singular values exercises the polar norm offset, aspect scaling
and variance floor. The fixture records the NorMuonH variance before clipping. Muon-family references use BF16
Newton–Schulz while Auxinax uses FP32.

## Split `bf16+int8` storage and FlashOptim companded moments

- `split_bf16_int8.json` records deterministic half-shifted ULP `bf16+int8` encode/decode vectors (covering zeros,
  subnormals, power-of-two boundaries, extreme normals, BF16-overflowing FP32 values, `±inf`, and `nan`) plus a 5-step
  24-bit decoupled AdamW trajectory matching `databricks/flashoptim@43548ceebbbdb869c4ea9db7b21bba1cf9ae7004`
  (`_compute_ecc_bits`, `_apply_error_correction`) and `HomebrewML/HeavyBall@44b4bb46483da14d81f2417c2bb39e0c9da42fb3`
  (`_ULPState`, `_log_ulp`, `_scale_by_exp2`), generated by an independent pure-NumPy/FP64 evaluator. Replay with
  `uv run pytest tests/test_split_storage.py`.
- `flashoptim_companded.json` records signed softsign `mu` (`int8`) and pre-absmax `sqrt(nu)` (`uint8`) group-32
  companding round-trips for both `float16` and `bfloat16` group scales plus a 5-step FlashAdamW trajectory (FP16 group
  scales with 24-bit split `bf16+int8` weights) matching
  `databricks/flashoptim@43548ceebbbdb869c4ea9db7b21bba1cf9ae7004`, generated independently in pure NumPy. Replay with
  `uv run pytest tests/test_codecs.py`.
