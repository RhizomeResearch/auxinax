# Research Profiles

Auxinax implements research optimizers, and "implements" needs a definition for each one. This page records, per method,
which reference the implementation follows, which update equations are replayed against that reference in the test
suite, and where Auxinax deliberately deviates. It is the evidence behind the `profile_fidelity`, `reference_validated`
and `known_deviations` fields of a compiled bundle's `method_config`, and behind the warnings in
`bundle.report.warnings`.

A replay checks update equations on fixed inputs over a few steps. It says nothing about convergence, throughput or
memory on your workload; the [stability policy](../reference/stability.md#research-profile-maturity) separates API
stability from this kind of scientific maturity.

To use a method, start from the guides:

| Topic                                | Guide                                                        |
| ------------------------------------ | ------------------------------------------------------------ |
| Selecting a method on a plan         | [Choosing and switching optimizers](../how-to/optimizers.md) |
| Constructors, arguments and defaults | [Optimizer guides](../concepts/optimizer-routing.md)         |
| LoRA+, LoRA-FA, LoRA-Pro, AdaLoRA    | [Adapter fine-tuning](../how-to/adapters.md)                 |
| Convolution layouts                  | [Convolution kernels](../how-to/convolutions.md)             |
| Memory estimates                     | [Memory and diagnostics](../how-to/memory.md)                |
| Papers and BibTeX                    | [References](references.md)                                  |

## Tensor and projected optimizers

| Method           | Defaults and controls                                                                                                                                                                                                                                                                                                            | Local reference evidence                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SOAP             | The first gradient initializes per-axis eigenbases and returns a zero delta. Adam uses `b1=b2=0.95`, `eps=1e-8` and LR 0.003. QR refreshes every 10 updates. Axes over `max_precond_dim` skip preconditioning. A retained axis of width d needs two d-by-d FP32 matrices. Set the limit before initialization.                   | Six rectangular updates span initialization and two QR refreshes. [Paper](https://arxiv.org/abs/2409.11321) and [authors' SOAP](https://github.com/nikhilvyas/SOAP/tree/a1e553530fde97d0e6b307d7c82ac6d38b072340).                                                                                                                                                                                                                            |
| Scalable Shampoo | The default uses blocks of 128, relative damping, SGD norm grafting, momentum and Nesterov. Change `precondition_frequency` to amortize inverse roots. `merge_dims=False` preserves the original modes. `ShampooConfig.beta2`, `momentum` and `matrix_epsilon` control the statistics decay, momentum and damping.               | Six steps of Google's EIGH implementation cover partial blocks, delayed application and root refreshes. Local EIGH runs in FP32. [Scalable Shampoo paper](https://arxiv.org/abs/2002.09018) and [Google implementation](https://github.com/google-research/precondition/tree/f0fb8a789643f54b8be7c12a7263024107abc1a1).                                                                                                                       |
| Original Shampoo | `ShampooConfig(profile="paper")` uses cumulative statistics, an absolute diagonal prior, unblocked factors, and no grafting or momentum. An explicit block size bounds the square allocations.                                                                                                                                   | An independent NumPy recurrence checks both inverse fourth roots and every parameter delta on a nonsquare matrix. [Gupta, Koren and Singer](https://proceedings.mlr.press/v80/gupta18a.html).                                                                                                                                                                                                                                                 |
| GaLore           | Supply a rank or per-group rank mapping. `projection="std"` selects the authors' side. `"auto"` minimizes projected-state size. The default reuses moment coordinates across refreshes. `"reset"` and `"transport"` implement different experiments.                                                                             | Five steps compare against upstream GaLore AdamW, including decay and two SVD refreshes. Singular vectors have arbitrary signs. The fixture aligns coordinates across libraries. `canonicalize_basis=True` selects deterministic signs for well-separated singular values. [Paper](https://proceedings.mlr.press/v235/zhao24s.html) and [authors' code](https://github.com/jiaweizzhao/GaLore/tree/2cc66f88cce189e505affbb91042a8e77f5bf4e9). |
| APOLLO           | Gaussian projections refresh every 200 updates. Set `projection_refresh_interval=None` to hold the initial draw. Channel scaling is the default. `mini=True` selects rank one, tensor scaling and a default scale of 128.                                                                                                        | Five FP32 updates per profile cover channel scaling on a wide matrix and Mini tensor scaling on a tall matrix, including the norm-growth limiter and decay. The tests share the upstream projection matrices because JAX and PyTorch use different PRNGs. [Paper](https://arxiv.org/abs/2412.05270) and [authors' code](https://github.com/zhuhanqing/APOLLO/tree/830f7646472497c742ffd5863e18e5156a46a5cc).                                  |
| Pion and RMNP    | Pion defaults to bilateral Lie-algebra first momentum, a second-order exponential and target RMS 0.2. Set `b2` to allocate second moments or `alternating=True` for one side per step. RMNP normalizes native matrix rows with heavy-ball Nesterov momentum and scales by the square root of the larger of one and rows/columns. | Pion has four-step author traces in both modes. Model-specific QKV splitting and transported ambient momentum are outside this Pion profile. RMNP has native-layout and shape-scaling checks. [Pion](https://github.com/Sphere-AI-Lab/pion/tree/bb596aa2d855384a254baf60fe9f6756bd777636) and [RMNP](https://github.com/Dominator-Index/RMNP/tree/a662ebcfc5a76c23f6ddee7a0d9d4b883c847478).                                                  |

Scalable Shampoo uses its graft direction on scalars and on tensors with any native dimension above 4,096. A typical
32,000 by 4,096 embedding table therefore keeps one momentum buffer with the default SGD graft. It allocates no Gram
matrices, inverse roots or separate warmup momentum. Set `max_precond_dim` and `min_precond_ndim` to change eligibility.
On eligible tensors, `merge_max_dim` limits the product of adjacent dimensions that may merge before blocking. Merging a
64 by 64 matrix into a vector of length 4,096 can increase factor storage considerably. Compare `merge_dims=False` with
the scalable default using the state estimator for your own shapes.
[Google Shampoo implementation](https://github.com/google-research/precondition/blob/f0fb8a789643f54b8be7c12a7263024107abc1a1/precondition/distributed_shampoo.py).

Both Shampoo profiles floor inverse-root eigenvalues at the FP32 resolution of each block. This matters for
rank-deficient gradients, where roundoff in a nominally zero eigenvalue can amplify an update by orders of magnitude.
Below that resolution, a smaller `matrix_epsilon` cannot recover the missing precision. SOAP and Shampoo also have
analytic BF16 checks for large gradients whose raw Gram or its sum with its transpose would overflow. EIGH reads one
triangle of each symmetric matrix. The stored statistics must still fit in FP32.

### Track 3 hidden-matrix optimizers

`ax.track3_hyperball` exposes the AdamH, MuonH and NorMuonH hidden-matrix updates with a separately configurable
auxiliary optimizer. Five-step reference fixtures exercise the archived PyTorch training code in both matrix storage
orders. A separate small-gradient replay covers the NorMuonH variance floor.
[Settings, layout routing and precision differences](../how-to/wrappers.md#transformer-routing-and-track-3-recipes)

### Convolution kernels

Choose the geometry per parameter. Auxinax's default matrix routing selects real rank-two weights. The opt-in Equinox
helper identifies actual Conv and ConvTranspose weights in 1D, 2D and 3D, including grouped and depthwise layers. It
delegates biases and pointwise convolutions to the fallback and preserves ordinary matrix routing. Set
`pointwise="flatten"` to include pointwise weights. A bare parameter tree with no module metadata needs explicit
convolution layouts.

| Optimizer                                                                    | Spatial kernel treatment                                                                   |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Muon, including its Hyperball and SODA wrappers                              | Critical-grid Fourier Muon-C, groupwise flatten or delegate                                |
| NorMuon                                                                      | Fourier shaping and FP32 variance per output filter, groupwise flatten or delegate         |
| Original PRISM                                                               | Fourier shaping of the augmented momentum/innovation blocks, groupwise flatten or delegate |
| Bidirectional PRISM, Pion, Aurora, RMNP, ContraMuon, ContraNorMuon, TrasMuon | Groupwise flatten or delegate through their weight-dimension argument                      |
| Dion, Dion2, Dion3, GaLore, APOLLO                                           | Groupwise flatten with independent matrix state and group keys, or delegate                |
| Adafactor, PSGD/Kron, Shampoo, SOAP                                          | Use each optimizer's existing tensor rules directly                                        |

Muon-C uses the stored spatial support as its Fourier grid. At each frequency it applies the configured matrix
polynomial to each group's channel map, then restores the real kernel. The standard settings use FP32 EMA momentum,
Nesterov lookahead, five complex64 quintic iterations and whole-kernel update RMS 0.2 before decoupled weight decay. The
real FFT stores only the independent half of the final frequency axis. Kernels with up to 27 taps use cached real
matrices for the forward and inverse DFT. Larger kernels use `rfftn` and `irfftn`. Persistent momentum stays in weight
coordinates. The critical grid is independent of the activation size. Stride, dilation, transposed convolution, boundary
padding and output padding affect the gradient through the actual forward operation. The circular-operator polar
identity applies to the kernel grid. For an exact norm incorporating strided subsampling, the paper leaves the
characterization open. [Muon-C, Algorithm 1 and §5.4](https://arxiv.org/html/2609.09676)

Fourier NorMuon and Fourier PRISM are Auxinax research extensions. NorMuon averages the squared inverse-transformed
direction across the group's input channels and taps, applies its output-filter preconditioner and restores the
requested kernel RMS. Original PRISM appends the scaled innovation to the rows of each frequency block before the polar
step, then keeps its momentum rows. Use flatten mode for bidirectional PRISM, Contra variants, or alternative NorMuon
normalization policies.

Layouts, the Equinox helper, `convolution_spec` on a plan and `partition_convolutions` for other matrix optimizers are
described in the [convolution guide](../how-to/convolutions.md). In flatten mode GaLore's projection-size threshold
applies to each group matrix, and factorized optimizers such as Pion allocate state for their native matrix dimensions,
so wide flattened kernels can carry substantial factor storage. The benchmark reports persistent state, XLA temporaries
and measured device peaks separately; see the
[convolution experiments](../../benchmarks/training/README.md#cifar-10-convolution-comparisons).

### Adafactor and the Dion family

`auxinax.adafactor(learning_rate)` factors the two largest axes when both have at least 128 entries. For an eligible
matrix with shape `(m, n)`, its second moment takes `m + n` FP32 values. Smaller leaves use dense statistics. `momentum`
adds a dense first moment. Both entry points default to the paper's relative step size `min(0.01, 1/sqrt(t))` starting
at `t=1`, update RMS clipping at 1, parameter RMS scaling with a floor of 0.001 and zero decay. Supply an explicit LR to
the direct constructor or a `ScheduleConfig` to the plan to change the schedule. Set `factored=False` for dense
statistics. When enabled, `weight_decay` is the fraction of the parameter subtracted each update, independent of LR.
Four-step FP32 tests cover Optax's factored and dense paths, a changing LR, momentum and decay. For sparse and large
gradients, a separate FP64 calculation reconstructs the second moment and checks the clipped step. Auxinax evaluates the
row scale as `sqrt(mean(row)) / sqrt(row)`. Dividing the two moments before taking the root can flush a row's ratio to
zero. See the [Adafactor paper](https://proceedings.mlr.press/v80/shazeer18a.html),
[Optax Adafactor](https://github.com/google-deepmind/optax/blob/v0.2.8/optax/_src/alias.py) and its
[factored RMS update](https://github.com/google-deepmind/optax/blob/v0.2.8/optax/_src/factorized.py#L168-L204).

| Method           | Matrix update and state                                                                                                     | Controls                                                                                                                                                                                       |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dion             | Power iteration on a dense error-feedback buffer plus a skinny right basis. Householder QR orthogonalizes the left factor.  | `rank_fraction` defaults to 0.25. `rank_multiple_of` rounds the rank up and `power_iters` sets the number of passes. The Microsoft reference class also supports full rank and defaults to it. |
| Dion2            | Orthogonalize the largest L1 slices of accumulated momentum. Damp those slices and retain the other slices for later steps. | `fraction` defaults to 0.25. `ef_decay` controls feedback and `selection_axis` accepts `"shorter"`, `"rows"` and `"columns"`.                                                                  |
| Dion3 (NorDion2) | Select output rows and use NorMuon normalization on those rows. This adds one FP32 variance value per row.                  | `mu` damps selected momentum. `muon_beta2` controls variance. `fraction` has the same meaning as in Dion2.                                                                                     |

Use `axt.DionConfig`, `axt.Dion2Config`, `axt.Dion3Config` or `axt.AdafactorConfig` with `compile_optimizer`. Dion2 and
Dion3 treat leading dimensions as independent matrices. Dion3 defaults to five FP32 Polar Express iterations in the
restarted Gram formulation, with a triangular CUDA kernel for eligible local products. `polar_dtype="float16"` uses the
authors' polynomial storage precision. `use_symmetric_kernels=False` measures dense products and
`use_gram_newton_schulz=False` selects the standard Dion2 polynomial.
[Dion3 controls and mesh dispatch](../reference/low-rank.md#dion3-orthogonalization). Vectors and scalars use AdamW.
Original Dion also sends tensors with more than two axes to AdamW. The default spectral LR adjustment multiplies a
matrix's direction by `sqrt(rows / columns)`. Direct constructors accept an Optax schedule.
[Dion paper](https://arxiv.org/abs/2504.05295), [Dion3 paper](https://arxiv.org/abs/2608.11612) and
[Microsoft implementation](https://github.com/microsoft/dion/tree/7692479288f928a3d61d1cc58137b4dbe4f71000).

For globally sharded parameters, initialize on their mesh and pass global gradients to the ordinary jitted update. Dion2
and Dion3 use exact global top-k by default. To reproduce the reference's local row-selection quotas on a four-way row
partition, use `Dion2Config(selection_axis="rows", selection_shards=4)` or `Dion3Config(selection_shards=4)`. Changing
that partition count can change which rows receive updates. For a mapped data-parallel step with local gradients and
replicated weights, the direct `dion` constructor takes `replica_axis_name`. It averages skinny factors when their
combined payload is smaller than the full gradient. Supply unreduced gradients when using this option. Dion2 and Dion3
average the gradient over a supplied replica axis before selection. Fixed-input tall and wide traces cover all three
methods. The authors' BF16 polar arithmetic has a separate direction comparison alongside the same equations run in
FP32. [Trace settings](../../tests/reference/README.md) and [two-GPU measurements](../../benchmarks/training/README.md).

### Flora accumulation

`AccumulationConfig(steps=4, flora_rank=8)` accumulates a one-sided Gaussian sketch of each eligible matrix and
regenerates its projection at the update boundary. Rank eight stores `8 * max(rows, columns)` FP32 elements per eligible
matrix. The default minimum dimension is 128. Vectors, complex leaves, matrices too small to save space and matrices
with aspect ratio above 16 keep dense buffers. `flora_min_dim` and `flora_seed` control eligibility and the projection
sequence. The saved window key reproduces the projection on resume. A successful or discarded window starts a fresh
projection.

Use the compiled bundle for equal-weight microbatches. For unequal token, pixel or example counts, compile the inner
optimizer with one step and pass the Flora config to `make_accumulating_loss_bundle_update_step`. It sums gradient
numerators and divides by the window's actual normalizer. Reconstruction is approximate. Test the rank against both task
loss and the compiled step's peak memory. [Flora paper](https://arxiv.org/abs/2402.03293) and
[authors' Optax accumulator](https://github.com/BorealisAI/flora-opt/blob/f329bbc1b6dd08f0d677d369f77ef8cfcae4fcef/flora_opt/optimizers/optax/__init__.py).

### Cautious updates

`SOAPConfig(caution=True)` masks the preconditioned direction in parameter coordinates before applying decay. The mask
compares sign bits, including signed zero. Surviving coordinates are scaled by the tensor size divided by the number
retained, with a zero update when all coordinates disagree. This optional rule follows HeavyBall's implementation. Its
CPU outputs are replayed in FP32, BF16 and FP16. [Cautious Optimizers](https://arxiv.org/abs/2411.16085) and
[HeavyBall implementation](https://github.com/HomebrewML/HeavyBall/blob/44b4bb46483da14d81f2417c2bb39e0c9da42fb3/heavyball/utils.py).

The same rule composes with positive Optax directions through `ax.cautious_preconditioner`
([Adam family](../reference/adam.md)). Keep weight decay and the negative learning-rate scale outside the wrapped
preconditioner.

## Adapter optimization and averaging

| Method             | Selection and state                                                                                                                                                                                                                                                                                | Local reference evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| LoRA+              | Pass `lora_plus=axt.LoRAPlusConfig(ratio_B_over_A=16, anchor="A")`. Choose `"B"` or `"geometric_mean"` to hold a different rate fixed. The multipliers compose with plan group rates. Explicit A/B decay applies to groups eligible for decay.                                                     | Tests check all three anchors and explicit recipe overrides. [LoRA+ paper](https://arxiv.org/abs/2402.12354).                                                                                                                                                                                                                                                                                                                                                                |
| LoRA-FA            | Freeze A and optimize B. Raw gradients receive the cached inverse-Gram correction and forward-scale adjustment once. For a producer that already corrects B gradients, select `gradient_input="corrected"`.                                                                                        | Four updates against Hugging Face PEFT cover raw and corrected inputs, non-unit scale and weight decay. [Paper](https://arxiv.org/abs/2308.03303) and [PEFT optimizer](https://github.com/huggingface/peft/blob/173dca9bd48a9252f56030a3e0e8763608b93b86/src/peft/optimizers/lorafa.py).                                                                                                                                                                                     |
| LoRA-Pro           | Train both A and B. The full adjustment solves a rank-space Sylvester equation and keeps **two dense FP32 moments per adapted weight**, shaped output by input. Include that cost in the memory budget.                                                                                            | Four steps exercise the zero-B initialization and later coupled updates. The reference uses BF16 for a squared-gradient operand after the first step. Auxinax keeps it FP32. The fixture records this precision difference. [Paper](https://arxiv.org/abs/2407.18242) and [authors' implementation](https://github.com/mrflogs/LoRA-Pro/tree/fe2602725b21f6b1c689462d73553f3e50b3d565).                                                                                      |
| AdaLoRA            | Initialize the controller with named `AdaLoRATriplet(P, singular, Q)` values. Pass the post-update factors and the gradients used for that update. Apply `rank_pattern` to the singular values when `mask_due` is true. Ties at the cutoff can leave fewer active ranks than the requested budget. | An eight-step author trace covers unequal ranks, cubic decay, masking and final allocation. An independent test checks the per-weight EMAs and skipped updates. The compact precomputed-score API remains available for custom policies. [Paper](https://arxiv.org/abs/2303.10512), [authors' allocator](https://github.com/QingruZhang/AdaLoRA/tree/d10f5ebee16c478fa2f41a44a237b38e8c9b0338) and [Meristax training example](../../examples/training/meristax_adalora.py). |
| Schedule-Free Adam | `ScheduleFreeConfig()` selects the constant-LR AdamW profile with learning rate 0.0025, outer momentum 0.9 and no inner first momentum. Use `bundle.eval_params(params, state)` for evaluation. Weighting, LR schedule and Schedule-Free+ are configurable.                                        | Six training and evaluation iterates match the authors' optimizer with nonzero decay. Schedule-Free+ has separate implementation tests. [Paper](https://arxiv.org/abs/2405.15682) and [authors' code](https://github.com/facebookresearch/schedule_free/tree/70785b53e778d0e872c0bbb75ff4ee54ee10c291).                                                                                                                                                                      |

Factor-level AdaLoRA uses successful updates as its clock. Importance stops changing at `total_steps - t_final`. The
allocator applies its mask on the configured interval and on every successful update after that boundary. The terminal
budget and the number of active ranks can therefore differ. For example, with five updates, interval ten and
`t_final=0`, training ends before any mask is due. Set a positive final window or align the last update with the
interval to apply the terminal allocation within training.

Structural plans identify factors with `axt.AdapterPair(a=..., b=..., scale=...)`. The logical IDs must resolve
uniquely. A has shape (rank, input), B has shape (output, rank), and scale is the multiplier in the forward pass.
LoRA-Pro supports a weights-only warm start. When B already contains trained weights, the first update uses the coupled
adjustment for both factors. A zero B uses the initialization formula. Meristax can supply these bindings, including its
custom-gradient mode. `auxinax.integrations.meristax.adapter_method_from_plan(plan, "lora_fa")` builds the method config
from a Meristax plan ([adapter fine-tuning](../how-to/adapters.md)).

### ScheduleFree+ with learned quantizers

The
[reference implementation](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamc_schedulefree_plus_paper.py)
multiplies the Polyak step by 1. `compile_optimizer` keeps the shared default base rate of 0.0025 when enabling
`schedule_free_plus`. To select the reference multiplier, set it explicitly and choose the learning rates for every
plain AdamW group. These groups use their rates directly. For a plan whose only AdamW groups are learned scales and zero
points, this example uses 0.0025 before any per-group multipliers from the plan.

```python
import auxinax.training as axt


def schedule_free_plus(plan):
    return axt.compile_optimizer(
        plan,
        method=axt.ScheduleFreeConfig(schedule_free_plus=True),
        optimizer=axt.OptimizerConfig(
            name="schedule_free_adam",
            base_lr=1.0,
            b2=0.95,
            eps=1e-8,
            weight_decay=0.0,
        ),
        group_rules=(
            axt.GroupRule(
                terms_any=("quant.scale", "quant.zero_point"),
                lr_multiplier=0.0025,
            ),
        ),
    )
```

Inspect `bundle.report.groups`. The Polyak step needs the scalar objective that produced the gradients. Supply
`bundle.update(grads, state, params, loss=loss)` directly. With accumulation, give the boundary call the objective over
the same examples and with the same weighting as the accumulated gradient. The general step builders don't forward that
objective. If you also anneal `sf_b1`, keep the same freeze horizon for all Schedule-Free groups until annealing
finishes. Their evaluation weights depend on a shared interpolation coefficient. Plain AdamW groups can freeze
independently. [Algorithm and numerical conventions](../how-to/schedules.md#schedulefree)

## Other optimizer families

Muon, Aurora and PRISM route matrices and AdamW fallbacks by layout. Kron applies its preconditioner to every leaf in
the selected group. Their typed method configs and `*_from_plan` builders share one compiler. Five successive Muon
matrix updates match Optax 0.2.8 in FP32 on both tall and wide weights with decay. The matrix branch uses Optax's
dimension convention and bias-corrected lookahead. Aurora follows the CANS-12 release with FP32 products. The
tall-matrix path balances rows. The square and wide paths take a single polar pass. Independent SVD checks cover all
three layouts.

[PRISM](https://arxiv.org/abs/2602.03096) uses the raw innovation with a separate optional lookahead. An independent SVD
checks the original polar block and two symmetric eigendecompositions check the bidirectional solver with unequal
damping. Both tests include a case with a representable mean whose unscaled sum would overflow. With zero innovation,
the [bidirectional tests](../../tests/test_prism.py) compare tall and wide FP32 and BF16 inputs against the SVD polar
factor in eager and JIT execution.

[Kron whitening](../reference/preconditioned.md#psgd-kron) matches a five-step PyTorch replay for all three supported
modes, including the final factors, momentum and Lipschitz estimates. The report's
`reference_validation="cpu_fp32_kronwhiten_shared_draws"` describes that kernel check. The grouped optimizer remains
experimental (`reference_validated=False`). Task-level training quality requires a separate evaluation.
[Optax Muon](https://github.com/google-deepmind/optax/blob/v0.2.8/optax/contrib/_muon.py),
[Muon](https://github.com/KellerJordan/Muon/tree/f98f1cacc0263b04290753e32be8d498c1efc806),
[Aurora](https://github.com/tilde-research/aurora-release/tree/7496187484bc41ef89d4e78dbda859e616bf876a),
[bidirectional PRISM](https://leloykun.github.io/ponder/shampoo-prism/) and
[PSGD](https://github.com/lixilinx/psgd_torch/tree/5060d946587d3f79893ec8db74ccca685874c91b).

[TrasMuon](references.md#trasmuon) uses the authors' momentum-based reference configuration with the five ordered
Newton–Schulz polynomials, epsilon outside the row square root, RMS target 0.2 and a first-step gate. Its
squared-learning-rate average uses previous applied multipliers and excludes warmup. The
[eight-step replay](../../tests/reference/README.md#trasmuon) checks column multipliers, reference energy and updated
weights as the learning rate changes. Auxinax performs Newton–Schulz in FP32. Replay against the PyTorch BF16 path
allows a relative final weight error of 0.012, with a separate tight comparison at matched FP32 precision. The nonmatrix
fallback uses the library's configurable AdamW defaults.

NorMuon and ContraMuon have separate normalization policies. Hyperball, SODA, SAM/ASAM, EMA/SWA, 8-bit AdamW and the
learning-rate schedules retain their family-specific tests. Combining these methods changes the experiment. Consult the
algorithm's tests and the effective group and evaluation policies for the combination being trained.
[Optimizer guides](../concepts/optimizer-routing.md),
[NorMuon reference](https://github.com/zichongli5/NorMuon/tree/c6989a8354730695d9f5a9faa6c55eeb24865209) and
[NorMuon tests](../../tests/test_normuon.py).

### SAM and ASAM

For ASAM, the inclusion mask determines which leaves contribute to the perturbation. The independent `adaptive_mask`
selects which included leaves use `abs(param) + eta` in the ascent norm and direction. An included leaf with a false
adaptive mask uses a scale of one. To reproduce the authors' mixed weight/bias rule, include both with
`ASAMConfig(perturb_bias=True)` and pass a PyTree that is true for weights and false for biases to the SAM step builder.
Include normalization parameters explicitly when appropriate for the model. Omitting `adaptive_mask` scales all included
leaves. [ASAM paper](https://proceedings.mlr.press/v139/kwon21b.html) and
[reference ascent step, archived source](https://github.com/shi27feng/ASAM/blob/f156a680171db16d551c0d85cba2514fa3bff6a2/asam.py).

### DoRA with Meristax

The zero-dropout DoRA replay uses a real Meristax PEFT plan, nonzero A and B factors, and a trainable magnitude. It
compares predictions, gradients of all three trainables, a decayed AdamW step and folded weights against NVLabs.
`norm_gradient="full"` differentiates the row norm. `"detached"` reproduces the authors' `dora_simple` switch. Both
dense and factored norms are exercised with FP32 and BF16 weights. The oracle uses FP32. For nonzero training dropout,
NVLabs also masks the base-weight correction term, while this Meristax implementation applies dropout to the low-rank
projection. The replay uses the common zero-dropout definition. [DoRA paper](https://arxiv.org/abs/2402.09353) and
[NVlabs reference layer](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/peft/src/peft/tuners/dora.py).

### Magma

For each tensor, Magma computes the cosine between the raw gradient and the **current** first moment. It divides by
`magma_tau`, applies a sigmoid and updates the score using an EMA with decay 0.9. One independent Bernoulli draw with
keep probability `magma_p` selects either zero or the full proposed update times this score. The base optimizer
accumulates moments on every step. Auxinax initializes each score at 0.5. Algorithm 1 leaves the initial score
unspecified. [Joo et al., Algorithm 1 and Appendix C](https://arxiv.org/html/2602.15322v1).

The ten-step AdamW fixture records weights, both moments, scores and mask draws from an independent PyTorch
implementation. It sets that implementation's starting score to 0.5 (its default is 1.0) and replays its draws so the
comparison is independent of the two frameworks' random generators. Separate tests check JAX's mask on a sharded tensor
and alignment at small FP16 and FP32 magnitudes and large BF16 magnitudes.
[PyTorch implementation](https://github.com/andrijdavid/magma-optimizer/blob/222980f7df4bd2e2d024e6274022a5159ba8f909/magma/magma.py)
and [fixture settings](../../tests/reference/README.md).

For a 512 by 768 BF16 parameter and gradient with FP32 AdamW moments, JAX 0.10.2 on CPU reported 1,578,304 temporary
bytes for a compiled Magma update with optimizer-state donation. The previous Magma kernel used 3,146,496 bytes, and
plain AdamW used 1,573,444. Magma added four persistent bytes for this tensor's FP32 score. In the FP32 parameter and
gradient case, temporary bytes changed from 1,574,464 to 1,578,304. These figures exclude model activations and
allocator overhead.

## Precision, sharding and reproduction

- Use `bf16_mixed_precision()` or `fp16_mixed_precision()` with the stateful update helper. The latter uses dynamic loss
  scaling. FP32 masters retain sub-ULP updates to low-precision weights. SOAP, Shampoo and the paired adapter methods
  require FP32 moment storage. [Precision guide](../how-to/precision.md).
- Initialize from placed global arrays. With `jax.jit`, global array operations perform the required communication.
  Explicit collective axis names belong to mapped local-shard programs. SOAP factors can partition along a source axis.
  Shampoo batches equal-sized blocks and partitions the batch when it divides the available mesh. A partitioned GaLore
  matrix may require an all-gather for SVD. Set `allow_gathered_svd=False` to reject that configuration.
- Repeating the gradient that constructed SOAP's initial basis can produce nearly zero projected coordinates. FP32
  reduction order can then change a normalized update with the authors' `eps=1e-8`. A four-device regression compares a
  repeated batch at `eps=1e-4`, and the default on distinct batches. Shared or nearly equal eigenvalues also allow
  different bases across linear algebra backends.
- Replay the small upstream CPU fixtures with `uv run pytest tests/test_research_profiles.py`. Fixtures contain the
  original inputs, outputs and source revision. The torch traces used PyTorch 2.10 on CPU. The Google trace used JAX
  0.6.2 with EIGH, block size two, shape merging disabled, a two-step start and a two-step refresh. The tests specify
  the remaining settings, including LR and decay. The tests require only the normal Auxinax test dependencies.
- For sharding, run
  `XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest tests/test_multidevice_cpu.py tests/training/test_array_storage.py`.
  The CPU mesh checks parameter and state placement, FP32 masters, finite updates and restore. Accelerator throughput,
  peak memory and task convergence require measurements on the target workload.
  [Benchmark commands](../../benchmarks/training/README.md).

### Comparing memory before training

`estimate_optimizer_state_memory(plan, bundle, include_master_params=True)` reports logical bytes before allocating
optimizer state. For SOAP, Shampoo, the projected Adam methods and the paired adapters, it traces the actual state
initializer, including optional buffers. After initialization, `optimizer_state_memory_summary` also reports
`bytes_by_addressable_device`, which counts each replica on its device. Both measures exclude model activations.

For one rank-eight adapter on a 512 by 768 matrix, the CPU benchmark measured **49,422 bytes** for LoRA-FA, **122,910
bytes** for LoRA with AdamW and **3,186,702 bytes** for LoRA-Pro. These counts include optimizer state, the
finite-gradient guard and FP32 masters for the trainable BF16 factors. The frozen base model, batch and activations are
outside those totals. LoRA-Pro alone stores 3,145,728 bytes in its two dense moments.
[Reproduce the measurement](../../benchmarks/training/memory.py).

For the same dimensions, XLA on CPU with JAX 0.10.2 reported 4,720,472 temporary bytes for the donated LoRA-Pro
optimizer update with FP32 gradients and master weights. Combining the two low-rank contributions into a single matrix
multiplication and reusing the rank-space eigendecompositions reduced that estimate by 25% from 6,293,592 bytes. The
benchmark emits this figure in `compiled_optimizer_update_bytes.temporary`. Runtime peak memory also depends on the
backend, model, batch and allocator. [Benchmark guide](../../benchmarks/training/README.md).
