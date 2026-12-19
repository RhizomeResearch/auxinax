# References

If you use Auxinax in your research, please cite the papers for the algorithms you use. This page lists the paper or
upstream implementation behind each method, grouped as in the optimizer guides, with BibTeX where one is available.
[Research profiles](profiles.md) records which upstream revision each implementation was checked against and where it
deviates.

## Adam family

Guide: [Adam family](../reference/adam.md).

### AdamW and NAdam

Adam with decoupled weight decay, and its Nesterov variant (`nesterov=True`). Both are cited by the `ax.adamw`
docstring.

- Loshchilov et al., [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), 2019.
- Dozat, [Incorporating Nesterov Momentum into Adam](https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ), 2016.

### Adafactor

Factored second moments with a relative step size.

- [Adafactor paper](https://proceedings.mlr.press/v80/shazeer18a.html).
- Reference implementation: [Optax Adafactor](https://github.com/google-deepmind/optax/blob/v0.2.8/optax/_src/alias.py).

### Magma

Momentum-aligned masking of whole-tensor updates.

- Paper: [Algorithm 1 and ablations](https://arxiv.org/html/2602.15322v1).
- Independent
  [PyTorch implementation](https://github.com/andrijdavid/magma-optimizer/blob/222980f7df4bd2e2d024e6274022a5159ba8f909/magma/magma.py)
  used for the reference trace.

```bibtex
@misc{joo2026surprising,
  Author = {Taejong Joo and Wenhan Xia and Cheolmin Kim and Ming Zhang and Eugene Ie},
  Title = {On Surprising Effectiveness of Masking Updates in Adaptive Optimizers},
  Year = {2026},
  Eprint = {arXiv:2602.15322},
}
```

### Cautious updates

Sign-agreement masking of a preconditioned direction (`ax.cautious_preconditioner`, `ax.soap(caution=True)`).

- [Cautious Optimizers](https://arxiv.org/abs/2411.16085).
- Reference implementation:
  [HeavyBall](https://github.com/HomebrewML/HeavyBall/blob/44b4bb46483da14d81f2417c2bb39e0c9da42fb3/heavyball/utils.py).

## Muon family

Guide: [Muon family](../reference/muon.md).

### Muon

Orthogonalized momentum for weight matrices.

- Reference implementations: [Optax Muon](https://github.com/google-deepmind/optax/blob/v0.2.8/optax/contrib/_muon.py)
  and [Muon](https://github.com/KellerJordan/Muon/tree/f98f1cacc0263b04290753e32be8d498c1efc806).

### Muon-C

Muon for convolution kernels, applied per spatial frequency ([convolutions](../how-to/convolutions.md)).

- [Muon-C, Algorithm 1 and §5.4](https://arxiv.org/html/2609.09676).

### NorMuon

Muon with a per-row second-moment normalization.

- [NorMuon reference implementation](https://github.com/zichongli5/NorMuon/tree/c6989a8354730695d9f5a9faa6c55eeb24865209).

### ContraMuon

Muon minus a multiple of the momentum divided by its largest singular value.

- [Contra-Muon and Soft-Muon](https://github.com/nilin/contra-muon/tree/355e20caaed6678e549c089a1263e36b668c3adc)
  (Nilin, 2026).
- Reference implementation: the `muon_update` of the
  [modded-nanogpt record script](https://github.com/KellerJordan/modded-nanogpt/pull/275), merged as
  `9d2e315e4c5cbcaace45fd86ba803f32c1440bbc`.

### TrasMuon

Muon with global RMS calibration and trust-region damping.

- [Cheng et al., 2026](https://arxiv.org/abs/2602.13498), Algorithm 1 and equations 9–16.
- [The authors' optimizer](https://github.com/zangjiucheng/TrasMuon/blob/c5cd9f7143555387788db8c039fa72e95f961aca/trasmuon/optimizer.py).
  Follow the reference defaults for calibration, gating and learning-rate-weighted averaging.
  [Numerical comparison and precision choices](profiles.md#other-optimizer-families).

### RMNP

Row-wise normalization of the momentum in place of Newton-Schulz orthogonalization.

- Reference implementation:
  [RMNP](https://github.com/Dominator-Index/RMNP/tree/a662ebcfc5a76c23f6ddee7a0d9d4b883c847478).

```bibtex
@article{deng2026rmnp,
  title   = {RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based Optimization},
  author  = {Deng, Shenyang and Ouyang, Zhuoli and Pang, Tianyu and Liu, Zihang
             and Jin, Ruochen and Yu, Shuhua and Yang, Yaoqing},
  journal = {arXiv preprint arXiv:2603.20527},
  year    = {2026}
}
```

## Spectral optimizers

Guide: [spectral optimizers](../reference/spectral.md).

### PRISM

Anisotropic spectral shaping of matrix updates, in its original and bidirectional forms.

- Reference for the bidirectional mode: [bidirectional PRISM](https://leloykun.github.io/ponder/shampoo-prism/).

```bibtex
@misc{yang2026prism,
  Author = {Yujie Yang},
  Title = {PRISM: Structured Optimization via Anisotropic Spectral Shaping},
  Year = {2026},
  Eprint = {arXiv:2602.03096},
}

@misc{cesista2026bidirectional,
  Author = {Ferth Louie Cesista},
  Title = {Bidirectional-PRISM: Kronecker-Factored Optimization via Anisotropic Spectral Shaping},
  Year = {2026},
  Url = {https://leloykun.github.io/ponder/shampoo-prism/},
}
```

### Aurora

Leverage-aware polar updates for rectangular matrices.

- Reference implementation:
  [Aurora](https://github.com/tilde-research/aurora-release/tree/7496187484bc41ef89d4e78dbda859e616bf876a).

```bibtex
@article{dewulf2026aurora,
  title   = {Aurora: A Leverage-Aware Optimizer for Rectangular Matrices},
  author  = {Dewulf, Alec and Pai, Dhruv and Yang, Li and Zhang, Ashley
             and Keigwin, Ben},
  year    = {2026},
  url     = {https://tilderesearch.com/blog/aurora}
}
```

### Pion

Spectrum-preserving updates by orthogonal equivalence transformations.

- Reference implementation: [Pion](https://github.com/Sphere-AI-Lab/pion/tree/bb596aa2d855384a254baf60fe9f6756bd777636).

```bibtex
@article{pion2026,
  title   = {Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation},
  author  = {Shi, Kexuan and Li, Hanxuan and Qiu, Zeju and Wen, Yandong
             and Buchholz, Simon and Liu, Weiyang},
  journal = {arXiv preprint arXiv:2605.12492},
  year    = {2026}
}
```

## Preconditioned optimizers

Guide: [preconditioned optimizers](../reference/preconditioned.md).

### PSGD Kron

Kronecker-factored preconditioners fitted on Lie groups.

- Reference implementation:
  [PSGD](https://github.com/lixilinx/psgd_torch/tree/5060d946587d3f79893ec8db74ccca685874c91b).

```bibtex
@article{li2024stochastic,
  title={Stochastic Hessian Fittings with Lie Groups},
  author={Li, Xi-Lin},
  journal={arXiv preprint arXiv:2402.11858},
  year={2024}
}
```

### SOAP

Adam in the eigenbasis of per-axis Shampoo statistics.

- [Paper](https://arxiv.org/abs/2409.11321).
- Reference implementation:
  [authors' SOAP](https://github.com/nikhilvyas/SOAP/tree/a1e553530fde97d0e6b307d7c82ac6d38b072340).

### Shampoo

Per-mode inverse-root preconditioning, in a scalable and an original (`profile="paper"`) form.

- [Scalable Shampoo paper](https://arxiv.org/abs/2002.09018).
- Original Shampoo: [Gupta, Koren and Singer](https://proceedings.mlr.press/v80/gupta18a.html).
- Reference implementation:
  [Google implementation](https://github.com/google-research/precondition/tree/f0fb8a789643f54b8be7c12a7263024107abc1a1).

## Low-rank and projected optimizers

Guide: [low-rank and projected optimizers](../reference/low-rank.md).

### Dion, Dion2 and Dion3

Orthogonalized updates on a low-rank part (Dion) or a selected subset of rows or columns (Dion2, Dion3) of the momentum.

- [Dion paper](https://arxiv.org/abs/2504.05295).
- [Dion3 paper, Algorithms 3 and 4 and symmetric GEMM scheduling](https://arxiv.org/html/2608.11612v1).
- [Restarted Gram recurrence and kernel dispatch](https://github.com/Dao-AILab/gram-newton-schulz/blob/e45d0aca7083cb275c9a303220c05c4abecd9187/gram_newton_schulz/gram_newton_schulz.py)
  and
  [safeguarded polynomial coefficients](https://github.com/Dao-AILab/gram-newton-schulz/blob/e45d0aca7083cb275c9a303220c05c4abecd9187/gram_newton_schulz/coefficients.py).
- Reference implementation:
  [Microsoft implementation](https://github.com/microsoft/dion/tree/7692479288f928a3d61d1cc58137b4dbe4f71000).

### GaLore

AdamW with moments kept in a low-rank projection of the gradient.

- [Paper](https://proceedings.mlr.press/v235/zhao24s.html).
- Reference implementation:
  [authors' code](https://github.com/jiaweizzhao/GaLore/tree/2cc66f88cce189e505affbb91042a8e77f5bf4e9).

### APOLLO

AdamW-style scaling estimated from a random low-rank projection of the gradient.

- [Paper](https://arxiv.org/abs/2412.05270).
- Reference implementation:
  [authors' code](https://github.com/zhuhanqing/APOLLO/tree/830f7646472497c742ffd5863e18e5156a46a5cc).

## Wrappers and schedules

Guides: [wrappers](../how-to/wrappers.md), [schedules](../how-to/schedules.md), [SAM](../how-to/sam.md).

### Hyperball

- [Wen et al., Hyperball Optimization, Eq. 1](https://arxiv.org/html/2606.16899v2#S2) defines the fixed-radius update.
- [AdamH](https://github.com/KellerJordan/modded-nanogpt/pull/272),
  [MuonH](https://github.com/KellerJordan/modded-nanogpt/pull/267) and
  [NorMuonH](https://github.com/KellerJordan/modded-nanogpt/pull/273) include the authors' Track 3 training scripts and
  logs. Auxinax replays the archived scripts at revision `4ea6b937337a4889b8cfe3f38a93d120048d8f71`.
- [HeavyBall](https://github.com/HomebrewML/HeavyBall/blob/44b4bb46483da14d81f2417c2bb39e0c9da42fb3/heavyball/utils.py#L3736-L3761)
  supplies the optional decay and cautious-mask conventions.
  [Levanter](https://github.com/marin-community/marin/blob/6706a53dffa82113c6d93211001adadf3ada6fa5/lib/levanter/src/levanter/optim/util.py#L304-L322)
  applies independent norm constraints to stacked matrices.
- [Hu et al., Algorithm 2](https://arxiv.org/html/2611.00593) describes the separate row-sphere experiment with learned
  gains. The benchmark uses its whole-matrix Muon direction, per-row tangent projection and exact scalar retraction.

### SODA

Initialization-centered anchor term in place of tuned weight decay.

```bibtex
@misc{pethick2026optimistic,
  Author = {Thomas Pethick and Wanyun Xie and Roman Machacek and Volkan Cevher},
  Title = {Optimistic Dual Averaging Unifies Modern Optimizers},
  Year = {2026},
  Eprint = {arXiv:2605.11172},
}
```

### Schedule-Free

Iterate averaging in place of a learning-rate schedule. The entries below are the original method, the scheduler
analysis and ScheduleFree+.

- [Paper](https://arxiv.org/abs/2405.15682).
- Reference implementation:
  [authors' code](https://github.com/facebookresearch/schedule_free/tree/70785b53e778d0e872c0bbb75ff4ee54ee10c291).
- [ScheduleFree+ paper](https://arxiv.org/abs/2605.19095) and
  [AdamC implementation](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamc_schedulefree_plus_paper.py).

```bibtex
@misc{defazio2024road,
  Author = {Aaron Defazio and Xingyu Alice Yang and Harsh Mehta and Konstantin Mishchenko and Ahmed Khaled and Ashok Cutkosky},
  Title = {The Road Less Scheduled},
  Year = {2024},
  Eprint = {arXiv:2405.15682},
}

@misc{pun2025schedulers,
  Author = {Yuen-Man Pun and Matthew Buchholz and Robert M. Gower},
  Title = {Schedulers for Schedule-free: Theoretically inspired hyperparameters},
  Year = {2025},
  Eprint = {arXiv:2511.07767},
}

@misc{defazio2026schedulefreeplus,
  Author = {A. Defazio},
  Title = {ScheduleFree+: Scaling Learning-Rate-Free \& Schedule-Free Learning to Large Language Models},
  Year = {2026},
  Eprint = {arXiv:2605.19095},
}
```

### ASAM

Adaptive sharpness-aware minimization: the SAM perturbation scaled by parameter magnitude.

- [ASAM paper](https://proceedings.mlr.press/v139/kwon21b.html).
- [Reference ascent step, archived source](https://github.com/shi27feng/ASAM/blob/f156a680171db16d551c0d85cba2514fa3bff6a2/asam.py).

## Fine-tuning methods

Guides: [adapters](../how-to/adapters.md) and [configuration](../how-to/configuration.md).

| Method   | What it is                                                    | Paper                                           | Reference implementation                                                                                                                                   |
| -------- | ------------------------------------------------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| LoRA+    | Different learning rates for the two LoRA factors.            | [LoRA+ paper](https://arxiv.org/abs/2402.12354) |                                                                                                                                                            |
| LoRA-FA  | Frozen A factor with a corrected B gradient.                  | [Paper](https://arxiv.org/abs/2308.03303)       | [PEFT optimizer](https://github.com/huggingface/peft/blob/173dca9bd48a9252f56030a3e0e8763608b93b86/src/peft/optimizers/lorafa.py)                          |
| LoRA-Pro | Coupled adjustment of both LoRA factors.                      | [Paper](https://arxiv.org/abs/2407.18242)       | [authors' implementation](https://github.com/mrflogs/LoRA-Pro/tree/fe2602725b21f6b1c689462d73553f3e50b3d565)                                               |
| AdaLoRA  | Rank allocation across adapted weights during training.       | [Paper](https://arxiv.org/abs/2303.10512)       | [authors' allocator](https://github.com/QingruZhang/AdaLoRA/tree/d10f5ebee16c478fa2f41a44a237b38e8c9b0338)                                                 |
| DoRA     | LoRA with a separately trained weight magnitude.              | [DoRA paper](https://arxiv.org/abs/2402.09353)  | [NVlabs reference layer](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/peft/src/peft/tuners/dora.py)  |
| Flora    | Microbatch gradient accumulation in a random low-rank sketch. | [Flora paper](https://arxiv.org/abs/2402.03293) | [authors' Optax accumulator](https://github.com/BorealisAI/flora-opt/blob/f329bbc1b6dd08f0d677d369f77ef8cfcae4fcef/flora_opt/optimizers/optax/__init__.py) |

## Related pages

- [Choosing an optimizer](../concepts/optimizer-routing.md): what each method does and which guide covers it.
- [Research profiles](profiles.md): equations, replayed traces and known deviations.
- [Stability policy](../reference/stability.md): what "experimental" and "reference-validated" mean for a profile.
