# Migrating from Rollfast 1.x to Auxinax 2.0

Auxinax 2.0 is Rollfast 1.7.1 under a new name. Algorithms, defaults, and optimizer state structure are unchanged, so
most projects only change their dependency and imports. Checkpoints written by Rollfast cannot be restored.

## Dependency

This guide covers the historical 2.0 rename. For a new installation from PyPI, use Auxinax 3.x and review the
[3.0.0 changes](releases/3.0.0.md) and [checkpoint compatibility](finetuning/compatibility.md) before resuming training.

```bash
pip install "auxinax>=3,<4"  # or "auxinax[equinox]>=3,<4"
```

Rollfast 1.7.1 and Auxinax install side by side under different import names, which helps when an old run must finish
while new code moves on.

## Imports

Replace the package name. Every public name keeps its place under `auxinax`, `auxinax.optim`, `auxinax.schedules`,
`auxinax.finetune`, and `auxinax.integrations`:

```bash
grep -rlw rollfast --include='*.py' . | xargs sed -i 's/\brollfast\b/auxinax/g'
```

The documentation aliases `auxinax.finetune` as `axft`; keeping your own `rfft` alias also works.

## Meristax integration

The model library the integration targets is now named Meristax, and the integration follows it.
`auxinax.integrations.equimo` is now `auxinax.integrations.meristax`, with `adamw_from_meristax_plan` and
`make_meristax_update_step` replacing `adamw_from_equimo_plan` and `make_equimo_update_step`; `from_meristax_plan`
replaces `from_equimo_plan`. The tested integration requires `meristax>=3.0.0,<4.0.0`, the first Meristax release. Plans
keep the same structure, so the structural `auxinax.finetune` builders accept Meristax plans unchanged. The examples now
alias `meristax.finetune` as `mxft` and `meristax.vision.models` as `mxvm`.

## Checkpoints

Auxinax does not restore optimizer-state checkpoints written by Rollfast, whether pickle or array checkpoints. Their
format tags and recorded module paths name `rollfast`, and the loaders raise `OptimizerStateRestoreError` saying the
checkpoint was written by Rollfast 1.x. Finish or restore those runs with Rollfast 1.x, or start the optimizer state
afresh with Auxinax. Model weights saved by Meristax or your own code are unaffected.

## Manifest fields

Code that reads fine-tuning manifests needs the new names:

- `rollfast_revision` is now `auxinax_revision`;
- method profiles such as `implemented_profile`, `matrix_optimizer`, and `projection_profile` name `auxinax` instead of
  `rollfast`, for example `"auxinax_muon"` and `"auxinax.optim.muon"`.
