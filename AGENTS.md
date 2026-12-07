# AGENTS.md

Repository-specific reference for `rollfast` (Python 3.12+ JAX/Optax optimizers, schedules, and fine-tuning utilities).

## Blueprints, Specs, And Docs

- **Codebase map & invariants:** Read [src/rollfast/EGM.md](src/rollfast/EGM.md) (and [src/EGM.md](src/EGM.md)) for
  package topology (`optim`, `schedules`, `finetune`, `integrations`), global invariants, and links to every
  per-directory `EGM.md`. Read the target directory's `EGM.md` (including its `## Verification` command) before
  modifying code in it.
- **Public stability & release gates:** See [docs/stability.md](docs/stability.md) for the 1.x public surface,
  deprecation, and checkpoint schema policy, and [docs/release-checklist.md](docs/release-checklist.md) for release
  gates.
- **Design specs (future `docs/designs/`):** No `docs/designs/` directory exists yet. Once design specs are added under
  `docs/designs/` (`docs/designs/SITEMAP.md`), mutate existing `0X-*.md` specs in place when behavior evolves—any
  creation or edit under `docs/designs/` requires prior approval.
- **Post-change sync:** After checks pass, update every affected per-directory `EGM.md` in its existing style (no prior
  approval needed), and update `README.md` / `docs/` / `examples/` when public contracts change.
- **Scratch & intake:** Write ephemeral EGM scratch (briefs, plans, checklists, reports) to git-ignored `tmp/egm/`. Raw
  team intake lives in git-ignored `tmp/intake/`; extract durable constraints into `docs/designs/` only when asked, and
  never link `tmp/intake/` from tracked files.

## Cross-Cutting Code Conventions

- **Base import firewall & public API snapshot:** Base `import rollfast` depends only on `jax` and `optax`—never pull
  `equinox`, `equimo`, `rollfast.finetune`, or `rollfast.integrations` into the base import path. Intentional `__all__`
  changes across public packages ([docs/stability.md](docs/stability.md)) must update `tests/compat/public_api_v1.json`.
  Keep `version` in `pyproject.toml` and `src/rollfast/__init__.py` identical (CI asserts equality).
- **Optax PyTree, sharding, precision, and `apply_updates`:** Keep `init`/`update` pure over JAX PyTrees (`None` and
  `optax.MaskedNode` preserved, static args validated at construction, input shardings preserved via helpers in
  `src/rollfast/utils.py` and `src/rollfast/optim/_matrix_runtime.py`). Run sensitive reductions, norms, moments, bias
  correction, and matrix iterations in `float32` (or `complex64`) before casting to storage dtypes. Apply parameter
  deltas with `rollfast.apply_updates` / `apply_updates_prefix` (pass `stochastic=False` on deterministic paths; reserve
  `optax.apply_updates` for reference/compatibility tests).
- **CUDA-graph-safe control flow & batched PRNG:** Avoid top-level `jax.lax.cond` in traced update paths (causes ~390 ms
  CUDA-graph capture stalls on some H100 drivers; guarded by `tests/test_optimizer_performance.py`). Use `jnp.where` for
  cheap elementwise or EMA/SWA selection, and gate expensive idle work once across all leaves with
  `rollfast.utils._run_if` (keep `lax.cond` only inside loop bodies). On GPU, `vmap` `jax.random.split` / `normal` over
  key batches to avoid per-leaf Threefry compile growth (except for gradient-sized noise, where stacking doubles peak
  memory).

## Commands And Tooling Pitfalls

Use `uv` (or `devenv shell -- <cmd>` on NixOS) from the repository root:

```bash
uv run pytest tests/path/to/test_file.py -q                                 # focused test
uv run pytest                                                               # full suite
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
    tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py      # 4-device sharding & checkpoint suite
uv run --no-dev python -c "import rollfast"                                 # minimal base-dependency import check
uv run ruff check . && uv run ruff format --check . && uv run ty check      # lint, format, type check
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
```

- **Gitignored `uv.lock` & dual-version CI matrix:** `uv.lock` is gitignored, so CI resolves newest allowed dependencies
  while local runs use the local lock, and `.gitlab-ci.yml` (`test-minimum`) also tests minimum `jax==0.6.2` and
  `optax==0.2.8`. Code and `ty` annotations must work across both bounds; to reproduce CI's fresh resolution, install
  `--group pyproject.toml:dev` into an external venv and run `ty check --python <venv>/bin/python`.
- **Local `Equimo` integration testing:** Integration tests default to the `equimo` release in `uv.lock`; test against a
  local checkout without mutating the lock via
  `devenv shell -- uv run --with-editable ../Equimo pytest tests/test_equimo_integration.py tests/integrations`.
