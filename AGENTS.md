# AGENTS.md

Repository-specific reference for `auxinax` (Python 3.12+ JAX/Optax optimizers, schedules, and training utilities).

## Blueprints, Specs, And Docs

- **Codebase map & invariants:** Read [src/auxinax/EGM.md](src/auxinax/EGM.md) (and [src/EGM.md](src/EGM.md)) for
  package topology (`optim`, `schedules`, `training`, `integrations`), global invariants, and links to every
  per-directory `EGM.md`. Read the target directory's `EGM.md` (including its `## Verification` command) before
  modifying code in it.
- **Public stability & release gates:** See [docs/reference/stability.md](docs/reference/stability.md) for the 3.x
  public surface, deprecation, and checkpoint schema policy, and
  [docs/dev/release-checklist.md](docs/dev/release-checklist.md) for release gates.
- **Design specs:** Authoritative specs live under [docs/designs/SITEMAP.md](docs/designs/SITEMAP.md). Mutate existing
  `docs/designs/0X-*.md` specs in place when behavior evolves—any creation or edit under `docs/designs/` requires prior
  approval.
- After changes to code or designs, review the public contract and all affected `EGM.md` files. Once checks pass, update
  every affected map in its existing style (no prior approval needed), the README, docs and examples. Check the
  [package skill](src/auxinax/.agents/skills/auxinax/SKILL.md) for changed invariants and links. Keep only non-obvious
  constraints there. Update the source here and regenerate the distribution mirror from it.
- If a change to Python sources or designs has no impact on docs, examples, EGM or skills, explain why on a
  `Documentation impact: <reason>` line in the merge request description. The release job checks this against the diff.
- **Scratch & intake:** Write ephemeral EGM scratch (briefs, plans, checklists, reports) to git-ignored `tmp/egm/`. Raw
  team intake lives in git-ignored `tmp/intake/`; extract durable constraints into `docs/designs/` only when asked, and
  never link `tmp/intake/` from tracked files.

## Cross-Cutting Code Conventions

- **Base import firewall & public API snapshot:** Base `import auxinax` depends only on `jax` and `optax`—never pull
  `equinox`, `meristax`, `auxinax.training`, or `auxinax.integrations` into the base import path. To detect eager
  optional imports, inspect `sys.modules` immediately after `import auxinax` in a fresh process with the extras
  installed. Intentional `__all__` changes across public packages
  ([docs/reference/stability.md](docs/reference/stability.md)) must update `tests/compat/public_api_v3.json`. Keep the
  released 2.x snapshot for historical comparisons. Keep `version` in `pyproject.toml` and `src/auxinax/__init__.py`
  identical (CI asserts equality).
- Use `auxinax.training` (`axt`) and `meristax.training` (`mxt`) for plans. Keep the specialized full and partial
  fine-tuning recipes and Meristax bundle APIs distinct. Format identifiers and registered PyTree type paths affect
  checkpoint compatibility. Exercise both logical and array restore tests when moving symbols.
- **Optax PyTree, sharding, precision, and `apply_updates`:** Keep `init`/`update` pure over JAX PyTrees (`None` and
  `optax.MaskedNode` preserved, static args validated at construction, input shardings preserved via helpers in
  `src/auxinax/utils.py` and `src/auxinax/optim/_matrix_runtime.py`). Run sensitive reductions, norms, moments, bias
  correction, and matrix iterations in `float32` (or `complex64`) before casting to storage dtypes. Apply parameter
  deltas with `auxinax.apply_updates` / `apply_updates_prefix` (pass `stochastic=False` on deterministic paths; reserve
  `optax.apply_updates` for reference/compatibility tests). Conjugate complex JAX cotangents once in the step for a real
  loss. Direct optimizer calls expect Euclidean gradients.
- **Weight decay:** Use `_add_decayed_weights` when chaining decay. A weak scalar in `optax.add_decayed_weights` can
  underflow in FP16 before the FP32 addition. Test the returned delta with zero gradients before applying it to a
  low-precision parameter.
- **CUDA-graph-safe control flow & batched PRNG:** Avoid top-level `jax.lax.cond` in traced update paths (causes ~390 ms
  CUDA-graph capture stalls on some H100 drivers; guarded by `tests/test_optimizer_performance.py`). Use `jnp.where` for
  cheap elementwise or EMA/SWA selection, and gate expensive idle work once across all leaves with
  `auxinax.utils._run_if` (keep `lax.cond` only inside loop bodies). On GPU, `vmap` `jax.random.split` / `normal` over
  key batches to avoid per-leaf Threefry compile growth (except for gradient-sized noise, where stacking doubles peak
  memory).

## Commands And Tooling Pitfalls

Use `uv` (or `devenv shell -- <cmd>` on NixOS) from the repository root:

```bash
uv run pytest tests/path/to/test_file.py -q                                 # focused test
uv run pytest                                                               # full suite
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
    tests/test_multidevice_cpu.py tests/training/test_array_storage.py      # 4-device sharding & checkpoint suite
uv run --no-project --isolated --with-editable . python -c "import auxinax" # minimal base-dependency import check
uv run ruff check . && uv run ruff format --check . && uv run ty check      # lint, format, type check
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
JAX_PLATFORMS=cpu uv run pytest tests/test_docs_snippets.py tests/test_examples.py
uv build --no-sources && uv run python tests/doctor/verify_release.py
```

- When copying tests into a fresh checkout, exclude `__pycache__`. Pytest's rewritten bytecode can retain the original
  filename, which breaks warning location checks against `__file__`. A fresh `PYTHONPYCACHEPREFIX` isolates the run.
- Run public Python fences top to bottom per page in README, docs (excluding `dev/` and `designs/`) and examples. Use
  `docs-test:requires=meristax,equinox` to declare dependencies. Every dependency must be installed. Keep examples
  offline and CPU-compatible. A heading rename can break inbound anchors. Update [redirects](docs/redirects.json) when
  moving pages. Run Ruff on Python fences before mdformat. Meristax adapter bundles are directories whose
  `adapter_config.json` records each weight shard's digest.
- **Packaging:** Keep the CI image pinned to a `uv` release compatible with the `uv_build` range in `pyproject.toml`.
  `uv` 0.9.30 misreads README text as a tar header when extracting the Auxinax source distribution.
- **Gitignored `uv.lock` & dual-version CI matrix:** `uv.lock` is gitignored, so CI resolves newest allowed dependencies
  with [candidate wheels](docs/dev/release-checklist.md#candidate-wheels) on branches while local runs use the local
  lock, and `.gitlab-ci.yml` (`test-minimum`) tests `jax==0.11.2` and `optax==0.2.8` with Meristax and four CPU devices.
  Code and `ty` annotations must work across both bounds. To reproduce CI's fresh resolution, install
  `--group pyproject.toml:dev` into an external venv and run `ty check --python <venv>/bin/python`.
- Read the [qualification notes](docs/dev/index.md#numerical-and-hardware-qualification) before changing matrix layouts,
  precision, PRNG, placement, stage transfers, state accounting or optimizer kernels.
- **Bidirectional PRISM:** Check `tests/test_prism.py` on minimum and latest JAX when changing the inverse-root
  iteration. Forming the full fourth power on one side of a rectangular input's Gram amplifies FP32 roundoff near its
  null space.
