# Stable Release Checklist

Run these gates from a clean checkout of the release commit using the Python version declared by the project.

Ruff, mdformat, and ty are pinned in `pyproject.toml` so local checks and fresh CI installs use the same versions.
Update these pins deliberately and run all static checks when doing so; tool upgrades can change default lint rules and
formatting.

## Candidate wheels

The base package requires JAX and Optax. The development group also resolves Lignax `>=0.3.0,<0.4.0` and Meristax
`>=3.0.0,<4.0.0`. The [editable setup](getting-started.md#installation) is useful for development. For release
qualification before both dependencies are published, build their wheels from matching adjacent checkouts. Run from
Auxinax, record the three revisions and keep the wheel directory available throughout the checks.

```bash
mkdir -p ../artifact-staging
wheels=$(mktemp -d "$PWD/../artifact-staging/wheels-XXXXXXXX")
for package in ../lignax ../meristax; do
    uv build --no-sources --out-dir "$wheels" "$package"
done
export UV_FIND_LINKS="$wheels"
```

An isolated CI job needs those artifacts and `UV_FIND_LINKS` before its first `uv sync` or `uv pip install --group dev`.
The development lock is ignored by version control. Once both releases are available, repeat the gates on a fresh
checkout without local wheel sources to verify index resolution.

## Required Gates

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
uv run ty check
uv run pytest
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
    tests/test_multidevice_cpu.py tests/finetune/test_array_storage.py
uv run python examples/adamw_quickstart.py
uv run python examples/schedule_free_eval.py
uv run python examples/finetuning/state_memory_report.py
uv run python examples/finetuning/low_precision.py
uv run python benchmarks/finetuning/memory.py
uv run python benchmarks/finetuning/throughput.py
uv run python benchmarks/finetuning/convergence.py
uv build --no-sources
```

Install the built wheel into a fresh environment outside the repository. Check the base imports without the development
dependencies.

```bash
mkdir -p ../artifact-staging
stage=$(mktemp -d "$PWD/../artifact-staging/auxinax-XXXXXXXX")
uv venv "$stage/base" --python 3.12
uv pip install --python "$stage/base/bin/python" dist/*.whl
uv pip check --python "$stage/base/bin/python"
"$stage/base/bin/python" -I -c 'import sys, auxinax, auxinax.finetune
assert {"lignax", "meristax", "equinox"}.isdisjoint(sys.modules)'
```

CI additionally runs the suite against the minimum supported JAX and Optax versions. The release tag, `pyproject.toml`,
and `auxinax.__version__` must be identical.

## Accelerator Validation

GPU or TPU validation is required before making hardware-specific performance, memory, or sharding claims, but is not a
prerequisite for the CPU-validated API release. Record the accelerator model, JAX/JAXLIB build, dtype, mesh, partition
specifications, model, batch shape, and benchmark warmup in any published result.

## Release Hygiene

- Update `CHANGELOG.md` and the versioned release notes.
- Confirm project, documentation, issue, and source links in the built metadata.
- Confirm the release commit is on the default branch and the worktree is clean.
- Run the tag pipeline and publish only its tested artifacts.
