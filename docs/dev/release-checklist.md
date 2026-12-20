# Stable Release Checklist

Run these gates from a clean checkout of the release commit. For parity with the package job, use Python 3.12 and the
pinned `uv` image in `.gitlab-ci.yml`. When changing the image, update its cache prefix and verify that the wheel builds
from the source distribution.

Ruff, mdformat, and ty are pinned in `pyproject.toml` so local checks and fresh CI installs use the same versions.
Update these pins deliberately and run all static checks when doing so; tool upgrades can change default lint rules and
formatting.

## Candidate wheels

The base package requires JAX and Optax. The development group also resolves Lignax `>=0.3.0,<0.4.0` and Meristax
`>=3.0.0,<4.0.0`. Run the required gates with PyPI dependencies for a release. To test changes across repositories
before tagging, build wheels from adjacent checkouts. Run from Auxinax and record all three revisions.

```bash
mkdir -p ../artifact-staging
wheels=$(mktemp -d "$PWD/../artifact-staging/wheels-XXXXXXXX")
for package in ../lignax ../meristax; do
    uv build --no-sources --out-dir "$wheels" "$package"
done
export UV_FIND_LINKS="$wheels"
```

Non-tag pipelines build the sibling wheels in `sibling-wheels` before resolving the dev group. Set `LIGNAX_REF` and
`MERISTAX_REF` to the commits under test. Both default to `main` and the job records their resolved SHAs. A full commit
SHA for `MERISTAX_REF` also pins that peer for non-tag starter qualification. Tag pipelines resolve from the index only.
The development lock is ignored by version control. Repeat the gates on a fresh checkout without local wheel sources to
verify index resolution.

## Required Gates

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mdformat --check --wrap 120 ./*.md benchmarks docs examples src tests
uv run ty check
uv run pytest
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
    tests/test_multidevice_cpu.py tests/training/test_array_storage.py
JAX_PLATFORMS=cpu uv run pytest tests/test_docs_snippets.py tests/test_examples.py
uv run python benchmarks/training/memory.py
uv run python benchmarks/training/throughput.py
uv run python benchmarks/training/convergence.py
uv build --no-sources
uv run python tests/doctor/verify_release.py
```

The release verifier requires exactly one wheel and one source archive in `dist/`. It rebuilds from that archive,
compares skill bytes, installs the wheel in isolation without dependencies and verifies discovery, installation and
drift with `library-skills`. The starter consumes the checked wheel and its SHA-256 from the same job.

Install the built wheel into a fresh environment outside the repository. Check the base imports without the development
dependencies.

```bash
mkdir -p ../artifact-staging
stage=$(mktemp -d "$PWD/../artifact-staging/auxinax-XXXXXXXX")
uv venv "$stage/base" --python 3.12
uv pip install --python "$stage/base/bin/python" dist/*.whl
uv pip check --python "$stage/base/bin/python"
cp tests/typing/public.py "$stage/base/"
uv run ty check --no-project --python "$stage/base/bin/python" "$stage/base/public.py"
"$stage/base/bin/python" -I -c 'import sys, auxinax, auxinax.training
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
