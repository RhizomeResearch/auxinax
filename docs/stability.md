# Stability and Support Policy

Auxinax 3.x defines a software contract for a library of experimental optimization algorithms. Numerical parity,
convergence and throughput have distinct qualification requirements;
[research profiles](finetuning/research_profiles.md) records the evidence for each method.

## Stable Public Surface

The following are public API when exported through the package's `__all__`:

- `auxinax`;
- `auxinax.optim`;
- `auxinax.schedules`;
- `auxinax.finetune`;
- `auxinax.integrations`.

Modules and names beginning with `_` are private. Direct imports from other implementation modules are not covered
unless the same object is also exported through one of the public surfaces above.

Within the 3.x release series, Auxinax preserves:

- public import paths, call signatures, and documented defaults;
- the Optax `init` and `update` contract;
- optimizer state-tree structure and counter ownership;
- dtype, complex-number, masking, sharding, and PRNG semantics;
- fine-tuning manifest and checkpoint schema compatibility.

An incompatible change to these contracts requires a major release. Additive parameters and exports may be introduced in
a minor release.

## Deprecations

Public API is deprecated before removal. A deprecation identifies the replacement and the earliest major release in
which removal may occur. Private implementation details may change without deprecation.

## Research Profile Maturity

Some optimizer reports expose `profile_fidelity="experimental"`, `reference_validated=False`, known deviations, or
benchmark warnings. These fields describe scientific/reference maturity, not API stability. Their constructors, report
fields, Optax behavior, and serialized schema remain covered by the 3.x contract, while task quality and paper parity
require workload-specific validation.

## Supported Runtime

Auxinax 3.0 requires Python 3.12+, JAX 0.11.2+ and Optax `>=0.2.8,<0.3.0`. Base `import auxinax` loads only `jax` and
`optax`—optional packages (`equinox`, `meristax`, `lignax`) and `auxinax.finetune` / `auxinax.integrations` are never
imported eagerly. `auxinax.optim.codecs` (including `EncodedStateLeaf`) and its top-level codec re-exports
(`StateCodec`, `PairedStateCodec`, `CompandedCodec`, `SplitCodec`, `Blockwise8Codec`) are part of the stable 3.x base
surface. `auxinax.integrations` loads `meristax` and `lignax` (`LignaxQSpecCodec`) lazily via PEP 562 so importing
`auxinax.integrations` or `auxinax.integrations.lignax` never pulls optional libraries into `sys.modules`. CI runs the
optimizer and Meristax integration suites on both the minimum JAX/Optax pair and the current resolver. A separate import
check installs only the base dependencies.

Collective behavior is tested with multiple CPU devices. GPU-specific kernels, performance, memory use, and production
sharding must be validated on the target accelerator; they are not implied by a green CPU test suite.

## Checkpoints

`auxinax.finetune.SCHEMA_VERSION` (`1`) identifies the manifest/checkpoint schema. Prior to first PyPI publication,
Auxinax 3.0 establishes a clean `SCHEMA_VERSION = 1` (and array checkpoint `_VERSION = 1`) baseline without carrying
pre-release Rollfast 1.x or internal 2.x manifest backfill shims (`tests/compat/public_api_v2.json` is retained only for
historical API diffing). Compatible restores validate the schema, plan fingerprint, method metadata, state structure
(including `"encoded_state_leaf"` codec metadata), and sharding policy. Raw Optax state created by a different Auxinax
major version is not automatically portable.

See [checkpoint compatibility](finetuning/compatibility.md) for the 3.0 schema, split-master, and codec checkpoint
rules.

Pickle helpers are for trusted local files only. The versioned array checkpoint helpers use numeric NumPy files and a
trusted local template for non-executable restoration. Strict restoration validates the effective group table and state
tree for new checkpoints; older logical checkpoints can receive full structural validation with an explicit template.
The array reader requires a matching process count and a shared POSIX filesystem; restored arrays take the template's
placement.
