"""Replay identical gradients through AdamW moment codecs on one device.

Run `python benchmarks/optimizer_state/adamw8.py` with Auxinax installed.
Pass --packed to include an experimental INT4 / UINT4 pair using Lignax.
Only optimizer state advances. Fixed FP32 parameters isolate moment error
from changes in weight decay. Time 32 completed tx.update calls
including dispatch. Measure eight updates from fresh moments twice, first
with Gaussian inputs, then with one 1000-sigma outlier followed by zeros
and tiny gradients. Evaluate convergence and peak training memory separately.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import auxinax as ax
from auxinax.optim.codecs import tree_state_nbytes


def _packed_codec():
    import lignax as lq

    from auxinax.integrations.lignax import LignaxQSpecCodec

    block = lq.Block(-1, 32)
    mu = lq.Encoding(lq.formats.get("int4_narrow"), (lq.ScaleLevel(block),))
    nu = lq.Encoding(lq.formats.get("uint4"), (lq.ScaleLevel(block, symmetric=False),))
    # Keep the scale floor below the tiny gradients' second moments.
    return LignaxQSpecCodec(
        lq.QSpec(mu, lq.absmax, eps=1e-30),
        lq.QSpec(nu, lq.minmax, eps=1e-30),
        packed=True,
    )


def _gradients(params, seed):
    rng = np.random.default_rng(seed)
    normal = [
        {
            k: 0.1 * rng.standard_normal(p.shape, dtype=np.float32)
            for k, p in params.items()
        }
        for _ in range(8)
    ]
    stress = normal.copy()
    stress[3] = jax.tree.map(np.copy, normal[3])
    stress[3]["w0"][0, 0] = 100.0
    stress[4] = jax.tree.map(np.zeros_like, normal[4])
    stress[5:] = jax.tree.map(lambda x: x * 1e-7, normal[5:])
    return jax.block_until_ready(jax.device_put({"normal": normal, "stress": stress}))


def _measure(tx, params, streams):
    batches = streams["normal"]
    initial = jax.block_until_ready(tx.init(params))
    start = perf_counter()
    lowered = jax.jit(tx.update).lower(batches[0], initial, params)
    lowered_at = perf_counter()
    step = lowered.compile()
    compiled_at = perf_counter()
    jax.block_until_ready(step(batches[0], initial, params))
    first_at = perf_counter()

    # Start every measured trajectory from zero moments after warm-up.
    for _ in range(3):
        jax.block_until_ready(step(batches[1], initial, params))
    state = initial
    times = []
    for grads in batches * 4:
        start_step = perf_counter()
        _, state = jax.block_until_ready(step(grads, state, params))
        times.append((perf_counter() - start_step) * 1e6)
    p50, p95 = np.percentile(times, [50, 95])
    memory = step.memory_analysis()
    temp_bytes = None if memory is None else memory.temp_size_in_bytes
    stats = {
        "state_bytes": tree_state_nbytes(state),
        "compiler_temp_bytes": temp_bytes,
        "lower_ms": 1e3 * (lowered_at - start),
        "compile_ms": 1e3 * (compiled_at - lowered_at),
        "first_us": 1e6 * (first_at - compiled_at),
        "p50_us": p50,
        "p95_us": p95,
        "samples": len(times),
    }

    # Keep host transfers and numerical checks outside the timing loop.
    def replay(stream):
        state = initial
        trace = []
        for gradients in stream:
            updates, state = step(gradients, state, params)
            trace.append(jax.tree.leaves(updates))
        jax.block_until_ready((trace, state))
        rows = jax.device_get(trace)
        return np.stack([np.concatenate(row, axis=None) for row in rows])

    return stats, {key: replay(stream) for key, stream in streams.items()}


def _drift(trace, reference):
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y, dtype=np.float64)

    norms = np.sqrt(dot(trace, trace))
    baseline = np.sqrt(dot(reference, reference))
    cosine = dot(trace, reference) / (norms * baseline)
    error = trace - reference
    return {
        "min_step_cosine": float(cosine.min()),
        "max_step_norm_ratio": float((norms / baseline).max()),
        "last_step_norm": float(norms[-1]),
        "relative_l2": float(
            np.sqrt(dot(error, error).sum() / np.square(baseline).sum())
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packed", action="store_true", help="include Lignax INT4 / UINT4"
    )
    args = parser.parse_args()
    params = {
        "w0": jnp.ones((4096, 64), dtype=jnp.float32),
        "w1": jnp.full((4096, 64), 0.5, dtype=jnp.float32),
        "bias": jnp.ones((1024,), dtype=jnp.float32),
    }
    seed = 42
    streams = _gradients(params, seed)
    codecs = {
        "fp32": None,
        "companded": ax.CompandedCodec(),
        "split": ax.SplitCodec(min_size=4096),
        "adamw8": ax.Blockwise8Codec(),
    }
    if args.packed:
        codecs["packed_i4_u4"] = _packed_codec()

    settings = {
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "seed": seed,
        "drift_steps": len(streams["normal"]),
    }
    print(json.dumps(settings), flush=True)
    reference = None
    for name, codec in codecs.items():
        tx = ax.adamw(1e-3, weight_decay=0.01, mu_dtype=codec)
        stats, traces = _measure(tx, params, streams)
        if reference is None:
            reference = traces
        drift = {key: _drift(trace, reference[key]) for key, trace in traces.items()}
        result = {"codec": name, **stats, **drift}
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
