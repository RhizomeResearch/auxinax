"""Measure batching the per-matrix sums in a model-parallel Hyperball step."""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def run(count, width, repeats):
    mesh = Mesh(np.array(jax.devices()), ("model",))
    spec = P("model", None)
    partitioned = NamedSharding(mesh, spec)
    rng = np.random.default_rng(42)

    def matrices():
        return tuple(
            jax.device_put(
                rng.standard_normal((width, width), dtype=np.float32), partitioned
            )
            for _ in range(count)
        )

    params, updates = matrices(), matrices()
    radii = jax.device_put(
        jnp.stack([jnp.linalg.norm(w) for w in params]), NamedSharding(mesh, P())
    )

    def make(batched):
        def norms(xs):
            local = [jnp.sum(jnp.square(x)) for x in xs]
            if batched:
                return jnp.sqrt(jax.lax.psum(jnp.stack(local), "model"))
            return [jnp.sqrt(jax.lax.psum(s, "model")) for s in local]

        def step(p, u, r):
            un = norms(u)
            c = [
                w - 0.018 * ri * (d / ni)
                for w, ri, d, ni in zip(p, r, u, un, strict=True)
            ]
            cn = norms(c)
            return tuple(w * (ri / ni) for w, ri, ni in zip(c, r, cn, strict=True))

        return jax.jit(
            jax.shard_map(step, mesh=mesh, in_specs=(spec, spec, P()), out_specs=spec)
        )

    result = {}
    reference = None
    for mode in (False, True):
        exe = make(mode).lower(params, updates, radii).compile()
        out = jax.block_until_ready(exe(params, updates, radii))
        if reference is not None:
            for a, b in zip(out, reference, strict=True):
                np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)
        else:
            reference = out
        start = time.perf_counter()
        for _ in range(repeats):
            jax.block_until_ready(exe(params, updates, radii))
        result["batched" if mode else "separate"] = {
            "ms": 1000 * (time.perf_counter() - start) / repeats,
            "temporary_bytes": exe.memory_analysis().temp_size_in_bytes,
        }
    print(
        json.dumps(dict(devices=len(mesh.devices), width=width, count=count, **result))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    run(args.count, args.width, args.repeats)
