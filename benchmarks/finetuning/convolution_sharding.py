"""Measure one donated, explicitly channel-sharded convolution optimizer update."""

import argparse
import collections
import json
import re
import time

import jax
import jax.numpy as jnp
import numpy as np
from _common import compiled_memory_bytes

import auxinax as ax


def run(method, mode, mesh_shape, groups, steps):
    mesh = jax.make_mesh(
        mesh_shape, ("out", "in"), axis_types=(jax.sharding.AxisType.Explicit,) * 2
    )
    placement = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("out", "in")
    )
    shape = (256, 256 // groups, 3, 3)
    if 256 % groups or any(n % d for n, d in zip(shape[:2], mesh_shape, strict=True)):
        raise ValueError("Groups and mesh must divide their channel dimensions.")
    with jax.set_mesh(mesh):
        kernel = jax.device_put(jax.random.normal(jax.random.key(42), shape), placement)
        layout = ax.ConvLayout(groups=groups, mode=mode)
        tx = getattr(ax, method)(0.01, **{f"{method}_weight_dimension_numbers": layout})
        state = tx.init(kernel)

        # Keep master weights in FP32, send BF16 gradients into the optimizer.
        def step(p, state):
            delta, state = tx.update(p.astype(jnp.bfloat16), state, p)
            return ax.apply_updates(p, delta, stochastic=False), state

        t = time.perf_counter()
        executable = jax.jit(step, donate_argnums=(0, 1)).lower(kernel, state).compile()
        compile_time = time.perf_counter() - t
        for _ in range(5):
            kernel, state = executable(kernel, state)
        jax.block_until_ready((kernel, state))
        times = []
        for _ in range(steps):
            t = time.perf_counter()
            kernel, state = executable(kernel, state)
            jax.block_until_ready((kernel, state))
            times.append(time.perf_counter() - t)
        if not kernel.sharding.is_equivalent_to(placement, kernel.ndim):
            raise RuntimeError("The kernel lost its requested channel sharding.")
        counts = collections.Counter(
            re.findall(
                r"\s(all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(",
                executable.as_text(),
            )
        )
        stats = [
            (d.memory_stats() or {}).get("peak_bytes_in_use") for d in mesh.devices.flat
        ]
        return {
            "method": method,
            "mode": mode,
            "mesh": mesh_shape,
            "groups": groups,
            "shape": shape,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "compile_seconds": compile_time,
            "median_ms": 1000 * float(np.median(times)),
            "compiled_step_bytes": compiled_memory_bytes(executable),
            "collectives_in_executable": counts,
            "state_bytes": sum(
                x.size * x.dtype.itemsize for x in jax.tree.leaves(state)
            ),
            "peak_device_bytes": max((n for n in stats if n is not None), default=None),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("muon", "normuon", "prism"), required=True)
    parser.add_argument("--mode", choices=("fourier", "flatten"), required=True)
    parser.add_argument("--mesh", type=int, nargs=2, default=(1, 1))
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.method, args.mode, tuple(args.mesh), args.groups, args.steps)
        )
    )
