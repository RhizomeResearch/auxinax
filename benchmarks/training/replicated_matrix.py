"""Measure one data-parallel optimizer on a reproducible matrix regression."""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

import auxinax as ax
from auxinax.optim.adam8 import tree_state_nbytes


def run(method, width, steps, fraction, target_ratio):
    replicas = jax.local_device_count()
    if replicas < 2:
        raise ValueError("This benchmark requires at least two local devices.")
    lr = 0.03
    if method == "dion":
        tx = ax.dion(
            lr, rank_fraction=fraction, replica_axis_name="data", weight_decay=0
        )
    elif method in ("dion2", "dion3"):
        tx = getattr(ax, method)(
            lr, fraction=fraction, replica_axis_name="data", weight_decay=0
        )
    elif method == "adafactor":
        tx = ax.adafactor(lr, multiply_by_parameter_scale=False)
    else:
        tx = ax.muon(lr, weight_decay=0)

    rng = np.random.default_rng(11)
    target = rng.standard_normal((width, width), dtype=np.float32) / np.float32(
        width**0.5
    )
    noise = rng.standard_normal(
        (replicas, width, width), dtype=np.float32
    ) / np.float32(width**0.5)
    local_targets = target + 0.1 * (noise - noise.mean(axis=0))
    initial = float(np.mean(local_targets**2))
    distribute = jax.pmap(lambda x: x)
    targets = distribute(local_targets)
    weights = distribute(np.zeros_like(local_targets))
    state = jax.pmap(tx.init)(weights)

    def step(p, s, local_target):
        grad = p - local_target
        if method in ("muon", "adafactor"):
            grad = jax.lax.pmean(grad, "data")
        updates, s = tx.update(grad, s, p)
        p = ax.apply_updates(p, updates, stochastic=False)
        return p, s, jnp.mean((p - local_target) ** 2)

    mapped = jax.pmap(step, axis_name="data")
    start = time.perf_counter()
    executable = mapped.lower(weights, state, targets).compile()
    compile_s = time.perf_counter() - start
    warm_weights, warm_state = weights, state
    for _ in range(3):
        warm_weights, warm_state, _ = jax.block_until_ready(
            mapped(warm_weights, warm_state, targets)
        )
    del warm_weights, warm_state
    timings = []
    first_hit = None
    for i in range(steps):
        start = time.perf_counter()
        weights, state, loss = jax.block_until_ready(mapped(weights, state, targets))
        ratio = float(np.mean(jax.device_get(loss))) / initial
        timings.append(time.perf_counter() - start)
        if first_hit is None and ratio <= target_ratio:
            first_hit = {"steps": i + 1, "seconds": sum(timings)}
    hlo = executable.as_text()
    reductions = [
        line.split(" replica_groups")[0].strip().split(" = ")[-1]
        for line in hlo.splitlines()
        if " all-reduce(" in line or " all-reduce-start(" in line
    ]
    memory = executable.memory_analysis()
    return {
        "method": method,
        "width": width,
        "steps": steps,
        "fraction": fraction,
        "learning_rate": lr,
        "target_ratio": target_ratio,
        "relative_final_loss": ratio,
        "time_to_target": first_hit,
        "median_step_ms": statistics.median(timings) * 1000,
        "compile_s": compile_s,
        "device": jax.local_devices()[0].device_kind,
        "replicas": replicas,
        "jax": jax.__version__,
        "state_bytes_per_replica": tree_state_nbytes(state) // replicas,
        "temporary_bytes": memory.temp_size_in_bytes if memory else None,
        "all_reduces": reductions,
        "allocator_peak_bytes": [
            (d.memory_stats() or {}).get("peak_bytes_in_use")
            for d in jax.local_devices()
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method", choices=("adafactor", "dion", "dion2", "dion3", "muon")
    )
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--fraction", type=float, default=0.125)
    parser.add_argument("--target-ratio", type=float, default=0.8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.method, args.width, args.steps, args.fraction, args.target_ratio)
        )
    )
