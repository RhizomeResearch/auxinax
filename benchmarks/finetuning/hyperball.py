"""Matched-token Hyperball and learned-row-gain experiments on a byte corpus."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import auxinax as ax


def row_sphere(learning_rate):
    """OrthMuon d=1, with exact scalar polar retraction (Hu et al., Alg. 2)."""
    direction = ax.scale_by_muon(momentum_accumulator="heavy_ball")

    def update(grads, state, params):
        directions, state = direction.update(grads, state, params)

        def retract(q, u):
            q, u = q.astype(jnp.float32), u.astype(jnp.float32)
            tangent = u - q * jnp.sum(q * u, axis=-1, keepdims=True)
            trial = q - learning_rate * (0.2 * math.sqrt(max(q.shape))) * tangent
            return trial / jnp.linalg.norm(trial, axis=-1, keepdims=True) - q

        return jax.tree.map(retract, params, directions), state

    return optax.GradientTransformation(direction.init, update)


def initialize(seed, width, row_gain):
    rng = np.random.default_rng(seed)

    def matrix(rows, cols):
        return jnp.asarray(rng.normal(0, cols**-0.5, (rows, cols)), jnp.float32)

    blocks = [
        {
            "q": matrix(width, width),
            "k": matrix(width, width),
            "v": matrix(width, width),
            "o": matrix(width, width),
            "up": matrix(width * 2, width),
            "down": matrix(width, width * 2),
        }
        for _ in range(2)
    ]
    params = {"hidden": blocks, "embed": matrix(256, width), "head": matrix(256, width)}
    if row_gain:
        gains = jax.tree.map(
            lambda w: jnp.linalg.norm(w, axis=-1, keepdims=True), blocks
        )
        params["hidden"] = jax.tree.map(lambda w, g: w / g, blocks, gains)
        params["gains"] = gains
    return params


def loss(params, batch):
    def linear(x, w):
        return x @ w.astype(jnp.bfloat16).T

    def rms(x):
        xf = x.astype(jnp.float32)
        return (
            xf * jax.lax.rsqrt(jnp.mean(xf**2, axis=-1, keepdims=True) + 1e-5)
        ).astype(jnp.bfloat16)

    hidden = params["hidden"]
    if "gains" in params:
        hidden = jax.tree.map(lambda q, a: q * a, hidden, params["gains"])
    x = params["embed"][batch[:, :-1]].astype(jnp.bfloat16)
    pos = jnp.arange(x.shape[1])[:, None] / 10000 ** (
        jnp.arange(0, x.shape[2], 2) / x.shape[2]
    )
    x = x + jnp.stack((jnp.sin(pos), jnp.cos(pos)), axis=-1).reshape(
        x.shape[1:]
    ).astype(x.dtype)
    for block in hidden:
        h = rms(x)
        q, k, v = (
            linear(h, block[key]).reshape(*x.shape[:2], 4, -1)
            for key in ("q", "k", "v")
        )
        attn = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(x.shape)
        x = x + linear(attn, block["o"])
        x = x + linear(jax.nn.gelu(linear(rms(x), block["up"])), block["down"])
    logits = linear(rms(x), params["head"]).astype(jnp.float32)
    return optax.softmax_cross_entropy_with_integer_labels(logits, batch[:, 1:]).mean()


def train(args):
    corpus = args.corpus.read_bytes()
    split = int(0.9 * len(corpus))
    data = np.frombuffer(corpus, dtype=np.uint8)
    row_gain = args.method == "row-gain"
    p = initialize(args.seed, args.width, row_gain)
    if args.storage == "bf16":
        p = jax.tree.map(lambda x: x.astype(jnp.bfloat16), p)
    spec = jax.tree.map(lambda _: None, p)
    spec["hidden"] = jax.tree.map(lambda _: ax.MatrixDimensionNumbers(), p["hidden"])
    aux = optax.adam(args.aux_lr, b1=0.8, b2=0.95, eps=1e-10)
    if row_gain:
        labels = {
            key: jax.tree.map(
                lambda _, label=("matrix" if key == "hidden" else "aux"): label, v
            )
            for key, v in p.items()
        }
        tx = optax.partition({"matrix": row_sphere(args.lr), "aux": aux}, labels)
    else:
        tx = ax.track3_hyperball(
            args.method, args.lr, weight_dimension_numbers=spec, auxiliary_optimizer=aux
        )
    mesh = Mesh(np.array(jax.devices()), ("data",))
    replicated = NamedSharding(mesh, P())
    sharding = NamedSharding(mesh, P("data", None))
    if args.batch % mesh.size:
        raise ValueError("Batch size must be divisible by the number of devices.")
    if min(split, len(data) - split) <= args.length:
        raise ValueError("Both splits must contain at least one full sequence.")
    p = jax.device_put(p, replicated)
    st = jax.jit(tx.init, out_shardings=replicated)(p)
    ax.validate_hyperball_radii(st)
    state_bytes = sum(x.nbytes for x in jax.tree.leaves(st))
    rng = np.random.default_rng(args.seed + 1)

    def sample(source, rng):
        starts = rng.integers(len(source) - args.length, size=args.batch)
        return jax.device_put(
            source[starts[:, None] + np.arange(args.length + 1)], sharding
        )

    @jax.jit(out_shardings=(replicated, replicated))
    def step(p, st, b):
        g = jax.grad(loss)(p, b)
        u, st = tx.update(g, st, p)
        return ax.apply_updates(p, u, stochastic=False), st

    b = sample(data[:split], rng)
    compiled = step.lower(p, st, b).compile()
    # Warm the executable with a disposable step before timing the matched run.
    jax.block_until_ready(compiled(p, st, b))
    start = time.perf_counter()
    for _ in range(args.steps):
        p, st = compiled(p, st, sample(data[:split], rng))
    jax.block_until_ready((p, st))
    elapsed = time.perf_counter() - start
    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    peak = max((s.get("peak_bytes_in_use", 0) for s in stats), default=0)
    val_rng = np.random.default_rng(42)
    evaluate = jax.jit(loss, out_shardings=replicated)
    losses = [float(evaluate(p, sample(data[split:], val_rng))) for _ in range(16)]
    tokens = args.steps * args.batch * args.length
    print(
        json.dumps(
            {
                "method": args.method,
                "storage": args.storage,
                "seed": args.seed,
                "lr": args.lr,
                "aux_lr": args.aux_lr,
                "steps": args.steps,
                "batch": args.batch,
                "length": args.length,
                "width": args.width,
                "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
                "validation_loss": np.mean(losses),
                "tokens": tokens,
                "tokens_per_second": tokens / elapsed,
                "optimizer_state_bytes": state_bytes,
                "peak_device_bytes": peak or None,
                "devices": mesh.size,
                "device": jax.devices()[0].device_kind,
                "jax": jax.__version__,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument(
        "--method", choices=("adam", "muon", "normuon", "row-gain"), required=True
    )
    for name, value in (
        ("seed", 0),
        ("steps", 150),
        ("batch", 32),
        ("length", 64),
        ("width", 64),
    ):
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--storage", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--lr", type=float, default=0.018)
    parser.add_argument("--aux-lr", type=float, default=0.001)
    args = parser.parse_args()
    train(args)
