"""Paired CIFAR-10 convolution geometry experiment. See README for the data contract."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

import auxinax as ax
from _common import compiled_memory_bytes
from auxinax.optim.convolution import calibrate_kernel
from auxinax.optim.orthogonalization import MUON_NS_COEFFS


def initialize(seed, width, classes, depthwise):
    rng = np.random.default_rng(seed)

    def weight(out_channels, in_channels, taps):
        shape = (out_channels, in_channels, taps, taps)
        return jnp.asarray(
            rng.normal(0, (in_channels * taps * taps) ** -0.5, shape), dtype=jnp.float32
        )

    weights = {"stem": weight(width, 3, 3)}
    for stage in range(3):
        weights[f"spatial{stage}"] = weight(width, 1 if depthwise else width, 3)
        weights[f"mix{stage}"] = weight(width, width, 1 if depthwise else 3)
    weights["head"] = jnp.asarray(
        rng.normal(0, width**-0.5, (width, classes)), dtype=jnp.float32
    )
    weights["bias"] = jnp.zeros(classes)
    return weights


def logits(weights, images, depthwise):
    def conv(x, w, groups=1):
        return jax.lax.conv_general_dilated(
            x,
            w.astype(x.dtype),
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "OIHW", "NHWC"),
            feature_group_count=groups,
        )

    def normalize(x):
        x = x.astype(jnp.float32)
        mean = jnp.mean(x, axis=-1, keepdims=True)
        return (
            (x - mean)
            * jax.lax.rsqrt(jnp.mean((x - mean) ** 2, axis=-1, keepdims=True) + 1e-5)
        ).astype(jnp.bfloat16)

    x = (images.astype(jnp.float32) / 127.5 - 1).astype(jnp.bfloat16)
    x = jax.nn.relu(normalize(conv(x, weights["stem"])))
    for i in range(3):
        h = conv(x, weights[f"spatial{i}"], x.shape[-1] if depthwise else 1)
        h = conv(jax.nn.relu(normalize(h)), weights[f"mix{i}"])
        x = jax.nn.relu(x + normalize(h))
        n, h, w, c = x.shape
        x = x.reshape(n, h // 2, 2, w // 2, 2, c).mean((2, 4))
    return x.astype(jnp.float32).mean((1, 2)) @ weights["head"] + weights["bias"]


def _padded_direction(kernel, coeffs, steps, preconditioning, eps, layout):
    # FreqMuon's 8x8 full FFT, two quintic steps and spatial crop.
    g = layout.group(kernel).astype(jnp.float32)
    blocks = jnp.moveaxis(jnp.fft.fft2(g, s=(8, 8), norm="ortho"), (1, 2), (-2, -1))
    norm = jnp.linalg.norm(blocks, axis=(-2, -1), keepdims=True)
    # quintic_newton_schulz normalizes by norm + eps. Reproduce the upstream floor.
    blocks = blocks / jnp.maximum(norm, 1e-7)
    a, b, c = MUON_NS_COEFFS
    if transpose := blocks.shape[-2] > blocks.shape[-1]:
        blocks = blocks.swapaxes(-1, -2)
    for _ in range(2):
        gram = blocks @ blocks.swapaxes(-1, -2).conj()
        blocks = a * blocks + (b * gram + c * (gram @ gram)) @ blocks
    if transpose:
        blocks = blocks.swapaxes(-1, -2)
    restored = jnp.fft.ifft2(jnp.moveaxis(blocks, (-2, -1), (1, 2)), norm="ortho").real
    return layout.ungroup(restored[..., : g.shape[-2], : g.shape[-1]], kernel.shape)


def optimizer(method, lr, params, depthwise):
    if method == "adamw":
        return optax.adamw(lr, weight_decay=0.01)
    family, mode = method.split("-")
    specs = {
        k: ax.ConvLayout(
            groups=w.shape[0] if depthwise and k.startswith("spatial") else 1,
            mode="fourier" if mode == "padded" else mode,
        )
        if w.ndim == 4 and w.shape[-1] > 1
        else None
        for k, w in params.items()
    }
    kwargs = {"weight_dimension_numbers": specs}
    if family == "muon":
        if mode == "padded":
            kwargs["orthogonalize_fn"] = _padded_direction
        tx = ax.scale_by_muon(**kwargs)
    elif family == "prism":
        tx = ax.scale_by_prism(**kwargs, grad_clip_max_amps=None)
    else:
        tx = ax.scale_by_normuon(**kwargs)
    # Match the applied pre-decay RMS across convolution geometries.
    if mode == "flatten":
        tx = optax.chain(
            tx,
            optax.stateless_with_tree_map(lambda u, _: calibrate_kernel(u, 0.2, 1e-8)),
        )
    return optax.partition(
        {
            "conv": optax.chain(tx, optax.add_decayed_weights(0.01), optax.scale(-lr)),
            "other": optax.adamw(lr, weight_decay=0.01),
        },
        {k: "conv" if spec is not None else "other" for k, spec in specs.items()},
    )


def split_data(path, task):
    with np.load(path, allow_pickle=False) as data:
        splits = []
        for split in ("train", "test"):
            x, y = data[split + "_x"], data[split + "_y"].astype(np.int32)
            if task != "scratch":
                mask = y < 5 if task == "source" else y >= 5
                x, y = x[mask], y[mask] % 5
            splits.append((x, y))
    (x, y), test = splits
    order = np.random.default_rng(42).permutation(len(y))
    valid, train = np.split(order, [len(y) // 10])
    return (x[train], y[train]), (x[valid], y[valid]), test


def run(args):
    depthwise = args.arch == "depthwise"
    classes = 10 if args.task == "scratch" else 5
    p = initialize(args.seed, args.width, classes, depthwise)
    if args.task == "transfer":
        if args.pretrained is None:
            raise ValueError("transfer requires a shared source checkpoint")
        with np.load(args.pretrained, allow_pickle=False) as checkpoint:
            for name in p.keys() - {"head", "bias"}:
                if checkpoint[name].shape != p[name].shape:
                    raise ValueError(f"Incompatible source backbone at {name}")
                p[name] = jnp.asarray(checkpoint[name])
    train, valid, test = split_data(args.data, args.task)
    rng = np.random.default_rng(args.seed)
    tx = optimizer(args.method, args.lr, p, depthwise)
    state = tx.init(p)

    def step(p, state, x, y, flip):
        x = jnp.where(flip[:, None, None, None], x[:, :, ::-1, :], x)

        def loss(w):
            return optax.softmax_cross_entropy_with_integer_labels(
                logits(w, x, depthwise), y
            ).mean()

        value, grads = jax.value_and_grad(loss)(p)
        delta, state = tx.update(grads, state, p)
        return ax.apply_updates(p, delta, stochastic=False), state, value

    @jax.jit
    def score(w, x, y):
        return logits(w, x, depthwise).argmax(-1) == y

    def accuracy(dataset):
        x, y = dataset
        correct = 0
        for start in range(0, len(y), args.batch):
            n = min(args.batch, len(y) - start)
            idx = np.minimum(start + np.arange(args.batch), len(y) - 1)
            correct += np.asarray(score(p, x[idx], y[idx]))[:n].sum()
        return float(correct / len(y))

    x0, y0 = (jnp.asarray(x[: args.batch]) for x in train)
    flip = jnp.zeros((args.batch,), jnp.bool_)
    start = time.perf_counter()
    compiled = (
        jax.jit(step, donate_argnums=(0, 1)).lower(p, state, x0, y0, flip).compile()
    )
    jax.block_until_ready(score(p, x0, y0))
    compile_seconds = time.perf_counter() - start
    history = []
    seconds = 0.0
    state_bytes = sum(a.size * a.dtype.itemsize for a in jax.tree.leaves(state))
    target_seconds = None
    start = time.perf_counter()
    for i in range(1, args.steps + 1):
        idx = rng.integers(len(train[1]), size=args.batch)
        p, state, loss = compiled(
            p, state, train[0][idx], train[1][idx], rng.random(args.batch) < 0.5
        )
        if i % args.eval_every == 0 or i == args.steps:
            jax.block_until_ready(p)
            seconds += time.perf_counter() - start
            val = accuracy(valid)
            history.append(
                {
                    "step": i,
                    "validation_accuracy": val,
                    "train_seconds": seconds,
                    "batch_loss": float(loss),
                }
            )
            if val >= args.target and target_seconds is None:
                target_seconds = seconds
            start = time.perf_counter()
    if args.save:
        np.savez(args.save, **jax.device_get(p))
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "architecture": args.arch,
        "task": args.task,
        "method": args.method,
        "seed": args.seed,
        "lr": args.lr,
        "batch": args.batch,
        "steps": args.steps,
        "width": args.width,
        "target": args.target,
        "history": history,
        "test_accuracy": accuracy(test) if args.test else None,
        "time_to_target_seconds": target_seconds,
        "train_seconds": seconds,
        "examples_per_second": args.steps * args.batch / seconds,
        "compile_seconds": compile_seconds,
        "compiled_step_bytes": compiled_memory_bytes(compiled),
        "optimizer_state_bytes": state_bytes,
        "peak_device_bytes": stats.get("peak_bytes_in_use"),
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--arch", choices=("resnet", "depthwise"), required=True)
    parser.add_argument(
        "--task", choices=("scratch", "source", "transfer"), default="scratch"
    )
    parser.add_argument(
        "--method",
        choices=(
            "adamw",
            "muon-padded",
            *(
                f"{f}-{m}"
                for f in ("muon", "normuon", "prism")
                for m in ("fourier", "flatten")
            ),
        ),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--target", type=float, default=0.5)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    row = json.dumps(run(args), allow_nan=False)
    if args.output:
        args.output.write_text(row + "\n")
    else:
        print(row)


if __name__ == "__main__":
    main()
