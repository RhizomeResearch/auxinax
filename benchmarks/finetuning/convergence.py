"""Exercise first-order, low-precision codec, and matrix optimizers on convergence benchmarks."""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp

import auxinax
import auxinax.finetune as axft
from _common import emit, metadata
from auxinax import apply_updates


def _loss(params):
    return jnp.mean((params["w"] - 0.125) ** 2)


def _run(tx, params, *, steps: int):
    state = tx.init(params)
    value_and_grad = jax.value_and_grad(_loss)
    initial = _loss(params)

    def step(_, carry):
        params, state = carry
        _, grads = value_and_grad(params)
        delta, state = tx.update(grads, state, params)
        return apply_updates(params, delta, stochastic=False), state

    params, _ = jax.lax.fori_loop(0, steps, step, (params, state))
    return {
        "initial_loss": float(initial),
        "final_loss": float(_loss(params)),
        "final_param_mean": float(jnp.mean(params["w"])),
    }


def _run_vit_profile(steps: int) -> dict[str, dict[str, float]]:
    """Run a seeded BF16 ViT-Tiny fine-tuning comparison across precision/codec modes."""
    import equinox as eqx
    import meristax.finetune as mxft
    import meristax.vision.models as mxvm

    key = jax.random.PRNGKey(0)
    k_model, k_x, k_y = jax.random.split(key, 3)
    model_f32 = mxvm.vit_tiny_patch16_224(num_classes=10, key=k_model)
    model_bf16 = jax.tree.map(
        lambda x: (
            x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) and x.ndim >= 2 else x
        ),
        model_f32,
    )
    plan = mxft.prepare_finetune(
        model_bf16,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.85),
    )
    x_batch = jax.random.normal(k_x, (8, 3, 224, 224), dtype=jnp.bfloat16)
    y_batch = jax.random.randint(k_y, (8,), 0, 10)

    def vit_loss(model, model_state, key, batch):
        del key
        imgs, labels = batch
        logits = jax.vmap(lambda img: model(img, inference=True))(imgs)
        logits_f32 = logits.astype(jnp.float32)
        log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
        one_hot = jax.nn.one_hot(labels, 10, dtype=jnp.float32)
        return -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1)), model_state

    results: dict[str, dict[str, float]] = {}
    configs = (
        (
            "bf16_fp32_master_fp32_moments",
            axft.bf16_mixed_precision(),
            axft.StateQuantizationConfig(enabled=False),
        ),
        (
            "bf16_split_companded",
            axft.bf16_split_master_precision(stochastic_rounding=False),
            axft.StateQuantizationConfig(enabled=True, codec="companded"),
        ),
        (
            "bf16_split_split_codec",
            axft.bf16_split_master_precision(stochastic_rounding=False),
            axft.StateQuantizationConfig(enabled=True, codec="split"),
        ),
        (
            "bf16_split_blockwise8",
            axft.bf16_split_master_precision(stochastic_rounding=False),
            axft.StateQuantizationConfig(enabled=True, codec="blockwise"),
        ),
    )
    for name, precision, sq in configs:
        bundle = axft.adamw_from_plan(
            plan,
            total_steps=steps,
            base_lr=3e-4,
            weight_decay=0.05,
            precision=precision,
            state_quantization=sq,
        )
        params = plan.trainable
        step_state = axft.init_finetune_step_state(bundle, params)
        step_fn = jax.jit(axft.make_finetune_update_step(vit_loss, bundle))
        init_loss, _ = vit_loss(plan.combine(params), None, None, (x_batch, y_batch))
        init_loss_f = float(init_loss)
        last_loss = init_loss_f
        for _ in range(steps):
            params, step_state, info = step_fn(
                params, step_state, plan.frozen, (x_batch, y_batch)
            )
            last_loss = float(info.value)
        summary = axft.optimizer_state_memory_summary(
            bundle, step_state.optimizer_state, master_params=step_state.master_params
        )
        results[name] = {
            "initial_loss": init_loss_f,
            "final_loss": last_loss,
            "resident_state_and_master_bytes": float(summary.total_bytes),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("quadratic", "vit"),
        default="quadratic",
        help="Benchmark profile to execute.",
    )
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()

    if args.profile == "vit":
        emit(
            {
                "metadata": metadata(warmup_steps=0, measured_steps=args.steps),
                "profile": "vit",
                "scenarios": _run_vit_profile(args.steps),
            }
        )
        return

    steps = args.steps
    params = {"w": jnp.ones((8192,), dtype=jnp.float32)}
    matrix = {"w": jax.random.normal(jax.random.key(42), (16, 24))}
    adamw = auxinax.adamw(learning_rate=1e-2, weight_decay=0.0)
    adamw_companded = auxinax.adamw(
        learning_rate=1e-2,
        weight_decay=0.0,
        mu_dtype=auxinax.CompandedCodec(group_size=32, min_size=4096),
    )
    adamw_split = auxinax.adamw(
        learning_rate=1e-2,
        weight_decay=0.0,
        mu_dtype=auxinax.SplitCodec(stochastic_rounding=False),
    )
    adamw8 = auxinax.adamw8(
        learning_rate=1e-2,
        weight_decay=0.0,
        block_size=2048,
        min_size=4096,
        stochastic_rounding=False,
    )
    emit(
        {
            "metadata": metadata(warmup_steps=0, measured_steps=steps),
            "scenarios": {
                "adamw": _run(adamw, params, steps=steps),
                "adamw_companded": _run(adamw_companded, params, steps=steps),
                "adamw_split": _run(adamw_split, params, steps=steps),
                "adamw8": _run(adamw8, params, steps=steps),
                "soap": _run(auxinax.soap(0.01, weight_decay=0.0), matrix, steps=steps),
                "shampoo": _run(
                    auxinax.shampoo(0.01, merge_dims=False), matrix, steps=steps
                ),
            },
            "notes": [
                "AdamW, Companded, Split, and AdamW8 share a constant vector. SOAP and Shampoo share a seeded 16 by 24 matrix.",
            ],
        }
    )


if __name__ == "__main__":
    main()
