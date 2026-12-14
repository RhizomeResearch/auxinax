"""Emit state-memory smoke benchmarks for plan-aware fine-tuning optimizers."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from dataclasses import replace

import jax
import jax.numpy as jnp

import auxinax
from _common import (
    TinyGroup,
    _make_plan,
    axft,
    compiled_memory_bytes,
    emit,
    large_plan,
    metadata,
    tiny_plan,
)


def _compact_summary(summary):
    return {
        "optimizer": summary.optimizer,
        "total_bytes": summary.total_bytes,
        "estimated_state_bytes": summary.estimated_state_bytes,
        "by_category": dict(summary.by_category),
        "by_group": dict(summary.by_group),
        "bytes_by_addressable_device": dict(summary.bytes_by_addressable_device),
        "preconditioner_bytes": summary.preconditioner_bytes,
        "preconditioner_factors": [
            {
                "shape": factor.shape,
                "dtype": factor.dtype,
                "bytes": factor.bytes,
                "storage": factor.storage,
                "group": factor.group,
            }
            for factor in summary.preconditioner_factors
        ],
    }


def _compact_estimate(estimate):
    return {
        "optimizer": estimate.optimizer,
        "total_bytes": estimate.total_bytes,
        "moment_bytes": estimate.moment_bytes,
        "preconditioner_bytes": estimate.preconditioner_bytes,
        "preconditioner_aux_bytes": estimate.preconditioner_aux_bytes,
        "by_category": dict(estimate.by_category),
        "by_group": dict(estimate.by_group),
        "preconditioner_factors": [
            {
                "shape": factor.shape,
                "dtype": factor.dtype,
                "bytes": factor.bytes,
                "storage": factor.storage,
                "group": factor.group,
            }
            for factor in estimate.preconditioner_factors
        ],
        "warnings": estimate.warnings,
    }


def _measured_summary(bundle, trainable):
    with redirect_stdout(io.StringIO()):
        state = bundle.init(trainable)
    return axft.optimizer_state_memory_summary(bundle, state)


def main() -> None:
    tiny = tiny_plan()
    large = large_plan()

    adamw = axft.adamw_from_plan(
        tiny,
        total_steps=100,
        schedule="constant",
        clip_global_norm=None,
    )
    kron = axft.hybrid_kron_adam_from_plan(
        tiny,
        total_steps=100,
        schedule="constant",
        clip_global_norm=None,
        preconditioner_update_probability=1.0,
    )
    adamw8 = axft.adamw8_from_plan(
        large,
        total_steps=100,
        schedule="constant",
        clip_global_norm=None,
        state_quantization=axft.StateQuantizationConfig(
            enabled=True,
            codec=auxinax.Blockwise8Codec(
                block_size=2048,
                min_size=4096,
                stochastic_rounding=False,
            ),
        ),
    )
    large_companded = axft.adamw_from_plan(
        large,
        total_steps=100,
        schedule="constant",
        clip_global_norm=None,
        state_quantization=axft.StateQuantizationConfig(
            enabled=True, codec="companded"
        ),
    )
    fp32_large = axft.adamw_from_plan(
        large,
        total_steps=100,
        schedule="constant",
        clip_global_norm=None,
    )

    kron_estimate = axft.estimate_optimizer_state_memory(tiny, kron)
    payload = {
        "metadata": metadata(warmup_steps=0, measured_steps=1),
        "scenarios": {
            "tiny_adamw_measured": _compact_summary(
                _measured_summary(adamw, tiny.trainable)
            ),
            "tiny_kron_static_estimate": _compact_estimate(kron_estimate),
            "tiny_kron_measured": _compact_summary(
                _measured_summary(kron, tiny.trainable)
            ),
            "large_adamw_fp32_measured": _compact_summary(
                _measured_summary(fp32_large, large.trainable)
            ),
            "large_adamw8_measured": _compact_summary(
                _measured_summary(adamw8, large.trainable)
            ),
            "large_adamw_companded_measured": _compact_summary(
                _measured_summary(large_companded, large.trainable)
            ),
        },
    }
    bf16_large = replace(
        large,
        trainable=jax.tree.map(lambda x: x.astype(jnp.bfloat16), large.trainable),
    )
    max_leaf_fp32_bytes = max(
        int(leaf.size) * 4 for leaf in jax.tree.leaves(bf16_large.trainable)
    )

    def _bf16_loss(params, batch):
        return (
            jnp.mean((params["w0"].astype(jnp.float32) * batch) ** 2)
            + jnp.mean((params["w1"].astype(jnp.float32) * batch) ** 2)
            + jnp.mean(params["bias"].astype(jnp.float32) ** 2)
        )

    batch_probe = jnp.ones((4096, 64), dtype=jnp.float32)
    for name, precision, sq in (
        (
            "bf16_mixed_fp32_master",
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
    ):
        bundle = axft.adamw_from_plan(
            bf16_large,
            total_steps=100,
            schedule="constant",
            clip_global_norm=None,
            precision=precision,
            state_quantization=sq,
        )
        step_state = axft.init_finetune_step_state(bundle, bf16_large.trainable)
        scenario = _compact_summary(
            axft.optimizer_state_memory_summary(
                bundle,
                step_state.optimizer_state,
                master_params=step_state.master_params,
            )
        )
        step_fn = axft.make_finetune_update_step(
            lambda m, ms, k, x: (_bf16_loss(m, x), ms),
            bundle,
        )
        step_exec = (
            jax.jit(step_fn, donate_argnums=(0, 1))
            .lower(bf16_large.trainable, step_state, bf16_large.frozen, batch_probe)
            .compile()
        )
        master_fn = axft.make_master_update_step(_bf16_loss, bundle)
        master_exec = (
            jax.jit(master_fn, donate_argnums=(0, 1, 2))
            .lower(
                bf16_large.trainable,
                step_state.master_params,
                step_state.optimizer_state,
                batch_probe,
            )
            .compile()
        )
        scenario["max_leaf_fp32_bytes"] = max_leaf_fp32_bytes
        scenario["compiled_finetune_step_bytes"] = compiled_memory_bytes(step_exec)
        scenario["compiled_master_step_bytes"] = compiled_memory_bytes(master_exec)
        payload["scenarios"][name] = scenario
    a = jnp.eye(8, 768, dtype=jnp.bfloat16)
    b = jnp.zeros((512, 8), dtype=jnp.bfloat16)
    plan = _make_plan(
        {"a": a, "b": b},
        {"a": "adapter", "b": "adapter"},
        {"adapter": TinyGroup("adapter", "peft", None, 1.0, False)},
    )
    frozen_a = replace(
        plan,
        trainable={"a": None, "b": b},
        labels={"a": None, "b": "adapter"},
        frozen={"a": a, "b": None},
    )
    pair = (axft.AdapterPair("a", "b", 2.0),)
    for name, adapter, method in (
        ("lora_adamw", plan, None),
        ("lora_fa", frozen_a, axft.LoRAFAConfig(pair)),
        ("lora_pro", plan, axft.LoRAProConfig(pair)),
    ):
        bundle = axft.compile_optimizer(
            adapter,
            method=method,
            precision=axft.bf16_mixed_precision(),
            schedule=axft.ScheduleConfig(kind="constant"),
        )
        step = axft.init_finetune_step_state(bundle, adapter.trainable)
        scenario = _compact_summary(
            axft.optimizer_state_memory_summary(
                bundle, step.optimizer_state, master_params=step.master_params
            )
        )
        grads = jax.tree.map(jnp.ones_like, step.master_params)
        executable = (
            jax.jit(bundle.update, donate_argnums=(1,))
            .lower(grads, step.optimizer_state, step.master_params)
            .compile()
        )
        scenario["compiled_optimizer_update_bytes"] = compiled_memory_bytes(executable)
        payload["scenarios"][name] = scenario
    emit(payload)


if __name__ == "__main__":
    main()
