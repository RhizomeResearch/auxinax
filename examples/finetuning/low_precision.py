"""Compare BF16 fine-tuning precision modes and resume one from a checkpoint."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp

import auxinax.finetune as axft

STEPS = 300


@dataclass(frozen=True)
class Identity:
    """Stable logical identity for one trainable parameter."""

    logical_id: str


@dataclass(frozen=True)
class Group:
    """Minimal effective optimizer group."""

    label: str
    role: str = "head"
    depth: int | None = None
    lr_multiplier: float = 1.0
    weight_decay: bool = False
    tags: tuple[str, ...] = ()


class Plan:
    """Minimal structural fine-tuning plan with one BF16 linear head."""

    def __init__(self, weight: jax.Array) -> None:
        self.trainable = {"head": {"weight": weight}}
        self.frozen = {"head": {"weight": None}}
        self.labels = {"head": {"weight": "head"}}
        self.identities = {"head": {"weight": Identity("head.weight")}}
        self.group_specs = {"head": Group("head")}


weight_key, input_key = jax.random.split(jax.random.key(0))
true_weight = jax.random.normal(weight_key, (64,))
inputs = jax.random.normal(input_key, (256, 64))
targets = inputs @ true_weight
# Start near the solution, where AdamW steps of about the learning rate are
# smaller than half the BF16 spacing of most weights.
plan = Plan((true_weight + 0.05).astype(jnp.bfloat16))


def loss_fn(model, model_state, key):
    del key
    weight = model["head"]["weight"].astype(jnp.float32)
    return jnp.mean((inputs @ weight - targets) ** 2), model_state


def train(precision: axft.PrecisionConfig):
    optimizer = axft.adamw_from_plan(
        plan,
        total_steps=STEPS,
        base_lr=1e-3,
        schedule="constant",
        weight_decay=0.0,
        clip_global_norm=None,
        precision=precision,
    )
    state = axft.init_finetune_step_state(optimizer, plan.trainable, rng_seed=0)
    step = axft.make_finetune_update_step(loss_fn, optimizer)

    @jax.jit
    def run(params, state, frozen):
        def body(carry, _):
            params, state, info = step(*carry, frozen)
            return (params, state), info.value

        return jax.lax.scan(body, (params, state), length=STEPS)

    (params, state), losses = run(plan.trainable, state, plan.frozen)
    return optimizer, params, state, losses


adam_sized_update = jax.tree.map(lambda p: jnp.full(p.shape, 1e-3), plan.trainable)
metrics = axft.low_precision_update_metrics(plan.trainable, adam_sized_update)
print(
    "Fraction of 1e-3 updates that round-to-nearest BF16 storage discards: "
    f"{float(metrics['below_half_spacing_fraction']):.2f}"
)

modes = {
    "nearest, no masters": axft.PrecisionConfig(master_params="never"),
    "float32 masters": axft.bf16_mixed_precision(),
    "split masters (24-bit)": axft.bf16_split_master_precision(
        stochastic_rounding=False
    ),
    "stochastic, no masters": axft.bf16_master_free_precision(),
}
for name, precision in modes.items():
    optimizer, params, state, losses = train(precision)
    print(f"{name:>22}: loss {float(losses[0]):.2e} -> {float(losses[-1]):.2e}")
    print(f"{'':>22}  {optimizer.report.precision}")

# The stochastic run's checkpoint carries its rounding stream and counters, so
# the resumed run continues exactly where it stopped.
limits = axft.ArrayCheckpointLimits(
    max_manifest_bytes=1_000_000,
    max_arrays=1_000,
    max_shards=2_000,
    max_array_bytes=1_000_000,
    max_total_bytes=10_000_000,
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "optimizer.axarr"
    saved = axft.make_step_state_checkpoint(
        optimizer, state, model_checkpoint_id="bf16-run"
    )
    axft.save_array_state_checkpoint(path, saved, limits=limits)
    template = axft.make_step_state_checkpoint(
        optimizer,
        axft.init_finetune_step_state(optimizer, plan.trainable),
        model_checkpoint_id="bf16-run",
    )
    loaded = axft.load_array_state_checkpoint(
        path,
        optimizer,
        template=template,
        model_checkpoint_id="bf16-run",
        applied_updates=int(state.counters.successful_update),
        limits=limits,
    )
    resumed = axft.step_state_from_checkpoint(loaded)
    step = jax.jit(axft.make_finetune_update_step(loss_fn, optimizer))
    expected, _, _ = step(params, state, plan.frozen)
    actual, _, _ = step(params, resumed, plan.frozen)
    print(
        "Resumed step matches the uninterrupted run:",
        bool(jnp.array_equal(actual["head"]["weight"], expected["head"]["weight"])),
    )
