"""Compile Auxinax AdamW with low-precision state codecs for a Meristax plan."""

import jax
import meristax.training as mxt
import meristax.vision.models as mxvm

import auxinax
import auxinax.training as axt

key = jax.random.key(0)
model = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=key,
)
plan = mxt.prepare_training(
    model,
    trainable=mxt.TrainableSpec(mode="full"),
    labels=mxt.LLRDConfig(decay=0.75),
)

optim = axt.adamw8_from_plan(
    plan,
    total_steps=20_000,
    base_lr=5e-4,
    weight_decay=0.05,
    state_quantization=axt.StateQuantizationConfig(
        enabled=True,
        codec=auxinax.Blockwise8Codec(block_size=2048, min_size=4096),
    ),
)
opt_state = optim.init(plan.trainable)

print(optim.report.group_table())
summary = axt.optimizer_state_memory_summary(optim, opt_state)
print(
    {
        "optimizer_state_bytes": summary.total_bytes,
        "by_category": dict(summary.by_category),
    }
)
