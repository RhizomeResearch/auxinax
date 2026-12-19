"""Compile Auxinax Aurora/Adam for a Meristax fine-tuning plan."""

import jax
import meristax.finetune as mxft
import meristax.vision.models as mxvm

import auxinax.finetune as axft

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
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="head"),
)

optim = axft.hybrid_aurora_adam_from_plan(
    plan,
    total_steps=2_000,
    base_lr=1e-3,
    weight_decay=0.0,
    polar_ns_iters=6,
)
opt_state = optim.init(plan.trainable)
del opt_state

print(optim.report.group_table())
