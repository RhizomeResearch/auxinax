"""Migrate optimizer state from a linear probe to full fine-tuning."""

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

stage1 = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="head"),
)
stage1_optim = axft.adamw_from_plan(
    stage1,
    total_steps=1_000,
    base_lr=1e-3,
    schedule="constant",
    weight_decay=0.0,
    clip_global_norm=None,
)
stage1_state = stage1_optim.init(stage1.trainable)

stage2 = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)
stage2_optim = axft.adamw_from_plan(
    stage2,
    total_steps=20_000,
    base_lr=5e-4,
    schedule="warmup_cosine",
    weight_decay=0.05,
    clip_global_norm=1.0,
)

_, stage2_state, migration = axft.reconfigure_optimizer(
    old_plan=stage1,
    old_bundle=stage1_optim,
    old_state=stage1_state,
    new_plan=stage2,
    new_bundle=stage2_optim,
    state_policy="preserve_shared",
    counter_policy="restart_schedule",
)
del stage2_state

print(
    {
        "preserved_state_leaves": len(migration.preserved_state_leaves),
        "initialized_state_leaves": len(migration.initialized_state_leaves),
        "dropped_state_leaves": len(migration.dropped_state_leaves),
        "preserved_param_leaves": len(migration.preserved_param_leaves),
        "initialized_param_leaves": len(migration.initialized_param_leaves),
        "old_state_bytes": migration.old_state_bytes,
        "new_state_bytes": migration.new_state_bytes,
        "counter_policy": migration.counter_policy,
        "clock_behavior": dict(migration.clock_behavior),
    }
)
