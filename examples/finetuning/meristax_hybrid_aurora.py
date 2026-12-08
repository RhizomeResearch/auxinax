"""Compile Auxinax Aurora/Adam for an Meristax fine-tuning plan."""

import jax
import meristax.finetune as mxft
import meristax.vision.models as mxvm

import auxinax.finetune as axft

key = jax.random.PRNGKey(0)
model = mxvm.vit_tiny_patch16_224(num_classes=10, key=key)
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
