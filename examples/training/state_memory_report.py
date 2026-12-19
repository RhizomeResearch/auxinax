"""Print measured optimizer-state memory diagnostics for a training bundle."""

import jax
import meristax.training as mxt
import meristax.vision.models as mxvm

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
    trainable=mxt.TrainableSpec(mode="head"),
)

optim = axt.hybrid_kron_adam_from_plan(
    plan,
    total_steps=2_000,
    schedule="constant",
    weight_decay=0.0,
    clip_global_norm=None,
)
state = optim.init(plan.trainable)
summary = axt.optimizer_state_memory_summary(optim, state)

print(
    {
        "total_bytes": summary.total_bytes,
        "estimated_state_bytes": summary.estimated_state_bytes,
        "by_category": summary.by_category,
        "preconditioner_factors": [
            factor.to_dict() for factor in summary.preconditioner_factors[:4]
        ],
    }
)
