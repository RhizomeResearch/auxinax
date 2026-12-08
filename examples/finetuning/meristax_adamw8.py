"""Compile Auxinax AdamW with blockwise 8-bit state for an Meristax plan."""

import jax
import meristax.finetune as mxft
import meristax.vision.models as mxvm

import auxinax.finetune as axft
from auxinax.optim.adam8 import tree_state_nbytes

key = jax.random.PRNGKey(0)
model = mxvm.vit_tiny_patch16_224(num_classes=10, key=key)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)

optim = axft.adamw8_from_plan(
    plan,
    total_steps=20_000,
    base_lr=5e-4,
    weight_decay=0.05,
    state_quantization=axft.StateQuantizationConfig(
        enabled=True,
        block_size=2048,
        min_size=4096,
    ),
)
opt_state = optim.init(plan.trainable)

print(optim.report.group_table())
print({"optimizer_state_bytes": tree_state_nbytes(opt_state)})
