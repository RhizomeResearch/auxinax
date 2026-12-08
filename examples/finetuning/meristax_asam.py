"""Configure Auxinax ASAM from an Meristax fine-tuning plan."""

import equinox as eqx
import jax
import meristax.finetune as mxft

import auxinax.finetune as axft

key = jax.random.PRNGKey(0)
model = eqx.nn.MLP(4, 2, 8, 2, key=key)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
)

base = axft.adamw_from_plan(
    plan,
    total_steps=1_000,
    base_lr=1e-3,
    schedule="constant",
    weight_decay=0.01,
    clip_global_norm=None,
)

asam = axft.ASAMConfig(
    rho=0.5,
    eta=0.01,
)

print(axft.sam_cost_report(plan, asam))
print(base.report.group_table())
