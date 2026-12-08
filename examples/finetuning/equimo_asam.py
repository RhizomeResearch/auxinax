"""Configure Auxinax ASAM from an Equimo fine-tuning plan."""

import equimo.finetune as eqft
import equinox as eqx
import jax

import auxinax.finetune as axft

key = jax.random.PRNGKey(0)
model = eqx.nn.MLP(4, 2, 8, 2, key=key)
plan = eqft.prepare_finetune(
    model,
    trainable=eqft.TrainableSpec(mode="full"),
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
