"""Configure Auxinax ASAM from a Meristax training plan."""

import equinox as eqx
import jax
import meristax.training as mxt

import auxinax.training as axt

key = jax.random.PRNGKey(0)
model = eqx.nn.MLP(4, 2, 8, 2, key=key)
plan = mxt.prepare_training(
    model,
    trainable=mxt.TrainableSpec(mode="full"),
)

base = axt.adamw_from_plan(
    plan,
    total_steps=1_000,
    base_lr=1e-3,
    schedule="constant",
    weight_decay=0.01,
    clip_global_norm=None,
)

asam = axt.ASAMConfig(
    rho=0.5,
    eta=0.01,
)

print(axt.sam_cost_report(plan, asam))
print(base.report.group_table())
