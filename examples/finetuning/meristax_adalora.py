"""Build an Auxinax AdaLoRA rank controller for Meristax AdaLoRA modules."""

import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.finetune as mxft

import auxinax.finetune as axft

key = jax.random.PRNGKey(0)
model = eqx.nn.MLP(4, 2, 8, 2, key=key)
adalora_model = mxft.apply_adalora(
    model,
    mxft.AdaLoRAConfig(
        target=mxft.TargetSpec(predicate=mxft.is_linear),
        rank=4,
    ),
    key=jax.random.PRNGKey(1),
)

rank_groups = mxft.lora_rank_groups(adalora_model)
controller = axft.make_adalora_controller(
    rank_groups,
    total_steps=1_000,
    config=axft.AdaLoRAControllerConfig(
        initial_budget=4,
        target_budget=2,
        min_rank=1,
    ),
)
state = controller.init()

# User code supplies rank-importance scores from adapter statistics.
scores = jnp.ones((controller.group_count, controller.max_rank), dtype=jnp.float32)
state = controller.update(state, scores)
rank_pattern = controller.rank_pattern(state)
adalora_model = mxft.apply_lora_rank_pattern(adalora_model, rank_pattern)

print(controller.report())
print(controller.rank_report(state))
print(mxft.lora_rank_groups(adalora_model))
