"""Train Meristax AdaLoRA factors with a global rank budget and resumable EMAs."""

import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.finetune as mxft

import auxinax as ax
import auxinax.finetune as axft

model = mxft.apply_adalora(
    eqx.nn.MLP(4, 2, 8, 2, key=jax.random.key(0)),
    mxft.AdaLoRAConfig(target=mxft.TargetSpec(predicate=mxft.is_linear), rank=4),
    key=jax.random.key(1),
)
plan = mxft.prepare_finetune(
    model, trainable=mxft.TrainableSpec(mode="peft", method_name="adalora")
)
controller = axft.make_adalora_controller(
    mxft.lora_rank_groups(model),
    total_steps=12,
    config=axft.AdaLoRAControllerConfig(
        target_budget=5, t_init=2, t_final=3, allocation_interval=2
    ),
)
optimizer = axft.adamw_from_plan(plan, total_steps=12, schedule="constant")


def factors(tree):
    return {
        mxft.path_to_str(path): axft.AdaLoRATriplet(module.P, module.singular, module.Q)
        for path, module in mxft.iter_adalora_modules(tree)
    }


def loss(params, x):
    prediction = plan.combine(params)(x)
    return jnp.mean(
        prediction**2
    ) + controller.config.orthogonal_reg_weight * axft.adalora_orthogonality_loss(
        factors(params)
    )


params = plan.trainable
opt_state = optimizer.init(params)
rank_state = controller.init(factors(params))
for x in jax.random.normal(jax.random.key(2), (12, 4)):
    grads = eqx.filter_grad(loss)(params, x)
    delta, opt_state, status = optimizer.update_with_status(grads, opt_state, params)
    params = ax.apply_updates(params, delta, stochastic=False)
    rank_state = controller.update(
        rank_state, factors(params), factors(grads), applied=status.update_applied
    )
    if rank_state.mask_due:
        masked = mxft.apply_lora_rank_pattern(
            plan.combine(params), controller.rank_pattern(rank_state)
        )
        params = eqx.filter(masked, plan.trainable_mask)

print(controller.rank_report(rank_state))
