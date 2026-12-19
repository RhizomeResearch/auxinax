"""Type-check the supported interface from a separate wheel consumer."""

from typing import assert_type

import optax

import auxinax as ax
import auxinax.finetune as axft

assert_type(ax.adamw(learning_rate=1e-3), optax.GradientTransformationExtraArgs)
assert_type(axft.bf16_mixed_precision(), axft.PrecisionConfig)
assert_type(axft.full_ft_adamw(total_steps=20), axft.FineTuneOptimizerRecipe)
