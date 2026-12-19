"""Type-check the supported interface from a separate wheel consumer."""

from typing import assert_type

import optax

import auxinax as ax
import auxinax.training as axt

assert_type(ax.adamw(learning_rate=1e-3), optax.GradientTransformationExtraArgs)
assert_type(axt.bf16_mixed_precision(), axt.PrecisionConfig)
assert_type(axt.full_ft_adamw(total_steps=20), axt.OptimizerRecipe)
