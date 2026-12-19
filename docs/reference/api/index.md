# Public API map

Use the installed package's annotations and docstrings for exact signatures. The
[3.x export snapshot](../../../tests/compat/public_api_v3.json) lists the supported names, grouped by import path.

| Import                 | Entry points                                                                 | Contract                                                                                                                           |
| ---------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `auxinax`              | `adamw`, `apply_updates`, `apply_updates_prefix`                             | [PyTree updates and rounding](../../concepts/low-precision.md)                                                                     |
| `auxinax.optim`        | `muon`, `dion`, `adam`                                                       | [Optimizer modules and routing](../../concepts/optimizer-routing.md)                                                               |
| `auxinax.schedules`    | `wsd_schedule`, `interval_schedule`, `schedule_free_eval_params`             | [Schedule clocks and evaluation](../../how-to/schedules.md)                                                                        |
| `auxinax.training`     | `compile_optimizer`, `adamw_from_plan`, `OptimizerRecipe`, `OptimizerBundle` | [Compile a validated plan](../../concepts/plans.md)                                                                                |
| `auxinax.training`     | `init_train_state`, `make_train_step`, `make_sam_train_step`, `TrainState`   | [Training state and RNG ownership](../../how-to/training-steps.md#the-composite-step)                                              |
| `auxinax.training`     | `save_array_state_checkpoint`, `load_array_state_checkpoint`                 | [Array storage](../../how-to/state-and-checkpoints.md#array-checkpoints)                                                           |
| `auxinax.integrations` | `meristax`, `lignax`                                                         | [Plan adapters](../../concepts/plans.md#meristax-convenience-functions) and [codecs](../../concepts/low-precision.md#state-codecs) |

Importing the base package leaves the integrations unloaded. To inspect what your environment actually provides, run
this in that environment.

```python
import inspect
import auxinax as ax

print(ax.__version__, inspect.signature(ax.adamw))
assert "learning_rate" in inspect.signature(ax.adamw).parameters
```

See [stability](../stability.md#stable-public-surface) for the scope of compatibility guarantees.
