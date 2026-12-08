import auxinax
from auxinax import schedules
from auxinax.optim.adam import scale_by_adam
from auxinax.optim.psgd import (
    GradClipMode,
    PreconditionerMode,
    precond_update_prob_schedule,
    scale_by_kron,
)
from auxinax.schedules.schedulefree import WeightingMode


def test_root_exports_direct_adam_and_kron_transforms():
    assert auxinax.scale_by_adam is scale_by_adam
    assert auxinax.scale_by_kron is scale_by_kron


def test_root_and_schedule_exports_public_config_helpers():
    assert auxinax.PreconditionerMode is PreconditionerMode
    assert auxinax.GradClipMode is GradClipMode
    assert auxinax.precond_update_prob_schedule is precond_update_prob_schedule
    assert auxinax.WeightingMode is WeightingMode
    assert schedules.PreconditionerMode is PreconditionerMode
    assert schedules.GradClipMode is GradClipMode
    assert schedules.precond_update_prob_schedule is precond_update_prob_schedule
    assert schedules.WeightingMode is WeightingMode
