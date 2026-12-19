# Groups, schedules and gradient policy

A compiled optimizer bundle gives each plan group its own learning rate and weight decay, moves every rate along a
schedule, and clips, guards and accumulates gradients. This page is the reference for those settings: group resolution
and `GroupRule`, `ScheduleConfig` and its clocks, `GradientPolicy`, and accumulation.
[Choosing and switching optimizers](optimizers.md) covers the builders, recipes and `method=` configs they are passed
to.

## How a plan becomes parameter groups

A plan labels every trainable leaf, and each label names a group. Auxinax compiles one optimizer branch per group with
`effective_lr = base_lr × plan multiplier × rule multipliers`. The plan multiplier comes from the model side (layer-wise
learning-rate decay, for example); rule multipliers come from [group rules](#group-rules) and default to 1. The plan's
`weight_decay` flag is boolean: a decayed group gets the optimizer's global `weight_decay`, any other group gets 0.

The examples on this page use a tiny randomly initialized Vision Transformer, so they run offline on CPU, and a plan
that trains everything with layer-wise decay ([plans](../concepts/plans.md) explains the plan itself):

```python docs-test:requires=meristax,equinox
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax.finetune as axft
import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=4,
    key=jr.key(0),
)
labels = jnp.arange(16) % 4
images = jr.normal(jr.key(1), (16, 3, 16, 16)) + labels[:, None, None, None]


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


plan = mxft.prepare_finetune(
    model, trainable=mxft.TrainableSpec(mode="full"), labels=mxft.LLRDConfig(decay=0.75)
)
optim = axft.adamw_from_plan(plan, total_steps=20, base_lr=1e-3, weight_decay=0.05)

for row in optim.report.group_table():
    print(
        f"{row['label']:18s} lr={row['effective_lr']:.2e} wd={row['weight_decay']} params={row['params']}"
    )
```

```text
block_00_decay     lr=7.50e-04 wd=0.05 params=12288
block_00_no_decay  lr=7.50e-04 wd=0.0 params=416
block_01_decay     lr=1.00e-03 wd=0.05 params=12288
block_01_no_decay  lr=1.00e-03 wd=0.0 params=416
embed_decay        lr=5.63e-04 wd=0.05 params=6144
embed_no_decay     lr=5.63e-04 wd=0.0 params=352
head_decay         lr=1.00e-03 wd=0.05 params=128
head_no_decay      lr=1.00e-03 wd=0.0 params=4
norm_no_decay      lr=1.00e-03 wd=0.0 params=64
```

Block 0 trains at `1e-3 × 0.75`, the embeddings at `1e-3 × 0.75²`, and every `*_no_decay` group has zero decay. Read
this table before training; it is the cheapest check that the run does what you meant.

| To inspect                                                                 | Use                                                                 |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| A text summary: groups, state-size estimate, resolved precision            | `print(optim.report)`                                               |
| One row per group: label, optimizer, effective rate, decay, size, role     | `optim.report.group_table()`                                        |
| The same plus `base_lr`, both multipliers, tags, matched rules, leaf count | `optim.report.group_table(verbose=True)` or `report.policy_table()` |
| JSON-friendly rows from a tuple of compiled groups                         | `axft.preview_groups(optim.report.groups)`                          |
| Unmatched rules and other compile-time warnings                            | `optim.report.warnings`                                             |
| The whole resolved configuration, for a run log                            | `optim.manifest()`                                                  |

`optim.manifest()` records the resolved optimizer, schedule, clipping, accumulation and precision configs, the group
table and representative schedule values. [Optimizer checkpoints](state-and-checkpoints.md) store the same record and
compare it on restore. Groups hold labels, not parameter names: `plan.report.parameters` on the Meristax plan lists the
logical ID, path, label and depth of every selected parameter.

## Group rules

`axft.GroupRule` adjusts the groups a plan emits without touching the plan. Pass rules as `group_rules=` to any builder
or to `compile_optimizer`:

```python docs-test:requires=meristax,equinox
rules = (
    axft.GroupRule(role="head", lr_multiplier=10.0, name="fast_head"),
    axft.GroupRule(
        tag="block.0", weight_decay_value=0.1, name="first_block_decay", required=True
    ),
    axft.GroupRule(tag="layer_scale", lr_multiplier=0.1, name="slow_layer_scale"),
)
ruled = axft.adamw_from_plan(plan, total_steps=20, base_lr=1e-3, group_rules=rules)

for row in ruled.report.group_table(verbose=True):
    if row["matched_rules"]:
        print(
            f"{row['label']:18s} lr={row['effective_lr']:.2e} wd={row['weight_decay']} {row['matched_rules']}"
        )
print(ruled.report.warnings)
```

```text
block_00_decay     lr=7.50e-04 wd=0.1 ('first_block_decay',)
block_00_no_decay  lr=7.50e-04 wd=0.0 ('first_block_decay',)
head_decay         lr=1.00e-02 wd=0.05 ('fast_head',)
head_no_decay      lr=1.00e-02 wd=0.0 ('fast_head',)
("group rule 'slow_layer_scale' matched no groups.",)
```

The head trains ten times faster and block 0 decays at `0.1`. `block_00_no_decay` matched the decay rule but stayed at
zero: rules tune the decay of groups the plan decays and can never enable decay on a group the plan marks as no-decay
(biases, norms, layer scales, vectors, embeddings). The third rule matched nothing and is reported as a warning.

| Field                   | Default | Meaning                                                                                                          |
| ----------------------- | ------- | ---------------------------------------------------------------------------------------------------------------- |
| `label`                 | `None`  | Match the group whose label equals this value                                                                    |
| `label_prefix`          | `None`  | Match groups whose label starts with this value                                                                  |
| `role`                  | `None`  | Match groups whose role equals this value                                                                        |
| `tag`                   | `None`  | Match groups whose tags contain this value                                                                       |
| `terms_any`             | `()`    | Tuple of non-blank terms matched case-insensitively against role or tags; mutually exclusive with `role`/`tag`   |
| `min_depth`             | `None`  | Match groups whose depth is at least this value                                                                  |
| `max_depth`             | `None`  | Match groups whose depth is at most this value                                                                   |
| `lr_multiplier`         | `1.0`   | Multiplied into the group's learning rate; must be a finite positive non-`bool` number                           |
| `weight_decay`          | `None`  | `True` selects the optimizer's global coefficient, `False` selects zero                                          |
| `weight_decay_value`    | `None`  | An explicit non-negative coefficient; mutually exclusive with `weight_decay`                                     |
| `optimizer`             | `None`  | Optimizer family for the group, where the bundle supports the mix                                                |
| `freeze_after_steps`    | `None`  | Non-negative integer update count after which this group's updates and moments freeze (mutually exclusive)       |
| `freeze_after_fraction` | `None`  | Fraction of `schedule.total_updates` in `[0.0, 1.0]` resolved via `round(fraction * total_updates)`              |
| `priority`              | `0`     | Tie-breaker among matching rules that set decay, optimizer, or freeze horizon; the highest wins                  |
| `name`                  | `""`    | Shown in `matched_rules`; a named non-forbidden rule that matches nothing produces a warning                     |
| `required`              | `False` | Raise `ValueError` at compile time when no group with trainable leaves matches                                   |
| `forbidden`             | `False` | Raise `ValueError` at compile time if any active group matches; mutually exclusive with `required` and modifiers |

- **Matching.** A rule matches a group when every selector it sets matches; a rule with no selector matches every group.
  A depth bound never matches a group without a depth (head, embeddings, final norm). Rules see groups, not leaves, so
  `role` and `tag` depend on the metadata the plan producer attached to each group. Meristax sets a group's `role` to
  the role of its first leaf and its `tags` to the tags shared by all of its leaves: `block_00_decay` mixes attention
  and MLP weights and reports the role `attention.qkv`. Match such groups by `label`, `label_prefix` or a shared tag,
  and compare `plan.report.parameters` with `policy_table()` when the exact parameters matter.
- **Learning rate.** Every matching rule's `lr_multiplier` multiplies in, whatever its priority.
- **Weight decay, optimizer and freeze horizon.** Among matching rules that set the field, the highest `priority` wins.
  Rules that tie must agree (for `freeze_after_fraction`, after resolving against `schedule.total_updates`), otherwise
  compilation raises `ValueError` naming them. The report shows the resolved values as `weight_decay`, `optimizer`, and
  `freeze_after_steps` (and `preview_groups` emits `"freeze_after_steps"` on every row). Schedule-Free Adam with AdamC
  supports a single nonzero coefficient across Schedule-Free groups.
- **Required, forbidden, and unmatched rules.** `GroupRule(required=True, name="...")` rejects compilation when the
  selector is absent or matches only an empty group. `GroupRule(forbidden=True, name="...")` is the dual compile-time
  guard: it rejects any active group (`leaf_count > 0`) matching the selector, cannot be combined with `required=True`
  or any modifier field (`lr_multiplier != 1.0`, `weight_decay`, `weight_decay_value`, `optimizer`,
  `freeze_after_steps`, `freeze_after_fraction`), is never recorded in empty-group `matched_rules`, and never produces
  an unmatched-rule warning. Optional non-forbidden named rules that match nothing are listed in
  `optim.report.warnings`; unnamed ones stay silent.

The `optimizer` field keeps a group on another optimizer family. All 18 compiler families accept `optimizer="adamw"`
groups alongside their native optimizer (for example for heads or quantizer scales); AdamW bundles also accept
`"adamw8"` when 8-bit state is enabled. Paired `LoRA-FA` and `LoRA-Pro` adapter factors cannot be routed to `"adamw"` or
given mismatched `LoRA-Pro` freeze horizons (`ValueError`).

```python docs-test:requires=meristax,equinox
mixed = axft.compile_optimizer(
    plan,
    method=axft.GaLoreConfig(rank=2),
    total_steps=20,
    group_rules=(axft.GroupRule(role="head", optimizer="adamw", name="adamw_head"),),
)
print(
    {
        row["label"]: row["optimizer"]
        for row in mixed.report.group_table()
        if "head" in row["label"]
    }
)
```

```text
{'head_decay': 'adamw', 'head_no_decay': 'adamw'}
```

The resolution functions are public, for tooling that previews a configuration without building an optimizer:
`axft.matches_rule(group, rule)` tests one group, `axft.compile_groups(groups, optimizer, rules=())` returns the
resolved `CompiledGroup` tuple, `axft.unmatched_rule_warnings(groups, rules=())` returns the warning strings, and
`axft.preview_groups(compiled)` turns compiled groups into rows. `groups` is the `dict[str, PlanGroup]` from
`axft.validate_plan(plan).groups` ([plans](../concepts/plans.md)).

```python docs-test:requires=meristax,equinox
groups = axft.validate_plan(plan).groups
assert axft.matches_rule(groups["head_decay"], rules[0])
compiled = axft.compile_groups(groups, axft.OptimizerConfig(base_lr=1e-3), rules)
assert axft.preview_groups(compiled)[0]["matched_rules"] == ("first_block_decay",)
assert axft.unmatched_rule_warnings(groups, rules) == ruled.report.warnings
```

## Head and backbone rates

The most common rule set gives a new head a larger learning rate and its own decay while the pretrained backbone moves
slowly. `axft.head_backbone_adamw` is a recipe for it:

```python docs-test:requires=meristax,equinox
recipe = axft.head_backbone_adamw(
    total_steps=20,
    backbone_lr=1e-4,
    head_lr=1e-2,
    backbone_weight_decay=0.05,
    head_weight_decay=0.01,
)
discriminative = axft.compile_optimizer(plan, recipe=recipe)
rows = {row["label"]: row for row in discriminative.report.policy_table()}
print(rows["head_decay"]["effective_lr"], rows["head_decay"]["weight_decay"])
print(rows["block_01_decay"]["effective_lr"], rows["block_01_decay"]["weight_decay"])
```

```text
0.01 0.01
0.0001 0.05
```

The recipe sets `base_lr=backbone_lr` and the global decay to `backbone_weight_decay`, and adds one rule for
`role="head"` with `lr_multiplier=head_lr / backbone_lr` and `weight_decay_value=head_weight_decay`. Plan multipliers
still apply, so with layer-wise decay block 0 trains below `backbone_lr`. The other arguments and their defaults are
`backbone_weight_decay=0.05`, `head_weight_decay=0.01`, `no_decay_tags=axft.DEFAULT_NO_DECAY_TAGS`,
`no_decay_priority=1`, `eps=1e-6` and `total_steps=None` for the warmup-cosine schedule.

For a direct builder, `axft.discriminative_adamw_rules(...)` takes the same rate, decay and no-decay arguments and
returns `(base_lr, weight_decay, group_rules)`:

```python docs-test:requires=meristax,equinox
base_lr, weight_decay, head_rules = axft.discriminative_adamw_rules(
    backbone_lr=1e-4, head_lr=1e-2
)
direct = axft.adamw_from_plan(
    plan,
    total_steps=20,
    base_lr=base_lr,
    weight_decay=weight_decay,
    group_rules=head_rules,
)
```

Both also add `axft.no_decay_rules(tags=axft.DEFAULT_NO_DECAY_TAGS, *, priority=1)`: one zero-decay rule per tag, named
`no_decay:<tag>`. The default tags are `bias`, `norm`, `block.layer_scale`, `ssm`, `vector`, `embedding.position`,
`embedding.class_token`, `embedding.register_token`, `embedding.distillation_token` and `embedding.mask_token`. Meristax
plans already place these leaves in `*_no_decay` groups, so the rules matter for plans from other producers; on a
Meristax plan, tags the model does not have show up as harmless unmatched-rule warnings. Quantizer tags (`"quant.scale"`
and `"quant.zero_point"`) are intentionally omitted from `DEFAULT_NO_DECAY_TAGS` because they already default to zero
decay through specificity-gated routing below rather than `priority=1` rules, keeping `priority=0` quantizer-specific
overrides unshadowed.

Passing `group_rules=` together with a recipe replaces the recipe's rules. To add rules, concatenate:

```python docs-test:requires=meristax,equinox
extra = (
    axft.GroupRule(
        tag="block.0", lr_multiplier=0.5, name="slow_first_block", required=True
    ),
)
combined = axft.compile_optimizer(
    plan, recipe=recipe, group_rules=(*recipe.group_rules, *extra)
)
```

## Quantization-aware parameter routing and freeze horizons

Learned quantizer scales and zero-points routinely have 2D blockwise shapes such as `(out_features, in_features // 32)`,
which rank-based heuristics would otherwise orthogonalize, decay toward zero, compress into BF16/8-bit moments, sketch
with Flora, or perturb during SAM. Whenever a plan group's exact `role` or `tags` match `"quant.scale"` or
`"quant.zero_point"`, Auxinax protects it automatically across all 18 optimizer families:

- **Specificity-gated defaults:** The group defaults to `optimizer="adamw"` and `weight_decay=0.0` (using `adam_b1` on
  hybrids and non-averaging `"adamw"` under `ScheduleFreeConfig`). Broad rules such as
  `GroupRule(role="backbone", optimizer="muon_adam", weight_decay_value=0.05)` or mixed rules such as
  `GroupRule(terms_any=("backbone", "quant.scale"), ...)` still contribute `lr_multiplier` and freeze horizons, but are
  ignored for `optimizer` and `weight_decay` unless a quantizer-specific rule explicitly targets `"quant.scale"`,
  `"quant.zero_point"`, a `terms_any` tuple where **every** term is in `QUANT_PARAM_TERMS`, or the exact group `label`.
  `validate_plan` rejects any group that mixes quantizer parameters with `"quant.latent"` / `"latent_weight"`.
- **Forced FP32 moments:** Even under `PrecisionConfig(moment_dtype=jnp.bfloat16)`, `StateQuantizationConfig` codecs
  (`CompandedCodec`, `SplitCodec`, `Blockwise8Codec`, `LignaxQSpecCodec`), or `adamw8`, quantizer-parameter groups keep
  FP32 moments (`state_policy="adamw_fp32_moments"` in `group_table()`), while non-quantized groups keep their
  configured precision or codec.
- **Per-group freeze horizons:** Set `freeze_after_steps` or `freeze_after_fraction` on a `GroupRule` to freeze
  quantizer scales during cooldown while latent weights finish settling. When any group sets a freeze horizon, Auxinax
  inserts one pure-`jnp.where` outer freeze layer upstream of gradient clipping and the nonfinite guard—keeping
  single-graph compilation intact and isolating frozen-group gradients from clipping. Its clock follows
  `ScheduleConfig.step_counter` (`"optimizer"` or `"attempt"`).

```python
from types import SimpleNamespace

import jax
import jax.numpy as jnp

import auxinax.finetune as axft

qat_groups = {
    "latent_decay": axft.PlanGroup(
        "latent_decay",
        role="backbone",
        depth=0,
        lr_multiplier=1.0,
        weight_decay=True,
        tags=("backbone", "quant.latent"),
    ),
    "scale_no_decay": axft.PlanGroup(
        "scale_no_decay",
        role="quant.scale",
        depth=0,
        lr_multiplier=1.0,
        weight_decay=False,
        tags=("backbone", "quant.scale"),
    ),
}
qat_plan = SimpleNamespace(
    trainable={
        "w": jnp.ones((8, 8), dtype=jnp.float32),
        "scale": jnp.ones((8, 2), dtype=jnp.float32),
    },
    frozen={"w": None, "scale": None},
    labels={"w": "latent_decay", "scale": "scale_no_decay"},
    group_specs=qat_groups,
    identities={
        "w": SimpleNamespace(logical_id="layer.weight"),
        "scale": SimpleNamespace(logical_id="layer.quantizer.raw_scale"),
    },
)
qat_optim = axft.compile_optimizer(
    qat_plan,
    recipe=axft.full_ft_adamw(total_steps=4, base_lr=1e-3),
    method=axft.MuonConfig(ns_iters=2),
    precision=axft.PrecisionConfig(moment_dtype=jnp.bfloat16),
    group_rules=(
        axft.GroupRule(
            tag="quant.scale", freeze_after_fraction=0.5, name="freeze_scales"
        ),
    ),
)
for row in qat_optim.report.group_table():
    print(
        row["label"],
        row["optimizer"],
        row["weight_decay"],
        row["state_policy"],
        row["freeze_after_steps"],
    )

qat_params = qat_plan.trainable
qat_state = qat_optim.init(qat_params)
ones = jax.tree.map(jnp.ones_like, qat_params)
for step_idx in range(3):
    updates, qat_state = qat_optim.update(ones, qat_state, qat_params)
    if step_idx >= 2:
        assert bool(jnp.all(updates["scale"] == 0.0))
        assert bool(jnp.any(updates["w"] != 0.0))
    qat_params = qat_optim.apply_updates(qat_params, updates, stochastic=False)
```

```text
latent_decay muon_adam 0.05 bfloat16_moments None
scale_no_decay adamw 0.0 adamw_fp32_moments 2
```

## Schedules

Every builder takes `total_steps` and a `schedule`. The default is a linear warmup over the first 5% of the run followed
by cosine decay to 1% of the peak, and each group's schedule peaks at its own effective rate. Pass a kind by name, or an
`axft.ScheduleConfig` for anything else:

```python docs-test:requires=meristax,equinox
schedule = axft.ScheduleConfig(
    kind="warmup_cosine", total_steps=100, warmup_steps=10, end_lr_ratio=0.01
)
scheduled = axft.adamw_from_plan(plan, base_lr=1e-3, schedule=schedule)

for point in axft.preview_schedule(schedule, peak_lr=1e-3, steps=(0, 9, 10, 50, 99)):
    print(point.step, f"{point.value:.2e}")
```

```text
0 1.00e-04
9 1.00e-03
10 1.00e-03
50 5.83e-04
99 1.00e-05
```

`axft.preview_schedule(schedule_or_config, *, peak_lr=None, total_steps=None, steps=None)` returns `axft.SchedulePoint`
records (`step`, `value`). It takes a `ScheduleConfig` (then `peak_lr` is required) or any Optax schedule, and without
`steps` samples the start, 5%, the middle and the last update.
`axft.build_schedule(config, *, peak_lr, total_steps=None)` returns the Optax schedule itself. The counter starts at
zero for the first applied update and the last planned update uses index `total_updates - 1`, so one group's endpoints
are
`axft.preview_schedule(optim.schedule_config, peak_lr=group.effective_lr, steps=(0, optim.schedule_config.total_updates - 1))`.

| `kind`               | Shape                                                                                            |
| -------------------- | ------------------------------------------------------------------------------------------------ |
| `constant`           | The peak rate throughout; needs no `total_steps`                                                 |
| `warmup_cosine`      | Linear warmup, then cosine decay that reaches `end_lr_ratio × peak` on the last update (default) |
| `linear`             | Linear warmup, then linear decay to the floor                                                    |
| `polynomial`         | Linear warmup, then `(1 - progress) ** power` decay to the floor                                 |
| `cosine_annealing`   | Linear warmup, then PyTorch's `CosineAnnealingLR` (see the next section)                         |
| `wsd`                | Warmup, a stable phase at the peak, then decay over the last `decay_fraction` of the run         |
| `adafactor_relative` | Adafactor's relative step size, `peak × min(1, 100 / sqrt(count + 1))`; needs no `total_steps`   |

| Field                | Default           | Meaning                                                                      |
| -------------------- | ----------------- | ---------------------------------------------------------------------------- |
| `kind`               | `"warmup_cosine"` | One of the kinds above                                                       |
| `total_steps`        | `None`            | Run length in intervals; a builder's `total_steps` argument overrides it     |
| `warmup_steps`       | `None`            | Warmup length; overrides `warmup_fraction`                                   |
| `warmup_fraction`    | `0.05`            | Warmup length as a fraction of `total_steps`, rounded down                   |
| `decay_steps`        | `None`            | WSD decay length; overrides `decay_fraction`                                 |
| `decay_fraction`     | `0.10`            | WSD decay length as a fraction of `total_steps`                              |
| `end_lr_ratio`       | `0.01`            | Floor as a fraction of the peak                                              |
| `power`              | `1.0`             | Exponent for `polynomial`                                                    |
| `step_counter`       | `"optimizer"`     | The [clock](#schedule-clocks-and-skipped-attempts) that indexes the schedule |
| `warmup_shape`       | `"linear"`        | WSD only: `linear`, `cosine`, `power` or `exponential`                       |
| `decay_shape`        | `"linear"`        | WSD only: same choices                                                       |
| `warmup_power`       | `1.0`             | WSD only: exponent for `warmup_shape="power"`                                |
| `decay_power`        | `1.0`             | WSD only: exponent for `decay_shape="power"`                                 |
| `exponential_rate`   | `5.0`             | WSD only: curvature of the exponential shapes; nonzero                       |
| `steps_per_interval` | `1`               | Updates for which each value is held                                         |
| `t_max`              | `None`            | `cosine_annealing` only: annealing period in intervals                       |
| `after_end`          | `"clamp"`         | `cosine_annealing` only: `"clamp"` or `"cycle"`                              |

`config.total_updates` is `total_steps × steps_per_interval`, the run length in updates; the SWA start fraction,
`OptimizerReport.total_steps` and the default preview steps use it.

- **Warmup convention.** For `warmup_cosine`, `linear`, `polynomial` and `cosine_annealing`, warmup update `i` uses
  `peak × (i + 1) / warmup_steps`: step 0 starts at `peak / warmup_steps`, not at zero, and update `warmup_steps - 1`
  reaches the peak. With the default 5%, a 20-update run has a one-update warmup that is already at the peak.
- **Epoch counts.**
  `axft.ScheduleConfig.warmup_cosine_from_epochs(*, num_epochs, num_batches, warmup_epochs, end_lr_ratio=0.01, step_counter="optimizer")`
  converts epoch-based lengths: `total_steps = num_epochs × num_batches` and
  `warmup_steps = int(warmup_epochs × num_batches)`.
- **Defaults.** Recipes, `compile_optimizer` and every `*_from_plan` builder default to `"warmup_cosine"`, except
  `schedule_free_adam_from_plan`, which defaults to `"wsd"`. An explicit `ScheduleConfig` is always used and reported as
  given. Without a recipe, `compile_optimizer(plan, method=...)` defaults to `"constant"` (`"adafactor_relative"` for
  Adafactor), no clipping and a family-specific learning rate ([optimizers](optimizers.md)).
- **AdamW epsilon.** The fine-tuning AdamW builders and `OptimizerConfig` default to `eps=1e-6`, not the `1e-8` of Optax
  and PyTorch. Pass `eps=1e-8` when you mirror settings from those libraries.

`kind="wsd"` passes its fields to `ax.wsd_schedule` ([schedules](schedules.md) documents the core function). The shape
fields are ignored by the other kinds. Its slot counts differ from the convention above:

- Warmup covers counts `0` through `warmup_steps`, which is `warmup_steps + 1` slots at
  `(count + 1) / (warmup_steps + 1)`. A ramp of `w` slots that reaches the peak at count `w - 1` needs
  `warmup_steps=w - 1`.
- The first decay slot, count `total_steps - decay_steps`, is still at the peak, and the last slot reaches the floor. So
  `decay_steps=d` gives `d - 1` slots below the peak.
- A decay whose first slot is already below the peak needs `decay_steps=d + 1`.

## Cosine annealing and per-interval schedules

`ScheduleConfig(kind="cosine_annealing")` follows PyTorch's `CosineAnnealingLR` after the shared linear warmup:

```text
lr(i) = end_lr + (peak_lr - end_lr) * (1 + cos(pi * i / t_max)) / 2,   end_lr = end_lr_ratio * peak_lr
```

where `i` counts slots after warmup and `t_max` defaults to `total_steps - warmup_steps`. Unlike `warmup_cosine`, which
reaches `end_lr` on the run's last slot, this kind reaches it only at slot `t_max`, so with `t_max = total_steps` the
last slot is still at `(1 + cos(pi (t_max - 1) / t_max)) / 2` of the way from the floor to the peak. Warmup
(`warmup_steps` or `warmup_fraction`, default 5%) and `end_lr_ratio` (default 0.01) mean the same as for every other
kind. Set `t_max` to anneal over a period other than the run. `after_end="clamp"` (the default) holds `end_lr` after
`t_max`; `after_end="cycle"` keeps following the cosine back up, as PyTorch does. `t_max` and `after_end="cycle"` apply
only to this kind.

`steps_per_interval=k` (default 1) holds the learning rate for `k` counts of the schedule clock and applies to every
kind: the schedule is indexed by `count // k`, and `total_steps`, `warmup_steps`, `decay_steps` and `t_max` count
intervals. Set `k` to the number of updates per epoch to step a schedule once per epoch, as PyTorch training loops
usually do. The builders' `total_steps` argument fills `ScheduleConfig.total_steps` and therefore also counts intervals.
With a short last epoch (`drop_last=False`), pass the number of batches the loader yields per epoch,
`ceil(examples / batch_size)`.

To match a PyTorch run that uses `AdamW` with `CosineAnnealingLR(T_max=epochs)` stepped once per epoch, set the shared
warmup and floor defaults to zero, use PyTorch's epsilon, and turn off the clipping PyTorch does not do:

```python docs-test:requires=meristax,equinox
epochs, updates_per_epoch = 10, 5
torch_like = axft.adamw_from_plan(
    plan,
    base_lr=1e-3,
    weight_decay=5e-4,
    eps=1e-8,
    clip_global_norm=None,
    schedule=axft.ScheduleConfig(
        kind="cosine_annealing",
        total_steps=epochs,  # PyTorch's T_max
        steps_per_interval=updates_per_epoch,
        warmup_fraction=0.0,
        end_lr_ratio=0.0,  # PyTorch's eta_min / lr
    ),
)
config = torch_like.schedule_config
assert config.total_updates == 50
print(
    [
        round(point.value, 4)
        for point in axft.preview_schedule(config, peak_lr=1.0, steps=(0, 4, 5, 49))
    ]
)
```

```text
[1.0, 1.0, 0.9755, 0.0245]
```

The rate holds for the five updates of an epoch, and the last epoch is still above zero, as in PyTorch. Auxinax
evaluates PyTorch's closed form, which PyTorch's scheduler computes recursively, so values can differ from PyTorch's in
the last float bits. The float32 evaluation uses the equivalent `sin(pi * (1 - i / t_max) / 2) ** 2` form, which keeps
its relative accuracy in the last slots, where the factor is small.

The interval index divides whichever clock `step_counter` selects. Under `"attempt"`, a skipped or rejected attempt
still moves toward the next interval; with accumulation, one count is one optimizer window. `auxinax.schedules` exposes
the same building blocks for optimizers used without a plan: `cosine_annealing_schedule(...)` and
`interval_schedule(schedule, steps_per_interval)` ([schedules](schedules.md)).

## Schedule clocks and skipped attempts

`ScheduleConfig.step_counter` selects the clock that indexes the learning-rate schedule. Keep the default unless runs
that skip different batches must share one learning rate per attempt.

- `"optimizer"` (the default) counts applied updates. A rejected update, a discarded window, or a skipped batch leaves
  the schedule where it was.
- `"attempt"` counts update attempts. Every attempt consumes one schedule slot, whether its update is applied, rejected
  as nonfinite, or skipped, so fits that see empty batches at different attempts still share one learning rate per
  attempt and reach the schedule's last value at attempt `total_updates - 1`. With accumulation, one attempt is one
  optimizer window: microbatches inside a window do not move the clock, and a discarded window consumes one slot. Adam
  moments, Adam's bias-correction count, and weight decay still follow applied updates only.

The attempt clock is the optimizer state's existing schedule count, so it needs no new state and is saved and restored
with the optimizer state. `counters.schedule_step` reports it in `FineTuneStepState`. AdamW, 8-bit AdamW and the Muon,
NorMuon, Aurora, PRISM and Kron hybrids support it. Schedule-Free Adam, GaLore, APOLLO, Adafactor, Dion, Dion2, Dion3,
SOAP, Shampoo, LoRA-FA and LoRA-Pro read the learning rate from a count that other optimizer state shares, so they
accept only `"optimizer"` and raise `NotImplementedError` at compile time otherwise.

For a batch without training targets, call the step from `axft.make_skip_attempt_step(bundle)` instead of the update
step. It computes no loss or gradient and leaves parameters, optimizer moments, model state, loss scale, and RNG streams
unchanged. `counters.microstep` and `counters.attempted_update` advance and `counters.successful_update` does not; under
`"attempt"` the skip also consumes its schedule slot. The skip step requires `accumulation.steps=1`.

```python docs-test:requires=meristax,equinox
attempt_optim = axft.adamw_from_plan(
    plan,
    total_steps=20,
    base_lr=1e-3,
    schedule=axft.ScheduleConfig(step_counter="attempt"),
)


def stateful_loss(model, model_state, key, images, labels):
    return loss_fn(model, images, labels), model_state


update = eqx.filter_jit(axft.make_finetune_update_step(stateful_loss, attempt_optim))
skip = jax.jit(axft.make_skip_attempt_step(attempt_optim))

trainable, step_state = (
    plan.trainable,
    axft.init_finetune_step_state(attempt_optim, plan.trainable),
)
for has_targets in (True, False, True):
    if has_targets:
        trainable, step_state, info = update(
            trainable, step_state, plan.frozen, images, labels
        )
    else:
        step_state = skip(step_state)

counters = step_state.counters
print(
    int(counters.attempted_update),
    int(counters.successful_update),
    int(counters.schedule_step),
)
```

```text
3 2 3
```

[Training steps](training-steps.md) describes `make_finetune_update_step` and the counters. Under `"attempt"`,
`make_accumulating_loss_bundle_update_step` also consumes a slot for a window whose normalizer is zero or whose values
are nonfinite.

## Gradient policy

By default every `*_from_plan` builder and every recipe clips the global gradient norm at 1.0 and rejects nonfinite
updates. `axft.GradientPolicy` changes either; the builders' `clip_global_norm=` and `axis_name=` arguments are
shorthands for its fields:

```python docs-test:requires=meristax,equinox
no_clip = axft.adamw_from_plan(plan, total_steps=20, clip_global_norm=None)  # shorthand
unguarded = axft.adamw_from_plan(
    plan,
    total_steps=20,
    gradient_policy=axft.GradientPolicy(clip_global_norm=5.0, nonfinite="none"),
)
print(unguarded.gradient_policy.clip_global_norm, unguarded.gradient_policy.nonfinite)
```

```text
5.0 none
```

A shorthand left at its default defers to an explicit `gradient_policy`; one that disagrees with the policy raises
`ValueError`. `compile_optimizer` takes `gradient_policy=` only, and without a recipe
`compile_optimizer(plan, method=...)` defaults to `GradientPolicy(clip_global_norm=None)`.

| Field                       | Default  | Meaning                                                                                         |
| --------------------------- | -------- | ----------------------------------------------------------------------------------------------- |
| `clip_global_norm`          | `1.0`    | Maximum global norm over all trainable leaves; `None` disables clipping                         |
| `nonfinite`                 | `"skip"` | `"skip"` rejects nonfinite updates, `"none"` applies every update                               |
| `max_consecutive_nonfinite` | `1`      | Diagnostic threshold for the guard's `threshold_reached` flag; must be positive                 |
| `axis_name`                 | `None`   | Named mapped axis (or axes) that the norm and the finite decision reduce over                   |
| `partition_axis_names`      | `None`   | Axes that partition parameters; when set, the reduction uses these instead of `axis_name`       |
| `replicated_axis_names`     | `None`   | Axes that only replicate parameters; removed from `axis_name`, disjoint from the partition axes |

- **Clipping.** The norm is one number for the whole trainable tree, computed in float32, and gradients are scaled by
  `min(1, clip_global_norm / norm)` before the optimizer sees them. With accumulation, clipping applies to the window's
  accumulated gradient, not to each microbatch.
- **`nonfinite="skip"`.** A guard wraps the optimizer. A nonfinite gradient yields zero updates and leaves moments and
  counts untouched (the schedule too, under the default clock), whatever the threshold. The guard's state,
  `AlwaysSkipNonFiniteState`, records `consecutive_nonfinite`, `total_nonfinite`, `last_finite` and `threshold_reached`,
  which turns true after `max_consecutive_nonfinite` consecutive guard rejections. Loss-scaled and stateful steps also
  check the whole candidate. A rollback of that candidate restores the previous guard state, including its counters. Use
  the [step result](training-steps.md#when-an-update-is-rejected) to detect those rejections. Composite steps require
  this guard for accumulation.
- **`nonfinite="none"`.** No guard: `optim.update` and the standard steps apply every update, so that your loop can stop
  on a nonfinite loss instead. The composite steps still reject nonfinite gradients themselves.
- **`nonfinite="raise"`.** Rejected with `ValueError` when a bundle is compiled: a jitted Optax transformation cannot
  promise a Python exception.
- **Named axes.** The axis fields matter only inside `shard_map`, `pmap` or `vmap` programs whose parameters are split
  across a named axis: the norm then sums over the partitions, and every partition takes the same accept-or-reject
  decision. Leave them unset for replicated gradients. [Multi-device training](distributed.md) covers the choice.

## Gradient accumulation

To train with an effective batch larger than memory allows, pass `accumulation_steps=k`. Each call to the step is then
one microbatch: the optimizer averages `k` microbatch gradients and applies one update on the `k`-th call.

```python docs-test:requires=meristax,equinox
accumulating = axft.adamw_from_plan(
    plan, total_steps=5, base_lr=3e-3, accumulation_steps=4
)
micro_step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, accumulating))

trainable, opt_state = plan.trainable, accumulating.init(plan.trainable)
for index in range(8):  # two windows of four microbatches
    batch = slice(4 * (index % 4), 4 * (index % 4) + 4)
    trainable, opt_state, loss = micro_step(
        trainable, opt_state, images[batch], labels[batch]
    )

axft.validate_accumulation_complete(opt_state, accumulating.accumulation_config)
```

The schedule, the moments and weight decay advance once per window, so `total_steps` counts windows.
`accumulation_steps=k` is shorthand for `axft.AccumulationConfig(steps=k)`. The builders, `compile_optimizer` and
recipes take the full config as `accumulation=`; a builder given both raises `ValueError` unless they agree:

| Field                       | Default            | Meaning                                                                                |
| --------------------------- | ------------------ | -------------------------------------------------------------------------------------- |
| `steps`                     | `1`                | Microbatches per applied update                                                        |
| `normalization`             | `"examples"`       | `"none"` sums the microbatch gradients; every other value averages them                |
| `remainder`                 | `"error"`          | Only `"error"`: finish on a complete window                                            |
| `accumulate_dtype`          | `jnp.float32`      | Accumulator dtype; must equal `PrecisionConfig.accumulation_dtype`                     |
| `reduce_after_accumulation` | `True`             | Only `True`                                                                            |
| `finite_policy`             | `"discard_window"` | Only `"discard_window"`: a window that contains a nonfinite value is discarded         |
| `flora_rank`                | `None`             | Rank of the [Flora](#flora-compressed-accumulation) sketch; `None` accumulates densely |
| `flora_min_dim`             | `128`              | Shortest matrix side that is eligible for a sketch                                     |
| `flora_seed`                | `0`                | Seed of the projection sequence                                                        |

- **Normalization.** `normalization` accepts `"examples"`, `"tokens"`, `"pairs"`, `"pixels"`, `"custom"` and `"none"`.
  The compiled optimizer weights every microbatch equally: `"none"` sums the microbatch gradients and every other value
  takes their mean. That is exact when each microbatch loss is a mean over the same number of valid examples. When valid
  counts differ, use [weighted accumulation](#weighted-accumulation-with-lossbundle).
- **Finishing a run.** With `remainder="error"` there is no API that flushes or drops a partial window; the caller owns
  that lifecycle. Call `axft.validate_accumulation_complete(state, accumulation_config)` at the end of an epoch or run.
  It accepts a compiled optimizer state (including EMA/SWA wrappers), a `FineTuneStepState`, or an explicit
  `AccumulationState`, and raises `ValueError` with the pending and required microstep counts for an incomplete window.
  It does not apply, drop, or flush that window. Save an incomplete window in the optimizer checkpoint when you resume
  it later; validate completion only when training is meant to finish.
- **Tracking progress.** `optim.update_with_status` and the step helpers' `info.update_applied` tell accumulating calls,
  applied updates and discarded windows apart ([training steps](training-steps.md#writing-your-own-loop)).

### Flora compressed accumulation

A dense accumulator costs one gradient-sized buffer. Flora replaces it, for large matrices, with a low-rank sketch: set
`flora_rank` on a config with at least two steps.

```python docs-test:requires=meristax,equinox
full_ft = axft.full_ft_adamw(total_steps=5, base_lr=3e-3)
window = axft.AccumulationConfig(steps=4, flora_rank=4, flora_min_dim=16)
sketched = axft.compile_optimizer(plan, recipe=full_ft, accumulation=window)
dense = axft.compile_optimizer(
    plan, recipe=full_ft, accumulation=axft.AccumulationConfig(steps=4)
)


def accumulator_bytes(bundle):
    buffers = bundle.init(plan.trainable).acc_grads
    return sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(buffers))


print(accumulator_bytes(dense), accumulator_bytes(sketched))
```

```text
128400 42392
```

The step is used exactly as with dense accumulation. `flora_min_dim=16` is only there because the example matrices are
tiny; the default is 128.

Flora accumulates a one-sided Gaussian sketch of each eligible matrix in float32 and regenerates its projection at the
update boundary, where the dense gradient is reconstructed for the optimizer. Rank `r` stores `r × max(rows, columns)`
float32 elements per eligible matrix. A leaf is eligible when it is a real 2D matrix whose shorter side is at least
`flora_min_dim` and larger than the rank, with an aspect ratio of at most 16; vectors, complex leaves, small matrices,
very elongated matrices, and `"quant.scale"` / `"quant.zero_point"` leaves (tracked on
`OptimizerBundle.flora_exclude_mask`) keep dense FP32 buffers. For `LossBundle` accumulation, pass `bundle=optim` to
`axft.init_accumulation_state` so the same exclusion mask applies. `flora_seed` starts the projection sequence, and the
window stores the key of its projection, so a checkpoint taken mid-window reproduces it on resume. A successful or
discarded window starts a fresh projection. Flora requires float32 accumulation.

Reconstruction is approximate, and it costs memory at the boundary. In the two-GPU model-sharded
[benchmark](../../benchmarks/finetuning/README.md) (eight 2,048 by 2,048 float32 weights, four calls per update),
rank-eight Flora held 256.7 MiB of training state against 384.2 MiB for dense accumulation, but its reconstruction
raised XLA's temporary buffers from 132.0 to 208.4 MiB, so the combined estimate was higher (402.9 against 390.3 MiB).
Test the rank against both task loss and the compiled step's peak memory. [Research profiles](../research/profiles.md)
compares Flora with the [paper](https://arxiv.org/abs/2402.03293) and the
[authors' Optax accumulator](https://github.com/BorealisAI/flora-opt/blob/f329bbc1b6dd08f0d677d369f77ef8cfcae4fcef/flora_opt/optimizers/optax/__init__.py).

### Weighted accumulation with `LossBundle`

When microbatches hold different numbers of valid examples, tokens or pixels, the mean of microbatch means is not the
mean over the window. Return an `axft.LossBundle` (a loss *sum* and its *normalizer*) from the loss and use
`axft.make_accumulating_loss_bundle_update_step`: it sums gradient numerators across the window and divides by the
window's actual normalizer, which gives the declared global weighted mean. Compile the optimizer bundle with
`accumulation_steps=1` and pass the window config, with or without Flora, to the step. Its `info.update_applied` reports
the actual optimizer outcome, including overflow or finite-guard rejection.
[Training steps](training-steps.md#loss-bundles) has the contract and a runnable example.

## Supported configuration values

Auxinax rejects configuration values that have no runtime semantics instead of accepting and ignoring them. Unsupported
values raise `NotImplementedError` when their config object is constructed, including through `from_dict`. Serialized
field names and schema version 1 are unaffected.

| Field                                          | Supported                                                                                            | Unsupported                          |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `ScheduleConfig.kind`                          | `constant`, `warmup_cosine`, `cosine_annealing`, `wsd`, `linear`, `polynomial`, `adafactor_relative` | Other kinds                          |
| `ScheduleConfig.step_counter`                  | `optimizer`, `attempt`                                                                               | `micro`                              |
| `AccumulationConfig.remainder`                 | `error`                                                                                              | `drop`, `apply_with_true_normalizer` |
| `AccumulationConfig.reduce_after_accumulation` | `True`                                                                                               | `False`                              |
| `AccumulationConfig.finite_policy`             | `discard_window`                                                                                     | `error`                              |
| `PrecisionConfig.cast_back`                    | `nearest`                                                                                            | `stochastic`                         |
| `PrecisionConfig.update_compute_dtype`         | `float32`                                                                                            | Other dtypes                         |

`cast_back="nearest"` describes how float32 master parameters are cast back to the model dtype; the masters keep the
residual updates, so the cast needs no stochastic rounding. For BF16 parameter storage without float32 masters, set
`parameter_rounding="stochastic"` with `master_params="never"` (or `master_params="split"` for 24-bit split residuals).
[Precision policies](precision.md) describes the precision modes, the remaining `PrecisionConfig` validation, and which
step helpers honor each field.

## Related pages

- [Choosing and switching optimizers](optimizers.md) and [plans](../concepts/plans.md): what these settings are applied
  to.
- [Training steps](training-steps.md): step factories, update status and loss bundles.
- [Schedules](schedules.md): the core schedule functions and Schedule-Free wrappers.
- [Optimizer state and checkpoints](state-and-checkpoints.md): saving the schedule position and open windows.
