# Plans and the Plan Contract

A fine-tuning plan is the object Auxinax compiles: it says which arrays train, which are frozen, and how the trainable
ones are grouped. Meristax builds plans for you, and that is the usual path. This page explains what Auxinax reads from
a plan, how it validates one, and how to write a plan by hand when your model does not come from Meristax.

## With Meristax

`mxft.prepare_finetune` returns a `FineTunePlan`. Pass it to any Auxinax builder as it is:

```python docs-test:requires=meristax,equinox
import jax.random as jr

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
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)
optim = axft.adamw_from_plan(plan, total_steps=100)

for label, spec in sorted(plan.group_specs.items())[:3]:
    print(label, spec.role, spec.depth, spec.lr_multiplier, spec.weight_decay)
```

```text
block_00_decay weight 0 0.75 True
block_00_no_decay bias 0 0.75 False
block_01_decay weight 1 1.0 True
```

Meristax's choices arrive in Auxinax through the group specs:

- Each label becomes one optimizer group. Meristax names labels `<base>_decay` or `<base>_no_decay`, with bases such as
  `head`, `block_00`, `embed`, `lora_A` and `lora_B`.
- `lr_multiplier` carries layer-wise learning-rate decay. Auxinax multiplies it into the group's rate exactly once.
- `weight_decay` is a boolean. A decayed group gets the optimizer's `weight_decay` coefficient; a no-decay group gets
  zero, and no [group rule](../how-to/configuration.md) can turn decay back on for it.
- `role`, `depth` and `tags` are what group rules match on.

Meristax documents the model side: selectors, PEFT wrappers, LLRD and recipes such as `mxft.full_ft_llrd` and
`mxft.lpft`.

## What Auxinax reads

Auxinax never imports Meristax. It accepts any object with these attributes (`axft.FineTunePlanProtocol`):

| Attribute     | Content                                                                                                                                 |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `trainable`   | PyTree of the arrays to optimize, with `None` at every frozen position                                                                  |
| `frozen`      | The same tree structure, holding the frozen arrays and `None` at every trainable position                                               |
| `labels`      | The same structure, with a string group label at every trainable leaf and `None` elsewhere                                              |
| `identities`  | The same structure, with an object exposing a unique, non-empty `logical_id` string at every trainable leaf                             |
| `group_specs` | Mapping from label to a group spec (`axft.GroupSpecProtocol`) with `label`, `role`, `depth`, `lr_multiplier`, `weight_decay` and `tags` |

Two optional members are used when present:

- `combine(trainable)` returns the full model for the `make_plan_*` factories and the unpacked stateful and SAM helpers
  (`axft.CombinableFineTunePlanProtocol`). The composite steps combine the complementary `trainable` and `frozen` trees
  supplied on each call.
- `model_state` and `lineage` are hashed into reports and fingerprints.

The logical ID is the stable name of a parameter. Optimizer checkpoints and stage transitions match state to parameters
by logical ID, so IDs must stay the same when a model is rebuilt, and must be unique across the plan. Identities may
also carry `alias_group`, `layout` and `sharding_fingerprint`, which are included in the fingerprint.

## Validation

Every builder calls `axft.validate_plan` first. Call it yourself to check a plan without compiling anything:

```python docs-test:requires=meristax,equinox
normalized = axft.validate_plan(plan)
print(len(normalized.groups), "groups")
print(normalized.fingerprint == optim.report.fingerprint)
```

It raises `ValueError` when:

- the four trees do not have the same structure;
- a leaf is non-`None` in both `trainable` and `frozen`;
- a trainable leaf is not an inexact (floating or complex) array;
- a trainable leaf has no label, a non-string label, the label `"frozen"`, or a label missing from `group_specs`;
- a trainable leaf has no identity, an empty `logical_id`, or a `logical_id` already used by another leaf;
- `group_specs` lists a label no leaf uses (pass `allow_empty_groups=True` to permit that).

The result is an `axft.NormalizedPlan` with the validated trees, normalized `groups` (`axft.PlanGroup`, including
parameter and byte counts), a structural `fingerprint`, a `logical_id_table_hash`, and `warnings`.

`axft.plan_fingerprint(trainable, labels, groups, *, identities, lineage)` computes the fingerprint on its own. It
hashes tree structure, shapes, dtypes, labels, logical IDs and groups, never parameter values, so it identifies the
*shape* of a fine-tuning run. Checkpoints record it and refuse to restore into a different plan
([format](../how-to/state-and-checkpoints.md#fingerprint-format-v1)).

### Two names that exist in both libraries

| Name            | `meristax.finetune`                                                         | `auxinax.finetune`                                                                                 |
| --------------- | --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `validate_plan` | Recomputes the plan report and checks Meristax's `sha256:` plan fingerprint | Checks the structural contract above and returns a `NormalizedPlan` with Auxinax's own fingerprint |
| `StatePolicy`   | Dataclass describing model-state semantics, stored as `plan.state_policy`   | Literal naming how optimizer state moves between stages (`"preserve_shared"`, `"reset_all"`, ...)  |

The two fingerprints use different algorithms and are not interchangeable. Keep the `mxft.` and `axft.` prefixes.

## Writing a plan by hand

Any Equinox model, or a plain dictionary of arrays, can be fine-tuned with a small plan class. This one trains a head
and a backbone projection, freezes an embedding table, and gives the backbone a lower rate:

```python
from dataclasses import dataclass

import jax
import jax.numpy as jnp

import auxinax.finetune as axft


@dataclass(frozen=True)
class Identity:
    logical_id: str


@dataclass(frozen=True)
class Group:
    label: str
    role: str
    depth: int | None = None
    lr_multiplier: float = 1.0
    weight_decay: bool = True
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    trainable: dict
    frozen: dict
    labels: dict
    identities: dict
    group_specs: dict

    def combine(self, trainable):
        return jax.tree.map(
            lambda trained, frozen: frozen if trained is None else trained,
            trainable,
            self.frozen,
            is_leaf=lambda leaf: leaf is None,
        )


params = {
    "embed": jnp.eye(10, 8),
    "proj": {"w": jnp.eye(8), "b": jnp.zeros((8,))},
    "head": {"w": jnp.zeros((2, 8)), "b": jnp.zeros((2,))},
}
labels = {
    "embed": None,
    "proj": {"w": "backbone_decay", "b": "backbone_no_decay"},
    "head": {"w": "head_decay", "b": "head_no_decay"},
}


def path_name(path):
    return ".".join(str(key.key) for key in path)


hand_plan = Plan(
    trainable=jax.tree.map(
        lambda p, label: None if label is None else p,
        params,
        labels,
        is_leaf=lambda x: x is None,
    ),
    frozen=jax.tree.map(
        lambda p, label: p if label is None else None,
        params,
        labels,
        is_leaf=lambda x: x is None,
    ),
    labels=labels,
    identities=jax.tree_util.tree_map_with_path(
        lambda path, p, label: None if label is None else Identity(path_name(path)),
        params,
        labels,
        is_leaf=lambda x: x is None,
    ),
    group_specs={
        "backbone_decay": Group(
            "backbone_decay",
            role="weight",
            depth=0,
            lr_multiplier=0.1,
            tags=("backbone",),
        ),
        "backbone_no_decay": Group(
            "backbone_no_decay",
            role="bias",
            depth=0,
            lr_multiplier=0.1,
            weight_decay=False,
        ),
        "head_decay": Group("head_decay", role="head"),
        "head_no_decay": Group("head_no_decay", role="head", weight_decay=False),
    },
)

hand_optim = axft.adamw_from_plan(hand_plan, total_steps=20, base_lr=1e-2)
for row in hand_optim.report.group_table():
    print(f"{row['label']:18s} lr={row['effective_lr']:.0e} wd={row['weight_decay']}")
```

```text
backbone_decay     lr=1e-03 wd=0.05
backbone_no_decay  lr=1e-03 wd=0.0
head_decay         lr=1e-02 wd=0.05
head_no_decay      lr=1e-02 wd=0.0
```

Because the plan has `combine`, the plan-aware step works on it unchanged:

```python
inputs = jnp.arange(4) % 10
targets = jnp.array([0, 1, 0, 1])


def hand_loss(model, inputs, targets):
    hidden = jnp.tanh(
        model["embed"][inputs] @ model["proj"]["w"].T + model["proj"]["b"]
    )
    logits = hidden @ model["head"]["w"].T + model["head"]["b"]
    log_probs = jax.nn.log_softmax(logits)
    return -jnp.mean(log_probs[jnp.arange(targets.shape[0]), targets])


step = jax.jit(axft.make_plan_update_step(hand_plan, hand_loss, hand_optim))
trainable, opt_state = hand_plan.trainable, hand_optim.init(hand_plan.trainable)
first = None
for _ in range(20):
    trainable, opt_state, loss = step(trainable, opt_state, inputs, targets)
    first = float(loss) if first is None else first
print(f"loss {first:.3f} -> {float(loss):.3f}")
assert float(loss) < first
```

Everything else in the fine-tuning guides (method switching, EMA, precision policies, checkpoints) works on a
hand-written plan the same way.

## Meristax convenience functions

`auxinax.integrations.meristax` holds thin helpers for code that wants the Meristax pairing to be explicit. Importing
the module does not import Meristax; only `adapter_method_from_plan` needs it, when called.

| Function                                              | Does                                                                                                                             |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `from_meristax_plan(plan, **kwargs)`                  | Checks the plan attributes, then calls `compile_optimizer`                                                                       |
| `adamw_from_meristax_plan(plan, **kwargs)`            | Checks the plan attributes, then calls `adamw_from_plan`                                                                         |
| `make_meristax_update_step(plan, loss_fn, optimizer)` | Requires `combine`, then calls `make_plan_update_step`                                                                           |
| `transition_lpft_stage(plan, **kwargs)`               | Compiles the optimizer for the next LP-FT stage; same as `from_meristax_plan`                                                    |
| `adapter_method_from_plan(plan, "lora_pro")`          | Reads the plan's LoRA modules and returns a `LoRAProConfig` (or `LoRAFAConfig` for `"lora_fa"`) with the adapter pairs filled in |

`adapter_method_from_plan` is the one with no plain equivalent: LoRA-Pro and LoRA-FA need to know which `A` and `B`
leaves belong together and each adapter's scale, and Meristax knows that ([adapter fine-tuning](../how-to/adapters.md)).

## Pitfalls

- **Logical IDs that depend on construction order.** If IDs change between runs, checkpoints stop restoring. Derive them
  from parameter paths, as Meristax does.
- **A label Auxinax should ignore.** Frozen leaves must be `None` in `trainable` and unlabeled, not labeled `"frozen"`.
- **Rules that match nothing.** Tag-based group rules depend on the tags the plan put on each group. Inspect
  `optim.report.group_table(verbose=True)` when a rule seems to have no effect, and use `GroupRule(required=True)` for
  rules that must match.
- **Re-enabling weight decay.** A group whose spec says `weight_decay=False` never decays. Change the plan, not the
  optimizer.

## Related pages

- [Fine-tuning overview](fine-tuning.md) and [tutorial](../tutorials/lora.md).
- [Groups, schedules and gradient policy](../how-to/configuration.md): turning groups into rates and decay.
- [Optimizer state and checkpoints](../how-to/state-and-checkpoints.md): how fingerprints and logical IDs protect a
  resume.
