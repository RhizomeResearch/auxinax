"""Conservative optimizer-state migration for staged fine-tuning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import jax

from auxinax.optim.adam8 import QuantizedBlocks, tree_state_nbytes

from ._protocols import FineTunePlanProtocol
from ._state_tree import _format_tokens, _is_state_leaf, _path_leaves, _path_tokens
from .builders import compile_optimizer
from .config import SCHEMA_VERSION, OptimizerBundle

StatePolicy = Literal[
    "reset_all",
    "preserve_shared",
    "preserve_by_path_and_shape",
    "preserve_exact_group",
]
CounterPolicy = Literal[
    "restart_schedule",
    "continue_global_step",
    "continue_optimizer_step_with_new_schedule",
]
_CounterOwner = Literal[
    "optimizer_algorithm_schedule",
    "finite_guard",
    "accumulation",
    "averaging",
]


class _MigratedState(NamedTuple):
    state: Any
    preserved: tuple[str, ...]
    initialized: tuple[str, ...]
    dropped: tuple[str, ...]
    incompatible: tuple[str, ...]
    reset_params: tuple[str, ...]
    clocks: dict[str, str]


@dataclass(frozen=True)
class OptimizerMigrationReport:
    """Static report describing a conservative optimizer-state migration."""

    schema_version: int
    state_policy: StatePolicy
    counter_policy: CounterPolicy
    old_fingerprint: str
    new_fingerprint: str
    preserved_state_leaves: tuple[str, ...]
    initialized_state_leaves: tuple[str, ...]
    dropped_state_leaves: tuple[str, ...]
    incompatible_state_leaves: tuple[str, ...]
    preserved_param_leaves: tuple[str, ...]
    initialized_param_leaves: tuple[str, ...]
    dropped_param_leaves: tuple[str, ...]
    changed_group_leaves: tuple[str, ...]
    old_state_bytes: int
    new_state_bytes: int
    schedule_counter_behavior: str
    clock_behavior: Mapping[str, str] = field(default_factory=dict)
    reset_param_leaves: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_policy": self.state_policy,
            "counter_policy": self.counter_policy,
            "old_fingerprint": self.old_fingerprint,
            "new_fingerprint": self.new_fingerprint,
            "preserved_state_leaves": self.preserved_state_leaves,
            "initialized_state_leaves": self.initialized_state_leaves,
            "dropped_state_leaves": self.dropped_state_leaves,
            "incompatible_state_leaves": self.incompatible_state_leaves,
            "preserved_param_leaves": self.preserved_param_leaves,
            "initialized_param_leaves": self.initialized_param_leaves,
            "dropped_param_leaves": self.dropped_param_leaves,
            "changed_group_leaves": self.changed_group_leaves,
            "old_state_bytes": self.old_state_bytes,
            "new_state_bytes": self.new_state_bytes,
            "schedule_counter_behavior": self.schedule_counter_behavior,
            "clock_behavior": dict(self.clock_behavior),
            "reset_param_leaves": self.reset_param_leaves,
        }

    def to_state_transfer_report(self) -> StateTransferReport:
        """Return the 2026 state-transfer report view for this migration."""

        reset_ids = self.reset_param_leaves or (
            self.preserved_param_leaves if self.state_policy == "reset_all" else ()
        )
        reset = set(reset_ids)
        preserved_ids = tuple(p for p in self.preserved_param_leaves if p not in reset)
        converted_ids = tuple(p for p in self.changed_group_leaves if p not in reset)
        warnings = _transfer_warnings(self, reset_ids, converted_ids)
        exact = (
            self.old_fingerprint == self.new_fingerprint
            and not self.initialized_param_leaves
            and not self.dropped_param_leaves
            and not self.changed_group_leaves
            and not self.initialized_state_leaves
            and not self.dropped_state_leaves
            and not self.incompatible_state_leaves
            and not reset_ids
            and self.old_state_bytes == self.new_state_bytes
        )
        return StateTransferReport(
            schema_version=self.schema_version,
            exact=exact,
            preserved_ids=preserved_ids,
            converted_ids=converted_ids,
            reset_ids=reset_ids,
            dropped_ids=self.dropped_param_leaves,
            new_ids=self.initialized_param_leaves,
            counter_policy={
                "optimizer": self.counter_policy,
                "schedule": self.schedule_counter_behavior,
                "selected_policy": self.counter_policy,
                **self.clock_behavior,
            },
            source_state_bytes=self.old_state_bytes,
            target_state_bytes=self.new_state_bytes,
            warnings=warnings,
        )


@dataclass(frozen=True)
class StateTransferReport:
    """2026 staged optimizer-state transfer report."""

    schema_version: int
    exact: bool
    preserved_ids: tuple[str, ...]
    converted_ids: tuple[str, ...]
    reset_ids: tuple[str, ...]
    dropped_ids: tuple[str, ...]
    new_ids: tuple[str, ...]
    counter_policy: Mapping[str, str]
    source_state_bytes: int
    target_state_bytes: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "exact": self.exact,
            "preserved_ids": self.preserved_ids,
            "converted_ids": self.converted_ids,
            "reset_ids": self.reset_ids,
            "dropped_ids": self.dropped_ids,
            "new_ids": self.new_ids,
            "counter_policy": dict(self.counter_policy),
            "source_state_bytes": self.source_state_bytes,
            "target_state_bytes": self.target_state_bytes,
            "warnings": self.warnings,
        }


def reconfigure_optimizer(
    *,
    old_plan: FineTunePlanProtocol,
    old_bundle: OptimizerBundle,
    old_state: Any,
    new_plan: FineTunePlanProtocol,
    new_recipe: Any | None = None,
    new_bundle: OptimizerBundle | None = None,
    state_policy: StatePolicy = "preserve_shared",
    counter_policy: CounterPolicy = "restart_schedule",
    strict: bool = True,
    **compile_kwargs: Any,
) -> tuple[OptimizerBundle, Any, OptimizerMigrationReport]:
    """Compile a new bundle and migrate compatible optimizer state.

    The default policy preserves compatible shared moment leaves by parameter
    path and initializes newly trainable leaves. Clock handling is selected by
    ``counter_policy``. In particular,
    ``continue_optimizer_step_with_new_schedule`` preserves the optimizer's
    algorithm/schedule count, so the new schedule is evaluated at that continued
    optimizer step rather than at zero; wrapper-local clocks restart.
    """

    _validate_policy(state_policy, counter_policy)
    if new_bundle is None:
        new_bundle = compile_optimizer(new_plan, recipe=new_recipe, **compile_kwargs)
    new_state = new_bundle.init(new_plan.trainable)
    if strict:
        _validate_counter_paths(old_state)
        _validate_counter_paths(new_state)
    old_params = _param_records(old_plan)
    new_params = _param_records(new_plan)
    param_report = _param_report(old_params, new_params)
    if strict and param_report["incompatible"]:
        paths = ", ".join(param_report["incompatible"])
        raise ValueError(f"incompatible shared parameter leaves: {paths}")

    if state_policy == "reset_all":
        transfer = _MigratedState(
            new_state,
            (),
            _array_state_paths(new_state),
            _array_state_paths(old_state),
            (),
            tuple(sorted((*param_report["preserved"], *param_report["incompatible"]))),
            _clock_behavior("restart_schedule", {}),
        )
    else:
        transfer = _migrate_state_tree(
            old_state,
            new_state,
            state_policy=state_policy,
            counter_policy=counter_policy,
            old_layout=_StateLayout(old_bundle, old_params),
            new_layout=_StateLayout(new_bundle, new_params),
        )
        if strict and transfer.incompatible:
            paths = ", ".join(transfer.incompatible)
            raise ValueError(f"incompatible shared optimizer-state leaves: {paths}")

    report = OptimizerMigrationReport(
        schema_version=SCHEMA_VERSION,
        state_policy=state_policy,
        counter_policy=counter_policy,
        old_fingerprint=old_bundle.report.fingerprint,
        new_fingerprint=new_bundle.report.fingerprint,
        preserved_state_leaves=transfer.preserved,
        initialized_state_leaves=transfer.initialized,
        dropped_state_leaves=transfer.dropped,
        incompatible_state_leaves=transfer.incompatible,
        reset_param_leaves=transfer.reset_params,
        preserved_param_leaves=tuple(param_report["preserved"]),
        initialized_param_leaves=tuple(param_report["initialized"]),
        dropped_param_leaves=tuple(param_report["dropped"]),
        changed_group_leaves=tuple(param_report["changed_group"]),
        old_state_bytes=tree_state_nbytes(old_state),
        new_state_bytes=tree_state_nbytes(transfer.state),
        schedule_counter_behavior=_counter_behavior(counter_policy, state_policy),
        clock_behavior=transfer.clocks,
    )
    return new_bundle, transfer.state, report


def transfer_optimizer_state(
    *,
    old_plan: FineTunePlanProtocol,
    old_bundle: OptimizerBundle,
    old_state: Any,
    new_plan: FineTunePlanProtocol,
    new_recipe: Any | None = None,
    new_bundle: OptimizerBundle | None = None,
    state_policy: StatePolicy = "preserve_shared",
    counter_policy: CounterPolicy = "restart_schedule",
    strict: bool = True,
    **compile_kwargs: Any,
) -> tuple[OptimizerBundle, Any, StateTransferReport]:
    """Explicit 2026 staged optimizer-state transfer utility."""

    new_bundle, migrated_state, migration = reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_recipe=new_recipe,
        new_bundle=new_bundle,
        state_policy=state_policy,
        counter_policy=counter_policy,
        strict=strict,
        **compile_kwargs,
    )
    return new_bundle, migrated_state, migration.to_state_transfer_report()


_PARAM_FIELDS = frozenset(
    {
        "attr:mu",
        "attr:nu",
        "attr:Qs_preconditioners",
        "attr:Ls_lipschitz",
        "attr:v_row",
        "attr:v_col",
        "attr:v",
        "attr:ema",
        "attr:leaves",
    }
)


class _ParamRecord(NamedTuple):
    flat_index: int
    shape: tuple[int, ...]
    dtype: Any
    label: str
    physical_path: tuple[str, ...]


class _BufferOwner(NamedTuple):
    identity: tuple[str, ...]
    family: str
    group: str | None
    shape: tuple[int, ...]
    dtype: Any


class _StateLayout:
    """Resolve the parameter that owns a buffer in an initialized optimizer."""

    def __init__(self, bundle, records):
        self.bundle = bundle
        self.records = records
        self.physical = {r.physical_path: key for key, r in records.items()}
        self.indexed = {f"idx:{r.flat_index}": key for key, r in records.items()}
        self.groups = {g.source_label: g.optimizer for g in bundle.report.groups}

    def split_group(self, path):
        if "attr:inner_states" in path:
            i = path.index("attr:inner_states") + 1
            label = path[i].removeprefix("key:")
            if label in self.groups:
                return label, path[i + 1 :]
        return None, path

    def parameter_field(self, path, exact_group):
        group, local = self.split_group(path)
        family = self.groups.get(group, self.bundle.optimizer_config.name)
        for i, token in enumerate(local):
            # Dion nests a parameter-shaped matrix state in its inner partition.
            matrix_state = (
                family in ("dion", "dion2", "dion3")
                and token == "attr:inner_state"
                and i > 0
                and local[i - 1] == "key:matrix"
            )
            if token not in _PARAM_FIELDS and not matrix_state:
                continue
            tail = local[i + 1 :]
            indexed = (family in ("soap", "shampoo") and token == "attr:leaves") or (
                family in ("lora_fa", "lora_pro") and token in ("attr:mu", "attr:nu")
            )
            if indexed:
                identity = self.indexed.get(tail[0]) if tail else None
                length = 1
            else:
                for length in range(len(tail) + 1):
                    identity = self.physical.get(tail[:length])
                    if identity is not None:
                        break
                else:
                    continue
            if identity is not None:
                record = self.records[identity]
                label = record.label
                owner = _BufferOwner(
                    identity,
                    self.groups[label],
                    label if exact_group else None,
                    record.shape,
                    record.dtype,
                )
                return owner, (token, *tail[length:])
        return None

    def buffers(self, leaves, exact_group):
        buffers = {}
        for path, leaf in leaves.items():
            resolved = self.parameter_field(path, exact_group)
            if resolved is not None:
                owner, field = resolved
                fields = buffers.setdefault(owner, {})
                if field in fields:
                    raise ValueError(
                        f"Ambiguous optimizer state ownership at {_format_tokens(path)}."
                    )
                fields[field] = (path, leaf)
        return buffers


def _source_groups(old_layout, new_layout):
    origins: dict[str, set[str]] = {}
    for identity in old_layout.records.keys() & new_layout.records.keys():
        source = old_layout.records[identity].label
        dest = new_layout.records[identity].label
        if old_layout.groups[source] == new_layout.groups[dest]:
            origins.setdefault(dest, set()).add(source)
    return origins


def _shared_clock(path, sources, old):
    i = path.index("attr:inner_states") + 1
    first, *others = [
        (*path[:i], f"key:{source}", *path[i + 1 :]) for source in sorted(sources)
    ]
    if first not in old or any(
        p not in old or int(old[p]) != int(old[first]) for p in others
    ):
        return None
    return first


def _match_parameter_buffers(before, after, *, same_method, same_projection):
    migrated = {}
    incompatible = []
    owned = set()
    for owner, fields in after.items():
        paths = [path for path, _ in fields.values()]
        owned.update(paths)
        previous = before.get(owner)
        family = owner.family
        compatible_method = same_method or family in ("adamw", "adamw8")
        if family == "galore_adamw":
            # Basis and moment geometry encode the effective per-group rank.
            compatible_method = same_projection
        if previous is None or not compatible_method:
            continue
        # A basis, its statistics and its moments are one coordinate system.
        if fields.keys() != previous.keys() or not all(
            _compatible_leaf(previous[key][1], leaf)
            for key, (_, leaf) in fields.items()
        ):
            incompatible.extend(paths)
            continue
        migrated.update({path: previous[key][0] for key, (path, _) in fields.items()})

    return migrated, incompatible, owned


def _migrate_state_tree(
    old_state: Any,
    new_state: Any,
    *,
    state_policy: StatePolicy,
    counter_policy: CounterPolicy,
    old_layout: _StateLayout,
    new_layout: _StateLayout,
) -> _MigratedState:
    def storage(tree):
        return {
            _path_tokens(path): leaf
            for path, leaf in _path_leaves(tree)
            if _state_leaf_has_storage(leaf)
        }

    old, new = storage(old_state), storage(new_state)
    exact_group = state_policy == "preserve_exact_group"
    before = old_layout.buffers(old, exact_group)
    after = new_layout.buffers(new, exact_group)
    same_method = old_layout.bundle.method_config == new_layout.bundle.method_config
    origins = _source_groups(old_layout, new_layout)
    same_layout = (
        same_method
        and old_layout.groups == new_layout.groups
        and old_layout.records == new_layout.records
        and jax.tree.structure(old_state) == jax.tree.structure(new_state)
    )
    migrated, incompatible, owned = _match_parameter_buffers(
        before,
        after,
        same_method=same_method,
        same_projection=old_layout.bundle.method_config.get("projection")
        == new_layout.bundle.method_config.get("projection"),
    )

    same_window = (
        same_layout
        and old_layout.bundle.accumulation_config
        == new_layout.bundle.accumulation_config
    )
    keep_averages = (
        same_layout
        and _preserve_counter("averaging", counter_policy)
        and old_layout.bundle.ema_config == new_layout.bundle.ema_config
        and old_layout.bundle.swa_config == new_layout.bundle.swa_config
    )
    restart_groups = set()
    for path in new.keys() - owned:
        clock = _counter_owner(path)
        candidate = path
        if (clock == "accumulation" or "attr:acc_grads" in path) and (
            not same_window or not _preserve_counter("accumulation", counter_policy)
        ):
            continue
        if (
            clock == "averaging"
            or path[:1] in (("attr:ema_params",), ("attr:swa_params",))
        ) and not keep_averages:
            continue
        if path[-1:] in (
            ("attr:last_finite",),
            ("attr:threshold_reached",),
        ) and not _preserve_counter("finite_guard", counter_policy):
            continue
        if clock is not None:
            if not _preserve_counter(clock, counter_policy):
                continue
            group, _ = new_layout.split_group(path)
            if group is not None:
                sources = origins.get(group, set())
                if exact_group:
                    sources = sources & {group}
                if not sources:
                    continue
                candidate = _shared_clock(path, sources, old)
                if candidate is None:
                    restart_groups.add(group)
                    continue
            elif (
                clock == "optimizer_algorithm_schedule"
                and old_layout.bundle.optimizer_config.name
                != new_layout.bundle.optimizer_config.name
            ):
                continue
        elif not same_layout or "attr:corrections" in path:
            # Raw LoRA-FA corrections depend on frozen values in the new plan.
            continue
        if candidate in old:
            if _compatible_leaf(old[candidate], new[path]):
                migrated[path] = candidate
            else:
                incompatible.append(path)

    if restart_groups:
        # A merged group has one clock for all moments and basis refreshes.
        # Conflicting source clocks require a fresh state for the whole group.
        migrated = {
            p: source
            for p, source in migrated.items()
            if new_layout.split_group(p)[0] not in restart_groups
        }

    def place(value, target):
        sharding = getattr(target, "sharding", None)
        if sharding is None or getattr(value, "sharding", None) == sharding:
            return value
        return jax.device_put(value, sharding)

    def restore(path, target):
        source = migrated.get(_path_tokens(path))
        return target if source is None else jax.tree.map(place, old[source], target)

    result = jax.tree_util.tree_map_with_path(
        restore,
        new_state,
        is_leaf=_is_state_leaf,
    )

    def names(paths):
        return tuple(sorted(map(_format_tokens, paths)))

    reset_params = {
        owner.identity
        for owner, fields in after.items()
        if owner.identity in old_layout.records
        and not any(p in migrated for p, _ in fields.values())
    }
    clock_outcomes: dict[_CounterOwner, set[bool]] = {}
    for path in new.keys() - owned:
        if (clock := _counter_owner(path)) is not None:
            clock_outcomes.setdefault(clock, set()).add(path in migrated)
    return _MigratedState(
        result,
        names(migrated),
        names(new.keys() - migrated.keys()),
        names(old.keys() - set(migrated.values())),
        names(incompatible),
        names(reset_params),
        _clock_behavior(counter_policy, clock_outcomes),
    )


def _param_records(plan: FineTunePlanProtocol) -> dict[tuple[str, ...], _ParamRecord]:
    paths, structure = jax.tree_util.tree_flatten_with_path(
        plan.trainable, is_leaf=lambda x: x is None
    )
    records = {}
    for index, ((path, leaf), label, identity) in enumerate(
        zip(
            paths,
            structure.flatten_up_to(plan.labels),
            structure.flatten_up_to(plan.identities),
            strict=True,
        )
    ):
        if leaf is None:
            continue
        physical = _path_tokens(path)
        logical_id = getattr(identity, "logical_id", None)
        key = ("logical", str(logical_id)) if logical_id else physical
        records[key] = _ParamRecord(
            index, tuple(leaf.shape), leaf.dtype, label, physical
        )
    return records


def _param_report(
    old: Mapping[tuple[str, ...], _ParamRecord],
    new: Mapping[tuple[str, ...], _ParamRecord],
) -> dict[str, list[str]]:
    old_paths = set(old)
    new_paths = set(new)
    shared = sorted(old_paths & new_paths)
    report = {
        "preserved": [],
        "initialized": [_format_tokens(path) for path in sorted(new_paths - old_paths)],
        "dropped": [_format_tokens(path) for path in sorted(old_paths - new_paths)],
        "changed_group": [],
        "incompatible": [],
    }
    for path in shared:
        old_record = old[path]
        new_record = new[path]
        if (
            old_record.shape == new_record.shape
            and old_record.dtype == new_record.dtype
        ):
            report["preserved"].append(_format_tokens(path))
        else:
            report["incompatible"].append(_format_tokens(path))
        if old_record.label != new_record.label:
            report["changed_group"].append(_format_tokens(path))
    return report


def _array_state_paths(tree: Any) -> tuple[str, ...]:
    return tuple(
        sorted(
            _format_tokens(_path_tokens(path))
            for path, leaf in _path_leaves(tree)
            if _state_leaf_has_storage(leaf)
        )
    )


def _state_leaf_has_storage(leaf: Any) -> bool:
    return isinstance(leaf, QuantizedBlocks) or (
        hasattr(leaf, "shape") and hasattr(leaf, "dtype")
    )


def _compatible_leaf(old: Any, new: Any) -> bool:
    if isinstance(old, QuantizedBlocks) or isinstance(new, QuantizedBlocks):
        return (
            isinstance(old, QuantizedBlocks)
            and isinstance(new, QuantizedBlocks)
            and old.shape == new.shape
            and old.block_size == new.block_size
            and old.block_layout == new.block_layout
            and old.codebook_id == new.codebook_id
            and old.qmin == new.qmin
            and old.qmax == new.qmax
            and old.zero_point == new.zero_point
            and old.values.shape == new.values.shape
            and old.scales.shape == new.scales.shape
            and old.values.dtype == new.values.dtype
            and old.scales.dtype == new.scales.dtype
        )
    return (
        hasattr(old, "shape")
        and hasattr(new, "shape")
        and tuple(old.shape) == tuple(new.shape)
        and old.dtype == new.dtype
    )


def _counter_owner(tokens: tuple[str, ...]) -> _CounterOwner | None:
    if not tokens:
        return None
    field_name = tokens[-1]
    if field_name in {"attr:count", "attr:step_count"}:
        return "optimizer_algorithm_schedule"
    if field_name in {
        "attr:notfinite_count",
        "attr:total_notfinite",
        "attr:consecutive_nonfinite",
        "attr:total_nonfinite",
    }:
        return "finite_guard"
    if field_name in {"attr:mini_step", "attr:gradient_step"}:
        return "accumulation"
    if field_name in {"attr:ema_count", "attr:swa_count"}:
        return "averaging"
    if tokens == ("attr:step",):
        return "averaging"
    return None


def _looks_like_unknown_counter(tokens: tuple[str, ...]) -> bool:
    if not tokens or not tokens[-1].startswith("attr:"):
        return False
    field_name = tokens[-1].removeprefix("attr:")
    return field_name == "step" or field_name.endswith("_count")


def _validate_counter_paths(state: Any) -> None:
    for path, leaf in _path_leaves(state):
        if not _state_leaf_has_storage(leaf):
            continue
        tokens = _path_tokens(path)
        if _counter_owner(tokens) is None and _looks_like_unknown_counter(tokens):
            raise ValueError(
                "unclassified optimizer-state counter: " + _format_tokens(tokens)
            )


def _preserve_counter(owner: _CounterOwner, policy: CounterPolicy) -> bool:
    if policy == "continue_global_step":
        return True
    return (
        policy == "continue_optimizer_step_with_new_schedule"
        and owner == "optimizer_algorithm_schedule"
    )


def _clock_behavior(
    counter_policy: CounterPolicy,
    outcomes: dict[_CounterOwner, set[bool]],
) -> dict[str, str]:
    owners: tuple[_CounterOwner, ...] = (
        "optimizer_algorithm_schedule",
        "finite_guard",
        "accumulation",
        "averaging",
    )
    behavior = {}
    for owner in owners:
        observed = outcomes.get(owner, {_preserve_counter(owner, counter_policy)})
        if len(observed) > 1:
            behavior[owner] = "mixed"
        else:
            behavior[owner] = "preserved" if True in observed else "reset"
    return behavior


def _counter_behavior(
    counter_policy: CounterPolicy,
    state_policy: StatePolicy,
) -> str:
    if state_policy == "reset_all":
        return "all known clocks reset with all optimizer state"
    if counter_policy == "restart_schedule":
        return "all known clocks reset; stage schedule restarts at zero"
    if counter_policy == "continue_global_step":
        return "all compatible known clocks preserved"
    return (
        "optimizer algorithm/schedule clocks preserved; finite guard, accumulation, "
        "and averaging clocks reset; the new schedule is evaluated at the continued "
        "optimizer step"
    )


def _transfer_warnings(
    report: OptimizerMigrationReport,
    reset_ids: tuple[str, ...],
    converted_ids: tuple[str, ...],
) -> tuple[str, ...]:
    warnings: list[str] = []
    if converted_ids:
        warnings.append(
            "optimizer state was deliberately transferred across group or "
            "optimizer-state path changes."
        )
    if reset_ids:
        warnings.append("shared parameter optimizer state was reset by policy.")
    if report.initialized_param_leaves:
        warnings.append("new trainable parameters received freshly initialized state.")
    if report.dropped_param_leaves:
        warnings.append("optimizer state for removed trainable parameters was dropped.")
    if report.incompatible_state_leaves:
        warnings.append("incompatible optimizer-state leaves could not be preserved.")
    if report.counter_policy != "continue_global_step":
        warnings.append(report.schedule_counter_behavior)
    return tuple(dict.fromkeys(warnings))


def _validate_policy(state_policy: str, counter_policy: str) -> None:
    if state_policy not in {
        "reset_all",
        "preserve_shared",
        "preserve_by_path_and_shape",
        "preserve_exact_group",
    }:
        raise ValueError(f"unknown state_policy: {state_policy!r}.")
    if counter_policy not in {
        "restart_schedule",
        "continue_global_step",
        "continue_optimizer_step_with_new_schedule",
    }:
        raise ValueError(f"unknown counter_policy: {counter_policy!r}.")


__all__ = (
    "CounterPolicy",
    "OptimizerMigrationReport",
    "StatePolicy",
    "StateTransferReport",
    "reconfigure_optimizer",
    "transfer_optimizer_state",
)
