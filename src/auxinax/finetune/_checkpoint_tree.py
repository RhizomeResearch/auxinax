"""Describe checkpoint trees without serializing Python object constructors."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import numpy as np

# Registered as PyTrees in 1.3.0 so step state works under JIT. Describe them by
# field, as earlier releases did, so their checkpoints keep matching.
_FIELD_SCHEMA_DATACLASSES = frozenset(
    {
        "auxinax.finetune.config.RNGStreams",
        "auxinax.finetune.config.StepCounters",
    }
)

# Optional checkpoint components whose presence the manifest records.
OPTIONAL_COMPONENTS = (
    "master_params",
    "accumulation",
    "model_state",
    "loss_scale",
    "rng",
    "counters",
    "adalora_state",
)


def checkpoint_parts(checkpoint: Any) -> dict[str, Any]:
    """Return the mutable components stored by an optimizer checkpoint."""
    # Keep the schema of checkpoints without a rank controller compatible with 2.x.
    return {
        name: getattr(checkpoint, name)
        for name in ("state", *OPTIONAL_COMPONENTS)
        if name != "adalora_state" or checkpoint.adalora_state is not None
    }


def describe_tree(value: Any) -> tuple[dict[str, Any], list[Any]]:
    """Describe supported containers and array leaves in deterministic order."""
    leaves: list[Any] = []

    def visit(node: Any, depth: int) -> dict[str, Any]:
        if depth > 64:
            raise ValueError("checkpoint tree exceeds maximum depth (64).")
        # Shape-only leaves describe restore targets without allocating them.
        if isinstance(node, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)):
            dtype = node.dtype
            if (
                not jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key)
                and np.dtype(dtype).hasobject
            ):
                raise TypeError(
                    "object arrays cannot be saved in optimizer checkpoints."
                )
            index = len(leaves)
            leaves.append(node)
            return {
                "kind": "array",
                "index": index,
                "shape": list(node.shape),
                "dtype": str(dtype),
                "scope": _array_scope(node),
            }
        if node is None:
            return {"kind": "none"}
        if type(node) in (bool, int, float, str):
            if isinstance(node, float) and not math.isfinite(node):
                raise ValueError("nonfinite Python checkpoint scalar is unsupported.")
            return {"kind": "scalar", "type": type(node).__name__, "value": node}
        if type(node) is dict:
            keys = sorted(node, key=lambda key: (type(key).__name__, str(key)))
            if any(type(key) not in (str, int) for key in keys):
                raise TypeError(
                    "checkpoint dictionaries require string or integer keys."
                )
            return {
                "kind": "dict",
                "keys": keys,
                "children": [visit(node[key], depth + 1) for key in keys],
            }
        if isinstance(node, tuple) and hasattr(node, "_fields"):
            return {
                "kind": "namedtuple",
                "type": _type_name(node),
                "fields": list(node._fields),
                "children": [visit(child, depth + 1) for child in node],
            }
        if type(node) in (tuple, list):
            return {
                "kind": type(node).__name__,
                "children": [visit(child, depth + 1) for child in node],
            }
        if callable(getattr(node, "tree_flatten", None)):
            children, _ = node.tree_flatten()
            return {
                "kind": "pytree",
                "type": _type_name(node),
                "children": [visit(child, depth + 1) for child in children],
            }
        if (
            not isinstance(node, type)
            and _type_name(node) not in _FIELD_SCHEMA_DATACLASSES
        ):
            flattened, definition = jax.tree_util.tree_flatten(node)
            if definition.node_data() is not None:
                return {
                    "kind": "registered_pytree",
                    "type": _type_name(node),
                    "children": [visit(child, depth + 1) for child in flattened],
                }
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            fields = [field.name for field in dataclasses.fields(node)]
            return {
                "kind": "dataclass",
                "type": _type_name(node),
                "fields": fields,
                "children": [visit(getattr(node, name), depth + 1) for name in fields],
            }
        raise TypeError(f"unsupported checkpoint node: {_type_name(node)}.")

    return visit(value, 0), leaves


_SCALAR_SCHEMA_TYPES: dict[str, type] = {
    "bool": bool,
    "int": int,
    "float": float,
    "str": str,
}


def _is_valid_zero_array_schema(node: Any, depth: int = 0) -> bool:
    if depth > 64 or not isinstance(node, dict):
        return False
    kind = node.get("kind")
    keys = set(node.keys())
    if kind == "none":
        return keys == {"kind"}
    if kind == "scalar":
        if keys != {"kind", "type", "value"}:
            return False
        scalar_type_name = node["type"]
        expected_type = _SCALAR_SCHEMA_TYPES.get(scalar_type_name)
        if expected_type is None or type(node["value"]) is not expected_type:
            return False
        return not (scalar_type_name == "float" and not math.isfinite(node["value"]))
    if kind == "dict":
        if keys != {"kind", "keys", "children"}:
            return False
        dict_keys = node["keys"]
        children = node["children"]
        if (
            not isinstance(dict_keys, list)
            or not isinstance(children, list)
            or len(dict_keys) != len(children)
            or any(type(k) not in (str, int) for k in dict_keys)
            or len(set(dict_keys)) != len(dict_keys)
        ):
            return False
        return all(_is_valid_zero_array_schema(child, depth + 1) for child in children)
    if kind in ("namedtuple", "dataclass"):
        if keys != {"kind", "type", "fields", "children"}:
            return False
        fields = node["fields"]
        children = node["children"]
        if (
            not isinstance(node["type"], str)
            or not isinstance(fields, list)
            or not isinstance(children, list)
            or len(fields) != len(children)
            or any(type(f) is not str for f in fields)
            or len(set(fields)) != len(fields)
        ):
            return False
        return all(_is_valid_zero_array_schema(child, depth + 1) for child in children)
    if kind in ("tuple", "list"):
        if keys != {"kind", "children"} or not isinstance(node["children"], list):
            return False
        return all(
            _is_valid_zero_array_schema(child, depth + 1) for child in node["children"]
        )
    if kind in ("pytree", "registered_pytree"):
        if (
            keys != {"kind", "type", "children"}
            or not isinstance(node["type"], str)
            or not isinstance(node["children"], list)
        ):
            return False
        return all(
            _is_valid_zero_array_schema(child, depth + 1) for child in node["children"]
        )
    return False


def _matches_zero_array_dataclass_pair(
    actual: dict[str, Any], expected: dict[str, Any]
) -> bool:
    for reg_node, dc_node in ((actual, expected), (expected, actual)):
        if (
            reg_node.get("kind") == "registered_pytree"
            and dc_node.get("kind") == "dataclass"
            and set(reg_node.keys()) == {"kind", "type", "children"}
            and isinstance(reg_node["type"], str)
            and reg_node["children"] == []
            and set(dc_node.keys()) == {"kind", "type", "fields", "children"}
            and dc_node["type"] == reg_node["type"]
            and _is_valid_zero_array_schema(dc_node, depth=0)
        ):
            return True
    return False


def match_tree_schema(actual: Any, expected: Any, *, path: str = "checkpoint") -> None:
    """Validate an encoded tree against a trusted local tree descriptor."""
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        raise TypeError(f"{path} has malformed state schema.")
    if _matches_zero_array_dataclass_pair(actual, expected):
        return
    if actual.keys() != expected.keys():
        raise ValueError(f"{path} state schema fields mismatch.")
    # Scalar values come from the checkpoint and array placement from the restore
    # template; children are matched recursively.
    if any(
        actual[key] != expected[key]
        for key in expected.keys() - {"value", "scope", "children"}
    ):
        raise ValueError(f"{path} state schema mismatch.")
    if "children" in expected:
        actual_children = actual.get("children")
        expected_children = expected["children"]
        if not isinstance(actual_children, list) or len(actual_children) != len(
            expected_children
        ):
            raise ValueError(f"{path} state schema child count mismatch.")
        for index, (actual_child, expected_child) in enumerate(
            zip(actual_children, expected_children, strict=True)
        ):
            match_tree_schema(actual_child, expected_child, path=f"{path}/{index}")


def restore_tree(template: Any, schema: dict[str, Any], arrays: list[Any]) -> Any:
    """Rebuild using only types and static fields from a trusted template."""
    kind = schema["kind"]
    if kind == "array":
        return arrays[schema["index"]]
    if kind == "none":
        return None
    if kind == "scalar":
        return schema["value"]
    children = schema["children"]
    if kind == "dict":
        return {
            key: restore_tree(template[key], child, arrays)
            for key, child in zip(schema["keys"], children, strict=True)
        }
    if kind in ("list", "tuple", "namedtuple"):
        values = [
            restore_tree(item, child, arrays)
            for item, child in zip(template, children, strict=True)
        ]
        if kind == "list":
            return values
        if kind == "namedtuple":
            return type(template)(*values)
        return tuple(values)
    if kind == "dataclass":
        if _type_name(template) not in _FIELD_SCHEMA_DATACLASSES:
            template_leaves, definition = jax.tree_util.tree_flatten(template)
            if definition.node_data() is not None and not template_leaves:
                return definition.unflatten([])
        return dataclasses.replace(
            template,
            **{
                name: restore_tree(getattr(template, name), child, arrays)
                for name, child in zip(schema["fields"], children, strict=True)
            },
        )
    if kind == "pytree":
        template_children, auxiliary = template.tree_flatten()
        values = [
            restore_tree(item, child, arrays)
            for item, child in zip(template_children, children, strict=True)
        ]
        return type(template).tree_unflatten(auxiliary, values)
    if kind == "registered_pytree":
        template_leaves, definition = jax.tree_util.tree_flatten(template)
        if definition.node_data() is None:
            raise ValueError(
                "checkpoint node kind 'registered_pytree' does not match "
                f"non-registered template {_type_name(template)!r}."
            )
        values = [
            restore_tree(item, child, arrays)
            for item, child in zip(template_leaves, children, strict=True)
        ]
        return definition.unflatten(values)
    raise ValueError(f"unknown checkpoint node kind: {kind!r}.")


def _type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _array_scope(value: Any) -> str:
    # Host arrays and unsharded shape-only leaves hold one per-process value.
    sharding = getattr(value, "sharding", None)
    if sharding is None:
        return "local"
    devices = sharding.device_set
    return (
        "global"
        if len(devices) > 1
        or any(device.process_index != jax.process_index() for device in devices)
        else "local"
    )
