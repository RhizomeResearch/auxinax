from typing import cast

import jax
import jax.numpy as jnp
import optax
import pytest
from optax.transforms import _masking

import auxinax
from auxinax.utils import (
    _apply_validated_projection,
    _map_non_aux,
    _unzip_leaf_tuple_tree,
    apply_updates,
    apply_updates_prefix,
    dist_reduce,
)
from tests._typing import as_array_dict


def test_apply_updates_skips_none_and_masked_update_leaves():
    masked = _masking.MaskedNode()
    params = {
        "w": jnp.ones((2,), dtype=jnp.float32),
        "none": jnp.ones((2,), dtype=jnp.float32),
        "masked": jnp.ones((2,), dtype=jnp.float32),
    }
    updates = {
        "w": jnp.ones((2,), dtype=jnp.float32),
        "none": None,
        "masked": masked,
    }

    next_params = apply_updates(
        params, updates, key=jax.random.PRNGKey(0), stochastic=False
    )
    next_params = as_array_dict(next_params)

    assert jnp.allclose(next_params["w"], 2.0)
    assert jnp.allclose(next_params["none"], params["none"])
    assert jnp.allclose(next_params["masked"], params["masked"])


def test_apply_updates_allows_missing_key_when_deterministic():
    params = {"w": jnp.ones((2,), dtype=jnp.bfloat16)}
    updates = {"w": jnp.ones((2,), dtype=jnp.float32)}

    next_params = apply_updates(params, updates, stochastic=False)
    next_params = as_array_dict(next_params)

    assert jnp.allclose(next_params["w"], jnp.array([2.0, 2.0], dtype=jnp.bfloat16))


@pytest.mark.parametrize("use_jit", (False, True))
@pytest.mark.parametrize(
    ("param_dtype", "update_dtype"),
    (
        (jnp.float32, jnp.float32),
        (jnp.bfloat16, jnp.bfloat16),
        (jnp.bfloat16, jnp.float32),
        (jnp.float16, jnp.float32),
        (jnp.complex64, jnp.complex64),
    ),
)
def test_deterministic_apply_updates_matches_optax(param_dtype, update_dtype, use_jit):
    values = jnp.asarray([1.0, -2.0, 0.03125], dtype=param_dtype)
    changes = jnp.asarray([2.0**-9, 0.125, -0.01], dtype=update_dtype)
    if jnp.issubdtype(param_dtype, jnp.complexfloating):
        values = values * (1.0 + 0.5j)
        changes = changes * (1.0 - 0.25j)
    params = {"w": values, "nested": (values * 2, None)}
    updates = {"w": changes, "nested": (changes * -2, None)}

    def apply(params, updates):
        return apply_updates(params, updates, stochastic=False)

    actual = (jax.jit(apply) if use_jit else apply)(params, updates)
    reference = jax.jit(optax.apply_updates) if use_jit else optax.apply_updates
    expected = reference(params, updates)

    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert left.dtype == right.dtype
        assert jnp.array_equal(left, right)


def test_apply_updates_prefix_allows_missing_key_when_deterministic():
    params = {"w": jnp.ones((2,), dtype=jnp.bfloat16), "static": "value"}
    updates = {"w": jnp.ones((2,), dtype=jnp.float32), "static": None}

    next_params = apply_updates_prefix(params, updates, stochastic=False)
    next_params = cast(dict[str, object], next_params)

    assert jnp.allclose(
        cast(jax.Array, next_params["w"]),
        jnp.array([2.0, 2.0], dtype=jnp.bfloat16),
    )
    assert next_params["static"] == "value"


def test_apply_updates_prefix_can_skip_entire_subtree():
    params = {
        "train": {
            "w": jnp.ones((2,), dtype=jnp.float32),
            "b": jnp.ones((2,), dtype=jnp.float32) * 3.0,
        },
        "static": {"name": "layer"},
    }
    updates = {
        "train": {
            "w": jnp.ones((2,), dtype=jnp.float32),
            "b": None,
        },
        "static": None,
    }

    next_params = apply_updates_prefix(params, updates, stochastic=False)
    next_params = cast(dict[str, object], next_params)
    train = cast(dict[str, jax.Array], next_params["train"])

    assert jnp.allclose(train["w"], jnp.array([2.0, 2.0], dtype=jnp.float32))
    assert jnp.allclose(train["b"], params["train"]["b"])
    assert next_params["static"] == params["static"]


def test_apply_updates_stochastic_bf16_preserves_sub_ulp_signal():
    params = {"w": jnp.ones((4096,), dtype=jnp.bfloat16)}
    updates = {"w": jnp.full((4096,), 2.0**-9, dtype=jnp.float32)}

    deterministic = apply_updates(params, updates, stochastic=False)
    stochastic = apply_updates(params, updates, key=jax.random.PRNGKey(0))
    deterministic = as_array_dict(deterministic)
    stochastic = as_array_dict(stochastic)

    assert jnp.all(deterministic["w"] == jnp.ones_like(deterministic["w"]))
    assert jnp.any(stochastic["w"] > deterministic["w"])
    assert jnp.mean(stochastic["w"].astype(jnp.float32)) > jnp.mean(
        deterministic["w"].astype(jnp.float32)
    )


def test_dist_reduce_rejects_unknown_op():
    with pytest.raises(ValueError, match="op must be"):
        dist_reduce(jnp.array(1.0), axis_name="devices", op="median")


def test_map_non_aux_skips_none_and_masked_leaves():
    masked = _masking.MaskedNode()
    tree = {
        "w": jnp.ones((2,), dtype=jnp.float32),
        "none": None,
        "masked": masked,
    }

    mapped = _map_non_aux(lambda x: x + 1.0, tree)

    assert jnp.allclose(mapped["w"], jnp.array([2.0, 2.0], dtype=jnp.float32))
    assert mapped["none"] is None
    assert isinstance(mapped["masked"], _masking.MaskedNode)


@pytest.mark.parametrize("width", (2, 3))
def test_unzip_leaf_tuple_tree_keeps_tuple_containers_of_the_result_width(width):
    like = {
        "blocks": tuple(jnp.full((2,), float(index)) for index in range(width)),
        "none": None,
    }
    zipped = jax.tree.map(
        lambda leaf: tuple(leaf + offset for offset in range(width)), like
    )

    parts = _unzip_leaf_tuple_tree(zipped, width, like=like)

    assert len(parts) == width
    for offset, part in enumerate(parts):
        assert jax.tree.structure(part) == jax.tree.structure(like)
        for index, leaf in enumerate(part["blocks"]):
            assert jnp.array_equal(leaf, jnp.full((2,), float(index + offset)))


@pytest.mark.parametrize(
    ("factory", "width"),
    (
        (auxinax.normuon, 2),
        (auxinax.contranormuon, 2),
        (auxinax.trasmuon, 5),
        (auxinax.pion, 4),
        (auxinax.pion, 5),
    ),
)
def test_matrix_updates_do_not_depend_on_tuple_container_width(factory, width):
    matrices = [
        jax.random.normal(jax.random.key(index), (4, 3)) for index in range(width)
    ]
    grads = [
        jax.random.normal(jax.random.key(100 + index), (4, 3)) for index in range(width)
    ]
    optimizer = factory(1e-2, key=jax.random.key(0))

    def first_update(container):
        params = {"blocks": container(matrices)}
        state = optimizer.init(params)
        updates, _ = optimizer.update({"blocks": container(grads)}, state, params)
        return updates["blocks"]

    as_tuple = first_update(tuple)
    as_list = first_update(list)

    assert isinstance(as_tuple, tuple)
    assert len(as_tuple) == width
    for from_tuple, from_list in zip(as_tuple, as_list, strict=True):
        assert from_tuple.shape == (4, 3)
        assert jnp.array_equal(from_tuple, from_list)
        assert jnp.any(from_tuple != 0.0)


@pytest.mark.parametrize(
    "dtype",
    (jnp.int8, jnp.uint8, jnp.int32, jnp.bool_),
)
def test_apply_updates_rejects_active_non_inexact_leaves(dtype):
    params = {
        "ok": jnp.ones((2,), dtype=jnp.float32),
        "bad": jnp.ones((2,), dtype=dtype),
    }
    updates = {
        "ok": jnp.ones((2,), dtype=jnp.float32),
        "bad": jnp.ones((2,), dtype=jnp.float32),
    }
    with pytest.raises(
        TypeError, match=rf"apply_updates.*\['bad'\].*{jnp.dtype(dtype)}"
    ):
        apply_updates(params, updates, stochastic=False)


def test_apply_updates_and_trainable_guard_reject_typed_prng_keys_and_non_arrays():
    from auxinax.utils import _require_trainable_tree

    key_params = {"ok": jnp.ones((2,), dtype=jnp.float32), "k": jax.random.key(0)}
    key_updates = {"ok": jnp.ones((2,), dtype=jnp.float32), "k": jnp.ones(())}
    with pytest.raises(TypeError, match=r"apply_updates.*\['k'\]"):
        apply_updates(key_params, key_updates, stochastic=False)
    with pytest.raises(TypeError, match=r"test_caller.*\['k'\]"):
        _require_trainable_tree(key_params, caller="test_caller", check_lignax=False)
    with pytest.raises(TypeError, match=r"test_caller.*\['label'\].*str"):
        _require_trainable_tree(
            {"label": "not_an_array"}, caller="test_caller", check_lignax=False
        )
    for scalar_val, type_name in ((1.0, "float"), (1.0 + 2.0j, "complex")):
        with pytest.raises(TypeError, match=rf"scale_by_adam.*\['x'\].*{type_name}"):
            auxinax.adamw(1e-3).init({"x": scalar_val})


def test_apply_updates_prefix_allows_frozen_int_and_rejects_updated_int():
    model = {
        "lora": jnp.ones((2,), dtype=jnp.float32),
        "q_values": jnp.ones((2, 2), dtype=jnp.int8),
        "meta": {"label": "frozen"},
    }
    ok_updates = {
        "lora": jnp.full((2,), 0.5, dtype=jnp.float32),
        "q_values": None,
        "meta": None,
    }
    updated = cast(
        dict[str, object], apply_updates_prefix(model, ok_updates, stochastic=False)
    )
    assert jnp.allclose(cast(jax.Array, updated["lora"]), 1.5)
    assert jnp.array_equal(cast(jax.Array, updated["q_values"]), model["q_values"])
    assert updated["meta"] == model["meta"]

    bad_updates = {
        "lora": jnp.full((2,), 0.5, dtype=jnp.float32),
        "q_values": jnp.ones((2, 2), dtype=jnp.float32),
        "meta": None,
    }
    with pytest.raises(TypeError, match=r"apply_updates_prefix.*\['q_values'\].*int8"):
        apply_updates_prefix(model, bad_updates, stochastic=False)


def test_apply_validated_projection_validates_and_preserves_nonfinite():
    masked = _masking.MaskedNode()
    candidate = {
        "w": jnp.array([-jnp.inf, -2.0, 0.5, jnp.inf, jnp.nan], dtype=jnp.float32),
        "none": None,
        "masked": masked,
    }

    def clip_tree(tree):
        return jax.tree.map(
            lambda x: (
                x
                if x is None or isinstance(x, optax.MaskedNode)
                else jnp.clip(x, -1.0, 1.0)
            ),
            tree,
            is_leaf=lambda x: x is None or isinstance(x, optax.MaskedNode),
        )

    projected = _apply_validated_projection(clip_tree, candidate, caller="test")
    assert projected["none"] is None
    assert isinstance(projected["masked"], _masking.MaskedNode)
    w = projected["w"]
    assert jnp.isneginf(w[0])
    assert float(w[1]) == -1.0
    assert float(w[2]) == 0.5
    assert jnp.isposinf(w[3])
    assert jnp.isnan(w[4])

    with pytest.raises(ValueError, match="PyTree structure"):
        _apply_validated_projection(
            lambda _: {"only": candidate["w"]}, candidate, caller="test"
        )
    with pytest.raises(ValueError, match="shape"):
        _apply_validated_projection(
            lambda t: {**t, "w": jnp.zeros((2,), dtype=jnp.float32)},
            candidate,
            caller="test",
        )
    with pytest.raises(ValueError, match="dtype"):
        _apply_validated_projection(
            lambda t: {**t, "w": t["w"].astype(jnp.bfloat16)},
            candidate,
            caller="test",
        )
    with pytest.raises(ValueError, match="None leaf"):
        _apply_validated_projection(
            lambda t: {**t, "none": jnp.zeros((1,), dtype=jnp.float32)},
            candidate,
            caller="test",
        )
    with pytest.raises(ValueError, match="MaskedNode leaf"):
        _apply_validated_projection(
            lambda t: {**t, "masked": None},
            candidate,
            caller="test",
        )
