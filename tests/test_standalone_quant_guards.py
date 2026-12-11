"""Standalone optimizer trainability and passive Lignax frozen-leaf guards."""

from __future__ import annotations

import subprocess
import sys
import types
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
import pytest

import auxinax as ax
from auxinax.optim.apollo import apollo_adamw
from auxinax.optim.galore import galore_adamw


def _standalone_factories():
    return [
        ("adamw", lambda: ax.adamw(1e-3)),
        ("adamw8", lambda: ax.adamw8(1e-3)),
        ("adafactor", lambda: ax.adafactor(1e-3)),
        ("muon", lambda: ax.muon(1e-3)),
        ("normuon", lambda: ax.normuon(1e-3)),
        ("trasmuon", lambda: ax.trasmuon(1e-3)),
        ("pion", lambda: ax.pion(1e-3)),
        ("prism", lambda: ax.prism(1e-3)),
        ("aurora", lambda: ax.aurora(1e-3)),
        ("rmnp", lambda: ax.rmnp(1e-3)),
        ("kron", lambda: ax.kron(1e-3)),
        ("dion", lambda: ax.dion(1e-3)),
        ("dion2", lambda: ax.dion2(1e-3)),
        ("dion3", lambda: ax.dion3(1e-3)),
        ("soap", lambda: ax.soap(1e-3)),
        ("shampoo", lambda: ax.shampoo(1e-3)),
        ("galore_adamw", lambda: galore_adamw(1e-3, rank=2)),
        ("apollo_adamw", lambda: apollo_adamw(1e-3)),
        ("apply_hyperball", lambda: ax.apply_hyperball(1e-3)),
        ("soda_adam", lambda: ax.soda_adam(1e-3, total_steps=10)),
        (
            "cautious_preconditioner",
            lambda: ax.cautious_preconditioner(ax.scale_by_adam()),
        ),
        (
            "schedule_free",
            lambda: ax.schedule_free(optax.sgd(1e-3), learning_rate=1e-3),
        ),
    ]


@pytest.mark.parametrize(
    ("name", "factory"),
    _standalone_factories(),
    ids=lambda x: x if isinstance(x, str) else "",
)
@pytest.mark.parametrize(
    "bad_leaf", (jnp.ones((4, 4), dtype=jnp.int8), jnp.ones((4,), dtype=jnp.bool_), 7)
)
def test_standalone_init_rejects_non_inexact_leaves(name, factory, bad_leaf):
    del name
    params = {
        "w": jnp.ones((4, 4), dtype=jnp.float32),
        "bad": bad_leaf,
    }
    tx = factory()
    with pytest.raises(TypeError, match=r"\['bad'\]"):
        tx.init(params)


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True)
class _StubQuantNode:
    weight: Any
    frozen_scale: Any
    raw_scale: Any
    raw_zero_point: Any

    def tree_flatten_with_keys(self):
        return (
            (
                (jax.tree_util.GetAttrKey("weight"), self.weight),
                (jax.tree_util.GetAttrKey("frozen_scale"), self.frozen_scale),
                (jax.tree_util.GetAttrKey("raw_scale"), self.raw_scale),
                (jax.tree_util.GetAttrKey("raw_zero_point"), self.raw_zero_point),
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, _aux, children):
        return cls(*children)


def _install_stub_lignax(monkeypatch):
    mod = types.ModuleType("lignax")

    def _roles(tree):
        def _map(node):
            if isinstance(node, _StubQuantNode):
                return _StubQuantNode(
                    weight="latent_weight" if node.weight is not None else None,
                    frozen_scale="quant.frozen"
                    if node.frozen_scale is not None
                    else None,
                    raw_scale="quant.scale" if node.raw_scale is not None else None,
                    raw_zero_point="quant.zero_point"
                    if node.raw_zero_point is not None
                    else None,
                )
            return None

        return jax.tree.map(
            _map,
            tree,
            is_leaf=lambda x: x is None or isinstance(x, _StubQuantNode),
        )

    mod.roles = _roles  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lignax", mod)


def test_passive_lignax_guard_does_not_import_lignax():
    loaded = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys, jax.numpy as jnp, auxinax as ax\n"
                "ax.adamw(1e-3).init({'w': jnp.ones((4, 4), dtype=jnp.float32)})\n"
                "print(*sys.modules, sep='\\n')"
            ),
        ],
        text=True,
    ).splitlines()
    assert "lignax" not in loaded


@pytest.mark.parametrize(
    ("name", "factory"),
    _standalone_factories(),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_passive_lignax_guard_rejects_active_quant_frozen_across_optimizers(
    monkeypatch, name, factory
):
    del name
    _install_stub_lignax(monkeypatch)
    node = _StubQuantNode(
        weight=jnp.ones((4, 4), dtype=jnp.float32),
        frozen_scale=jnp.ones((4, 1), dtype=jnp.float32),
        raw_scale=jnp.ones((4, 1), dtype=jnp.float32),
        raw_zero_point=jnp.zeros((4, 1), dtype=jnp.float32),
    )
    tx = factory()
    with pytest.raises(
        ValueError, match=r"frozen_scale.*quant\.frozen.*lignax\.trainable_mask"
    ):
        tx.init({"layer": node})


def test_passive_lignax_guard_allows_scales_and_handles_masked_nodes(monkeypatch):
    _install_stub_lignax(monkeypatch)
    trainable_node = _StubQuantNode(
        weight=jnp.ones((4, 4), dtype=jnp.float32),
        frozen_scale=None,
        raw_scale=jnp.ones((4, 1), dtype=jnp.float32),
        raw_zero_point=jnp.zeros((4, 1), dtype=jnp.float32),
    )
    # Active quant.scale and quant.zero_point are NOT blocked.
    state = ax.adamw(1e-3).init({"layer": trainable_node})
    assert state is not None

    # Inside optax.multi_transform (which introduces MaskedNode leaves), an active
    # quant.frozen leaf is still rejected cleanly without crashing on MaskedNode.
    mixed_node = _StubQuantNode(
        weight=jnp.ones((4, 4), dtype=jnp.float32),
        frozen_scale=jnp.ones((4, 1), dtype=jnp.float32),
        raw_scale=jnp.ones((4, 1), dtype=jnp.float32),
        raw_zero_point=None,
    )
    mt = optax.multi_transform(
        {"a": ax.adamw(1e-3), "b": ax.muon(1e-3)},
        lambda p: _StubQuantNode(
            weight="b",
            frozen_scale="a",
            raw_scale="a",
            raw_zero_point=None,
        ),
    )
    with pytest.raises(ValueError, match=r"frozen_scale.*quant\.frozen"):
        mt.init(mixed_node)
