"""Small independent numerical oracles for the public research profiles."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax as ax
import auxinax.finetune as ft
from auxinax.optim.apollo import apollo_adamw
from auxinax.optim.galore import galore_adamw
from tests.finetune.helpers import TinyGroup, TinyPlan


def _trace(name):
    return json.loads(
        (Path(__file__).parent / "reference" / f"{name}.json").read_text()
    )


def test_magma_adamw_matches_independent_torch_trace_with_shared_masks():
    trace = _trace("magma")
    p = jnp.array(trace["initial"])
    optimizers = [
        ax.adamw(0.03, weight_decay=0.1, eps=1e-8, use_magma=True, magma_p=prob)
        for prob in (0.0, 1.0)
    ]
    state = optimizers[0].init(p)
    steps = [jax.jit(tx.update) for tx in optimizers]
    for record in trace["steps"]:
        delta, state = steps[record["keep"]](jnp.array(record["grad"]), state, p)
        p = ax.apply_updates(p, delta, stochastic=False)
        for actual, expected in (
            (p, record["params"]),
            (state[0].mu, record["mu"]),
            (state[0].nu, record["nu"]),
            (state[0].magma_s, record["score"]),
        ):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=8e-7)


def test_muon_matrix_updates_match_optax_on_wide_and_tall_weights():
    rng = np.random.default_rng(42)
    params = {
        shape: jnp.asarray(rng.normal(size=dims), jnp.float32)
        for shape, dims in (("wide", (2, 3)), ("tall", (3, 2)))
    }
    tx = ax.muon(0.03, weight_decay=0.01)
    ref = optax.contrib.muon(0.03, weight_decay=0.01)
    state, ref_state = tx.init(params), ref.init(params)
    update, ref_update = jax.jit(tx.update), jax.jit(ref.update)
    for _ in range(5):
        grads = jax.tree.map(
            lambda p: jnp.asarray(rng.normal(size=p.shape), jnp.float32), params
        )
        deltas, state = update(grads, state, params)
        expected, ref_state = ref_update(grads, ref_state, params)
        for name in params:
            np.testing.assert_allclose(
                deltas[name], expected[name], rtol=2e-5, atol=1e-7
            )
        params = ax.apply_updates(params, deltas, stochastic=False)


@pytest.mark.parametrize(
    "name",
    ["soap", "shampoo", "galore", "apollo", "apollo_mini", "pion", "pion_alternating"],
)
def test_updates_match_upstream_cpu_trace(name):
    trace = _trace(name)
    p = jnp.array(trace["initial"])
    if name == "soap":
        tx = ax.soap(0.03, precondition_frequency=2, weight_decay=0.01)
    elif name == "shampoo":
        tx = ax.shampoo(
            0.03,
            block_size=2,
            merge_dims=False,
            precondition_frequency=2,
            start_preconditioning_step=2,
        )
    elif name == "galore":
        tx = galore_adamw(
            0.03,
            rank=1,
            update_interval=2,
            min_matrix_size=1,
            scale=2.0,
            weight_decay=0.01,
        )
    elif name == "pion":
        tx = ax.pion(0.03)
    elif name == "pion_alternating":
        tx = ax.pion(0.03, alternating=True, b2=0.999)
    else:
        mini = name == "apollo_mini"
        tx = apollo_adamw(
            0.03,
            rank=1,
            mini=mini,
            projection_refresh_interval=None,
            scale=None if mini else 2.0,
            weight_decay=0.01,
        )
    update = jax.jit(tx.update)
    state = tx.init(p)
    previous_sign = 1.0
    for record in trace["steps"]:
        if name in ("apollo", "apollo_mini"):
            # PyTorch and JAX sample different matrices for the same integer seed.
            state = state._replace(
                leaves=replace(state.leaves, projection=jnp.array(record["basis"]))
            )
        grad = jnp.array(record["grad"])
        delta, next_state = update(grad, state, p)
        if name == "galore":
            # SVD vectors are unique only up to sign. Match coordinates before
            # comparing the upstream policy that reuses momentum across refreshes.
            alignment = float(
                jnp.vdot(next_state.leaves.basis_left, jnp.array(record["basis"]))
            )
            np.testing.assert_allclose(abs(alignment), 1.0, atol=3e-6)
            sign = np.sign(alignment)
            if sign != previous_sign:
                aligned = state._replace(
                    leaves=replace(state.leaves, mu=-state.leaves.mu)
                )
                delta, next_state = update(grad, aligned, p)
            previous_sign = sign
        state = next_state
        p = ax.apply_updates(p, delta, stochastic=False)
        np.testing.assert_allclose(p, record["params"], rtol=2e-5, atol=8e-7)


def adapter_plan(a, b, *, freeze_a):
    group = TinyGroup("adapters", "peft", None, 1.0, True)
    full = TinyPlan(
        {"a": a, "b": b}, {"a": "adapters", "b": "adapters"}, {"adapters": group}
    )
    if freeze_a:
        return replace(
            full,
            trainable={"a": None, "b": b},
            labels={"a": None, "b": "adapters"},
            frozen={"a": a, "b": None},
        )
    return full


@pytest.mark.parametrize(
    "name,corrected", [("lora_fa", False), ("lora_fa", True), ("lora_pro", False)]
)
def test_paired_updates_match_upstream_cpu_trace(name, corrected):
    trace = _trace(name)
    a = jnp.array(trace["a"])
    b = jnp.zeros((3, 2))
    fa = name == "lora_fa"
    plan = adapter_plan(a, b, freeze_a=fa)
    pairs = (ft.AdapterPair("a", "b", 2.0),)
    method = (
        ft.LoRAFAConfig(pairs, "corrected" if corrected else "raw")
        if fa
        else ft.LoRAProConfig(pairs)
    )
    bundle = ft.compile_optimizer(
        plan,
        method=method,
        optimizer=ft.OptimizerConfig(
            base_lr=0.03, weight_decay=0.01 if fa else 0.0, eps=1e-6 if fa else 1e-8
        ),
    )
    p = plan.trainable
    state = bundle.init(p)
    update = jax.jit(bundle.update)
    for record in trace["steps"]:
        if fa:
            gb = np.array(record["grad"])
            if corrected:
                gb = gb @ np.linalg.inv(np.asarray(a @ a.T) + 1e-8 * np.eye(2)) / 4.0
            g = {"a": None, "b": jnp.array(gb)}
        else:
            g = {"a": jnp.array(record["ga"]), "b": jnp.array(record["gb"])}
        delta, state = update(g, state, p)
        p = ax.apply_updates(p, delta, stochastic=False)
        # Upstream LoRA-Pro rounds the squared-gradient operand to BF16 after step one.
        for key in ("b",) if fa else ("a", "b"):
            np.testing.assert_allclose(
                p[key],
                record[key],
                atol=6e-7 if fa else 1e-3,
                rtol=2e-5 if fa else 0.003,
            )


def test_lora_pro_warm_start_reproduces_dense_adam_on_a_full_output_basis():
    a = jnp.array([[0.25, -0.5, 1.0], [1.0, 0.5, 0.25]])
    b = jnp.array([[2.0, 0.25], [-0.5, 1.0]])
    plan = adapter_plan(a, b, freeze_a=False)
    scale, lr = 2.0, 0.03
    pair = ft.AdapterPair("a", "b", scale)
    bundle = ft.compile_optimizer(
        plan,
        method=ft.LoRAProConfig((pair,), ridge=0.0),
        optimizer=ft.OptimizerConfig(base_lr=lr, weight_decay=0.0, eps=1e-8),
    )
    grad = jnp.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -0.5]])
    grads = {"a": scale * b.T @ grad, "b": scale * grad @ a.T}
    delta, _ = jax.jit(bundle.update)(
        grads, bundle.init(plan.trainable), plan.trainable
    )
    # B spans the output space. The effective first-order weight step is dense Adam's first step.
    actual = scale * (b @ delta["a"] + delta["b"] @ a)
    np.testing.assert_allclose(
        actual, -lr * grad / (jnp.abs(grad) + 1e-8), rtol=2e-5, atol=1e-7
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_rank_one_shampoo_matches_its_only_nonzero_singular_direction(dtype):
    # Integer factors keep the rank exactly one even in BF16.
    matrix = np.outer(np.arange(-4, 4), np.arange(-6, 6)).astype(np.float32)
    grad = jnp.asarray(matrix, dtype=dtype)
    tx = ax.shampoo(0.1, profile="paper")
    update, state = jax.jit(tx.update), tx.init(grad)
    for step in (1, 2, 3):
        delta, state = update(grad, state)
        expected = -0.1 * matrix / np.sqrt(step * np.sum(matrix**2) + 1e-6)
        np.testing.assert_allclose(
            np.asarray(delta, np.float32),
            expected,
            atol=5e-6,
            rtol=float(jnp.finfo(dtype).eps),
        )


def test_paper_shampoo_cumulative_matrix_roots():
    tx = ax.shampoo(0.05, profile="paper", matrix_epsilon=0.02)
    p = jnp.zeros((2, 3))
    state = tx.init(p)
    left, right = 0.02 * np.eye(2), 0.02 * np.eye(3)

    def root(m):
        eig, basis = np.linalg.eigh(m)
        return (basis * eig ** (-0.25)) @ basis.T

    update = jax.jit(tx.update)
    for g in np.random.default_rng(42).normal(size=(4, 2, 3)):
        left += g @ g.T
        right += g.T @ g
        expected = -0.05 * root(left) @ g @ root(right)
        delta, state = update(jnp.array(g), state, p)
        np.testing.assert_allclose(delta, expected, rtol=2e-5, atol=2e-7)


def test_scalable_shampoo_uses_only_graft_state_for_large_tables():
    large = jax.ShapeDtypeStruct((32000, 4096), jnp.bfloat16)
    state = jax.eval_shape(ax.shampoo(0.1).init, large).leaves[0]
    assert state.statistics == state.roots == ()
    assert state.momentum.shape == large.shape
    assert state.graft_momentum is None
    assert state.diagonal is None

    p = jnp.zeros((2, 3))
    tx = ax.shampoo(0.1, max_precond_dim=2, grafting="adagrad", momentum=0.5)
    update = jax.jit(tx.update)
    state = tx.init(p)
    diagonal, velocity = np.zeros(p.shape), np.zeros(p.shape)
    for grad in np.random.default_rng(42).normal(size=(7, *p.shape)).astype("float32"):
        diagonal += grad**2
        graft = grad / (np.sqrt(diagonal) + 1e-10)
        velocity = 0.5 * velocity + graft
        delta, state = update(jnp.asarray(grad), state, p)
        np.testing.assert_allclose(delta, -0.1 * (graft + 0.5 * velocity), rtol=1e-5)
    # The skip limit applies to native axes. The merge limit independently bounds their product.
    for merge_limit, expected in ((4, (2, 3)), (6, (6,))):
        state = ax.shampoo(0.1, max_precond_dim=3, merge_max_dim=merge_limit).init(p)
        assert tuple(s.shape[-1] for s in state.leaves[0].statistics[0]) == expected


@pytest.mark.parametrize("factory", [ax.soap, ax.shampoo])
def test_tensor_preconditioners_preserve_masked_and_scalar_leaves(factory):
    p = {
        "scalar": jnp.array(0.5, jnp.bfloat16),
        "frozen": None,
        "other": optax.MaskedNode(),
    }
    tx = factory(0.01)
    state = tx.init(p)
    for _ in range(2):
        updates, state = jax.jit(tx.update)(p, state, p)
    assert jax.tree.structure(updates) == jax.tree.structure(p)
    assert updates["scalar"].dtype == jnp.bfloat16
    assert float(updates["scalar"]) < 0


def test_adalora_uses_elementwise_uncertainty_before_rank_reduction():
    controller = ft.make_adalora_controller(
        {"layer": 2},
        total_steps=6,
        config=ft.AdaLoRAControllerConfig(
            target_budget=1,
            t_init=1,
            t_final=2,
            allocation_interval=2,
            beta_sensitivity=0.5,
            beta_uncertainty=0.5,
        ),
    )
    p = ft.AdaLoRATriplet(jnp.ones((2, 2)), jnp.ones(2), jnp.ones((2, 3)))
    factors = {"layer": p}
    state = controller.init(factors)
    expected_s = [np.zeros(x.shape) for x in p]
    expected_u = [x.copy() for x in expected_s]
    rng = np.random.default_rng(7)
    for step in range(1, 7):
        grads = ft.AdaLoRATriplet(*(jnp.array(rng.standard_normal(x.shape)) for x in p))
        state = jax.jit(controller.update)(state, factors, {"layer": grads})
        if step < 4:
            for i, g in enumerate(grads):
                expected_s[i] = 0.5 * expected_s[i] + 0.5 * np.abs(g)
                expected_u[i] = 0.5 * expected_u[i] + 0.5 * np.abs(
                    np.abs(g) - expected_s[i]
                )
        np.testing.assert_allclose(
            state.sensitivity["layer"].p, expected_s[0], rtol=2e-6
        )
        np.testing.assert_allclose(
            state.uncertainty["layer"].q, expected_u[2], rtol=2e-6
        )
        assert bool(state.mask_due) == (step in (2, 4, 5, 6))
        if state.mask_due:
            scores = [s * u for s, u in zip(expected_s, expected_u, strict=True)]
            rank_scores = scores[0].mean(axis=0) + scores[1] + scores[2].mean(axis=1)
            np.testing.assert_array_equal(
                state.current_support[0], rank_scores > rank_scores.min()
            )
    same = jax.jit(controller.update)(state, factors, {"layer": grads}, applied=False)
    assert not bool(same.mask_due)
    assert int(same.successful_update) == 6


@pytest.mark.parametrize(
    "method",
    [
        ft.KronConfig(),
        ft.AuroraConfig(),
        ft.PrismConfig(),
        ft.MuonConfig(),
        ft.ScheduleFreeConfig(),
    ],
)
def test_named_methods_compile_and_export_a_serializable_manifest(method):
    a = jnp.eye(2)
    plan = adapter_plan(a, a, freeze_a=False)
    bundle = ft.compile_optimizer(plan, method=method)
    json.dumps(bundle.manifest(), allow_nan=False)
    delta, state = jax.jit(bundle.update)(
        plan.trainable, bundle.init(plan.trainable), plan.trainable
    )
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(delta))
    assert jax.tree.leaves(state)


def test_schedule_free_training_and_evaluation_match_the_author_trace():
    trace = _trace("schedule_free")
    p = jnp.array(trace["initial"])
    plan = TinyPlan(
        {"w": p}, {"w": "head"}, {"head": TinyGroup("head", "head", None, 1.0, True)}
    )
    bundle = ft.compile_optimizer(
        plan,
        method=ft.ScheduleFreeConfig(),
        optimizer=ft.OptimizerConfig(
            base_lr=0.03, b1=0.0, b2=0.999, eps=1e-8, weight_decay=0.01
        ),
    )
    state = bundle.init(plan.trainable)
    params = plan.trainable
    step = jax.jit(bundle.update)
    for record in trace["steps"]:
        delta, state = step({"w": jnp.array(record["grad"])}, state, params)
        params = ax.apply_updates(params, delta, stochastic=False)
        np.testing.assert_allclose(params["w"], record["params"], rtol=2e-5, atol=8e-7)
        np.testing.assert_allclose(
            bundle.eval_params(params, state)["w"], record["eval"], rtol=2e-5, atol=8e-7
        )


def test_adalora_allocation_matches_author_over_a_complete_schedule():
    trace = _trace("adalora")
    ranks = {"left": 2, "right": 3}
    controller = ft.make_adalora_controller(
        ranks,
        total_steps=8,
        config=ft.AdaLoRAControllerConfig(
            target_budget=2,
            t_init=1,
            t_final=2,
            allocation_interval=2,
            beta_sensitivity=0.85,
            beta_uncertainty=0.85,
        ),
    )

    def triplets(values):
        return {
            name: ft.AdaLoRATriplet(
                jnp.array(values[f"{name}.lora_B"]),
                jnp.ravel(jnp.array(values[f"{name}.lora_E"])),
                jnp.array(values[f"{name}.lora_A"]),
            )
            for name in ranks
        }

    p = triplets(trace["initial"])
    state = controller.init(p)
    allocate = jax.jit(controller.update)
    for record in trace["steps"]:
        grads = triplets(record["grads"])
        p = jax.tree.map(lambda v, g: v - 0.03 * g, p, grads)
        state = allocate(state, p, grads)
        assert int(state.current_budget) == record["budget"]
        assert bool(state.mask_due) == record["mask_due"]
        if state.mask_due:
            masks = controller.rank_pattern(state)
            p = {
                name: t._replace(singular=t.singular * masks[name])
                for name, t in p.items()
            }
        for name, t in p.items():
            np.testing.assert_allclose(
                t.singular, record["singular"][f"{name}.lora_E"], atol=3e-7
            )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_cautious_direction_matches_heavyball_and_preserves_storage(dtype):
    # A supplied preconditioned direction isolates the sign and scaling rule.
    def direction(updates, state, params=None, *, proposal):
        return proposal, state

    tx = ax.cautious_preconditioner(
        optax.GradientTransformationExtraArgs(optax.identity().init, direction)
    )
    for sample in _trace("cautious")["steps"]:
        g = {"w": jnp.array(sample["grad"], dtype=dtype), "frozen": None}
        proposal = {"w": jnp.array(sample["direction"], dtype=dtype), "frozen": None}
        out, _ = jax.jit(tx.update)(g, tx.init(g), proposal=proposal)
        assert out["w"].dtype == dtype
        assert out["frozen"] is None
        np.testing.assert_array_equal(
            out["w"], jnp.array(sample["result"], dtype=dtype)
        )


def test_cautious_soap_masks_before_decay_in_parameter_coordinates():
    grad = jnp.array([0.5, 1.0, -2.0, 4.0])
    p = jnp.array([1.0, 2.0, 1.0, -1.0])
    decay, lr = 0.1, 0.02
    baseline = ax.soap(lr, weight_decay=0)
    cautious = ax.soap(lr, weight_decay=decay, caution=True)
    s1, s2 = baseline.init(p), cautious.init(p)
    for g in (grad, grad, grad.at[:2].set(-0.01)):
        raw, s1 = baseline.update(g, s1, p)
        masked, s2 = cautious.update(g, s2, p)
    keep = np.signbit(g) == np.signbit(-np.asarray(raw))
    assert 0 < keep.sum() < keep.size
    expected = raw * keep * (keep.size / keep.sum())
    np.testing.assert_allclose(
        masked, expected - lr * decay * (p + expected), atol=1e-7
    )


@pytest.mark.parametrize(
    "name", ["soap", "shampoo", "galore", "apollo", "lora_fa", "lora_pro"]
)
def test_research_state_memory_estimate_and_first_donated_update(name):
    a = jnp.array([[0.2, -0.4, 0.7], [1.2, 0.3, -1.0]])
    b = jnp.zeros((4, 2))
    plan = adapter_plan(a, b, freeze_a=name == "lora_fa")
    pairs = (ft.AdapterPair("a", "b", 2.0),)
    methods = {
        "soap": ft.SOAPConfig(),
        "shampoo": ft.ShampooConfig(profile="paper"),
        "galore": ft.GaLoreConfig(rank=1, min_matrix_size=1),
        "apollo": ft.APOLLOConfig(rank=1),
        "lora_fa": ft.LoRAFAConfig(pairs),
        "lora_pro": ft.LoRAProConfig(pairs),
    }
    bundle = ft.compile_optimizer(plan, method=methods[name])
    estimate = ft.estimate_optimizer_state_memory(plan, bundle)
    state = bundle.init(plan.trainable)
    measured = ft.optimizer_state_memory_summary(bundle, state)
    assert estimate.total_bytes == measured.total_bytes
    assert estimate.preconditioner_bytes == measured.preconditioner_bytes
    if name == "lora_pro":
        assert estimate.moment_bytes == 2 * 4 * 3 * 4
    elif name == "shampoo":
        assert estimate.moment_bytes == 0
        assert estimate.preconditioner_bytes == 2 * (2**2 + 3**2 + 4**2 + 2**2) * 4
    else:
        assert estimate.preconditioner_bytes > 0
    assert sum(measured.bytes_by_addressable_device.values()) == measured.total_bytes
    grads = jax.tree.map(jnp.ones_like, plan.trainable)
    _, state = jax.jit(bundle.update, donate_argnums=(1,))(grads, state, plan.trainable)
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(state))
