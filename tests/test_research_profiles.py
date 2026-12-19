"""Small independent numerical oracles for the public research profiles."""

import gc
import json
import weakref
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import auxinax as ax
import auxinax.training as axt
from auxinax.optim.apollo import apollo_adamw
from auxinax.optim.galore import galore_adamw
from tests.training.helpers import TinyGroup, TinyPlan


def _payload(value):
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(value)
    return value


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


def test_trasmuon_tracks_reference_energy_and_averages_past_clips():
    trace = _trace("trasmuon")
    lrs = jnp.array([step["lr"] for step in trace["steps"]], jnp.float32)
    tx = ax.trasmuon(learning_rate=lambda count: lrs[count])
    weights = jnp.zeros((3, 8), jnp.float32)
    state = tx.init(weights)
    with jax.default_matmul_precision("highest"):
        update = jax.jit(tx.update)
        for step in trace["steps"]:
            delta, state = update(
                jnp.asarray(step["gradient"], jnp.float32), state, weights
            )
            weights = ax.apply_updates(weights, delta, stochastic=False)
            stats = state.inner_states["trasmuon"].inner_state[0]
            clip = 0.7 * stats.clip_ema + 0.3 * stats.clip_average
            np.testing.assert_allclose(clip.ravel(), step["clip"], atol=3e-7)
            np.testing.assert_allclose(
                3 * stats.energy_rms**2, step["energy"], rtol=2e-6
            )

    # The authors' Newton-Schulz path runs in BF16. Also compare with
    # their identical equations using Auxinax's FP32 working precision.
    ref = np.asarray(trace["final"])
    assert np.linalg.norm(np.asarray(weights) - ref) / np.linalg.norm(ref) < 0.012
    np.testing.assert_allclose(
        np.asarray(weights), trace["fp32_final"], rtol=2e-5, atol=4e-7
    )


@pytest.mark.parametrize("mode", ["Q0.5EQ1.5", "EQ", "QUAD"])
def test_kron_whitening_matches_upstream_through_momentum_and_refits(mode):
    trace = _trace("kron")
    expected = trace[mode]
    # KronWhiten fits the squeezed tensor but updates the original parameter.
    shape = (1, 3, 1, 3)
    weights = jnp.asarray(trace["initial"], jnp.float32).reshape(shape)
    tx = ax.kron(
        0.05,
        b1=0.75,
        damping=0.05,
        grad_clip_max_amps=(0.65, 1.0),
        preconditioner_update_probability=1.0,
        preconditioner_mode=mode,
        update_preconditioner_first=mode != "EQ",
        whiten_grad=mode != "QUAD",
        precond_update_precision="highest",
        precond_grads_precision="highest",
        key=jax.random.key(42, impl="threefry2x32"),
    )
    state = tx.init(weights)
    step = jax.jit(tx.update)
    for grad, target in zip(trace["gradients"], expected["params"], strict=True):
        delta, state = step(
            jnp.asarray(grad, jnp.float32).reshape(shape), state, weights
        )
        weights = ax.apply_updates(weights, delta, stochastic=False)
        np.testing.assert_allclose(weights.squeeze(), target, rtol=2e-5, atol=1e-6)
    fitted = state[0]
    np.testing.assert_allclose(
        fitted.Qs_preconditioners, expected["factors"], rtol=2e-5, atol=2e-6
    )
    np.testing.assert_allclose(fitted.Ls_lipschitz, expected["lipschitz"], rtol=2e-5)
    np.testing.assert_allclose(fitted.mu.squeeze(), trace["momentum"], atol=2e-7)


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
    pairs = (axt.AdapterPair("a", "b", 2.0),)
    method = (
        axt.LoRAFAConfig(pairs, "corrected" if corrected else "raw")
        if fa
        else axt.LoRAProConfig(pairs)
    )
    bundle = axt.compile_optimizer(
        plan,
        method=method,
        optimizer=axt.OptimizerConfig(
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


@pytest.mark.parametrize("name", ["lora_pro", "lora_fa"])
def test_adapter_optimizer_releases_unrelated_frozen_weights_and_keeps_small_deltas(
    name,
):
    pair = axt.AdapterPair("a", "b", 1.0)
    fa = name == "lora_fa"
    plan = adapter_plan(jnp.eye(2), jnp.zeros((2, 2)), freeze_a=fa)
    backbone = jnp.ones((8, 8))
    ref = weakref.ref(backbone)
    plan = replace(
        plan,
        trainable={**plan.trainable, "base": None},
        frozen={**plan.frozen, "base": backbone},
        labels={**plan.labels, "base": None},
        identities={**plan.identities, "base": None},
    )
    bundle = axt.compile_optimizer(
        plan,
        method=axt.LoRAFAConfig((pair,)) if fa else axt.LoRAProConfig((pair,)),
        optimizer=axt.OptimizerConfig(base_lr=1e-9, weight_decay=0.0),
    )
    p = plan.trainable
    del plan, backbone
    gc.collect()
    assert ref() is None
    state = bundle.init(p)
    grad = jax.tree.map(lambda x: jnp.ones_like(x, dtype=jnp.float16), p)
    step = jax.jit(bundle.update)
    low, _ = step(grad, state, p)
    wide, _ = step(jax.tree.map(lambda g: g.astype(jnp.float32), grad), state, p)
    assert low["b"].dtype == jnp.float32
    assert 0 < jnp.max(jnp.abs(low["b"])) < 2**-25
    np.testing.assert_array_equal(low["b"], wide["b"])


def test_lora_pro_decays_the_adapter_product_once_and_preserves_tiny_updates():
    plan = adapter_plan(
        jnp.eye(2), jnp.array([[2.0, 0.5], [1.0, -1.0]]), freeze_a=False
    )
    method = axt.LoRAProConfig((axt.AdapterPair("a", "b", 2.0),))
    params = plan.trainable
    zero = jax.tree.map(jnp.zeros_like, params)
    for decay in (0.25, 1e-8):
        bundle = axt.compile_optimizer(
            plan,
            method=method,
            optimizer=axt.OptimizerConfig(base_lr=0.5, weight_decay=decay),
        )
        delta, _ = jax.jit(bundle.update)(zero, bundle.init(params), params)
        shrink = np.sqrt(1 - 0.5 * decay) - 1
        for key in ("a", "b"):
            np.testing.assert_allclose(
                delta[key], params[key] * shrink, rtol=2e-6, atol=0
            )
        result = ax.apply_updates(params, delta, stochastic=False)
        np.testing.assert_allclose(
            result["b"] @ result["a"], (1 - 0.5 * decay) * params["b"], rtol=2e-6
        )
    with pytest.raises(ValueError, match=r"lr \* weight_decay"):
        axt.compile_optimizer(
            plan,
            method=method,
            optimizer=axt.OptimizerConfig(base_lr=0.5, weight_decay=3.0),
        )


def test_lora_pro_warm_start_reproduces_dense_adam_on_a_full_output_basis():
    a = jnp.array([[0.25, -0.5, 1.0], [1.0, 0.5, 0.25]])
    b = jnp.array([[2.0, 0.25], [-0.5, 1.0]])
    plan = adapter_plan(a, b, freeze_a=False)
    scale, lr = 2.0, 0.03
    pair = axt.AdapterPair("a", "b", scale)
    bundle = axt.compile_optimizer(
        plan,
        method=axt.LoRAProConfig((pair,), ridge=0.0),
        optimizer=axt.OptimizerConfig(base_lr=lr, weight_decay=0.0, eps=1e-8),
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


@pytest.mark.parametrize("method", ("soap", "scalable", "paper"))
def test_tensor_statistics_keep_large_representable_grams_finite(method):
    # A diagonal gradient makes the roots and projected Adam steps analytic.
    # The unweighted Gram or the sum G + G.T can exceed FP32 range.
    lr = 0.03
    identity = np.eye(2)
    if method == "soap":
        grad = jnp.diag(jnp.array([6.5e19, 3.25e19], jnp.bfloat16))
        tx = ax.soap(lr, weight_decay=0.0, precondition_frequency=1)
        expected = (0 * identity, -lr * identity)
    else:
        magnitude = 1.5e19 if method == "paper" else 3.2e20
        grad = jnp.asarray(identity * magnitude, jnp.bfloat16)
        tx = ax.shampoo(
            lr,
            profile=method,
            merge_dims=False,
            start_preconditioning_step=0,
            momentum=0.0,
        )
        if method == "paper":
            expected = (-lr * identity, -lr * identity / np.sqrt(17))
        else:
            first = -lr * np.asarray(grad, dtype=np.float64)
            expected = (first, first / 4)
    update, state = jax.jit(tx.update), tx.init(grad)
    for g, want in zip((grad, grad / 4), expected, strict=True):
        delta, state = update(g, state)
        np.testing.assert_allclose(delta, want, rtol=2e-5, atol=1e-8)
        assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(state))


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
    assert updates["scalar"].dtype == jnp.float32
    assert float(updates["scalar"]) < 0


def test_adalora_uses_elementwise_uncertainty_before_rank_reduction():
    controller = axt.make_adalora_controller(
        {"layer": 2},
        total_steps=6,
        config=axt.AdaLoRAControllerConfig(
            target_budget=1,
            t_init=1,
            t_final=2,
            allocation_interval=2,
            beta_sensitivity=0.5,
            beta_uncertainty=0.5,
        ),
    )
    p = axt.AdaLoRATriplet(jnp.ones((2, 2)), jnp.ones(2), jnp.ones((2, 3)))
    factors = {"layer": p}
    state = controller.init(factors)
    expected_s = [np.zeros(x.shape) for x in p]
    expected_u = [x.copy() for x in expected_s]
    rng = np.random.default_rng(7)
    for step in range(1, 7):
        grads = axt.AdaLoRATriplet(
            *(jnp.array(rng.standard_normal(x.shape)) for x in p)
        )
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
        axt.KronConfig(),
        axt.AuroraConfig(),
        axt.PrismConfig(),
        axt.MuonConfig(),
        axt.ScheduleFreeConfig(),
    ],
)
def test_named_methods_compile_and_export_a_serializable_manifest(method):
    a = jnp.eye(2)
    plan = adapter_plan(a, a, freeze_a=False)
    bundle = axt.compile_optimizer(plan, method=method)
    json.dumps(bundle.manifest(), allow_nan=False)
    delta, state = jax.jit(bundle.update)(
        plan.trainable, bundle.init(plan.trainable), plan.trainable
    )
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(delta))
    assert jax.tree.leaves(state)


@pytest.mark.parametrize("source", ("optimizer_config", "adamw_recipe"))
def test_schedule_free_training_and_evaluation_match_the_author_trace(source):
    trace = _trace("schedule_free")
    p = jnp.array(trace["initial"])
    plan = TinyPlan(
        {"w": p}, {"w": "head"}, {"head": TinyGroup("head", "head", None, 1.0, True)}
    )
    if source == "optimizer_config":
        bundle = axt.compile_optimizer(
            plan,
            method=axt.ScheduleFreeConfig(),
            optimizer=axt.OptimizerConfig(
                base_lr=0.03, b1=0.0, b2=0.999, eps=1e-8, weight_decay=0.01
            ),
        )
    else:
        # An AdamW recipe with momentum and cosine decay: switching the method
        # must give the authors' optimizer, not Schedule-Free on top of both.
        recipe = axt.OptimizerRecipe(
            optimizer=axt.OptimizerConfig(
                base_lr=0.03, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01
            ),
            schedule=axt.ScheduleConfig(
                kind="warmup_cosine", total_steps=len(trace["steps"]), warmup_steps=0
            ),
            gradient_policy=axt.GradientPolicy(clip_global_norm=None),
        )
        bundle = axt.compile_optimizer(
            plan, recipe=recipe, method=axt.ScheduleFreeConfig()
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
    controller = axt.make_adalora_controller(
        ranks,
        total_steps=8,
        config=axt.AdaLoRAControllerConfig(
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
            name: axt.AdaLoRATriplet(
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
    pairs = (axt.AdapterPair("a", "b", 2.0),)
    methods = {
        "soap": axt.SOAPConfig(),
        "shampoo": axt.ShampooConfig(profile="paper"),
        "galore": axt.GaLoreConfig(rank=1, min_matrix_size=1),
        "apollo": axt.APOLLOConfig(rank=1),
        "lora_fa": axt.LoRAFAConfig(pairs),
        "lora_pro": axt.LoRAProConfig(pairs),
    }
    bundle = axt.compile_optimizer(plan, method=methods[name])
    estimate = axt.estimate_optimizer_state_memory(plan, bundle)
    state = bundle.init(plan.trainable)
    measured = axt.optimizer_state_memory_summary(bundle, state)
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
    assert all(np.isfinite(_payload(v)).all() for v in jax.tree.leaves(state))


@pytest.mark.parametrize(
    "method",
    [
        axt.AdafactorConfig(min_dim_size_to_factor=2),
        axt.MuonConfig(),
        axt.NorMuonConfig(),
        axt.DionConfig(),
        axt.Dion2Config(),
        axt.Dion3Config(),
        axt.AuroraConfig(),
        axt.PrismConfig(),
        axt.KronConfig(),
        axt.SOAPConfig(),
        axt.ShampooConfig(block_size=2),
        axt.GaLoreConfig(rank=1, min_matrix_size=1),
        axt.APOLLOConfig(rank=1),
        axt.ScheduleFreeConfig(polyak=True),
        "adamw8",
        "magma",
        axt.LoRAFAConfig((axt.AdapterPair("a", "b", 2.0),)),
        axt.LoRAProConfig((axt.AdapterPair("a", "b", 2.0),)),
    ],
    ids=lambda m: m if isinstance(m, str) else type(m).__name__,
)
def test_dense_window_matches_one_update_on_summed_gradients(method):
    a = jnp.array([[0.5, -1.0, 2.0], [1.0, 0.5, -1.0]])
    b = jnp.array([[0.5, 1.0], [-1.0, 0.25], [2.0, -1.0], [1.0, 0.5]])
    plan = adapter_plan(a, b, freeze_a=isinstance(method, axt.LoRAFAConfig))
    params = plan.trainable
    settings = {
        "method": None if isinstance(method, str) else method,
        "optimizer": axt.OptimizerConfig(
            name="adamw8" if method == "adamw8" else "adamw",
            use_magma=method == "magma",
        ),
        "state_quantization": axt.StateQuantizationConfig(
            enabled=method == "adamw8",
            codec=ax.Blockwise8Codec(min_size=1, block_size=4),
        ),
        "schedule": axt.ScheduleConfig(kind="constant", total_steps=8),
        "key": jax.random.PRNGKey(1),
    }
    bundle = axt.compile_optimizer(
        plan,
        accumulation=axt.AccumulationConfig(steps=2, normalization="none"),
        **settings,
    )
    reference = axt.compile_optimizer(plan, **settings)
    state, ref_state = bundle.init(params), reference.init(params)
    update, ref_update = jax.jit(bundle.update_with_status), jax.jit(reference.update)
    for window in range(2):
        grads = jax.tree.map(
            lambda x, offset=(window + 1) * 0.125: (x + offset).astype(jnp.float16),
            params,
        )
        kwargs = (
            {"function_value": jnp.array(1.0)}
            if isinstance(method, axt.ScheduleFreeConfig)
            else {}
        )
        zero, pending, status = update(grads, state, params, **kwargs)
        assert bool(status.accumulating)
        assert all(jnp.all(x == 0) for x in jax.tree.leaves(zero))
        for prev, actual in zip(
            jax.tree.leaves(state.inner_opt_state),
            jax.tree.leaves(pending.inner_opt_state),
            strict=True,
        ):
            assert actual.dtype == prev.dtype
            np.testing.assert_array_equal(_payload(actual), _payload(prev))
        delta, state, status = update(grads, pending, params, **kwargs)
        expected, ref_state = ref_update(
            jax.tree.map(lambda x: 2 * x.astype(jnp.float32), grads),
            ref_state,
            params,
            **kwargs,
        )
        assert bool(status.update_applied)
        for actual, want in zip(
            jax.tree.leaves(delta), jax.tree.leaves(expected), strict=True
        ):
            assert actual.dtype == want.dtype
            np.testing.assert_allclose(actual, want, rtol=3e-4, atol=2e-6)


@pytest.mark.parametrize("shape", ("6x4", "4x6"))
@pytest.mark.parametrize("method", ("dion", "dion2", "dion3"))
def test_dion_replays_microsoft_parameter_and_feedback_trace(method, shape):
    case = _trace("dion")[shape]
    p = jnp.asarray(case["weight"])
    options = (
        {"rank_fraction": 0.5, "key": jax.random.PRNGKey(17)}
        if method == "dion"
        else {"fraction": 0.5}
    )
    if method == "dion3":
        # This Microsoft fixture uses its standard Polar Express backend.
        options["use_gram_newton_schulz"] = False
    tx = getattr(ax, method)(0.03, weight_decay=0.01, **options)
    state = tx.init(p)
    update = jax.jit(tx.update)
    upstream_weight = np.array(case["weight"])
    for i, (grad, expected) in enumerate(zip(case["grads"], case[method], strict=True)):
        delta, state = update(jnp.asarray(grad), state, p)
        if method != "dion":
            # The unmodified PyTorch path rounds each polar iterate to BF16.
            next_weight = np.array(case[method + "_bf16_weights"][i])
            bf16 = (next_weight - (1 - 0.03 * 0.01) * upstream_weight).ravel()
            fp32 = np.asarray(delta + (0.03 * 0.01) * p).ravel()
            cosine = np.dot(fp32, bf16) / (np.linalg.norm(fp32) * np.linalg.norm(bf16))
            assert cosine > 0.98
            upstream_weight = next_weight
        p = ax.apply_updates(p, delta, stochastic=False)
        np.testing.assert_allclose(p, expected["weight"], rtol=2e-6, atol=2e-6)
        momentum = state[0].inner_states["matrix"].inner_state.momentum
        np.testing.assert_allclose(momentum, expected["momentum"], rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("shape", ((5,), (3, 5), (4, 4, 2), (3, 2, 5)))
def test_adafactor_matches_optax_with_momentum_decay_and_schedule(shape):
    p = jax.random.normal(jax.random.PRNGKey(7), shape)
    kwargs = {"min_dim_size_to_factor": 3, "momentum": 0.8, "weight_decay_rate": 0.001}
    lr = optax.linear_schedule(0.1, 0.01, 4)
    reference = optax.adafactor(lr, **kwargs)
    tx = ax.adafactor(lr, min_dim_size_to_factor=3, momentum=0.8, weight_decay=0.001)
    state, oracle = tx.init(p), reference.init(p)
    for i in range(4):
        g = jax.random.normal(jax.random.PRNGKey(i), shape)
        u, state = jax.jit(tx.update)(g, state, p)
        expected, oracle = reference.update(g, oracle, p)
        np.testing.assert_allclose(u, expected, rtol=3e-6, atol=1e-7)
        p = ax.apply_updates(p, u, stochastic=False)


def test_adafactor_sparse_and_large_updates_match_fp64_rms():
    gradients = (
        jnp.array([[65504.0, 65504.0], [0.0, 0.0]], jnp.float16),
        jnp.full((2, 4), 1.0e19, jnp.bfloat16),
        jnp.diag(jnp.array([1.0e5, 1.0e-15], jnp.float32)),
        jnp.ones(4),
    )
    params = (*map(jnp.ones_like, gradients[:3]), jnp.full((4,), 1.0e19))
    tx = ax.adafactor(min_dim_size_to_factor=2)
    delta, state = jax.jit(tx.update)(gradients, tx.init(params), params)
    for grad, param, step in zip(gradients, params, delta, strict=True):
        g = np.asarray(grad, dtype=np.float64)
        p = np.asarray(param, dtype=np.float64)
        moment = g**2 + 1e-30
        if g.ndim == 2:
            row, col = moment.mean(axis=1), moment.mean(axis=0)
            moment = np.outer(row, col) / row.mean()
        u = g / np.sqrt(moment)
        u /= max(1.0, np.sqrt(np.mean(u**2)))
        np.testing.assert_allclose(step, -0.01 * np.sqrt(np.mean(p**2)) * u, rtol=2e-6)
    for leaf in jax.tree.leaves(state):
        assert jnp.all(jnp.isfinite(leaf))


def test_adafactor_retains_the_epsilon_floor_between_zero_updates():
    eps = float(jnp.finfo(jnp.float32).tiny)
    tx = ax.adafactor(min_dim_size_to_factor=2, eps=eps)
    params = (jnp.zeros((2, 2)), jnp.zeros(2))
    update, state = jax.jit(tx.update), tx.init(params)
    for _ in range(2):
        delta, state = update(params, state, params)
        for u in delta:
            np.testing.assert_array_equal(u, 0)
    for moment in (state[0].v_row[0], state[0].v_col[0], state[0].v[1]):
        np.testing.assert_array_equal(moment, eps)


def test_asam_unit_scale_for_bias_keeps_it_in_global_norm():
    from auxinax.optim.sam import sam_perturbation

    p = {"weight": jnp.array([2.0, -3.0]), "bias": jnp.array([5.0]), "frozen": None}
    g = {"weight": jnp.array([0.3, -0.5]), "bias": jnp.array([0.7]), "frozen": None}
    perturb, _ = sam_perturbation(
        g,
        params=p,
        adaptive=True,
        eta=0.1,
        rho=0.5,
        adaptive_mask={"weight": True, "bias": False, "frozen": None},
    )
    scale = 0.5 / np.linalg.norm([2.1 * 0.3, -3.1 * 0.5, 0.7])
    np.testing.assert_allclose(
        perturb["weight"], scale * np.array([2.1**2 * 0.3, -(3.1**2) * 0.5]), rtol=1e-6
    )
    np.testing.assert_allclose(perturb["bias"], [0.7 * scale], rtol=1e-6)
    assert perturb["frozen"] is None


@pytest.mark.parametrize("method", ("dion", "dion2", "dion3"))
def test_dion_preserves_large_rank_one_directions_and_l1_ordering(method):
    # Squaring these BF16 values overflows FP32. Even the unscaled L1 scores
    # of the three largest rows would tie at infinity.
    matrix = np.broadcast_to(np.arange(1, 5)[:, None], (4, 128))
    grad = jnp.asarray(matrix * 2.0**120, jnp.bfloat16)
    options = {"power_iters": 2} if method == "dion" else {}
    tx = getattr(ax, method)(weight_decay=0, **options)
    delta, state = jax.jit(tx.update)(grad, tx.init(grad))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(state))
    # Rank one is exact. The selected variants keep just the largest row.
    expected = matrix if method == "dion" else np.where(matrix == 4, matrix, 0)
    direction = np.asarray(delta, dtype=np.float64)
    np.testing.assert_allclose(
        direction / np.linalg.norm(direction),
        -expected / np.linalg.norm(expected),
        rtol=2e-5,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "method,axis", (("dion2", "rows"), ("dion2", "columns"), ("dion3", "rows"))
)
def test_dion_local_selection_honors_each_shard_and_short_last_shard(method, axis):
    # Three logical shards have sizes 3, 3 and 1. Each selects up to two.
    scales = jnp.array([1.0, 3.0, 2.0, 4.0, 7.0, 8.0, 0.1])
    g = jax.random.normal(jax.random.PRNGKey(9), (7, 5))
    g = g / jnp.sum(abs(g), axis=1, keepdims=True) * scales[:, None]
    g = g.T if axis == "columns" else g
    options = {"selection_axis": axis} if method == "dion2" else {}
    tx = getattr(ax, method)(
        1.0, fraction=0.5, selection_shards=3, weight_decay=0.0, **options
    )
    delta, state = jax.jit(tx.update)(g, tx.init(g), g)
    feedback = state[0].inner_states["matrix"].inner_state.momentum
    selected = np.array([False, True, True, False, True, True, True])
    np.testing.assert_array_equal(
        jnp.any(delta != 0, axis=0 if axis == "columns" else 1), selected
    )
    expected = jnp.where(selected[:, None], 0.95, 1.0) * (
        g.T if axis == "columns" else g
    )
    np.testing.assert_allclose(
        feedback, expected.T if axis == "columns" else expected, rtol=2e-6
    )


@pytest.mark.parametrize(
    "method",
    (
        axt.AdafactorConfig(momentum=0.9),
        axt.DionConfig(),
        axt.Dion2Config(),
        axt.Dion3Config(),
        axt.Dion3Config(
            use_gram_newton_schulz=False,
            use_symmetric_kernels=False,
            polar_dtype="float16",
        ),
    ),
)
def test_plan_compiles_memory_efficient_method_and_reports_measured_state(method):
    p = {"matrix": jnp.ones((8, 4), jnp.bfloat16), "bias": jnp.ones(8, jnp.bfloat16)}
    plan = TinyPlan(
        p,
        {"matrix": "g", "bias": "g"},
        {"g": TinyGroup("g", "weight", None, 1.0, False)},
    )
    bundle = axt.compile_optimizer(
        plan, method=method, schedule=axt.ScheduleConfig(kind="constant", total_steps=5)
    )
    state = bundle.init(p)
    estimate = axt.estimate_optimizer_state_memory(plan, bundle)
    assert (
        estimate.total_bytes
        == axt.optimizer_state_memory_summary(bundle, state).total_bytes
    )
    if isinstance(method, axt.AdafactorConfig):
        assert estimate.by_category["first_moment"] == (8 * 4 + 8) * 4
    if isinstance(method, axt.Dion3Config):
        profile = bundle.manifest()["method_config"]
        assert profile["use_gram_newton_schulz"] == method.use_gram_newton_schulz
        assert profile["use_symmetric_kernels"] == method.use_symmetric_kernels
        assert profile["polar_dtype"] == method.polar_dtype
        # One variance per matrix row and a dense Adam second moment for the bias.
        assert estimate.by_category["second_moment"] == (8 + 8) * 4
    updates, _ = jax.jit(bundle.update)(p, state, p)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(updates))


@pytest.mark.parametrize(
    "factory,options",
    [
        (ax.adafactor, {}),
        (ax.dion, {}),
        (ax.dion2, {}),
        (ax.dion3, {}),
        (ax.soap, {}),
        (ax.shampoo, {"momentum": 0.0, "nesterov": False}),
        (apollo_adamw, {}),
        (galore_adamw, {"rank": 1}),
    ],
)
def test_decay_retains_updates_below_fp16_storage_range(factory, options):
    p = jnp.full((4, 4), 0.125, dtype=jnp.float16)
    tx = factory(1.0, weight_decay=1e-8, **options)
    state = tx.init(p)
    # SOAP initializes its coordinate system on the first observation.
    if factory is ax.soap:
        _, state = tx.update(p, state, p)
    delta, _ = tx.update(jnp.zeros_like(p), state, p)
    assert delta.dtype == jnp.float32
    np.testing.assert_allclose(delta.astype(jnp.float32), -1.25e-9, rtol=1e-6, atol=0)


def test_flora_replays_authors_compressed_accumulator(monkeypatch):
    from auxinax.training import flora

    trace = _trace("flora")
    draws = [jnp.asarray(trace["normal_draws"][name]) for name in ("tall", "wide")]

    def captured_draws(_, shapes):
        assert shapes == [draw.shape for draw in draws]
        return draws

    monkeypatch.setattr(flora, "normal_sketches", captured_draws)
    config = axt.AccumulationConfig(
        steps=3, flora_min_dim=2, flora_rank=2, flora_seed=trace["seed"]
    )
    tx = flora.flora_multisteps(optax.identity(), config)
    steps = [{k: jnp.array(v) for k, v in g.items()} for g in trace["grads"]]
    state = tx.init(steps[0])
    for grad in steps:
        restored, state = jax.jit(tx.update)(grad, state)
    for name, value in restored.items():
        np.testing.assert_allclose(value, trace["mean"][name], rtol=2e-6, atol=2e-6)


def test_adafactor_paper_relative_steps_and_parameter_scale_floor():
    p = jnp.zeros((3, 5))
    tx = ax.adafactor(factored=False, parameter_scale_floor=0.02)
    state = tx.init(p)
    u, _ = tx.update(jnp.ones_like(p), state, p)
    np.testing.assert_allclose(u, -0.02 * 0.01, atol=1e-9)
    assert state[0].v.shape == p.shape
    plan = TinyPlan(
        {"w": p}, {"w": "g"}, {"g": TinyGroup("g", "weight", None, 1.0, False)}
    )
    bundle = axt.compile_optimizer(plan, method=axt.AdafactorConfig())
    assert bundle.schedule_config.kind == "adafactor_relative"
    values = axt.preview_schedule(
        bundle.schedule_config, peak_lr=0.01, steps=(0, 9999, 39999)
    )
    np.testing.assert_allclose(
        [v.value for v in values], [0.01, 0.01, 0.005], rtol=1e-6
    )


@pytest.mark.parametrize("final_steps,mask_steps", [(0, ()), (2, (4, 5))])
def test_adalora_terminal_budget_follows_allocation_cadence(
    final_steps, mask_steps, monkeypatch
):
    controller = axt.make_adalora_controller(
        {"layer": 4},
        total_steps=5,
        config=axt.AdaLoRAControllerConfig(
            target_budget=1, t_init=0, t_final=final_steps, allocation_interval=10
        ),
    )
    factors = {
        "layer": axt.AdaLoRATriplet(
            jnp.ones((2, 4)), jnp.arange(1.0, 5.0), jnp.ones((4, 2))
        )
    }
    state = controller.init(factors)
    sort = jnp.sort
    sorts = []

    def observed_sort(*args, **kwargs):
        jax.debug.callback(lambda: sorts.append(True))
        return sort(*args, **kwargs)

    monkeypatch.setattr(jnp, "sort", observed_sort)
    update = jax.jit(controller.update)
    for step in range(1, 6):
        state = update(state, factors, factors)
        assert bool(state.mask_due) == (step in mask_steps)
    assert int(state.current_budget) == 1
    assert int(state.current_support.sum()) == (1 if mask_steps else 4)
    jax.effects_barrier()
    assert len(sorts) == int(bool(mask_steps))


@pytest.mark.parametrize("method", ["adam", "muon", "normuon"])
@pytest.mark.parametrize("axes", [(0, 1), (1, 0)], ids=["out-in", "in-out"])
def test_track3_hyperball_replays_author_training_script(method, axes):
    trace = _trace("hyperball")
    p = {
        "w": jnp.array(trace["initial"]).transpose(axes),
        "embedding": jnp.ones((2, 2)),
    }
    tx = ax.track3_hyperball(
        method,
        trace["lr"],
        weight_dimension_numbers={
            "w": ax.MatrixDimensionNumbers(*axes),
            "embedding": None,
        },
        auxiliary_optimizer=optax.sgd(0.01),
    )
    state = tx.init(p)
    update = jax.jit(tx.update)
    for i, (grad, expected) in enumerate(
        zip(trace["gradients"], trace["profiles"][method]["parameters"], strict=True), 1
    ):
        u, state = update(
            {"w": jnp.array(grad).transpose(axes), "embedding": jnp.ones((2, 2))},
            state,
            p,
        )
        p = ax.apply_updates(p, u, stochastic=False)
        # Track 3 rounds its orthogonalizer to BF16. Auxinax iterates in FP32.
        atol = 2e-6 if method == "adam" else 1e-3
        np.testing.assert_allclose(p["w"].transpose(axes), expected, rtol=0, atol=atol)
        np.testing.assert_allclose(p["embedding"], 1.0 - i * 0.01, rtol=1e-6)


@pytest.mark.parametrize("method", ["muon", "normuon"])
def test_track3_hyperball_small_gradient_matches_author_variance_floor(method):
    trace = _trace("hyperball")
    expected = trace["profiles"][method]
    weights = jnp.array(trace["initial"])
    grad = jnp.array(trace["small_gradient"])
    tx = ax.track3_hyperball(
        method,
        trace["lr"],
        weight_dimension_numbers=ax.MatrixDimensionNumbers(),
        auxiliary_optimizer=optax.sgd(0.01),
    )
    delta, state = jax.jit(tx.update)(grad, tx.init(weights), weights)
    np.testing.assert_allclose(
        weights + delta, expected["small_gradient_parameters"], rtol=0, atol=5e-4
    )
    np.testing.assert_allclose(optax.tree.get(state, "mu"), 0.05 * grad, rtol=1e-6)
    if method == "normuon":
        np.testing.assert_allclose(
            optax.tree.get(state, "nu")[0],
            expected["small_gradient_variance"],
            rtol=0.02,
            atol=0,
        )


@pytest.mark.parametrize("shape", ["6x4", "4x6"])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_dion3_gram_replays_upstream_selected_weights_and_variance(shape, dtype):
    case = _trace("dion")[shape]
    trace = _trace("dion_gram")[shape]
    p = jnp.array(case["weight"])
    tx = ax.dion3(0.03, fraction=0.5, polar_dtype=dtype)
    state = tx.init(p)
    step = jax.jit(tx.update)
    for grad, expected in zip(case["grads"], trace, strict=True):
        d, state = step(jnp.array(grad), state, p)
        p = ax.apply_updates(p, d, stochastic=False)
        # Microsoft's distributed reference communicates selected rows in BF16.
        np.testing.assert_allclose(p, expected["weight"], rtol=0, atol=1e-3)
        v = state[0].inner_states["matrix"].inner_state.variance
        np.testing.assert_allclose(v, expected["variance"], rtol=0.06, atol=1e-7)


@pytest.mark.parametrize("shape", [(69, 53), (1029, 65)])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
def test_dion_triangular_product_mirrors_diagonal_and_ragged_edge_tiles(dtype, shape):
    from auxinax.optim._dion_polar import _triangle_product

    rng = np.random.default_rng(42)
    a = jnp.array(rng.normal(size=shape), dtype)
    diag = jnp.diag(jnp.arange(shape[0], dtype=dtype))
    device = jax.devices()[0]
    is_cuda = (
        "NVIDIA" in device.device_kind
        and float(getattr(device, "compute_capability", 0)) >= 8
    )

    def step(a, diag):
        return _triangle_product(
            a, a, diag, alpha=-0.3, beta=0.1, interpret=not is_cuda
        )

    compiled = jax.jit(step).lower(a, diag).compile()
    out = compiled(a, diag)
    if is_cuda:
        assert "__gpu$xla.gpu.triton" in compiled.as_text()
    wide = np.asarray(a, dtype=np.float64)
    expected = -0.3 * (wide @ wide.T) + 0.1 * np.asarray(diag, dtype=np.float64)
    np.testing.assert_allclose(
        out, expected, rtol=1e-3 if dtype == jnp.float16 else 1e-5, atol=3e-5
    )
    np.testing.assert_array_equal(out, out.T)


@pytest.mark.parametrize("shape", [(3, 11), (11, 3), (6, 6)])
def test_dion_restarted_polar_matches_the_singular_value_polynomial(shape):
    from auxinax.optim._dion_polar import dion_polar

    mat = np.random.default_rng(42).standard_normal(shape).astype(np.float32)
    mat[1] = mat[0]
    tx = jax.jit(
        lambda x: dion_polar(x, 1e-8, use_gram=True, kernels=True, dtype="float32")
    )
    u, s, vh = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    s /= np.linalg.norm(s) + 1e-8
    for a, b, c in _trace("dion_gram")["coefficients"]:
        s = s * (a + s**2 * (b + c * s**2))
    np.testing.assert_allclose(tx(jnp.array(mat)), (u * s) @ vh, rtol=2e-4, atol=3e-5)
    np.testing.assert_array_equal(tx(jnp.zeros_like(mat)), 0.0)


def test_compiled_dion_gram_preserves_reference_fp16_rounding_between_iterations():
    from auxinax.optim._dion_polar import dion_polar

    trace = _trace("dion_gram")["fp16_polar"]
    polar = jax.jit(
        lambda x: dion_polar(x, 1e-8, use_gram=True, kernels=False, dtype="float16")
    )
    out = polar(jnp.array(trace["input"]))
    np.testing.assert_allclose(out, trace["output"], rtol=0, atol=1e-3)
