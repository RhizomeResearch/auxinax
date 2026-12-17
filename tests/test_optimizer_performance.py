"""Equivalence and executed-work regressions for optimizer fast paths."""

import importlib
import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from auxinax.optim.adam import scale_by_adam
from auxinax.optim.adam8 import scale_by_adam8
from auxinax.optim.apollo import apollo_adamw
from auxinax.optim.codecs import Blockwise8Codec, CompandedCodec, SplitCodec
from auxinax.optim.galore import galore_adamw
from auxinax.optim.hyperball import apply_hyperball
from auxinax.optim.psgd import scale_by_kron


def _assert_exact(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _direct_eqns(jaxpr, primitive):
    return [eqn for eqn in jaxpr.eqns if eqn.primitive.name == primitive]


def _nested_jaxprs(params):
    """Yield the jaxprs in an equation's params, closed or open.

    ``jax.extend.core.jaxprs_in_params`` is missing from the oldest supported
    JAX and ``jax.core.jaxprs_in_params`` is deprecated in newer releases.
    """

    for value in params.values():
        for item in value if isinstance(value, tuple | list) else (value,):
            item = getattr(item, "jaxpr", item)
            if hasattr(item, "eqns"):
                yield item


def _conds_outside_loops(jaxpr):
    """Return cond equations that XLA may capture into a CUDA graph.

    Loops stay outside CUDA graphs under default XLA flags, so a cond inside a
    while body or a non-unrolled scan body is not captured.
    """

    found = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "cond":
            found.append(eqn)
        if name == "while" or (name == "scan" and eqn.params.get("unroll", 1) == 1):
            continue
        for sub in _nested_jaxprs(eqn.params):
            found.extend(_conds_outside_loops(sub))
    return found


def _optimizers():
    import auxinax as r

    sf = {"learning_rate": 0.01, "total_steps": 10}
    return {
        "adamw": lambda: r.adamw(0.01),
        "adamw_caution": lambda: r.adamw(0.01, caution=True),
        "adamw8": lambda: r.adamw8(0.01),
        "aurora": lambda: r.aurora(0.01),
        "riemannian_aurora": lambda: r.riemannian_aurora(0.01),
        "contramuon": lambda: r.contramuon(0.01),
        "kron": lambda: r.kron(learning_rate=0.01),
        "muon_aol": lambda: r.muon(0.01, preconditioning="aol"),
        "muon_schatten": lambda: r.muon(0.01, preconditioning="schatten"),
        "normuon": lambda: r.normuon(0.01),
        "pion": lambda: r.pion(0.01),
        "prism": lambda: r.prism(0.01),
        "rmnp": lambda: r.rmnp(0.01),
        "trasmuon": lambda: r.trasmuon(0.01),
        "apollo": lambda: apollo_adamw(0.01, rank=2, projection_refresh_interval=3),
        "galore": lambda: galore_adamw(0.01, rank=2, min_matrix_size=0),
        "schedule_free_kron": lambda: r.schedule_free_kron(**sf),
        "soda_muon": lambda: r.soda_muon(**sf),
    }


@pytest.mark.parametrize("name", list(_optimizers()))
def test_optimizer_updates_keep_conds_out_of_cuda_graphs(name):
    params = {"w": jnp.ones((8, 6)), "b": jnp.ones(6)}
    tx = _optimizers()[name]()

    graph = jax.make_jaxpr(tx.update)(params, tx.init(params), params).jaxpr

    assert not _conds_outside_loops(graph)


def test_finetune_update_paths_keep_conds_out_of_cuda_graphs():
    import auxinax.finetune as axft
    from tests.finetune.helpers import tiny_plan

    plan = tiny_plan()
    averaged = axft.adamw_from_plan(
        plan,
        total_steps=10,
        ema=axft.EMAConfig(enabled=True),
        swa=axft.SWAConfig(enabled=True, start_step=0),
    )

    def bundle_loss(params, value):
        loss = sum(jnp.sum((leaf - value) ** 2) for leaf in jax.tree.leaves(params))
        return axft.LossBundle(
            loss_sum=loss,
            normalizer=jnp.asarray(1.0),
            metrics_sums={},
            metric_normalizers={},
            new_model_state=None,
        )

    accumulation = axft.AccumulationConfig(steps=2)
    accumulate = axft.make_accumulating_loss_bundle_update_step(
        bundle_loss, averaged, accumulation=accumulation
    )
    controller = axft.make_adalora_controller({"a": 4, "b": 4}, total_steps=10)
    params = plan.trainable

    graphs = [
        jax.make_jaxpr(averaged.update)(params, averaged.init(params), params),
        jax.make_jaxpr(accumulate)(
            params,
            averaged.init(params),
            axft.init_accumulation_state(params, accumulation),
            jnp.asarray(0.5),
        ),
        jax.make_jaxpr(controller.update)(controller.init(), jnp.ones((2, 4))),
    ]

    for graph in graphs:
        assert not _conds_outside_loops(graph.jaxpr)


def test_quant_routing_projection_and_leaf_aggregator_keep_cuda_graphs_unsplit():
    import auxinax.finetune as axft
    from tests.finetune.helpers import TinyGroup, TinyPlan

    plan = TinyPlan(
        trainable={
            "w": jnp.ones((4, 4), dtype=jnp.float32),
            "scale": jnp.ones((4, 1), dtype=jnp.float32),
        },
        labels={"w": "backbone_decay", "scale": "quant_scale"},
        group_specs={
            "backbone_decay": TinyGroup("backbone_decay", "backbone", 0, 1.0, True, ()),
            "quant_scale": TinyGroup(
                "quant_scale", "backbone", 0, 1.0, False, ("quant.scale",)
            ),
        },
    )
    project = lambda p: jax.tree.map(lambda x: jnp.clip(x, -1.0, 1.0), p)

    frozen_bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
        project_params_fn=project,
    )
    sf_bundle = axft.compile_optimizer(
        plan,
        method=axft.ScheduleFreeConfig(),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
        project_params_fn=project,
    )
    agg = axft.make_leaf_state_aggregator(
        default="latest",
        rules={"amax": "window_max", "running": ("ema", 0.9)},
    )

    def stateful_loss(model, model_state, key, *, quantization_key):
        del key, quantization_key
        loss = jnp.sum(model["w"] ** 2) + jnp.sum(model["scale"] ** 2)
        return loss, {
            "amax": jnp.max(jnp.abs(model["w"])),
            "running": model_state["running"] + 0.1,
        }

    step_single = axft.make_finetune_update_step(
        stateful_loss,
        frozen_bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg,
        pass_quantization_key=True,
        freeze_model_state_after_steps=3,
    )
    params = plan.trainable
    model_state = {"amax": jnp.asarray(1.0), "running": jnp.asarray(0.5)}
    step_state = axft.init_finetune_step_state(
        frozen_bundle, params, model_state=model_state
    )

    def _has_while(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "while":
                return True
            for sub in _nested_jaxprs(eqn.params):
                if _has_while(sub):
                    return True
        return False

    frozen_state = frozen_bundle.init(params)
    sf_state = sf_bundle.init(params)
    graphs_no_while = [
        jax.make_jaxpr(frozen_bundle.update)(params, frozen_state, params),
        jax.make_jaxpr(
            lambda p, u: frozen_bundle.apply_updates(p, u, stochastic=False)
        )(params, params),
        jax.make_jaxpr(sf_bundle.update)(params, sf_state, params),
        jax.make_jaxpr(step_single)(params, step_state, plan.frozen),
    ]
    for graph in graphs_no_while:
        assert not _conds_outside_loops(graph.jaxpr)
        assert not _has_while(graph.jaxpr)

    # Multi-microbatch window aggregation also keeps zero top-level conds.
    acc_bundle = axft.compile_optimizer(
        plan,
        schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
        accumulation=axft.AccumulationConfig(steps=2),
        group_rules=(axft.GroupRule(tag="quant.scale", freeze_after_steps=2),),
        project_params_fn=project,
    )
    step_acc = axft.make_finetune_update_step(
        stateful_loss,
        acc_bundle,
        state_policy="optimizer_step_aggregate",
        model_state_aggregator=agg,
        pass_quantization_key=True,
        freeze_model_state_after_steps=3,
    )
    acc_step_state = axft.init_finetune_step_state(
        acc_bundle, params, model_state=model_state
    )
    acc_graph = jax.make_jaxpr(step_acc)(params, acc_step_state, plan.frozen)
    assert not _conds_outside_loops(acc_graph.jaxpr)

    # Dynamic-frozen projection (plain, Schedule-Free + EMA/SWA, accumulation, and SAM)
    # and QAT C-AdamW also keep zero top-level conds.
    dyn_frozen = {"w": None, "scale": None}
    dyn_project = lambda p, f: jax.tree.map(lambda x: jnp.clip(x, -1.0, 1.0), p)
    for cfg_kwargs in (
        {"recipe": axft.qat_adamw(total_steps=6, caution=True)},
        {
            "method": axft.ScheduleFreeConfig(),
            "ema": axft.EMAConfig(enabled=True, decay=0.9),
            "swa": axft.SWAConfig(enabled=True, start_step=0),
        },
        {"accumulation": axft.AccumulationConfig(steps=2)},
    ):
        dyn_bundle = axft.compile_optimizer(
            plan,
            schedule=axft.ScheduleConfig(kind="constant", total_steps=6),
            project_params_fn=dyn_project,
            project_params_takes_frozen=True,
            **cfg_kwargs,
        )
        dyn_step = axft.make_finetune_update_step(
            stateful_loss, dyn_bundle, pass_quantization_key=True
        )
        dyn_ss = axft.init_finetune_step_state(
            dyn_bundle, params, model_state=model_state
        )
        dyn_graph = jax.make_jaxpr(dyn_step)(params, dyn_ss, dyn_frozen)
        assert not _conds_outside_loops(dyn_graph.jaxpr)

    sam_bundle = axft.compile_optimizer(
        plan,
        recipe=axft.qat_adamw(total_steps=6, caution=True),
        project_params_fn=dyn_project,
        project_params_takes_frozen=True,
    )
    sam_step = axft.make_finetune_sam_step(
        plan=plan,
        base_optimizer=sam_bundle,
        loss_fn=stateful_loss,
        pass_quantization_key=True,
    )
    sam_ss = axft.init_finetune_step_state(sam_bundle, params, model_state=model_state)
    sam_graph = jax.make_jaxpr(sam_step)(params, sam_ss, dyn_frozen)
    assert not _conds_outside_loops(sam_graph.jaxpr)


@pytest.mark.parametrize(("init_scale", "guards"), [(1.0, 1), (None, 2)])
def test_kron_guards_initial_scale_and_preconditioner_update_separately(
    init_scale, guards
):
    params = jnp.ones((2, 3), dtype=jnp.float32)
    tx = scale_by_kron(
        preconditioner_update_probability=0.5, preconditioner_init_scale=init_scale
    )

    graph = jax.make_jaxpr(tx.update)(params, tx.init(params), params).jaxpr

    assert not _direct_eqns(graph, "cond")
    loops = _direct_eqns(graph, "while")
    assert len(loops) == guards
    for loop in loops:
        body = loop.params["body_jaxpr"].jaxpr
        assert not _direct_eqns(body, "cond")
        assert not _direct_eqns(body, "while")


def test_kron_shares_one_balance_guard_across_factor_sets():
    # A certain refit and a fixed initial scale isolate the rare balancing
    # pass. Guarding each matrix separately fragments CUDA graphs.
    params = (jnp.ones((2, 3)), jnp.ones((4, 2)), jnp.ones(3))
    tx = scale_by_kron(
        preconditioner_update_probability=1.0, preconditioner_init_scale=1.0
    )
    graph = jax.make_jaxpr(tx.update)(params, tx.init(params), params).jaxpr
    # JAX traces platform switches for diagonal extraction. They resolve
    # at lowering and cannot introduce a runtime branch into a CUDA graph.
    for branch in _conds_outside_loops(graph):
        assert branch.params.get("branches_platforms") is not None
    (guard,) = _direct_eqns(graph, "while")
    body = guard.params["body_jaxpr"].jaxpr
    assert not _direct_eqns(body, "while")
    assert not _direct_eqns(body, "cond")
    assert not _direct_eqns(body, "dot_general")


@pytest.mark.parametrize("use_jit", [False, True])
@pytest.mark.parametrize(
    "build_tx",
    [
        lambda: scale_by_adam(weight_decay=0.0),
        lambda: galore_adamw(0.01, rank=1, weight_decay=0.0, min_matrix_size=0),
        lambda: apollo_adamw(0.01, rank=1, weight_decay=0.0),
        lambda: apply_hyperball(
            0.01,
            weight_decay=0.0,
            hyperball_mask={"w": False},
            fallback_weight_decay=True,
        ),
    ],
    ids=["adam", "galore", "apollo", "hyperball"],
)
def test_static_zero_weight_decay_skips_parameter_work(build_tx, use_jit):
    params = {"w": jnp.ones((4, 2), dtype=jnp.float32)}
    grads = {"w": jnp.full((4, 2), 1e-3, dtype=jnp.float32)}
    nan_params = {"w": jnp.full((4, 2), jnp.nan, dtype=jnp.float32)}
    tx = build_tx()
    update = jax.jit(tx.update) if use_jit else tx.update

    updates, _ = update(grads, tx.init(params), nan_params)

    assert bool(jnp.all(jnp.isfinite(updates["w"])))


@pytest.mark.parametrize("projection", ["left", "right", "two_sided"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_galore_only_computes_basis_on_refresh(monkeypatch, projection, dtype):
    module = importlib.import_module("auxinax.optim.galore")
    grad = jax.random.normal(jax.random.PRNGKey(7), (6, 4))
    state = (
        module.galore_adamw(
            0.01, rank=2, projection=projection, basis_dtype=dtype, min_matrix_size=0
        )
        .init(grad)
        .leaves
    )
    basis = module._basis_from_grad(grad, state.orientation, 2)
    expected = tuple(x.astype(dtype) for x in basis)
    state = replace(state, basis_left=expected[0], basis_right=expected[1])
    calls = []
    original = module._basis_from_grad

    def observed(*args):
        jax.debug.callback(lambda: calls.append(True))
        return original(*args)

    monkeypatch.setattr(module, "_basis_from_grad", observed)

    def refresh_basis(grad, state, flag):
        state = module._refresh_projected_leaves(
            grad,
            state,
            should_refresh=flag,
            transport=False,
            b2=0.999,
            basis_dtype=dtype,
        )
        return state.basis_left, state.basis_right

    refresh = jax.jit(refresh_basis)
    _assert_exact(jax.block_until_ready(refresh(grad, state, False)), expected)
    assert not calls
    _assert_exact(jax.block_until_ready(refresh(grad, state, True)), expected)
    assert calls == [True]


@pytest.mark.parametrize(
    ("projection", "dtype"),
    [
        ("left", jnp.float32),
        ("right", jnp.float32),
        ("two_sided", jnp.float32),
        ("two_sided", jnp.float16),
    ],
)
def test_galore_transport_moves_mean_and_diagonal_second_moment(projection, dtype):
    module = importlib.import_module("auxinax.optim.galore")
    grad = jax.random.normal(jax.random.PRNGKey(7), (6, 4))
    state = (
        module.galore_adamw(
            0.01, rank=2, projection=projection, min_matrix_size=0, mu_dtype=dtype
        )
        .init(grad)
        .leaves
    )
    old_basis = module._basis_from_grad(grad, state.orientation, 2)
    next_grad = jax.random.normal(jax.random.PRNGKey(8), grad.shape)
    mean = jnp.arange(state.mu.size, dtype=dtype).reshape(state.mu.shape)
    variance = mean + 1
    if dtype == jnp.float16:
        # The second source coordinate lost its variance. Mixing it first
        # would contaminate even new coordinates with a healthy variance.
        variance = variance.at[0, 1].set(0)
    state = replace(
        state, basis_left=old_basis[0], basis_right=old_basis[1], mu=mean, nu=variance
    )

    def transport(flag):
        return module._refresh_projected_leaves(
            next_grad,
            state,
            should_refresh=flag,
            transport=True,
            b2=0.999,
            basis_dtype=jnp.float32,
        )

    for update in (transport, jax.jit(transport)):
        _assert_exact(update(False), state)
        moved = update(True)

        # Build the full coordinate transform for this tiny matrix. Project
        # the covariance before taking its diagonal, independent of the two
        # factorized contractions used by the optimizer.
        def change(new, old, size):
            if not old.size:
                return np.eye(size)
            return np.asarray(new, float).T @ np.asarray(old, float)

        left = change(moved.basis_left, state.basis_left, grad.shape[0])
        right = change(moved.basis_right, state.basis_right, grad.shape[1])
        transform = np.kron(left, right)
        supported = np.where(np.asarray(variance) > 0, np.asarray(mean), 0)
        expected = transform @ supported.ravel()
        covariance = transform @ np.diag(np.asarray(variance).ravel()) @ transform.T
        np.testing.assert_allclose(
            moved.mu.ravel(), expected.astype(dtype), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            moved.nu.ravel(), np.diag(covariance).astype(dtype), rtol=1e-5, atol=1e-6
        )


def test_apollo_projection_refresh_retains_seed_and_cadence(monkeypatch):
    module = importlib.import_module("auxinax.optim.apollo")
    state = module.apollo_adamw(0.01, rank=2).init(jnp.ones((6, 4))).leaves
    original = module._draw_projections
    calls = []

    def observed(*args):
        jax.debug.callback(lambda: calls.append(True))
        return original(*args)

    monkeypatch.setattr(module, "_draw_projections", observed)
    refresh = jax.jit(
        lambda s, count: (
            module._refresh_projections(
                s, count=count, key=jax.random.key(0), projection_refresh_interval=3
            ).projection
        )
    )

    def reference(count):
        key = jax.random.fold_in(jax.random.PRNGKey(0), state.leaf_index)
        key = jax.random.fold_in(key, count)
        return jax.random.normal(
            key, state.projection.shape, state.projection.dtype
        ) / math.sqrt(float(state.projection.shape[0]))

    initial = reference(0)
    _assert_exact(state.projection, initial)
    compiled_reference = jax.jit(reference)
    for count in range(5):
        actual = jax.block_until_ready(refresh(state, count))
        expected = compiled_reference(count) if count == 3 else initial
        _assert_exact(actual, expected)
    # Initialization supplied the step-zero projection. Only step three draws again.
    assert len(calls) == 1


def test_aurora_cg_stops_matvecs_after_convergence(monkeypatch):
    module = importlib.import_module("auxinax.optim.aurora")
    u = jnp.full((6, 2), 0.05)
    calls = []
    original = jnp.matmul

    def observed(*args, **kwargs):
        jax.debug.callback(lambda: calls.append(True))
        return original(*args, **kwargs)

    monkeypatch.setattr(module.jnp, "matmul", observed)
    result = jax.jit(module._solve_row_norm_multipliers)(
        u, jnp.array(0.5), jnp.zeros(6)
    )
    np.testing.assert_array_equal(jax.block_until_ready(result), np.zeros(6))
    assert len(calls) == 2


def test_aurora_cg_matches_dense_solve_and_remains_differentiable():
    module = importlib.import_module("auxinax.optim.aurora")
    u = jax.random.normal(jax.random.PRNGKey(2), (6, 2)) * 0.05
    b = jnp.arange(1, 7, dtype=jnp.float32)
    r = jnp.asarray(0.5)
    u_np = np.asarray(u)
    reg = max(np.max(np.sum(u_np**2, axis=-1) ** 2) - float(r) + 1e-3, 0.0)
    matrix = (float(r) + reg) * np.eye(6) - (u_np @ u_np.T) ** 2
    solve = lambda rhs: module._solve_row_norm_multipliers(u, r, rhs)
    np.testing.assert_allclose(jax.jit(solve)(b), np.linalg.solve(matrix, b), rtol=1e-5)
    jacobian = jax.jit(jax.jacrev(solve))(b)
    np.testing.assert_allclose(jacobian, np.linalg.inv(matrix), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_kron_uses_correct_preconditioner_generation(first, probability):
    params = jnp.ones((2, 3))
    grads = jnp.arange(1, 7, dtype=jnp.float32).reshape(2, 3) * 0.01
    tx = scale_by_kron(
        preconditioner_update_probability=probability,
        preconditioner_init_scale=1.0,
        preconditioner_mode="EQ",
        update_preconditioner_first=first,
        grad_clip_max_amps=(1e9, 1e9),
        precond_update_precision="float32",
    )
    state = tx.init(params)
    updates, next_state = jax.jit(tx.update)(grads, state, params)
    factors = next_state.Qs_preconditioners if first else state.Qs_preconditioners
    left, right = (np.asarray(q, np.float64) for q in factors)
    # The long axis is diagonal under the default size/skew rule.
    expected = (left.T @ left @ np.asarray(grads)) * right**2
    np.testing.assert_allclose(updates, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("shape", [(0,), (7,), (8, 4)])
@pytest.mark.parametrize("role", ["mu", "nu"])
@pytest.mark.parametrize("quantizer", ["dynamic", "symmetric_int8"])
@pytest.mark.parametrize("scale_dtype", [jnp.float32, jnp.bfloat16])
def test_direct_quantized_zero_init_matches_quantization(
    shape, role, quantizer, scale_dtype
):
    param = jnp.ones(shape, dtype=jnp.bfloat16)
    codec = Blockwise8Codec(
        block_size=8,
        min_size=0,
        scale_dtype=scale_dtype,
        quantizer=quantizer,  # type: ignore[arg-type]
    )
    tpl = codec.init_leaf(param, role=role)  # type: ignore[arg-type]
    expected = codec.encode_leaf(
        jnp.zeros_like(param, dtype=jnp.float32),
        tpl,
        role=role,  # type: ignore[arg-type]
    )
    init = lambda p: codec.init_leaf(p, role=role)  # type: ignore[arg-type]
    for fn in (init, jax.jit(init)):
        _assert_exact(fn(param), expected)


@pytest.mark.parametrize("stochastic", [False, True])
def test_adam8_preserves_parent_and_stochastic_leaf_keys(monkeypatch, stochastic):
    params = {"a": None, "b": jnp.arange(32, dtype=jnp.float32), "c": jnp.ones(3)}
    key = jax.random.PRNGKey(13)
    # Exact binary weights isolate the key stream from moment rounding.
    b1, b2 = 0.75, 0.875
    tx = scale_by_adam8(
        b1, b2, block_size=8, min_size=8, key=key, stochastic_rounding=stochastic
    )
    state = tx.init(params)
    _assert_exact(state.key, key)
    assert state.mu["a"] is None
    assert state.mu["c"].dtype == jnp.float32
    original = jax.random.split
    splits = []

    def observed(k, num=2):
        splits.append(num)
        return original(k, num)

    monkeypatch.setattr(jax.random, "split", observed)
    updates, next_state = tx.update(params, state)
    assert len(splits) == (3 if stochastic else 0)
    if stochastic:
        _assert_exact(next_state.key, original(state.key, 3)[2])
    else:
        _assert_exact(next_state.key, state.key)
    codec = Blockwise8Codec(block_size=8, min_size=8, stochastic_rounding=stochastic)
    for role, moment, template, parent in (
        ("mu", next_state.mu, state.mu["b"], original(state.key, 3)[0]),
        ("nu", next_state.nu, state.nu["b"], original(state.key, 3)[1]),
    ):
        child_key = original(parent, 3)[1] if stochastic else None
        value = (1 - b1) * params["b"] if role == "mu" else (1 - b2) * params["b"] ** 2
        reference = codec.encode_leaf(value, template, role=role, key=child_key)  # type: ignore[arg-type]
        _assert_exact(moment["b"], reference)
    jit_updates, jit_state = jax.jit(tx.update)(params, state)
    _assert_exact(jit_state, next_state)
    for actual, expected in zip(
        jax.tree.leaves(jit_updates), jax.tree.leaves(updates), strict=True
    ):
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "codec",
    [
        pytest.param(CompandedCodec(min_size=0), id="companded"),
        pytest.param(SplitCodec(stochastic_rounding=False), id="split-nearest"),
        pytest.param(SplitCodec(stochastic_rounding=True), id="split-stochastic"),
        pytest.param(Blockwise8Codec(block_size=32, min_size=0), id="blockwise8"),
    ],
)
def test_codec_adam_update_traces_no_top_level_cond(codec):
    params = {"w": jnp.ones((8, 32), dtype=jnp.float32)}
    grads = {"w": jnp.full((8, 32), 0.1, dtype=jnp.float32)}
    tx = scale_by_adam(mu_dtype=codec)
    state = tx.init(params)
    jaxpr = jax.make_jaxpr(tx.update)(grads, state, params).jaxpr
    assert not _conds_outside_loops(jaxpr)


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg", "unsafe_rbg"])
def test_apollo_batches_shapes_without_changing_leaf_streams(impl):
    tx = apollo_adamw(0.01, rank=2, projection_seed=17, projection_refresh_interval=1)
    params = (jnp.ones((3, 5)), None, jnp.ones(3), jnp.ones((5, 3)), jnp.ones((6, 4)))
    with jax.default_prng_impl(impl):
        state = tx.init(params)
        for count in (0, 1):
            if count:
                _, state = jax.jit(tx.update)(
                    params, state._replace(count=jnp.asarray(count)), params
                )
            for i in (0, 3, 4):
                shape = (2, min(params[i].shape))

                def reference(step, i=i, shape=shape):
                    key = jax.random.fold_in(jax.random.PRNGKey(17), i)
                    return jax.random.normal(
                        jax.random.fold_in(key, step), shape, dtype=jnp.float32
                    ) / math.sqrt(2.0)

                expected = jax.jit(reference)(count) if count else reference(count)
                np.testing.assert_allclose(
                    state.leaves[i].projection, expected, rtol=2e-6, atol=1e-7
                )


def test_apollo_traces_one_gaussian_draw_per_projection_shape(monkeypatch):
    shapes = []
    normal = jax.random.normal

    def counted(key, shape, dtype):
        shapes.append(shape)
        return normal(key, shape, dtype)

    monkeypatch.setattr(jax.random, "normal", counted)
    params = (jnp.ones((3, 5)), jnp.ones((5, 3)), jnp.ones((6, 4)))
    tx = apollo_adamw(0.01, rank=2)
    with jax.default_prng_impl("threefry2x32"):
        state = tx.init(params)
        assert sorted(shapes) == [(2, 3), (2, 4)]
        shapes.clear()
        jax.make_jaxpr(tx.update)(params, state, params)
        assert sorted(shapes) == [(2, 3), (2, 4)]


def _count_primitive(jaxpr, primitive: str) -> int:
    total = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == primitive:
            total += 1
        for sub in _nested_jaxprs(eqn.params):
            total += _count_primitive(sub, primitive)
    return total


@pytest.mark.parametrize(
    ("mode", "build_cfg"),
    [
        (
            "master_free_sr_bf16",
            lambda axft: (
                axft.bf16_master_free_precision(),
                axft.StateQuantizationConfig(enabled=False),
            ),
        ),
        (
            "split_sr_companded",
            lambda axft: (
                axft.bf16_split_master_precision(stochastic_rounding=True),
                axft.StateQuantizationConfig(
                    enabled=True, codec=CompandedCodec(min_size=128)
                ),
            ),
        ),
        (
            "split_sr_split_sr",
            lambda axft: (
                axft.bf16_split_master_precision(stochastic_rounding=True),
                axft.StateQuantizationConfig(
                    enabled=True,
                    codec=SplitCodec(stochastic_rounding=True, min_size=128),
                ),
            ),
        ),
        (
            "split_sr_bw8_dyn_sr",
            lambda axft: (
                axft.bf16_split_master_precision(stochastic_rounding=True),
                axft.StateQuantizationConfig(
                    enabled=True,
                    codec=Blockwise8Codec(
                        block_size=128,
                        min_size=128,
                        quantizer="dynamic",
                        stochastic_rounding=True,
                    ),
                ),
            ),
        ),
    ],
    ids=[
        "master_free_sr_bf16",
        "split_sr_companded",
        "split_sr_split_sr",
        "split_sr_bw8_dyn_sr",
    ],
)
def test_repeated_block_step_jaxpr_caches_leaf_codec_and_rounding_kernels(
    mode, build_cfg
):
    del mode
    import auxinax.finetune as axft
    from tests.finetune.helpers import TinyGroup, TinyPlan

    def _trace_blocks(n_blocks: int):
        trainable = {
            f"b{i}": {
                "qkv": jnp.ones((64, 64), dtype=jnp.bfloat16),
                "proj": jnp.ones((64, 64), dtype=jnp.bfloat16),
                "fc1": jnp.ones((64, 128), dtype=jnp.bfloat16),
                "fc2": jnp.ones((128, 64), dtype=jnp.bfloat16),
                "ln_w": jnp.ones((64,), dtype=jnp.bfloat16),
                "ln_b": jnp.zeros((64,), dtype=jnp.bfloat16),
            }
            for i in range(n_blocks)
        }
        labels = {
            f"b{i}": {
                "qkv": "backbone_decay",
                "proj": "backbone_decay",
                "fc1": "backbone_decay",
                "fc2": "backbone_decay",
                "ln_w": "backbone_no_decay",
                "ln_b": "backbone_no_decay",
            }
            for i in range(n_blocks)
        }
        plan = TinyPlan(
            trainable=trainable,
            labels=labels,
            group_specs={
                "backbone_decay": TinyGroup(
                    "backbone_decay", "backbone", 0, 1.0, True, ()
                ),
                "backbone_no_decay": TinyGroup(
                    "backbone_no_decay", "backbone", 0, 1.0, False, ()
                ),
            },
        )
        precision, state_quantization = build_cfg(axft)
        bundle = axft.compile_optimizer(
            plan,
            schedule=axft.ScheduleConfig(kind="constant", total_steps=10),
            precision=precision,
            state_quantization=state_quantization,
        )

        def loss_fn(model, model_state, key):
            del model_state, key
            loss = sum(
                jnp.sum(leaf.astype(jnp.float32) ** 2)
                for leaf in jax.tree.leaves(model)
            )
            return loss, None

        step = axft.make_finetune_update_step(loss_fn, bundle)
        step_state = axft.init_finetune_step_state(bundle, plan.trainable)
        return jax.make_jaxpr(step)(plan.trainable, step_state, plan.frozen).jaxpr

    jaxpr_4 = _trace_blocks(4)
    jaxpr_8 = _trace_blocks(8)
    assert not _conds_outside_loops(jaxpr_4)
    assert not _conds_outside_loops(jaxpr_8)

    eqns_per_added_block = (len(jaxpr_8.eqns) - len(jaxpr_4.eqns)) / 4.0
    assert eqns_per_added_block <= 320.0

    tf_4 = _count_primitive(jaxpr_4, "threefry2x32")
    tf_8 = _count_primitive(jaxpr_8, "threefry2x32")
    assert tf_4 <= 6
    assert tf_8 == tf_4
