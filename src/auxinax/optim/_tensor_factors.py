"""Axis-wise linear algebra for tensor preconditioners."""

from functools import partial, wraps
from numbers import Integral

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from auxinax.utils import _is_aux_leaf, _is_single_device_sharding


def validate_dimension(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def normal_sketches(key, shapes):
    """Draw independent FP32 sketches, batching Threefry by projection shape."""
    return normal_sketches_from_keys(jax.random.split(key, len(shapes)), shapes)


def normal_sketches_from_keys(keys, shapes):
    """Group equal-size projections into a single batched draw."""
    groups = {}
    for i, shape in enumerate(shapes):
        groups.setdefault(shape, []).append(i)
    sketches = {}
    for shape, indices in groups.items():
        draw = partial(jax.random.normal, shape=shape, dtype=jnp.float32)
        batch = jax.vmap(draw)(keys[jnp.asarray(indices)])
        sketches.update(zip(indices, batch, strict=True))
    return [sketches[i] for i in range(len(shapes))]


def merged_shape(shape, limit):
    dims = []
    size = 1
    for dim in shape:
        if size > 1 and size * dim > limit:
            dims.append(size)
            size = 1
        size *= dim
    if size != 1 or not dims:
        dims.append(size)
    return tuple(dims)


def axis_product(tensor, matrix, axis):
    """Multiply a tensor unfolding on its left and restore its axes."""
    result = jnp.tensordot(matrix, tensor, axes=((1,), (axis,)), precision="highest")
    return jnp.moveaxis(result, 0, axis)


def axis_gram(tensor, axis):
    rows = jnp.moveaxis(tensor, axis, 0).reshape((tensor.shape[axis], -1))
    return jnp.matmul(rows, rows.T, precision="highest")


def flatten_parameters(tree):
    return jax.tree.flatten(tree, is_leaf=_is_aux_leaf)


def _parameter_sharding(param):
    sharding = getattr(param, "sharding", None)
    if sharding is not None:
        return sharding
    # Tracers expose explicit partition axes in their type. Allocation inside
    # jit also needs an active mesh to supply the devices for constant factors.
    if jax.sharding.get_abstract_mesh().explicit_axes:
        return jax.typeof(param).sharding
    return None


def auto_partition_matrix_update(update):
    """Let XLA partition intermediate matrix operations on explicit mesh axes."""

    @wraps(update)
    def wrapped(updates, state, params=None):
        axes = jax.sharding.get_abstract_mesh().explicit_axes
        if not axes:
            return update(updates, state, params)
        # QR, top-k and blocked reshapes may need different layouts internally.
        # Restore the caller's gradient and persistent state layouts on return.
        outputs = jax.tree.map(lambda x: jax.typeof(x).sharding.spec, (updates, state))
        return jax.sharding.auto_axes(update, axes=axes, out_sharding=outputs)(
            updates, state, params
        )

    return wrapped


def factor_sharding(param, *source_axes):
    """Keep the parameter axes a factor indexes, replicating rank and contracted axes."""
    sharding = _parameter_sharding(param)
    if isinstance(sharding, NamedSharding):
        spec = tuple(
            sharding.spec[i] if i is not None and i < len(sharding.spec) else None
            for i in source_axes
        )
        return NamedSharding(sharding.mesh, PartitionSpec(*spec))
    return sharding if _is_single_device_sharding(sharding) else None


def place_factor(value, param, *source_axes):
    """Place a sampled factor during eager, jitted, or vmapped initialization."""
    sharding = factor_sharding(param, *source_axes)
    if isinstance(sharding, NamedSharding) and isinstance(
        sharding.mesh, jax.sharding.AbstractMesh
    ):
        return jax.sharding.reshard(value, sharding.spec)
    return jax.device_put(value, sharding)


def outer_sharding(left, left_axis, right, right_axis):
    """Place a matrix on its row and column source axes without using a mesh axis twice."""
    rows = _parameter_sharding(left)
    cols = _parameter_sharding(right)
    if not isinstance(rows, NamedSharding):
        return (
            factor_sharding(right, None, right_axis)
            if isinstance(cols, NamedSharding)
            else factor_sharding(left, left_axis, None)
        )
    row = rows.spec[left_axis] if left_axis < len(rows.spec) else None
    column = None
    if isinstance(cols, NamedSharding):
        if cols.mesh != rows.mesh:
            raise ValueError("Adapter factors must share a device mesh.")
        column = cols.spec[right_axis] if right_axis < len(cols.spec) else None
        if row is not None and column is not None:
            row_axes = row if isinstance(row, tuple) else (row,)
            col_axes = column if isinstance(column, tuple) else (column,)
            column = tuple(a for a in col_axes if a not in row_axes) or None
    return NamedSharding(rows.mesh, PartitionSpec(row, column))


def block_sharding(param, block_count):
    """Partition independent blocks across the parameter mesh when the batch divides it."""
    sharding = _parameter_sharding(param)
    if not isinstance(sharding, NamedSharding):
        return factor_sharding(param)
    axes = tuple(
        axis
        for part in sharding.spec
        if part is not None
        for axis in (part if isinstance(part, tuple) else (part,))
    )
    size = 1
    for axis in axes:
        size *= sharding.mesh.shape[axis]
    batch = axes if axes and block_count % size == 0 else None
    return NamedSharding(sharding.mesh, PartitionSpec(batch, None, None))
