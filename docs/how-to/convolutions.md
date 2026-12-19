# Convolution kernels

Matrix optimizers such as [Muon](../reference/muon.md) orthogonalize a matrix, and a convolution kernel is not one: it
has an output axis, an input axis and one to three spatial axes, and grouped layers pack several independent maps into
it. How you turn the kernel into matrices decides what "orthogonalize" means. Read this page when a model with
convolutions should train with a matrix optimizer. By default those optimizers select only rank-2 leaves, so every
kernel falls back to AdamW until you pass a layout.

Auxinax offers two views of a kernel, chosen per layer with `ax.ConvLayout`:

| View             | Matrices                                                                           | Meaning                                                                                                                                                 |
| ---------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mode="flatten"` | One `(outputs per group, inputs per group × taps)` matrix per group                | The kernel as a linear map on input patches. Accepted by every optimizer with a `*_weight_dimension_numbers` argument                                   |
| `mode="fourier"` | One `(outputs per group, inputs per group)` matrix per group and spatial frequency | The kernel as a convolution operator: a circular convolution acts on each frequency by one channel matrix. Accepted by Muon, NorMuon and original PRISM |

Muon on the Fourier view is Muon-C. The Fourier transform runs over the kernel's own spatial support (3×3, 7×7, ...),
not over the activation size.

## Muon-C on an Equinox model

The setup below is plain JAX; the `run` helper takes any parameter PyTree and a loss of those parameters.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import auxinax as ax

labels = jnp.arange(16) % 4
images = jr.normal(jr.key(1), (16, 3, 8, 8)) + labels[:, None, None, None]


def cross_entropy(logits, labels):
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def run(name, optimizer, params, loss_fn, steps=10):
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return ax.apply_updates(params, updates, stochastic=False), opt_state, loss

    losses = []
    for _ in range(steps):
        params, opt_state, loss = step(params, opt_state)
        losses.append(float(loss))
    assert losses[-1] < losses[0], name
    print(f"{name}: loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    return params
```

For an Equinox model, `ax.equinox_convolution_spec(model)` reads the layer types and feature groups and returns a tree
of layouts shaped like the model. Pass it as the optimizer's weight-dimension argument:

```python docs-test:requires=equinox
import equinox as eqx


class TinyConvNet(eqx.Module):
    stem: eqx.nn.Conv2d
    depthwise: eqx.nn.Conv2d
    pointwise: eqx.nn.Conv2d
    head: eqx.nn.Linear

    def __init__(self, key):
        keys = jr.split(key, 4)
        self.stem = eqx.nn.Conv2d(3, 8, 3, padding=1, key=keys[0])
        self.depthwise = eqx.nn.Conv2d(8, 8, 3, padding=1, groups=8, key=keys[1])
        self.pointwise = eqx.nn.Conv2d(8, 16, 1, key=keys[2])
        self.head = eqx.nn.Linear(16, 4, key=keys[3])

    def __call__(self, image):
        hidden = jax.nn.relu(self.stem(image))
        hidden = jax.nn.relu(self.pointwise(self.depthwise(hidden)))
        return self.head(hidden.mean(axis=(1, 2)))


model = TinyConvNet(jr.key(0))
params = eqx.filter(model, eqx.is_inexact_array)


def conv_loss(params):
    return cross_entropy(jax.vmap(eqx.combine(params, model))(images), labels)


layout = ax.equinox_convolution_spec(model)
for name in ("stem", "depthwise", "pointwise", "head"):
    print(f"{name}.weight: {getattr(layout, name).weight}")

muon_c = ax.muon(
    learning_rate=1e-2, muon_weight_dimension_numbers=layout, adam_nesterov=False
)
_ = run("Muon-C", muon_c, params, conv_loss)
```

```text
stem.weight: ConvLayout(input_axis=1, output_axis=0, groups=1, packed_axis='output', mode='fourier', target_rms=0.2)
depthwise.weight: ConvLayout(input_axis=1, output_axis=0, groups=8, packed_axis='output', mode='fourier', target_rms=0.2)
pointwise.weight: None
head.weight: MatrixDimensionNumbers(reduction_axis=1, output_axis=0)
```

`adam_nesterov=False` gives the delegated leaves standard AdamW while the matrix branch keeps its Nesterov lookahead;
the default, `None`, inherits the matrix setting. The helper assigns:

| Leaf                                                | Assigned spec                                   | Trained by                              |
| --------------------------------------------------- | ----------------------------------------------- | --------------------------------------- |
| `Conv` / `ConvTranspose` kernel with spatial extent | `ax.ConvLayout(groups=layer.groups, mode=mode)` | The matrix optimizer, per group         |
| Pointwise (1×1) kernel                              | `None`, or a layout when `pointwise` is set     | The AdamW fallback by default           |
| `Linear` weight                                     | `ax.MatrixDimensionNumbers(1, 0)`               | The matrix optimizer                    |
| Any other rank-2 array                              | `ax.MatrixDimensionNumbers()`                   | The matrix optimizer, as without a spec |
| Biases and every other leaf                         | `None`                                          | The AdamW fallback                      |

`ax.equinox_convolution_spec(model, *, mode="fourier", pointwise="delegate", target_rms=0.2)` takes `"fourier"`,
`"flatten"` or `"delegate"` for both `mode` and `pointwise`; `"delegate"` sends those kernels to the fallback. The
function itself can be passed as the weight-dimension argument, in which case it is called with the parameters at `init`
and `update`. It needs Equinox ([installation](../getting-started.md#installation)).

## Choose the view and the optimizer

Only three optimizers have a Fourier rule. Every other matrix optimizer raises on a Fourier layout and needs
`mode="flatten"`:

| Optimizer                                                                                                               | Fourier | Flatten | Argument                                                     |
| ----------------------------------------------------------------------------------------------------------------------- | ------- | ------- | ------------------------------------------------------------ |
| `ax.muon`, also inside `ax.muon_hyperball` and `ax.soda_muon`                                                           | Yes     | Yes     | `muon_weight_dimension_numbers`                              |
| `ax.normuon`, with its default normalization settings                                                                   | Yes     | Yes     | `normuon_weight_dimension_numbers`                           |
| `ax.prism(mode="original")`                                                                                             | Yes     | Yes     | `prism_weight_dimension_numbers`                             |
| `ax.prism(mode="bidirectional")`, `ax.aurora`, `ax.pion`, `ax.rmnp`, `ax.contramuon`, `ax.contranormuon`, `ax.trasmuon` | No      | Yes     | Each optimizer's `*_weight_dimension_numbers`                |
| `ax.dion`, `ax.dion2`, `ax.dion3` and other single-matrix optimizers                                                    | No      | Yes     | Through `ax.partition_convolutions`, below                   |
| `ax.kron`, `ax.soap`, `ax.shampoo`, `ax.adafactor`                                                                      |         |         | None: they treat the kernel as a tensor with their own rules |

```python docs-test:requires=equinox
flat = ax.equinox_convolution_spec(model, mode="flatten")
with_pointwise = ax.equinox_convolution_spec(model, pointwise="flatten")

_ = run(
    "Muon, flatten",
    ax.muon(1e-2, muon_weight_dimension_numbers=flat),
    params,
    conv_loss,
)
_ = run(
    "Muon-C, pointwise too",
    ax.muon(1e-2, muon_weight_dimension_numbers=with_pointwise),
    params,
    conv_loss,
)
_ = run(
    "NorMuon, Fourier",
    ax.normuon(1e-2, normuon_weight_dimension_numbers=layout),
    params,
    conv_loss,
)
_ = run(
    "PRISM, Fourier",
    ax.prism(1e-2, prism_weight_dimension_numbers=layout),
    params,
    conv_loss,
)
_ = run(
    "Aurora, flatten",
    ax.aurora(1e-2, aurora_weight_dimension_numbers=flat),
    params,
    conv_loss,
)
```

The two views also scale the step differently. A Fourier update is rescaled so that the whole kernel's direction has
root-mean-square `target_rms` (default `0.2`) before the learning rate and weight decay, and the optimizer's usual shape
scaling is skipped. A flatten update uses the optimizer's normal matrix scaling on each group matrix and ignores
`target_rms`. Fourier NorMuon keeps one variance per output filter, and Fourier PRISM appends the scaled innovation to
each frequency block; both are Auxinax extensions of Muon-C ([evidence](../research/profiles.md#convolution-kernels)).

When a Hyperball wrapper receives a `ConvLayout`, the terminal projection preserves one initial Frobenius norm per group
in spatial coordinates. This works with either group packing and with both Fourier and flattened Muon directions.
[Hyperball layouts and overrides](wrappers.md#transformer-routing-and-track-3-recipes)

## `ConvLayout`

| Field         | Default     | Meaning                                                                                            |
| ------------- | ----------- | -------------------------------------------------------------------------------------------------- |
| `input_axis`  | `1`         | Axis of the input channels                                                                         |
| `output_axis` | `0`         | Axis of the output channels. Every remaining axis is spatial, in storage order                     |
| `groups`      | `1`         | Number of feature groups; a depthwise layer has as many groups as channels                         |
| `packed_axis` | `"output"`  | The channel axis that holds all groups side by side; the other one holds a single group's channels |
| `mode`        | `"fourier"` | `"fourier"` or `"flatten"`                                                                         |
| `target_rms`  | `0.2`       | Root-mean-square of a Fourier direction; must be positive and finite                               |

The defaults describe how Equinox stores both `Conv` and `ConvTranspose` kernels, `(O, I / groups, *spatial)`. A
transposed kernel stored input-first, `(I, O / groups, *spatial)`, is
`ax.ConvLayout(input_axis=0, output_axis=1, packed_axis="input", groups=groups)`. A depth multiplier is several outputs
per group. Kernels must have one, two or three spatial axes, and the packed channel count must divide by `groups`.

## A Meristax model

Meristax models are Equinox modules, so the same call works. A ConvNeXt has 7×7 depthwise kernels, strided patch kernels
and 1×1 pointwise kernels; with the defaults the first two use Muon-C and the pointwise kernels, norms and biases use
AdamW:

```python docs-test:requires=meristax,equinox
import meristax.vision.models as mxvm

convnext = mxvm.ConvNeXt(
    depths=[1, 1, 1, 1], dims=[8, 16, 32, 64], num_classes=10, key=jr.key(0)
)
convnext_params = eqx.filter(convnext, eqx.is_inexact_array)
convnext_labels = jnp.arange(8) % 10
convnext_images = (
    jr.normal(jr.key(2), (8, 3, 64, 64)) + convnext_labels[:, None, None, None]
)


def convnext_loss(params):
    logits = jax.vmap(
        lambda image: eqx.combine(params, convnext)(image, inference=True)
    )(convnext_images)
    return cross_entropy(logits, convnext_labels)


convnext_layout = ax.equinox_convolution_spec(convnext)
print(
    convnext_layout.blocks[0].blocks[0].dwconv.weight.groups,
    convnext_layout.blocks[0].blocks[0].pwconv1.weight,
)
convnext_muon = ax.muon(1e-3, muon_weight_dimension_numbers=convnext_layout)
_ = run("ConvNeXt, Muon-C", convnext_muon, convnext_params, convnext_loss, steps=5)
```

On a fine-tuning plan the same routing is one argument of the compiler:
`axft.compile_optimizer(plan, recipe=recipe, method=axft.MuonConfig(), convolution_spec="fourier")`, with `"flatten"`
and `"delegate"` as the alternatives, or an explicit layout tree. See [fine-tuning optimizers](optimizers.md).

## Any single-matrix optimizer, per group

Optimizers such as [Dion](../reference/low-rank.md) work on one matrix and have no convolution rule.
`ax.partition_convolutions` builds one transform for a mixed tree from a factory `key -> optimizer`: each `ConvLayout`
leaf is split into its group matrices, and every group gets its own optimizer state and its own PRNG key; ordinary
rank-2 matrices go to the same optimizer in their stored orientation; leaves with `None` go to `fallback`.

```python docs-test:requires=equinox
dion_per_group = ax.partition_convolutions(
    lambda key: ax.dion(learning_rate=1e-2, key=key),
    ax.equinox_convolution_spec(model, mode="flatten"),
    fallback=ax.adamw(learning_rate=1e-3),
    key=jr.key(42),
)
_ = run("Dion per group", dion_per_group, params, conv_loss)
```

The layouts must use `mode="flatten"`. `ax.grouped_convolution(factory, layout, key=...)` is the building block for one
kernel, or for a tree of kernels that share a layout; use it inside your own `optax.partition`. Factorized state follows
the flattened matrix, so a wide kernel can need substantial factor storage.

## Raw JAX kernels

Without Equinox there is no layer metadata, so write the layout tree by hand: a `ConvLayout` for each kernel and `None`
for each leaf that should use the fallback. This kernel is stored `HWIO` and has two feature groups:

```python
raw = {"kernel": 0.1 * jr.normal(jr.key(3), (3, 3, 4, 8)), "bias": jnp.zeros((8,))}
wide_images = (
    jr.normal(jr.key(4), (16, 8, 8, 8)) + labels[:, None, None, None]
)  # NHWC, 8 channels in 2 groups


def raw_loss(params):
    features = jax.lax.conv_general_dilated(
        wide_images,
        params["kernel"],
        (1, 1),
        "SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=2,
    )
    return cross_entropy(features.mean(axis=(1, 2)) + params["bias"], labels)


routes = {"kernel": ax.ConvLayout(input_axis=2, output_axis=3, groups=2), "bias": None}
assert routes["kernel"].grouped_shape(raw["kernel"].shape) == (
    2,
    4,
    4,
    3,
    3,
)  # groups, outputs, inputs, *spatial

_ = run(
    "Muon-C, HWIO kernel",
    ax.muon(1e-2, muon_weight_dimension_numbers=routes, adam_nesterov=False),
    raw,
    raw_loss,
)
```

A bare `ConvLayout` is accepted only when the parameters are a single array; it is not broadcast over a tree.

## Measured comparison

The repository's CIFAR-10 benchmark compares the two views on two small networks, each with three residual blocks: one
with dense 3×3 kernels and one with depthwise kernels followed by pointwise mixing. Held-out top-1 accuracy in percent,
mean ± sample standard deviation over three seeds, after 600 updates at batch size 128 on one H100:

| Method          | Residual scratch | Residual transfer | Depthwise scratch | Depthwise transfer |
| --------------- | ---------------: | ----------------: | ----------------: | -----------------: |
| adamw           |     46.62 ± 1.77 |      79.91 ± 0.18 |      48.62 ± 0.65 |       79.13 ± 0.04 |
| muon-flatten    |     69.46 ± 0.52 |      89.63 ± 0.42 |      53.87 ± 1.10 |       81.32 ± 0.73 |
| muon-fourier    |     72.16 ± 0.80 |      90.40 ± 0.77 |      54.43 ± 1.64 |       81.69 ± 0.42 |
| normuon-flatten |     68.75 ± 1.02 |      89.35 ± 0.65 |      53.32 ± 0.61 |       81.53 ± 0.86 |
| normuon-fourier |     71.95 ± 0.60 |      90.26 ± 0.23 |      55.74 ± 0.62 |       82.09 ± 0.40 |
| prism-flatten   |     70.33 ± 1.45 |      90.12 ± 0.51 |      54.77 ± 1.06 |       81.15 ± 2.44 |
| prism-fourier   |     70.34 ± 1.63 |      89.71 ± 0.41 |      52.82 ± 3.12 |       82.13 ± 1.25 |

On the dense scratch model, Fourier Muon was 2.70 points above flattened Muon; on the depthwise scratch model, Fourier
NorMuon was 2.42 points above flattened NorMuon; PRISM's preferred view varied by workload. The Fourier view costs more
per update: for a channel-sharded 256×64×3×3 kernel with four groups on four H100s, a Muon update took 0.484 ms against
0.349 ms flattened, with 33.69 MiB against 0.67 MiB of compiler temporaries per device.

Read these numbers with their scope. They cover short classification and transfer runs on two small architectures, with
the learning rate chosen from four values on a validation split, and eleven of the 32 method, task and architecture
combinations selected the largest rate tested. They are not evidence about long schedules or large models. The
[benchmark README](../../benchmarks/finetuning/README.md#cifar-10-convolution-comparisons) has the protocol, the
padded-FFT baseline, the commands and the per-trial files.

## Related pages

- [Choosing an optimizer](../concepts/optimizer-routing.md): fallback routing and `ax.MatrixDimensionNumbers`, which
  also flattens a kernel but ignores groups.
- [Muon family](../reference/muon.md), [spectral optimizers](../reference/spectral.md) and
  [low-rank optimizers](../reference/low-rank.md).
- [Research profiles](../research/profiles.md#convolution-kernels): the Muon-C reference, the transform used for short
  and long kernels, and what stride, dilation and padding change.
- [Multi-device training](distributed.md): output- and input-sharded kernels.
