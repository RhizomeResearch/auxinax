# Reference

Use the [API map](api/index.md) for imports and entry points. The
[optimizer comparison](../concepts/optimizer-routing.md#comparison) summarizes matrix routing and state costs.

| Family                                | Methods and parameters                                                        |
| ------------------------------------- | ----------------------------------------------------------------------------- |
| [Adam](adam.md)                       | AdamW, AdamW8, Adafactor, Magma and cautious updates                          |
| [Muon](muon.md)                       | Muon, NorMuon, ContraMuon, ContraNorMuon, TrasMuon, RMNP and polar iterations |
| [Spectral and geometric](spectral.md) | PRISM, Aurora, Riemannian Aurora and Pion                                     |
| [Preconditioned](preconditioned.md)   | PSGD Kron, SOAP and Shampoo                                                   |
| [Low-rank and projected](low-rank.md) | Dion, Dion2, Dion3, GaLore and APOLLO                                         |

Check the [support policy](stability.md) for supported runtimes and public surfaces. Use
[checkpoint compatibility](compatibility.md) to select a reader or start a fresh run from earlier weights.
