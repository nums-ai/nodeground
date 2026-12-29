# External model processes

[Source guide](../README.md) · [Foundation model setup](../../../docs/foundation-models.md)

Clients send inputs to external model environments and collect predictions.
Worker entrypoints load the external libraries and execute the model.

## Tracing a prediction

Follow a [Foundation adapter](../models/foundation/) to its client, then to the subprocess entrypoint.
The client's input and output files define what crosses the process boundary.
For setup instructions, use the [Foundation model guide](../../../docs/foundation-models.md).

Add external process clients and entrypoints here.
Use [configuration.py](configuration.py) for environment files.
Reuse [external.py](../models/foundation/external.py) for tensors/devices and [checkpoint_cache.py](../models/foundation/checkpoint_cache.py) for downloads.
Keep candidate selection in the model adapter and experiment scheduling in [runtime](../runtime/README.md).
[runtime/serialization.py](../runtime/serialization.py) converts the resulting observations into the common package format.

## Clients and workers

| Model | Client | Worker |
| --- | --- | --- |
| GraphPFN | [Client](graphpfn_client.py) | [Inference](graphpfn_external_icl.py) |
| G2T-FM | [Client](g2tfm_client.py) | [GraphLand inputs and inference](g2tfm_external_icl.py) |
| NodePFN | [Client](nodepfn_client.py) | [Single trial](nodepfn_trial.py) |

See [configuration.py](configuration.py) for path resolution, [graphpfn_checkpoints.py](graphpfn_checkpoints.py) for pinned LimiX weights and [ecoc.py](ecoc.py) for multiclass codebooks.
