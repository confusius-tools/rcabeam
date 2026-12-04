# API Reference

The most used functions are importable from `rcabeam` directly. GPU-only modules need the `gpu` extra and are imported
from their submodule.

| Page | Module | Contents |
|---|---|---|
| [Reconstruction](ensemble.md) | `rcabeam.ensemble` | Beamform channel ensembles: power, IQ, separate apertures. |
| [Geometry and Delays](sim.md) | `rcabeam.sim` | `RCAGeometry`, point simulation, per-frame delay-and-sum. |
| [Compounding](compounding.md) | `rcabeam.opw`, `xdoppler`, `fmas`, `stsw`, `power` | Per-angle references of each beamformer. |
| [DMAS-CCF-ACF](dmas.md) | `rcabeam.dmas` | NumPy reference and GPU hybrid. |
| [Clutter Filtering](clutter.md) | `rcabeam.clutter`, `rcabeam.gpu_clutter` | Temporal SVD filters on CPU and GPU. |
| [Velocity](velocity.md) | `rcabeam.velocity` | Kasai and XDoppler axial velocity. |
| [BTI](bti.md) | `rcabeam.bti` | Cross-BTI and FMAS-BTI. |
| [GPU Workspace](gpu.md) | `rcabeam.gpu` | Reusable OPW buffers. |
| [int16 IQ](iq.md) | `rcabeam.iq` | Interleaved int16 conversion. |
