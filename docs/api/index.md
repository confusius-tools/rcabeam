# API Reference

Complete reference documentation for the rcabeam API. The most used functions are
importable from `rcabeam` directly; GPU-only modules need the `gpu` extra and are
imported from their submodule.

<div class="grid cards" markdown>

- **[:lucide-box: Reconstruction](ensemble.md)**

    ---

    Beamforming channel ensembles into power, IQ, or separate RC and CR apertures.

- **[:lucide-grid-3x3: Geometry and Delays](sim.md)**

    ---

    The array geometry, point-target simulation, and per-frame delay-and-sum.

- **[:lucide-layers: Compounding](compounding.md)**

    ---

    Per-angle NumPy references of OPW, XDoppler, RC-FMAS and St-SW.

- **[:lucide-sigma: DMAS-CCF-ACF](dmas.md)**

    ---

    The NumPy reference and the approximate GPU hybrid.

- **[:lucide-filter: Clutter Filtering](clutter.md)**

    ---

    Temporal SVD filters on the CPU and the GPU.

- **[:lucide-gauge: Velocity](velocity.md)**

    ---

    Kasai and XDoppler axial velocity estimators.

- **[:lucide-waypoints: Backscatter Tensor Imaging](bti.md)**

    ---

    Cross-BTI and FMAS-BTI coherence maps and fiber orientation.

- **[:lucide-cpu: GPU Workspace](gpu.md)**

    ---

    Reusable GPU buffers for repeated OPW reconstructions.

- **[:lucide-binary: int16 IQ](iq.md)**

    ---

    Converting interleaved int16 IQ from the Verasonics BS sampling modes.

</div>
