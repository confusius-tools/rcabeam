# rcabeam

Experimental beamforming for row-column-array (RCA) ultrasound, with CUDA kernels, Python bindings and NumPy reference
implementations.

!!! warning "Synthetic validation only"

    rcabeam has been validated on simulated acquisitions only. Its performance and its sensitivity to weak flow on
    acquired data are open questions.

## What it does

rcabeam reconstructs 3-D volumes from the two orthogonal apertures of a row-column array: row-transmit/column-receive
(RC) and column-transmit/row-receive (CR) plane-wave ensembles. It provides:

- **Six beamformers** for power Doppler: OPW, XDoppler, RC-FMAS, St-SW, DMAS-CCF-ACF and an approximate GPU variant of
  DMAS-CCF-ACF. See [Beamformers](guide/beamformers.md).
- **Temporal SVD clutter filters** on the CPU and on the GPU, including filtering of channel data. See
  [Clutter Filtering](guide/clutter.md).
- **Axial velocity** with the Kasai and XDoppler estimators. See [Velocity](guide/velocity.md).
- **Backscatter tensor imaging** for row-column arrays (Cross-BTI and FMAS-BTI). See
  [Backscatter Tensor Imaging](guide/bti.md).
- **Reusable GPU buffers** for repeated reconstructions, int16 input and a C API. See
  [Performance](guide/performance.md).

## Minimal example

```python
from rcabeam import RCAGeometry, ensemble_pd_from_channels

geom = RCAGeometry(x_el=x_elements, y_el=y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
```

`rc` and `cr` are complex64 arrays shaped `(samples, channels, angles, frames)`. [Conventions](conventions.md) lists
the shapes, units and sign conventions, and the [Quickstart](quickstart.md) runs a complete example.
