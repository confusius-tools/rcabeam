---
icon: lucide/zap
---

# Quickstart

This example simulates one point scatterer on a small row-column array, beamforms it with OPW and checks where the
peak lands. It is `examples/quickstart.py`, which you can run with `just quickstart`. It needs a CUDA GPU.

## Geometry

```python
import numpy as np

from rcabeam import RCAGeometry, ensemble_pd_from_channels, simulate_point

elements = (np.arange(32) - 15.5) * 0.11e-3  # 32 elements at a 110 µm pitch, centered on 0.
geom = RCAGeometry(x_el=elements, y_el=elements, fs=15e6, f_demod=15e6, fnumber=1)
```

[`RCAGeometry`][rcabeam.sim.RCAGeometry] holds the element positions, the sound speed `c`, the IQ sampling rate `fs`,
the demodulation frequency `f_demod` and the receive F-number. `x_el` are the positions of the columns, which receive
in RC; `y_el` are those of the rows, which receive in CR.

## Channel data

```python
angles = np.deg2rad(np.linspace(-8, 8, 8))
t_start, samples = 8e-6, 100
point = (0.3e-3, 8e-3, -0.2e-3)  # (x, z, y) in meters.

rc, cr = (
    simulate_point(geom, angles, point, samples, t_start, config, bandwidth_hz=12e6)[..., None]
    for config in ("RC", "CR")
)
```

[`simulate_point`][rcabeam.sim.simulate_point] returns `(samples, channels, angles)`; the trailing `None` adds a
frame axis of length 1. Real data use the same layout: one array per aperture, frames last.

## Reconstruction

```python
x = np.linspace(-1e-3, 1e-3, 41)
z = np.linspace(7e-3, 9e-3, 41)
y = np.linspace(-1e-3, 1e-3, 41)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (41, 41, 41)

peak = np.unravel_index(power.argmax(), power.shape)
print(x[peak[0]], z[peak[1]], y[peak[2]])  # Close to the scatterer.
```

The grid is given as three coordinate vectors and the output is indexed `(x, z, y)`.

## Next steps

- Use `method=` to choose another [beamformer](beamformers.md).
- On real data, [filter clutter](clutter.md) before computing power: get the IQ with
  [`beamform_ensemble`][rcabeam.ensemble.beamform_ensemble] instead.
- For many ensembles of the same shape, reuse GPU buffers with
  [`OpwWorkspace`][rcabeam.gpu.OpwWorkspace] (see [Performance](performance.md)).
