---
icon: lucide/gauge
---

# Velocity

[`rcabeam.velocity`](../api/velocity.md) estimates the axial velocity \(v\) of each voxel from the slow-time phase of
clutter-filtered IQ. Velocities are in m/s and positive away from the probe.

## Phase convention

An echo from depth \(z\) carries the phase \(e^{-j 2\pi f_0 (2z/c)}\) (see [Conventions](conventions.md#iq-phase)).
A scatterer moving away at \(v\) travels \(vT\) between two volumes \(T\) apart, so the phase changes by

\[
\Delta\phi = -\frac{4\pi f_0 v T}{c}.
\]

\(f_0\) is the center frequency of the received signal, which need not equal `f_demod`.

## Kasai estimator

The lag-one autocorrelation estimator[^kasai] takes the phase of the slow-time autocorrelation of one IQ signal \(x\):

\[
R_1 = \sum_{i} x_{i+1}\, x_i^*,
\qquad
v = -\frac{c\, \angle R_1}{4\pi f_0 T}.
\]

Velocities alias beyond the Nyquist velocity \(v_N = c / (4 f_0 T)\).

```python
from rcabeam import kasai_velocity

v = kasai_velocity(filtered_iq, volume_period=T, f0=15e6)  # (nx, nz, ny)
```

## XDoppler estimator

The XDoppler estimator[^leroy] correlates the separately compounded apertures. RC volume \(i\) is acquired at \(iT\)
and CR volume \(i\) half a period later, so each cross-correlation spans half a lag:

\[
R_a = \sum_i \mathrm{CR}_i\, \mathrm{RC}_i^*,
\qquad
R_b = \sum_i \mathrm{RC}_{i+1}\, \mathrm{CR}_i^* .
\]

Each phase is \(\Delta\phi/2\) plus an offset \(\pm\phi_0(\mathbf{r})\) that depends on the voxel and would hide
the Doppler shift on its own. The offsets have opposite signs, so adding the phases cancels them:

\[
v = -\frac{c\,\big(\angle R_a + \angle R_b\big)}{4\pi f_0 T}.
\]

Each phase spans only half a lag, so the Nyquist velocity is nominally twice Kasai's, \(c / (2 f_0 T)\); a large
offset \(\phi_0\) lowers it. `window=` averages \(R_a\) and \(R_b\) over a cube of voxels before taking the phase (the
paper uses 3).

```python
from rcabeam import beamform_apertures, svd_clutter_filter, xdoppler_velocity

r, q = beamform_apertures(rc, cr, angles, t_start, grid, geom)
r, q = (svd_clutter_filter(a, rank_start=10) for a in (r, q))
v = xdoppler_velocity(r, q, volume_period=T, f0=15e6, window=3)
```

[`nyquist_velocity`][rcabeam.velocity.nyquist_velocity] returns \(v_N\) for either estimator.

!!! note "Sign convention"

    The paper writes its formulas with the opposite sign of the phase exponent. rcabeam uses the conjugate products
    above, which give a positive velocity for motion away from the probe under its own IQ convention.

[^kasai]: C. Kasai, K. Namekawa, A. Koyano and R. Omoto, "Real-Time Two-Dimensional Blood Flow Imaging Using an
    Autocorrelation Technique", *IEEE Trans. Sonics Ultrason.* 32(3), 458–464, 1985.
    [doi:10.1109/T-SU.1985.31615](https://doi.org/10.1109/T-SU.1985.31615)
[^leroy]: H. Leroy et al., "Revisiting XDoppler estimator for high spatiotemporal resolution volumetric axial velocity
    measurement using row-column arrays", *Ultrasonics* 166, 108126, 2026.
    [doi:10.1016/j.ultras.2026.108126](https://doi.org/10.1016/j.ultras.2026.108126)
