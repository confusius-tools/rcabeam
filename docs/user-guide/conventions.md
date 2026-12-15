---
icon: lucide/ruler
---

# Conventions

## Apertures

A row-column array has \(N_x\) columns along \(x\) and \(N_y\) rows along \(y\). rcabeam expects two plane-wave
acquisitions:

RC
:   The rows transmit plane waves steered in the \(y\)–\(z\) plane; the columns receive. Element positions are
    `geom.x_el`.

CR
:   The columns transmit plane waves steered in the \(x\)–\(z\) plane; the rows receive. Element positions are
    `geom.y_el`.

The ensemble functions take RC and CR arrays of the same shape and the same steering angles.

## Shapes and units

| Quantity | Shape or type | Unit |
|---|---|---|
| Channel IQ (`rc`, `cr`) | complex64 `(samples, channels, angles, frames)`, C-contiguous | arbitrary |
| Grid | tuple of three vectors `(x, z, y)` | m |
| Volumes | `(nx, nz, ny)`, or `(nx, nz, ny, frames)` for IQ | |
| `angles` | `(angles,)` | rad |
| `t_start` | scalar or `(angles,)`: time of the first sample | s |
| `fs` | IQ sampling rate | Hz |
| `f_demod` | demodulation frequency | Hz |

\(z\) is depth and is positive into the medium. Frames are always the last axis.

## Time zero and delays

Time zero is when the steered plane wave crosses the origin. For a voxel \(\mathbf{r} = (x, z, y)\), angle \(\theta\)
and receive element \(n\), the RC round-trip time is

\[
\tau^{\mathrm{RC}}_{\theta n}(\mathbf{r}) = \frac{z\cos\theta + y\sin\theta}{c} + \frac{\sqrt{z^2 + (x - x_n)^2}}{c},
\]

and the CR time swaps \(x\) and \(y\):

\[
\tau^{\mathrm{CR}}_{\theta m}(\mathbf{r}) = \frac{z\cos\theta + x\sin\theta}{c} + \frac{\sqrt{z^2 + (y - y_m)^2}}{c}.
\]

The channel sample is read at the fractional index \((\tau - t_{0,\theta})\,f_s\), where \(t_{0,\theta}\) is
`t_start` for that angle. Samples outside the record contribute zero.

## IQ phase

An echo with round-trip time \(\tau\) carries the phase \(e^{-j 2\pi f_{\mathrm{demod}} \tau}\). The beamformers
remodulate each delayed sample to remove it:

\[
d_{\theta n}(\mathbf{r}, t) = a_n(\mathbf{r})\, s_{\theta n}\!\left(\tau_{\theta n}(\mathbf{r}), t\right)
e^{\,j 2\pi f_{\mathrm{demod}} \tau_{\theta n}(\mathbf{r})},
\]

where \(s_{\theta n}(\cdot, t)\) is the interpolated channel signal of frame \(t\) and \(a_n\) the receive apodization.
With this convention a scatterer moving away from the probe makes the slow-time phase fall (see
[Velocity](velocity.md)).

Interleaved int16 data from the Verasonics BS sampling modes is converted to \(I - jQ\). See
[`rcabeam.iq`](../api/iq.md) for what this assumes.

## Receive aperture

With an F-number \(F\), element \(n\) contributes to voxel \(\mathbf{r}\) only if

\[
|x - x_n| \le \frac{z}{2F}
\]

(\(|y - y_m|\) for CR), with rectangular apodization: \(a_n \in \{0, 1\}\). `fnumber=None` uses every element.

## Fast-time interpolation

`interpolation=` selects how channel IQ is read between samples. With \(p_k\) the samples around the fractional index
and \(w \in [0, 1)\) its fractional part:

`"nearest"`
:   \(p_0\) if \(w < 0.5\), otherwise \(p_1\).

`"linear"` (default)
:   \((1 - w)\,p_0 + w\,p_1\).

`"cubic"`
:   The Catmull-Rom spline through \(p_{-1}, p_0, p_1, p_2\):

    \[
    \tfrac12\left[2p_0 + (p_1 - p_{-1})\,w + (2p_{-1} - 5p_0 + 4p_1 - p_2)\,w^2 + (-p_{-1} + 3p_0 - 3p_1 + p_2)\,w^3\right].
    \]

Cubic is about 1.5 times slower than linear. It is much more accurate when the IQ sampling rate is close to the signal
bandwidth; `just validate-interpolation` measures the error against the sampling rate.

## Per-angle volumes

Summing the delayed channels gives one complex volume per angle and frame:

\[
A^{\mathrm{RC}}_\theta(\mathbf{r}, t) = \sum_{n} d^{\mathrm{RC}}_{\theta n}(\mathbf{r}, t),
\qquad
A^{\mathrm{CR}}_\theta(\mathbf{r}, t) = \sum_{m} d^{\mathrm{CR}}_{\theta m}(\mathbf{r}, t).
\]

[`delay_rca_channels`][rcabeam.sim.delay_rca_channels] returns these volumes for one frame. The
[beamformers](beamformers.md) combine them.
