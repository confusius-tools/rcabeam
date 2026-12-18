"""Faster approximate DMAS-CCF-ACF on the GPU.

Channels are delayed through tables at half-sample steps. The per-angle sums, used
by the ACF, are beamformed on three reference planes per aperture, interpolated in
depth with cubic splines and mapped from the nearest reference plane to the other
planes with the two-stage row-column method of Præsius, Jørgensen and Jensen,
"Real-Time Full-Volume Row-Column Imaging", IEEE TUFFC 72(1), 2025,
https://doi.org/10.1109/TUFFC.2024.3509683. That mapping was derived for
diverging waves; with plane waves it leaves a path error on the off-axis channels
that grows linearly with the distance to the reference plane, about
``distance * tan(angle / 2) / (8 * fnumber**2)``. One central plane gives about 0.3
wavelengths at 15 MHz and ±4 mm; three planes cut the distance, and the error, to a
third. Experimental: not validated on acquired data.
"""

from operator import index
from pathlib import Path

import cupy as cp
import numpy as np
from numpy.typing import NDArray

from rcabeam.sim import RCAGeometry, _check_acquisition

SAMPLES_PER_WAVELENGTH = 4  # Baseband reference planes are smooth, so far fewer samples than RF suffice.


def _plane_layout(axis, planes):
    """Return planes at the centers of ``planes`` equal segments, each coordinate's nearest plane and offset from it.

    An odd count keeps a plane at the center of the axis.
    """
    lo, hi = float(axis.min()), float(axis.max())
    centers = (lo + (np.arange(planes) + 0.5) * (hi - lo) / planes).astype(np.float32)
    nearest = np.abs(axis[:, None] - centers).argmin(axis=1)
    return centers, nearest, (axis - centers[nearest]).astype(np.float32)


def _plan(shape, angles, t_start, grid, geom, planes):
    """Validate the acquisition and build the reference-plane layout and padded depth axis."""
    starts = _check_acquisition(shape, angles, t_start, grid, geom)
    shape = tuple(index(n) for n in shape)
    axes = tuple(np.array(v, dtype=np.float32, copy=True) for v in grid)
    angles = np.array(angles, dtype=np.float32, copy=True)
    elements = tuple(np.array(v, dtype=np.float32, copy=True) for v in (geom.x_el, geom.y_el))
    if geom.f_demod <= 0:
        raise ValueError("Require a positive demodulation frequency")
    if np.any(axes[1] <= 0) or np.any(np.abs(angles) >= np.pi / 2):
        raise ValueError("Require positive depths and steering angles strictly within +/-pi/2")
    x, z, y = axes
    layouts = [_plane_layout(axis, planes) for axis in (x, y)]
    slopes = np.tan(angles / 2)
    shifts = np.concatenate([(offset[:, None] * slopes).ravel() for _, _, offset in layouts])
    dz = np.float32(geom.c / geom.f_demod / SAMPLES_PER_WAVELENGTH)
    if not np.isfinite(dz) or dz <= 0:
        raise ValueError("Reference-depth spacing is not representable in float32")
    z0 = np.float32(z.min() + shifts.min() - 2 * dz)
    end = float(z.max() + shifts.max() + 2 * dz)
    if not np.isfinite([z0, end]).all():
        raise ValueError("Mapped reference depths must be finite")
    if z0 <= 0:
        raise ValueError("Mapped reference planes reach nonpositive depths; reduce steering/FoV or increase depth")
    npz = int(np.ceil((end - z0) / dz)) + 1
    if max(*shape, *(len(v) for v in axes), npz) > np.iinfo(np.int32).max:
        raise ValueError("Plane dimensions must fit signed int32")
    plane_z = z0 + np.arange(npz, dtype=np.float32) * dz
    return angles, starts, axes, elements, layouts, slopes, plane_z


def _spline_factors(n):
    """Thomas factors for uniform not-a-knot spline, including endpoint rows."""
    upper, inverse = np.zeros(n, np.float32), np.zeros(n, np.float32)
    inverse[1] = inverse[-2] = 1 / 6
    for i in range(2, n - 2):
        inverse[i] = 1 / (4 - upper[i - 1])
        upper[i] = inverse[i]
    return upper, inverse


def _reference_wavenumbers(angles, geom):
    k = 2 * np.pi * geom.f_demod / geom.c
    theta = angles.astype(np.float64)
    return k * (1 + np.cos(theta)), k * np.sin(theta)


def _cuda_module():
    return cp.RawModule(code=Path(__file__).with_name("hybrid.cu").read_text())


def _pack(raw):
    return [cp.ascontiguousarray(cp.asarray(channel).transpose(1, 2, 0, 3)) for channel in raw]


def _delay_table(kernel, packed, tx, first, knots, step):
    """Delay every channel of one depth slab to ``knots`` half-sample steps, summed over angles."""
    nc, na, ns, nt = packed.shape
    lateral = tx.shape[1]
    entries = lateral * nc * knots
    buf = cp.empty((entries, nt), cp.complex64)
    kernel(
        (entries, (nt + 127) // 128),
        (128,),
        (packed, tx, buf, *map(np.int32, (ns, nc, na, nt, lateral, first, knots)), np.float32(step)),
    )
    return buf


def _plane_geometry(shape, grid, geom, angles, t_start, planes):
    a, starts, axes, elements, layouts, slopes, knots = _plan(shape, angles, t_start, grid, geom, planes)
    x, z, y = axes

    device_knots = cp.asarray(knots)
    kz, ku = _reference_wavenumbers(a, geom)
    plan = []
    for v, u, el, (centers, nearest, offset) in zip((x, y), (y, x), elements, layouts[::-1], strict=True):
        d = cp.asarray(v)[:, None, None] - cp.asarray(el)[:, None]
        r = cp.sqrt(device_knots**2 + d**2)
        excess = d**2 / ((r + device_knots) * geom.c)
        phase = 2 * np.pi * geom.f_demod * excess
        aperture = cp.ones_like(r) if geom.fnumber is None else abs(d) <= device_knots / (2 * geom.fnumber)
        prx = cp.stack((r * (geom.fs / geom.c), cp.cos(phase), cp.sin(phase), aperture), axis=-1)
        ptx = ((knots[None, :, None] * np.cos(a) + centers[:, None, None] * np.sin(a)) / geom.c - starts) * geom.fs
        dz = np.float32(geom.c / geom.f_demod / SAMPLES_PER_WAVELENGTH)
        pos = (z[:, None, None] + offset[:, None] * slopes - knots[0]) / dz
        phase = z[:, None, None] * kz + u[:, None] * ku
        tx = np.stack((pos, np.cos(phase), np.sin(phase), np.broadcast_to(nearest[:, None], pos.shape)), axis=-1)
        plan.append(tuple(cp.asarray(val, dtype=cp.float32) for val in (prx, ptx, tx)))
    return plan, len(knots)


def _slab_size(z, geom, wavelengths, limit):
    """Depth samples per slab spanning at most ``wavelengths``, between 1 and ``limit``.

    A slab shares one steering correction, whose phase error grows with the distance to the slab
    center, so the thickness is bounded rather than the sample count.
    """
    spacing = np.diff(z).max(initial=0.0)
    if spacing <= 0:
        return limit
    return int(np.clip(round(wavelengths * geom.c / geom.f_demod / spacing), 1, limit))


def _prepare(shape, grid, geom, angles, t_start, step, slab, planes, mod):
    """Precompute geometry shared by successive ensembles on this acquisition grid.

    ``slab`` is the number of depth samples per slab; None chooses it from the depth spacing.
    ``planes`` is the number of reference planes per aperture.
    """
    x, z, y = grid
    if np.any(np.diff(z) < 0):
        raise ValueError("Hybrid depth slabs require a nondecreasing depth axis")
    ns, nc, na, _ = shape
    starts = np.broadcast_to(np.asarray(t_start, dtype=np.float64), (na,))
    plan, nk = _plane_geometry(shape, grid, geom, angles, t_start, planes)
    if slab is None:
        slab = _slab_size(z, geom, HybridDmasWorkspace._SLAB_WAVELENGTHS, HybridDmasWorkspace._SLAB)
    channel, angle_plane, spline, finish = (
        mod.get_function(k) for k in ("channel_table", "angle_plane", "spline", "finish_hybrid")
    )
    upper, inv = map(cp.asarray, _spline_factors(nk))
    tables_rx = []
    anchors = []
    slab_sizes = []
    # Absolute sample coordinates shared across the slab, relative to its first depth.
    # The center is the anchor for the small angle-dependent residual delay/phase.
    anchor_id = np.minimum((np.arange(len(z)) // slab) * slab + slab // 2, len(z) - 1)
    dz = z - z[anchor_id]
    common_shift = (z - z[(np.arange(len(z)) // slab) * slab]) * (2 * geom.fs / geom.c)
    for v, u, el in ((x, y, geom.x_el), (y, x, geom.y_el)):
        # Incorporate the common steering rotation once per receive coefficient.
        dv = cp.asarray(v, dtype=cp.float32)[:, None] - cp.asarray(el, dtype=cp.float32)
        zz = cp.asarray(z, dtype=cp.float32)[:, None, None]
        receive = cp.sqrt(zz**2 + dv**2) / geom.c
        active = cp.ones_like(receive, dtype=bool) if geom.fnumber is None else abs(dv) <= zz / (2 * geom.fnumber)
        delta = (receive - zz / geom.c) * geom.fs + cp.asarray(common_shift)[:, None, None]
        phase = (receive + cp.asarray(dz)[:, None, None] / geom.c) * (2 * np.pi * geom.f_demod)
        delta = cp.where(active, delta, -1).astype(cp.float32)
        tables_rx.append(
            cp.stack(
                (delta, cp.cos(phase).astype(cp.float32), cp.sin(phase).astype(cp.float32), cp.zeros_like(delta)),
                axis=-1,
            )
        )
        slab_sizes.append(cp.asnumpy(delta.max(axis=(1, 2))).clip(0, None))
        za = z[anchor_id[::slab], None, None]
        steer = (za * np.cos(angles) + u[:, None] * np.sin(angles)) / geom.c
        sample = (steer + za / geom.c - starts) * geom.fs + (z[::slab, None, None] - za) * (2 * geom.fs / geom.c)
        phase = steer * (2 * np.pi * geom.f_demod)
        tx = np.stack((sample, np.cos(phase), np.sin(phase), np.zeros_like(sample)), axis=-1)
        anchors.append(cp.asarray(tx, dtype=cp.float32))
    counts = [
        int(np.ceil(max(v[first : first + slab].max() for v in slab_sizes) / step)) + 2
        for first in range(0, len(z), slab)
    ]

    def reconstruct(raw):
        nt = raw[0].shape[-1]
        packed = _pack(raw)
        plane_tables = []
        seconds = []
        for config, v in enumerate((x, y)):
            entries = len(v) * nk * na
            plane = cp.empty((planes * entries, nt), cp.complex64)
            second = cp.empty_like(plane)
            prx, ptx = plan[config][:2]
            for p in range(planes):
                angle_plane(
                    (entries, (nt + 127) // 128),
                    (128,),
                    (packed[config], prx, ptx[p], plane[p * entries :], *map(np.int32, (nk, nc, na, ns, nt))),
                )
            spline(
                ((planes * len(v) * na * nt + 127) // 128,),
                (128,),
                (plane, second, upper, inv, *map(np.int32, (planes * len(v), nk, na, nt, nt))),
            )
            plane_tables.append(plane)
            seconds.append(second)
        out = cp.zeros(tuple(map(len, grid)), cp.float32)
        for first in range(0, len(z), slab):
            depth = min(slab, len(z) - first)
            nq = counts[first // slab]
            channels = []
            for data, tx in zip(packed, anchors, strict=True):
                channels.append(_delay_table(channel, data, tx, first // slab, nq, step))
            finish(
                (depth * len(x) * len(y), (nt + 127) // 128),
                (128,),
                (
                    *channels,
                    *plane_tables,
                    *seconds,
                    tables_rx[0],
                    plan[0][2],
                    tables_rx[1],
                    plan[1][2],
                    out,
                    *map(np.int32, (len(x), len(z), len(y), nc, na, nt, first, nq, nk)),
                    np.float32(1 / step),
                    np.int32(1),  # Cubic-spline interpolation of the reference planes.
                ),
            )
        return out

    return reconstruct


class HybridDmasWorkspace:
    """Approximate frame-mean DMAS-CCF-ACF for a fixed acquisition and grid.

    The tables are built once; the output matches
    ``ensemble_pd_from_channels(method="dmas")`` approximately.

    Parameters
    ----------
    channel_shape
        `(samples, channels, angles, frames)` of the RC and CR inputs.
    angles
        Steering angles in radians, shared by RC and CR.
    t_start
        First sample time in seconds, scalar or one value per angle.
    grid
        Coordinate vectors `(x, z, y)` in meters; depth must be nondecreasing. Depth
        spacing above half a wavelength gives thinner slabs, so the accuracy holds
        but the reconstruction is slower.
    geom
        RCA geometry.
    frame_chunk
        Frames per batch, which bounds the GPU memory of the delay tables.

    Raises
    ------
    ValueError
        `frame_chunk` is not positive, or the geometry is invalid.
    """

    # Half-sample delay-table step, and depth slabs of at most 16 samples and 8 wavelengths (16 samples
    # at the default half-wavelength spacing).
    _STEP = 0.5
    _SLAB = 16
    _SLAB_WAVELENGTHS = 8
    # Three reference planes per aperture cut the worst-case error on a +-4 mm grid from 14% to 4% of
    # conventional DMAS for about 30% more time; an odd count keeps a plane at the grid center.
    _PLANES = 3

    def __init__(
        self,
        channel_shape: tuple[int, ...],
        angles: NDArray[np.floating],
        t_start: float | NDArray[np.floating],
        grid: tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
        geom: RCAGeometry,
        *,
        frame_chunk: int = 128,
    ) -> None:
        if index(frame_chunk) < 1:
            raise ValueError("DMAS frame chunk must be positive")
        self._shape = tuple(channel_shape)
        self._chunk = int(frame_chunk)
        self._grid_shape = tuple(len(axis) for axis in grid)
        self._reconstruct = _prepare(
            self._shape, grid, geom, np.asarray(angles), t_start, self._STEP, None, self._PLANES, _cuda_module()
        )

    def reconstruct(self, rc: cp.ndarray, cr: cp.ndarray) -> cp.ndarray:
        """Return the frame-mean response.

        Parameters
        ----------
        rc, cr
            Complex64 CuPy channel ensembles of shape `channel_shape`.

        Returns
        -------
        cupy.ndarray
            Float32 response with shape `(nx, nz, ny)`.

        Raises
        ------
        ValueError
            An input shape differs from `channel_shape`, or an input is not complex64.
        """
        if rc.shape != self._shape or cr.shape != self._shape:
            raise ValueError("RC and CR must match the workspace channel shape")
        # The kernels read raw float2 pairs, so complex128 would be silently misread.
        if rc.dtype != cp.complex64 or cr.dtype != cp.complex64:
            raise ValueError("RC and CR must be complex64")
        frames = self._shape[-1]
        total = cp.zeros(self._grid_shape, cp.float64)
        for start in range(0, frames, self._chunk):
            block = (rc[..., start : start + self._chunk], cr[..., start : start + self._chunk])
            total += block[0].shape[-1] * self._reconstruct(block)
        return (total / frames).astype(cp.float32)
