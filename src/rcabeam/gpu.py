"""Reusable GPU buffers for repeated reconstructions (requires the `gpu` extra)."""

from __future__ import annotations

from operator import index
from threading import Lock
from typing import Literal

import cupy as cp
import numpy as np
from numpy.typing import NDArray

from rcabeam.ensemble import _METHODS, IQStorage, opw_voxel_order
from rcabeam.sim import (
    Interpolation,
    RCAGeometry,
    _check_acquisition,
    _check_interpolation,
    _fnumber_arg,
    _scan_coords,
)

# Voxels per tile of the geometry scratch buffer, and of the DMAS and St-SW ones; they must match the
# limits in bindings/python.cpp (ensemble_from_packed).
_GEOMETRY_TILE = 16384
_SMALL_TILE = 4096

PowerMethod = Literal["opw", "xdoppler", "rc_fmas", "dmas", "dmas_zhang", "st_sw"]


class EnsembleWorkspace:
    """GPU buffers to reconstruct the volume of one beamformer for a fixed acquisition and grid.

    Allocate once, then for each ensemble call `pack` (or `pack_int16`) and
    `reconstruct`. Geometry is copied at construction; make a new workspace when
    it changes. The volumes match `rcabeam.ensemble_pd_from_channels`.

    Parameters
    ----------
    channel_shape
        `(samples, channels, angles, frames)` of the RC and CR inputs, samples >= 2.
        Use an even frame count: with an odd one `opw`, `xdoppler` and `rc_fmas`
        fall back to a kernel that is about three times slower, with the same result.
    angles
        Steering angles in radians.
    t_start
        First sample time in seconds, scalar or one value per angle.
    grid
        Coordinate vectors `(x, z, y)` in meters.
    geom
        RCA geometry.
    method
        Beamformer: `opw`, `xdoppler`, `rc_fmas`, `dmas` (original mean response), `dmas_zhang` (mean squared response) or `st_sw`.
    k
        Interleaved angle subsets for St-SW, 2 to 4.
    iq_storage
        Precision of the packed samples. `float16` halves their memory but rounds
        them; arithmetic and outputs stay float32. OPW only.
    keep_iq
        Also keep the beamformed IQ of each reconstruction, readable as `iq`, to
        filter it before reducing it. OPW only; costs one `(voxels, frames)`
        complex64 buffer.
    interpolation
        Fast-time interpolation: `nearest`, `linear` or `cubic` (Catmull-Rom).

    Raises
    ------
    ValueError
        Shapes, geometry, method, storage, device or current stream are invalid.

    Notes
    -----
    Calls are synchronous, serialized, and must run on the construction device
    and the default CUDA stream. `reconstruct` and `iq` return the workspace's
    own buffers, which the next reconstruction overwrites: copy them to keep
    them. No clutter filter is applied: filter the channels before packing
    them, or the IQ of `keep_iq`.
    """

    def __init__(
        self,
        channel_shape: tuple[int, int, int, int],
        angles: NDArray[np.floating],
        t_start: float | NDArray[np.floating],
        grid: tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
        geom: RCAGeometry,
        *,
        method: PowerMethod = "opw",
        k: int = 2,
        iq_storage: IQStorage = "float32",
        keep_iq: bool = False,
        interpolation: Interpolation = "linear",
    ) -> None:
        """Validate and snapshot metadata, then allocate reusable device buffers."""
        if method not in ("opw", "xdoppler", "rc_fmas", "dmas", "dmas_zhang", "st_sw"):
            raise ValueError(f"Unknown method: {method}")
        stsw = method == "st_sw"
        if stsw and (k < 2 or k > 4 or len(angles) < k):
            raise ValueError("St-SW requires 2 <= k <= 4 and at least k angles")
        if iq_storage not in ("float32", "float16") or (iq_storage == "float16" and method != "opw"):
            raise ValueError("IQ storage must be float32, or float16 for OPW only")
        if keep_iq and method != "opw":
            raise ValueError("Only OPW can keep its IQ")
        starts = _check_acquisition(channel_shape, angles, t_start, grid, geom)
        self._interpolation = _check_interpolation(interpolation)
        self._channel_shape = tuple(index(n) for n in channel_shape)
        ns, nc, na, nt = self._channel_shape
        scan = _scan_coords(grid)
        vectors = [np.asarray(v, dtype=np.float32) for v in (geom.x_el, geom.y_el, angles, starts)]
        self._device = cp.cuda.Device().id
        self._check_context()
        self._lock = Lock()
        self._ready = False
        self._has_output = False
        self._method, self._k = _METHODS[method], index(k)
        self._half = iq_storage == "float16"
        self._constants = (float(geom.c), float(geom.fs), float(geom.f_demod), _fnumber_arg(geom))
        self._shape = (len(grid[0]), len(grid[1]), len(grid[2]))
        nv = len(scan)
        self._inverse = None
        # As in `ensemble_pd_from_channels`, these three visit voxels in small lateral patches, which
        # is faster; kept IQ stays in the usual order, since restoring it would take a second buffer.
        if method in ("opw", "xdoppler", "rc_fmas") and not keep_iq:
            order = opw_voxel_order(self._shape)
            scan = scan[order]
            inverse = np.empty_like(order)
            inverse[order] = np.arange(nv)
            self._inverse = cp.asarray(inverse)
        self._scan = cp.array(scan, dtype=cp.float32, order="C", copy=True)
        self._xe, self._ye, self._angles, self._starts = [cp.array(v, order="C", copy=True) for v in vectors]
        size = ns * nc * na * nt * (4 if self._half else 8)
        self._rc, self._cr = cp.empty(size, cp.uint8), cp.empty(size, cp.uint8)
        self._range_error = cp.empty(1, cp.int32)
        tile = min(nv, _SMALL_TILE if method in ("dmas", "dmas_zhang", "st_sw") else _GEOMETRY_TILE)
        self._geometry = cp.empty(2 * tile * (nc + na) * 16, cp.uint8)
        self._pd = cp.empty((nv, 2), cp.float32)
        self._signal = cp.empty((nv, nt), cp.complex64) if keep_iq else None
        self._weights = cp.empty(nv, cp.float32) if stsw else None
        self._scratch = cp.empty(tile * k * k * nt * 8, cp.uint8) if stsw else None
        self._volume = cp.empty(self._shape, cp.float32)
        cp.cuda.Stream.null.synchronize()

    def _check_context(self) -> None:
        """Reject a different CUDA device or nondefault stream before any work."""
        if cp.cuda.Device().id != self._device or cp.cuda.get_current_stream().ptr != 0:
            raise ValueError("Workspace requires its construction device and the default CUDA stream")

    def pack(self, rc: cp.ndarray, cr: cp.ndarray) -> None:
        """Copy RC and CR channel IQ into the workspace.

        Parameters
        ----------
        rc, cr
            Contiguous complex64 CuPy arrays of shape `channel_shape`, on the
            construction device and ready on the default stream.

        Raises
        ------
        ValueError
            Inputs, device or stream are invalid, or values overflow float16
            storage. After a failed pack, `reconstruct` raises until the next
            successful one.
        """
        from rcabeam._cuda_impl import pack_opw_channels

        with self._lock:
            self._ready = False
            self._has_output = False
            self._check_context()
            for data in (rc, cr):
                if not isinstance(data, cp.ndarray) or data.shape != self._channel_shape or data.dtype != cp.complex64:
                    raise ValueError("Inputs must be matching complex64 CUDA IQ arrays")
                if not data.flags.c_contiguous or data.device.id != self._device:
                    raise ValueError("Inputs must be contiguous and on the workspace device")
            pack_opw_channels(rc, cr, self._rc, self._cr, self._range_error, self._half)
            self._ready = True

    def pack_int16(self, rc: cp.ndarray, cr: cp.ndarray) -> None:
        """Copy interleaved int16 `(I, Q)` channels into the workspace as `I - jQ`.

        int16 data is half the size of complex64 to copy to the GPU. The sign of Q
        follows the Verasonics convention; see `rcabeam.iq`.

        Parameters
        ----------
        rc, cr
            Contiguous int16 CuPy arrays shaped `(samples, channels, angles, frames, 2)`,
            on the construction device and ready on the default stream.

        Raises
        ------
        ValueError
            Inputs, device or stream are invalid, or the storage is float16.
        """
        from rcabeam._cuda_impl import pack_opw_channels_int16

        with self._lock:
            self._ready = False
            self._has_output = False
            self._check_context()
            if self._half:
                raise ValueError("int16 input requires float32 IQ storage")
            for data in (rc, cr):
                if (
                    not isinstance(data, cp.ndarray)
                    or data.shape != (*self._channel_shape, 2)
                    or data.dtype != cp.int16
                ):
                    raise ValueError(
                        "Inputs must be matching int16 CUDA arrays shaped (samples, channels, angles, frames, 2)"
                    )
                if not data.flags.c_contiguous or data.device.id != self._device:
                    raise ValueError("Inputs must be contiguous and on the workspace device")
            pack_opw_channels_int16(rc, cr, self._rc, self._cr)
            self._ready = True

    def reconstruct(self) -> cp.ndarray:
        """Beamform the packed channels into the volume of the workspace method.

        Nothing is allocated, except one temporary volume for St-SW.

        Returns
        -------
        cupy.ndarray
            Float32 `(nx, nz, ny)` volume, overwritten by the next call.

        Raises
        ------
        RuntimeError
            No `pack` has succeeded, or the CUDA reconstruction fails.
        ValueError
            The current device or stream differs from the workspace context.
        """
        from rcabeam._cuda_impl import ensemble_from_packed

        with self._lock:
            self._check_context()
            if not self._ready:
                raise RuntimeError("Pack valid channels before reconstructing")
            self._has_output = False
            ensemble_from_packed(
                self._rc,
                self._cr,
                self._scan,
                self._xe,
                self._ye,
                self._angles,
                self._starts,
                self._pd,
                self._signal,
                self._weights,
                self._scratch,
                self._geometry,
                *self._channel_shape,
                *self._constants,
                self._method,
                self._k,
                self._half,
                self._interpolation,
            )
            flat = self._volume.reshape(-1)
            if self._inverse is None:
                flat[...] = self._pd[:, 0]
            else:
                cp.take(self._pd[:, 0], self._inverse, out=flat)
            if self._weights is not None:
                # As `ensemble_pd_from_channels`: the weights are normalized to a peak of one.
                peak = float(self._weights.max())
                if peak > 0:
                    self._volume *= (self._weights / peak).reshape(self._shape)
                else:
                    self._volume[...] = 0
            cp.cuda.Stream.null.synchronize()
            self._has_output = True
            return self._volume

    @property
    def iq(self) -> cp.ndarray:
        """Beamformed OPW IQ of the last reconstruction.

        Returns
        -------
        cupy.ndarray
            Complex64 `(nx, nz, ny, frames)` IQ, overwritten by the next reconstruction.

        Raises
        ------
        RuntimeError
            The workspace does not keep IQ, or no reconstruction has completed
            since the last `pack`.
        """
        with self._lock:
            if self._signal is None:
                raise RuntimeError("Construct the workspace with keep_iq=True to read IQ")
            if not self._has_output:
                raise RuntimeError("Reconstruct valid channels before reading IQ")
            return self._signal.reshape((*self._shape, self._channel_shape[-1]))
