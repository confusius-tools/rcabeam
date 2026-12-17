"""Reusable GPU buffers for repeated OPW reconstructions (requires the `gpu` extra)."""

from __future__ import annotations

from operator import index
from threading import Lock

import cupy as cp
import numpy as np
from numpy.typing import NDArray

from rcabeam.ensemble import IQStorage, opw_voxel_order
from rcabeam.sim import (
    Interpolation,
    RCAGeometry,
    _check_acquisition,
    _check_interpolation,
    _fnumber_arg,
    _scan_coords,
)

# Voxels per tile of the geometry scratch buffer; must match `tile` in bindings/python.cpp (opw_from_packed).
_GEOMETRY_TILE = 16384


class OpwWorkspace:
    """GPU buffers to reconstruct OPW IQ and power for a fixed acquisition and grid.

    Allocate once, then for each ensemble call `pack` (or `pack_int16`) and
    `reconstruct`. Geometry is copied at construction; make a new workspace when
    it changes.

    Parameters
    ----------
    channel_shape
        `(samples, channels, angles, frames)` of the RC and CR inputs, samples >= 2.
        Use an even frame count: an odd one falls back to a kernel that is about
        three times slower, with the same result.
    angles
        Steering angles in radians.
    t_start
        First sample time in seconds, scalar or one value per angle.
    grid
        Coordinate vectors `(x, z, y)` in meters.
    geom
        RCA geometry.
    iq_storage
        Precision of the packed samples. `float16` halves their memory but rounds
        them; arithmetic and outputs stay float32.
    spatial_order
        Visit voxels in small lateral patches, which can be faster, and restore
        the usual order afterwards. Costs one more IQ buffer.
    interpolation
        Fast-time interpolation: `nearest`, `linear` or `cubic` (Catmull-Rom).

    Raises
    ------
    ValueError
        Shapes, geometry, storage, device or current stream are invalid.

    Notes
    -----
    Calls are synchronous, serialized, and must run on the construction device
    and the default CUDA stream. `reconstruct` and `power` return the
    workspace's own buffers, which the next reconstruction overwrites: copy them
    to keep them. `power` is not clutter filtered.
    """

    def __init__(
        self,
        channel_shape: tuple[int, int, int, int],
        angles: NDArray[np.floating],
        t_start: float | NDArray[np.floating],
        grid: tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
        geom: RCAGeometry,
        *,
        iq_storage: IQStorage = "float32",
        spatial_order: bool = False,
        interpolation: Interpolation = "linear",
    ) -> None:
        """Validate and snapshot metadata, then allocate reusable device buffers."""
        starts = _check_acquisition(channel_shape, angles, t_start, grid, geom)
        if iq_storage not in ("float32", "float16"):
            raise ValueError("IQ storage must be float32 or float16")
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
        self._half = iq_storage == "float16"
        self._constants = (float(geom.c), float(geom.fs), float(geom.f_demod), _fnumber_arg(geom))
        self._shape = (len(grid[0]), len(grid[1]), len(grid[2]))
        nv = len(scan)
        self._inverse = None
        if spatial_order:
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
        self._geometry = cp.empty(2 * min(nv, _GEOMETRY_TILE) * (nc + na) * 16, cp.uint8)
        self._pd = cp.empty((nv, 2), cp.float32)
        self._signal = cp.empty((nv, nt), cp.complex64)
        self._canonical_pd = cp.empty_like(self._pd) if spatial_order else self._pd
        self._iq = (
            cp.empty((*self._shape, nt), cp.complex64) if spatial_order else self._signal.reshape((*self._shape, nt))
        )
        cp.cuda.Stream.null.synchronize()

    def _check_context(self) -> None:
        """Reject a different CUDA device or nondefault stream before any work."""
        if cp.cuda.Device().id != self._device or cp.cuda.get_current_stream().ptr != 0:
            raise ValueError("Workspace requires its construction device and the default CUDA stream")

    @property
    def power(self) -> cp.ndarray:
        """Unfiltered power of the last reconstruction.

        Returns
        -------
        cupy.ndarray
            Float32 `(nx, nz, ny)` power, overwritten by the next reconstruction.

        Raises
        ------
        RuntimeError
            No reconstruction has completed since the last `pack`.
        """
        with self._lock:
            if not self._has_output:
                raise RuntimeError("Reconstruct valid channels before reading power")
            return self._canonical_pd[:, 0].reshape(self._shape)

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
        """Beamform the packed channels into OPW IQ, without allocating.

        Returns
        -------
        cupy.ndarray
            Complex64 `(nx, nz, ny, frames)` IQ, overwritten by the next call.

        Raises
        ------
        RuntimeError
            No `pack` has succeeded, or the CUDA reconstruction fails.
        ValueError
            The current device or stream differs from the workspace context.
        """
        from rcabeam._cuda_impl import opw_from_packed

        with self._lock:
            self._check_context()
            if not self._ready:
                raise RuntimeError("Pack valid channels before reconstructing")
            self._has_output = False
            opw_from_packed(
                self._rc,
                self._cr,
                self._scan,
                self._xe,
                self._ye,
                self._angles,
                self._starts,
                self._pd,
                self._signal,
                self._geometry,
                *self._channel_shape,
                *self._constants,
                self._half,
                self._interpolation,
            )
            if self._inverse is not None:
                cp.take(self._signal, self._inverse, axis=0, out=self._iq.reshape(self._signal.shape))
                cp.take(self._pd, self._inverse, axis=0, out=self._canonical_pd)
                cp.cuda.Stream.null.synchronize()
            self._has_output = True
            return self._iq
