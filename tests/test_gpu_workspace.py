"""Persistent workspace ownership, precision, traversal, and context regression checks."""

from typing import NoReturn

import numpy as np
import pytest

from rcabeam import RCAGeometry, beamform_ensemble, ensemble_pd_from_channels

cp = pytest.importorskip("cupy")
from rcabeam.gpu import EnsembleWorkspace  # noqa: E402

pytestmark = pytest.mark.cuda_extension


def _reject_device_allocation(size: int) -> NoReturn:
    """Reject device allocations during warmed reconstruction."""
    raise AssertionError(f"Unexpected device allocation: {size} bytes")


@pytest.mark.parametrize("storage", ["float32", "float16"])
@pytest.mark.parametrize("frames", [3, 8, 66])
def test_workspace_keeps_iq_and_reuses_buffers(storage: str, frames: int, random_iq, opw_scene) -> None:
    """Packing and repeat reconstruction preserve the IQ, its power and buffer identity."""
    angles, grid, geom = opw_scene
    rng = np.random.default_rng(222)
    shape = (48, 3, 4, frames)
    rc, cr = random_iq(rng, shape), random_iq(rng, shape)
    expected = beamform_ensemble(rc, cr, angles, 1e-6, grid, geom, iq_storage=storage)  # ty: ignore[invalid-argument-type]
    workspace = EnsembleWorkspace(shape, angles, 1e-6, grid, geom, iq_storage=storage, keep_iq=True)  # ty: ignore[invalid-argument-type]
    with pytest.raises(RuntimeError, match="Pack"):
        workspace.reconstruct()
    workspace.pack(cp.asarray(rc), cp.asarray(cr))
    power = workspace.reconstruct()
    actual = workspace.iq
    np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(power), np.mean(abs(expected) ** 2, axis=-1), rtol=1e-4, atol=1e-4)
    pointer = actual.data.ptr
    angles[:] = 999  # Metadata must be a construction-time snapshot.
    with cp.cuda.using_allocator(_reject_device_allocation):
        workspace.reconstruct()
    assert workspace.iq.data.ptr == pointer
    np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=1e-4, atol=1e-4)
    workspace.pack(cp.asarray(rc * 2), cp.asarray(cr * 2))
    workspace.reconstruct()
    np.testing.assert_allclose(cp.asnumpy(actual), expected * 2, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("method", ["opw", "xdoppler", "rc_fmas", "dmas", "dmas_zhang", "st_sw"])
@pytest.mark.parametrize("frames", [3, 8])
def test_ensemble_workspace_matches_one_shot_calls(method: str, frames: int, random_iq, opw_scene) -> None:
    """Every method reproduces `ensemble_pd_from_channels` and reuses its buffers between ensembles."""
    angles, grid, geom = opw_scene
    rng = np.random.default_rng(223)
    shape = (48, 3, 4, frames)
    rc, cr = random_iq(rng, shape), random_iq(rng, shape)
    workspace = EnsembleWorkspace(shape, angles, 1e-6, grid, geom, method=method)  # ty: ignore[invalid-argument-type]
    with pytest.raises(RuntimeError, match="Pack"):
        workspace.reconstruct()
    pointer = None
    for gain in (1, 2):
        expected = ensemble_pd_from_channels(gain * rc, gain * cr, angles, 1e-6, grid, geom, method=method)  # ty: ignore[invalid-argument-type]
        workspace.pack(cp.asarray(gain * rc), cp.asarray(gain * cr))
        if pointer is None or method == "st_sw":  # St-SW allocates one temporary volume.
            actual = workspace.reconstruct()
        else:
            with cp.cuda.using_allocator(_reject_device_allocation):
                actual = workspace.reconstruct()
        assert pointer in (None, actual.data.ptr)
        pointer = actual.data.ptr
        np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=1e-4, atol=1e-4 * gain**2)


def test_ensemble_workspace_rejects_invalid_methods(opw_scene) -> None:
    angles, grid, geom = opw_scene
    with pytest.raises(ValueError, match="Unknown method"):
        EnsembleWorkspace((48, 3, 4, 8), angles, 1e-6, grid, geom, method="dmas_hybrid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="St-SW"):
        EnsembleWorkspace((48, 3, 4, 8), angles, 1e-6, grid, geom, method="st_sw", k=5)
    with pytest.raises(ValueError, match="IQ storage"):
        EnsembleWorkspace((48, 3, 4, 8), angles, 1e-6, grid, geom, method="xdoppler", iq_storage="float16")
    with pytest.raises(ValueError, match="keep its IQ"):
        EnsembleWorkspace((48, 3, 4, 8), angles, 1e-6, grid, geom, method="xdoppler", keep_iq=True)


def test_workspace_rejects_stale_packs_and_streams() -> None:
    """Failed packing disables reconstruction, and nondefault streams are rejected."""
    shape = (48, 1, 1, 3)
    axis = np.array([0.0])
    geom = RCAGeometry(axis, axis, fs=2e6, f_demod=1e6)
    grid = (axis, np.array([0.005]), axis)
    data = cp.zeros(shape, cp.complex64)
    workspace = EnsembleWorkspace(shape, axis, 0.0, grid, geom, iq_storage="float16", keep_iq=True)
    workspace.pack(data, data)
    workspace.reconstruct()
    data[0, 0, 0, 0] = 70000
    with pytest.raises(ValueError, match="FP16 IQ"):
        workspace.pack(data, data)
    with pytest.raises(RuntimeError, match="Pack"):
        workspace.reconstruct()
    with pytest.raises(RuntimeError, match="reading IQ"):
        _ = workspace.iq
    with pytest.raises(RuntimeError, match="keep_iq"):
        _ = EnsembleWorkspace(shape, axis, 0.0, grid, geom).iq
    with pytest.raises(ValueError, match="complex64 CUDA"):
        workspace.pack(np.zeros(shape, np.complex64), data)
    with cp.cuda.Stream(non_blocking=True), pytest.raises(ValueError, match="default CUDA stream"):
        workspace.reconstruct()
    with pytest.raises(ValueError, match="IQ storage"):
        EnsembleWorkspace(shape, axis, 0.0, grid, geom, iq_storage="invalid")  # ty: ignore[invalid-argument-type]


def test_workspace_spatial_tile_boundary(random_iq) -> None:
    """A partial geometry tile and odd lateral tails scatter into canonical output."""
    shape = (32, 2, 2, 8)
    rc = random_iq(np.random.default_rng(22), shape)
    el = np.array([-0.001, 0.001])
    angles = np.array([-0.1, 0.1])
    grid = (np.linspace(-0.001, 0.001, 65), np.array([0.005]), np.linspace(-0.001, 0.001, 253))
    geom = RCAGeometry(el, el, fs=2e6, f_demod=1e6)
    workspace = EnsembleWorkspace(shape, angles, 0.0, grid, geom)
    workspace.pack(cp.asarray(rc), cp.asarray(rc))
    expected = np.mean(abs(beamform_ensemble(rc, rc, angles, 0.0, grid, geom)) ** 2, axis=-1)
    np.testing.assert_allclose(cp.asnumpy(workspace.reconstruct()), expected, rtol=1e-4, atol=1e-4)
