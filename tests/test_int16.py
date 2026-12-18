"""Interleaved int16 IQ: NumPy reference and the GPU packer."""

import numpy as np
import pytest

from rcabeam import RCAGeometry
from rcabeam.iq import iq_from_int16


def test_sign_follows_the_verasonics_convention():
    raw = np.array([[[3, 5]], [[-2, 7]]], np.int16)
    np.testing.assert_array_equal(iq_from_int16(raw), np.array([[3 - 5j], [-2 - 7j]], np.complex64))


@pytest.mark.cuda_extension
def test_gpu_packer_matches_reference():
    cp = pytest.importorskip("cupy")
    from rcabeam.gpu import EnsembleWorkspace

    rng = np.random.default_rng(5)
    shape = (40, 6, 3, 4)
    el = np.linspace(-1e-3, 1e-3, shape[1])
    geom = RCAGeometry(x_el=el, y_el=el, fs=15e6, f_demod=15e6, fnumber=1)
    grid = (np.linspace(-1e-3, 1e-3, 3), np.linspace(3e-3, 6e-3, 5), np.linspace(-1e-3, 1e-3, 3))
    angles = np.array([-0.1, 0.0, 0.1])
    rc = rng.integers(-3000, 3000, (*shape, 2), dtype=np.int16)
    cr = rng.integers(-3000, 3000, (*shape, 2), dtype=np.int16)
    workspace = EnsembleWorkspace(shape, angles, 4e-6, grid, geom, keep_iq=True)
    workspace.pack_int16(cp.asarray(rc), cp.asarray(cr))
    workspace.reconstruct()
    got = cp.asnumpy(workspace.iq)

    reference = EnsembleWorkspace(shape, angles, 4e-6, grid, geom, keep_iq=True)
    reference.pack(cp.asarray(iq_from_int16(rc)), cp.asarray(iq_from_int16(cr)))
    reference.reconstruct()
    expected = cp.asnumpy(reference.iq)
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4 * np.abs(expected).max())


@pytest.mark.cuda_extension
def test_gpu_packer_rejects_bad_inputs():
    cp = pytest.importorskip("cupy")
    from rcabeam.gpu import EnsembleWorkspace

    shape = (8, 2, 1, 2)
    el = np.linspace(-1e-4, 1e-4, 2)
    geom = RCAGeometry(x_el=el, y_el=el, fs=15e6, f_demod=15e6)
    grid = (np.zeros(1), np.array([4e-3]), np.zeros(1))
    workspace = EnsembleWorkspace(shape, np.zeros(1), 0.0, grid, geom)
    good = cp.zeros((*shape, 2), cp.int16)
    for bad in (cp.zeros(shape, cp.complex64), cp.zeros((*shape, 2), cp.float32), cp.zeros((*shape, 3), cp.int16)):
        with pytest.raises(ValueError, match="int16"):
            workspace.pack_int16(bad, good)
    with pytest.raises(ValueError, match="float32"):
        EnsembleWorkspace(shape, np.zeros(1), 0.0, grid, geom, iq_storage="float16").pack_int16(good, good)
    with pytest.raises(RuntimeError, match="Pack"):
        workspace.reconstruct()
