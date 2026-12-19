"""Zhang et al., Ultrasonics 170, 108304. Independent pair sums and end-to-end checks."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from rcabeam import RCAGeometry, dmas_ccf_acf_frame, dmas_zhang_core, ensemble_pd_from_channels


@pytest.mark.parametrize("channels, angles", [(1, 1), (5, 8), (6, 32)])
def test_zhang_matches_explicit_channel_pairs(channels, angles, random_iq):
    rng = np.random.default_rng(746)
    # Index by aperture, voxel, channel and transmit angle.
    data = random_iq(rng, (2, 9, channels, angles), complex)
    data[:, 0, 1:] = 0
    sr, sq = data.sum(axis=-1)
    ar, aq = data.sum(axis=-2)
    y, wc, wa = dmas_zhang_core(sr, sq, ar, aq)

    s = np.concatenate((sr, sq), axis=-1)
    r = np.sqrt(np.abs(s)) * np.exp(1j * np.angle(s))
    pairs = sum(2 * (r[:, i] * r[:, j].conj()).real for i, j in combinations(range(2 * channels), 2))
    np.testing.assert_allclose(y, pairs, atol=1e-12)
    np.testing.assert_allclose(wc, abs(s.mean(axis=-1)) ** 2 / (abs(s) ** 2).mean(axis=-1))
    u, v = abs(ar.mean(axis=-1)), abs(aq.mean(axis=-1))
    variance = (ar.var(axis=-1) + aq.var(axis=-1)) / 2
    np.testing.assert_allclose(wa, u * v / ((u - v) ** 2 + u * v + variance))


def test_zhang_invalid_terms():
    s = np.array([[0, 0], [1, np.nan], [1, np.inf]], complex)
    for term in dmas_zhang_core(s, s, s, s):
        np.testing.assert_array_equal(term, 0)
    with pytest.raises(ValueError, match="matching"):
        dmas_zhang_core(s, s[:, :1], s, s)


def _unit_args(geom, values):
    zero = np.zeros(1)
    rc = np.broadcast_to(np.array(values, np.complex64), (3, len(geom.x_el), 1, len(values))).copy()
    return rc, rc.copy(), zero, 0.0, (zero, np.ones(1), zero), geom


@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=pytest.mark.cuda_extension)])
def test_zhang_signed_frame_and_power(unit_geometry, use_cuda):
    r, q, angles, start, grid, geom = _unit_args(unit_geometry, [1])
    q *= np.exp(2j * np.pi / 3)
    frame = dmas_ccf_acf_frame(
        r[..., 0], q[..., 0], angles, angles, start, start, grid, geom, method="dmas_zhang", use_cuda=use_cuda
    )
    for key, value in (("y_dmas", -1), ("w_ccf", 0.25), ("w_acf", 1), ("dmas_ccf_acf", -0.25)):
        np.testing.assert_allclose(frame[key], value, rtol=2e-6)
    args = (r, q, angles, start, grid, geom)
    np.testing.assert_allclose(ensemble_pd_from_channels(*args, method="dmas", use_cuda=use_cuda), 0)
    pd = ensemble_pd_from_channels(*args, method="dmas_zhang", use_cuda=use_cuda)
    np.testing.assert_allclose(pd, 1 / 16, rtol=3e-6)


@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=pytest.mark.cuda_extension)])
def test_zhang_physical_channel_count(unit_geometry, use_cuda):
    el = np.array([0.0, 1.0])
    args = _unit_args(replace(unit_geometry, x_el=el, y_el=el, fnumber=1), [1])
    # s = [1, 0, 1, 0], DMAS = 2, CCF = 1/2, ACF = 1.
    np.testing.assert_allclose(ensemble_pd_from_channels(*args, method="dmas_zhang", use_cuda=use_cuda), 1)


@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=pytest.mark.cuda_extension)])
@pytest.mark.parametrize("gain", [1e-12, 1.0, 1e12])
def test_zhang_reduction_and_gain(unit_geometry, use_cuda, gain):
    args = _unit_args(unit_geometry, np.array([1, 3]) * gain)
    original = ensemble_pd_from_channels(*args, method="dmas", use_cuda=use_cuda, frame_chunk=1)
    pd = ensemble_pd_from_channels(*args, method="dmas_zhang", use_cuda=use_cuda, frame_chunk=1)
    np.testing.assert_allclose(original, 2 * gain, rtol=3e-6)
    # Eq. (12) gives [2, 6] at unit gain. Average the squares, before any temporal averaging.
    np.testing.assert_allclose(pd, 20 * gain**2, rtol=3e-6)


@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=pytest.mark.cuda_extension)])
def test_zhang_nonfinite_output(unit_geometry, use_cuda):
    # The per-frame response fits FP32, but the power of 16 coherent channels does not.
    el = np.zeros(8)
    args = _unit_args(replace(unit_geometry, x_el=el, y_el=el), [1e17] * 35)
    result = ensemble_pd_from_channels(*args, method="dmas_zhang", use_cuda=use_cuda)
    np.testing.assert_array_equal(result, 0)


def test_zhang_empty_aperture(unit_geometry):
    geom = replace(unit_geometry, fnumber=1.0)
    r, q, angles, start, _, _ = _unit_args(geom, [1, 2, 3])
    grid = (np.ones(1), np.ones(1), np.ones(1))
    result = ensemble_pd_from_channels(r, q, angles, start, grid, geom, method="dmas_zhang", use_cuda=False)
    np.testing.assert_array_equal(result, 0)


@pytest.mark.cuda_extension
def test_zhang_cuda_signed_signal(unit_geometry):
    # The low-level C API can return the signed response before the power reduction.
    from rcabeam.ensemble import _run

    r, q, angles, start, grid, geom = _unit_args(unit_geometry, [1, 1])
    q[..., 1] *= np.exp(2j * np.pi / 3)
    pd, signal = _run(r, q, angles, start, grid, geom, "dmas_zhang", 2, True, None, "float32", "linear")
    np.testing.assert_allclose(signal.ravel(), [2, -0.25], rtol=3e-6)
    np.testing.assert_allclose(pd, (4 + 1 / 16) / 2, rtol=3e-6)


def test_numpy_dmas_batches(random_iq, opw_scene):
    angles, grid, geom = opw_scene
    rng = np.random.default_rng(112)
    r, q = random_iq(rng, (2, 48, 3, 4, 7))
    starts = np.linspace(0, 1e-6, len(angles))
    for method in ("dmas", "dmas_zhang"):
        frames = [
            dmas_ccf_acf_frame(a, b, angles, angles, starts, starts, grid, geom, method=method, use_cuda=False)[
                "dmas_ccf_acf"
            ]
            for a, b in zip(np.moveaxis(r, -1, 0), np.moveaxis(q, -1, 0), strict=True)
        ]
        expected = np.mean(np.square(frames) if method == "dmas_zhang" else frames, axis=0)
        pd = ensemble_pd_from_channels(r, q, angles, starts, grid, geom, method=method, use_cuda=False, frame_chunk=3)
        assert pd.dtype == np.float32
        np.testing.assert_allclose(pd, expected, rtol=1e-5, atol=1e-6 * expected.max())


@pytest.mark.cuda_extension
@pytest.mark.parametrize("na", [16, 17])
@pytest.mark.parametrize("interpolation", ["nearest", "linear", "cubic"])
def test_zhang_cuda_parity(random_iq, na, interpolation):
    # Exercise both sides of the register-tile limit and a partial second warp.
    el = np.array([-0.003, -0.001, 0, 0.002])
    geom = RCAGeometry(el, el[::-1], fs=2e6, f_demod=1e6)
    grid = (np.array([0.0, 0.0007]), np.array([0.0043, 0.0071]), np.array([-0.001, 0, 0.0015]))
    rc, cr = random_iq(np.random.default_rng(75), (2, 48, 4, na, 35))
    args = (rc, cr, np.linspace(-0.15, 0.15, na), np.linspace(0, 2e-6, na), grid, geom)
    expected = ensemble_pd_from_channels(*args, method="dmas_zhang", interpolation=interpolation, use_cuda=False)
    actual = ensemble_pd_from_channels(*args, method="dmas_zhang", interpolation=interpolation)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=float(1e-5 * expected.max()))


def test_numpy_dmas_rejects_bad_options(unit_geometry):
    args = _unit_args(unit_geometry, [1])
    with pytest.raises(ValueError, match="only dmas"):
        ensemble_pd_from_channels(*args, method="opw", use_cuda=False)
    with pytest.raises(ValueError, match="frame_chunk"):
        ensemble_pd_from_channels(*args, method="dmas_zhang", frame_chunk=0, use_cuda=False)
    with pytest.raises(ValueError, match="float32"):
        ensemble_pd_from_channels(*args, method="dmas_zhang", iq_storage="float16", use_cuda=False)
