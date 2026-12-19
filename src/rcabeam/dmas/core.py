"""DMAS-CCF-ACF beamformers for delayed RCA channel data."""

from __future__ import annotations

from typing import Literal

import numpy as np

from rcabeam.fmas import signed_sqrt
from rcabeam.sim import RCAGeometry, delay_rca_channel_data


def dmas_bruteforce(s: np.ndarray) -> np.ndarray:
    """Compute DMAS from its pairwise definition, for testing.

    Sums ``2 Re(r_i conj(r_j))`` over channel pairs ``i < j``, with ``r`` the
    signed square root of ``s``.

    Parameters
    ----------
    s
        Delayed channel data with shape `(..., n_channels)`.

    Returns
    -------
    np.ndarray
        Real DMAS response with shape `(...)`.
    """
    st = signed_sqrt(s)
    out = np.zeros(s.shape[:-1], dtype=st.dtype)
    for i in range(s.shape[-1] - 1):
        for j in range(i + 1, s.shape[-1]):
            out = out + st[..., i] * np.conj(st[..., j]) + st[..., j] * np.conj(st[..., i])
    return out.real


def dmas_ccf_acf_core(
    s_rc: np.ndarray,
    s_cr: np.ndarray,
    a_rc: np.ndarray,
    a_cr: np.ndarray,
    *,
    ccf_norm: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute voxel-wise DMAS, CCF, and ACF terms.

    The CCF is ``max(CF - 1/N, 0)``, where ``CF = |sum r|^2 / (N sum |r|^2)`` is the
    coherence factor of the signed-square-root channels ``r`` and ``N`` their
    count. Subtracting ``1/N`` removes the diagonal terms that DMAS leaves out, so
    ``w_ccf * y_dmas`` is near zero on incoherent channels. Passing the number of
    channels inside the F-number aperture as ``ccf_norm`` keeps ``w_ccf`` near 1
    on a focused target at every depth.

    Parameters
    ----------
    s_rc
        RC angle-compounded delayed channel data with shape `(..., n_channels)`.
    s_cr
        CR angle-compounded delayed channel data with shape `(..., n_channels)`.
    a_rc
        RC per-angle DAS volumes with shape `(..., n_angles)`.
    a_cr
        CR per-angle DAS volumes with shape `(..., n_angles)`.
    ccf_norm
        Number of channels in the CCF denominator. Defaults to the total channel count.

    Returns
    -------
    y_dmas
        Real DMAS response.
    w_ccf
        Channel coherence factor of the pooled RC and CR channels.
    w_acf
        Aperture cross-coherence factor between the RC and CR per-angle volumes.
    """
    s = np.concatenate([s_rc, s_cr], axis=-1)
    st = signed_sqrt(s)
    y_dmas = np.abs(st.sum(axis=-1)) ** 2 - np.sum(np.abs(st) ** 2, axis=-1)
    dmas_energy = np.maximum(y_dmas, 0)
    norm = s.shape[-1] if ccf_norm is None else ccf_norm
    with np.errstate(divide="ignore", invalid="ignore"):
        w_ccf = dmas_energy / norm / np.sum(np.abs(s), axis=-1)

    w_acf = _acf(a_rc, a_cr)

    return (
        np.where(np.isfinite(y_dmas), y_dmas, 0),
        np.where(np.isfinite(w_ccf), w_ccf, 0),
        np.where(np.isfinite(w_acf), w_acf, 0),
    )


def _acf(a_rc: np.ndarray, a_cr: np.ndarray) -> np.ndarray:
    """Eq. (11), with population variance over the transmit angles."""
    mu_rc = a_rc.mean(axis=-1)
    mu_cr = a_cr.mean(axis=-1)
    var_rc = np.mean(np.abs(a_rc - mu_rc[..., None]) ** 2, axis=-1)
    var_cr = np.mean(np.abs(a_cr - mu_cr[..., None]) ** 2, axis=-1)
    num = np.abs(mu_rc * np.conj(mu_cr))
    den = np.abs(mu_rc) ** 2 + np.abs(mu_cr) ** 2 + (var_rc + var_cr) / 2 - num
    with np.errstate(divide="ignore", invalid="ignore"):
        w_acf = num / den
    return w_acf


def dmas_zhang_core(
    s_rc: np.ndarray,
    s_cr: np.ndarray,
    a_rc: np.ndarray,
    a_cr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Zhang et al. (doi:10.1016/j.ultras.2026.108304), Eqs. (2)-(12).

    Parameters
    ----------
    s_rc, s_cr
        Delayed IQ summed over angles, shape `(..., n_channels)` per aperture.
        Keep inactive receive channels as zeros in the physical channel count.
    a_rc, a_cr
        The same delayed IQ summed over channels, shape `(..., n_angles)`.

    Returns
    -------
    y_dmas, w_ccf, w_acf
        Signed DMAS and its two weights. Multiply all three for the real frame
        response, then average its square over frames for power Doppler (§2.3).
        Undefined terms contribute zero.
    """
    if (
        s_rc.ndim < 1
        or s_rc.shape != s_cr.shape
        or a_rc.shape != a_cr.shape
        or s_rc.ndim != a_rc.ndim
        or s_rc.shape[:-1] != a_rc.shape[:-1]
        or not s_rc.shape[-1]
        or not a_rc.shape[-1]
    ):
        raise ValueError("Expected matching RC/CR channels and angles with common leading dimensions")
    s = np.concatenate((s_rc, s_cr), axis=-1, dtype=np.complex128)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Eq. (4) uses uncompressed IQ, including the diagonal, with K = 2N.
        energy = np.sum(np.abs(s) ** 2, axis=-1)
        w_ccf = np.abs(s.sum(axis=-1)) ** 2 / (s.shape[-1] * energy)
        # Eqs. (5)-(7): |s / sqrt(|s|)|^2 = |s|. Keep the sign of the pair sum.
        y_dmas = np.abs(signed_sqrt(s).sum(axis=-1)) ** 2 - np.abs(s).sum(axis=-1)
        w_acf = _acf(np.asarray(a_rc, dtype=np.complex128), np.asarray(a_cr, dtype=np.complex128))
    return (
        np.where(np.isfinite(y_dmas), y_dmas, 0),
        np.where(np.isfinite(w_ccf), w_ccf, 0),
        np.where(np.isfinite(w_acf), w_acf, 0),
    )


def dmas_ccf_acf_frame(
    iq_rc: np.ndarray,
    iq_cr: np.ndarray,
    angles_rc: np.ndarray,
    angles_cr: np.ndarray,
    t0_rc: float | np.ndarray,
    t0_cr: float | np.ndarray,
    grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    geom: RCAGeometry,
    *,
    method: Literal["dmas", "dmas_zhang"] = "dmas",
    use_cuda: bool = True,
) -> dict[str, np.ndarray]:
    """Compute DMAS-CCF and DMAS-CCF-ACF for one RCA frame.

    Parameters
    ----------
    iq_rc
        RC channel IQ data with shape `(n_samples, n_channels, n_angles)`.
    iq_cr
        CR channel IQ data with shape `(n_samples, n_channels, n_angles)`.
    angles_rc
        RC steering angles in radians.
    angles_cr
        CR steering angles in radians.
    t0_rc
        RC first sample time in seconds, scalar or one value per angle.
    t0_cr
        CR first sample time in seconds, scalar or one value per angle.
    grid
        Coordinate vectors `(x, z, y)` in meters.
    geom
        RCA geometry.
    method
        `dmas` uses the original active-channel CCF. `dmas_zhang` uses Eq. (4)
        and returns the signed frame response of Eq. (12) before squaring.
    use_cuda
        Allow CUDA delays when available. The frame algebra runs in NumPy.

    Returns
    -------
    dict[str, np.ndarray]
        `dmas_ccf`, `dmas_ccf_acf`, `y_dmas`, `w_ccf`, `w_acf`, `a_rc`, and `a_cr`.
    """
    if method not in ("dmas", "dmas_zhang"):
        raise ValueError(f"Unknown DMAS method: {method}")
    s_rc, a_rc, n_rc = delay_rca_channel_data(iq_rc, angles_rc, t0_rc, grid, geom, "RC", use_cuda=use_cuda)
    s_cr, a_cr, n_cr = delay_rca_channel_data(iq_cr, angles_cr, t0_cr, grid, geom, "CR", use_cuda=use_cuda)
    if method == "dmas_zhang":
        y_dmas, w_ccf, w_acf = dmas_zhang_core(s_rc, s_cr, a_rc, a_cr)
    else:
        y_dmas, w_ccf, w_acf = dmas_ccf_acf_core(s_rc, s_cr, a_rc, a_cr, ccf_norm=n_rc + n_cr)
    return {
        "dmas_ccf": w_ccf * y_dmas,
        "dmas_ccf_acf": w_ccf * w_acf * y_dmas,
        "y_dmas": y_dmas,
        "w_ccf": w_ccf,
        "w_acf": w_acf,
        "a_rc": a_rc,
        "a_cr": a_cr,
    }
