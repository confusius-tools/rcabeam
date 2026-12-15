---
icon: lucide/radar
---

# Beamformers

Every beamformer starts from the per-angle volumes \(A^{\mathrm{RC}}_\theta\) and \(A^{\mathrm{CR}}_\theta\) defined
in [Conventions](conventions.md#per-angle-volumes), or from the delayed channels \(d_{\theta n}\) before they are
summed. Select one with `method=` in [`ensemble_pd_from_channels`][rcabeam.ensemble.ensemble_pd_from_channels]:

| `method` | Combines | Output | Complex IQ available |
|---|---|---|---|
| `"opw"` (default) | RC + CR, coherently | \(\langle\lvert S\rvert^2\rangle_t\) | yes |
| `"xdoppler"` | RC × conj(CR) | \(\lvert\langle S_{\mathrm{RC}} S_{\mathrm{CR}}^*\rangle_t\rvert\) | yes |
| `"rc_fmas"` | signed square roots of each angle, then RC × CR | \(\langle\lvert S\rvert^2\rangle_t\) | yes |
| `"st_sw"` | XDoppler weighted by subset similarity | \(w\,P_{\mathrm{XD}}\) | no |
| `"dmas"` | channel pairs, with two coherence weights | \(\langle w_{\mathrm{CCF}} w_{\mathrm{ACF}} y_{\mathrm{DMAS}}\rangle_t\) | no |
| `"dmas_hybrid"` | approximation of `"dmas"` | as `"dmas"` | no |

\(\langle\cdot\rangle_t\) is the mean over the \(T\) frames of the ensemble. No clutter filter is applied: on acquired
data, get the IQ, [filter it](clutter.md) and reduce it yourself.

## OPW

Orthogonal plane-wave compounding[^flesch] sums all angles of both apertures coherently:

\[
S(\mathbf{r}, t) = \sum_\theta A^{\mathrm{RC}}_\theta(\mathbf{r}, t) + \sum_\theta A^{\mathrm{CR}}_\theta(\mathbf{r}, t),
\qquad
P_{\mathrm{OPW}}(\mathbf{r}) = \frac{1}{T}\sum_t \lvert S(\mathbf{r}, t)\rvert^2 .
\]

[`beamform_ensemble`][rcabeam.ensemble.beamform_ensemble] returns \(S\), which is linear in the data, so it can be
clutter filtered and passed to [`power_doppler`][rcabeam.power.power_doppler].

## XDoppler

XDoppler[^bertolo] compounds the two apertures separately and correlates them over slow time:

\[
S_{\mathrm{RC}} = \sum_\theta A^{\mathrm{RC}}_\theta,
\qquad
S_{\mathrm{CR}} = \sum_\theta A^{\mathrm{CR}}_\theta,
\qquad
P_{\mathrm{XD}}(\mathbf{r}) = \left\lvert \frac{1}{T}\sum_t S_{\mathrm{RC}}(\mathbf{r}, t)\, S_{\mathrm{CR}}^*(\mathbf{r}, t)\right\rvert .
\]

The side lobes of the RC and CR point spread functions overlap little, so their product averages out.
`beamform_ensemble(..., method="xdoppler")` returns the product \(S_{\mathrm{RC}} S_{\mathrm{CR}}^*\), which is not
linear in the data. To filter clutter, get \(S_{\mathrm{RC}}\) and \(S_{\mathrm{CR}}\) from
[`beamform_apertures`][rcabeam.ensemble.beamform_apertures], filter each one, then correlate them.

## RC-FMAS

Row-column frame multiply and sum[^hansen] compresses each angle's volume with the complex signed square root

\[
\hat{s}(a) = \frac{a}{\sqrt{\lvert a\rvert}} \quad (\hat{s}(0) = 0),
\]

which keeps the phase and takes the square root of the amplitude, then multiplies the two apertures:

\[
S(\mathbf{r}, t) = \Big(\sum_\theta \hat{s}\big(A^{\mathrm{RC}}_\theta\big)\Big)\Big(\sum_\theta \hat{s}\big(A^{\mathrm{CR}}_\theta\big)\Big),
\qquad
P_{\mathrm{FMAS}}(\mathbf{r}) = \frac{1}{T}\sum_t \lvert S\rvert^2 .
\]

The product restores the amplitude dimension of the input. \(S\) is not linear in the data; to filter clutter, use
`beamform_apertures(..., method="rc_fmas")`, which returns the two compressed sums separately. Their phase still
carries the Doppler shift.

## St-SW

Spatial-temporal similarity weighting[^zhang] splits each aperture's angles into \(k\) interleaved subsets (angles
\(i, i + k, i + 2k, \dots\)), with \(2 \le k \le 4\). For subset \(i\), let \(\mu_i(\mathbf{r}, t)\) be the mean and
\(\sigma_i^2(\mathbf{r}, t)\) the variance of its per-angle volumes. Each RC subset \(i\) and CR subset \(j\) give a
normalized cross-product:

\[
c_{ij}(t) = \frac{\mu^{\mathrm{RC}}_i \mu^{\mathrm{CR}*}_j}
{\lvert\mu^{\mathrm{RC}}_i\rvert^2 + \lvert\mu^{\mathrm{CR}}_j\rvert^2
+ \tfrac12\big(\sigma^{2,\mathrm{RC}}_i + \sigma^{2,\mathrm{CR}}_j\big)
- \lvert\mu^{\mathrm{RC}}_i \mu^{\mathrm{CR}*}_j\rvert},
\qquad
E_{ij} = \sum_t \lvert c_{ij}(t)\rvert^2 .
\]

The weight sums the slow-time correlations of pairs of these signals that share neither their RC nor their CR subset:

\[
w(\mathbf{r}) = \left\lvert \sum_{\substack{i < i' \\ j \ne j'}}
\frac{\sum_t c_{ij}(t)\, c^*_{i'j'}(t)}{\sqrt{E_{ij} E_{i'j'}}} \right\rvert,
\qquad
P_{\mathrm{StSW}}(\mathbf{r}) = \frac{w(\mathbf{r})}{\max_{\mathbf{r}'} w(\mathbf{r}')}\, P_{\mathrm{XD}}(\mathbf{r}).
\]

Blood signal is similar across independent subsets; side lobes and noise are not. Because the weight is normalized by
its maximum over the volume, St-SW values are not comparable between volumes.

## DMAS-CCF-ACF

Delay-multiply-and-sum with two coherence factors[^zhangz] works on the delayed channels rather than the per-angle
volumes. Each channel is first compounded over angles; the RC columns and CR rows are then pooled into \(N\) channels:

\[
s_n(\mathbf{r}, t) = \sum_\theta d_{\theta n}(\mathbf{r}, t),
\qquad
r_n = \hat{s}(s_n).
\]

**DMAS** sums the products of all distinct channel pairs:

\[
y_{\mathrm{DMAS}} = \sum_{i \ne j} r_i r_j^* = \Big\lvert \sum_n r_n \Big\rvert^2 - \sum_n \lvert r_n\rvert^2 .
\]

**Channel coherence factor.** With the coherence factor
\(\mathrm{CF} = \lvert\sum_n r_n\rvert^2 / (N_a \sum_n \lvert r_n\rvert^2)\), where \(N_a\) is the number of channels
inside the receive aperture,

\[
w_{\mathrm{CCF}} = \max\!\Big(\mathrm{CF} - \frac{1}{N_a},\, 0\Big) = \frac{\max(y_{\mathrm{DMAS}}, 0)}{N_a \sum_n \lvert s_n\rvert},
\]

using \(\lvert r_n\rvert^2 = \lvert s_n\rvert\). Subtracting \(1/N_a\) removes the diagonal terms that DMAS leaves out,
so \(w_{\mathrm{CCF}}\, y_{\mathrm{DMAS}}\) is near zero on incoherent channels.

**Aperture cross-coherence factor.** With \(\mu\) and \(\sigma^2\) the mean and variance of each aperture's per-angle
volumes \(A_\theta\),

\[
w_{\mathrm{ACF}} = \frac{\lvert\mu^{\mathrm{RC}} \mu^{\mathrm{CR}*}\rvert}
{\lvert\mu^{\mathrm{RC}}\rvert^2 + \lvert\mu^{\mathrm{CR}}\rvert^2 + \tfrac12\big(\sigma^{2,\mathrm{RC}} + \sigma^{2,\mathrm{CR}}\big) - \lvert\mu^{\mathrm{RC}} \mu^{\mathrm{CR}*}\rvert} \in [0, 1].
\]

It reaches 1 when both apertures agree and every angle gives the same value. The output is
\(\langle w_{\mathrm{CCF}}\, w_{\mathrm{ACF}}\, y_{\mathrm{DMAS}}\rangle_t\): a real, signed response, not a squared
IQ power.

[`dmas_ccf_acf_frame`][rcabeam.dmas.core.dmas_ccf_acf_frame] computes every term for one frame in NumPy, and
[`dmas_bruteforce`][rcabeam.dmas.core.dmas_bruteforce] evaluates the pairwise definition for testing.

## Hybrid DMAS-CCF-ACF

`"dmas_hybrid"` ([`rcabeam.dmas.hybrid`](../api/dmas.md)) approximates `"dmas"` on the GPU to run faster. Channels are
delayed through tables at half-sample steps. The per-angle volumes used by \(w_{\mathrm{ACF}}\) are beamformed on one
reference elevation plane per aperture, interpolated in depth with cubic splines and mapped to the other planes with
the two-stage row-column method of Præsius et al.[^praesius]

!!! warning "Experimental"

    That mapping was derived for diverging waves. With plane waves its path error grows away from the reference plane,
    to about 0.3 wavelengths at 15 MHz and ±4 mm elevation, and adds to this method's error. `dmas_hybrid` supports
    only linear interpolation and float32 storage, and it has not been validated on acquired data.

The same two-stage idea applied to OPW was no faster than OPW: the depth-dependent receive aperture forces each plane
to be recomputed about 12 times. It also gave 20–25% blood IQ error on the benchmark scene, so two-stage variants of
OPW and St-SW are not provided.

## Per-angle API

The functions in [Compounding](../api/compounding.md) apply the same combinations to per-angle IQ shaped
`(..., angles, frames)` with RC and CR angle indices. They are references for the fused kernels, and they are useful
with the per-angle volumes of [`delay_rca_channels`][rcabeam.sim.delay_rca_channels].

[^flesch]: M. Flesch et al., "4D in vivo ultrafast ultrasound imaging using a row-column addressed matrix and
    coherently-compounded orthogonal plane waves", *Phys. Med. Biol.* 62(11), 4571–4588, 2017.
    [doi:10.1088/1361-6560/aa63d9](https://doi.org/10.1088/1361-6560/aa63d9)
[^bertolo]: A. Bertolo et al., "XDoppler: Cross-Correlation of Orthogonal Apertures for 3D Blood Flow Imaging",
    *IEEE Trans. Med. Imaging* 40(12), 3358–3368, 2021.
    [doi:10.1109/TMI.2021.3084865](https://doi.org/10.1109/TMI.2021.3084865)
[^hansen]: J. Hansen-Shearer et al., "High contrast Ultrafast 3D Ultrasound Imaging using Row Column specific Frame
    Multiply and Sum", 2021. [arXiv:2102.07746](https://arxiv.org/abs/2102.07746)
[^zhang]: J. Zhang et al., "Enhancing Row-Column Array (RCA)-Based 3D Ultrasound Vascular Imaging With
    Spatial-Temporal Similarity Weighting", *IEEE Trans. Med. Imaging* 44(1), 297–309, 2025.
    [doi:10.1109/TMI.2024.3439615](https://doi.org/10.1109/TMI.2024.3439615)
[^zhangz]: Z. Zhang et al., "Angular-first channel-domain delay-multiply-and-sum beamforming with dual coherence for
    row–column array-based 3D power Doppler imaging", *Ultrasonics* 170, 108304, 2027.
    [doi:10.1016/j.ultras.2026.108304](https://doi.org/10.1016/j.ultras.2026.108304)
[^praesius]: S. K. Præsius, L. T. Jørgensen and J. A. Jensen, "Real-Time Full-Volume Row-Column Imaging",
    *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 72(1), 109–126, 2025.
    [doi:10.1109/TUFFC.2024.3509683](https://doi.org/10.1109/TUFFC.2024.3509683)
