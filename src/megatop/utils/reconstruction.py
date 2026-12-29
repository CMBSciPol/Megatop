"""Reconstruction of the component maps, once the spectral parameters are fitted.

The spectral parameters are always fitted on maps smoothed to a common beam. With the
resulting mixing matrix `A`, `parametric_sep_pars.reconstruction` selects how the frequency
maps are combined into component maps:

* `common_beam`: the pixel weights `W = (A^T N^-1 A)^-1 A^T N^-1` are applied to the
  common-beam maps.
* `native_beams`: the same `W` is applied to the native-resolution maps (Wolz et al. 2023,
  section 2.3). The CMB then has the effective beam `sum_nu W_nu b_nu`. Foregrounds are only
  cancelled where the beams are equal: some leak into the CMB map, increasingly with ell.
* `per_ell_weights`: weights computed at each multipole from the beams and the noise spectra,
  `W_ell = (A^T b N_ell^-1 b A)^-1 A^T b N_ell^-1`, are applied to the native-resolution maps.
  Foregrounds are cancelled at all multipoles. The weights are uniform over the sky.
"""

import healpy as hp
import numpy as np
import numpy.typing as npt

import megatop.utils.harmonic as hu
from megatop import Config, DataManager
from megatop.landscapes import AbstractLandscape
from megatop.utils import logger
from megatop.utils.beam import gaussian_bl, get_bls
from megatop.utils.mask import fsky_w2
from megatop.utils.preproc import common_beam_and_nside


def native_maps_and_alms(config: Config, freq_maps: list[npt.ArrayLike]):
    """Native-resolution maps and alms: only the pixel window, nside and band limit change."""
    return common_beam_and_nside(
        nside=config.nside,
        common_beam=0.0,
        frequency_bls=np.ones((len(freq_maps), 2, config.lmax + 1)),
        freq_maps=freq_maps,
        lmax=config.lmax,
        output_alms=True,
    )


def save_native(config: Config, filename, freq_maps: list[npt.ArrayLike]) -> npt.NDArray:
    """Save what the reconstruction reads: alms for `per_ell_weights`, maps for `native_beams`.

    Returns the native-resolution maps.
    """
    maps, alms = native_maps_and_alms(config, freq_maps)
    per_ell = config.parametric_sep_pars.reconstruction == "per_ell_weights"
    logger.info(f"Saving native-resolution {'alms' if per_ell else 'maps'} to {filename}")
    np.save(filename, alms if per_ell else maps)
    return maps


def noise_pseudo_cl(
    maps: npt.NDArray, analysis_mask: npt.NDArray, landscape: AbstractLandscape, lmax: int
) -> npt.NDArray:
    """Mean of the EE and BB pseudo-spectra of the masked maps, shape `(n_freq, lmax+1)`."""
    nl = []
    for m in maps:
        masked = landscape.zeros((2,))
        masked[:] = m[1:] * np.asarray(analysis_mask)
        alms = hu.map2alm(masked, spin=2, lmax=lmax)
        nl.append(np.mean([hp.alm2cl(a) for a in alms], axis=0))
    return np.array(nl) / fsky_w2(analysis_mask)


def smooth_nl(nl: npt.NDArray, delta_ell: int = 10) -> npt.NDArray:
    """Smooth noise spectra over ell, so that the weights do not follow their scatter.

    Averages log(nl) at `ell >= 2` in bins of `delta_ell` and interpolates between bin centres.
    """
    ell = np.arange(nl.shape[-1])
    bins = np.array_split(ell[2:], max(1, (len(ell) - 2) // delta_ell))
    centres = [b.mean() for b in bins]
    log_binned = np.array([np.log(nl[:, b]).mean(axis=-1) for b in bins])
    return np.exp([np.interp(ell, centres, log_f) for log_f in log_binned.T])


def per_ell_weights(
    A: npt.NDArray, nl: npt.NDArray, bls: npt.NDArray, output_bl: npt.NDArray
) -> npt.NDArray:
    """Weights to apply to native-resolution alms, shape `(n_comp, n_freq, lmax+1)`.

    Args:
        A: Mixing matrix, shape `(n_freq, n_comp)`.
        nl: Noise spectra of the native-resolution maps, shape `(n_freq, lmax+1)`.
        bls: Polarization beams, shape `(n_freq, lmax+1)`.
        output_bl: Beam of the component maps, shape `(lmax+1,)`.
    """
    AtN = np.einsum("fc,fl->lcf", A, bls / nl)
    AtNA = np.einsum("lcf,fl,fk->lck", AtN, bls, A)
    weights = np.zeros_like(AtN)
    weights[2:] = np.linalg.solve(AtNA[2:], AtN[2:])  # no polarization at ell < 2
    return np.einsum("lcf,l->cfl", weights, output_bl)


def native_effective_beam(
    W: npt.NDArray, bls: npt.NDArray, analysis_mask: npt.NDArray
) -> npt.NDArray:
    """Beam of the CMB map when `W` is applied to native-resolution maps: `sum_nu W_nu b_nu`.

    `W` (shape `(n_comp, n_freq, 2, n_pix)`) is averaged over Q, U and the analysis mask.
    """
    W_cmb = np.average(W[0].mean(axis=1), axis=-1, weights=analysis_mask)
    beam = W_cmb @ bls
    if np.any(beam <= 0):
        msg = (
            f"The effective CMB beam is not positive for ell >= {np.argmax(beam <= 0)}: "
            "lower lmax, or use reconstruction='per_ell_weights'"
        )
        raise ValueError(msg)
    return beam


def prepare_reconstruction(config: Config, manager: DataManager, res) -> None:
    """Add to the component separation results what the later steps need."""
    mode = config.parametric_sep_pars.reconstruction
    if mode == "common_beam":
        return
    bls = get_bls(config, manager, config.lmax)[:, 1]
    if mode == "native_beams":
        analysis_mask = config.landscape.read_map(manager.path_to_analysis_mask)
        res.effective_beam = native_effective_beam(
            res.W_maxL, bls, config.landscape.flatten_pix(analysis_mask)
        )
        logger.warning(
            "reconstruction='native_beams': foregrounds leak into the CMB map where the beams "
            "differ, and the effective beam is only valid for the CMB component"
        )
    else:
        res.W_ell = per_ell_weights(
            res.A_maxL,
            smooth_nl(np.load(manager.path_to_nl_native)),
            bls,
            gaussian_bl(config.parametric_sep_pars.per_ell_output_beam, config.lmax)[1],
        )


def reconstruct_components(config: Config, results, data: npt.NDArray) -> npt.NDArray:
    """Component maps `(n_comp, 2, *pixels)` from frequency maps or alms (signal or noise).

    Args:
        results: Component separation results: mapping with `W_maxL`, or `W_ell` for
            `per_ell_weights`.
        data: Frequency alms `(n_freq, 3, n_alm)` for `per_ell_weights`, otherwise frequency
            maps `(n_freq, 3, *pixels)`.
    """
    landscape = config.landscape
    if config.parametric_sep_pars.reconstruction != "per_ell_weights":
        maps = np.einsum("ifsp,fsp->isp", results["W_maxL"], landscape.flatten_pix(data[:, 1:]))
        return landscape.unflatten_pix(maps)

    if landscape.is_car:
        geometry = {"shape": landscape.pixel_shape, "wcs": landscape.wcs}
    else:
        geometry = {"nside": landscape.nside}
    comp_maps = []
    for weights in results["W_ell"]:
        alms = sum(hu.almxfl(a[1:], w) for a, w in zip(data, weights, strict=True))
        comp_maps.append(hu.alm2map(alms, spin=2, lmax=config.lmax, **geometry))
    return np.array(comp_maps)
