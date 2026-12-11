import os
from pathlib import Path

import healpy as hp
import numpy as np
import numpy.typing as npt
import pymaster as nmt
from pixell import enmap

import megatop.utils.harmonic as hu
from megatop.landscapes import AbstractLandscape
from megatop.utils import mask
from megatop.utils.beam import gaussian_bl
from megatop.utils.compsep import set_alm_tozero_above_lmax, set_alm_tozero_below_lmin

from .logger import logger
from .timer import function_timer

HEALPY_DATA_PATH = os.getenv("HEALPY_LOCAL_DATA", None)


@function_timer("common-beam-and-nside")
def common_beam_and_nside(
    nside: int,
    common_beam: float,
    frequency_bls: npt.ArrayLike,
    freq_maps: list[npt.ArrayLike],
    lmax: int,
    output_alms: bool = False,
    DEBUGtruncatealms: bool = False,
    DEBUGlm_range: tuple[int, int] | None = None,
):
    """Convolve maps to a common beam and HEALPix `nside`.

    CAR maps keep their input geometry (`nside` is ignored). Their anisotropic pixel
    window is removed with `enmap.apply_window(pow=-1)` *before* any masking: it is
    FFT-based on the periodic patch, so it exactly undoes the mocker's
    `apply_window(pow=1)` only on the full map (on a masked map the sharp mask edge
    rings into the analysis region). HEALPix maps have their (isotropic) input pixel
    window divided out in harmonic space. Outputs of both geometries carry no pixel
    window, so their effective beam is the Gaussian common beam alone.
    """
    # TODO: remove DEBUGtruncatealms and DEBUGlm_range after testing
    is_car = isinstance(freq_maps[0], enmap.ndmap)
    if is_car:
        logger.info(f"Common beam correction -> {common_beam} arcmin (CAR, same geometry)")
    else:
        nside_input_maps = [hp.npix2nside(m.shape[-1]) for m in freq_maps]
        if any(n < nside for n in nside_input_maps):
            raise ValueError("Some input maps have smaller nside than target. Check your yaml.")
        logger.info(f"Common beam correction -> {common_beam} arcmin and NSIDE -> {nside}")

    freq_maps_out = []
    freq_alms_out = []
    Bl_gauss_common = gaussian_bl(common_beam, lmax)

    for i_beam, bl in enumerate(frequency_bls):
        bl_correction_T = Bl_gauss_common[0] / bl[0]
        bl_correction_P = Bl_gauss_common[1] / bl[1]
        # spin-2 beams are undefined at ell < 2
        if max(bl_correction_T.max(), bl_correction_P[2:].max()) > 1 + 1e-6:
            logger.warning(
                f"Common beam ({common_beam} arcmin) is narrower than input beam {i_beam} "
                "at some ell: the beam correction amplifies those scales"
            )
        sm_corr_T, sm_corr_P = bl_correction_T, bl_correction_P
        m = freq_maps[i_beam]
        if is_car:
            m = enmap.apply_window(m, pow=-1)
        else:
            # Input window must be computed per map: input nsides may differ (e.g. MSS2)
            wpix_in = hp.pixwin(
                nside_input_maps[i_beam], pol=True, lmax=lmax, datapath=HEALPY_DATA_PATH
            )
            wpix_in[1][0:2] = 1.0  # in order not to divide by 0
            sm_corr_T = sm_corr_T / wpix_in[0]
            sm_corr_P = sm_corr_P / wpix_in[1]

        alms_in = hu.map2alm(m, spin=[0, 2], lmax=lmax)
        hu.almxfl(alms_in[0], sm_corr_T, inplace=True)
        hu.almxfl(alms_in[1:], sm_corr_P, inplace=True)

        if DEBUGtruncatealms:
            logger.warning("DEBUG TRUNCATE ALMS IS ON")
            if DEBUGlm_range is not None:
                lmin_dbg, lmax_dbg = DEBUGlm_range
                for k in range(3):
                    alms_in[k] = set_alm_tozero_above_lmax(alms_in[k], lmax_dbg)
                    alms_in[k] = set_alm_tozero_below_lmin(alms_in[k], lmin_dbg)

        if output_alms:
            freq_alms_out.append(alms_in)

        if is_car:
            out_map = hu.alm2map(alms_in, spin=[0, 2], shape=m.shape, wcs=m.wcs, lmax=lmax)
        else:
            out_map = hu.alm2map(alms_in, spin=[0, 2], nside=nside, lmax=lmax)
        freq_maps_out.append(out_map)

    if output_alms:
        return np.array(freq_maps_out), np.array(freq_alms_out)
    return np.array(freq_maps_out)


def read_input_maps(list_mapnames: list[Path], landscape: AbstractLandscape) -> list[npt.ArrayLike]:
    """
    This function reads the frequency maps from the files and returns them as an array.

    Parameters
    ----------
    list_mapnames: list
        list of paths to maps
    landscape: AbstractLandscape
        Pixelisation of the run; dispatches the read to healpy (HEALPix) or pixell (CAR).

    Returns
    -------
        freq_maps_input : (list)
            The list of frequency maps, with len (num_freq), each of them having shape (num_stokes, num_pixels).s
    Notes
    -----
    * The input maps are allowed to have different `num_pixels' to allow for different resolutions.
    """
    freq_maps_input = []
    for mapname in list_mapnames:
        logger.debug(f"Reading map from {mapname}")
        freq_maps_input.append(landscape.read_map(mapname))
    return freq_maps_input


@function_timer("masked_alms")
def masked_alms(
    freq_maps: npt.ArrayLike,
    analysis_mask: npt.ArrayLike,
    harmonic_analysis_lmax: int,
):
    """E/B alms of the masked (Q, U) maps, normalized by sqrt(fsky).

    ``freq_maps`` must already be at the common beam and nside (output of
    ``common_beam_and_nside``), so that the alms carry the same beam and pixel
    window as the noise spectra and as the beam deconvolved in ``map_to_cler``.
    """
    data_alms = np.array(
        [
            nmt.NmtField(
                analysis_mask,
                freq_maps[f, 1:],
                beam=None,
                purify_e=False,
                purify_b=False,
                n_iter=10,
                lmax=harmonic_analysis_lmax,
                lmax_mask=harmonic_analysis_lmax,
            ).get_alms()
            for f in range(freq_maps.shape[0])
        ]
    )
    fsky = mask.fsky_w2(analysis_mask)  # the analysis mask must be normalized!
    data_alms /= np.sqrt(fsky)
    return data_alms
