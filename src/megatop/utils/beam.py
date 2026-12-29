"""Beam transfer functions b_ell, from a Gaussian FWHM or from a file."""

from pathlib import Path

import numpy as np
import numpy.typing as npt

import megatop.utils.harmonic as hu

from ..config import Config
from ..data_manager import DataManager
from .logger import logger


def gaussian_bl(fwhm_arcmin: float, lmax: int) -> npt.NDArray:
    """Gaussian beam of shape ``(2, lmax+1)``: temperature and polarization.

    healpy returns the T, E, B and TE beams; only T and E are kept, since for a Gaussian
    beam B equals E and TE is sqrt(T * E).
    """
    return hu.gauss_beam(fwhm_arcmin, lmax, pol=True)[:, :2].T


def load_bl(filename: Path, lmax: int, key: str = "B_l") -> npt.NDArray:
    """Load a beam of shape ``(2, lmax+1)`` (temperature, polarization) from a file.

    * ``.npz``: the array ``key`` is read as ``b_ell`` for ell = 0, 1, ...; the same beam
      is used for temperature and polarization. If the file stores an ``lmax`` entry
      (the band limit of the beam fit) below the requested ``lmax``, a warning is issued.
    * otherwise, a text file with columns ``ell b_T [b_P]``; ``b_P`` defaults to ``b_T``.

    Both beams are normalized by the temperature beam at ell = 0 (which also fixes the
    sign); the polarization beam is undefined at ell < 2, so it is not used to normalize.
    """
    filename = Path(filename)
    if filename.suffix == ".npz":
        with np.load(filename) as data:
            bl_T = np.asarray(data[key], dtype=np.float64)
            if "lmax" in data.files and int(data["lmax"]) < lmax:
                logger.warning(
                    f"Beam {filename} was fitted up to ell={int(data['lmax'])}, "
                    f"but is used up to lmax={lmax}"
                )
        bl = np.array([bl_T, bl_T])
    else:
        cols = np.loadtxt(filename, ndmin=2).T
        ell = cols[0].astype(int)
        if not np.array_equal(ell, np.arange(len(ell))):
            msg = f"Beam file {filename}: ell column must be 0, 1, 2, ..."
            raise ValueError(msg)
        bl_T = cols[1]
        bl_P = cols[2] if len(cols) > 2 else bl_T
        bl = np.array([bl_T, bl_P])

    if bl.shape[-1] < lmax + 1:
        msg = f"Beam file {filename} has ell up to {bl.shape[-1] - 1} < lmax={lmax}"
        raise ValueError(msg)
    bl = bl[:, : lmax + 1]
    return bl / bl[0, 0]


def get_effective_beam(
    config: Config, manager: DataManager, id_sim: int | None = None
) -> npt.NDArray:
    """Polarization beam of the CMB map after component separation, shape ``(lmax+1,)``.

    With ``reconstruction: native_beams`` it depends on the component separation weights, so it
    is read from the results of ``id_sim``.
    """
    pars = config.parametric_sep_pars
    if pars.reconstruction == "native_beams":
        with np.load(manager.get_path_to_compsep_results(id_sim), allow_pickle=True) as results:
            return results["effective_beam"]
    if pars.reconstruction == "per_ell_weights":
        return gaussian_bl(pars.per_ell_output_beam, config.lmax)[1]
    return gaussian_bl(config.pre_proc_pars.common_beam_correction, config.lmax)[1]


def get_bls(config: Config, manager: DataManager, lmax: int) -> npt.NDArray:
    """Beam of every map set, shape ``(n_freq, 2, lmax+1)`` (temperature, polarization).

    A map set's ``beam_file`` is used if set, otherwise a Gaussian of FWHM ``beam``.
    Raises if any beam is not strictly positive up to ``lmax``.
    """
    bls = []
    for map_set, filename in zip(config.map_sets, manager.get_beam_filenames(), strict=True):
        if filename is None:
            logger.debug(f"{map_set.name}: Gaussian beam with FWHM {map_set.beam} arcmin")
            bl = gaussian_bl(map_set.beam, lmax)
        else:
            logger.debug(f"{map_set.name}: beam read from {filename}")
            bl = load_bl(filename, lmax, key=map_set.beam_file_key)
        if np.any(bl <= 0):
            msg = f"Beam of {map_set.name} is not strictly positive up to lmax={lmax}"
            raise ValueError(msg)
        bls.append(bl)
    return np.array(bls)
