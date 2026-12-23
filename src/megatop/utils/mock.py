import os
import zlib

import healpy as hp
import numpy as np
import scipy as sp
from pysm3 import Sky, units

import megatop.utils.harmonic as hu
from furax.obs.stokes import StokesIQU
from megabuster.BandpassOperator import BandpassOperator

from ..config import (
    CustomSATConfig,
    ExternalNoiseMapconfig,
    NoiseOption,
    SOConfig,
    LiteBIRDConfig,
    ValidExperimentConfig,
)
from ..data_manager import DataManager
from . import V3calc as V3
from . import V3p1calc as V3p1
from .logger import logger
from megatop.utils import mask
from numpy.typing import NDArray
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

HEALPY_DATA_PATH = os.getenv("HEALPY_LOCAL_DATA", None)


def get_Cl_CMB_model_from_manager(manager: DataManager, DEBUG_noEmodes: bool = False):
    # TODO make this a method of DataManager
    logger.debug(f"Lensing B-mode path: {manager.path_to_lensed_scalar}")
    logger.debug(f"Primordial B-mode (r=1): {manager.path_to_unlensed_scalar_tensor_r1}")

    r_input = manager._config.map_sim_pars.r_input
    A_lens = manager._config.map_sim_pars.A_lens
    logger.debug(f"CMB simulation has r={r_input} and A_lens={A_lens}")
    Cl_lens = hp.read_cl(manager.path_to_lensed_scalar)
    Cl_BB_prim = r_input * hp.read_cl(manager.path_to_unlensed_scalar_tensor_r1)[2]

    l_max_lens = len(Cl_lens[0])
    Cl_BB_lens = A_lens * Cl_lens[2]
    Cl_TT = Cl_lens[0]
    Cl_EE = Cl_lens[1]
    Cl_TE = Cl_lens[3]
    if DEBUG_noEmodes:
        Cl_EE *= 0
        Cl_TE *= 0

    Cl_BB = Cl_BB_prim[:l_max_lens] + Cl_BB_lens

    # setting TB and EB correlations to 0
    return np.array([Cl_TT, Cl_EE, Cl_BB, Cl_TE, Cl_EE * 0, Cl_EE * 0])


def generate_map_cmb(Cl_cmb_model, nside: int, lmax: int, cmb_seed: list[int] | int | None = None):
    # TODO write tests
    # Fixing seed if required
    # synfast uses the legacy numpy random number generator
    np.random.seed(cmb_seed)  # noqa: NPY002
    map_CMB = hu.synfast(Cl_cmb_model, nside=nside, lmax=lmax, new=True)

    # Resetting seed
    np.random.seed(None)  # noqa: NPY002

    return np.array(map_CMB)



def generate_map_fgs_pysm(
    map_sets,
    nside: int,
    lmax: int,
    sky_model: list[str],
):
    # pysm emits in galactic coordinates; rotate to equatorial (the pipeline frame).
    logger.debug(f"Generating FG maps for {[m.freq_tag for m in map_sets]} GHz")
    sky = Sky(nside=nside, preset_strings=sky_model, output_unit=units.uK_CMB)
    rotator = hp.Rotator(coord=["G", "C"])
    maps_fgs = []
    for map_set in map_sets:
        m = sky.get_emission(map_set.frequency * units.GHz, weights=map_set.weight).value
        logger.debug(f"Rotating {map_set.freq_tag}GHz foreground map from G to C")
        m = rotator.rotate_map_alms(m, lmax=lmax, datapath=HEALPY_DATA_PATH)
        maps_fgs.append(m)
    return np.array(maps_fgs)


def get_full_sky_noise_freq_maps(
    map_sets,
    noise_config: dict,
    common_nhits_map: dict[str, NDArray],
    nside: int,
    lmax: int,
    id_sim: int = 0,
    seed=None,
):
    experiments_map_set = set([map_set.exp_tag for map_set in map_sets])
    experiments_noiseconfig = [name for name in noise_config.experiments]
    noise_experiment = {}
    for exp in experiments_map_set:
        try:
            assert exp in experiments_noiseconfig
        except AssertionError as e:
            msg = f"No noise sim config for {exp}"
            logger.error(msg)
            raise RuntimeError(msg) from e
        noise_experiment[exp] = get_noise_experiment(
            exp,
            noise_config.experiments[exp],
            fsky_effective=mask.fsky_effective(common_nhits_map[exp]),
            lmax=lmax,
            id_sim=id_sim,
        )
    noise_freq_maps = np.zeros((len(map_sets), 3, hp.nside2npix(nside)))
    for i_map_set, map_set in enumerate(map_sets):
        exp = map_set.exp_tag
        noise_config_exp = noise_config.experiments[exp]
        idx_freq = noise_config_exp.default_bands.index(map_set.freq_tag)
        logger.debug(f"Map {exp}_{map_set.freq_tag} has index {idx_freq}.")
        seed_i = list(seed) + [zlib.crc32(map_set.name.encode())] if seed is not None else None
        logger.debug(f"Noise {seed_i = } for {map_set.name}")
        if noise_config_exp.noise_option == NoiseOption.WHITE:
            noise_freq_maps[i_map_set] = get_noise_map_from_white_noise(
                noise_experiment[exp]["map_white_noise_levels"][idx_freq], nside, seed=seed_i
            )
        elif noise_config_exp.noise_option == NoiseOption.ONE_OVER_F:
            noise_freq_maps[i_map_set] = get_noise_map_from_noise_spectra(
                noise_experiment[exp]["noise_spectra"][idx_freq], nside, lmax, seed=seed_i
            )
        elif noise_config_exp.noise_option == NoiseOption.NOISELESS:
            noise_freq_maps[i_map_set, :, :] = 1e-10
        elif noise_config_exp.noise_option == NoiseOption.NOISE_MAP:
            noise_freq_maps[i_map_set] = hp.ud_grade(
                noise_experiment[exp]["noise_map"][idx_freq], nside_out=nside
            )
        else:
            msg = f"Noise option {noise_config_exp.noise_option} for {exp} is not implemented"
            logger.error(msg)
            raise RuntimeError(msg)
    return noise_freq_maps


def get_noise_experiment(
    exp: str,
    noise_config_exp: ValidExperimentConfig,
    fsky_effective: float,
    lmax: int,
    id_sim: int = 0,
):
    if type(noise_config_exp) is SOConfig and noise_config_exp.telescope == "LAT":
        if noise_config_exp.usev3p1:
            logger.info(
                f"Getting noise model ({noise_config_exp.noise_option}) for {exp} using V3p1 calc (LAT)"
            )
            nc = V3p1.SOLatV3point1(
                sensitivity_mode=noise_config_exp.v3_sensitivity_mode,
                N_tubes=noise_config_exp.Ntubes_years,
                survey_years=1.0,  # The scaling wiht time is done through Ntubes_years
            )
            _, _, n_ell, white_noise_levels = nc.get_noise_curves(
                f_sky=fsky_effective, ell_max=lmax + 1, delta_ell=1, deconv_beam=False
            )
        else:
            logger.info(
                f"Getting noise model ({noise_config_exp.noise_option}) for {exp} using V3 calc (LAT)"
            )
            _, _, n_ell, white_noise_levels = V3.so_V3_LA_noise(
                sensitivity_mode=noise_config_exp.v3_sensitivity_mode,
                f_sky=fsky_effective,
                ell_max=lmax + 1,
                delta_ell=1,
                beam_corrected=False,
            )

    elif type(noise_config_exp) is SOConfig:
        if noise_config_exp.usev3p1:
            logger.info(
                f"Getting noise model ({noise_config_exp.noise_option}) for {exp} using V3p1 calc"
            )
            nc = V3p1.SOSatV3point1(
                sensitivity_mode=noise_config_exp.v3_sensitivity_mode,
                N_tubes=noise_config_exp.Ntubes_years,
                one_over_f_mode=noise_config_exp.v3_one_over_f_mode,
                survey_years=1.0,  # The scaling wiht time is done through Ntubes_years
            )
            _, _, n_ell, white_noise_levels = nc.get_noise_curves(
                f_sky=fsky_effective, ell_max=lmax + 1, delta_ell=1, deconv_beam=False
            )
        else:
            logger.info(
                f"Getting noise model ({noise_config_exp.noise_option}) for {exp} using V3 calc"
            )
            sensitivity_mode = noise_config_exp.v3_sensitivity_mode
            one_over_f_mode = noise_config_exp.v3_one_over_f_mode
            _, n_ell, white_noise_levels = V3.so_V3_SA_noise(
                sensitivity_mode=sensitivity_mode,
                one_over_f_mode=one_over_f_mode,
                SAC_yrs_LF=noise_config_exp.SAC_yrs_LF,
                f_sky=fsky_effective,
                ell_max=lmax + 1,
                delta_ell=1,
                beam_corrected=False,
                remove_kluge=False,
            )

    elif type(noise_config_exp) is CustomSATConfig:
        logger.info(
            f"Getting noise model ({noise_config_exp.noise_option}) for {exp} using v3p1 calc with customSAT"
        )
        nc = V3p1.CustomSAT(
            bands=noise_config_exp.default_bands,
            sensitivities=noise_config_exp.sensitivities,
            N_tubes=noise_config_exp.Ntubes_years,
            ell_knee=noise_config_exp.ell_knee,
            alpha_knee=noise_config_exp.alpha_knee,
            survey_years=1.0,
        )
        _, _, n_ell, white_noise_levels = nc.get_noise_curves(
            f_sky=fsky_effective, ell_max=lmax + 1, delta_ell=1, deconv_beam=False
        )

    elif type(noise_config_exp) is ExternalNoiseMapconfig:
        logger.info(f"Reading noise map from {noise_config_exp.root} for {exp}.")
        fname_list = [
            noise_config_exp.root
            / f"{id_sim:04d}"
            / f"{noise_config_exp.prefix}{int(fr):03d}{noise_config_exp.suffix}.fits"
            for fr in noise_config_exp.default_bands
        ]  # FIXED FILE EXTENSION
        external_map_list = [
            noise_config_exp.correction * hp.read_map(fname) for fname in fname_list
        ]
        return {"noise_map": external_map_list}
    
    elif type(noise_config_exp) is LiteBIRDConfig:
            logger.info(
                f"Getting white noise model for LiteBIRD experiment {exp}"
            )
            white_noise_levels = np.array(list(noise_config_exp.manual_white_noise_levels.values()))
            return {"map_white_noise_levels": white_noise_levels}

    else:
        msg = f"Noise config {type(noise_config_exp)} for {exp} is not recognized"
        logger.error(msg)
        raise RuntimeError(msg)

    return {"noise_spectra": n_ell, "map_white_noise_levels": white_noise_levels}


def get_noise_map_from_white_noise(map_white_noise_level: float, nside: int, seed=None):
    logger.debug(f"Map white noise level (Q,U) {map_white_noise_level} muK-arcmin")
    npix = hp.nside2npix(nside)
    nlev_map = np.array(
        [
            map_white_noise_level / np.sqrt(2),
            map_white_noise_level,
            map_white_noise_level,
        ]
    )[:, np.newaxis] * np.ones((3, npix))
    nlev_map /= hp.nside2resol(nside, arcmin=True)
    rng = np.random.default_rng(seed)
    return rng.normal(0, nlev_map, (3, npix))


def get_noise_map_from_noise_spectra(n_ell, nside: int, lmax: int, seed=None):
    noise_spectra = np.zeros((3, lmax + 1))
    logger.warning(
        "Do not trust the temperature noise spectra (ell_knee and alpha_knee are polarisation ones)"
    )
    noise_spectra[0, 2:] = n_ell / 2
    noise_spectra[1, 2:] = n_ell
    noise_spectra[2, 2:] = n_ell
    # synfast uses the legacy numpy random number generator
    np.random.seed(seed)  # noqa: NPY002
    noise_maps = hu.synfast(
        np.array(
            [noise_spectra[0], noise_spectra[1], noise_spectra[2], np.zeros_like(noise_spectra[2])]
        ),
        nside=nside,
        new=True,
    )
    return noise_maps


def include_hits_noise(noise_maps, common_nhits_map, binary_mask):
    logger.debug("Rescaling the noise maps by the hits count")
    mask_indices = np.where(binary_mask == 1)[0]
    if np.any(common_nhits_map[mask_indices] == 0):
        logger.error("Division by 0 in noise map nhit rescaling.")
        logger.error("The binary mask does not cover all areas where nhits = 0.")
        logger.error(
            "Check the 'mask_handling' parameters; adjusting 'binary_mask_zero_threshold' may help."
        )
        logger.error("Exiting...")
    with np.errstate(divide="raise", invalid="raise"):
        noise_maps[..., mask_indices] /= np.sqrt(common_nhits_map[np.newaxis, mask_indices])

    return noise_maps


def beam_winpix_correction(nside: int, freq_map, beam_FWHM: float, lmax: int):
    # here lmax seems to play an important role
    logger.info(f"Convolving channel with {beam_FWHM} arcmin beam.")
    alms_in = hu.map2alm(freq_map, spin=[0, 2], lmax=lmax)
    Bl_gauss_fwhm = hp.gauss_beam(np.radians(beam_FWHM / 60), lmax=lmax, pol=True)
    wpix_in = hp.pixwin(
        nside,
        pol=True,
        lmax=lmax,
        datapath=HEALPY_DATA_PATH,
    )  # Pixel window function of input maps

    sm_corr_T = Bl_gauss_fwhm[:, 0] * wpix_in[0]
    sm_corr_P = Bl_gauss_fwhm[:, 1] * wpix_in[1]

    # change beam and wpix
    hu.almxfl(alms_in[0], sm_corr_T, inplace=True)
    hu.almxfl(alms_in[1:], sm_corr_P, inplace=True)

    return hu.alm2map(alms_in, spin=[0, 2], nside=nside, lmax=lmax)

def get_beam_fl(config, include_pixwin=True):
    """Beam (+ pixel window polar) par fréquence, shape (n_freq, lmax+1)."""
    bl = np.array([
        hp.gauss_beam(fwhm=np.radians(fwhm / 60), lmax=config.lmax)
        for fwhm in config.beams
    ])
    if include_pixwin:
        pw_pol = hp.pixwin(config.nside, pol=True, lmax=config.lmax)[1]
        bl = bl * pw_pol[None, :]
    return jnp.asarray(bl)


def load_observation_matrix(nside: int, map_sets, obsmat_filenames) -> dict:
    dict_obsmats_func = {}
    for map_set, fname in zip(map_sets, obsmat_filenames, strict=False):
        logger.info(f"Loading obsmat for {map_set.name} from {fname}")
        obsmat = sp.sparse.load_npz(fname)
        dict_obsmats_func[map_set.name] = lambda map_, obs_mat=obsmat: obs_mat.dot(
            map_.ravel()
        ).reshape(3, hp.nside2npix(nside))
    return dict_obsmats_func


def apply_observation_matrix(obsmat_func, freq_map):
    return hp.reorder(obsmat_func(hp.reorder(freq_map, r2n=True)), n2r=True)


def hwp_channel_offset(Bp, H, structure) -> tuple[float, float]:
    r"""Rotation effective (φ_c, ρ_c) d'un canal Bp @ H, vue par le CMB.

    Pour chaque fréquence ν_k de la grille, la HWP démodulée fait
        Q' = a_k·Q − b_k·U,   U' = b_k·Q + a_k·U.
    Intégré sur la bande avec les poids W_k, le canal fait la même chose avec
        A_c = Σ_k W_k a_k S(ν_k),   B_c = Σ_k W_k b_k S(ν_k),
    soit une rotation de φ_c = atan2(B_c, A_c) dans le plan (Q, U) et un facteur
    ρ_c = √(A_c² + B_c²). L'angle de polarisation est décalé de ψ_c = φ_c / 2.

    S est le spectre du CMB : les cartes étant en K_CMB, c'est une constante. On
    l'obtient donc en passant dans Bp @ H un ciel uniforme Q = 1, U = 0 : en sortie,
    q = A_c et u = B_c. Cela ne dépend pas de la façon dont Bp normalise ses poids.

    Args:
        Bp: BandpassOperator du canal (sortie de forme (1, npix)).
        H: HWPDemodOperator sur la même grille de fréquences.
        structure: structure StokesIQU de l'entrée (n_freq, npix).

    Returns:
        (phi_c, rho_c), phi_c en radians.
    """
    ones = jnp.ones(structure.shape, dtype=structure.dtype)
    zeros = jnp.zeros_like(ones)
    d = (Bp @ H)(StokesIQU(i=zeros, q=ones, u=zeros))
    A_c = float(jnp.mean(d.q))
    B_c = float(jnp.mean(d.u))
    return float(np.arctan2(B_c, A_c)), float(np.hypot(A_c, B_c))


def rotate_qu(q, u, phi):
    """Rotation de (Q, U) d'un angle phi dans le plan (Q, U) (angle de polarisation + phi/2).

    Même convention que la miscalibration du mocker (phi = 2α).
    """
    c, s = np.cos(phi), np.sin(phi)
    return c * q - s * u, s * q + c * u


def generate_monochromatic_fgs_pysm(map_sets, nside: int, lmax: int, sky_model: list[str]):
    """Cartes PySM monochromatiques sur les fréquences d'intégration de chaque map_set.

    Returns:
        Liste (une entrée par map_set) de StokesIQU dont i, q, u sont de forme
        (n_freq, npix), en uK_CMB, en coordonnées équatoriales.
    """
    sky = Sky(nside=nside, preset_strings=sky_model, output_unit=units.uK_CMB)
    rotator = hp.Rotator(coord=["G", "C"])
    out = []
    for map_set in map_sets:
        bandpass = [(np.atleast_1d(map_set.frequency), np.atleast_1d(map_set.weight))]
        nus = np.asarray(BandpassOperator.integration_frequencies(bandpass))
        logger.debug(f"{map_set.name}: {nus.size} integration frequencies")
        maps = np.stack([
            rotator.rotate_map_alms(
                sky.get_emission(nu * units.GHz).value, lmax=lmax, datapath=HEALPY_DATA_PATH
            )
            for nu in nus
        ])  # (n_freq, 3, npix)
        out.append(StokesIQU(
            i=jnp.asarray(maps[:, 0]),
            q=jnp.asarray(maps[:, 1]),
            u=jnp.asarray(maps[:, 2]),
        ))
    return out