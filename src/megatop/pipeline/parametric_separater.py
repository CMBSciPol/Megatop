import os
import copy
import multiprocessing as mp

import argparse
from functools import partial
from pathlib import Path

#jax.config.update("jax_enable_x64", True)

from inspect import isfunction  # noqa: E402

import numpy as np  # noqa: E402
import healpy as hp  # noqa: E402
import fgbuster as fg  # noqa: E402
from mpi4py.futures import MPICommExecutor  # noqa: E402
from furax_cs import SOLVER_NAMES  # noqa: E402
from megatop import Config, DataManager  # noqa: E402
from megatop.utils import Timer, logger, mask, passband  # noqa: E402
from megatop.utils.compsep import (  # noqa: E402
    cut_map_scales,
    get_smooth_scale_cut,
    set_alm_tozero_below_lmin,
)
from megatop.utils.mpi import get_world  # noqa: E402
from megatop.utils.utils import MemoryUsage  # noqa: E402
from megatop.utils.preproc import common_beam_and_nside  # noqa: E402
from megatop.pipeline.pixel_noisecov_estimater import (  # noqa: E402
    degrade_maps,
    path_to_pixel_noisecov_lowres,
)


def degrade_mask(mask_map, nside_out):
    """Ne garde que les pixels basse résolution entièrement dans le masque
    (pas de mélange avec les zéros du bord lors du ud_grade)."""
    return (hp.ud_grade(np.asarray(mask_map, dtype=float), nside_out) > 0.999).astype(float)

def _test_N_alm_format(N_alm):
    inv_N_alm = 1 / N_alm

    # format to have real representation of alm covariance
    inv_N_alm_real = _format_alms(inv_N_alm.astype(np.complex128))

    shape_N_alm_freq_diag = inv_N_alm_real.shape
    shape_N_alm_freq_diag += ((inv_N_alm_real.shape[-1]),)
    inv_N_alm_freq_diag = np.zeros(shape_N_alm_freq_diag)
    for i in range(inv_N_alm_real.shape[-1]):
        inv_N_alm_freq_diag[..., i, i] = inv_N_alm_real[..., i]

    inv_N_alm_freq_diag[np.where(np.isinf(inv_N_alm_freq_diag))] = 0

    return inv_N_alm_freq_diag


def get_and_format_inv_Nl(manager: DataManager, config: Config):
    """
    Loads noise Cl estimated from noise map simulations.
    Makes sure that there is a value for each ell by adding concatenating 0 up to ell_min
    Naively inverts the noise spectra (1/N_ell) to get inverse noise covariance needed for componenet separation.
    """

    # Importing noise Cl computer in pixel_noisecov_estimater.py
    # Here we use the cl_unbinned from namaster wich is C_ell instead of C_bin
    # Each C_ell in a bin is equal to C_bin
    # Cl_from_maps is a 3D array with shape (n_freq, n_auto_spectra, n_ell)
    # Where auto spectra are TT, EE, BB and TT is left null
    # TODO: use full auto-cross spectra?
    Cl_from_maps = np.load(manager.path_to_nl_noisecov_unbinned)
    # add 0 for first bins in the last dimension (ell)
    Cl_from_maps = np.pad(
        Cl_from_maps,
        ((0, 0), (0, 0), (config.parametric_sep_pars.harmonic_lmin, 0)),
        mode="constant",
        constant_values=0,
    )
    inv_Cl_from_maps = np.zeros_like(Cl_from_maps)

    inv_Cl_from_maps[:, 1:, config.parametric_sep_pars.harmonic_lmin + 1 :] = (
        1 / Cl_from_maps[:, 1:, config.parametric_sep_pars.harmonic_lmin + 1 :]
    )

    inv_Cl_from_maps_diag = np.zeros(
        (
            Cl_from_maps.shape[0],
            Cl_from_maps.shape[0],
            Cl_from_maps.shape[1],
            Cl_from_maps.shape[2],
        )
    )
    for i in range(inv_Cl_from_maps_diag.shape[0]):
        inv_Cl_from_maps_diag[i, i] = inv_Cl_from_maps[i]

    return inv_Cl_from_maps_diag.T


def harmonic_comp_sep_interface(manager: DataManager, config: Config, id_sim: int | None = None):
    timer = Timer()
    timer.start("do-compsep")
    instrument = {"frequency": config.frequencies}
    if config.parametric_sep_pars.include_synchrotron:
        components = [
            CMB(),
            Dust(150.0, temp=20.0),
            Synchrotron(150.0),
        ]  # TODO move default to config
    else:
        components = [CMB(), Dust(150.0, temp=20.0)]  # TODO move default to config

    # get the 'options' through the appropriate method which returns a dict
    options = config.parametric_sep_pars.get_minimize_options_as_dict()
    tol = config.parametric_sep_pars.minimize_tol
    method = config.parametric_sep_pars.minimize_method

    # If put to 0, I don't think they weigh on the outcome but it slows the process down and can result in warnings/errors
    binary_mask = hp.read_map(manager.path_to_binary_mask)  # .astype(bool)

    invN = get_and_format_inv_Nl(manager, config)
    invNlm = None

    # cov_alm = np.load(manager.path_to_noisecov_alm)
    # invNlm = _test_N_alm_format(cov_alm)
    # invN = None

    instrument["fwhm"] = [None] * 6  # we don't correct for the beam inside the harmonic compsep
    std_instr = fg.observation_helpers.standardize_instrument(instrument)

    with Timer("load-alms"):
        preproc_alms_fname = manager.get_path_to_preprocessed_alms(id_sim)
        logger.debug(f"Loading input maps from {preproc_alms_fname}")
        data_alms = np.load(preproc_alms_fname)

    data_alms_lmin = set_alm_tozero_below_lmin(
        data_alms.copy(), config.parametric_sep_pars.harmonic_lmin
    )
    # import IPython; IPython.embed()
    res = fg.separation_recipes.harmonic_comp_sep(
        components,
        std_instr,
        data_alms_lmin,
        config.nside,
        config.parametric_sep_pars.harmonic_lmax - 1,
        invN=invN,
        invNlm=invNlm,
        mask=None,
        data_is_alm=True,
        options=options,
        tol=tol,
        method=method,
    )
    res.s_alm = res.s

    A = MixingMatrix(*components)
    A_ev = A.evaluator(np.array(instrument["frequency"]))
    A_maxL = A_ev(res.x)
    res.A_maxL = A_maxL

    AtNA_ell = np.einsum("cf,lmfn,nk->lmck", A_maxL.T, invN, A_maxL)
    invAtNA_ell = np.zeros_like(AtNA_ell)
    invAtNA_ell[config.parametric_sep_pars.harmonic_lmin + 1 :, 1:] = np.linalg.inv(
        AtNA_ell[config.parametric_sep_pars.harmonic_lmin + 1 :, 1:]
    )
    res.invAtNA_ell = invAtNA_ell.T[:, :, 1:]  # removing TT
    W_maxL_ell = np.einsum(
        "ckml, kf, lmfn -> cnml", res.invAtNA_ell, A_maxL.T, invN[:, 1:]
    )  # removing TT
    res.W_maxL_ell = W_maxL_ell

    logger.info("Computing W matrix in PIXEL space from harmonic compsep outputs")
    logger.info("Importing pixel based covariance")
    with Timer("load-covmat"):
        noisecov_fname = manager.path_to_pixel_noisecov
        logger.debug(f"Loading covmat from {noisecov_fname}")
        noisecov = np.load(noisecov_fname)

    #noisecov_TQU_masked = mask.apply_binary_mask(noisecov, binary_mask, unseen=True)
    noisecov_TQU_masked = noisecov[:, 1:].copy()
    for i_m, map_set in enumerate(config.map_sets):
        _ = mask.apply_binary_mask(
            noisecov_TQU_masked[i_m], binary_mask[map_set.exp_tag], unseen=True
        ) 
    noisecov_QU_masked = noisecov_TQU_masked[:, 1:]

    AtNA = np.einsum("cf, fsp, fk->cksp", A_maxL.T, 1 / noisecov_QU_masked, A_maxL)
    res.invAtNA_map = np.linalg.inv(AtNA.T).T
    res.invAtNA_alm = res.invAtNA
    res.invAtNA = res.invAtNA_map

    W_maxL = np.einsum("ijsp, jf, fsp -> ifsp", res.invAtNA[:, :], A_maxL.T, 1 / noisecov_QU_masked)
    res.W_maxL = W_maxL
    # import IPython; IPython.embed()

    # cov_alm = np.load(manager.path_to_noisecov_alm)
    # inv_cov_alm = 1/cov_alm
    # shape_N_alm_freq_diag = (inv_cov_alm.shape[0]),
    # shape_N_alm_freq_diag += inv_cov_alm.shape
    # # inv_cov_alm[np.where(np.isinf(inv_cov_alm))] = 0
    # AtNA_alm_native = np.einsum("cf,fsl,fk->lsck", A_maxL.T, inv_cov_alm, A_maxL)
    # inv_AtNA_alm_native = np.linalg.inv(AtNA_alm_native)
    # inv_AtNA_alm_native[np.where(np.isinf(inv_AtNA_alm_native))] = 0
    # inv_AtNA_alm_native[np.where(np.isnan(inv_AtNA_alm_native))] = 0
    # W_maxL_alm = np.einsum("lsck,cf,fsl->cfsl", inv_AtNA_alm_native, A_maxL.T, inv_cov_alm)
    # W_maxL_alm[np.where(np.isnan(W_maxL_alm))] = 0

    # shape_TEB = np.array(W_maxL_alm.shape)
    # shape_TEB[-2] += 1  # adding T
    # W_maxL_alm_TEB = np.zeros(shape_TEB)
    # W_maxL_alm_TEB[:, :, 1:, :] = W_maxL_alm

    if config.parametric_sep_pars.alm2map:
        logger.info(
            "Harmonic Compsep: Computing component map from output alms, this might induce some edge effect..."
        )
        res.s = np.array(
            [
                hp.alm2map_spin(
                    res.s_alm[i],
                    nside=config.nside,
                    spin=2,
                    lmax=config.parametric_sep_pars.harmonic_lmax - 1,
                )  # lmax=3 * config.nside
                for i in range(res.s_alm.shape[0])
            ]
        )
        # remove binary mask to avoid double application when entering namaster:
        analysis_mask = hp.read_map(manager.path_to_analysis_mask)
        res.s[..., np.where(binary_mask != 0)] /= analysis_mask[np.where(binary_mask != 0)]
    else:
        logger.info("Harmonic Compsep: Computing component maps using W matrix and input maps")
        logger.warning(
            "Beam and Transfer functions handling? "
        )  # TODO: Beam and Transfer functions handling?
        with Timer("load-maps"):
            preproc_maps_fname = manager.get_path_to_preprocessed_maps(id_sim)
            logger.debug(f"Loading input maps from {preproc_maps_fname}")
            freq_maps_preprocessed = np.load(preproc_maps_fname)
        #freq_maps_preprocessed_QU_masked = mask.apply_binary_mask(
        #    freq_maps_preprocessed[:, 1:], binary_mask, unseen=False
        #)
        freq_maps_preprocessed_QU_masked = freq_maps_preprocessed[:, 1:].copy()
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                freq_maps_preprocessed_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=False
            )
        n_comp = W_maxL.shape[0]
        res.s = np.zeros(
            (
                n_comp,
                freq_maps_preprocessed_QU_masked.shape[-2],
                freq_maps_preprocessed_QU_masked.shape[-1],
            )
        )
        for c in range(n_comp):
            res.s[c] = np.einsum(
                "fsp, fsp -> sp",
                W_maxL[c],
                freq_maps_preprocessed_QU_masked,
            )

    logger.info(f"Success: {res.success} -> {res.message}")
    logger.info(f"Spectral parameters {res.params} -> {res.x}")
    timer.stop("do-compsep")

    return res


def weighted_comp_sep(manager: DataManager, config: Config, id_sim: int | None = None):
    with Timer("load-covmat"):
        noisecov_fname = manager.path_to_pixel_noisecov
        logger.debug(f"Loading covmat from {noisecov_fname}")
        noisecov = np.load(noisecov_fname)

    timer = Timer()
    timer.start("do-compsep")

    if config.parametric_sep_pars.passband_int:
        logger.info("Using passband-integration for the component separation step.")
        config.map_sets = passband.passband_constructor(
            config, manager, passband_int=config.parametric_sep_pars.passband_int
        )
        passbands_norm = passband.fgbuster_passband(config.map_sets)
        instrument = {"frequency": passbands_norm}
    else:
        instrument = {"frequency": config.frequencies}
    if config.parametric_sep_pars.include_synchrotron:
        components = [
            CMB(),
            Dust(150.0, temp=20.0),
            Synchrotron(150.0),
        ]  # TODO move default to config
    else:
        components = [CMB(), Dust(150.0, temp=20.0)]  # TODO move default to config

    # get the 'options' through the appropriate method which returns a dict
    options = config.parametric_sep_pars.get_minimize_options_as_dict()
    tol = config.parametric_sep_pars.minimize_tol
    method = config.parametric_sep_pars.minimize_method

    # FGBuster's weighted component separation used hp.UNSEEN to ignore masked pixels
    # If put to 0, I don't think they weigh on the outcome but it slows the process down and can result in warnings/errors
    binary_mask = hp.read_map(manager.path_to_binary_mask)  # .astype(bool)

    with Timer("load-maps"):
        preproc_maps_fname = manager.get_path_to_preprocessed_maps(id_sim)
        logger.debug(f"Loading input maps from {preproc_maps_fname}")
        freq_maps_preprocessed = np.load(preproc_maps_fname)

    #freq_maps_preprocessed_QU_masked = mask.apply_binary_mask(
    #    freq_maps_preprocessed[:, 1:], binary_mask, unseen=True
    #)
    #noisecov_QU_masked = mask.apply_binary_mask(noisecov[:, 1:], binary_mask, unseen=True)

    freq_maps_preprocessed_QU_masked = freq_maps_preprocessed[:, 1:].copy()
    for i_m, map_set in enumerate(config.map_sets):
        _ = mask.apply_binary_mask(
            freq_maps_preprocessed_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=True
        )
    noisecov_QU_masked = noisecov[:, 1:].copy()
    for i_m, map_set in enumerate(config.map_sets):
        _ = mask.apply_binary_mask(
            noisecov_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=True
        ) 

    res = fg.separation_recipes.weighted_comp_sep(
        components,
        instrument,
        data=freq_maps_preprocessed_QU_masked,
        cov=noisecov_QU_masked,
        options=options,
        tol=tol,
        method=method,
    )

    A = MixingMatrix(*components)
    if config.parametric_sep_pars.passband_int:
        config.map_sets = passband.passband_constructor(
            config, manager, passband_int=config.parametric_sep_pars.passband_int
        )
        passbands_norm = passband.fgbuster_passband(config.map_sets)
        instrument = {"frequency": passbands_norm}
        A_ev = A.evaluator(instrument["frequency"])
    else:
        instrument = {"frequency": config.frequencies}
        A_ev = A.evaluator(np.array(instrument["frequency"]))

    A_maxL = A_ev(res.x)
    res.A_maxL = A_maxL

    # W_maxL = algebra.W(A_maxL, invN=1 / noisecov_QU_masked)
    W_maxL = np.einsum("ijsp, jf, fsp -> ifsp", res.invAtNA[:, :], A_maxL.T, 1 / noisecov_QU_masked)

    res.W_maxL = W_maxL

    logger.info(f"Success: {res.success} -> {res.message}")
    logger.info(f"Spectral parameters {res.params} -> {res.x}")
    timer.stop("do-compsep")

    return res


def load_megabuster_operators(manager: DataManager, config: Config):
    with Timer("load-covmat"):
        noisecov_fname = manager.path_to_pixel_noisecov
        logger.debug(f"Loading covmat from {noisecov_fname}")
        noisecov = np.load(noisecov_fname)

    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
        exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
        for exp in experiments
    }

    with Timer("load-obsmat"):
        obsmat_operator_fname = manager.get_path_list_or_None("suffix_obsmat_scipy")

        if np.all(np.array(obsmat_operator_fname) == Path()):
            # TODO: how to handle this case?
            logger.warning("No observation matrix file provided. Using identity matrix instead.")
            obsmat_operator_rhs = None
        elif np.any(np.array(obsmat_operator_fname) == Path()):
            msg_any_obs = "Not all observation matrix files are provided. Provide either all or none, partial set of observation matrices is not supported. A temporary solution is to provide a identity observation matrix for channels without filtering"
            raise ValueError(msg_any_obs)
        else:
            logger.debug(f"Loading observation matrix from {obsmat_operator_fname}")
            any_mask = next(iter(binary_mask.values()))
            npix = any_mask.size
            indices_mask = np.arange(npix)[hp.reorder(any_mask, r2n=True) != 0]
            mask_stacked_nest = np.hstack((indices_mask + npix, indices_mask + 2 * npix))
            MemoryUsage("Memory usage before build_obsmat_operator_from_flattened_matrices()")

            obsmat_operator_rhs = mb.io.build_obsmat_operator_from_flattened_matrices(
                mb.io.load_all_obsmat(
                    obsmat_operator_fname,
                    size_obsmat=3 * npix,
                    kind="precomputations_scipy",
                    mask_stacked=mask_stacked_nest,
                ),
                nstokes=2,
                return_transpose=True,
            )

        path_eigen_decomp_fname = manager.get_path_list_or_None("suffix_eigen_decomp")
        if np.all(np.array(path_eigen_decomp_fname) == Path()):
            # TODO: how to handle this case?
            logger.warning(
                "No eigen decomposition file provided for CG. Using identity matrix instead."
            )
            central_freq_op = None
            matrix_precond = None
        elif np.any(np.array(path_eigen_decomp_fname) == Path()):
            msg_any_obs = "Not all eigen decomposition files are provided. Provide either all or none, partial set of eigen decomposition for each frequency is not supported. A temporary solution is to provide a identity observation matrix for channels without filtering"
            raise ValueError(msg_any_obs)
        else:
            logger.debug(f"Loading observation matrix from {obsmat_operator_fname}")
            central_freq_op = mb.tools.get_dense_furax_operator_from_freq_array(
                mb.io.load_matrix_precond(path_eigen_decomp_fname, power_diagonal=1)
            )
            matrix_precond = mb.io.load_matrix_precond(path_eigen_decomp_fname, power_diagonal=-1)

    return noisecov, obsmat_operator_rhs, central_freq_op, matrix_precond

def load_true_noise_maps(manager: DataManager, config: Config, id_sim: int | None):
    """Load the true noise realisation saved by the mocker for sky sim `id_sim`,
    and preprocess it like the sky maps. Returns (n_freq, 3, npix) or None."""
    if id_sim is None:
        return None

    fnames = [Path(f) for f in list(manager.get_TRUE_noise_maps_filenames(id_sim))]
    for f in fnames:
        print(f"[TRUE NOISE] sim {id_sim} : {f} -> existe = {f.exists()}", flush=True)

    if not all(f.exists() for f in fnames):
        logger.warning(f"True noise maps not found for sim {id_sim}, skipping noise propagation.")
        return None

    noise_freq_maps = [hp.read_map(f, field=None) for f in fnames]

    # Même traitement que l'étape de preproc
    if config.pre_proc_pars.common_beam_correction != 0:
        noise_freq_maps = common_beam_and_nside(
            nside=config.nside,
            common_beam=config.pre_proc_pars.common_beam_correction,
            frequency_beams=config.beams,
            freq_maps=noise_freq_maps,
            lmax=config.lmax,
        )

    return np.asarray(noise_freq_maps, dtype=float)


def megabuster_comp_sep(
    manager: DataManager,
    config: Config,
    noisecov,
    real_noisecov,
    obsmat_operator_rhs,
    central_freq_op,
    matrix_precond,
    id_sim: int | None = None,
):
    with Timer("load-maps"):
        preproc_maps_fname = manager.get_path_to_preprocessed_maps(id_sim)
        logger.debug(f"Loading input maps from {preproc_maps_fname}")
        freq_maps_preprocessed = np.load(preproc_maps_fname)
        if config.pre_proc_pars.use_real_beams:
            real_preproc_maps_fname = manager.get_path_to_preprocessed_real_maps(id_sim)
            real_freq_maps_preprocessed = np.load(real_preproc_maps_fname)

    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
        exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
        for exp in experiments
    }

    apply_before_paramestimation = False
    if config.map2cl_pars.DEBUG_cut_scales and apply_before_paramestimation:
        # I'm keeping this in for now until we have full confirmation that the Obs(noise_1/f) is correct
        logger.warning("TEST: Applying smooth cut at large scales to component maps")
        logger.warning("TO BE DEPRECATED")
        logger.warning("TO BE DEPRECATED")
        logger.warning("TO BE DEPRECATED")
        cut_array_test = get_smooth_scale_cut(30, 1, lmax=3 * config.nside)
        freq_maps_cut = cut_map_scales(freq_maps_preprocessed, cut_array_test, config.nside)
        freq_maps_preprocessed = freq_maps_cut
        if config.pre_proc_pars.use_real_beams:
            real_freq_maps_cut = cut_map_scales(real_freq_maps_preprocessed, cut_array_test, config.nside)
            real_freq_maps_preprocessed = freq_maps_cut

    timer = Timer()
    timer.start("do-compsep")

    if config.parametric_sep_pars.passband_int:
        logger.info("Using passband-integration for the component separation step.")
        msg_passband = "Megabuster does not support passband integration yet. \nPlease use FGBuster for this feature."
        raise NotImplementedError(msg_passband)
    if config.parametric_sep_pars.use_bandpass:
        logger.info("Using top-hat passbands for the component separation step.")
        config.map_sets = passband.top_hat_passbands(
            config.map_sets, config.parametric_sep_pars.tophat_width
        )
    if config.parametric_sep_pars.include_synchrotron:
        components = ["cmb", "dust", "synchrotron"]  # TODO move default to config
        first_guess = {"beta_dust": np.array(1.54), "beta_pl": np.array(-3.0)}
        ordering_pars = ["beta_dust", "beta_pl"]
    else:
        components = ["cmb", "dust"]  # TODO move default to config
        first_guess = {"beta_dust": np.array(1.54)}
        ordering_pars = ["beta_dust"]

    # get the 'options' through the appropriate method which returns a dict
    options = config.parametric_sep_pars.get_minimize_options_as_dict()
    tol = config.parametric_sep_pars.minimize_tol
    method = config.parametric_sep_pars.minimize_method

    megabuster_options = config.parametric_sep_pars.get_megabuster_options_as_dict()

    solver_name = megabuster_options["solver_name"]
    assert solver_name in SOLVER_NAMES.__args__, (
        f"Solver name must be one of {SOLVER_NAMES.__args__}."
    )

    # FGBuster's weighted component separation used hp.UNSEEN to ignore masked pixels
    # If put to 0, I don't think they weigh on the outcome but it slows the process down and can result in warnings/errors

    # Mask each map_set's preprocessed maps with its own experiment's binary mask
    freq_maps_preprocessed_QU_masked = freq_maps_preprocessed[:, 1:].copy()
    for i_m, map_set in enumerate(config.map_sets):
        _ = mask.apply_binary_mask(
            freq_maps_preprocessed_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=False
        )
    if config.pre_proc_pars.use_real_beams:
        real_freq_maps_preprocessed_QU_masked = real_freq_maps_preprocessed[:, 1:].copy()
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                real_freq_maps_preprocessed_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=False
            )
    else:
        real_freq_maps_preprocessed_QU_masked = None

    #noisecov_QU_masked = mask.apply_binary_mask(noisecov[:, 1:], binary_mask, unseen=False)
    #noisecov_QU_masked = noisecov[:, 1:]

    noisecov_QU_masked = noisecov[:, 1:].copy()
    for i_m, map_set in enumerate(config.map_sets):
        _ = mask.apply_binary_mask(
            noisecov_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=False
        ) #Semble être de l'overkill le bruit est censé déjà être masqué non ?
    inverse_noisecov_QU_masked = np.zeros_like(noisecov_QU_masked)
    inverse_noisecov_QU_masked[noisecov_QU_masked != 0] = (
        1.0 / noisecov_QU_masked[noisecov_QU_masked != 0]
    )
    invN_matrix = {}
    for exp in experiments:
        idx = [i for i, m in enumerate(config.map_sets) if m.exp_tag == exp]
        invN_matrix[exp] = inverse_noisecov_QU_masked[idx]
    if config.pre_proc_pars.use_real_beams:
        #real_noisecov_QU_masked = mask.apply_binary_mask(real_noisecov[:, 1:], binary_mask, unseen=False)
        real_noisecov_QU_masked = real_noisecov[:, 1:].copy()
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                real_noisecov_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=False
            )
        #real_noisecov_QU_masked = real_noisecov[:, 1:]
        real_inverse_noisecov_QU_masked_full = np.zeros_like(real_noisecov_QU_masked)
        real_inverse_noisecov_QU_masked_full[real_noisecov_QU_masked != 0] = (
            1.0 / real_noisecov_QU_masked[real_noisecov_QU_masked != 0]
        )
        real_invN_matrix = {}
        for exp in experiments:
            idx = [i for i, m in enumerate(config.map_sets) if m.exp_tag == exp]
            real_invN_matrix[exp] = real_inverse_noisecov_QU_masked_full[idx]
    else:
        real_invN_matrix = None

    max_iter = options["maxiter"]  # if method != "TNC" else options["maxfun"]

    #if method == "TNC":
    #    logger.warning(
    #        "Changing method=TNC to method='scipy_tnc' for compatibility with megabuster and furax_cs."
    #    )
    #    method = "scipy_tnc"
        # dict_parameters_minimization = {"max_fun": max_iter, "tol": tol, 'solver_name': method}
    # else:
    dict_parameters_minimization = {
        "max_iter": max_iter,
        "tol": tol,
        "solver_name": solver_name,
        "options": megabuster_options.get("minimizer_options", dict()),
    }

    #Get miscalibration angles prior
    #if megabuster_options["use_calibration_matrix"]:
    # Centres du prior tirés autour de la vraie valeur (sims uniquement !)
    central = np.asarray(config.angle_central_value, dtype=float)
    sigma   = np.asarray(config.angle_uncertainty, dtype=float)
    #if id_sim is not None:
    #    rng = np.random.default_rng([config.map_sim_pars.cmb_seed, id_sim, 54321])
    #    prior_centers = central + rng.normal(0.0, sigma)
    #    logger.info(f"sigma prior (doit être en rad) = {sigma}")
    #    out_dir = manager.get_path_to_components(id_sim)
    #    out_dir.mkdir(parents=True, exist_ok=True)
    #    np.save(out_dir / "prior_centers.npy", prior_centers)
    #    logger.info(f"sim {id_sim}: prior centers = {prior_centers}")
    #else:
    #    prior_centers = central   # vraies données : centre = ta mesure de calibration

    prior_centers = central

    angles_prior_dict = {
        "angle_central_value": list(prior_centers),
        "angle_uncertainty": config.angle_uncertainty,
    }
    #angles_prior_dict = {"angle_central_value": config.angle_central_value, "angle_uncertainty": config.angle_uncertainty}
    angles_names = [f'angle_{i}' for i in range(len(config.angle_uncertainty))]
    #if megabuster_options["use_calibration_matrix"]:
    solver_name = "ADABK0"
    #solver_name="scipy_tnc"
    #solver_name="optax_lbfgs"

    # import IPython; IPython.embed()

    # ------------------------------------------------------------------
    # Estimation des paramètres à basse résolution (si degraded_nside est défini),
    # puis application des paramètres estimés aux cartes à config.nside.
    # ------------------------------------------------------------------
    degraded_nside = config.noise_cov_pars.degraded_nside
    res_low = None
    first_guess_highres = first_guess
    do_minimization_highres = True

    if degraded_nside is not None and degraded_nside != config.nside:
        binary_mask_low = {
            exp: degrade_mask(binary_mask[exp], degraded_nside) for exp in experiments
        }

        # Cartes du ciel : moyenne par blocs (même fonction que pour la noisecov basse résolution)
        freq_maps_low = degrade_maps(freq_maps_preprocessed_QU_masked, degraded_nside)
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                freq_maps_low[i_m], binary_mask_low[map_set.exp_tag], unseen=False
            )

        # Covariance de bruit calculée par l'agrégateur à degraded_nside
        noisecov_low_fname = path_to_pixel_noisecov_lowres(manager, degraded_nside)
        logger.info(f"Loading low-resolution covmat from {noisecov_low_fname}")
        noisecov_low_QU = np.load(noisecov_low_fname)[:, 1:].copy()
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                noisecov_low_QU[i_m], binary_mask_low[map_set.exp_tag], unseen=False
            )
        inverse_noisecov_low = np.zeros_like(noisecov_low_QU)
        inverse_noisecov_low[noisecov_low_QU != 0] = 1.0 / noisecov_low_QU[noisecov_low_QU != 0]
        invN_matrix_low = {}
        for exp in experiments:
            idx = [i for i, m in enumerate(config.map_sets) if m.exp_tag == exp]
            invN_matrix_low[exp] = inverse_noisecov_low[idx]

        logger.info(f"Fitting compsep parameters at nside {degraded_nside}")
        res_low = mb.compsep.perform_compsep(
            config,
            manager,
            first_guess_params=first_guess,
            fixed_params={"temp_dust": 20.0},
            sky_map=freq_maps_low,
            real_sky_map=None,
            frequencies=np.array(config.frequencies),
            invN_matrix=invN_matrix_low,
            real_invN_matrix=None,
            do_minimization=True,
            binary_mask=binary_mask_low,
            obs_mat_operator=None,
            obsmat_operator_rhs=obsmat_operator_rhs,
            use_calibration_matrix = megabuster_options["use_calibration_matrix"],
            use_obsmat = megabuster_options["use_obsmat"],
            # copie : perform_compsep vide ce dictionnaire avec pop()
            angles_prior_dict = copy.deepcopy(angles_prior_dict),
            angles_names = angles_names,
            use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
            use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
            central_freq_op=central_freq_op,
            matrix_precond=matrix_precond,
            solver_name=solver_name,
            dictionary_parameters_minimization=dict_parameters_minimization,
            dictionary_parameters_CG={
                "max_steps_CG": megabuster_options["max_steps_CG"],
                "tol_CG": megabuster_options["tol_CG"],
            },
            ordering_parameter=ordering_pars+angles_names,
            ordering_component=components,
            dust_nu0=150.0,
            synchrotron_nu0=150.0,
            use_hessienne = megabuster_options["use_hessienne"],
            use_hmc = megabuster_options["use_hmc"],
            n_warm = megabuster_options["n_warm"],
            n_samples = megabuster_options["n_samples"],
            use_bandpass = config.parametric_sep_pars.use_bandpass,
        )
        estimated_params = {str(name): res_low.x[i] for i, name in enumerate(res_low.params)}
        logger.info(f"Parameters estimated at nside {degraded_nside}: {estimated_params}")

        # À config.nside : pas de minimisation, on applique les paramètres estimés
        first_guess_highres = estimated_params
        do_minimization_highres = False

    if megabuster_options["use_beam_operator"]:
        #res = mb.Back_BO.perform_compsep(
        #res = mb.beam_compsep.perform_compsep(
        res = mb.compsep.perform_compsep(
            config,
            manager,
            first_guess_params=first_guess_highres,  # {"beta_dust": np.array(1.54), "beta_pl": np.array(-3.0)},
            fixed_params={"temp_dust": 20.0},
            sky_map=freq_maps_preprocessed_QU_masked,
            real_sky_map=real_freq_maps_preprocessed_QU_masked,
            frequencies=np.array(config.frequencies),
            invN_matrix=invN_matrix,
            real_invN_matrix=real_invN_matrix,
            do_minimization=do_minimization_highres,
            binary_mask=binary_mask,
            #binary_mask=None,
            obs_mat_operator=None,
            obsmat_operator_rhs=obsmat_operator_rhs,
            use_calibration_matrix = megabuster_options["use_calibration_matrix"],
            use_obsmat = megabuster_options["use_obsmat"],
            angles_prior_dict = copy.deepcopy(angles_prior_dict),
            angles_names = angles_names,
            use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
            use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
            central_freq_op=central_freq_op,
            matrix_precond=matrix_precond,
            solver_name=solver_name,
            dictionary_parameters_minimization=dict_parameters_minimization,
            dictionary_parameters_CG={
                "max_steps_CG": megabuster_options["max_steps_CG"],
                "tol_CG": megabuster_options["tol_CG"],
            },
            ordering_parameter=ordering_pars+angles_names,
            ordering_component=components,
            dust_nu0=150.0,
            synchrotron_nu0=150.0,
            # components_list=components, #TODO: For future when no_synch options is merged in megabuster
            use_hessienne = megabuster_options["use_hessienne"] and res_low is None,
            use_hmc = megabuster_options["use_hmc"] and res_low is None,
            n_warm = megabuster_options["n_warm"],
            n_samples = megabuster_options["n_samples"],
            use_bandpass = config.parametric_sep_pars.use_bandpass,
        )
    else:
        res = mb.compsep.perform_compsep(
            config,
            manager,
            first_guess_params=first_guess_highres,  # {"beta_dust": np.array(1.54), "beta_pl": np.array(-3.0)},
            fixed_params={"temp_dust": 20.0},
            sky_map=freq_maps_preprocessed_QU_masked,
            real_sky_map=real_freq_maps_preprocessed_QU_masked,
            frequencies=np.array(config.frequencies),
            invN_matrix=invN_matrix,
            real_invN_matrix=real_invN_matrix,
            do_minimization=do_minimization_highres,
            binary_mask=binary_mask,
            obs_mat_operator=None,
            obsmat_operator_rhs=obsmat_operator_rhs,
            use_calibration_matrix = megabuster_options["use_calibration_matrix"],
            use_obsmat = megabuster_options["use_obsmat"],
            angles_prior_dict = copy.deepcopy(angles_prior_dict),
            angles_names = angles_names,
            use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
            use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
            central_freq_op=central_freq_op,
            matrix_precond=matrix_precond,
            solver_name=solver_name,
            dictionary_parameters_minimization=dict_parameters_minimization,
            dictionary_parameters_CG={
                "max_steps_CG": megabuster_options["max_steps_CG"],
                "tol_CG": megabuster_options["tol_CG"],
            },
            ordering_parameter=ordering_pars+angles_names,
            ordering_component=components,
            dust_nu0=150.0,
            synchrotron_nu0=150.0,
            # components_list=components, #TODO: For future when no_synch options is merged in megabuster
            use_hessienne = megabuster_options["use_hessienne"] and res_low is None,
            use_hmc = megabuster_options["use_hmc"] and res_low is None,
            n_warm = megabuster_options["n_warm"],
            n_samples = megabuster_options["n_samples"],
            use_bandpass = config.parametric_sep_pars.use_bandpass,
        )

    if res_low is not None:
        # Statut de la minimisation (faite à basse résolution) et sorties éventuelles
        # de la hessienne / du HMC calculées à basse résolution
        res.success = res_low.success
        res.message = f"[nside {degraded_nside}] {res_low.message}"
        res.Cov = res_low.Cov
        res.mean_deg = res_low.mean_deg
        res.mc_samples = res_low.mc_samples
        del res_low


    if config.map2cl_pars.DEBUG_cut_scales and not apply_before_paramestimation:
        # I'm keeping this in for now until we have full confirmation that the Obs(noise_1/f) is correct
        logger.warning("TEST: Applying smooth cut at large scales to component maps")
        logger.warning("TEST: DOING IT AFTER PARAM ESTIMATION")
        logger.warning("TO BE DEPRECATED")
        logger.warning("TO BE DEPRECATED")
        logger.warning("TO BE DEPRECATED")

        cut_array = get_smooth_scale_cut(30, 1, lmax=3 * config.nside)
        freq_maps_cut = cut_map_scales(freq_maps_preprocessed, cut_array, config.nside)
        freq_maps_preprocessed_QU_masked_cut = freq_maps_cut[:, 1:].copy()
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                freq_maps_preprocessed_QU_masked_cut[i_m], binary_mask[map_set.exp_tag], unseen=False
            )

        res_first_guess = (
            {"beta_dust": res.x[0], "beta_pl": res.x[1]}
            if config.parametric_sep_pars.include_synchrotron
            else {"beta_dust": res.x[0]}
        )
        res_cut = mb.compsep.perform_compsep(
            first_guess_params=res_first_guess,  # {"beta_dust": res.x[0], "beta_pl": res.x[1]},
            fixed_params={"temp_dust": 20.0},
            sky_map=freq_maps_preprocessed_QU_masked_cut,
            real_sky_map=real_freq_maps_preprocessed_QU_masked,
            frequencies=np.array(config.frequencies),
            invN_matrix=invN_matrix,
            real_invN_matrix=real_invN_matrix,
            do_minimization=False,
            binary_mask=binary_mask,
            obs_mat_operator=None,
            obsmat_operator_rhs=obsmat_operator_rhs,
            use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
            use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
            central_freq_op=central_freq_op,
            matrix_precond=matrix_precond,
            dictionary_parameters_minimization=dict_parameters_minimization,
            dictionary_parameters_CG={
                "max_steps_CG": megabuster_options["max_steps_CG"],
                "tol_CG": megabuster_options["tol_CG"],
            },
            ordering_parameter=ordering_pars,
            ordering_component=components,
            dust_nu0=150.0,
            synchrotron_nu0=150.0,
            is_noise_map = False,
            use_bandpass = config.parametric_sep_pars.use_bandpass,
        )
        res.s = res_cut.s

    logger.info(f"Success: {res.success} -> {res.message}")
    logger.info(f"Spectral parameters {res.params} -> {res.x}")
    timer.stop("do-compsep")

    common_nhits_map = {
        exp: hp.read_map(manager.path_to_common_nhits_map(exp)) for exp in experiments
    }
    hit_map_full = np.array([common_nhits_map[m.exp_tag] for m in config.map_sets])  # (n_freq, n_pix_full)

    i_cmb = 0
    #w_cmb_abs = np.abs(res.W_array[i_cmb])  # (s_out, n_freq, s_in, n_pix_retain)

    #hit_map_arr = np.repeat(hit_map_full[:, None, :], 2, axis=1)  # (n_freq, s_in, n_pix_full)

    #weight_map_cmb = np.einsum('sfip,fip->sp', w_cmb_abs, hit_map_arr)  # (n_stokes, n_pix)
    #res.weight_map_cmb = weight_map_cmb.mean(axis=0)  # réduction Q/U -> 1D

    # --- Propagate the true noise of this sky sim through the compsep, with the estimated params ---
    res.s_true_noise = None
    true_noise = load_true_noise_maps(manager, config, id_sim)

    if true_noise is not None and config.pre_proc_pars.use_real_beams:
        logger.warning("True noise propagation not implemented with use_real_beams, skipping.")
        true_noise = None
    if true_noise is not None:

        noise_QU_masked = true_noise[:, 1:].copy()
        for i_m, map_set in enumerate(config.map_sets):
            _ = mask.apply_binary_mask(
                noise_QU_masked[i_m], binary_mask[map_set.exp_tag], unseen=False
            )

        # Paramètres estimés : res.params est dans le MÊME ordre que res.x
        estimated_params = {str(name): res.x[i] for i, name in enumerate(res.params)}
        missing = [n for n in angles_names if n not in estimated_params]
        if missing:
            raise ValueError(f"Angles estimés absents de res.params : {missing}")
        logger.info(f"Propagating true noise with estimated params: {estimated_params}")

        compsep_func = (
            #mb.beam_compsep.perform_compsep
            #if megabuster_options["use_beam_operator"]
            #else mb.compsep.perform_compsep
            mb.compsep.perform_compsep
        )
        with Timer("compsep-true-noise"):
            res_noise = compsep_func(
                config,
                manager,
                first_guess_params=estimated_params,  # betas ET angles estimés
                fixed_params={"temp_dust": 20.0},
                sky_map=noise_QU_masked,
                real_sky_map=None,
                frequencies=np.array(config.frequencies),
                invN_matrix=invN_matrix,
                real_invN_matrix=None,
                do_minimization=False,
                binary_mask=binary_mask,
                obs_mat_operator=None,
                obsmat_operator_rhs=obsmat_operator_rhs,
                use_calibration_matrix=megabuster_options["use_calibration_matrix"],
                use_obsmat=megabuster_options["use_obsmat"],
                # dictionnaire neuf (megabuster le vide avec pop) ; sans minimisation,
                # il n'écrase plus les angles de first_guess_params
                angles_prior_dict={
                    "angle_central_value": config.angle_central_value,
                    "angle_uncertainty": config.angle_uncertainty,
                },
                angles_names=list(angles_names),
                use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
                use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
                central_freq_op=central_freq_op,
                matrix_precond=matrix_precond,
                solver_name=solver_name,
                dictionary_parameters_minimization=dict_parameters_minimization,
                dictionary_parameters_CG={
                    "max_steps_CG": megabuster_options["max_steps_CG"],
                    "tol_CG": megabuster_options["tol_CG"],
                },
                ordering_parameter=ordering_pars + angles_names,
                ordering_component=components,
                dust_nu0=150.0,
                synchrotron_nu0=150.0,
                use_hessienne=False,
                use_hmc=False,
                n_warm=megabuster_options["n_warm"],
                n_samples=megabuster_options["n_samples"],
                use_bandpass=config.parametric_sep_pars.use_bandpass,
            )
        res.s_true_noise = np.array(res_noise.s, copy=True)
        del res_noise

    return res


def save_compsep_results(manager: DataManager, config: Config, res, id_sim: int | None = None):
    path = manager.get_path_to_components(id_sim)
    path.mkdir(parents=True, exist_ok=True)
    fname_results = manager.get_path_to_compsep_results(id_sim)
    if config.parametric_sep_pars.use_harmonic_compsep:
        fname_compalms = manager.get_path_to_components_alms(id_sim)
    fname_compmaps = manager.get_path_to_components_maps(id_sim)

    res_dict = {}
    for attr in dir(res):
        if (
            not attr.startswith("__")
            and attr not in ("s", "diagonal_central_term", "s_true_noise")  # <-- ajout de s_true_noise
        ) and not isfunction(getattr(res, attr)):
            res_dict[attr] = getattr(res, attr)

    # Saving result dict
    logger.info(f"Saving compsep results to {fname_results}")
    np.savez(fname_results, **res_dict)

    if config.parametric_sep_pars.use_harmonic_compsep:
        # Saving component alms
        logger.info(f"Saving component alms to {fname_compalms}")
        np.save(fname_compalms, res.s_alm)

    # Saving component maps
    logger.info(f"Saving component maps to {fname_compmaps}")
    np.save(fname_compmaps, res.s)

    # Saving true noise propagated through the compsep (NOUVEAU)
    if getattr(res, "s_true_noise", None) is not None:
        fname_compmaps = Path(fname_compmaps)
        fname_true_noise = fname_compmaps.with_name(fname_compmaps.stem + "_true_noise.npy")
        logger.info(f"Saving true noise component maps to {fname_true_noise}")
        np.save(fname_true_noise, res.s_true_noise)

    #if config.parametric_sep_pars.use_megabuster and res.diagonal_central_term is not None:
    #    import pickle
    #    fname_operator = fname_results.with_suffix('.pkl')
    #    logger.info(f"Saving diagonal_central_term operator to {fname_operator}")
    #    with open(fname_operator, "wb") as f:
    #        pickle.dump(res.diagonal_central_term, f)


def compsep_and_save(
    config: Config,
    manager: DataManager,
    noisecov,
    real_noisecov,
    obsmat_operator_rhs,
    central_freq_op,
    matrix_precond,
    id_sim: int | None = None,
):
    with Timer("weighted-compsep"):
        if config.parametric_sep_pars.use_harmonic_compsep:
            res = harmonic_comp_sep_interface(manager, config, id_sim=id_sim)
        elif config.parametric_sep_pars.use_megabuster:
            MemoryUsage("Memory usage BEFORE megabuster_comp_sep()")
            res = megabuster_comp_sep(
                manager,
                config,
                noisecov,
                real_noisecov if config.pre_proc_pars.use_real_beams else None,
                obsmat_operator_rhs,
                central_freq_op,
                matrix_precond,
                id_sim=id_sim,
            )
            MemoryUsage("Memory usage AFTER megabuster_comp_sep()/n/n")
        else:
            res = weighted_comp_sep(manager, config, id_sim=id_sim)
    save_compsep_results(manager, config, res, id_sim=id_sim)
    del res
    import gc
    gc.collect()
    return id_sim

def _child_entrypoint(args, queue, gpu_id=None):
    import os
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # AVANT les imports

    global mb
    import megabuster as mb
    try:
        result = compsep_and_save(*args)
        queue.put(("ok", result))
    except Exception:
        import traceback
        queue.put(("err", traceback.format_exc()))

def compsep_and_save_isolated(*args, gpu_id=None):
    import os
    ctx = mp.get_context("spawn")
    # Remove MPI-related env vars so the spawned child process doesn't
    # try to join the parent's MPI world (causes a silent hang under mpirun).
    env_backup = os.environ.copy()
    for key in list(os.environ.keys()):
        if key.startswith(("OMPI_", "PMIX_", "PMI_")):
            del os.environ[key]

    queue = ctx.Queue()
    p = ctx.Process(target=_child_entrypoint, args=(args, queue, gpu_id))
    p.start()
    status, payload = queue.get()
    p.join()

    os.environ.clear()
    os.environ.update(env_backup)

    if status == "err":
        raise RuntimeError(f"Échec dans le processus fille:\n{payload}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Component separation")
    parser.add_argument("--config", type=Path, required=True, help="config file")
    parser.add_argument(
        "--start_nsim", type=int, required=False, default=0, help="Simulation number to start with"
    )

    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    manager = DataManager(config)

    world, rank, size = get_world()
    if rank == 0:
        manager.dump_config()

    if config.parametric_sep_pars.use_megabuster:
        if config.parametric_sep_pars.megabuster_options.use_obsmat:
            noisecov, obsmat_operator_rhs, central_freq_op, matrix_precond = load_megabuster_operators(
                manager, config
            )
        else:
            with Timer("load-covmat"):
                noisecov_fname = manager.path_to_pixel_noisecov
                logger.debug(f"Loading covmat from {noisecov_fname}")
                noisecov = np.load(noisecov_fname)
                real_noisecov_fname = manager.path_to_real_pixel_noisecov
                logger.debug(f"Loading real covmat from {real_noisecov_fname}")
                if config.pre_proc_pars.use_real_beams:
                    real_noisecov = np.load(real_noisecov_fname)
            obsmat_operator_rhs = None
            central_freq_op = None
            matrix_precond = None
    else:
        noisecov = None
        obsmat_operator_rhs = None
        central_freq_op = None
        matrix_precond = None
    n_sim_sky = config.map_sim_pars.n_sim
    if n_sim_sky == 0:  # No sky simulations: run preprocessing on the real data
        compsep_and_save_isolated(
            config,
            manager,
            noisecov,
            real_noisecov if config.pre_proc_pars.use_real_beams else None,
            obsmat_operator_rhs,
            central_freq_op,
            matrix_precond,
            id_sim=None,
        )
    else:
        with MPICommExecutor() as executor:
            if executor is not None:
                logger.info(f"Distributing work to {executor.num_workers} workers")
                func = partial(
                    compsep_and_save_isolated,
                    config,
                    manager,
                    noisecov,
                    real_noisecov if config.pre_proc_pars.use_real_beams else None,
                    obsmat_operator_rhs,
                    central_freq_op,
                    matrix_precond,
                )
                for result in executor.map(func, range(args.start_nsim, n_sim_sky), unordered=True):
                    logger.info(f"Finished component separation on map {result + 1} / {n_sim_sky}")


if __name__ == "__main__":
    main()