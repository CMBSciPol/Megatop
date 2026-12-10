import argparse
from functools import partial
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from inspect import isfunction  # noqa: E402

import fgbuster as fg  # noqa: E402
import healpy as hp  # noqa: E402
import megabuster as mb  # noqa: E402
import numpy as np  # noqa: E402
from fgbuster.component_model import CMB, Dust, Synchrotron  # noqa: E402
from fgbuster.mixingmatrix import MixingMatrix  # noqa: E402
from fgbuster.separation_recipes import _format_alms, _r_to_c_alms  # noqa: E402
from furax_cs import SOLVER_NAMES  # noqa: E402

import megatop.utils.harmonic as hu  # noqa: E402
from megatop import Config, DataManager  # noqa: E402
from megatop.utils import Timer, logger, mask, passband  # noqa: E402
from megatop.utils.compsep import (  # noqa: E402
    cut_map_scales,
    get_smooth_scale_cut,
    set_alm_tozero_below_lmin,
)
from megatop.utils.mpi import get_world  # noqa: E402
from megatop.utils.utils import MemoryUsage, PSMemoryUsage  # noqa: E402


def check_negative_inv_N_ell_b4_compsep(inv_Nell, harmonic_ell_min=0):
    has_negative = np.any(inv_Nell < 0, axis=(1, 2, 3))

    # For each ell, is there any negative value at ell or above?
    negative_above = np.logical_or.accumulate(has_negative[::-1])[::-1]

    # First ell for which there are no negatives above
    ell_min = np.argmax(~negative_above)

    assert ell_min < harmonic_ell_min, (
        f"Negative inverse noise covariance found at ell < {harmonic_ell_min}, first ell with no negatives above: {ell_min}, please check your noise covariance estimation and/or the lmin used in the harmonic compsep."
    )

    if ell_min > harmonic_ell_min:
        logger.info(
            f"Negative inverse noise covariance found at ell < {harmonic_ell_min}, first ell with no negatives above: {ell_min}, you could use a lower harmonic ell_min based on the noise_covariance alone and have access to more modes."
        )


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
    # If you want to use auto AND cross spectra, use get_and_format_inv_Nl_with_cross
    Cl_from_maps = np.load(manager.path_to_nl_noisecov_unbinned)
    # add 0 for first bins in the last dimension (ell)
    Cl_from_maps = np.pad(
        Cl_from_maps,
        ((0, 0), (0, 0), (config.parametric_sep_pars.harmonic_lmin, 0)),
        mode="constant",
        constant_values=0,
    )
    inv_Cl_from_maps = np.zeros_like(Cl_from_maps)

    inv_Cl_from_maps[:, :, config.parametric_sep_pars.harmonic_lmin :] = (
        # 1 / Cl_from_maps[:, 1:, config.parametric_sep_pars.harmonic_lmin :]
        1 / Cl_from_maps[:, :, config.parametric_sep_pars.harmonic_lmin :]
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


def get_and_format_inv_Nl_with_cross(
    manager: DataManager, lmin: int = 0, put_negative_to_zero: bool = False
):
    """
    Loads noise Cl estimated from noise map simulations.
    Makes sure that there is a value for each ell by adding concatenating 0 up to ell_min
    Computes inverse noise covariance by inverting the 2x2 EE, EB, BE, BB matrix for each frequency and ell.
    HERE THE INPUT IS ASSUMED TO HAVE CROSS-SPECTRA (TT, EE, EB, BE, BB)
    """

    # Importing noise Cl computer in pixel_noisecov_estimater.py
    # Here we use the cl_unbinned from namaster wich is C_ell instead of C_bin
    # Each C_ell in a bin is equal to C_bin
    # Cl_from_maps is a 3D array with shape (n_freq, n_spectra, n_ell)

    Cl_from_maps = np.load(
        # manager.path_to_nl_noisecov_unbinned.with_name("covar_cl_unbinned_with_cross.npy")
        # manager.path_to_nl_noisecov_unbinned_with_cross
        manager.path_to_nl_noisecov_unbinned
    )
    # add 0 for first bins in the last dimension (ell)
    Cl_from_maps[..., :lmin] *= 0
    # Cl_from_maps = np.pad(
    #     Cl_from_maps,
    #     ((0, 0), (0, 0), (config.parametric_sep_pars.harmonic_lmin, 0)),
    #     mode="constant",
    #     constant_values=0,
    # )

    Cl_EBmatrix = np.zeros([Cl_from_maps.shape[0], 2, 2, Cl_from_maps.shape[2]])
    Cl_EBmatrix[:, 0, 0] = Cl_from_maps[:, 0]  # Cl_from_maps[:, 1]  # EE
    Cl_EBmatrix[:, 0, 1] = Cl_from_maps[:, 1]  # Cl_from_maps[:, 2]  # EB
    Cl_EBmatrix[:, 1, 0] = Cl_from_maps[:, 2]  # Cl_from_maps[:, 3]  # BE
    Cl_EBmatrix[:, 1, 1] = Cl_from_maps[:, 3]  # Cl_from_maps[:, 4]  # BB

    non_zero_index = np.where(Cl_EBmatrix.swapaxes(1, -1) != np.zeros((2, 2)))
    inv_ClEBmatrix = np.zeros_like(Cl_EBmatrix)
    inv_ClEBmatrix[..., non_zero_index[1]] = np.linalg.inv(
        Cl_EBmatrix.swapaxes(1, -1)[:, non_zero_index[1]]
    ).swapaxes(1, -1)

    invNl_diag_QU_diagfreq = np.zeros(
        (Cl_from_maps.shape[-1], 3, Cl_from_maps.shape[0], Cl_from_maps.shape[0])
    )

    for i in range(Cl_from_maps.shape[0]):
        invNl_diag_QU_diagfreq[:, 1, i, i] = inv_ClEBmatrix[i, 0, 0]
        invNl_diag_QU_diagfreq[:, 2, i, i] = inv_ClEBmatrix[i, 1, 1]

    if put_negative_to_zero:
        inv_ClEBmatrix[np.where(inv_ClEBmatrix < 0)] = 0
        invNl_diag_QU_diagfreq[np.where(invNl_diag_QU_diagfreq < 0)] = 0

    return inv_ClEBmatrix, invNl_diag_QU_diagfreq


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

    # invN = get_and_format_inv_Nl(manager, config)
    use_cross_test = True
    # import IPython; IPython.embed()
    # if use_cross_test and config.pre_proc_pars.correct_for_TF:

    invN_with_cross, invN_with_cross_diagQU_diagfreq = get_and_format_inv_Nl_with_cross(
        manager,
        lmin=30,
        put_negative_to_zero=True,  # config.parametric_sep_pars.harmonic_lmin
    )
    check_negative_inv_N_ell_b4_compsep(
        invN_with_cross_diagQU_diagfreq,
        harmonic_ell_min=30,  # config.parametric_sep_pars.harmonic_lmin
    )

    invN_compsep = invN_with_cross_diagQU_diagfreq
    invN_with_cross_full, _ = get_and_format_inv_Nl_with_cross(manager, lmin=0)
    # import IPython; IPython.embed()
    # invN_with_cross_full=np.abs(invN_with_cross_full)

    # import IPython; IPython.embed()
    # else:
    #     invN_compsep_pol = get_and_format_inv_Nl(manager, config)
    #     invN_compsep = np.zeros((invN_compsep_pol.shape[0], 3, invN_compsep_pol.shape[-2], invN_compsep_pol.shape[-1]))
    #     invN_compsep[:, 1, :, :] = invN_compsep_pol[:,0]
    #     invN_compsep[:, 2, :, :] = invN_compsep_pol[:,-1]
    #     invN_with_cross_diagQU_diagfreq = invN_compsep

    if use_cross_test and not config.pre_proc_pars.correct_for_TF:
        logger.warning("TODO: invN_with_cross implementation in noTF correction case?")
    invNlm = None

    instrument["fwhm"] = [None] * len(
        config.frequencies
    )  # we don't correct for the beam inside the harmonic compsep
    std_instr = fg.observation_helpers.standardize_instrument(instrument)

    with Timer("load-alms"):
        preproc_alms_fname = manager.get_path_to_preprocessed_alms(id_sim)
        logger.debug(f"Loading input maps from {preproc_alms_fname}")
        data_alms = np.load(preproc_alms_fname)

    data_alms_lmin = set_alm_tozero_below_lmin(
        data_alms.copy(), config.parametric_sep_pars.harmonic_lmin
    )

    data_alms_full = set_alm_tozero_below_lmin(data_alms.copy(), 0)

    res = fg.separation_recipes.harmonic_comp_sep(
        components,
        std_instr,
        data_alms_lmin,
        config.nside,
        config.lmax,
        invN=invN_compsep,
        invNlm=invNlm,
        mask=None,
        data_is_alm=True,
        options=options,
        tol=tol,
        method=method,
    )
    res.s_alm = res.s
    res.s_alm_old = res.s
    res.invAtNA_alm = res.invAtNA

    A = MixingMatrix(*components)
    A_ev = A.evaluator(np.array(instrument["frequency"]))
    A_maxL = A_ev(res.x)
    res.A_maxL = A_maxL

    compute_W_maxL_ell = False
    if compute_W_maxL_ell:
        # AtNA_ell = np.einsum("cf,lmfn,nk->lmck", A_maxL.T, invN, A_maxL)
        AtNA_ell = np.einsum("cf,lmfn,nk->lmck", A_maxL.T, invN_with_cross_diagQU_diagfreq, A_maxL)
        invAtNA_ell = np.zeros_like(AtNA_ell)
        invAtNA_ell[config.parametric_sep_pars.harmonic_lmin + 1 :, 1:] = np.linalg.inv(
            AtNA_ell[config.parametric_sep_pars.harmonic_lmin + 1 :, 1:]
        )
        res.invAtNA_ell = invAtNA_ell.T[:, :, 1:]  # removing TT
        W_maxL_ell = np.einsum(
            # "ckml, kf, lmfn -> cnml", res.invAtNA_ell, A_maxL.T, invN[:, 1:]
            "ckml, kf, lmfn -> cnml",
            res.invAtNA_ell,
            A_maxL.T,
            invN_with_cross_diagQU_diagfreq[:, 1:],
        )  # removing TT
        res.W_maxL_ell = W_maxL_ell

    """COMPUTING W in pixel space using pixel noise covariance"""
    logger.info("Computing W matrix in PIXEL space from harmonic compsep outputs")
    logger.info("Importing pixel based covariance")
    with Timer("load-covmat"):
        noisecov_fname = manager.path_to_pixel_noisecov
        logger.debug(f"Loading covmat from {noisecov_fname}")
        noisecov = np.load(noisecov_fname)

    noisecov_TQU_masked = mask.apply_binary_mask(noisecov, binary_mask, unseen=True)
    noisecov_QU_masked = noisecov_TQU_masked[:, 1:]

    AtNA = np.einsum("cf, fsp, fk->cksp", A_maxL.T, 1 / noisecov_QU_masked, A_maxL)

    res.invAtNA = np.linalg.inv(AtNA.T).T

    W_maxL = np.einsum("ijsp, jf, fsp -> ifsp", res.invAtNA[:, :], A_maxL.T, 1 / noisecov_QU_masked)
    res.W_maxL = W_maxL

    """COMPUTING W in lm space ignoring cross-spectra"""
    ell_em = hp.Alm.getlm(
        # config.parametric_sep_pars.harmonic_lmax, np.arange(data_alms_lmin.shape[-1])
        config.lmax,
        np.arange(data_alms_lmin.shape[-1]),
    )[0]
    ell_em = np.stack((ell_em, ell_em), axis=-1).reshape(-1)  # Because we use real alms
    # invNlm = np.array([invN[ell_, 1:, :, :] for ell_ in ell_em])
    invNlm = np.array([invN_with_cross_diagQU_diagfreq[ell_, 1:, :, :] for ell_ in ell_em])

    # AtNA_ = np.einsum("cf,lmfn,nk->lmck", A_maxL.T, invNlm, A_maxL)
    # check_invAtNA = np.zeros_like(AtNA_)
    # check_invAtNA[np.where(AtNA_ != np.zeros((3, 3)))[0]] = np.linalg.inv(
    #     AtNA_[np.where(AtNA_ != np.zeros((3, 3)))[0]]
    # )
    # print(
    #     "Check invAtNA difference:", np.max(np.abs(check_invAtNA[:, ::3] - res.invAtNA_alm))
    # )  # the [:,::3] is to select only the E and B components, since the TT component is not used in the harmonic compsep
    # print("Allclose invAtNA difference:", np.allclose(check_invAtNA[:, ::3], res.invAtNA_alm))

    W_maxL_lm_real = (res.invAtNA_alm @ A_maxL.T @ invNlm).T
    W_maxL_lm = _r_to_c_alms(W_maxL_lm_real)
    res.W_maxL_lm_NOcrossQU = W_maxL_lm

    use_cross_test_after = True
    if use_cross_test_after:
        """COMPUTING W in lm space WITH cross-spectra"""
        ell_em = hp.Alm.getlm(
            config.lmax,
            np.arange(data_alms_lmin.shape[-1]),
            # config.parametric_sep_pars.harmonic_lmax, np.arange(data_alms_lmin.shape[-1])
        )[0]
        ell_em = np.stack((ell_em, ell_em), axis=-1).reshape(-1)  # Because we use real alms

        # invNlm_cross = np.array([invN_with_cross[...,ell_] for ell_ in ell_em])
        logger.warning(
            "testing with full invN (no lmin) when reconstructing s_alm to help with decoupling and MCM"
        )
        invNlm_cross = np.array([invN_with_cross_full[..., ell_] for ell_ in ell_em])

        AtNA_cross_ = np.einsum("cf,lfeb,fk->lebck", A_maxL.T, invNlm_cross, A_maxL)
        # AtNA_cross_ = np.einsum("cf,lsfb,fk->lsck", A_maxL.T, invNlm_cross, A_maxL)

        check_invAtNA_cross_swapaxes_then_reshape = AtNA_cross_.swapaxes(-2, -3).reshape(
            [
                AtNA_cross_.shape[0],
                AtNA_cross_.shape[-3] * AtNA_cross_.shape[-1],
                AtNA_cross_.shape[-3] * AtNA_cross_.shape[-1],
            ]
        )  # we want to invert both QU and components indices
        inv_check_invAtNA_cross_swapaxes_then_reshape = np.zeros_like(
            check_invAtNA_cross_swapaxes_then_reshape
        )
        inv_check_invAtNA_cross_swapaxes_then_reshape[
            np.where(check_invAtNA_cross_swapaxes_then_reshape != np.zeros((6, 6)))[0]
        ] = np.linalg.inv(
            check_invAtNA_cross_swapaxes_then_reshape[
                np.where(check_invAtNA_cross_swapaxes_then_reshape != np.zeros((6, 6)))[0]
            ]
        )
        inv_check_invAtNA_cross_swapaxes_then_reshape = (
            inv_check_invAtNA_cross_swapaxes_then_reshape.reshape(
                [AtNA_cross_.shape[i] for i in [0, 1, 3, 2, 4]]
            ).swapaxes(-2, -3)
        )
        check_invAtNA_cross = inv_check_invAtNA_cross_swapaxes_then_reshape.copy()

        W_maxL_lm_real_cross = np.einsum(
            "lebck,kf,lfbt->letcf", check_invAtNA_cross, A_maxL.T, invNlm_cross
        )

        W_maxL_lm_cross = _r_to_c_alms(W_maxL_lm_real_cross.copy().T)

        res.W_maxL_lm = W_maxL_lm_cross
        res.W_maxL_lm_real = W_maxL_lm_real_cross

        """COMPUTING W in ell space WITH cross-spectra"""
        AtNA_cross_ell = np.einsum("cf,febl,fk->lebck", A_maxL.T, invN_with_cross_full, A_maxL)
        inv_AtNA_cross_ell = np.zeros_like(AtNA_cross_ell)
        inv_AtNA_cross_ell[2:] = np.linalg.inv(AtNA_cross_ell[2:])

        W_maxL_ell_cross = np.einsum(
            "lebck,kf,fbdl->ledcf", inv_AtNA_cross_ell, A_maxL.T, invN_with_cross_full
        )
        res.W_maxL_ell_cross = W_maxL_ell_cross

        arr = AtNA_cross_ell.copy()
        AtNA_cross_ell_EBcompcomp_index = arr.transpose(0, 1, 3, 2, 4).reshape(arr.shape[0], 6, 6)
        inv_AtNA_cross_ell_EBcompcomp_index = np.zeros_like(AtNA_cross_ell_EBcompcomp_index)
        inv_AtNA_cross_ell_EBcompcomp_index[2:] = np.linalg.inv(
            AtNA_cross_ell_EBcompcomp_index[2:]
        )  # avoiding ell=0 and ell=1 which are just 0
        inv_AtNA_cross_ell_EBcompcomp_index_copy = inv_AtNA_cross_ell_EBcompcomp_index.copy()
        inv_AtNA_cross_ell_EBcompcomp_index_back_index = (
            inv_AtNA_cross_ell_EBcompcomp_index_copy.reshape(
                inv_AtNA_cross_ell_EBcompcomp_index_copy.shape[0], 2, 3, 2, 3
            ).transpose(0, 1, 3, 2, 4)
        )
        # import IPython; IPython.embed()
        invN_with_cross_full_flatEB = np.zeros(
            (invN_with_cross_full.shape[0], 4, invN_with_cross_full.shape[-1])
        )
        invN_with_cross_full_flatEB[:, 0] = invN_with_cross_full[:, 0, 0]
        invN_with_cross_full_flatEB[:, 3] = invN_with_cross_full[:, 1, 1]
        invN_with_cross_full_flatEB[:, 1] = invN_with_cross_full[:, 0, 1]
        invN_with_cross_full_flatEB[:, 2] = invN_with_cross_full[:, 1, 0]

        inv_AtNA_cross_ell_EBcompcomp_index_back_index_flatEB = np.zeros(
            (
                inv_AtNA_cross_ell_EBcompcomp_index_back_index.shape[0],
                4,
                inv_AtNA_cross_ell_EBcompcomp_index_back_index.shape[-2],
                inv_AtNA_cross_ell_EBcompcomp_index_back_index.shape[-1],
            )
        )
        inv_AtNA_cross_ell_EBcompcomp_index_back_index_flatEB[:, 0] = (
            inv_AtNA_cross_ell_EBcompcomp_index_back_index[:, 0, 0]
        )
        inv_AtNA_cross_ell_EBcompcomp_index_back_index_flatEB[:, 3] = (
            inv_AtNA_cross_ell_EBcompcomp_index_back_index[:, 1, 1]
        )
        inv_AtNA_cross_ell_EBcompcomp_index_back_index_flatEB[:, 1] = (
            inv_AtNA_cross_ell_EBcompcomp_index_back_index[:, 0, 1]
        )
        inv_AtNA_cross_ell_EBcompcomp_index_back_index_flatEB[:, 2] = (
            inv_AtNA_cross_ell_EBcompcomp_index_back_index[:, 1, 0]
        )
        # W_maxL_ell_cross_EBcompcomp_index = np.einsum('lebck,kf,fbdl->ledcf', inv_AtNA_cross_ell_EBcompcomp_index, A_maxL.T, invN_with_cross_full)
        W_maxL_ell_cross_EBcompcomp_index_and_back = np.einsum(
            "lebck,kf,fbdl->ledcf",
            inv_AtNA_cross_ell_EBcompcomp_index_back_index,
            A_maxL.T,
            invN_with_cross_full,
        )
        W_maxL_ell_cross_EBcompcomp_index_and_back_flatEB = np.einsum(
            "leck,kf,fbl->lebcf",
            inv_AtNA_cross_ell_EBcompcomp_index_back_index_flatEB,
            A_maxL.T,
            invN_with_cross_full_flatEB,
        )
        res.W_maxL_ell_cross_EBcompcomp_index_and_back = W_maxL_ell_cross_EBcompcomp_index_and_back
        res.W_maxL_ell_cross_EBcompcomp_index_and_back_flatEB = (
            W_maxL_ell_cross_EBcompcomp_index_and_back_flatEB
        )

    compute_alm_from_W_crossQU = True
    if compute_alm_from_W_crossQU and use_cross_test_after:
        logger.warning(
            "testing with full alms (no lmin) when reconstructing s_alm to help with decoupling and MCM"
        )
        alm_postcompsep_real_cross = np.einsum(
            # "lebcf, lbf -> lec", W_maxL_lm_real_cross, _format_alms(data_alms_lmin_save.copy())
            "lebcf, lbf -> lec",
            W_maxL_lm_real_cross,
            _format_alms(data_alms_full.copy()),
        )
        alm_postcompsep_cross = _r_to_c_alms(alm_postcompsep_real_cross.T)

        res.s_alm = alm_postcompsep_cross

    if config.parametric_sep_pars.alm2map:
        logger.info(
            "Harmonic Compsep: Computing component map from output alms, this might induce some edge effect..."
        )
        # TODO: WARNING TEST before use of hu. this was looping over res.s_alm[i]
        res.s = hu.alm2map(
            res.s_alm,
            spin=2,
            nside=config.nside,
            lmax=config.lmax,
            # lmax=config.parametric_sep_pars.harmonic_lmax,
        )
    else:
        logger.info("Harmonic Compsep: Computing component maps using W matrix and input maps")
        logger.warning(
            "Beam and Transfer functions handling? "
        )  # TODO: Beam and Transfer functions handling?
        with Timer("load-maps"):
            preproc_maps_fname = manager.get_path_to_preprocessed_maps(id_sim)
            logger.debug(f"Loading input maps from {preproc_maps_fname}")
            freq_maps_preprocessed = np.load(preproc_maps_fname)
        freq_maps_preprocessed_QU_masked = mask.apply_binary_mask(
            freq_maps_preprocessed[:, 1:], binary_mask, unseen=False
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
        if config.parametric_sep_pars.DEBUG_use_TRUE_pixel_noisecov:
            assert config.noise_sim_pars.DEBUG_save_TRUEnoise_simulations, (
                "Cannot use TRUE pixel noisecov if not saved in the first place!"
            )
            logger.debug(
                "Using TRUE pixel noise covariance for this simulation, since DEBUG_use_TRUE_pixel_noisecov is set to True in the config file."
            )
            noisecov_fname = manager.path_to_TRUE_pixel_noisecov(id_sim)
        else:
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

    binary_mask = hp.read_map(manager.path_to_binary_mask)

    with Timer("load-maps"):
        preproc_maps_fname = manager.get_path_to_preprocessed_maps(id_sim)
        logger.debug(f"Loading input maps from {preproc_maps_fname}")
        freq_maps_preprocessed = np.load(preproc_maps_fname)

    freq_maps_preprocessed_QU_masked = mask.apply_binary_mask(
        freq_maps_preprocessed[:, 1:], binary_mask, unseen=True
    )  # FGBuster's weighted component separation used hp.UNSEEN to ignore masked pixels
    noisecov_QU_masked = mask.apply_binary_mask(noisecov[:, 1:], binary_mask, unseen=True)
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

    binary_mask = hp.read_map(manager.path_to_binary_mask)  # .astype(bool)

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
            npix = binary_mask.size
            indices_mask = np.arange(npix)[hp.reorder(binary_mask, r2n=True) != 0]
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
            matrix_central = None
            matrix_precond = None
            common_filtered_eigenvector = None
        # elif np.any(np.array(path_eigen_decomp_fname) == Path()):
        #     msg_any_obs = "Not all eigen decomposition files are provided. Provide either all or none, partial set of eigen decomposition for each frequency is not supported. A temporary solution is to provide a identity observation matrix for channels without filtering"
        #     raise ValueError(msg_any_obs)
        else:
            logger.debug(f"Loading observation matrix from {obsmat_operator_fname}")

            noisecov_QU_masked = mask.apply_binary_mask(noisecov[:, 1:], binary_mask, unseen=False)
            inverse_noisecov_QU_masked = np.zeros_like(noisecov_QU_masked)
            inverse_noisecov_QU_masked[noisecov_QU_masked != 0] = (
                1.0 / noisecov_QU_masked[noisecov_QU_masked != 0]
            )
            inverse_noisecov_QU_masked_nested = np.zeros_like(inverse_noisecov_QU_masked)

            n_freq = np.array(config.frequencies).size

            for i in range(n_freq):
                inverse_noisecov_QU_masked_nested[i,...] = hp.reorder(inverse_noisecov_QU_masked[i], r2n=True)

            mask_nested = hp.reorder(binary_mask, r2n=True)


            n_pix_masked = binary_mask[binary_mask!=0].size
    

            matrix_central = mb.io.load_matrix_precond(
                path_eigen_decomp_fname, 
                power_diagonal=1,
                diagonal_array_fill=inverse_noisecov_QU_masked_nested[...,mask_nested!=0],
                n_pix_diagonal=n_pix_masked
            )

            matrix_precond = mb.io.load_matrix_precond(
                path_eigen_decomp_fname, 
                power_diagonal=-1,
                diagonal_array_fill=inverse_noisecov_QU_masked_nested[...,mask_nested!=0],
                n_pix_diagonal=n_pix_masked
            )

            
            megabuster_options = config.parametric_sep_pars.get_megabuster_options_as_dict()
            if megabuster_options['use_preconditioner_common_basis']:
                indices_freq_not_filtered = manager.get_indices_frequencies_not_filtered()
                if indices_freq_not_filtered is not None:
                    common_basis_reference_freq = [f for f in range(n_freq) if f not in indices_freq_not_filtered][0]
                else:
                    common_basis_reference_freq = 0
                logger.info(f"Using frequency {common_basis_reference_freq} as reference for common basis eigenvectors.")
                add_ = ''
                if not str(path_eigen_decomp_fname[common_basis_reference_freq]).endswith('.npz'):
                    add_ = '.npz'

                common_filtered_eigenvector = np.load(str(path_eigen_decomp_fname[common_basis_reference_freq]) + add_)['eigvecs']
            else:
                common_filtered_eigenvector = None

    return noisecov, obsmat_operator_rhs, matrix_central, matrix_precond, common_filtered_eigenvector


def megabuster_comp_sep(
    manager: DataManager,
    config: Config,
    noisecov,
    obsmat_operator_rhs,
    matrix_central,
    matrix_precond,
    common_filtered_eigenvector,
    id_sim: int | None = None,
):
    with Timer("load-maps"):
        preproc_maps_fname = manager.get_path_to_preprocessed_maps(id_sim)
        logger.debug(f"Loading input maps from {preproc_maps_fname}")
        freq_maps_preprocessed = np.load(preproc_maps_fname)

    binary_mask = hp.read_map(manager.path_to_binary_mask)  # .astype(bool)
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

    timer = Timer()
    timer.start("do-compsep")

    if config.parametric_sep_pars.passband_int:
        logger.info("Using passband-integration for the component separation step.")
        msg_passband = "Megabuster does not support passband integration yet. \nPlease use FGBuster for this feature."
        raise NotImplementedError(msg_passband)
    if config.parametric_sep_pars.include_synchrotron:
        components = ["cmb", "dust", "synchrotron"]  # TODO move default to config
        first_guess = {"beta_dust": np.array(1.5401), "beta_pl": np.array(-3.01)}
        logger.warning(f"Using first guess {first_guess} for spectral parameters. This is a temporary solution until we implement a better first guess estimation.")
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

    indices_freq_not_filtered = manager.get_indices_frequencies_not_filtered()

    solver_name = megabuster_options["solver_name"]
    assert solver_name in SOLVER_NAMES.__args__, (
        f"Solver name must be one of {SOLVER_NAMES.__args__}."
    )

    # FGBuster's weighted component separation used hp.UNSEEN to ignore masked pixels
    # If put to 0, I don't think they weigh on the outcome but it slows the process down and can result in warnings/errors

    freq_maps_preprocessed_QU_masked = mask.apply_binary_mask(
        freq_maps_preprocessed[:, 1:], binary_mask, unseen=False
    )
    noisecov_QU_masked = mask.apply_binary_mask(noisecov[:, 1:], binary_mask, unseen=False)
    inverse_noisecov_QU_masked = np.zeros_like(noisecov_QU_masked)
    inverse_noisecov_QU_masked[noisecov_QU_masked != 0] = (
        1.0 / noisecov_QU_masked[noisecov_QU_masked != 0]
    )

    max_iter = options["maxiter"]  # if method != "TNC" else options["maxfun"]

    if method == "TNC":
        logger.warning(
            "Changing method=TNC to method='scipy_tnc' for compatibility with megabuster and furax_cs."
        )
        method = "scipy_tnc"
        # dict_parameters_minimization = {"max_fun": max_iter, "tol": tol, 'solver_name': method}
    # else:
    dict_parameters_minimization = {
        "max_iter": max_iter,
        "tol": tol,
        "solver_name": solver_name,
        "options": megabuster_options.get("minimizer_options", dict()),
    }
    # import IPython; IPython.embed()
    res = mb.compsep.perform_compsep(
        first_guess_params=first_guess,  # {"beta_dust": np.array(1.54), "beta_pl": np.array(-3.0)},
        fixed_params={"temp_dust": 20.0},
        sky_map=freq_maps_preprocessed_QU_masked,
        frequencies=np.array(config.frequencies),
        invN_matrix=inverse_noisecov_QU_masked,
        do_minimization=True,
        binary_mask=binary_mask,
        obs_mat_operator=None,
        obsmat_operator_rhs=obsmat_operator_rhs,
        use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
        use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
        use_preconditioner_qr=megabuster_options["use_preconditioner_qr"],
        use_preconditioner_common_basis=megabuster_options["use_preconditioner_common_basis"],            
        matrix_central=matrix_central,
        matrix_precond=matrix_precond,
        common_filtered_eigenvector=common_filtered_eigenvector,
        dictionary_parameters_minimization=dict_parameters_minimization,
        dictionary_parameters_CG={
            "max_steps_CG": megabuster_options["max_steps_CG"],
            "tol_CG": megabuster_options["tol_CG"],
        },
        ordering_parameter=ordering_pars,
        ordering_component=components,
        dust_nu0=150.0,
        synchrotron_nu0=150.0,
        indices_freq_not_filtered=indices_freq_not_filtered,
    )
    if config.map2cl_pars.DEBUG_cut_scales and not apply_before_paramestimation:
        # I'm keeping this in for now until we have full confirmation that the Obs(noise_1/f) is correct
        logger.warning("TEST: Applying smooth cut at large scales to component maps")
        logger.warning("TEST: DOING IT AFTER PARAM ESTIMATION")
        logger.warning("TO BE DEPRECATED")
        logger.warning("TO BE DEPRECATED")
        logger.warning("TO BE DEPRECATED")

        cut_array = get_smooth_scale_cut(30, 1, lmax=3 * config.nside)
        freq_maps_cut = cut_map_scales(freq_maps_preprocessed, cut_array, config.nside)
        freq_maps_preprocessed_QU_masked_cut = mask.apply_binary_mask(
            freq_maps_cut[:, 1:], binary_mask, unseen=False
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
            frequencies=np.array(config.frequencies),
            invN_matrix=inverse_noisecov_QU_masked,
            do_minimization=False,
            binary_mask=binary_mask,
            obs_mat_operator=None,
            obsmat_operator_rhs=obsmat_operator_rhs,
            use_preconditioner_diag=megabuster_options["use_preconditioner_diag"],
            use_preconditioner_pinv=megabuster_options["use_preconditioner_pinv"],
            use_preconditioner_qr=megabuster_options["use_preconditioner_qr"],
            use_preconditioner_common_basis=megabuster_options["use_preconditioner_common_basis"],        
            matrix_central=matrix_central,
            matrix_precond=matrix_precond,
            common_filtered_eigenvector=common_filtered_eigenvector,
            dictionary_parameters_minimization=dict_parameters_minimization,
            dictionary_parameters_CG={
                "max_steps_CG": megabuster_options["max_steps_CG"],
                "tol_CG": megabuster_options["tol_CG"],
            },
            ordering_parameter=ordering_pars,
            ordering_component=components,
            dust_nu0=150.0,
            synchrotron_nu0=150.0,
            indices_freq_not_filtered=indices_freq_not_filtered,
        )
        res.s = res_cut.s

    logger.info(f"Success: {res.success} -> {res.message}")
    logger.info(f"Spectral parameters {res.params} -> {res.x}")
    timer.stop("do-compsep")

    return res


def save_compsep_results(manager: DataManager, config: Config, res, id_sim: int | None = None):
    fname_results = manager.get_path_to_compsep_results(id_sim)
    if config.parametric_sep_pars.use_harmonic_compsep:
        fname_compalms = manager.get_path_to_components_alms(id_sim)
    fname_compmaps = manager.get_path_to_components_maps(id_sim)

    res_dict = {}
    for attr in dir(res):
        if (not attr.startswith("__") and attr != "s") and not isfunction(
            getattr(res, attr)
        ):  # remove component maps to avoid saving twice.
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


def compsep_and_save(
    config: Config,
    manager: DataManager,
    noisecov,
    obsmat_operator_rhs,
    matrix_central,
    matrix_precond,
    common_filtered_eigenvector,
    id_sim: int | None = None,
):
    with Timer("weighted-compsep"):
        if config.parametric_sep_pars.use_harmonic_compsep:
            res = harmonic_comp_sep_interface(manager, config, id_sim=id_sim)
        elif config.parametric_sep_pars.use_megabuster:
            PSMemoryUsage("PSMemory usage BEFORE megabuster_comp_sep()")
            MemoryUsage("Memory usage BEFORE megabuster_comp_sep()")
            res = megabuster_comp_sep(
                manager,
                config,
                noisecov,
                obsmat_operator_rhs,
                matrix_central,
                matrix_precond,
                common_filtered_eigenvector,
                id_sim=id_sim,
            )
            MemoryUsage("Memory usage AFTER megabuster_comp_sep()/n/n")
            PSMemoryUsage("PSMemory usage AFTER megabuster_comp_sep()/n/n")
        else:
            MemoryUsage("Memory usage BEFORE weighted_comp_sep()")
            PSMemoryUsage("PSMemory usage BEFORE weighted_comp_sep()")
            res = weighted_comp_sep(manager, config, id_sim=id_sim)
            MemoryUsage("Memory usage AFTER weighted_comp_sep()/n/n")
            PSMemoryUsage("PSMemory usage AFTER weighted_comp_sep()/n/n")
    save_compsep_results(manager, config, res, id_sim=id_sim)
    del res
    PSMemoryUsage("PSMemory usage AFTER deleting res!!!!!!!!!!!!!")

    return id_sim


def main():
    parser = argparse.ArgumentParser(description="Component separation")
    parser.add_argument("--config", type=Path, required=True, help="config file")
    parser.add_argument("--sim", type=int, default=None, help="process only this simulation index")

    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    manager = DataManager(config)

    world, rank, size = get_world()
    if rank == 0:
        manager.dump_config()
        manager.create_output_dirs(config.map_sim_pars.n_sim, config.noise_sim_pars.n_sim)

    if config.parametric_sep_pars.use_megabuster:
        PSMemoryUsage("PSMemory usage BEFORE load_megabuster_operators()")
        noisecov, obsmat_operator_rhs, matrix_central, matrix_precond, common_filtered_eigenvector = load_megabuster_operators(
            manager,
            config
        )
        PSMemoryUsage("PSMemory usage AFTER load_megabuster_operators()")

    else:
        noisecov = None
        obsmat_operator_rhs = None
        matrix_central = None
        matrix_precond = None
        common_filtered_eigenvector = None

    if args.sim is not None:
        compsep_and_save(
            config,
            manager,
            noisecov,
            obsmat_operator_rhs,
            matrix_central,
            matrix_precond,
            common_filtered_eigenvector,
            id_sim=args.sim,
        )
        return

    n_sim_sky = config.map_sim_pars.n_sim
    if n_sim_sky == 0:  # No sky simulations: run preprocessing on the real data
        compsep_and_save(
            config,
            manager,
            noisecov,
            obsmat_operator_rhs,
            matrix_central,
            matrix_precond,
            common_filtered_eigenvector,
            id_sim=None,
        )
    elif size < 2:
        for i in range(n_sim_sky):
            logger.info(f"Starting component separation on map {i + 1} / {n_sim_sky}")
            result = compsep_and_save(
                config,
                manager,
                noisecov,
                obsmat_operator_rhs,
                matrix_central,
                matrix_precond,
                common_filtered_eigenvector,
                id_sim=i,
            )
            logger.info(f"Finished component separation on map {result + 1} / {n_sim_sky}")
    else:
        from mpi4py.futures import MPICommExecutor

        with MPICommExecutor() as executor:
            if executor is not None:
                logger.info(f"Distributing work to {executor.num_workers} workers")
                func = partial(
                    compsep_and_save,
                    config,
                    manager,
                    noisecov,
                    obsmat_operator_rhs,
                    matrix_central,
                    matrix_precond,
                    common_filtered_eigenvector,
                )
                for result in executor.map(func, range(n_sim_sky), unordered=True):
                    logger.info(f"Finished component separation on map {result + 1} / {n_sim_sky}")


if __name__ == "__main__":
    main()
