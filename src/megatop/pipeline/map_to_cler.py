import argparse
from functools import partial
from pathlib import Path

import healpy as hp
import numpy as np

from megatop import Config, DataManager
from megatop.utils import Timer, logger, mask
from megatop.utils.binning import load_nmt_binning
from megatop.utils.mpi import get_world
from megatop.utils.spectra import (
    compute_auto_cross_cl_from_alms_list_MCMverstion,
    compute_auto_cross_cl_from_maps_dict,
    get_common_beam_wpix,
    initialize_nmt_workspace,
    limit_namaster_output,
)


def get_inv_binned_MCM(workspace_nmt, nmt_bins):
    nl = nmt_bins.lmax + 1
    nspec = 4  # if T is included then 7 TT,EE,BB,TE,TB,EB,BE (why not ET,BT? )
    mcm = np.transpose(
        workspace_nmt.get_coupling_matrix().reshape([nl, nspec, nl, nspec]), axes=[1, 0, 3, 2]
    )
    # Bin the MCM on one side
    nl = mcm.shape[-1]
    binner = np.array([nmt_bins.bin_cell(np.array([cl]))[0] for cl in np.eye(nl)]).T

    # Resulting MCM will be (size, n_bins, size, nl)
    left_binned_mcm = np.einsum("ij,kjlm->kilm", binner, mcm)
    size, n_bins, _, nl = left_binned_mcm.shape
    # We then bin the TFxMCM on the right
    # side to get the binned MCM
    ells_per_bin = [nmt_bins.get_ell_list(i) for i in range(n_bins)]
    cl2dl_per_bin = [np.ones_like(ells_per_bin[i]) for i in range(n_bins)]

    btmcm = np.transpose(
        np.array(
            [
                np.sum(
                    left_binned_mcm[:, :, :, ells_per_bin[i]]
                    / cl2dl_per_bin[i][None, None, None, :],
                    axis=-1,
                )
                for i in range(n_bins)
            ]
        ),
        axes=[1, 2, 3, 0],
    )

    inv_btmcm = np.linalg.inv(btmcm.reshape([size * n_bins, size * n_bins]))

    inv_coupling = inv_btmcm.reshape([size, n_bins, size, n_bins])

    return inv_coupling


def spectra_estimation(manager: DataManager, config: Config, id_sim: int):
    with Timer("load-component-maps"):
        try:
            comp_path = manager.get_path_to_components_maps(id_sim)
            logger.info(f"comp_path = {comp_path}")
            comp_maps = np.load(comp_path)
        except FileNotFoundError:
            logger.error(f"Component map not found at {comp_path}")
            return None

    nmt_bins = load_nmt_binning(manager)

    # Loading analysis mask
    analysis_mask = hp.read_map(manager.path_to_analysis_mask)
    binary_mask = hp.read_map(manager.path_to_binary_mask).astype(bool)

    # Generating effective beam
    # TODO: If input maps are used instead of preprocessed ones, the effective beam after compsep must be computed.
    effective_beam_CMB = get_common_beam_wpix(
        config.pre_proc_pars.common_beam_correction, config.nside, config.lmax
    )
    # effective_beam_CMB = np.ones_like(effective_beam_CMB)  # No beam for now
    # effective_beam_CMB = np.ones_like(effective_beam_CMB)  # No beam for now
    # TODO: deconvolve the beam by hand, namaster implementation is not well tested / supported, although no clear sign of issues for now...

    # Initializing workspace
    with Timer("init-namaster-workspace"):
        workspace_nmt = initialize_nmt_workspace(
            nmt_bins=nmt_bins,
            analysis_mask=analysis_mask,
            beam=effective_beam_CMB,
            purify_e=config.map2cl_pars.purify_e,
            purify_b=config.map2cl_pars.purify_b,
            n_iter=config.map2cl_pars.n_iter_namaster,
            lmax=config.lmax,
        )
    # import IPython; IPython.embed()
    if (
        (config.pre_proc_pars.correct_for_TF and config.parametric_sep_pars.use_harmonic_compsep)
        and not config.parametric_sep_pars.alm2map
    ) or config.cl2r_pars.DEBUG_forward_model_TF:
        logger.info("Computing effective Transfer Function after component separation")
        transfer_freq = []
        for tf_path in manager.get_TF_filenames():
            transfer = np.load(tf_path, allow_pickle=True)["full_tf"]
            logger.info("USING TRANSPOSE TRASNFER FUNCTIONS")
            transfer = transfer.swapaxes(1, 0)

            transfer_freq.append(transfer)
        transfer_freq = np.array(transfer_freq)
        W_maxL = np.load(manager.get_path_to_compsep_results(id_sim), allow_pickle=True)["W_maxL"]
        Cl_WmaxL = np.zeros(
            (W_maxL.shape[0], W_maxL.shape[0], W_maxL.shape[1], 4, nmt_bins.get_n_bands())
        )
        # for comp in range(W_maxL.shape[0]):
        for freq in range(W_maxL.shape[1]):
            dict_comp_WmaxL_freq = {"CMB": W_maxL[0, freq, :], "Dust": W_maxL[1, freq, :]}
            if config.parametric_sep_pars.include_synchrotron:
                dict_comp_WmaxL_freq["Synch"] = W_maxL[2, freq, :]
            all_Cls_WmaxL_freq = compute_auto_cross_cl_from_maps_dict(
                maps_dict=dict_comp_WmaxL_freq,
                analysis_mask=analysis_mask,
                workspace=workspace_nmt,
                beam=effective_beam_CMB,
                n_iter=config.map2cl_pars.n_iter_namaster,
                lmax=config.lmax,
                purify_b=config.map2cl_pars.purify_b,
                purify_e=config.map2cl_pars.purify_e,
            )
            Cl_WmaxL[0, 0, freq] = all_Cls_WmaxL_freq["CMBxCMB"]
            Cl_WmaxL[0, 1, freq] = all_Cls_WmaxL_freq["CMBxDust"]
            Cl_WmaxL[1, 0, freq] = all_Cls_WmaxL_freq["CMBxDust"]
            Cl_WmaxL[1, 1, freq] = all_Cls_WmaxL_freq["DustxDust"]
            if config.parametric_sep_pars.include_synchrotron:
                Cl_WmaxL[0, 2, freq] = all_Cls_WmaxL_freq["CMBxSynch"]
                Cl_WmaxL[2, 0, freq] = all_Cls_WmaxL_freq["CMBxSynch"]
                Cl_WmaxL[1, 2, freq] = all_Cls_WmaxL_freq["DustxSynch"]
                Cl_WmaxL[2, 1, freq] = all_Cls_WmaxL_freq["DustxSynch"]
                Cl_WmaxL[2, 2, freq] = all_Cls_WmaxL_freq["SynchxSynch"]
        Cl_effective_TF = np.einsum(
            "ckfsl, fspl, lpfkc-> ckspl", Cl_WmaxL, transfer_freq[:, -4:, -4:], Cl_WmaxL.T
        )  # keeping only polarised components
        normalisation_WCl = np.einsum("ckfsl, lpfkc-> ckspl", Cl_WmaxL, Cl_WmaxL.T)
        normalized_Cl_effective_TF = Cl_effective_TF / normalisation_WCl
        inverse_normalized_Cl_effective_TF = np.zeros_like(normalized_Cl_effective_TF)
        for i in range(normalized_Cl_effective_TF.shape[0]):
            for j in range(normalized_Cl_effective_TF.shape[1]):
                for ell in range(normalized_Cl_effective_TF.shape[-1]):
                    # Inverting the transfer function for each ell over the spectra dimension
                    inverse_normalized_Cl_effective_TF[i, j, :, :, ell] = np.linalg.inv(
                        normalized_Cl_effective_TF[i, j, :, :, ell]
                    )

        path = manager.get_path_to_spectra(id_sim)
        path.mkdir(parents=True, exist_ok=True)
        fname_Cl_WmaxL = path / Path("Cl_WmaxL.npy")
        fname_Cl_effective_TF = path / Path("Cl_effective_TF_normalized.npy")
        fname_Cl_effective_TF_inv = path / Path("Cl_effective_TF_inv_normalized.npy")
        np.save(fname_Cl_WmaxL, Cl_WmaxL)
        np.save(fname_Cl_effective_TF, normalized_Cl_effective_TF)
        np.save(fname_Cl_effective_TF_inv, inverse_normalized_Cl_effective_TF)
        if config.cl2r_pars.DEBUG_forward_model_TF:
            inverse_normalized_Cl_effective_TF = None

    else:
        inverse_normalized_Cl_effective_TF = None
    # import IPython; IPython.embed()
    with Timer("estimate-spectra"):
        # TODO: when components will be added in .yml for the comp-sep steps the keys of the dictionary should adapt to that
        use_alm = (
            config.map2cl_pars.use_harmonic_output_alm
            and config.parametric_sep_pars.use_harmonic_compsep
        )

        if use_alm:
            logger.info("Using harmonic output alms for spectra estimation")
            comp_alms = np.load(manager.get_path_to_components_alms(id_sim))
            # comp_alms = np.load(manager.get_path_to_compsep_results(id_sim),allow_pickle=True)["s_alm_old"]
            comp_dict_alms = {"CMB": comp_alms[0], "Dust": comp_alms[1], "Synch": comp_alms[2]}

            inv_MCM = get_inv_binned_MCM(workspace_nmt, nmt_bins)
            all_Cls = compute_auto_cross_cl_from_alms_list_MCMverstion(
                comp_dict_alms,
                nmt_bins,
                inv_MCM,
                config.lmax,
                effective_beam_CMB,
                DEBUG_ignore_MCM=config.map2cl_pars.DEBUG_ignore_MCM,
            )

            # all_Cls = compute_auto_cross_cl_from_alms_list(
            #     comp_dict_alms,
            #     analysis_mask,
            #     effective_beam_CMB[:-1],
            #     workspace_nmt,
            #     purify_e=config.map2cl_pars.purify_e,
            #     purify_b=config.map2cl_pars.purify_b,
            #     n_iter=config.map2cl_pars.n_iter_namaster,
            # )
        else:
            comp_maps = mask.apply_binary_mask(comp_maps, binary_mask)
            if config.parametric_sep_pars.include_synchrotron:
                comp_dict = {"CMB": comp_maps[0], "Dust": comp_maps[1], "Synch": comp_maps[2]}
            else:
                comp_dict = {"CMB": comp_maps[0], "Dust": comp_maps[1]}

            # TODO: when components will be added in .yml for the comp-sep steps the keys of the dictionary should adapt to that
            all_Cls = compute_auto_cross_cl_from_maps_dict(
                maps_dict=comp_dict,
                analysis_mask=analysis_mask,
                workspace=workspace_nmt,
                beam=effective_beam_CMB,
                n_iter=config.map2cl_pars.n_iter_namaster,
                lmax=config.lmax,
                purify_b=config.map2cl_pars.purify_b,
                purify_e=config.map2cl_pars.purify_e,
                inverse_effective_transfer_function=inverse_normalized_Cl_effective_TF,
            )

    # Limiting the output to the desired l range
    # bin_index_lminlmax = np.load(manager.path_to_binning, allow_pickle=True)["bin_index_lminlmax"]
    bin_index_lminlmax = np.arange(len(all_Cls["CMBxCMB"][0]))  # keeping all bins
    return limit_namaster_output(all_Cls, bin_index_lminlmax)


def save_spectra(manager: DataManager, all_Cls: dict, id_sim: int | None = None):
    fname = manager.get_path_to_spectra_cross_components(id_sim)
    logger.info(f"Saving estimated spectra to {fname}")
    np.savez(fname, **all_Cls)


def map2cl_and_save(config: Config, manager: DataManager, id_sim: int | None = None):
    with Timer("spectra-estimation"):
        all_Cls = spectra_estimation(
            manager,
            config,
            id_sim=id_sim,
        )
    if all_Cls is not None:
        save_spectra(manager, all_Cls=all_Cls, id_sim=id_sim)
    return id_sim


def main():
    parser = argparse.ArgumentParser(description="Map to CLs")
    parser.add_argument("--config", type=Path, required=True, help="config file")
    parser.add_argument("--sim", type=int, default=None, help="process only this simulation index")

    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    manager = DataManager(config)

    world, rank, size = get_world()
    if rank == 0:
        manager.dump_config()
        manager.create_output_dirs(config.map_sim_pars.n_sim, config.noise_sim_pars.n_sim)

    if args.sim is not None:
        map2cl_and_save(config, manager, id_sim=args.sim)
        return

    n_sim_sky = config.map_sim_pars.n_sim
    if n_sim_sky == 0:
        map2cl_and_save(config, manager, id_sim=None)
    elif size < 2:
        for i in range(n_sim_sky):
            result = map2cl_and_save(config, manager, id_sim=i)
            logger.info(f"Finished Cl estimation on map {result + 1} / {n_sim_sky}")
    else:
        from mpi4py.futures import MPICommExecutor

        with MPICommExecutor() as executor:
            if executor is not None:
                logger.info(f"Distributing work to {executor.num_workers} workers")
                func = partial(map2cl_and_save, config, manager)
                for result in executor.map(func, range(n_sim_sky), unordered=True):
                    logger.info(f"Finished Cl estimation on map {result + 1} / {n_sim_sky}")


if __name__ == "__main__":
    main()
