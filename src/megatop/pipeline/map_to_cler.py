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
    compute_auto_cross_cl_from_maps_dict,
    get_common_beam_wpix,
    get_common_wpix,
    initialize_nmt_workspace,
    limit_namaster_output,
)


# ---------------------------------------------------------------------------
# Masque des spectres : MÊMES réglages dans map_to_cler.py, noise_spectra_estimater.py
# et noise_spectra_plotter.py (à modifier ensemble).
#   tight_mask = False -> masque d'analyse joint (apodisé, pondéré par les hits)
#   tight_mask = True  -> masque binaire (union des expériences) érodé de tight_erosion_deg,
#                         puis apodisé vers l'intérieur sur tight_apod_deg (apod_type de la config).
# ---------------------------------------------------------------------------
tight_mask = True
tight_erosion_deg = 0.0   # largeur (deg) retirée à partir du bord du masque binaire
tight_apod_deg = 5.0      # rayon d'apodisation (deg) du masque érodé, vers l'intérieur


def get_analysis_mask(manager, config):
    if not tight_mask:
        return hp.read_map(manager.path_to_joint_analysis_mask)
    import pymaster as nmt
    from scipy.spatial import cKDTree
    nside = config.nside
    binary = np.zeros(hp.nside2npix(nside), dtype=bool)
    for exp in set(m.exp_tag for m in config.map_sets):
        binary |= hp.read_map(manager.path_to_binary_mask(exp)).astype(bool)
    # pixels du bord : dans le masque, avec au moins un voisin dehors
    neigh = hp.get_all_neighbours(nside, np.arange(binary.size))
    outside_neigh = np.any(np.where(neigh >= 0, ~binary[neigh], False), axis=0)
    edge = np.where(binary & outside_neigh)[0]
    # érosion : distance de chaque pixel au pixel de bord le plus proche
    inside = np.where(binary)[0]
    chord, _ = cKDTree(np.array(hp.pix2vec(nside, edge)).T).query(np.array(hp.pix2vec(nside, inside)).T)
    dist = 2 * np.arcsin(np.clip(chord / 2, 0.0, 1.0))
    tight = np.zeros_like(binary)
    tight[inside[dist >= np.radians(tight_erosion_deg)]] = True
    if not tight.any():
        raise RuntimeError(f"tight_mask : plus aucun pixel après érosion de {tight_erosion_deg} deg "
                           f"(distance max au bord = {np.degrees(dist.max()):.1f} deg)")
    apod = nmt.mask_apodization(tight.astype(np.float64), tight_apod_deg,
                                apotype=config.masks_pars.apod_type)
    logger.info(f"tight_mask : f_sky binaire {binary.mean():.4f} -> érodé {tight.mean():.4f} "
                f"-> apodisé {apod.mean():.4f} (érosion {tight_erosion_deg} deg, apod {tight_apod_deg} deg)")
    return apod

def spectra_estimation(manager: DataManager, config: Config, id_sim: int):
    with Timer("load-component-maps"):
        comp_maps = np.load(manager.get_path_to_components_maps(id_sim))

    nmt_bins = load_nmt_binning(manager)

    # Loading analysis mask
    experiments = set(m.exp_tag for m in config.map_sets)
    binary_mask_per_exp = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    analysis_mask_prox = np.zeros(hp.nside2npix(config.nside))
    binary_mask = np.zeros(hp.nside2npix(config.nside), dtype=bool)
    for exp in experiments:
        analysis_mask_prox = np.maximum(analysis_mask_prox, hp.read_map(manager.path_to_analysis_mask(exp)))
        binary_mask |= binary_mask_per_exp[exp].astype(bool)

    apod_radius = config.masks_pars.apod_radius
    apod_type = config.masks_pars.apod_type
    #analysis_mask = mask.get_analysis_mask(
    #            #weight_map_cmb, binary_mask, apod_radius_deg=apod_radius, apod_type=apod_type
    #            analysis_mask_prox, binary_mask, apod_radius_deg=apod_radius, apod_type=apod_type
    #        )
    
    analysis_mask = get_analysis_mask(manager, config)

    # Generating effective beam
    # TODO: If input maps are used instead of preprocessed ones, the effective beam after compsep must be computed.

    #print('Use real beams ?', config.pre_proc_pars.use_real_beam)

    #use_beam = config.parametric_sep_pars.megabuster_options.use_beam_operator
    # Avec beam operator (use_real_beams) : la sortie compsep n'a pas le beam commun -> fenêtre de pixel seule.
    # Sans beam operator : les cartes préprocessées sont au beam commun -> NaMaster déconvolue beam commun x pixwin.
    use_beam = config.pre_proc_pars.use_real_beams

    if use_beam:
    #if config.pre_proc_pars.use_real_beams:
        effective_beam_CMB = get_common_wpix(config.nside, config.lmax)
        #effective_beam_CMB = None
        #effective_beam_CMB = np.ones(config.lmax + 1)  # beam effectif = 1
        #effective_beam_CMB = get_common_beam_wpix(
        #    config.pre_proc_pars.common_beam_correction, config.nside, config.lmax
        #)
    else:
        effective_beam_CMB = get_common_beam_wpix(
            config.pre_proc_pars.common_beam_correction, config.nside, config.lmax
        )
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

    if (
        config.pre_proc_pars.correct_for_TF and config.parametric_sep_pars.use_harmonic_compsep
    ) and not config.parametric_sep_pars.alm2map:
        logger.info("Computing effective Transfer Function after component separation")
        transfer_freq = []
        for tf_path in manager.get_TF_filenames():
            transfer = np.load(tf_path, allow_pickle=True)["full_tf"]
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

        # effective_transfer_function, inverse_effective_transfer_function = (
        #     get_effective_transfer_function(transfer_freq, W_maxL, binary_mask))
    else:
        # inverse_effective_transfer_function = None
        inverse_normalized_Cl_effective_TF = None

    with Timer("estimate-spectra"):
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

        # --- CMB x CMB : déconvolution du beam cible effectif (spaghetti) de la compsep ---
        # Le CMB sortie compsep est lissé par B_cmb(l) (target_beam_effective.npy, écrit par compsep.py).
        # Workspace dédié dont le beam vaut B_cmb(l) x fenêtre de pixel : NaMaster déconvolue exactement, l par l.
        # Les autres spectres (Dust, Synch, croisés) restent déconvolués de la seule fenêtre de pixel.
        tb_path = manager.path_to_spectra_plots / "target_beam_effective.npy"
        if use_beam and tb_path.exists():
            b_cmb = np.load(tb_path)[0][: config.lmax + 1]
            beam_cmb = b_cmb * get_common_wpix(config.nside, config.lmax)
            logger.info(f"CMBxCMB déconvolué du beam cible effectif lu dans {tb_path}")
            workspace_cmb = initialize_nmt_workspace(
                nmt_bins=nmt_bins,
                analysis_mask=analysis_mask,
                beam=beam_cmb,
                purify_e=config.map2cl_pars.purify_e,
                purify_b=config.map2cl_pars.purify_b,
                n_iter=config.map2cl_pars.n_iter_namaster,
                lmax=config.lmax,
            )
            cls_cmb = compute_auto_cross_cl_from_maps_dict(
                maps_dict={"CMB": comp_maps[0]},
                analysis_mask=analysis_mask,
                workspace=workspace_cmb,
                beam=beam_cmb,
                n_iter=config.map2cl_pars.n_iter_namaster,
                lmax=config.lmax,
                purify_b=config.map2cl_pars.purify_b,
                purify_e=config.map2cl_pars.purify_e,
            )
            all_Cls["CMBxCMB"] = cls_cmb["CMBxCMB"]
        elif use_beam:
            logger.warning(f"{tb_path} absent : CMBxCMB non déconvolué du beam cible")

    # Limiting the output to the desired l range
    bin_index_lminlmax = np.load(manager.path_to_binning, allow_pickle=True)["bin_index_lminlmax"]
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