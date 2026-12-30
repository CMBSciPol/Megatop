import argparse
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np

from megatop import Config, DataManager
from megatop.pipeline.mocker import get_cmb
from megatop.utils import logger, mask, mock
from megatop.utils.binning import load_nmt_binning
from megatop.utils.mock import get_Cl_CMB_model_from_manager
from megatop.utils.plot import plot_all_Cls, plot_all_Cls_diff, freq_maps_plotter
from megatop.utils.spectra import (
    compute_auto_cross_cl_from_maps_dict,
    get_common_wpix,
    initialize_nmt_workspace,
    limit_namaster_output,
)


# ---------------------------------------------------------------------------
# Filtre des simus : à régler à la main.
# Une simu est exclue des plots si un de ses paramètres de compsep sort des bornes
# ci-dessous (bornes incluses). Les paramètres absents de ce dictionnaire ne sont
# pas testés. Mettre None comme borne pour ne pas la tester.
# Les angles sont dans les unités enregistrées dans compsep_results ("x", en rad).
# ---------------------------------------------------------------------------
FILTER_BOUNDS = {
    "beta_dust": (-5.0, 5.0),
    "beta_pl": (-5.0, 5.0),
}

# ---------------------------------------------------------------------------
# Masque des spectres :
#   tight_mask = False -> masque d'analyse apodisé (et pondéré par les hits) d'origine
#   tight_mask = True  -> masque binaire (union des expériences) érodé de tight_erosion_deg :
#                         1 à plus de tight_erosion_deg du bord, 0 ailleurs.
#                         tight_erosion_deg = 0 -> masque binaire entier.
#                         Puis apodisation NaMaster (tight_apod_deg, apod_type de la config) VERS L'INTÉRIEUR
#                         du masque érodé : nécessaire pour purify_b (dérivées du masque nulles au bord).
# Le masque joint est pondéré par les hits (max < 1, pas de plateau), d'où le passage par le binaire.
# ---------------------------------------------------------------------------
tight_mask = True
tight_erosion_deg = 0.0   # largeur (deg) retirée à partir du bord du masque binaire, si tight_mask = True
tight_apod_deg = 5.0     # rayon d'apodisation (deg) du masque érodé, vers l'intérieur, si tight_mask = True


def get_analysis_mask(manager, config):
    if not tight_mask:
        return hp.read_map(manager.path_to_joint_analysis_mask)
    nside = config.nside
    binary = np.zeros(hp.nside2npix(nside), dtype=bool)
    for exp in set(m.exp_tag for m in config.map_sets):
        binary |= hp.read_map(manager.path_to_binary_mask(exp)).astype(bool)
    # pixels du bord : dans le masque, avec au moins un voisin dehors
    neigh = hp.get_all_neighbours(nside, np.arange(binary.size))
    outside_neigh = np.any(np.where(neigh >= 0, ~binary[neigh], False), axis=0)
    edge = np.where(binary & outside_neigh)[0]
    # érosion : on retire tout pixel à moins de tight_erosion_deg d'un pixel du bord
    # (distance au pixel de bord le plus proche, par arbre k-d sur les vecteurs unitaires)
    from scipy.spatial import cKDTree
    radius_deg = tight_erosion_deg
    radius = np.radians(radius_deg)
    inside = np.where(binary)[0]
    tree = cKDTree(np.array(hp.pix2vec(nside, edge)).T)
    chord, _ = tree.query(np.array(hp.pix2vec(nside, inside)).T)
    dist = 2 * np.arcsin(np.clip(chord / 2, 0.0, 1.0))                 # distance angulaire (rad)
    tight = np.zeros_like(binary)
    tight[inside[dist >= radius]] = True
    if not tight.any():
        raise RuntimeError(f"tight_mask : plus aucun pixel après érosion de {radius_deg} deg "
                           f"(distance max au bord dans le masque = {np.degrees(dist.max()):.1f} deg)")
    # apodisation du masque érodé (le pymaster fait décroître le masque vers l'intérieur)
    import pymaster as nmt
    apod = nmt.mask_apodization(tight.astype(np.float64), tight_apod_deg,
                                apotype=config.masks_pars.apod_type)
    if not np.any(apod > 0):
        raise RuntimeError(f"tight_mask : plus aucun pixel après érosion {radius_deg} deg "
                           f"+ apodisation {tight_apod_deg} deg")
    # carte de contrôle : valeur du masque final dans le masque binaire, gris hors masque binaire
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)
    show = apod.copy()
    show[~binary] = hp.UNSEEN
    with plt.rc_context({"text.usetex": False}):
        hp.mollview(show, min=0, max=1, cmap="viridis",
                    title=f"tight_mask : érosion {radius_deg:g} deg + apod {tight_apod_deg:g} deg "
                          f"{config.masks_pars.apod_type}, f_sky {binary.mean():.4f} -> {apod.mean():.4f}")
        plt.savefig(plot_dir / f"tight_mask_ero{radius_deg:g}_apo{tight_apod_deg:g}deg.png", dpi=150)
        plt.close()
    logger.info(f"tight_mask : f_sky binaire {binary.mean():.4f} -> érodé {tight.mean():.4f} "
                f"-> apodisé {apod.mean():.4f} (érosion {radius_deg} deg, apod {tight_apod_deg} deg)")
    return apod


def filtered_sims(manager, config):
    """Simus gardées pour les plots ; logue les simus filtrées et leurs paramètres."""
    kept, removed = [], {}
    for id_sim in range(config.map_sim_pars.n_sim):
        with np.load(manager.get_path_to_compsep_results(id_sim), allow_pickle=True) as f:
            params = {str(n): float(v) for n, v in zip(f["params"], f["x"])}
        bad = {
            name: params[name]
            for name, (low, high) in FILTER_BOUNDS.items()
            if name in params
            and ((low is not None and params[name] < low) or (high is not None and params[name] > high))
        }
        if bad:
            removed[id_sim] = bad
        else:
            kept.append(id_sim)

    if removed:
        logger.warning(
            f"Spectra plotter : {len(removed)}/{config.map_sim_pars.n_sim} simus filtrées "
            f"(bornes {FILTER_BOUNDS}) : {sorted(removed)}"
        )
        for id_sim, bad in sorted(removed.items()):
            logger.warning(f"  simu {id_sim} filtrée : {bad}")
    else:
        logger.info(f"Spectra plotter : aucune simu filtrée (bornes {FILTER_BOUNDS}).")
    if not kept:
        raise RuntimeError("Spectra plotter : toutes les simus ont été filtrées.")
    return kept


def find_nan_sims(manager, config, sims):
    """Log every sky sim (among ``sims``) whose CMB spectra or CMB noise spectra contain NaN."""
    nan_sims = []
    for id_sim in sims:
        noise = np.load(manager.get_path_to_noise_spectra_cross_components(id_sim), allow_pickle=True)[
            "Noise_CMBxNoise_CMB"
        ]
        cls = np.load(manager.get_path_to_spectra_cross_components(id_sim), allow_pickle=True)["CMBxCMB"]
        n_nan_noise = np.isnan(noise).sum()
        n_nan_cls = np.isnan(cls).sum()
        if n_nan_noise or n_nan_cls:
            nan_sims.append(id_sim)
            logger.warning(
                "sim %d: NaN in noise = %d/%d, NaN in Cls = %d/%d",
                id_sim, n_nan_noise, noise.size, n_nan_cls, cls.size,
            )
    if nan_sims:
        logger.warning(
            "%d/%d sims contain NaN: %s", len(nan_sims), len(sims), nan_sims
        )
    else:
        logger.info("No NaN found in CMB spectra or CMB noise spectra.")
    return nan_sims


def plot_all_noise_spectra(manager, config, sims):
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    bin_centre_lminlmax = binning_info["bin_centre_lminlmax"]

    fig_EE, ax_EE = plt.subplots()
    fig_BB, ax_BB = plt.subplots()

    average_noise_CMB = np.zeros([4, len(bin_centre_lminlmax)])
    for k, id_sim in enumerate(sims):
        fname_noise_Cls = manager.get_path_to_noise_spectra_cross_components(id_sim)
        all_noise_Cls = np.load(fname_noise_Cls, allow_pickle=True)
        all_noise_Cls_CMB = all_noise_Cls["Noise_CMBxNoise_CMB"]

        average_noise_CMB += all_noise_Cls["Noise_CMBxNoise_CMB"]

        ax_EE.plot(
            bin_centre_lminlmax,
            all_noise_Cls_CMB[0],
            label="Estimated Noise_CMB EE" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
        ax_BB.plot(
            bin_centre_lminlmax,
            all_noise_Cls_CMB[-1],
            label="Estimated Noise_CMB BB" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
    # WARNING: here we average the noise Nl (already averaged over noise sims) over the different sky sims
    average_noise_CMB /= len(sims)

    ax_EE.plot(
        bin_centre_lminlmax,
        average_noise_CMB[0],
        label="Mean noise EE",
        color="brown",
        linestyle="-",
    )
    ax_BB.plot(
        bin_centre_lminlmax,
        average_noise_CMB[-1],
        label="Mean noise BB",
        color="brown",
        linestyle="-",
    )

    ax_EE.set_xlabel(r"$\ell$")
    ax_EE.set_ylabel(r"$C_{\ell}^{EE}$")
    ax_EE.legend()
    ax_EE.loglog()
    ax_EE.set_title("Noise_CMB EE spectra")
    fig_EE.savefig(plot_dir / "allskysims_NoiseCMB_EE_spectra.png")

    ax_BB.set_xlabel(r"$\ell$")
    ax_BB.set_ylabel(r"$C_{\ell}^{BB}$")
    ax_BB.legend()
    ax_BB.loglog()
    ax_BB.set_title("Noise_CMB BB spectra")
    fig_BB.savefig(plot_dir / "allskysims_NoiseCMB_BB_spectra.png")
    # closing figures
    plt.close(fig_EE)
    plt.close(fig_BB)


def plot_all_spectra(manager, config, sims):
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Saving plots to %s", plot_dir)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    bin_centre_lminlmax = binning_info["bin_centre_lminlmax"]
    bin_index_lminlmax = binning_info["bin_index_lminlmax"]

    Cl_cmb_model = get_Cl_CMB_model_from_manager(manager)[:, : config.lmax + 1]
    nmt_bins = load_nmt_binning(manager)

    bined_Cl_cmb_model = nmt_bins.bin_cell(Cl_cmb_model)[:, bin_index_lminlmax]

    fig_EE, ax_EE = plt.subplots()
    fig_BB, ax_BB = plt.subplots()
    fig_EE_debiased, ax_EE_debiased = plt.subplots()
    fig_BB_debiased, ax_BB_debiased = plt.subplots()
    fig_EE_debiased_diff, ax_EE_debiased_diff = plt.subplots()
    fig_BB_debiased_diff, ax_BB_debiased_diff = plt.subplots()

    average_noise_CMB = np.zeros([4, len(bin_centre_lminlmax)])
    array_debiased_diff_model = np.zeros([len(sims), 2, len(bin_centre_lminlmax)])
    for k, id_sim in enumerate(sims):
        fname_noise_Cls = manager.get_path_to_noise_spectra_cross_components(id_sim)
        all_noise_Cls = np.load(fname_noise_Cls, allow_pickle=True)

        fname_all_Cls = manager.get_path_to_spectra_cross_components(id_sim)
        all_Cls = np.load(fname_all_Cls, allow_pickle=True)

        cmb_cls = all_Cls["CMBxCMB"]
        debiased_cmb_cls = all_Cls["CMBxCMB"] - all_noise_Cls["Noise_CMBxNoise_CMB"]
        average_noise_CMB += all_noise_Cls["Noise_CMBxNoise_CMB"]

        ax_EE.plot(
            bin_centre_lminlmax,
            cmb_cls[0],
            label="Estimated CMB EE (noisy)" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_EE else 1.0,
        )
        ax_BB.plot(
            bin_centre_lminlmax,
            cmb_cls[-1],
            label="Estimated CMB BB (noisy)" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_BB else 1.0,
        )

        ax_EE_debiased.plot(
            bin_centre_lminlmax,
            debiased_cmb_cls[0],
            label="Estimated CMB EE noise debiased" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_EE else 1.0,
        )

        ax_BB_debiased.plot(
            bin_centre_lminlmax,
            debiased_cmb_cls[-1],
            label="Estimated CMB BB noise debiased" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_BB else 1.0,
        )

        diff_debiased_model_EE = debiased_cmb_cls[0] - bined_Cl_cmb_model[1]
        diff_debiased_model_BB = debiased_cmb_cls[-1] - bined_Cl_cmb_model[2]
        array_debiased_diff_model[k, 0, :] = diff_debiased_model_EE
        array_debiased_diff_model[k, 1, :] = diff_debiased_model_BB
        ax_EE_debiased_diff.plot(
            bin_centre_lminlmax,
            diff_debiased_model_EE,
            label="Estimated CMB EE noise debiased - model" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_EE else 1.0,
        )
        ax_BB_debiased_diff.plot(
            bin_centre_lminlmax,
            diff_debiased_model_BB,
            label="Estimated CMB BB noise debiased - model" if k == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_BB else 1.0,
        )

        negative_bins = cmb_cls[-1] < 0
        ax_BB.plot(
            bin_centre_lminlmax[negative_bins],
            np.abs(cmb_cls[-1][negative_bins]),
            label="ABS(Estimated CMB BB (noisy))" if k == 0 else None,
            linestyle="--",
            color="green",
            alpha=0.2,
        )
    # WARNING: here we average the noise Nl (already averaged over noise sims) over the different sky sims
    average_noise_CMB /= len(sims)

    # noise_option = config.noise_sim_pars.noise_option
    # if noise_option == NoiseOption.NOISELESS:
    #     # TODO: this is a temporary fix, need to be done properly
    #     average_noise_CMB = np.zeros_like(average_noise_CMB)

    ax_EE.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[1] + average_noise_CMB[0],
        label="CMB EE model + mean noise",
        color="black",
        linestyle="--",
    )
    ax_BB.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[2] + average_noise_CMB[-1],
        label="CMB BB model + mean noise",
        color="black",
        linestyle="--",
    )
    ax_EE.plot(
        bin_centre_lminlmax,
        average_noise_CMB[0],
        label="Mean noise EE",
        color="brown",
        linestyle="-",
    )
    ax_BB.plot(
        bin_centre_lminlmax,
        average_noise_CMB[-1],
        label="Mean noise BB",
        color="brown",
        linestyle="-",
    )

    ax_EE_debiased.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[1],
        label="CMB EE model",
        color="black",
        linestyle="--",
    )

    ax_BB_debiased.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[2],
        label="CMB BB model",
        color="black",
        linestyle="--",
    )

    mean_debiased_diff_EE = np.mean(array_debiased_diff_model[:, 0, :], axis=0)
    mean_debiased_diff_BB = np.mean(array_debiased_diff_model[:, 1, :], axis=0)
    std_debiased_diff_EE = np.std(array_debiased_diff_model[:, 0, :], axis=0)
    std_debiased_diff_BB = np.std(array_debiased_diff_model[:, 1, :], axis=0)

    analysis_mask = get_analysis_mask(manager, config)

    fsky = mask.fsky_dof(analysis_mask)  # effective DOF for error bars (Hivon w2^2/w4)

    # --- debug: find where the NaN in the error bars comes from ---
    print("fsky =", fsky, "| mask sum =", analysis_mask.sum())
    print("NaN model EE/BB :", np.isnan(bined_Cl_cmb_model[1]).sum(), np.isnan(bined_Cl_cmb_model[2]).sum())
    print("NaN noise EE/BB :", np.isnan(average_noise_CMB[0]).sum(), np.isnan(average_noise_CMB[-1]).sum())

    cosmic_var_plus_noise_EE = (bined_Cl_cmb_model[1] + average_noise_CMB[0]) * (
        2 / ((2 * bin_centre_lminlmax + 1) * config.map2cl_pars.delta_ell) / fsky
    ) ** 0.5
    cosmic_var_plus_noise_BB = (bined_Cl_cmb_model[2] + average_noise_CMB[-1]) * (
        2 / ((2 * bin_centre_lminlmax + 1) * config.map2cl_pars.delta_ell) / fsky
    ) ** 0.5

    ax_EE_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_EE,
        yerr=std_debiased_diff_EE,
        label="Mean and stddev of CMB EE noise debiased - model",
        color="brown",
        linestyle="-",
        capsize=3,
    )
    ax_EE_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_EE,
        yerr=cosmic_var_plus_noise_EE,
        label=r"<CMB EE noise debiased> - model $\pm (C_{\ell}+\langle N_{\ell}\rangle)\sqrt{\frac{2}{(2l+1)\Delta_{ell} f_{sky}}}$",
        color="green",
        linestyle="-",
        capsize=3,
    )

    ax_BB_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_BB,
        yerr=std_debiased_diff_BB,
        label="Mean and stddev of CMB BB noise debiased - model",
        color="brown",
        linestyle="-",
        capsize=3,
    )
    ax_BB_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_BB,
        yerr=cosmic_var_plus_noise_BB,
        label=r"<CMB BB noise debiased> - model $\pm (C_{\ell}+\langle N_{\ell}\rangle)\sqrt{\frac{2}{(2l+1)\Delta_{ell} f_{sky}}}$",
        color="green",
        linestyle="-",
        capsize=3,
    )

    ax_EE.set_xlabel(r"$\ell$")
    ax_EE.set_ylabel(r"$C_{\ell}^{EE}$")
    ax_EE.legend()
    ax_EE.loglog()
    ax_EE.set_title("CMB EE spectra")
    fig_EE.savefig(plot_dir / "allskysims_CMB_EE_spectra.png")

    ax_BB.set_xlabel(r"$\ell$")
    ax_BB.set_ylabel(r"$C_{\ell}^{BB}$")
    ax_BB.legend()
    ax_BB.loglog()
    ax_BB.set_title("CMB BB spectra")
    fig_BB.savefig(plot_dir / "allskysims_CMB_BB_spectra.png")

    ax_EE_debiased.set_xlabel(r"$\ell$")
    ax_EE_debiased.set_ylabel(r"$C_{\ell}^{EE}$")
    ax_EE_debiased.legend()
    ax_EE_debiased.loglog()
    ax_EE_debiased.set_title("CMB EE spectra")
    fig_EE_debiased.savefig(plot_dir / "allskysims_CMB_EE_debiased_spectra.png")

    ax_BB_debiased.set_xlabel(r"$\ell$")
    ax_BB_debiased.set_ylabel(r"$C_{\ell}^{BB}$")
    ax_BB_debiased.legend()
    ax_BB_debiased.loglog()
    ax_BB_debiased.set_title("CMB BB spectra")
    fig_BB_debiased.savefig(plot_dir / "allskysims_CMB_BB_debiased_spectra.png")

    lmax_cosmo = config.cl2r_pars.lmax_cosmo_analysis or config.lmax
    cosmo_mask = bin_centre_lminlmax <= lmax_cosmo
    ylim_EE = 3.0 * np.nanmax(np.abs(cosmic_var_plus_noise_EE[cosmo_mask]))
    ylim_BB = 3.0 * np.nanmax(np.abs(cosmic_var_plus_noise_BB[cosmo_mask]))

    for ax, ylim, pol in [
        (ax_EE_debiased_diff, ylim_EE, "EE"),
        (ax_BB_debiased_diff, ylim_BB, "BB"),
    ]:
        ax.set_xlabel(r"$\ell$")
        ax.set_ylabel(rf"$C_{{\ell}}^{{{pol}}}$")
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.axvline(
            lmax_cosmo,
            color="gray",
            linestyle=":",
            linewidth=1,
            label=rf"$\ell_{{max}}^{{cosmo}}={lmax_cosmo}$",
        )
        ax.legend(fontsize=7)
        ax.set_title(rf"CMB {pol} spectra difference to model")
        ax.set_xscale("log")
        if np.isfinite(ylim) and ylim > 0:
            ax.set_ylim(-ylim, ylim)

    fig_EE_debiased_diff.savefig(plot_dir / "allskysims_CMB_EE_debiased_spectra_diff_to_model.png")
    fig_BB_debiased_diff.savefig(plot_dir / "allskysims_CMB_BB_debiased_spectra_diff_to_model.png")
    # closing figures
    plt.close(fig_EE)
    plt.close(fig_BB)
    plt.close(fig_EE_debiased)
    plt.close(fig_BB_debiased)
    plt.close(fig_EE_debiased_diff)
    plt.close(fig_BB_debiased_diff)


def plot_relative_bias(manager, config, sims):
    """Différence relative moyenne : <C_debiaise> / C_modele - 1, en EE et BB.

    Barre d'erreur : std / sqrt(N) entre simus si N > 1,
    sinon variance cosmique + bruit (formule analytique) / C_modele.
    """
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    ell = binning_info["bin_centre_lminlmax"]
    nmt_bins = load_nmt_binning(manager)
    model = nmt_bins.bin_cell(get_Cl_CMB_model_from_manager(manager)[:, : config.lmax + 1])[
        :, binning_info["bin_index_lminlmax"]
    ]

    deb, noise_all = [], []
    for id_sim in sims:
        cls = np.load(manager.get_path_to_spectra_cross_components(id_sim), allow_pickle=True)["CMBxCMB"]
        noise = np.load(manager.get_path_to_noise_spectra_cross_components(id_sim), allow_pickle=True)[
            "Noise_CMBxNoise_CMB"
        ]
        deb.append(cls - noise)
        noise_all.append(noise)
    deb = np.array(deb)                                      # (n_sims, 4, n_bins)
    noise_mean = np.mean(noise_all, axis=0)
    n = len(sims)

    analysis_mask = get_analysis_mask(manager, config)
    fsky = mask.fsky_dof(analysis_mask)
    knox = np.sqrt(2 / ((2 * ell + 1) * config.map2cl_pars.delta_ell) / fsky)

    lmax_cosmo = config.cl2r_pars.lmax_cosmo_analysis or config.lmax
    # indices : spectres mesurés (EE, EB, BE, BB) = 0, 1, 2, 3 ; modèle (TT, EE, BB, TE, EB, ...) : EE=1, BB=2, EB=4
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, (name, k, km) in zip(axes, [("EE", 0, 1), ("BB", 3, 2)]):
        mod = np.where(model[km] != 0, model[km], np.nan)   # bins où le modèle est nul : pas de rapport
        if np.all(np.isnan(mod)):
            logger.warning(f"[biais relatif {name}] modèle identiquement nul : panneau ignoré")
            ax.set_title(f"CMB {name} : modèle nul, pas de biais relatif")
            continue
        rel = deb[:, k] / mod - 1                            # (n_sims, n_bins)
        mean = rel.mean(axis=0)
        if n > 1:
            err = rel.std(axis=0, ddof=1) / np.sqrt(n)
            lab_err = r"$\sigma_{\rm sims}/\sqrt{N}$"
        else:
            err = np.abs((model[km] + noise_mean[k]) * knox / mod)
            lab_err = "variance cosmique + bruit"
        ax.errorbar(
            ell, mean, yerr=err, fmt="o-", ms=3, capsize=2,
            label=rf"$\langle C_\ell^{{\rm debiaise}}\rangle / C_\ell^{{\rm modele}} - 1$ ({n} simu(s), barre : {lab_err})",
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(lmax_cosmo, color="gray", ls=":", lw=1, label=rf"$\ell_{{max}}^{{cosmo}}={lmax_cosmo}$")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\ell$")
        ax.set_title(f"CMB {name} : différence relative au modèle")
        ax.legend(fontsize=7)
        ok = (ell <= lmax_cosmo) & np.isfinite(mean) & np.isfinite(err) & (err > 0)
        logger.info(
            f"[biais relatif {name}] moyenne pondérée sur l <= {lmax_cosmo} : "
            f"{np.sum((mean / err**2)[ok]) / np.sum((1 / err**2)[ok]):+.3e}"
        )
    axes[0].set_ylabel("différence relative")
    fig.tight_layout()
    fig.savefig(plot_dir / "allskysims_CMB_relative_bias.png", dpi=150)
    plt.close(fig)
    logger.info(f"Différence relative : {plot_dir / 'allskysims_CMB_relative_bias.png'}")


def plot_all_spectra_EB_BE(manager, config, sims):
    """Mêmes plots que plot_all_spectra / plot_all_noise_spectra, pour EB et BE.

    Pour chaque spectre : bruité, bruit, débiaisé (+ modèle) et débiaisé - modèle avec barres.
    EB et BE peuvent être négatifs : axe y linéaire (symlog pour les spectres).
    Barre analytique : sqrt(((C_EE+N_EE)(C_BB+N_BB) + C_EB^2) / ((2l+1) Delta_l f_sky)).
    """
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    ell = binning_info["bin_centre_lminlmax"]
    nmt_bins = load_nmt_binning(manager)
    model = nmt_bins.bin_cell(get_Cl_CMB_model_from_manager(manager)[:, : config.lmax + 1])[
        :, binning_info["bin_index_lminlmax"]
    ]
    model_EE, model_BB, model_EB = model[1], model[2], model[4]

    cls_all, noise_all = [], []
    for id_sim in sims:
        cls_all.append(np.load(manager.get_path_to_spectra_cross_components(id_sim), allow_pickle=True)["CMBxCMB"])
        noise_all.append(
            np.load(manager.get_path_to_noise_spectra_cross_components(id_sim), allow_pickle=True)["Noise_CMBxNoise_CMB"]
        )
    cls_all, noise_all = np.array(cls_all), np.array(noise_all)         # (n_sims, 4, n_bins)
    deb_all = cls_all - noise_all
    noise_mean = noise_all.mean(axis=0)

    analysis_mask = get_analysis_mask(manager, config)
    fsky = mask.fsky_dof(analysis_mask)
    err_th = np.sqrt(
        ((model_EE + noise_mean[0]) * (model_BB + noise_mean[3]) + model_EB**2)
        / ((2 * ell + 1) * config.map2cl_pars.delta_ell * fsky)
    )
    lmax_cosmo = config.cl2r_pars.lmax_cosmo_analysis or config.lmax
    cosmo_mask = ell <= lmax_cosmo

    for name, k in [("EB", 1), ("BE", 2)]:
        # --- spectres bruités, bruit, débiaisés ---
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharex=True)
        for j in range(len(sims)):
            axes[0].plot(ell, cls_all[j, k], color="darkblue", alpha=0.2,
                         label=f"Estimated CMB {name} (noisy)" if j == 0 else None)
            axes[1].plot(ell, noise_all[j, k], color="darkblue", alpha=0.2,
                         label=f"Estimated Noise_CMB {name}" if j == 0 else None)
            axes[2].plot(ell, deb_all[j, k], color="darkblue", alpha=0.2,
                         label=f"Estimated CMB {name} noise debiased" if j == 0 else None)
        axes[0].plot(ell, model_EB + noise_mean[k], "k--", label=f"CMB {name} model + mean noise")
        axes[1].plot(ell, noise_mean[k], color="brown", label=f"Mean noise {name}")
        axes[2].plot(ell, model_EB, "k--", label=f"CMB {name} model")
        for ax, title in zip(axes, [f"CMB {name} spectra", f"Noise_CMB {name} spectra", f"CMB {name} debiased spectra"]):
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=1e-9)
            ax.set_xlabel(r"$\ell$")
            ax.set_title(title)
            ax.legend(fontsize=7)
        axes[0].set_ylabel(rf"$C_{{\ell}}^{{{name}}}$")
        fig.tight_layout()
        fig.savefig(plot_dir / f"allskysims_CMB_{name}_spectra.png")
        plt.close(fig)

        # --- débiaisé - modèle ---
        diff = deb_all[:, k] - model_EB
        mean_diff, std_diff = diff.mean(axis=0), diff.std(axis=0)
        fig, ax = plt.subplots()
        for j in range(len(sims)):
            ax.plot(ell, diff[j], color="darkblue", alpha=0.2,
                    label=f"Estimated CMB {name} noise debiased - model" if j == 0 else None)
        ax.errorbar(ell, mean_diff, yerr=std_diff, color="brown", capsize=3,
                    label=f"Mean and stddev of CMB {name} noise debiased - model")
        ax.errorbar(ell, mean_diff, yerr=err_th, color="green", capsize=3,
                    label=rf"<CMB {name} noise debiased> - model $\pm$ variance cosmique + bruit")
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.axvline(lmax_cosmo, color="gray", linestyle=":", linewidth=1,
                   label=rf"$\ell_{{max}}^{{cosmo}}={lmax_cosmo}$")
        ylim = 3.0 * np.nanmax(np.abs(err_th[cosmo_mask]))
        if np.isfinite(ylim) and ylim > 0:
            ax.set_ylim(-ylim, ylim)
        ax.set_xscale("log")
        ax.set_xlabel(r"$\ell$")
        ax.set_ylabel(rf"$C_{{\ell}}^{{{name}}}$")
        ax.set_title(rf"CMB {name} spectra difference to model")
        ax.legend(fontsize=7)
        fig.savefig(plot_dir / f"allskysims_CMB_{name}_debiased_spectra_diff_to_model.png")
        plt.close(fig)
    logger.info(f"Plots EB / BE sauvés dans {plot_dir}")


def plot_relative_diff_to_model(manager, config, sims):
    """Version relative des plots "difference to model", un fichier par spectre (EE, EB, BE, BB) :
    (C_debiaise - C_modele) / C_modele, même présentation que les plots absolus :
    chaque simu en bleu clair, moyenne +- std entre simus (marron),
    moyenne +- variance cosmique + bruit analytique (vert), tout divisé par C_modele.
    """
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    ell = binning_info["bin_centre_lminlmax"]
    nmt_bins = load_nmt_binning(manager)
    model = nmt_bins.bin_cell(get_Cl_CMB_model_from_manager(manager)[:, : config.lmax + 1])[
        :, binning_info["bin_index_lminlmax"]
    ]
    model_EE, model_BB, model_EB = model[1], model[2], model[4]

    cls_all, noise_all = [], []
    for id_sim in sims:
        cls_all.append(np.load(manager.get_path_to_spectra_cross_components(id_sim), allow_pickle=True)["CMBxCMB"])
        noise_all.append(
            np.load(manager.get_path_to_noise_spectra_cross_components(id_sim), allow_pickle=True)["Noise_CMBxNoise_CMB"]
        )
    cls_all, noise_all = np.array(cls_all), np.array(noise_all)         # (n_sims, 4, n_bins)
    deb_all = cls_all - noise_all
    noise_mean = noise_all.mean(axis=0)

    analysis_mask = get_analysis_mask(manager, config)
    fsky = mask.fsky_dof(analysis_mask)
    dof = (2 * ell + 1) * config.map2cl_pars.delta_ell * fsky
    err_abs = {
        "EE": (model_EE + noise_mean[0]) * np.sqrt(2 / dof),
        "BB": (model_BB + noise_mean[3]) * np.sqrt(2 / dof),
        "EB": np.sqrt(((model_EE + noise_mean[0]) * (model_BB + noise_mean[3]) + model_EB**2) / dof),
    }
    err_abs["BE"] = err_abs["EB"]

    lmax_cosmo = config.cl2r_pars.lmax_cosmo_analysis or config.lmax
    cosmo_mask = ell <= lmax_cosmo

    for name, k, mod in [("EE", 0, model_EE), ("BB", 3, model_BB)]:
        mod = np.where(mod != 0, mod, np.nan)                          # bins où le modèle est nul : pas de rapport
        if np.all(np.isnan(mod)):
            logger.warning(f"[différence relative {name}] modèle identiquement nul : plot ignoré")
            continue
        rel = deb_all[:, k] / mod - 1                                   # (n_sims, n_bins)
        mean_rel, std_rel = rel.mean(axis=0), rel.std(axis=0)
        err_rel = err_abs[name] / np.abs(mod)

        fig, ax = plt.subplots()
        for j in range(len(sims)):
            ax.plot(ell, rel[j], color="darkblue", alpha=0.2,
                    label=f"(CMB {name} noise debiased - model) / model" if j == 0 else None)
        ax.errorbar(ell, mean_rel, yerr=std_rel, color="brown", capsize=3,
                    label=f"Mean and stddev of (CMB {name} noise debiased - model) / model")
        ax.errorbar(ell, mean_rel, yerr=err_rel, color="green", capsize=3,
                    label=rf"<(CMB {name} noise debiased - model) / model> $\pm$ variance cosmique + bruit")
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.axvline(lmax_cosmo, color="gray", linestyle=":", linewidth=1,
                   label=rf"$\ell_{{max}}^{{cosmo}}={lmax_cosmo}$")
        ylim = 3.0 * np.nanmax(np.abs(err_rel[cosmo_mask]))
        if np.isfinite(ylim) and ylim > 0:
            ax.set_ylim(-ylim, ylim)
        ax.set_xscale("log")
        ax.set_xlabel(r"$\ell$")
        ax.set_ylabel(rf"$(C_\ell^{{{name}}} - C_\ell^{{{name},\,\rm model}}) / C_\ell^{{{name},\,\rm model}}$")
        ax.set_title(rf"CMB {name} relative difference to model")
        ax.legend(fontsize=7)
        fig.savefig(plot_dir / f"allskysims_CMB_{name}_debiased_spectra_reldiff_to_model.png")
        plt.close(fig)
    logger.info(f"Plots de différence relative (EE, BB) sauvés dans {plot_dir}")


def plot_debiased_minus_true_realisation(manager, config, sims):
    """C_debiaise - C_vrai, où C_vrai est le spectre de LA MÊME réalisation du CMB (même graine),
    passée par le même NaMaster que map_to_cl. La variance cosmique disparaît : il ne reste
    que le bruit résiduel (après débiaisage) et un éventuel biais de la compsep.

    Vrai CMB traité EXACTEMENT comme la sortie de la compsep : get_cmb (même graine) + fenêtre de pixel
    + coupure lmax, puis lissage par le beam cible effectif B_cmb(l) (target_beam_effective.npy), puis
    NaMaster avec beam = B_cmb x fenêtre de pixel, comme CMBxCMB dans map_to_cl.
    Barre verte : sqrt(2 (N^2 + 2 C N) / ((2l+1) Delta_l f_sky)), dispersion attendue du bruit résiduel.
    """
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    ell = binning_info["bin_centre_lminlmax"]
    bin_index = binning_info["bin_index_lminlmax"]
    nmt_bins = load_nmt_binning(manager)

    experiments = set(m.exp_tag for m in config.map_sets)
    binary_mask = np.zeros(hp.nside2npix(config.nside), dtype=bool)
    for exp in experiments:
        binary_mask |= hp.read_map(manager.path_to_binary_mask(exp)).astype(bool)
    analysis_mask = get_analysis_mask(manager, config)
    if config.pre_proc_pars.use_real_beams:
        # avec beam operator : la sortie est au beam cible effectif (spaghetti)
        tb_path = plot_dir / "target_beam_effective.npy"
        if not tb_path.exists():
            logger.error(f"[débiaisé - vrai] {tb_path} absent : impossible de traiter le vrai CMB comme la sortie")
            return
        b_cmb = np.load(tb_path)[0][: config.lmax + 1]
    else:
        # sans beam operator : la sortie est au beam commun du préprocessing
        b_cmb = hp.gauss_beam(np.radians(config.pre_proc_pars.common_beam_correction / 60),
                              lmax=config.lmax, pol=True)[:, 1]
    beam_wpix = b_cmb * get_common_wpix(config.nside, config.lmax)      # même beam que CMBxCMB dans map_to_cl
    workspace = initialize_nmt_workspace(
        nmt_bins=nmt_bins,
        analysis_mask=analysis_mask,
        beam=beam_wpix,
        purify_e=config.map2cl_pars.purify_e,
        purify_b=config.map2cl_pars.purify_b,
        n_iter=config.map2cl_pars.n_iter_namaster,
        lmax=config.lmax,
    )

    deb_all, true_all, noise_all = [], [], []
    for id_sim in sims:
        cls = np.load(manager.get_path_to_spectra_cross_components(id_sim), allow_pickle=True)["CMBxCMB"]
        noise = np.load(manager.get_path_to_noise_spectra_cross_components(id_sim), allow_pickle=True)[
            "Noise_CMBxNoise_CMB"
        ]
        cmb_true = get_cmb(manager, config, id_sim=id_sim if id_sim is not None else 0)
        cmb_true = np.asarray(mock.beam_winpix_correction(config.nside, cmb_true, 0.0, config.lmax))[1:3]
        # lissage par le beam cible effectif, comme la sortie de la compsep
        alm_t = hp.map2alm([np.zeros_like(cmb_true[0]), cmb_true[0], cmb_true[1]],
                           lmax=config.lmax, iter=3, pol=True)
        alm_t = [hp.almxfl(a, b_cmb) for a in alm_t]
        cmb_true = np.array(hp.alm2map(alm_t, config.nside, lmax=config.lmax, pol=True))[1:3]
        cmb_true = mask.apply_binary_mask(cmb_true, binary_mask)
        cls_true = compute_auto_cross_cl_from_maps_dict(
            maps_dict={"True": cmb_true},
            analysis_mask=analysis_mask,
            workspace=workspace,
            beam=beam_wpix,
            n_iter=config.map2cl_pars.n_iter_namaster,
            lmax=config.lmax,
            purify_b=config.map2cl_pars.purify_b,
            purify_e=config.map2cl_pars.purify_e,
        )
        cls_true = limit_namaster_output(cls_true, bin_index)["TruexTrue"]
        deb_all.append(cls - noise)
        true_all.append(cls_true)
        noise_all.append(noise)
        logger.info(f"[débiaisé - vrai] simu {id_sim} : spectre du vrai CMB calculé")
    deb_all, true_all, noise_all = np.array(deb_all), np.array(true_all), np.array(noise_all)
    n = len(sims)

    fsky = mask.fsky_dof(analysis_mask)
    dof = (2 * ell + 1) * config.map2cl_pars.delta_ell * fsky
    lmax_cosmo = config.cl2r_pars.lmax_cosmo_analysis or config.lmax
    cosmo_mask = ell <= lmax_cosmo

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for j, (name, k) in enumerate([("EE", 0), ("BB", 3)]):
        diff = deb_all[:, k] - true_all[:, k]                      # (n_sims, n_bins)
        c_true = true_all[:, k].mean(axis=0)
        c_true_safe = np.where(c_true != 0, c_true, np.nan)
        n_mean = noise_all[:, k].mean(axis=0)
        err = np.sqrt(2 * (n_mean**2 + 2 * np.abs(c_true) * n_mean) / dof)
        mean_diff = diff.mean(axis=0)
        err_mean = err / np.sqrt(n)                                # barre sur la moyenne des simus
        rel = diff / c_true_safe
        mean_rel, err_rel = rel.mean(axis=0), err_mean / np.abs(c_true_safe)

        for row, (y_all, y_mean, y_err, ylab) in enumerate([
            (diff, mean_diff, err_mean, rf"$C_\ell^{{{name},\,\rm debiaise}} - C_\ell^{{{name},\,\rm vrai}}$"),
            (rel, mean_rel, err_rel, rf"$(C_\ell^{{{name},\,\rm debiaise}} - C_\ell^{{{name},\,\rm vrai}}) / C_\ell^{{{name},\,\rm vrai}}$"),
        ]):
            ax = axes[row, j]
            for i in range(n):
                ax.plot(ell, y_all[i], color="darkblue", alpha=0.2, label="simus" if i == 0 else None)
            ax.errorbar(ell, y_mean, yerr=y_err, color="green", capsize=3, fmt="o-", ms=3,
                        label=rf"moyenne ({n} simu(s)) $\pm$ bruit résiduel attendu / $\sqrt{{N}}$")
            ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.axvline(lmax_cosmo, color="gray", linestyle=":", linewidth=1,
                       label=rf"$\ell_{{max}}^{{cosmo}}={lmax_cosmo}$")
            ylim = 3.0 * np.nanmax(np.abs(y_err[cosmo_mask]))
            if np.isfinite(ylim) and ylim > 0:
                ax.set_ylim(-ylim, ylim)
            ax.set_xscale("log")
            ax.set_ylabel(ylab)
            ax.legend(fontsize=7)
        axes[0, j].set_title(f"CMB {name} : débiaisé - vrai (même réalisation)")
        axes[1, j].set_xlabel(r"$\ell$")

        ok = cosmo_mask & np.isfinite(mean_rel) & np.isfinite(err_rel) & (err_rel > 0)
        logger.info(
            f"[débiaisé - vrai {name}] moyenne pondérée relative sur l <= {lmax_cosmo} : "
            f"{np.sum((mean_rel / err_rel**2)[ok]) / np.sum((1 / err_rel**2)[ok]):+.3e} "
            f"+- {1 / np.sqrt(np.sum((1 / err_rel**2)[ok])):.1e}"
        )
    fig.tight_layout()
    fig.savefig(plot_dir / "allskysims_CMB_debiased_minus_true_realisation.png", dpi=150)
    plt.close(fig)
    logger.info(f"Débiaisé - vrai : {plot_dir / 'allskysims_CMB_debiased_minus_true_realisation.png'}")


def plot_noise_spectra(manager, config, id_sim=None):
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    bin_centre_lminlmax = binning_info["bin_centre_lminlmax"]
    fname_noise_Cls = manager.get_path_to_noise_spectra_cross_components(id_sim)
    all_noise_Cls = np.load(fname_noise_Cls, allow_pickle=True)

    print(bin_centre_lminlmax.shape)
    for key in all_noise_Cls.files:
        print(key, all_noise_Cls[key].shape)

    plot_all_Cls(
        all_noise_Cls,
        bin_centre_lminlmax,
        plot_dir,
        "noise_post_compsep_spectra",
        use_D_ell=False,
        y_axis_label=r"$C_{\ell}$",
    )

    fname_all_Cls = manager.get_path_to_spectra_cross_components(id_sim)
    all_Cls = np.load(fname_all_Cls, allow_pickle=True)

    debiased_cls = {}
    for key_cls, key_noise_cls in zip(all_Cls.keys(), all_noise_Cls.keys(), strict=False):
        debiased_cls[key_cls] = all_Cls[key_cls] - all_noise_Cls[key_noise_cls]

    plot_all_Cls(
        debiased_cls,
        bin_centre_lminlmax,
        plot_dir,
        "debiased_post_compsep_spectra",
        use_D_ell=False,
        y_axis_label=r"$C_{\ell}$",
    )

    Cl_cmb_model = get_Cl_CMB_model_from_manager(manager)[:, : config.lmax + 1]
    nmt_bins = load_nmt_binning(manager)

    print(Cl_cmb_model.shape)
    print(nmt_bins.lmax)

    bined_Cl_cmb_model = nmt_bins.bin_cell(Cl_cmb_model)[:, binning_info["bin_index_lminlmax"]]

    bined_Cl_cmb_model_dict = {
        "CMBxCMB": [
            bined_Cl_cmb_model[1],
            bined_Cl_cmb_model[4],
            bined_Cl_cmb_model[4],
            bined_Cl_cmb_model[2],
        ]
    }
    diabiased_cls_CMB_only = {"CMBxCMB": debiased_cls["CMBxCMB"]}

    plot_all_Cls_diff(
        diabiased_cls_CMB_only,
        bin_centre_lminlmax,
        bined_Cl_cmb_model_dict,
        plot_dir,
        "diff_debiased_CMB_spectra_vs_model",
        use_D_ell=False,
        y_axis_label=r"$C_{\ell}$",
    )

    cls_CMB_only = {"CMBxCMB": all_Cls["CMBxCMB"]}
    bined_biased_cl_cmb_model = {
        "CMBxCMB": bined_Cl_cmb_model_dict["CMBxCMB"] + all_noise_Cls["Noise_CMBxNoise_CMB"]
    }

    plot_all_Cls_diff(
        cls_CMB_only,
        bin_centre_lminlmax,
        bined_biased_cl_cmb_model,
        plot_dir,
        "diff_CMB_spectra_vs_biased_model",
        use_D_ell=False,
        y_axis_label=r"$C_{\ell}$",
    )


def main():
    parser = argparse.ArgumentParser(description="Plotter for map2cl output")
    parser.add_argument("--config", type=Path, help="config file")
    args = parser.parse_args()
    if args.config is None:
        logger.warning("No config file provided, using example config")
        config = Config.get_example()
    else:
        config = Config.load_yaml(args.config)
    manager = DataManager(config)
    manager.dump_config()

    # Layout settings for all figures: larger canvas, smaller legend,
    # automatic spacing so labels/legend don't overlap the axes
    plt.rcParams.update(
        {
            "figure.figsize": (10, 7),
            "legend.fontsize": "x-small",
            "figure.constrained_layout.use": True,
            "savefig.bbox": "tight",
        }
    )

    logger.info("Plotting Noise spectra outputs...")

    n_sim_sky = config.map_sim_pars.n_sim
    if n_sim_sky == 0:
        id_sim = None
        sims = []
    else:
        sims = filtered_sims(manager, config)
        id_sim = sims[0]
        logger.info(f"Plotting only simulation #{id_sim}")

    plot_noise_spectra(manager, config, id_sim=id_sim)

    if n_sim_sky != 0:
        logger.info("Checking sims for NaN:")
        find_nan_sims(manager, config, sims)
        logger.info("Plotting all spectra:")
        plot_all_spectra(manager, config, sims)
        plot_all_noise_spectra(manager, config, sims)
        logger.info("Plotting EB / BE spectra:")
        plot_all_spectra_EB_BE(manager, config, sims)
        logger.info("Plotting relative difference to model:")
        plot_relative_bias(manager, config, sims)
        plot_relative_diff_to_model(manager, config, sims)
        logger.info("Plotting debiased - true realisation:")
        plot_debiased_minus_true_realisation(manager, config, sims)


if __name__ == "__main__":
    main()