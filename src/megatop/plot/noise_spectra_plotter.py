import argparse
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np

from megatop import Config, DataManager
from megatop.utils import logger, mask
from megatop.utils.binning import load_nmt_binning
from megatop.utils.mock import get_Cl_CMB_model_from_manager
from megatop.utils.plot import plot_all_Cls, plot_all_Cls_diff, freq_maps_plotter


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

    experiments = set(m.exp_tag for m in config.map_sets)
    analysis_mask = np.zeros(hp.nside2npix(config.nside))
    for exp in experiments:
        analysis_mask = np.maximum(analysis_mask, hp.read_map(manager.path_to_analysis_mask(exp)))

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


if __name__ == "__main__":
    main()