import argparse
from pathlib import Path

import healpy as hp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from megatop import Config, DataManager
from megatop.utils import logger, mask
from megatop.utils.binning import load_nmt_binning
from megatop.utils.mock import get_Cl_CMB_model_from_manager
from megatop.utils.plot import plot_all_Cls, plot_all_Cls_diff, freq_maps_plotter


def restrict_to_lmax(ax, lmax=400, margin=1.2):
    """Show only ell <= lmax and rescale y on the data in that range."""
    ymax = 0.0
    for line in ax.get_lines():
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        sel = x <= lmax
        if sel.any():
            ymax = max(ymax, np.nanmax(np.abs(y[sel])))
    ax.set_xlim(right=lmax)
    if ymax > 0:
        ax.set_ylim(-margin * ymax, margin * ymax)


def abs_loglog(ax):
    """Replace every plotted curve by its absolute value and switch to log-log."""
    for line in ax.get_lines():
        line.set_ydata(np.abs(np.asarray(line.get_ydata(), dtype=float)))
    ax.relim()
    ax.autoscale_view()
    ax.loglog()


def plot_all_noise_spectra(manager, config):
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    binning_info = np.load(manager.path_to_binning, allow_pickle=True)
    bin_centre_lminlmax = binning_info["bin_centre_lminlmax"]

    fig_EE, ax_EE = plt.subplots()
    fig_BB, ax_BB = plt.subplots()
    fig_EB, ax_EB = plt.subplots()
    fig_BE, ax_BE = plt.subplots()

    average_noise_CMB = np.zeros([4, len(bin_centre_lminlmax)])
    for id_sim in range(config.map_sim_pars.n_sim):
        fname_noise_Cls = manager.get_path_to_noise_spectra_cross_components(id_sim)
        all_noise_Cls = np.load(fname_noise_Cls, allow_pickle=True)
        all_noise_Cls_CMB = all_noise_Cls["Noise_CMBxNoise_CMB"]

        average_noise_CMB += all_noise_Cls["Noise_CMBxNoise_CMB"]

        ax_EE.plot(
            bin_centre_lminlmax,
            all_noise_Cls_CMB[0],
            label="Estimated Noise_CMB EE" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
        ax_BB.plot(
            bin_centre_lminlmax,
            all_noise_Cls_CMB[-1],
            label="Estimated Noise_CMB BB" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
        ax_EB.plot(
            bin_centre_lminlmax,
            all_noise_Cls_CMB[1],
            label="Estimated Noise_CMB EB" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
        ax_BE.plot(
            bin_centre_lminlmax,
            all_noise_Cls_CMB[2],
            label="Estimated Noise_CMB BE" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
    # WARNING: here we average the noise Nl (already averaged over noise sims) over the different sky sims
    average_noise_CMB /= config.map_sim_pars.n_sim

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
    ax_EB.plot(
        bin_centre_lminlmax,
        average_noise_CMB[1],
        label="Mean noise EB",
        color="brown",
        linestyle="-",
    )
    ax_BE.plot(
        bin_centre_lminlmax,
        average_noise_CMB[2],
        label="Mean noise BE",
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

    ax_EB.set_xlabel(r"$\ell$")
    ax_EB.set_ylabel(r"$|C_{\ell}^{EB}|$")
    ax_EB.legend()
    ax_EB.set_title("Noise_CMB EB spectra")
    abs_loglog(ax_EB)
    fig_EB.savefig(plot_dir / "allskysims_NoiseCMB_EB_spectra.png")

    ax_BE.set_xlabel(r"$\ell$")
    ax_BE.set_ylabel(r"$|C_{\ell}^{BE}|$")
    ax_BE.legend()
    ax_BE.set_title("Noise_CMB BE spectra")
    abs_loglog(ax_BE)
    fig_BE.savefig(plot_dir / "allskysims_NoiseCMB_BE_spectra.png")
    # closing figures
    plt.close(fig_EE)
    plt.close(fig_BB)
    plt.close(fig_EB)
    plt.close(fig_BE)


def plot_all_spectra(manager, config):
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
    fig_EB, ax_EB = plt.subplots()
    fig_BE, ax_BE = plt.subplots()
    fig_EE_debiased, ax_EE_debiased = plt.subplots()
    fig_BB_debiased, ax_BB_debiased = plt.subplots()
    fig_EB_debiased, ax_EB_debiased = plt.subplots()
    fig_BE_debiased, ax_BE_debiased = plt.subplots()
    fig_EE_debiased_diff, ax_EE_debiased_diff = plt.subplots()
    fig_BB_debiased_diff, ax_BB_debiased_diff = plt.subplots()
    fig_EB_debiased_diff, ax_EB_debiased_diff = plt.subplots()
    fig_BE_debiased_diff, ax_BE_debiased_diff = plt.subplots()

    average_noise_CMB = np.zeros([4, len(bin_centre_lminlmax)])
    # index 0: EE, 1: BB, 2: EB, 3: BE
    array_debiased_diff_model = np.zeros([config.map_sim_pars.n_sim, 4, len(bin_centre_lminlmax)])
    for id_sim in range(config.map_sim_pars.n_sim):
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
            label="Estimated CMB EE (noisy)" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_EE else 1.0,
        )
        ax_BB.plot(
            bin_centre_lminlmax,
            cmb_cls[-1],
            label="Estimated CMB BB (noisy)" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_BB else 1.0,
        )
        ax_EB.plot(
            bin_centre_lminlmax,
            cmb_cls[1],
            label="Estimated CMB EB (noisy)" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
        ax_BE.plot(
            bin_centre_lminlmax,
            cmb_cls[2],
            label="Estimated CMB BE (noisy)" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )

        ax_EE_debiased.plot(
            bin_centre_lminlmax,
            debiased_cmb_cls[0],
            label="Estimated CMB EE noise debiased" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_EE else 1.0,
        )

        ax_BB_debiased.plot(
            bin_centre_lminlmax,
            debiased_cmb_cls[-1],
            label="Estimated CMB BB noise debiased" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_BB else 1.0,
        )

        ax_EB_debiased.plot(
            bin_centre_lminlmax,
            debiased_cmb_cls[1],
            label="Estimated CMB EB noise debiased" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )

        ax_BE_debiased.plot(
            bin_centre_lminlmax,
            debiased_cmb_cls[2],
            label="Estimated CMB BE noise debiased" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )

        diff_debiased_model_EE = debiased_cmb_cls[0] - bined_Cl_cmb_model[1]
        diff_debiased_model_BB = debiased_cmb_cls[-1] - bined_Cl_cmb_model[2]
        diff_debiased_model_EB = debiased_cmb_cls[1] - bined_Cl_cmb_model[4]
        diff_debiased_model_BE = debiased_cmb_cls[2] - bined_Cl_cmb_model[4]
        array_debiased_diff_model[id_sim, 0, :] = diff_debiased_model_EE
        array_debiased_diff_model[id_sim, 1, :] = diff_debiased_model_BB
        array_debiased_diff_model[id_sim, 2, :] = diff_debiased_model_EB
        array_debiased_diff_model[id_sim, 3, :] = diff_debiased_model_BE
        ax_EE_debiased_diff.plot(
            bin_centre_lminlmax,
            diff_debiased_model_EE,
            label="Estimated CMB EE noise debiased - model" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_EE else 1.0,
        )
        ax_BB_debiased_diff.plot(
            bin_centre_lminlmax,
            diff_debiased_model_BB,
            label="Estimated CMB BB noise debiased - model" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,  # if not negative_bins_in_BB else 1.0,
        )
        ax_EB_debiased_diff.plot(
            bin_centre_lminlmax,
            diff_debiased_model_EB,
            label="Estimated CMB EB noise debiased - model" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )
        ax_BE_debiased_diff.plot(
            bin_centre_lminlmax,
            diff_debiased_model_BE,
            label="Estimated CMB BE noise debiased - model" if id_sim == 0 else None,
            linestyle="-",
            color="darkblue",
            alpha=0.2,
        )

        negative_bins = cmb_cls[-1] < 0
        ax_BB.plot(
            bin_centre_lminlmax[negative_bins],
            np.abs(cmb_cls[-1][negative_bins]),
            label="ABS(Estimated CMB BB (noisy))" if id_sim == 0 else None,
            linestyle="--",
            color="green",
            alpha=0.2,
        )
    # WARNING: here we average the noise Nl (already averaged over noise sims) over the different sky sims
    average_noise_CMB /= config.map_sim_pars.n_sim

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
    ax_EB.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[4] + average_noise_CMB[1],
        label="CMB EB model + mean noise",
        color="black",
        linestyle="--",
    )
    ax_BE.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[4] + average_noise_CMB[2],
        label="CMB BE model + mean noise",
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
    ax_EB.plot(
        bin_centre_lminlmax,
        average_noise_CMB[1],
        label="Mean noise EB",
        color="brown",
        linestyle="-",
    )
    ax_BE.plot(
        bin_centre_lminlmax,
        average_noise_CMB[2],
        label="Mean noise BE",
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

    ax_EB_debiased.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[4],
        label="CMB EB model",
        color="black",
        linestyle="--",
    )

    ax_BE_debiased.plot(
        bin_centre_lminlmax,
        bined_Cl_cmb_model[4],
        label="CMB BE model",
        color="black",
        linestyle="--",
    )

    mean_debiased_diff_EE = np.mean(array_debiased_diff_model[:, 0, :], axis=0)
    mean_debiased_diff_BB = np.mean(array_debiased_diff_model[:, 1, :], axis=0)
    mean_debiased_diff_EB = np.mean(array_debiased_diff_model[:, 2, :], axis=0)
    mean_debiased_diff_BE = np.mean(array_debiased_diff_model[:, 3, :], axis=0)
    std_debiased_diff_EE = np.std(array_debiased_diff_model[:, 0, :], axis=0)
    std_debiased_diff_BB = np.std(array_debiased_diff_model[:, 1, :], axis=0)
    std_debiased_diff_EB = np.std(array_debiased_diff_model[:, 2, :], axis=0)
    std_debiased_diff_BE = np.std(array_debiased_diff_model[:, 3, :], axis=0)

    experiments = set(m.exp_tag for m in config.map_sets)
    analysis_mask = np.zeros(hp.nside2npix(config.nside))
    for exp in experiments:
        analysis_mask = np.maximum(analysis_mask, hp.read_map(manager.path_to_analysis_mask(exp)))

    fsky = mask.fsky_dof(analysis_mask)  # effective DOF for error bars (Hivon w2^2/w4)

    cosmic_var_plus_noise_EE = (bined_Cl_cmb_model[1] + average_noise_CMB[0]) * (
        2 / ((2 * bin_centre_lminlmax + 1) * config.map2cl_pars.delta_ell) / fsky
    ) ** 0.5
    cosmic_var_plus_noise_BB = (bined_Cl_cmb_model[2] + average_noise_CMB[-1]) * (
        2 / ((2 * bin_centre_lminlmax + 1) * config.map2cl_pars.delta_ell) / fsky
    ) ** 0.5
    # np.abs: EB/BE can be negative and matplotlib refuses negative yerr
    cosmic_var_plus_noise_EB = np.abs(bined_Cl_cmb_model[4] + average_noise_CMB[1]) * (
        2 / ((2 * bin_centre_lminlmax + 1) * config.map2cl_pars.delta_ell) / fsky
    ) ** 0.5
    cosmic_var_plus_noise_BE = np.abs(bined_Cl_cmb_model[4] + average_noise_CMB[2]) * (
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
        label=r"$\langle$CMB EE noise debiased$\rangle$ - model $\pm (C_{\ell}+\langle N_{\ell}\rangle)\sqrt{\frac{2}{(2l+1)\Delta_{\ell} f_{sky}}}$",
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
        label=r"$\langle$CMB BB noise debiased$\rangle$ - model $\pm (C_{\ell}+\langle N_{\ell}\rangle)\sqrt{\frac{2}{(2l+1)\Delta_{\ell} f_{sky}}}$",
        color="green",
        linestyle="-",
        capsize=3,
    )

    ax_EB_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_EB,
        yerr=std_debiased_diff_EB,
        label="Mean and stddev of CMB EB noise debiased - model",
        color="brown",
        linestyle="-",
        capsize=3,
    )
    ax_EB_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_EB,
        yerr=cosmic_var_plus_noise_EB,
        label=r"$\langle$CMB EB noise debiased$\rangle$ - model $\pm (C_{\ell}+\langle N_{\ell}\rangle)\sqrt{\frac{2}{(2l+1)\Delta_{\ell} f_{sky}}}$",
        color="green",
        linestyle="-",
        capsize=3,
    )

    ax_BE_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_BE,
        yerr=std_debiased_diff_BE,
        label="Mean and stddev of CMB BE noise debiased - model",
        color="brown",
        linestyle="-",
        capsize=3,
    )
    ax_BE_debiased_diff.errorbar(
        bin_centre_lminlmax,
        mean_debiased_diff_BE,
        yerr=cosmic_var_plus_noise_BE,
        label=r"$\langle$CMB BE noise debiased$\rangle$ - model $\pm (C_{\ell}+\langle N_{\ell}\rangle)\sqrt{\frac{2}{(2l+1)\Delta_{\ell} f_{sky}}}$",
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

    ax_EB.set_xlabel(r"$\ell$")
    ax_EB.set_ylabel(r"$|C_{\ell}^{EB}|$")
    ax_EB.legend()
    ax_EB.set_title("CMB EB spectra")
    abs_loglog(ax_EB)
    fig_EB.savefig(plot_dir / "allskysims_CMB_EB_spectra.png")

    ax_BE.set_xlabel(r"$\ell$")
    ax_BE.set_ylabel(r"$|C_{\ell}^{BE}|$")
    ax_BE.legend()
    ax_BE.set_title("CMB BE spectra")
    abs_loglog(ax_BE)
    fig_BE.savefig(plot_dir / "allskysims_CMB_BE_spectra.png")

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

    ax_EB_debiased.set_xlabel(r"$\ell$")
    ax_EB_debiased.set_ylabel(r"$|C_{\ell}^{EB}|$")
    ax_EB_debiased.legend()
    ax_EB_debiased.set_title("CMB EB spectra")
    abs_loglog(ax_EB_debiased)
    fig_EB_debiased.savefig(plot_dir / "allskysims_CMB_EB_debiased_spectra.png")

    ax_BE_debiased.set_xlabel(r"$\ell$")
    ax_BE_debiased.set_ylabel(r"$|C_{\ell}^{BE}|$")
    ax_BE_debiased.legend()
    ax_BE_debiased.set_title("CMB BE spectra")
    abs_loglog(ax_BE_debiased)
    fig_BE_debiased.savefig(plot_dir / "allskysims_CMB_BE_debiased_spectra.png")

    lmax_cosmo = config.cl2r_pars.lmax_cosmo_analysis or config.lmax
    cosmo_mask = bin_centre_lminlmax <= lmax_cosmo
    ylim_EE = 3.0 * np.nanmax(np.abs(cosmic_var_plus_noise_EE[cosmo_mask]))
    ylim_BB = 3.0 * np.nanmax(np.abs(cosmic_var_plus_noise_BB[cosmo_mask]))
    ylim_EB = 3.0 * np.nanmax(np.abs(cosmic_var_plus_noise_EB[cosmo_mask]))
    ylim_BE = 3.0 * np.nanmax(np.abs(cosmic_var_plus_noise_BE[cosmo_mask]))

    for ax, ylim, pol in [
        (ax_EE_debiased_diff, ylim_EE, "EE"),
        (ax_BB_debiased_diff, ylim_BB, "BB"),
        (ax_EB_debiased_diff, ylim_EB, "EB"),
        (ax_BE_debiased_diff, ylim_BE, "BE"),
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
        if pol in ("EE", "BB"):
            ax.set_xscale("log")
            ax.set_ylim(-ylim, ylim)
        else:
            restrict_to_lmax(ax)
            
    fig_EE_debiased_diff.savefig(plot_dir / "allskysims_CMB_EE_debiased_spectra_diff_to_model.png")
    fig_BB_debiased_diff.savefig(plot_dir / "allskysims_CMB_BB_debiased_spectra_diff_to_model.png")
    fig_EB_debiased_diff.savefig(plot_dir / "allskysims_CMB_EB_debiased_spectra_diff_to_model.png")
    fig_BE_debiased_diff.savefig(plot_dir / "allskysims_CMB_BE_debiased_spectra_diff_to_model.png")
    # closing figures
    plt.close(fig_EE)
    plt.close(fig_BB)
    plt.close(fig_EB)
    plt.close(fig_BE)
    plt.close(fig_EE_debiased)
    plt.close(fig_BB_debiased)
    plt.close(fig_EB_debiased)
    plt.close(fig_BE_debiased)
    plt.close(fig_EE_debiased_diff)
    plt.close(fig_BB_debiased_diff)
    plt.close(fig_EB_debiased_diff)
    plt.close(fig_BE_debiased_diff)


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
    else:
        logger.info("Plotting only simulation #0")
        id_sim = 0

    plot_noise_spectra(manager, config, id_sim=id_sim)

    if n_sim_sky != 0:
        logger.info("Plotting all spectra:")
        plot_all_spectra(manager, config)
        plot_all_noise_spectra(manager, config)


if __name__ == "__main__":
    main()