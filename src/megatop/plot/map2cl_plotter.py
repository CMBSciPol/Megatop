import argparse
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np

from megatop import Config, DataManager
from megatop.pipeline.mocker import get_cmb
from megatop.utils import Timer, logger, mask, mock
from megatop.utils.binning import load_nmt_binning
from megatop.utils.plot import plot_all_Cls
from megatop.utils.spectra import (
    compute_auto_cross_cl_from_maps_dict,
    get_common_beam_wpix,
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


def plot_map2cl(manager, id_sim=None):
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    bin_centre_lminlmax = np.load(manager.path_to_binning, allow_pickle=True)["bin_centre_lminlmax"]

    path_all_Cls = manager.get_path_to_spectra_cross_components(id_sim)
    all_Cls = np.load(path_all_Cls, allow_pickle=True)
    plot_all_Cls(
        all_Cls,
        bin_centre_lminlmax,
        plot_dir,
        "component_spectra",
        use_D_ell=False,
        y_axis_label=r"$C_{\ell}$",
    )


def plot_cmb_bias_vs_true(manager, config, id_sim=None):
    """Biais de la compsep sur le CMB : spectre de la carte CMB sortie vs spectre du vrai CMB.

    Le vrai CMB est régénéré comme dans le mocker (même graine, synfast, biréfringence),
    puis beam cible du CMB + fenêtre de pixel + coupure lmax (beam_winpix_correction).
    Les deux cartes passent par exactement le même traitement que map2cl
    (masque binaire, masque d'analyse, workspace NaMaster, beam effectif, purification, binning).
    """
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    # --- cartes ---
    comp_maps = np.load(manager.get_path_to_components_maps(id_sim))          # (n_comp, 2, npix)
    cmb_out = np.array(comp_maps[0], dtype=np.float64)
    cmb_true = get_cmb(manager, config, id_sim=id_sim if id_sim is not None else 0)
    # beam cible du CMB utilisé par la compsep : beam effectif sauvé par compsep.py s'il existe,
    # sinon gaussienne de FWHM cmb_target_fwhm (arcmin). Le vrai CMB est lissé pareil.
    cmb_target_fwhm = 17.0
    tb_path = plot_dir / "target_beam_effective.npy"
    if not config.pre_proc_pars.use_real_beams:
        # sans beam operator : la sortie est au beam commun du préprocessing
        b_cmb = hp.gauss_beam(np.radians(config.pre_proc_pars.common_beam_correction / 60), lmax=config.lmax)
        logger.info(f"[biais CMB] sans beam operator : beam commun {config.pre_proc_pars.common_beam_correction} arcmin")
    elif tb_path.exists():
        b_cmb = np.load(tb_path)[0]
        logger.info(f"[biais CMB] beam cible CMB lu dans {tb_path}")
    else:
        b_cmb = hp.gauss_beam(np.radians(cmb_target_fwhm / 60), lmax=config.lmax)
        logger.info(f"[biais CMB] beam cible CMB gaussien {cmb_target_fwhm} arcmin")
    cmb_true = np.asarray(mock.beam_winpix_correction(config.nside, cmb_true, 0.0, config.lmax))[1:3]  # pixwin + lmax
    z0 = np.zeros_like(cmb_true[0])
    alm_t = hp.map2alm([z0, cmb_true[0], cmb_true[1]], lmax=config.lmax, iter=3, pol=True)
    alm_t = [hp.almxfl(a, b_cmb) for a in alm_t]
    cmb_true = np.array(hp.alm2map(alm_t, config.nside, lmax=config.lmax, pol=True))[1:3]
    beam_cmb = b_cmb * hp.pixwin(config.nside, pol=True, lmax=config.lmax)[1]

    # --- mêmes masques / beam / workspace que map_to_cler.spectra_estimation ---
    experiments = set(m.exp_tag for m in config.map_sets)
    binary_mask = np.zeros(hp.nside2npix(config.nside), dtype=bool)
    for exp in experiments:
        binary_mask |= hp.read_map(manager.path_to_binary_mask(exp)).astype(bool)
    analysis_mask = get_analysis_mask(manager, config)
    # sortie compsep et vrai CMB sont au beam cible x fenêtre de pixel : NaMaster les déconvolue tous les deux
    beam = beam_cmb
    nmt_bins = load_nmt_binning(manager)
    wsp = initialize_nmt_workspace(
        nmt_bins=nmt_bins,
        analysis_mask=analysis_mask,
        beam=beam,
        purify_e=False,
        purify_b=config.map2cl_pars.purify_b,
        n_iter=config.map2cl_pars.n_iter_namaster,
        lmax=config.lmax,
    )

    cmb_out = mask.apply_binary_mask(cmb_out, binary_mask)
    cmb_true = mask.apply_binary_mask(cmb_true, binary_mask)

    rel = np.sqrt(np.sum((cmb_out[:, binary_mask] - cmb_true[:, binary_mask]) ** 2)
                  / np.sum(cmb_true[:, binary_mask] ** 2))
    logger.info(f"[biais CMB] |sortie - vrai| / |vrai| (pixels, masque binaire) = {rel:.3e}")

    # --- erreur au bord du masque vs à l'intérieur (bande d'environ 3 deg) ---
    inner = hp.smoothing(binary_mask.astype(float), fwhm=np.radians(3.0)) > 0.999
    edge = binary_mask & ~inner
    for nom, zone in [("intérieur", binary_mask & inner), ("bord", edge)]:
        e = np.sqrt(np.sum((cmb_out[:, zone] - cmb_true[:, zone]) ** 2) / np.sum(cmb_true[:, zone] ** 2))
        logger.info(f"[biais CMB] erreur pixels {nom} ({int(zone.sum())} pix) = {e:.3e}")
    cls_in = compute_auto_cross_cl_from_maps_dict(
        maps_dict={"Din": (cmb_out - cmb_true) * inner, "Tin": cmb_true},
        analysis_mask=analysis_mask,
        workspace=wsp,
        beam=beam,
        n_iter=config.map2cl_pars.n_iter_namaster,
        lmax=config.lmax,
        purify_b=config.map2cl_pars.purify_b,
        purify_e=False,
    )
    cls_in = limit_namaster_output(
        cls_in, np.load(manager.path_to_binning, allow_pickle=True)["bin_index_lminlmax"]
    )
    logger.info(
        f"[biais CMB] intérieur seul, 3 derniers bins : "
        f"Diff/True EE = {cls_in['DinxDin'][0][-3:] / cls_in['TinxTin'][0][-3:]}, "
        f"BB = {cls_in['DinxDin'][3][-3:] / cls_in['TinxTin'][3][-3:]}"
    )

    # --- spectres : sortie, vrai, et spectre de la différence ---
    cls = compute_auto_cross_cl_from_maps_dict(
        maps_dict={"Out": cmb_out, "True": cmb_true, "Diff": cmb_out - cmb_true},
        analysis_mask=analysis_mask,
        workspace=wsp,
        beam=beam,
        n_iter=config.map2cl_pars.n_iter_namaster,
        lmax=config.lmax,
        purify_b=config.map2cl_pars.purify_b,
        purify_e=False,
    )
    binning = np.load(manager.path_to_binning, allow_pickle=True)
    cls = limit_namaster_output(cls, binning["bin_index_lminlmax"])
    ell = binning["bin_centre_lminlmax"]

    # spin2 x spin2 NaMaster : [EE, EB, BE, BB]
    out_ee, out_bb = cls["OutxOut"][0], cls["OutxOut"][3]
    tru_ee, tru_bb = cls["TruexTrue"][0], cls["TruexTrue"][3]
    dif_ee, dif_bb = cls["DiffxDiff"][0], cls["DiffxDiff"][3]

    logger.info(f"{'ell':>7} {'(Out-True)/True EE':>20} {'(Out-True)/True BB':>20} "
                f"{'Diff/True EE':>14} {'Diff/True BB':>14}")
    for i in range(len(ell)):
        logger.info(f"{ell[i]:7.1f} {(out_ee[i]-tru_ee[i])/tru_ee[i]:20.3e} "
                    f"{(out_bb[i]-tru_bb[i])/tru_bb[i]:20.3e} "
                    f"{dif_ee[i]/tru_ee[i]:14.3e} {dif_bb[i]/tru_bb[i]:14.3e}")

    with plt.rc_context({"text.usetex": False}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for j, (name, o, t, d) in enumerate([("EE", out_ee, tru_ee, dif_ee), ("BB", out_bb, tru_bb, dif_bb)]):
            axes[0, j].loglog(ell, t, "k--", label="vrai CMB")
            axes[0, j].loglog(ell, o, label="CMB sortie compsep")
            axes[0, j].loglog(ell, np.abs(d), label="|spectre de (sortie - vrai)|")
            axes[0, j].set_title(f"CMB {name}  (erreur pixels = {rel:.2e})")
            axes[0, j].legend(fontsize=8)
            axes[1, j].semilogx(ell, (o - t) / t, label=r"$(C_\ell^{\rm sortie} - C_\ell^{\rm vrai}) / C_\ell^{\rm vrai}$")
            axes[1, j].axhline(0, color="k", lw=0.8)
            axes[1, j].set_xlabel(r"$\ell$")
            axes[1, j].legend(fontsize=8)
        axes[0, 0].set_ylabel(r"$C_\ell$")
        axes[1, 0].set_ylabel("biais relatif")
        fig.tight_layout()
        fig.savefig(plot_dir / "cmb_bias_vs_true.png", dpi=150)
        plt.close(fig)
    logger.info(f"[biais CMB] figure : {plot_dir / 'cmb_bias_vs_true.png'}")


def get_true_dust(manager, config, id_sim=None, dust_nu0=150.0):
    """Vraie poussière simulée à la fréquence de référence de la compsep.

    Mêmes appels que mock.generate_map_fgs_pysm (mocker) : pysm3.Sky avec les presets
    poussière du sky_model ('d0', ...), sortie en uK_CMB, puis rotation G -> C par les alm
    jusqu'à config.lmax. d0 n'a pas de tirage aléatoire : la carte est identique à celle du mocker.
    dust_nu0 = 150 GHz : valeur passée à perform_compsep dans parametric_separater.py.

    Sauve la carte (I, Q, U), avant toute fenêtre de pixel ou beam, dans le dossier des
    composantes de la sim : true_dust_<nu0>GHz.npy. Retourne la carte (3, npix).
    """
    from pysm3 import Sky, units

    dust_presets = [s for s in config.map_sim_pars.sky_model if s.startswith("d")]
    logger.info(f"[vraie poussière] pysm {dust_presets} à {dust_nu0:g} GHz, uK_CMB, rotation G -> C")
    sky = Sky(nside=config.nside, preset_strings=dust_presets, output_unit=units.uK_CMB)
    m = sky.get_emission(dust_nu0 * units.GHz).value                          # (3, npix), I Q U
    m = hp.Rotator(coord=["G", "C"]).rotate_map_alms(m, lmax=config.lmax, datapath=mock.HEALPY_DATA_PATH)
    m = np.asarray(m, dtype=np.float64)

    out_dir = manager.get_path_to_components(id_sim)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"true_dust_{dust_nu0:g}GHz.npy"
    np.save(fname, m)
    logger.info(f"[vraie poussière] carte sauvée dans {fname}")
    return m


def plot_dust_bias_vs_true(manager, config, id_sim=None, dust_nu0=150.0):
    """Biais de la compsep sur la poussière, même procédure que plot_cmb_bias_vs_true.

    Vraie poussière à dust_nu0 (get_true_dust), puis fenêtre de pixel + coupure lmax
    (beam_winpix_correction) + beam cible poussière (ligne 1 du spaghetti).
    Sortie et vraie carte : même masque binaire, même masque d'analyse, même workspace NaMaster
    (beam = B_dust x fenêtre de pixel), même purification, même binning.
    """
    plot_dir = manager.path_to_spectra_plots
    plot_dir.mkdir(parents=True, exist_ok=True)

    # --- cartes ---
    comp_maps = np.load(manager.get_path_to_components_maps(id_sim))          # (n_comp, 2, npix)
    dust_out = np.array(comp_maps[1], dtype=np.float64)                      # ordre : cmb, dust, synchrotron
    dust_true = get_true_dust(manager, config, id_sim=id_sim, dust_nu0=dust_nu0)

    # beam cible poussière : ligne 1 du spaghetti, ou beam commun sans beam operator
    tb_path = plot_dir / "target_beam_effective.npy"
    if not config.pre_proc_pars.use_real_beams:
        b_dust = hp.gauss_beam(np.radians(config.pre_proc_pars.common_beam_correction / 60), lmax=config.lmax)
        logger.info(f"[biais dust] sans beam operator : beam commun {config.pre_proc_pars.common_beam_correction} arcmin")
    elif tb_path.exists():
        b_dust = np.load(tb_path)[1][: config.lmax + 1]
        logger.info(f"[biais dust] beam cible poussière lu dans {tb_path}")
    else:
        logger.warning(f"[biais dust] {tb_path} absent : lance d'abord la compsep")
        return
    dust_true = np.asarray(mock.beam_winpix_correction(config.nside, dust_true, 0.0, config.lmax))[1:3]  # pixwin + lmax
    z0 = np.zeros_like(dust_true[0])
    alm_t = hp.map2alm([z0, dust_true[0], dust_true[1]], lmax=config.lmax, iter=3, pol=True)
    alm_t = [hp.almxfl(a, b_dust) for a in alm_t]
    dust_true = np.array(hp.alm2map(alm_t, config.nside, lmax=config.lmax, pol=True))[1:3]
    beam = b_dust * hp.pixwin(config.nside, pol=True, lmax=config.lmax)[1]

    # --- mêmes masques / workspace que pour le CMB ---
    experiments = set(m.exp_tag for m in config.map_sets)
    binary_mask = np.zeros(hp.nside2npix(config.nside), dtype=bool)
    for exp in experiments:
        binary_mask |= hp.read_map(manager.path_to_binary_mask(exp)).astype(bool)
    analysis_mask = get_analysis_mask(manager, config)
    nmt_bins = load_nmt_binning(manager)
    wsp = initialize_nmt_workspace(
        nmt_bins=nmt_bins,
        analysis_mask=analysis_mask,
        beam=beam,
        purify_e=False,
        purify_b=config.map2cl_pars.purify_b,
        n_iter=config.map2cl_pars.n_iter_namaster,
        lmax=config.lmax,
    )

    dust_out = mask.apply_binary_mask(dust_out, binary_mask)
    dust_true = mask.apply_binary_mask(dust_true, binary_mask)

    rel = np.sqrt(np.sum((dust_out[:, binary_mask] - dust_true[:, binary_mask]) ** 2)
                  / np.sum(dust_true[:, binary_mask] ** 2))
    logger.info(f"[biais dust] |sortie - vrai| / |vrai| (pixels, masque binaire) = {rel:.3e}")

    # --- erreur au bord du masque vs à l'intérieur (bande d'environ 3 deg) ---
    inner = hp.smoothing(binary_mask.astype(float), fwhm=np.radians(3.0)) > 0.999
    edge = binary_mask & ~inner
    for nom, zone in [("intérieur", binary_mask & inner), ("bord", edge)]:
        e = np.sqrt(np.sum((dust_out[:, zone] - dust_true[:, zone]) ** 2) / np.sum(dust_true[:, zone] ** 2))
        logger.info(f"[biais dust] erreur pixels {nom} ({int(zone.sum())} pix) = {e:.3e}")

    # --- spectres : sortie, vrai, et spectre de la différence ---
    cls = compute_auto_cross_cl_from_maps_dict(
        maps_dict={"Out": dust_out, "True": dust_true, "Diff": dust_out - dust_true},
        analysis_mask=analysis_mask,
        workspace=wsp,
        beam=beam,
        n_iter=config.map2cl_pars.n_iter_namaster,
        lmax=config.lmax,
        purify_b=config.map2cl_pars.purify_b,
        purify_e=False,
    )
    binning = np.load(manager.path_to_binning, allow_pickle=True)
    cls = limit_namaster_output(cls, binning["bin_index_lminlmax"])
    ell = binning["bin_centre_lminlmax"]

    # spin2 x spin2 NaMaster : [EE, EB, BE, BB]
    out_ee, out_bb = cls["OutxOut"][0], cls["OutxOut"][3]
    tru_ee, tru_bb = cls["TruexTrue"][0], cls["TruexTrue"][3]
    dif_ee, dif_bb = cls["DiffxDiff"][0], cls["DiffxDiff"][3]

    logger.info(f"{'ell':>7} {'(Out-True)/True EE':>20} {'(Out-True)/True BB':>20} "
                f"{'Diff/True EE':>14} {'Diff/True BB':>14}")
    for i in range(len(ell)):
        logger.info(f"{ell[i]:7.1f} {(out_ee[i]-tru_ee[i])/tru_ee[i]:20.3e} "
                    f"{(out_bb[i]-tru_bb[i])/tru_bb[i]:20.3e} "
                    f"{dif_ee[i]/tru_ee[i]:14.3e} {dif_bb[i]/tru_bb[i]:14.3e}")

    with plt.rc_context({"text.usetex": False}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for j, (name, o, t, d) in enumerate([("EE", out_ee, tru_ee, dif_ee), ("BB", out_bb, tru_bb, dif_bb)]):
            axes[0, j].loglog(ell, t, "k--", label="vraie poussière")
            axes[0, j].loglog(ell, o, label="poussière sortie compsep")
            axes[0, j].loglog(ell, np.abs(d), label="|spectre de (sortie - vrai)|")
            axes[0, j].set_title(f"Dust {name} à {dust_nu0:g} GHz  (erreur pixels = {rel:.2e})")
            axes[0, j].legend(fontsize=8)
            axes[1, j].semilogx(ell, (o - t) / t, label=r"$(C_\ell^{\rm sortie} - C_\ell^{\rm vrai}) / C_\ell^{\rm vrai}$")
            axes[1, j].axhline(0, color="k", lw=0.8)
            axes[1, j].set_xlabel(r"$\ell$")
            axes[1, j].legend(fontsize=8)
        axes[0, 0].set_ylabel(r"$C_\ell$ [$\mu K_{\rm CMB}^2$]")
        axes[1, 0].set_ylabel("biais relatif")
        fig.tight_layout()
        fig.savefig(plot_dir / "dust_bias_vs_true.png", dpi=150)
        plt.close(fig)
    logger.info(f"[biais dust] figure : {plot_dir / 'dust_bias_vs_true.png'}")


def plot_noise_theory_vs_measured(manager, config):
    """Bruit théorique des composantes en sortie de compsep vs spectres de bruit mesurés (moyenne des sims).

    Théorie (approximation harmonique, A et N^-1 moyens dans le masque, sauvés par compsep.py) :
        N_c(l) = Omega_pix [F_l^-1]_cc / w_l^2               sans beam cible
        N_c(l) = Omega_pix [F_l^-1]_cc B_c(l)^2 / w_l^2      avec le beam cible effectif
    w_l = fenêtre de pixel, déconvoluée par NaMaster dans map_to_cl (le bruit simulé ne la porte pas).
    """
    plot_dir = manager.path_to_spectra_plots
    th_path = plot_dir / "noise_theory_effective.npy"
    tb_path = plot_dir / "target_beam_effective.npy"
    if not th_path.exists() or not tb_path.exists():
        logger.warning(f"[bruit théorique] {th_path} ou {tb_path} absent : lance d'abord la compsep")
        return
    n_th = np.load(th_path)                       # (n_comp, lmax+1), deja multiplié par Omega_pix
    b_t = np.load(tb_path)                        # (n_comp, lmax+1)
    lmax_t = n_th.shape[1] - 1
    ell_t = np.arange(lmax_t + 1)
    w2 = hp.pixwin(config.nside, pol=True, lmax=lmax_t)[1] ** 2

    meas = None
    mean_path = manager.path_to_mean_noise_spectra_cross_components
    if Path(mean_path).exists():
        meas = np.load(mean_path, allow_pickle=True)
        ell_b = np.load(manager.path_to_binning, allow_pickle=True)["bin_centre_lminlmax"]
    else:
        logger.warning(f"[bruit théorique] spectres de bruit mesurés absents : {mean_path}")

    names = ["CMB", "Dust", "Synch"][: n_th.shape[0]]
    colors = ["k", "C1", "C2"]
    with plt.rc_context({"text.usetex": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for j, (spec, k) in enumerate([("EE", 0), ("BB", 3)]):
            ax = axes[j]
            for i, (nm, col) in enumerate(zip(names, colors)):
                sl = slice(2, None)
                ax.loglog(ell_t[sl], (n_th[i] / w2)[sl], "--", color=col, lw=1, label=f"{nm} théorie sans beam cible")
                ax.loglog(ell_t[sl], (n_th[i] * b_t[i] ** 2 / w2)[sl], "-", color=col, lw=1.5,
                          label=f"{nm} théorie avec beam cible effectif")
                key = f"Noise_{nm}xNoise_{nm}"
                if meas is not None and key in meas:
                    ax.loglog(ell_b, np.abs(meas[key][k]), "o", color=col, ms=3, label=f"{nm} mesuré")
            ax.set_title(f"bruit des composantes, {spec}")
            ax.set_xlabel(r"$\ell$")
            ax.set_xlim(30, lmax_t)
        axes[0].set_ylabel(r"$N_\ell$")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plot_dir / "noise_theory_vs_measured.png", dpi=150)
        plt.close(fig)
    logger.info(f"[bruit théorique] figure : {plot_dir / 'noise_theory_vs_measured.png'}")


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

    logger.info("Plotting map2cl outputs...")
    timer = Timer()
    timer.start("map2cl_plotter")

    n_sim_sky = config.map_sim_pars.n_sim
    if n_sim_sky == 0:
        id_sim = None
    else:
        logger.info("Plotting only simulation #0")
        id_sim = 0

    plot_map2cl(manager, id_sim=id_sim)

    #logger.info("Plotting CMB bias vs true CMB...")
    #plot_cmb_bias_vs_true(manager, config, id_sim=id_sim)

    #logger.info("Plotting dust bias vs true dust...")
    #plot_dust_bias_vs_true(manager, config, id_sim=id_sim, dust_nu0=150.0)

    #logger.info("Plotting theoretical vs measured component noise...")
    #plot_noise_theory_vs_measured(manager, config)

    timer.stop("map2cl_plotter")


if __name__ == "__main__":
    main()