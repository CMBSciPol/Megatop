import healpy as hp
import numpy as np
import pytest
from pydantic import ValidationError

from megatop import Config, DataManager
from megatop.config import (
    CAMBCosmoPars,
    DataDirsConfig,
    FiducialCMBConfig,
    MapSetConfig,
    OutputDirsConfig,
)
from megatop.utils import beam, preproc

NSIDE = 16
LMAX = 2 * NSIDE
RNG = np.random.default_rng(0)


def make_config(tmp_path, map_sets):
    return Config(
        data_dirs=DataDirsConfig(root=tmp_path),
        output_dirs=OutputDirsConfig(root=tmp_path / "out"),
        fiducial_cmb=FiducialCMBConfig(compute_from_camb=True, camb_cosmo_pars=CAMBCosmoPars()),
        map_sets=map_sets,
    )


def map_set(**kwargs):
    return MapSetConfig(freq_tag=93, exp_tag="SO", nhits_map_path="SO_nominal", **kwargs)


def test_gaussian_bl_matches_healpy():
    bl = beam.gaussian_bl(30.0, LMAX)
    ref = hp.gauss_beam(np.radians(30.0 / 60), lmax=LMAX, pol=True)
    assert bl.shape == (2, LMAX + 1)
    np.testing.assert_allclose(bl[0], ref[:, 0])
    np.testing.assert_allclose(bl[1], ref[:, 1])


def test_load_bl_npz_normalizes_and_uses_key(tmp_path):
    # SO-like file: unnormalized, negative B_l, plus another key
    raw = -1.2e-5 * hp.gauss_beam(np.radians(0.5), lmax=3 * LMAX)
    fname = tmp_path / "beam.npz"
    np.savez(fname, B_l=raw, other=2 * np.abs(raw), lmax=3 * LMAX)
    bl = beam.load_bl(fname, LMAX)
    assert bl.shape == (2, LMAX + 1)
    np.testing.assert_allclose(bl[0], raw[: LMAX + 1] / raw[0])
    np.testing.assert_allclose(bl[1], bl[0])
    np.testing.assert_allclose(beam.load_bl(fname, LMAX, key="other"), bl)


def test_load_bl_text(tmp_path):
    ell = np.arange(LMAX + 1)
    bT = np.exp(-(ell**2) / 1e4)
    bP = np.exp(-(ell**2) / 2e4)
    np.savetxt(tmp_path / "TP.txt", np.array([ell, bT, bP]).T)
    np.savetxt(tmp_path / "T.txt", np.array([ell, 2 * bT]).T)
    bl = beam.load_bl(tmp_path / "TP.txt", LMAX)
    np.testing.assert_allclose(bl, [bT, bP])
    bl = beam.load_bl(tmp_path / "T.txt", LMAX)
    np.testing.assert_allclose(bl, [bT, bT])


def test_load_bl_too_short(tmp_path):
    fname = tmp_path / "beam.npz"
    np.savez(fname, B_l=np.ones(LMAX))
    with pytest.raises(ValueError, match="lmax"):
        beam.load_bl(fname, LMAX)


def test_map_set_requires_beam_or_file():
    with pytest.raises(ValidationError, match="beam_file"):
        map_set()
    assert map_set(beam_file="b.npz").beam is None
    with pytest.raises(ValidationError, match="beams directory"):
        map_set(beam_file="/abs/path/b.npz")


def test_beam_filenames_in_beams_dir(tmp_path):
    cfg = make_config(tmp_path, [map_set(beam=30.0), map_set(beam_file="b.npz")])
    manager = DataManager(cfg)
    assert manager.get_beam_filenames() == [None, manager.path_to_beams / "b.npz"]


def test_get_bls_file_overrides_fwhm(tmp_path):
    (tmp_path / "beams").mkdir()
    raw = hp.gauss_beam(np.radians(20.0 / 60), lmax=LMAX)
    np.savez(tmp_path / "beams" / "b.npz", B_l=raw)
    cfg = make_config(tmp_path, [map_set(beam=30.0), map_set(beam=30.0, beam_file="b.npz")])
    bls = beam.get_bls(cfg, DataManager(cfg), LMAX)
    assert bls.shape == (2, 2, LMAX + 1)
    np.testing.assert_allclose(bls[0], beam.gaussian_bl(30.0, LMAX))
    np.testing.assert_allclose(bls[1], [raw, raw])


def test_get_bls_rejects_non_positive(tmp_path):
    (tmp_path / "beams").mkdir()
    raw = np.ones(LMAX + 1)
    raw[-1] = 0.0
    np.savez(tmp_path / "beams" / "b.npz", B_l=raw)
    cfg = make_config(tmp_path, [map_set(beam_file="b.npz")])
    with pytest.raises(ValueError, match="positive"):
        beam.get_bls(cfg, DataManager(cfg), LMAX)


def test_common_beam_from_file(tmp_path):
    """A beam read from file is swapped for the common Gaussian beam (and the input pixel
    window removed), at fixed nside."""
    ell = np.arange(LMAX + 1)
    g = beam.gaussian_bl(40.0, LMAX)
    np.savetxt(tmp_path / "g.txt", np.array([ell, g[0], g[1]]).T)
    m = RNG.standard_normal((3, hp.nside2npix(NSIDE)))
    out = preproc.common_beam_and_nside(
        NSIDE, 60.0, [beam.load_bl(tmp_path / "g.txt", LMAX)], [m], LMAX
    )
    alm = hp.map2alm(m, lmax=LMAX, iter=3)
    ratio = hp.gauss_beam(np.radians(1.0), lmax=LMAX, pol=True) / hp.gauss_beam(
        np.radians(40.0 / 60), lmax=LMAX, pol=True
    )
    wpix = hp.pixwin(NSIDE, pol=True, lmax=LMAX)
    wpix[1][:2] = 1.0
    for i in range(3):
        alm[i] = hp.almxfl(alm[i], ratio[:, min(i, 1)] / wpix[min(i, 1)])
    expected = hp.alm2map(alm, NSIDE, lmax=LMAX)
    np.testing.assert_allclose(out[0], expected, atol=1e-8)


def test_common_beam_narrower_warns(caplog):
    m = RNG.standard_normal((3, hp.nside2npix(NSIDE)))
    preproc.common_beam_and_nside(NSIDE, 20.0, [beam.gaussian_bl(60.0, LMAX)], [m], LMAX)
    assert "narrower" in caplog.text
