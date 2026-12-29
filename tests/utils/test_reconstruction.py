from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest
from pydantic import ValidationError

import megatop.utils.harmonic as hu
from megatop.config import CompSepConfig
from megatop.landscapes import HealpixLandscape
from megatop.utils import reconstruction as rec
from megatop.utils.beam import gaussian_bl

NSIDE = 32
LMAX = 2 * NSIDE
OUTPUT_BEAM = 120.0
# 4 frequencies x (CMB, dust-like, synchrotron-like), CMB units
A = np.array([[1.0, 0.1, 5.0], [1.0, 0.5, 1.2], [1.0, 1.0, 0.8], [1.0, 4.0, 0.6]])
BLS = np.array([gaussian_bl(fwhm, LMAX)[1] for fwhm in (400.0, 240.0, 150.0, 90.0)])
NL = np.array([4.0, 1.0, 1.0, 9.0])[:, None] * (1 + (30 / np.arange(1, LMAX + 2)) ** 2.5)
OUTPUT_BL = gaussian_bl(OUTPUT_BEAM, LMAX)[1]
ELL = slice(2, None)


def config(mode):
    return SimpleNamespace(
        landscape=HealpixLandscape(NSIDE),
        nside=NSIDE,
        lmax=LMAX,
        parametric_sep_pars=CompSepConfig(reconstruction=mode),
    )


def pixel_W():
    N_inv = np.diag([0.2, 1.0, 1.0, 0.1])
    W = np.linalg.solve(A.T @ N_inv @ A, A.T @ N_inv)
    return np.broadcast_to(W[..., None, None], (3, 4, 2, hp.nside2npix(NSIDE)))


def component_alms(seed=0):
    """E/B alms of the 3 components, shape (3, 2, n_alm)."""
    rng = np.random.default_rng(seed)
    n_alm = hp.Alm.getsize(LMAX)
    alms = rng.standard_normal((3, 2, n_alm)) + 1j * rng.standard_normal((3, 2, n_alm))
    ell, m = hp.Alm.getlm(LMAX)
    alms[..., m == 0] = alms[..., m == 0].real
    alms[..., ell < 2] = 0
    return alms


def observed_alms(comp_alms):
    """(n_freq, TEB, n_alm) alms of the mixed components, each frequency with its own beam."""
    mixed = np.einsum("fc,csa->fsa", A, comp_alms)
    alms = np.array([hu.almxfl(a, bl) for a, bl in zip(mixed, BLS, strict=True)])
    return np.concatenate([np.zeros_like(alms[:, :1]), alms], axis=1)


def cl_ratio(comp_map, cmb_alms):
    """EE and BB of a component map over those of the input CMB."""
    alms = hu.map2alm(comp_map, spin=2, lmax=LMAX, niter=10)
    return np.array(
        [hp.alm2cl(a)[ELL] / hp.alm2cl(b)[ELL] for a, b in zip(alms, cmb_alms, strict=True)]
    )


def test_per_ell_weights_cancel_foregrounds_at_every_ell():
    W = rec.per_ell_weights(A, NL, BLS, OUTPUT_BL)
    response = np.einsum("cfl,fl,fk->lck", W, BLS, A)
    expected = OUTPUT_BL[:, None, None] * np.eye(3)
    np.testing.assert_allclose(response[ELL], expected[ELL], atol=1e-9)
    assert np.all(W[..., :2] == 0)


def test_per_ell_weights_minimize_noise():
    noise = np.einsum("fl,fl->l", rec.per_ell_weights(A, NL, BLS, OUTPUT_BL)[0] ** 2, NL)
    # any other noise spectrum gives valid but suboptimal weights
    other = np.einsum(
        "fl,fl->l", rec.per_ell_weights(A, np.ones_like(NL), BLS, OUTPUT_BL)[0] ** 2, NL
    )
    assert np.all(noise[ELL] < other[ELL])


def test_per_ell_reconstruction_recovers_components():
    comp_alms = component_alms()
    W_ell = rec.per_ell_weights(A, NL, BLS, OUTPUT_BL)
    comp_maps = rec.reconstruct_components(
        config("per_ell_weights"), {"W_ell": W_ell}, observed_alms(comp_alms)
    )
    assert comp_maps.shape == (3, 2, hp.nside2npix(NSIDE))
    for comp_map, alms in zip(comp_maps, comp_alms, strict=True):
        ratio = cl_ratio(comp_map, alms)
        np.testing.assert_allclose(ratio, np.broadcast_to(OUTPUT_BL[ELL] ** 2, ratio.shape), 1e-3)


def test_native_beams_cmb_beam_and_foreground_leakage():
    W = pixel_W()
    beam = rec.native_effective_beam(W, BLS, np.ones(hp.nside2npix(NSIDE)))
    comp_alms = component_alms()

    def cmb_ratio(comp_alms):
        maps = hu.alm2map(observed_alms(comp_alms), spin=[0, 2], nside=NSIDE, lmax=LMAX)
        out = rec.reconstruct_components(config("native_beams"), {"W_maxL": W}, maps)
        return cl_ratio(out[0], comp_alms[0]) / beam[ELL] ** 2

    cmb_only = comp_alms.copy()
    cmb_only[1:] = 0
    np.testing.assert_allclose(cmb_ratio(cmb_only), 1, rtol=1e-3)
    # documented limitation: foregrounds are not cancelled when the beams differ
    assert np.abs(cmb_ratio(comp_alms) - 1).max() > 1e-2


def test_native_effective_beam_equal_beams_and_mask():
    W = np.array(pixel_W())
    mask = np.ones(W.shape[-1])
    mask[:100] = 0
    W[..., :100] = 1e30  # masked pixels must not contribute
    beam = rec.native_effective_beam(W, np.array([BLS[1]] * 4), mask)
    np.testing.assert_allclose(beam, BLS[1])


def test_native_effective_beam_rejects_non_positive_beam():
    W = np.zeros((3, 2, 2, 10))
    W[0, 0], W[0, 1] = 2.0, -1.0  # the negative weight has the smaller beam
    with pytest.raises(ValueError, match="not positive"):
        rec.native_effective_beam(W, BLS[[0, 3]], np.ones(10))


def test_smooth_nl():
    np.testing.assert_allclose(rec.smooth_nl(np.full((2, LMAX + 1), 3.0)), 3.0)
    scatter = NL * np.random.default_rng(1).uniform(0.8, 1.2, NL.shape)
    np.testing.assert_allclose(rec.smooth_nl(scatter)[:, 18:], NL[:, 18:], rtol=0.15)


def test_native_maps_only_lose_pixel_window():
    alms = observed_alms(component_alms())
    maps = hu.alm2map(alms, spin=[0, 2], nside=NSIDE, lmax=LMAX)
    pixwin = hp.pixwin(NSIDE, pol=True, lmax=LMAX)[1]
    _, native = rec.native_maps_and_alms(config("native_beams"), [maps[0]])
    expected = hu.almxfl(alms[0, 1:], 1 / np.where(pixwin > 0, pixwin, 1))
    np.testing.assert_allclose(native[0, 1:], expected, atol=1e-2)


def test_reconstruction_requires_pixel_compsep():
    with pytest.raises(ValidationError, match="use_harmonic_compsep"):
        CompSepConfig(reconstruction="native_beams", use_harmonic_compsep=True)
