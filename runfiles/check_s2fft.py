"""Vérifie l'installation de s2fft 1.6.0 (+ plugin CUDA) et le correctif en m = 0.
À lancer sur un nœud GPU :  python check_s2fft.py
"""
import importlib.metadata as md
import warnings

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import healpy as hp

# 1. Versions et plugin CUDA
print("s2fft         :", md.version("s2fft"))
for plugin in ("s2fft-cuda12-plugin", "s2fft-cuda13-plugin"):
    try:
        print(f"{plugin}:", md.version(plugin))
    except md.PackageNotFoundError:
        pass
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    from s2fft.utils import healpix_ffts
    from s2fft.transforms import spherical
print("plugin CUDA chargé :", healpix_ffts._s2fft is not None,
      "|", [str(x.message) for x in w if "plugin" in str(x.message)])
print("devices JAX   :", jax.devices())

nside = 64
lmax = 2 * nside
L = lmax + 1
i0 = L - 1                      # colonne m = 0 dans la disposition s2fft
m = np.arange(-L + 1, L)

for method in ("jax", "jax_cuda"):
    print(f"\n=== method = {method} ===")

    # 2. Un seul mode E(l, 0) = 1 : on attend -1 en spin +2 ET en spin -2
    for ell in (8, 16, 32):
        aE = np.zeros(hp.Alm.getsize(lmax), complex)
        aB = np.zeros_like(aE)
        aE[hp.Alm.getidx(lmax, ell, 0)] = 1.0
        q, u = hp.alm2map_spin([aE, aB], nside, 2, lmax)
        f = q + 1j * u
        fp = np.asarray(spherical.forward(f, L, spin=2, nside=nside, sampling="healpix",
                                          method=method, reality=False))
        fn = np.asarray(spherical.forward(np.conj(f), L, spin=-2, nside=nside, sampling="healpix",
                                          method=method, reality=False))
        print(f"l = {ell:3d} : spin+2 = {fp[ell, i0].real:+.4f}  spin-2 = {fn[ell, i0].real:+.4f}"
              "   (attendu : les deux égaux, proches de -1)")

    # 3. Symétrie spin +2 / spin -2 sur une carte aléatoire : doit être ~1e-15
    rng = np.random.default_rng(0)
    q, u = rng.normal(size=(2, 12 * nside**2))
    f = q + 1j * u
    fp = np.asarray(spherical.forward(f, L, spin=2, nside=nside, sampling="healpix",
                                      method=method, reality=False))
    fn = np.asarray(spherical.forward(np.conj(f), L, spin=-2, nside=nside, sampling="healpix",
                                      method=method, reality=False))
    mirror = np.where(m % 2 == 0, 1, -1) * np.conj(fp[:, ::-1])
    print(f"erreur de symétrie relative : {np.abs(fn - mirror).max() / np.abs(fn).max():.1e}"
          "   (attendu : ~1e-15)")

# 4. jax_cuda et jax donnent le même résultat
rng = np.random.default_rng(1)
f = rng.normal(size=12 * nside**2) + 1j * rng.normal(size=12 * nside**2)
a = np.asarray(spherical.forward(f, L, spin=2, nside=nside, sampling="healpix", method="jax"))
b = np.asarray(spherical.forward(f, L, spin=2, nside=nside, sampling="healpix", method="jax_cuda"))
print(f"\njax_cuda vs jax : {np.abs(a - b).max() / np.abs(a).max():.1e}   (attendu : ~1e-15)")