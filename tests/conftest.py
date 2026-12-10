from unittest.mock import MagicMock

import healpy as hp
import numpy as np
import pytest
from pixell import enmap, utils

from megatop.landscapes import CARLandscape
from megatop.utils import mock

_RNG = np.random.default_rng(0)


@pytest.fixture
def car_landscape() -> CARLandscape:
    """Small 10x10 deg CAR patch at 0.5 deg resolution."""
    shape, wcs = enmap.geometry(
        pos=[[-5 * utils.degree, -5 * utils.degree], [5 * utils.degree, 5 * utils.degree]],
        res=0.5 * utils.degree,
        proj="car",
    )
    return CARLandscape(shape, wcs)


class _FakeEmission:
    def __init__(self, arr):
        self.value = arr


class FakeSky:
    """Offline stand-in for `pysm3.Sky` (returns random HEALPix emission)."""

    def __init__(self, nside, preset_strings=None, output_unit=None):
        self.nside = nside

    def get_emission(self, freq, weights=None):
        return _FakeEmission(_RNG.random((3, hp.nside2npix(self.nside))))


@pytest.fixture
def fake_pysm_sky(mocker) -> MagicMock:
    """Replace `pysm3.Sky` with an offline stub.

    The real `Sky` downloads template FITS files from a flaky remote (NERSC
    portal), which makes the foreground tests slow and network-bound. The stub
    returns random HEALPix emission of the right shape so the tests still
    exercise megatop's wrapper (`reproject`/`stack`/landscape handling) without
    any network access. Tests can assert on the returned mock's `call_count` to
    prove the patch actually took effect (otherwise a passing test could be
    silently hitting the network or a local astropy cache).
    """
    return mocker.patch.object(mock, "Sky", side_effect=FakeSky)
