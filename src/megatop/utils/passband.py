from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from astropy.table import QTable

from .logger import logger

if TYPE_CHECKING:
    from ..config import Config
    from ..data_manager import DataManager

try:
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

TOPHAT_N_SAMPLES = 101
"""Number of frequencies sampling a top-hat passband (before any resampling)."""

_CENTRE_WARN_TOL = 0.2
"""Warn when the band centre differs from freq_tag by more than this fraction."""

NEGATIVE_WEIGHT_TOL = 1e-3
"""Negative weights integrating to at most this fraction of the positive ones are set to 0."""


def clip_small_negative_weights(frequency, weight, name: str = "") -> np.ndarray:
    """Set negative weights to 0 when they are negligible (measurement noise, as in the
    Planck HFI transmissions); otherwise return the weights unchanged."""
    negative = trapezoid(np.clip(-weight, 0, None), frequency)
    positive = trapezoid(np.clip(weight, 0, None), frequency)
    if not 0 < negative <= NEGATIVE_WEIGHT_TOL * positive:
        return weight
    logger.warning(
        f"Passband {name}: setting {np.sum(weight < 0)} negative weights to 0 "
        f"(they integrate to {negative / positive:.1e} of the positive ones)."
    )
    return np.clip(weight, 0, None)


@dataclass(frozen=True, eq=False)
class PassBand:
    """Sampled passband. Raises a ValueError if it is not usable for integration."""

    frequency: np.ndarray
    """Frequencies in GHz, strictly increasing."""
    weight: np.ndarray
    """Response to a signal in Jy/sr (power units)."""
    name: str = ""
    """Label used in error messages."""

    def __post_init__(self):
        frequency, weight = self.frequency, self.weight
        problems = []
        if frequency.ndim != 1 or frequency.shape != weight.shape:
            problems.append(
                f"frequency and weight must be 1D with the same length, got {frequency.shape} and {weight.shape}"
            )
        elif frequency.size < 2:
            problems.append("at least 2 samples are needed")
        else:
            if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(weight)):
                problems.append("non-finite values")
            if np.any(frequency <= 0):
                problems.append("non-positive frequencies")
            if np.any(np.diff(frequency) <= 0):
                problems.append("frequencies are not strictly increasing")
            if np.any(weight < 0):
                problems.append("negative weights")
            if not problems and trapezoid(weight, frequency) <= 0:
                problems.append("weights integrate to zero")
        if problems:
            msg = f"Invalid passband {self.name}: " + "; ".join(problems) + "."
            raise ValueError(msg)

    @classmethod
    def read(cls, path) -> PassBand:
        """Read a passband IPAC table with columns ``bandpass_frequency`` (GHz) and
        ``bandpass_weight``. Negligible negative weights are set to 0."""
        tab = QTable.read(path, format="ascii.ipac")
        for col in ("bandpass_frequency", "bandpass_weight"):
            if col not in tab.colnames:
                msg = f"Passband file {path} has no '{col}' column (columns: {tab.colnames})."
                raise ValueError(msg)
        frequency = np.array(tab["bandpass_frequency"], dtype=float)
        weight = np.array(tab["bandpass_weight"], dtype=float)
        if np.all(np.isfinite(weight)) and np.any(weight < 0):
            weight = clip_small_negative_weights(frequency, weight, name=str(path))
        return cls(frequency, weight, name=str(path))

    @classmethod
    def tophat(
        cls, freq_centre: float, width: float, n_samples: int = TOPHAT_N_SAMPLES
    ) -> PassBand:
        """Top-hat passband, flat in power units, spanning freq_centre * (1 +- width / 2)."""
        frequency = np.linspace(
            freq_centre * (1 - width / 2), freq_centre * (1 + width / 2), n_samples
        )
        return cls(frequency, np.ones(n_samples), name=f"top-hat at {freq_centre} GHz")

    def trim(self, threshold: float) -> PassBand:
        """Drop the tails where the weight is below threshold * max(weight), keeping one
        sample on each side of the retained range."""
        above = np.nonzero(self.weight > threshold * self.weight.max())[0]
        sl = slice(max(above[0] - 1, 0), above[-1] + 2)
        return replace(self, frequency=self.frequency[sl], weight=self.weight[sl])

    def resample(self, n_samples: int) -> PassBand:
        """Linearly interpolate onto n_samples evenly spaced frequencies spanning the
        original range."""
        frequency = np.linspace(self.frequency[0], self.frequency[-1], n_samples)
        weight = np.interp(frequency, self.frequency, self.weight)
        return replace(self, frequency=frequency, weight=weight)

    @property
    def centre(self) -> float:
        """Power-weighted mean frequency."""
        return trapezoid(self.weight * self.frequency, self.frequency) / trapezoid(
            self.weight, self.frequency
        )


def passband_constructor(config: Config, manager: DataManager, passband_int: bool) -> list:
    """Attach the passband of each map_set as ``map_set.passband``.

    With ``passband_int=False`` it is None, i.e. a single frequency at ``freq_tag``.
    Otherwise it is a top-hat (``passband_tophat_width``) or read from
    ``passband_filename``, then trimmed and resampled if ``passband_pars.n_samples`` is set.
    """
    n_samples = config.passband_pars.n_samples
    trim_threshold = config.passband_pars.trim_threshold
    for map_set in config.map_sets:
        if not passband_int:
            map_set.passband = None
            continue
        if map_set.passband_tophat_width is not None:
            band = PassBand.tophat(map_set.freq_tag, map_set.passband_tophat_width)
        else:
            band = PassBand.read(manager.path_to_passbands / map_set.passband_filename)
        if n_samples is not None:
            band = band.trim(trim_threshold).resample(n_samples)
        if abs(band.centre / map_set.freq_tag - 1) > _CENTRE_WARN_TOL:
            logger.warning(
                f"Passband of map set '{map_set.name}' is centred at {band.centre:.1f} GHz, "
                f"far from freq_tag={map_set.freq_tag} GHz."
            )
        map_set.passband = band
    return config.map_sets


def fgbuster_passband(map_sets: list) -> list:
    """Convert the map_set passbands into fgbuster ``[frequency, weight]`` pairs.

    The weights (response to Jy/sr) are multiplied by the K_CMB -> Jy/sr conversion and
    normalised, so that fgbuster's plain trapezoid of a K_CMB SED gives the band-averaged
    signal in K_CMB, as pysm3 does with ``output_unit=uK_CMB``. The bands may have
    different numbers of samples.
    """
    # imported here because config.py imports this module, and fgbuster is slow to import
    from fgbuster.observation_helpers import _jysr2rj, _rj2cmb

    passbands_norm = []
    for map_set in map_sets:
        frequency = map_set.passband.frequency
        weight = map_set.passband.weight / _jysr2rj(frequency)
        weight /= _rj2cmb(
            frequency
        )  # so now on top of the weight we have the conversion factor from K_CMB to Jy/sr
        weight /= trapezoid(np.nan_to_num(weight, nan=0), frequency * 1e9)
        passbands_norm.append([frequency, np.nan_to_num(weight, nan=0)])
    return passbands_norm
