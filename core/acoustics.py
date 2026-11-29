"""Propeller and rotor noise estimates at an observer: tonal (loading) noise by Gutin's theory, broadband vortex
noise by the Schlegel-King-Mull correlation, and A-weighted overall levels.

Gutin (far field, compact source at the effective radius Re = 0.8 R), harmonic m of the blade-passing frequency
f_m = m B n:   p_m,rms = m B Ω / (2√2 π c s) · |T cos θ − Q c / (Ω Re²)| · J_mB(m B Ω Re sin θ / c),
θ measured from the propeller axis ahead of the disc. Thickness noise is left out (it matters near tip Mach 1).
Broadband (Schlegel, King & Mull 1966): SPL = 10 log10(k A_b V0.7⁶ / 10⁻¹⁶) at 300 ft with k = 3.8e-27
(imperial units), peaking at f = St V0.7 / h, St ≈ 0.28. Both are first estimates (±5 dB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import jv

P_REF = 2.0e-5


def spl(p_rms: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(p_rms, 1e-12) / P_REF)


def a_weighting(f: np.ndarray | float) -> np.ndarray | float:
    """A-weighting correction (dB) at frequency ``f`` (Hz), IEC 61672."""
    f = np.maximum(np.asarray(f, float), 1e-3)
    f2 = f * f
    ra = (12194.0 ** 2 * f2 * f2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    return 20.0 * np.log10(ra) + 2.0


def add_levels(levels) -> float:
    levels = np.asarray(levels, float)
    return float(10.0 * np.log10(np.sum(10.0 ** (levels / 10.0)))) if levels.size else -np.inf


@dataclass
class NoiseResult:
    freqs: np.ndarray                    # Hz, tonal harmonics
    tonal_spl: np.ndarray                # dB per harmonic
    broadband_spl: float                 # dB (overall)
    broadband_peak_hz: float
    total_spl: float                     # dB
    total_dba: float                     # dB(A)
    directivity_deg: np.ndarray
    directivity_spl: np.ndarray          # tonal OASPL against observer angle


def _tonal(blades, omega, radius, thrust, torque, s, theta, c, harmonics):
    re = 0.8 * radius
    m = np.arange(1, harmonics + 1)
    mb = m * blades
    p = (mb * omega / (2.0 * math.sqrt(2.0) * math.pi * c * s)
         * np.abs(thrust * math.cos(theta) - torque * c / (omega * re ** 2))
         * np.abs(jv(mb, mb * omega * re * math.sin(theta) / c)))
    return mb * omega / (2.0 * math.pi), spl(p)


def noise(diameter: float, blades: int, rpm: float, thrust: float, torque: float, distance: float,
          angle_deg: float = 90.0, speed: float = 0.0, chord: float | None = None, thickness_ratio: float = 0.1,
          c: float = 340.3, harmonics: int = 10) -> NoiseResult:
    radius = 0.5 * diameter
    omega = rpm * 2.0 * math.pi / 60.0
    s = max(distance, 0.1)
    theta = math.radians(min(max(angle_deg, 0.5), 179.5))
    freqs, tones = _tonal(blades, omega, radius, thrust, torque, s, theta, c, harmonics)
    # broadband (imperial units inside the correlation)
    chord = chord if chord is not None else 0.1 * diameter
    v07 = math.hypot(0.7 * omega * radius, speed)
    blade_area_ft2 = blades * chord * 0.8 * radius / 0.3048 ** 2
    v07_fts = v07 / 0.3048
    bb = 10.0 * math.log10(max(3.8e-27 * blade_area_ft2 * v07_fts ** 6 / 1e-16, 1e-30)) - 20.0 * math.log10(s / 91.44)
    h = thickness_ratio * chord + 0.1 * chord          # projected thickness at a typical blade angle
    f_bb = 0.28 * v07 / max(h, 1e-4)
    total = add_levels(np.append(tones, bb))
    # A-weighting: the broadband spread over octaves around its peak (−3/−6/−9 dB a side)
    octaves = np.array([-3, -2, -1, 0, 1, 2, 3], float)
    bb_bands = bb + np.array([-14.0, -9.0, -5.0, -3.0, -5.0, -9.0, -14.0])
    dba = add_levels(np.concatenate([tones + a_weighting(freqs), bb_bands + a_weighting(f_bb * 2.0 ** octaves)]))
    angles = np.linspace(5.0, 175.0, 69)
    direct = np.array([add_levels(_tonal(blades, omega, radius, thrust, torque, s, math.radians(a), c, harmonics)[1])
                       for a in angles])
    return NoiseResult(freqs, tones, bb, f_bb, total, dba, angles, direct)
