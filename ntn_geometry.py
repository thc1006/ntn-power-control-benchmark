#!/usr/bin/env python3
"""
SGP4-derived LEO pass geometry for the NTN power-control environment.

Generates REAL satellite-pass trajectories (elevation, slant range, Doppler) by
propagating cached CelesTrak TLEs (Starlink ~550 km, OneWeb ~1200 km) with SGP4,
then caches a library of passes the environment samples at episode reset. This
replaces the parabolic toy geometry so the paper's "SGP4-derived elevation, slant
range, and Doppler" is literally true.

Self-contained (numpy + sgp4 only); coordinate transforms follow Vallado and were
validated against an independent SGP4 propagator.

Each stored pass is resampled to a fixed number of points so an episode traverses a
full rise->peak->set pass; the library is binned by altitude (orbit shell) and
max-elevation (geometry regime) to support domain randomization / OOS (C3).

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
from sgp4.api import Satrec, jday

C_KM_S = 299_792.458
RE_KM = 6378.137
EARTH_ROT_RAD_S = 7.2921150e-5

# Held-out pass split: a deterministic, process-stable 75/25 partition of the pass library so
# the agent is trained ONLY on 'train' passes and evaluated ONLY on 'test' passes it never saw
# (a true generalization test, not in-distribution). SPLIT_SEED fixes the partition.
SPLIT_SEED = 20260701
TEST_FRAC = 0.25

_TLE_CACHE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "tle",
)
_DEFAULT_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ntn_pass_library.npz")

# Default ground station (Taipei) -- a single cell; max-elevation variety comes from
# different satellites/passes, not from moving the station.
GS_LAT, GS_LON = 25.0330, 121.5654


# ---------------------------------------------------------------------------
# Coordinate transforms (Vallado; ECI -> ECEF -> topocentric)
# ---------------------------------------------------------------------------
def _gmst_rad(dt: datetime) -> float:
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
    T = (jd - 2451545.0 + fr) / 36525.0
    gmst_sec = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * T + 0.093104 * T**2 - 6.2e-6 * T**3
    return np.deg2rad(gmst_sec / 240.0) % (2 * np.pi)


def _eci_to_ecef(vec: np.ndarray, gmst: float) -> np.ndarray:
    c, s = np.cos(gmst), np.sin(gmst)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ vec


def _geodetic_to_ecef(lat: float, lon: float, alt_km: float = 0.0) -> np.ndarray:
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    f = 1.0 / 298.257223563
    e2 = 2 * f - f * f
    n = RE_KM / np.sqrt(1 - e2 * np.sin(la) ** 2)
    return np.array([
        (n + alt_km) * np.cos(la) * np.cos(lo),
        (n + alt_km) * np.cos(la) * np.sin(lo),
        (n * (1 - e2) + alt_km) * np.sin(la),
    ])


def _elevation_slant(sat_ecef: np.ndarray, obs_ecef: np.ndarray, lat: float, lon: float) -> Tuple[float, float]:
    rng = sat_ecef - obs_ecef
    d = float(np.linalg.norm(rng))
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    sl, cl, so, co = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
    rot = np.array([[sl * co, sl * so, -cl], [-so, co, 0.0], [cl * co, cl * so, sl]])
    z = (rot @ rng)[2]
    return float(np.rad2deg(np.arcsin(np.clip(z / d, -1.0, 1.0)))), d


def _doppler_hz(sat_ecef: np.ndarray, sat_vel_ecef: np.ndarray, obs_ecef: np.ndarray, fc_hz: float) -> float:
    rng = sat_ecef - obs_ecef
    d = np.linalg.norm(rng)
    u = rng / d
    range_rate = float(np.dot(sat_vel_ecef, u))   # +ve = receding
    return -(range_rate / C_KM_S) * fc_hz          # +ve = approaching


def _propagate(sat: Satrec, dt: datetime):
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
    err, r, v = sat.sgp4(jd, fr)
    if err != 0:
        return None, None
    return np.array(r), np.array(v)


# ---------------------------------------------------------------------------
# Pass extraction
# ---------------------------------------------------------------------------
def _resample(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == n:
        return arr.astype(np.float64)
    x = np.linspace(0.0, 1.0, len(arr))
    return np.interp(np.linspace(0.0, 1.0, n), x, arr)


def extract_passes(line1: str, line2: str, lat: float, lon: float, t0: datetime,
                   hours: float = 8.0, min_elev_deg: float = 10.0, fc_hz: float = 2.0e9,
                   n_resample: int = 300) -> List[Dict]:
    """Find visible passes for one satellite and return resampled (elev, slant, doppler)."""
    sat = Satrec.twoline2rv(line1, line2)
    obs = _geodetic_to_ecef(lat, lon, 0.0)

    # Coarse scan (15 s) to locate visibility windows.
    windows: List[Tuple[datetime, datetime]] = []
    t, end, cur = t0, t0 + timedelta(hours=hours), None
    while t < end:
        r, _ = _propagate(sat, t)
        if r is not None:
            el, _ = _elevation_slant(_eci_to_ecef(r, _gmst_rad(t)), obs, lat, lon)
            if el >= min_elev_deg:
                cur = [t, t] if cur is None else [cur[0], t]
            elif cur is not None:
                windows.append((cur[0], cur[1]))
                cur = None
        t += timedelta(seconds=15)
    if cur is not None:
        windows.append((cur[0], cur[1]))

    # Fine-sample each window at 1 s, resample to n_resample points.
    passes = []
    for (ts, te) in windows:
        ts -= timedelta(seconds=15)
        te += timedelta(seconds=15)
        els, slants, dopp = [], [], []
        t = ts
        while t <= te:
            r, v = _propagate(sat, t)
            if r is not None:
                g = _gmst_rad(t)
                rec, vec = _eci_to_ecef(r, g), _eci_to_ecef(v, g)
                el, d = _elevation_slant(rec, obs, lat, lon)
                els.append(max(el, 0.0))
                slants.append(d)
                dopp.append(_doppler_hz(rec, vec, obs, fc_hz))
            t += timedelta(seconds=1)
        if len(els) < 30:
            continue
        els = np.asarray(els)
        passes.append({
            "elev": _resample(els, n_resample),
            "slant": _resample(np.asarray(slants), n_resample),
            "dopp": _resample(np.asarray(dopp), n_resample),
            "max_elev": float(els.max()),
            "duration_s": int(len(els)),
        })
    return passes


def _load_tles(constellation: str, limit: int) -> List[Tuple[str, str, float]]:
    """Return (line1, line2, mean_alt_km) for up to `limit` satellites of a constellation."""
    path = os.path.join(_TLE_CACHE, f"{constellation}.json")
    data = json.load(open(path))["tles"][:limit]
    out = []
    for e in data:
        sat = Satrec.twoline2rv(e["line1"], e["line2"])
        # mean altitude from semi-major axis: a = (mu / n^2)^(1/3), n = no_kozai (rad/min)
        n_rad_s = sat.no_kozai / 60.0
        a_km = (398600.4418 / (n_rad_s ** 2)) ** (1.0 / 3.0)
        out.append((e["line1"], e["line2"], a_km - RE_KM))
    return out


def build_pass_library(out_path: str = _DEFAULT_LIB, n_sats_per_shell: int = 160,
                       hours: float = 8.0, n_resample: int = 300, seed: int = 20260630) -> Dict:
    """Scan cached TLEs, collect real passes, bin by orbit shell + max-elevation, cache to npz."""
    t0 = datetime(2026, 6, 30, 0, 0, 0)
    elev_all, slant_all, dopp_all, maxel_all, alt_all = [], [], [], [], []
    for constellation in ("starlink", "oneweb"):
        sats = _load_tles(constellation, n_sats_per_shell)
        for (l1, l2, alt_km) in sats:
            for p in extract_passes(l1, l2, GS_LAT, GS_LON, t0, hours=hours, n_resample=n_resample):
                elev_all.append(p["elev"]); slant_all.append(p["slant"]); dopp_all.append(p["dopp"])
                maxel_all.append(p["max_elev"]); alt_all.append(alt_km)
    elev = np.asarray(elev_all); slant = np.asarray(slant_all); dopp = np.asarray(dopp_all)
    maxel = np.asarray(maxel_all); alt = np.asarray(alt_all)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, elev=elev, slant=slant, dopp=dopp, max_elev=maxel, alt=alt,
                        n_resample=n_resample)
    return {"n_passes": int(len(maxel)), "alt_range": (float(alt.min()), float(alt.max())),
            "maxel_range": (float(maxel.min()), float(maxel.max())), "path": out_path}


# ---------------------------------------------------------------------------
# Runtime: a sampled real pass with the same interface as PassGeometry
# ---------------------------------------------------------------------------
@dataclass
class RealPass:
    elev: np.ndarray      # (N,) degrees
    slant: np.ndarray     # (N,) km
    dopp: np.ndarray      # (N,) Hz (at the library carrier; scaled to fc in state_at)
    max_elevation_deg: float
    sat_altitude_km: float
    lib_fc_hz: float = 2.0e9
    n_steps: int = 300
    pass_index: int = -1      # library index = the DISTINCT-geometry id (-1 = unknown / ad-hoc)

    def __post_init__(self):
        self.n_steps = int(len(self.elev))

    def elevation_at(self, step: int) -> float:
        return float(self.elev[int(np.clip(step, 0, self.n_steps - 1))])

    def state_at(self, step: int, carrier_freq_hz: float) -> Dict[str, float]:
        i = int(np.clip(step, 0, self.n_steps - 1))
        return {
            "elevation_deg": float(self.elev[i]),
            "slant_range_km": float(self.slant[i]),
            "doppler_shift_hz": float(self.dopp[i] * (carrier_freq_hz / self.lib_fc_hz)),
            "sat_altitude_km": float(self.sat_altitude_km),
        }


class SGP4PassLibrary:
    """Loads the cached pass library and samples real passes by orbit/elevation regime."""

    def __init__(self, path: str = _DEFAULT_LIB, lib_fc_hz: float = 2.0e9):
        if not os.path.exists(path):
            info = build_pass_library(path)
            print(f"[ntn_geometry] built pass library: {info}")
        z = np.load(path)
        self.elev, self.slant, self.dopp = z["elev"], z["slant"], z["dopp"]
        self.max_elev, self.alt = z["max_elev"], z["alt"]
        self.lib_fc_hz = lib_fc_hz
        self.n_passes = len(self.max_elev)
        # Deterministic, process-stable 75/25 held-out partition (see SPLIT_SEED/TEST_FRAC).
        _srng = np.random.default_rng(SPLIT_SEED)
        perm = _srng.permutation(self.n_passes)
        n_test = max(1, int(round(TEST_FRAC * self.n_passes)))
        self.is_test = np.zeros(self.n_passes, dtype=bool)
        self.is_test[perm[:n_test]] = True

    def pool_indices(self, sat_altitude_km: float, max_elevation_deg: float,
                     split: Optional[str] = None) -> np.ndarray:
        """Deterministic pool of library pass indices for a regime+split -- the EXACT set sample()
        draws from. Enumerating this pool gives the DISTINCT held-out geometries, which is the
        correct clustering unit for statistics (fading-seed rollouts merely duplicate geometry)."""
        shell = self.alt < 800.0 if sat_altitude_km < 800.0 else self.alt >= 800.0
        idx = np.where(shell)[0]
        if len(idx) == 0:
            idx = np.arange(self.n_passes)
        if split == "train":
            sub = idx[~self.is_test[idx]]
            if len(sub) == 0:
                raise ValueError(f"no held-out 'train' pass in this shell (alt~{sat_altitude_km} km); "
                                 "refusing to silently fall back to the full set (would leak test passes)")
            idx = sub
        elif split == "test":
            sub = idx[self.is_test[idx]]
            if len(sub) == 0:
                raise ValueError(f"no held-out 'test' pass in this shell (alt~{sat_altitude_km} km); "
                                 "refusing to silently fall back to the full set (would leak train passes)")
            idx = sub
        # Prefer passes near the requested max-elevation (within +/-12 deg), else the nearest 32.
        near = idx[np.abs(self.max_elev[idx] - max_elevation_deg) <= 12.0]
        return near if len(near) > 0 else idx[np.argsort(np.abs(self.max_elev[idx] - max_elevation_deg))[:32]]

    def pass_by_index(self, j: int) -> RealPass:
        """Build the RealPass for a SPECIFIC library index (deterministic geometry) so statistics
        can evaluate every distinct held-out pass exactly and cluster over geometry."""
        j = int(j)
        return RealPass(self.elev[j], self.slant[j], self.dopp[j],
                        float(self.max_elev[j]), float(self.alt[j]), self.lib_fc_hz, pass_index=j)

    def sample(self, rng: np.random.Generator, sat_altitude_km: float, max_elevation_deg: float,
               split: Optional[str] = None) -> RealPass:
        # Filter by orbit shell (low ~550 vs high ~1200) -> held-out split -> near requested
        # max-elevation (see pool_indices), then pick one pass uniformly. split='train'/'test'
        # restricts to disjoint sets so the agent is never evaluated on a pass it trained on.
        pool = self.pool_indices(sat_altitude_km, max_elevation_deg, split)
        return self.pass_by_index(int(pool[rng.integers(0, len(pool))]))


if __name__ == "__main__":
    info = build_pass_library()
    print("Pass library:", info)
    lib = SGP4PassLibrary()
    rng = np.random.default_rng(0)
    for alt, el in [(550, 40), (550, 80), (1200, 30)]:
        p = lib.sample(rng, alt, el)
        s0 = p.state_at(0, 2e9); sp = p.state_at(p.n_steps // 2, 2e9)
        print(f"  req alt={alt} el={el} -> pass max_elev={p.max_elevation_deg:.1f} alt={p.sat_altitude_km:.0f}km "
              f"N={p.n_steps} | mid: el={sp['elevation_deg']:.1f} slant={sp['slant_range_km']:.0f}km "
              f"dopp={sp['doppler_shift_hz']/1e3:.1f}kHz")
