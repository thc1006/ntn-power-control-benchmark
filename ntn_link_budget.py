#!/usr/bin/env python3
"""
NTN Causal Link-Budget Physics (LEO S-band)
===========================================

Self-contained, numpy-only physics kernel that makes RIC power/PRB/MCS control
CAUSAL: the agent's action (tx_power, PRB allocation, MCS) drives the channel and
the resulting KPIs through a physically-grounded chain:

    geometry (elevation / slant-range / Doppler over a LEO pass)
        -> TR-38.811 link budget  PL(d, f) + atmos + shadowing
        -> per-PRB SINR (total tx power spread over allocated PRBs)
        -> CQI / BLER / spectral efficiency (3GPP-style MCS curve, Shannon-capped)
        -> throughput, latency
        -> SLA violation (SINR < gamma_th OR throughput < T_min OR BLER > beta_max)

Design intent (why this module exists)
--------------------------------------
`drl_trainer.py::RICEnvironment._generate_simulated_state()` sampled every KPI from
`np.random.uniform`, independent of the action -> the agent could not influence the
reward, so any control result on it was invalid. This module supplies the missing
action->state coupling. It is shared by the RL environment AND the pre-registered
analytic baselines (OLPC, max-power) so all policies are scored on identical physics.

The link-budget formulas (Friis FSPL constant, TR-38.821 slant range, geometric
Doppler, ITU-R rain) were validated in a separate RSRP-only environment and are
extended here into the full SINR->CQI->BLER->throughput QoS chain.

References
----------
- 3GPP TR 38.811  : Study on NR to support NTN (channel model, shadow fading).
- 3GPP TR 38.821  : Solutions for NR to support NTN (geometry, antenna gains).
- 3GPP TS 38.214  : Physical layer procedures for data (CQI/MCS tables).
- ITU-R P.618-13  : Earth-space propagation / rain attenuation.
- Friis transmission equation (free-space path loss).

Units: dBm for power, dB for gains/losses, km for distance, Hz for frequency,
Mbps for throughput, ms for latency. All formulas are closed-form and cheap so the
environment is CPU-light and vectorizes across cores.

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
SPEED_OF_LIGHT_M_S = 299_792_458.0
SPEED_OF_LIGHT_KM_S = 299_792.458
EARTH_RADIUS_KM = 6378.137         # WGS84 equatorial radius
BOLTZMANN_DBW_HZ_K = -228.6        # 10*log10(k), k=1.380649e-23 J/K  (dBW/Hz/K)


# ---------------------------------------------------------------------------
# 3GPP-style CQI / MCS link-adaptation table
# ---------------------------------------------------------------------------
# Spectral efficiency (bits/s/Hz) per CQI index, from 3GPP TS 38.214 Table 5.2.2.1-3
# (CQI table 1, 64QAM). Index 0 = out-of-range (no transmission).
_CQI_SPECTRAL_EFF = np.array([
    0.0,      # 0  out of range
    0.1523,   # 1  QPSK
    0.2344,   # 2  QPSK
    0.3770,   # 3  QPSK
    0.6016,   # 4  QPSK
    0.8770,   # 5  QPSK
    1.1758,   # 6  QPSK
    1.4766,   # 7  16QAM
    1.9141,   # 8  16QAM
    2.4063,   # 9  16QAM
    2.7305,   # 10 64QAM
    3.3223,   # 11 64QAM
    3.9023,   # 12 64QAM
    4.5234,   # 13 64QAM
    5.1152,   # 14 64QAM
    5.5547,   # 15 64QAM
], dtype=np.float64)

# Approximate SINR (dB) at which each CQI achieves ~10% BLER target.
# Standard link-level mapping (e.g. from 3GPP AWGN link curves); used both for the
# CQI selection threshold and as the BLER curve centre for a chosen MCS.
_CQI_SINR_THRESHOLD_DB = np.array([
    -np.inf,  # 0
    -6.7,     # 1
    -4.7,     # 2
    -2.3,     # 3
    0.2,      # 4
    2.4,      # 5
    4.3,      # 6
    5.9,      # 7
    8.1,      # 8
    10.3,     # 9
    11.7,     # 10
    14.1,     # 11
    16.3,     # 12
    18.7,     # 13
    21.0,     # 14
    22.7,     # 15
], dtype=np.float64)

# The action exposes MCS in [0, 28]; map that index linearly onto the 0..15 CQI
# scale so a chosen MCS implies a target spectral efficiency + required SINR.
MCS_MAX = 28


def mcs_to_cqi(mcs: float) -> int:
    """Map a 0..28 MCS index onto a 0..15 CQI index (link-adaptation choice)."""
    cqi = int(round(float(np.clip(mcs, 0, MCS_MAX)) / MCS_MAX * 15.0))
    return int(np.clip(cqi, 0, 15))


def spectral_efficiency_for_cqi(cqi: int) -> float:
    """Nominal spectral efficiency (bits/s/Hz) for a CQI index."""
    return float(_CQI_SPECTRAL_EFF[int(np.clip(cqi, 0, 15))])


def cqi_from_sinr(sinr_db: float) -> int:
    """Highest CQI whose ~10%-BLER SINR threshold is met by the measured SINR.

    This is the channel-implied CQI report (what the UE *could* support), distinct
    from the MCS the agent *chooses*. Used to populate the observation.
    """
    idx = 0
    for cqi in range(1, 16):
        if sinr_db >= _CQI_SINR_THRESHOLD_DB[cqi]:
            idx = cqi
        else:
            break
    return idx


def bler_for_mcs(sinr_db: float, cqi_choice: int, steepness: float = 1.0) -> float:
    """Block error rate for transmitting at the spectral efficiency of ``cqi_choice``
    over a link with measured ``sinr_db``.

    Logistic link curve centred ~1 dB below the CQI's 10%-BLER threshold:
      - SINR well above threshold  -> BLER ~ 0   (MCS well supported)
      - SINR at threshold          -> BLER ~ 0.1
      - SINR well below threshold   -> BLER -> 1  (MCS too aggressive -> NACKs)
    CQI 0 (no transmission) yields BLER = 1.
    """
    cqi_choice = int(np.clip(cqi_choice, 0, 15))
    if cqi_choice == 0:
        return 1.0
    threshold_db = _CQI_SINR_THRESHOLD_DB[cqi_choice]
    # Centre the logistic so BLER(threshold) == 0.10 EXACTLY: with steepness=1,
    # BLER = 1/(1+exp(ln 9)) = 0.10 at margin = ln(9) = 2.1972 (note:
    # the previous offset 1.1 gave 0.25, biasing every BLER/throughput/SLA number).
    centre = threshold_db - 2.1972
    margin = sinr_db - centre
    bler = 1.0 / (1.0 + np.exp(steepness * margin))
    return float(np.clip(bler, 1e-6, 1.0))


# ---------------------------------------------------------------------------
# Geometry: closed-form LEO pass
# ---------------------------------------------------------------------------
def slant_range_km(elevation_deg: float, sat_altitude_km: float) -> float:
    """Slant range from elevation angle (3GPP TR 38.821 spherical-earth geometry).

        d = sqrt((Re + h)^2 - (Re cos(el))^2) - Re sin(el)
    """
    el = np.radians(np.clip(elevation_deg, 0.0, 90.0))
    re = EARTH_RADIUS_KM
    h = sat_altitude_km
    return float(np.sqrt((re + h) ** 2 - (re * np.cos(el)) ** 2) - re * np.sin(el))


def doppler_shift_hz(
    elevation_deg: float,
    sat_altitude_km: float,
    sat_velocity_km_s: float,
    carrier_freq_hz: float,
    receding: bool,
) -> float:
    """Geometric LEO Doppler shift (Hz).

        v_radial = v_sat * Re * cos(el) / (Re + h)
        f_d      = (v_radial / c) * f_c
    Sign: positive while the satellite is approaching, negative while receding.
    """
    el = np.radians(np.clip(elevation_deg, 0.0, 90.0))
    v_radial = sat_velocity_km_s * EARTH_RADIUS_KM * np.cos(el) / (EARTH_RADIUS_KM + sat_altitude_km)
    fd = (v_radial / SPEED_OF_LIGHT_KM_S) * carrier_freq_hz
    return float(-fd if receding else fd)


def orbital_velocity_km_s(sat_altitude_km: float) -> float:
    """Circular-orbit speed v = sqrt(mu / (Re + h)). mu = 398600.4418 km^3/s^2."""
    mu = 398_600.4418
    return float(np.sqrt(mu / (EARTH_RADIUS_KM + sat_altitude_km)))


@dataclass
class PassGeometry:
    """A closed-form LEO overhead pass parametrised by max elevation + altitude.

    Elevation follows a smooth parabola peaking at mid-pass (matches the toy model);
    slant range / Doppler are then exact
    closed-form functions of the instantaneous elevation.
    """
    max_elevation_deg: float = 60.0
    min_elevation_deg: float = 10.0
    sat_altitude_km: float = 550.0
    n_steps: int = 300

    sat_velocity_km_s: float = field(init=False)

    def __post_init__(self):
        self.sat_velocity_km_s = orbital_velocity_km_s(self.sat_altitude_km)

    def elevation_at(self, step: int) -> float:
        """Parabolic elevation trajectory, peak at mid-pass, floored at min elevation."""
        frac = step / max(1, self.n_steps - 1)          # 0 -> 1 across the pass
        shape = 1.0 - 4.0 * (frac - 0.5) ** 2            # 0 at ends, 1 at centre
        el = self.min_elevation_deg + (self.max_elevation_deg - self.min_elevation_deg) * shape
        return float(np.clip(el, 0.0, 90.0))

    def state_at(self, step: int, carrier_freq_hz: float) -> Dict[str, float]:
        el = self.elevation_at(step)
        d = slant_range_km(el, self.sat_altitude_km)
        receding = (step / max(1, self.n_steps - 1)) > 0.5
        fd = doppler_shift_hz(el, self.sat_altitude_km, self.sat_velocity_km_s, carrier_freq_hz, receding)
        return {
            "elevation_deg": el,
            "slant_range_km": d,
            "doppler_shift_hz": fd,
            "sat_altitude_km": self.sat_altitude_km,
        }


# ---------------------------------------------------------------------------
# Link budget + KPI mapping
# ---------------------------------------------------------------------------
@dataclass
class LinkBudgetConfig:
    """S-band LEO NTN UPLINK link-budget parameters, calibrated to 3GPP TR 38.821.

    Framing (decided from TR 38.821 Table 6.1.1.1-3): the controlled transmitter is
    a HANDHELD UE on the UPLINK -- max 23 dBm = 200 mW, 0 dBi antenna, so EIRP = Tx
    power. The satellite is the receiver, characterized by G/T (TR 38.821
    Table 6.1.1.1-1, Set-1 LEO S-band = 1.1 dB/K). Per-PRB SINR is computed so that
    concentrating the fixed UE power into fewer PRBs raises SINR (the PRB lever),
    while spreading it lowers SINR. Calibration: the bare link budget (G/T=1.1 dB/K,
    C/I cap disabled) reproduces the TR 38.821 reference zenith/max-power SINR of
    ~+14.6 dB; the as-coded experimental default (G/T=6.5 dB/K + 18 dB C/I cap) gives
    a ~+15.9 dB zenith ceiling.
    """
    carrier_freq_hz: float = 2.0e9             # S-band (TR 38.821 Table 6.1.3.2-1)
    prb_bandwidth_hz: float = 180_000.0        # 12 subcarriers x 15 kHz SCS
    n_prb_total: int = 106                     # max allocatable PRBs (action upper bound)
    ue_antenna_gain_dbi: float = 0.0           # handheld element (TR 38.821 T6.1.1.1-3)
    sat_gt_dbk: float = 6.5                     # advanced LEO S-band payload G/T (forward-looking; see note).
                                                # 1.1 dB/K = conservative Rel-16 Set-1 value, used in a sensitivity ablation.
    sat_rx_gain_dbi: float = 30.0              # satellite Rx antenna gain, Set-1 LEO (T6.1.1.1-1)
    atmospheric_loss_db: float = 0.1           # gaseous absorption @2 GHz, ~30deg (T6.1.3.3-1)
    scintillation_loss_db: float = 2.2         # ionospheric, 2 GHz (T6.1.3.2-1 Note 1)
    shadow_fading_sigma_db: float = 4.0        # urban LOS shadow fading (TR 38.811 T6.6.2-2)
    shadow_fading_corr: float = 0.95           # AR(1) temporal correlation of shadow fading per step
    doppler_residual_frac: float = 0.02        # residual Doppler after feeder-link CFO pre-compensation (3GPP TR 38.821)
    max_harq_tx: int = 4                        # max HARQ transmissions (NR default); residual BLER = first_tx^max_harq_tx
    interference_ci_db: Optional[float] = 18.0  # aggregate co-channel C/I cap [dB] (inter-beam); None = noise-limited
    # ITU-R P.838-3 rain coefficients at 2 GHz (rain is near-zero at S-band).
    rain_k: float = 0.0001
    rain_alpha: float = 1.0
    # DEFAULT is the forward-looking 6.5 dB/K (a modern LEO S-band payload G/T of ~6-8 dB/K
    # is defensible; GEO Set-1 already uses 19 dB/K). The conservative Rel-16 Set-1 value
    # 1.1 dB/K (~5.4 dB harsher) is swept in the G/T sensitivity ablation, NOT the default.


def free_space_path_loss_db(slant_range_km_: float, carrier_freq_hz: float) -> float:
    """Friis free-space path loss (dB).  FSPL = 20log10(d_m) + 20log10(f) - 147.55."""
    d_m = max(1.0, slant_range_km_ * 1000.0)
    return float(20.0 * np.log10(d_m) + 20.0 * np.log10(carrier_freq_hz) - 147.55)


def rain_attenuation_db(rain_rate_mm_h: float, elevation_deg: float, cfg: LinkBudgetConfig) -> float:
    """Simplified ITU-R P.618 rain attenuation (effectively ~0 at S-band)."""
    if rain_rate_mm_h <= 0.0:
        return 0.0
    el = np.radians(max(1.0, elevation_deg))
    eff_path_km = 5.0 / np.sin(el)
    specific = cfg.rain_k * (rain_rate_mm_h ** cfg.rain_alpha)
    return float(specific * eff_path_km)


@dataclass
class LinkOutcome:
    """Everything the environment needs after one causal physics step."""
    sinr_db: float
    rsrp_dbm: float
    rsrq_db: float
    cqi_channel: int          # CQI the channel can support (UE report)
    cqi_choice: int           # CQI implied by the agent's chosen MCS
    bler: float
    spectral_eff: float       # effective bits/s/Hz after Shannon cap
    throughput_mbps: float
    prb_utilization_percent: float
    path_loss_db: float
    rain_atten_db: float


def compute_link(
    tx_power_dbm: float,
    n_prb: int,
    mcs: float,
    geom: Dict[str, float],
    cfg: LinkBudgetConfig,
    rain_rate_mm_h: float = 0.0,
    fading_db: float = 0.0,
) -> LinkOutcome:
    """Causal link-budget + KPI evaluation for one direction (downlink).

    Coupling guaranteed:
      - tx_power_dbm UP   -> per-PRB Rx power UP -> SINR UP -> lower BLER / higher CQI.
      - n_prb UP at fixed total power -> power spread thinner -> per-PRB SINR DOWN,
        but more bandwidth -> the PRB count is a genuine throughput/quality trade-off.
      - mcs too aggressive for the SINR -> BLER -> 1 -> throughput collapses.
    """
    n_prb = int(np.clip(n_prb, 1, cfg.n_prb_total))

    elevation_deg = geom["elevation_deg"]
    slant_km = geom["slant_range_km"]

    # --- propagation loss (uplink) -------------------------------------------
    pl_fspl = free_space_path_loss_db(slant_km, cfg.carrier_freq_hz)
    rain_db = rain_attenuation_db(rain_rate_mm_h, elevation_deg, cfg)
    # Total path loss: FSPL + gaseous + ionospheric scintillation + rain, minus a
    # signed shadow-fading sample (fading_db > 0 == constructive).
    pl_db = pl_fspl + cfg.atmospheric_loss_db + cfg.scintillation_loss_db + rain_db - fading_db

    # --- per-PRB EIRP: fixed UE power concentrated over the allocated PRBs -----
    ue_eirp_dbw = (tx_power_dbm + cfg.ue_antenna_gain_dbi) - 30.0       # dBm -> dBW
    per_prb_eirp_dbw = ue_eirp_dbw - 10.0 * np.log10(n_prb)

    # --- per-PRB SINR via satellite G/T (receiver noise folds into G/T) --------
    # C/N0 [dBHz] = EIRP + G/T - PL - 10log10(k);  k = -228.6 dBW/Hz/K.
    cn0_dbhz = per_prb_eirp_dbw + cfg.sat_gt_dbk - pl_db - BOLTZMANN_DBW_HZ_K
    sinr_db = cn0_dbhz - 10.0 * np.log10(cfg.prb_bandwidth_hz)
    if cfg.interference_ci_db is not None:
        # Cap SINR by a fixed co-channel C/I (interference-limited regime).
        sinr_lin_cap = 1.0 / (10.0 ** (-sinr_db / 10.0) + 10.0 ** (-cfg.interference_ci_db / 10.0))
        sinr_db = 10.0 * np.log10(sinr_lin_cap)

    # Residual-Doppler inter-carrier interference. The gNB pre-compensates the feeder-link
    # Doppler (feeder-link CFO pre-compensation, 3GPP TR 38.821); the residual
    # service-link CFO leaks power across subcarriers and degrades SINR. For small CFO the ICI
    # power fraction is ~ (pi*eps)^2/3 with eps = residual_Doppler / subcarrier_spacing.
    fd_residual = abs(geom.get("doppler_shift_hz", 0.0)) * cfg.doppler_residual_frac
    eps_cfo = fd_residual / (cfg.prb_bandwidth_hz / 12.0)
    ici_frac = (np.pi * eps_cfo) ** 2 / 3.0
    if ici_frac > 0.0:
        sinr_lin = 10.0 ** (sinr_db / 10.0)
        sinr_db = 10.0 * np.log10(1.0 / (1.0 / sinr_lin + ici_frac))

    # RSRP = per-resource-element received power (uses absolute satellite Rx gain).
    rx_per_prb_dbm = (per_prb_eirp_dbw + cfg.sat_rx_gain_dbi - pl_db) + 30.0   # dBW -> dBm
    rsrp_dbm = rx_per_prb_dbm - 10.0 * np.log10(12.0)
    # RSRQ ~ N * RSRP / RSSI; approximate with SINR-driven quality, clipped to range.
    rsrq_db = float(np.clip(-3.0 - 0.5 * max(0.0, 10.0 - sinr_db), -20.0, -3.0))

    # --- CQI / BLER / spectral efficiency ------------------------------------
    cqi_channel = cqi_from_sinr(sinr_db)
    cqi_choice = mcs_to_cqi(mcs)
    first_tx_bler = bler_for_mcs(sinr_db, cqi_choice)
    # HARQ: the AMC targets ~10% BLER on the FIRST transmission (standard NR
    # link adaptation), but up to cfg.max_harq_tx (re)transmissions drive the RESIDUAL delivered BLER
    # (what the SLA checks) far below the SLA limit. Without this the AMC sat EXACTLY at the SLA BLER
    # ceiling, so more power (higher MCS at target BLER) spuriously RAISED violations. Independent
    # combining (no chase -> conservative); NTN's long RTT bounds max_harq_tx (default 4 = NR).
    bler = first_tx_bler ** cfg.max_harq_tx        # residual (delivered) BLER used by the SLA

    nominal_eff = spectral_efficiency_for_cqi(cqi_choice)
    sinr_lin = 10.0 ** (sinr_db / 10.0)
    shannon_eff = np.log2(1.0 + max(sinr_lin, 0.0))
    eff = float(min(nominal_eff, shannon_eff))

    # --- throughput = HARQ goodput = eff*bw*(1-first_tx_BLER) (equals delivered/E[transmissions]) --
    bandwidth_hz = n_prb * cfg.prb_bandwidth_hz
    throughput_bps = bandwidth_hz * eff * (1.0 - first_tx_bler)
    throughput_mbps = throughput_bps / 1.0e6

    prb_util = 100.0 * n_prb / cfg.n_prb_total

    return LinkOutcome(
        sinr_db=float(sinr_db),
        rsrp_dbm=float(rsrp_dbm),
        rsrq_db=float(rsrq_db),
        cqi_channel=int(cqi_channel),
        cqi_choice=int(cqi_choice),
        bler=float(bler),
        spectral_eff=eff,
        throughput_mbps=float(throughput_mbps),
        prb_utilization_percent=float(prb_util),
        path_loss_db=float(pl_db),
        rain_atten_db=float(rain_db),
    )


def link_adaptive_mcs(tx_power_dbm: float, n_prb: int, geom: Dict[str, float],
                      cfg: LinkBudgetConfig, backoff_db: float = 1.0) -> int:
    """Inner-loop adaptive modulation & coding (AMC): select the MCS matched to the
    EXPECTED per-PRB SINR (computed fading-free, as a real AMC uses CSI) for a ~10% BLER
    target. This is the classical link adaptation that the outer-loop RL agent does NOT
    need to learn -- the agent controls only power + PRB; the env calls this to set MCS.
    """
    probe = compute_link(tx_power_dbm, n_prb, 0, geom, cfg, fading_db=0.0)
    cqi = cqi_from_sinr(probe.sinr_db - backoff_db)
    return int(round(cqi / 15.0 * MCS_MAX))


# ---------------------------------------------------------------------------
# Latency model (geometry- + load-coupled)
# ---------------------------------------------------------------------------
def latency_ms(
    slant_range_km_: float,
    throughput_mbps: float,
    offered_load_mbps: float,
    base_processing_ms: float = 4.0,
) -> Tuple[float, float, float]:
    """End-to-end / RLC / MAC latency (ms).

    Propagation delay is exact (slant_range / c, one way doubled for RTT-ish);
    a queueing term grows when the offered load exceeds the delivered throughput.
    Returns (e2e_ms, rlc_ms, mac_ms).
    """
    one_way_prop_ms = slant_range_km_ / SPEED_OF_LIGHT_KM_S * 1000.0
    prop_ms = 2.0 * one_way_prop_ms

    # Queueing: when throughput < demand, backlog inflates delay (bounded).
    if throughput_mbps <= 1e-6:
        queue_ms = 100.0
    else:
        overload = max(0.0, offered_load_mbps - throughput_mbps) / throughput_mbps
        queue_ms = float(np.clip(overload * 50.0, 0.0, 100.0))

    e2e = prop_ms + base_processing_ms + queue_ms
    mac = base_processing_ms * 0.5 + 0.3 * queue_ms
    rlc = base_processing_ms * 0.3 + 0.2 * queue_ms
    return float(e2e), float(rlc), float(mac)


# ---------------------------------------------------------------------------
# SLA violation
# ---------------------------------------------------------------------------
@dataclass
class SLACriteria:
    """Pre-registered SLA / violation thresholds (primary QoS metric)."""
    sinr_min_db: float = -3.0
    throughput_min_mbps: float = 0.5
    bler_max: float = 0.1

    def is_violation(self, sinr_db: float, throughput_mbps: float, bler: float) -> bool:
        return bool(
            (sinr_db < self.sinr_min_db)
            or (throughput_mbps < self.throughput_min_mbps)
            or (bler > self.bler_max)
        )
