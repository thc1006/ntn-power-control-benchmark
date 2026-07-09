#!/usr/bin/env python3
"""
Causal, physics-grounded RL environment for LEO-NTN uplink power control.

The scientific core is ``RICEnvironment`` (a Gymnasium env): the agent's action
(transmit power / PRB allocation) drives a TR-38.811 link budget over an
SGP4-consistent LEO pass -> SINR -> CQI / BLER / throughput -> SLA violation
(physics in ntn_link_budget.py, geometry in ntn_geometry.py). This
action->state coupling replaces the legacy action-independent state generator so
the reward is actually controllable; the coupling is asserted by
tests/test_causal_env.py.

The policy is trained + evaluated by train_power_control.py (Stable-Baselines3
PPO) and the held-out analysis scripts (harvest_eval.py, ...). This module only
provides the environment and its action / state structures.

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""

import os
import json
import time
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

import numpy as np

# Optional SDL / Redis (only for the live-xApp control path; not needed to train or evaluate).
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    redis = None
    REDIS_AVAILABLE = False

# RICState lives in its own module for clean pickling under multiprocessing.
from ric_state import RICState

# Causal NTN link-budget physics (the action -> state coupling lives here).
from ntn_link_budget import (
    LinkBudgetConfig,
    SLACriteria,
    PassGeometry,
    compute_link,
    latency_ms,
    link_adaptive_mcs,
)
# Real SGP4-derived pass geometry (elevation / slant range / Doppler from cached TLEs).
from ntn_geometry import SGP4PassLibrary

# Gymnasium (OpenAI Gym successor).
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

_SHARED_PASS_LIB = None


def _get_shared_pass_library() -> SGP4PassLibrary:
    """Lazily load one shared SGP4 pass library (built + cached on first use)."""
    global _SHARED_PASS_LIB
    if _SHARED_PASS_LIB is None:
        _SHARED_PASS_LIB = SGP4PassLibrary()
    return _SHARED_PASS_LIB


# =============================================================================
# Data Structures
# =============================================================================
# RICState is imported from ric_state.py (multiprocessing-safe).

@dataclass
class RICAction:
    """RIC control actions via E2 RC"""
    # Scheduler decisions
    mcs_dl: int  # Modulation and Coding Scheme (0-28)
    mcs_ul: int
    prb_allocation_dl: int  # Physical Resource Blocks
    prb_allocation_ul: int

    # Power control
    tx_power_dbm: float

    # Handover decision
    target_cell_id: Optional[int] = None
    handover_trigger: bool = False

    # QoS configuration
    qos_5qi: int = 9  # 5G QoS Indicator (default: best effort)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# RIC Gym Environment
# =============================================================================

class RICEnvironment(gym.Env):
    """
    Gymnasium environment for causal LEO-NTN uplink power control.

    Observation: 14 normalized values (11 one-step-delayed KPIs + 3 known
                 upcoming-geometry features: elevation, slant range, Doppler).
    Action:      2 continuous values in [-1, 1] (PRB allocation, transmit power);
                 MCS is set by the inner-loop AMC, not by the agent.
    Reward:      weighted sum of throughput, latency, BLER, a transmit-power cost,
                 and a margin-based SLA-violation penalty (the primary term).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        redis_host: str = None,
        redis_port: int = 6379,
        max_steps: int = 300,
        reward_weights: Optional[Dict[str, float]] = None,
        link_cfg: Optional[LinkBudgetConfig] = None,
        sla: Optional[SLACriteria] = None,
        regimes: Optional[Dict[str, list]] = None,
        domain_randomize: bool = False,
        fixed_regime: Optional[Dict[str, float]] = None,
        offered_load_mbps: float = 1.0,
        pass_library=None,
        use_redis: bool = False,
    ):
        """Causal O-RAN RIC environment for LEO-NTN power control.

        The agent's action (tx_power / PRB / MCS) drives a TR-38.811 link budget
        over an SGP4-consistent LEO pass -> SINR -> CQI/BLER/throughput -> SLA
        violation (see ntn_link_budget.py). This replaces the legacy
        action-independent ``_generate_simulated_state()`` so the reward is
        actually controllable.
        """
        super().__init__()

        # --- Optional SDL / Redis (OFF by default; not needed for training) ---
        self.use_redis = use_redis
        self.redis_client = None
        if use_redis:
            if redis_host is None:
                redis_host = os.getenv("REDIS_HOST", "localhost")
            try:
                self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
            except Exception as e:  # pragma: no cover - SDL is optional
                logger.warning(f"Redis unavailable, continuing without SDL: {e}")

        # --- Episode / physics config ----------------------------------------
        self.max_steps = max_steps
        self.current_step = 0
        self.cfg = link_cfg or LinkBudgetConfig()
        self.sla = sla or SLACriteria()
        self.offered_load_mbps = offered_load_mbps

        # Orbital-geometry regimes for domain randomization / OOS (contribution C3).
        # Each episode draws one (max_elevation, altitude) pass.
        self.domain_randomize = domain_randomize
        self.regimes = regimes or {
            "max_elevation_deg": [20.0, 40.0, 60.0, 85.0],
            "sat_altitude_km": [550.0, 1200.0],
        }
        self.fixed_regime = fixed_regime or {"max_elevation_deg": 60.0, "sat_altitude_km": 550.0}
        self.pass_library = pass_library   # resolved lazily in reset() to a shared SGP4 library
        self.pass_split = None             # 'train'/'test' held-out split (set by trainer); None = all

        # Tx-power bounds (used for the linear power-cost normalization).
        self.tx_power_min_dbm = -10.0
        self.tx_power_max_dbm = 23.0

        # Reward weights (signed). The 'power' term is the QoS-power Pareto knob (C2).
        self.reward_weights = reward_weights or {
            "throughput": 0.2,    # x (throughput / throughput_ref); small bounded bonus
            "latency": -0.05,     # x (e2e_latency_ms / 100)
            "bler": -0.5,         # x BLER
            "power": -0.5,        # x normalized linear Tx power (swept for the Pareto)
            "violation": -2.0,    # x margin-based SLA-violation penalty (PRIMARY driver)
        }
        self.throughput_ref_mbps = 3.0

        # Observation space: 11 normalized KPIs (1-step-delayed CSI feedback) + 3 known
        # upcoming-geometry features (elevation, slant range, Doppler). The geometry is
        # what a real NTN UE knows from the SIB19 ephemeris + GNSS, so exposing it puts the
        # agent on equal footing with the geometry-aware baselines (review M5) and enables
        # the cross-orbit generalization study (C3). Not strictly in [0,1] -> finite box + clip.
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(14,), dtype=np.float32)

        # OUTER-LOOP action = [prb, tx_power]. MCS is set by inner-loop AMC (link_adaptive_mcs),
        # NOT by the agent: forcing PPO to also learn the brittle SINR->MCS matching (a solved
        # link-adaptation sub-problem) destabilized training (bimodal learn-or-collapse). This
        # 2-D action mirrors real outer-loop power control + inner-loop adaptive modulation/
        # coding, and the agent acts in a NORMALIZED [-1,1]^2 box (SB3 best practice)
        # which step() rescales to physical (PRB lower bound 1).
        # PRB allocation capped at 8: a handheld UE uplink is allocated only ~1-4 PRBs
        # (360 kHz; TR 38.821), so [1,8] is the realistic range AND keeps the optimum central
        # in the normalized action box (a [1,106] range put the optimum at the edge, which PPO
        # reaches slowly).
        self._act_low = np.array([1.0, self.tx_power_min_dbm], dtype=np.float32)
        self._act_high = np.array([8.0, self.tx_power_max_dbm], dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Episode state.
        self.geom: Optional[PassGeometry] = None
        self.active_ues = 1
        self.episode_violations = 0
        self.episode_power_mw_sum = 0.0

        self.state_history: List[RICState] = []
        self.action_history: List[RICAction] = []
        self.reward_history: List[float] = []

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset environment: sample a LEO pass geometry and compute the initial state."""
        super().reset(seed=seed)

        self.current_step = 0
        self.state_history = []
        self.action_history = []
        self.reward_history = []
        self.episode_violations = 0
        self.episode_power_mw_sum = 0.0
        self.active_ues = int(self.np_random.integers(1, 8))

        # Sample the orbital pass geometry for this episode (DR vs fixed regime).
        if self.domain_randomize:
            max_el = float(self.np_random.choice(self.regimes["max_elevation_deg"]))
            alt = float(self.np_random.choice(self.regimes["sat_altitude_km"]))
        else:
            max_el = float(self.fixed_regime["max_elevation_deg"])
            alt = float(self.fixed_regime["sat_altitude_km"])
        # Sample a REAL SGP4-propagated pass (elevation / slant range / Doppler) matching
        # the regime; the episode then traverses one full rise->peak->set pass.
        if self.pass_library is None:
            self.pass_library = _get_shared_pass_library()
        if options and "pass_index" in options:
            # Evaluate a SPECIFIC held-out pass (deterministic geometry) so statistics can enumerate
            # and cluster over distinct passes; fading / active_ues still derive from `seed`.
            self.geom = self.pass_library.pass_by_index(options["pass_index"])
        else:
            self.geom = self.pass_library.sample(self.np_random, alt, max_el, split=self.pass_split)
        self.max_steps = self.geom.n_steps

        # AR(1) shadow fading: start at a stationary sample.
        self._fading_db = float(self.np_random.normal(0.0, self.cfg.shadow_fading_sigma_db))

        # Well-defined initial observation from a neutral action (before the agent acts).
        init_action = RICAction(mcs_dl=10, mcs_ul=10, prb_allocation_dl=20,
                                prb_allocation_ul=20, tx_power_dbm=10.0)
        _, dl, ul, lat, _ = self._simulate(init_action, 0, self._fading_db)
        state = self._build_state(self.geom.state_at(0, self.cfg.carrier_freq_hz), dl, ul, lat)
        return self._obs(state), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute action and return (obs, reward, terminated, truncated, info).

        The agent acts in a normalized [-1, 1]^5 box; rescale to physical ranges first."""
        action = self._to_physical(action)  # [prb, tx_power]
        # Round (not floor) into the physical [1,8] PRB bins so the agent can actually reach
        # PRB=8; int(clip(...,1,106)) floored and (with a tanh/Gaussian policy that never emits
        # exactly +1) capped the agent at PRB=7, an asymmetry vs the integer-PRB baselines.
        n_prb = int(np.clip(np.round(action[0]), 1, 8))
        tx_power = float(np.clip(action[1], self.tx_power_min_dbm, self.tx_power_max_dbm))
        # Inner-loop AMC sets the MCS matched to the expected SINR; the agent controls only
        # the outer loop (power + PRB) -- the real PC + AMC architecture.
        geom_now = self.geom.state_at(self.current_step, self.cfg.carrier_freq_hz)
        mcs = link_adaptive_mcs(tx_power, n_prb, geom_now, self.cfg)
        ric_action = RICAction(
            mcs_dl=mcs, mcs_ul=mcs,
            prb_allocation_dl=n_prb, prb_allocation_ul=n_prb,
            tx_power_dbm=tx_power,
        )

        # AR(1) Gauss-Markov shadow fading (temporally correlated; review M6). One normal()
        # draw per step regardless of action -> identical fading sequence per seed across
        # all policies (paired comparison). Stationary std == shadow_fading_sigma_db.
        c = self.cfg.shadow_fading_corr
        self._fading_db = (c * self._fading_db
                           + np.sqrt(1.0 - c * c)
                           * float(self.np_random.normal(0.0, self.cfg.shadow_fading_sigma_db)))
        geom_state, dl, ul, (e2e, rlc, mac), violation = self._simulate(
            ric_action, self.current_step, self._fading_db)

        state = self._build_state(geom_state, dl, ul, (e2e, rlc, mac))
        reward = self._calculate_reward(dl, ric_action, violation, e2e)

        if violation:
            self.episode_violations += 1
        self.episode_power_mw_sum += 10.0 ** (ric_action.tx_power_dbm / 10.0)

        if self.use_redis and self.redis_client is not None:
            self._send_ric_control(ric_action)

        self.state_history.append(state)
        self.action_history.append(ric_action)
        self.reward_history.append(reward)
        self.current_step += 1

        terminated = False
        truncated = self.current_step >= self.max_steps

        info = {
            "throughput_dl": dl.throughput_mbps,
            "latency": e2e,
            "bler": dl.bler,
            "sinr_db": dl.sinr_db,
            "tx_power_dbm": ric_action.tx_power_dbm,
            "tx_power_mw": 10.0 ** (ric_action.tx_power_dbm / 10.0),
            "violation": bool(violation),
            "elevation_deg": geom_state["elevation_deg"],
            "slant_range_km": geom_state["slant_range_km"],
        }
        if truncated:
            info["episode_violation_rate"] = self.episode_violations / max(1, self.current_step)
            info["episode_mean_power_mw"] = self.episode_power_mw_sum / max(1, self.current_step)

        return self._obs(state), reward, terminated, truncated, info

    def _obs(self, state: RICState) -> np.ndarray:
        """11 normalized KPIs (last step's realized/faded measurement = 1-step-delayed CSI)
        + 3 normalized geometry features for the UPCOMING step (elevation, slant range,
        Doppler), which a real NTN UE knows from the SIB19 ephemeris broadcast + its GNSS
        fix. Because step() increments current_step before returning, this reports the
        geometry of the NEXT action -- the same geometry the baselines receive."""
        kpi = np.clip(state.to_numpy(), -10.0, 10.0)
        g = self.geom.state_at(self.current_step, self.cfg.carrier_freq_hz)
        geo = np.array([
            g["elevation_deg"] / 90.0,                  # in (0, 1]
            (g["slant_range_km"] - 500.0) / 2700.0,     # ~[0, 1] over 500-3200 km
            g["doppler_shift_hz"] / 50_000.0,           # ~[-1, 1] at 2 GHz LEO
        ], dtype=np.float32)
        return np.concatenate([kpi, geo]).astype(np.float32)

    def _to_physical(self, action: np.ndarray) -> np.ndarray:
        """Map a normalized [-1, 1]^5 action to the physical action ranges."""
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        return self._act_low + (a + 1.0) * 0.5 * (self._act_high - self._act_low)

    def to_normalized(self, physical: np.ndarray) -> np.ndarray:
        """Inverse of _to_physical: map a physical action to the normalized [-1, 1]^5 box.
        Used by the baseline controllers so all policies speak the same (normalized) action."""
        p = np.asarray(physical, dtype=np.float32)
        return np.clip(2.0 * (p - self._act_low) / (self._act_high - self._act_low) - 1.0,
                       -1.0, 1.0).astype(np.float32)

    def _simulate(self, action: RICAction, geo_step: int, fading_db: float):
        """Pure causal physics evaluation for one step (no side effects).

        The CONTROLLED link is the UPLINK: the agent sets the handheld UE transmit power
        (<= 23 dBm, TS 38.101-5 power class 3) and PRB/MCS; the satellite is the receiver
        (G/T). The RICState `dl_*` fields carry these controlled-uplink KPIs -- the field
        names are a legacy of the gym interface, documented here so the paper reports the
        UPLINK (review M3). `fading_db` is the AR(1) shadow-fading sample managed by the
        caller, so this method stays pure and the fading sequence is reproducible per seed.
        """
        geom_state = self.geom.state_at(geo_step, self.cfg.carrier_freq_hz)

        # Controlled uplink service link (handheld UE transmit power is the action).
        dl = compute_link(
            action.tx_power_dbm, action.prb_allocation_dl, action.mcs_dl,
            geom_state, self.cfg, rain_rate_mm_h=0.0, fading_db=fading_db,
        )
        # Secondary link (same machinery, for the UL-named RICState fields).
        ul = compute_link(
            action.tx_power_dbm, action.prb_allocation_ul, action.mcs_ul,
            geom_state, self.cfg, rain_rate_mm_h=0.0, fading_db=fading_db,
        )

        # Active UEs scale the offered load (more UEs contend -> more queueing), which makes
        # the active_ues observation causal instead of a random constant (review M4).
        offered_eff = self.offered_load_mbps * max(1, self.active_ues)
        e2e, rlc, mac = latency_ms(geom_state["slant_range_km"], dl.throughput_mbps, offered_eff)
        violation = self.sla.is_violation(dl.sinr_db, dl.throughput_mbps, dl.bler)
        return geom_state, dl, ul, (e2e, rlc, mac), violation

    def _build_state(self, geom_state, dl, ul, latencies) -> RICState:
        """Assemble a RICState from the causal physics outcome."""
        e2e, rlc, mac = latencies
        # Instantaneous unserved demand (KB delivered-short over a 1 s step), a real quantity
        # rather than a dead integrator that fed nothing (review M4).
        offered_eff = self.offered_load_mbps * max(1, self.active_ues)
        buffer_dl = float(np.clip((offered_eff - dl.throughput_mbps) * 125.0, 0.0, 5000.0))
        buffer_ul = float(np.clip((0.4 * offered_eff - ul.throughput_mbps) * 125.0, 0.0, 5000.0))
        return RICState(
            ue_throughput_dl_mbps=dl.throughput_mbps,
            ue_throughput_ul_mbps=ul.throughput_mbps,
            ue_buffer_status_dl_kb=buffer_dl,
            ue_buffer_status_ul_kb=buffer_ul,
            prb_utilization_dl_percent=dl.prb_utilization_percent,
            prb_utilization_ul_percent=ul.prb_utilization_percent,
            active_ues=self.active_ues,
            cqi_dl=float(dl.cqi_channel),
            rsrp_dbm=dl.rsrp_dbm,
            rsrq_db=dl.rsrq_db,
            sinr_db=dl.sinr_db,
            e2e_latency_ms=e2e,
            rlc_latency_ms=rlc,
            mac_latency_ms=mac,
            bler_dl=dl.bler,
            bler_ul=ul.bler,
            timestamp_ns=int(self.current_step) * 1_000_000_000,  # deterministic 1 s/step
        )

    def _send_ric_control(self, action: RICAction):
        """Send RIC control decision to SDL for xApp consumption (optional)."""
        if self.redis_client is None:
            return
        try:
            control_data = {"action": action.to_dict(), "timestamp_ns": int(time.time() * 1e9)}
            self.redis_client.set("ric:control:latest", json.dumps(control_data), ex=60)
        except Exception as e:  # pragma: no cover - SDL is optional
            logger.warning(f"Could not send RIC control to SDL: {e}")

    def _calculate_reward(self, dl, action: RICAction, violation: bool,
                          e2e_latency_ms: float) -> float:
        """Multi-objective reward with an explicit transmit-power cost (Pareto knob).

        r = w_tp*(thr/thr_ref) + w_lat*(latency/100) + w_bler*BLER
            + w_pow*(P_tx_linear / P_max_linear) + w_viol*viol_penalty
        viol_penalty in [0,1] is the GRADED SLA-margin deficit (worst of the throughput / SINR /
        BLER shortfalls), NOT a binary indicator: it rewards getting close to the SLA even on
        geometry the link cannot fully close, so the agent cannot win the energy objective by
        surrendering on hard passes (review M1). The EVALUATION metric is the binary SLA indicator
        (is_violation); both the binary and this graded satisfaction are reported so the train/eval
        objective gap is explicit. The power term makes transmit power a first-class cost; sweeping
        w_pow traces the QoS-power Pareto frontier (contribution C2).
        """
        w = self.reward_weights
        # Capped at 1.0 so the throughput bonus is genuinely bounded [0,1] (the doc claim), i.e.
        # no unbounded incentive to over-spend power for throughput beyond throughput_ref.
        thr_norm = min(dl.throughput_mbps / self.throughput_ref_mbps, 1.0)
        power_lin = 10.0 ** (action.tx_power_dbm / 10.0)
        power_lin_max = 10.0 ** (self.tx_power_max_dbm / 10.0)
        power_norm = power_lin / power_lin_max  # (0, 1]

        # Margin-based violation penalty in [0, 1], graded by how far below the SLA we are
        # (worst of the throughput / SINR / BLER deficits). This rewards getting CLOSE to
        # the SLA even when the link cannot fully close, so the agent cannot win the energy
        # objective by surrendering in hopeless geometry (review M1).
        thr_deficit = max(0.0, (self.sla.throughput_min_mbps - dl.throughput_mbps) / self.sla.throughput_min_mbps)
        sinr_deficit = max(0.0, (self.sla.sinr_min_db - dl.sinr_db) / 10.0)
        bler_deficit = max(0.0, (dl.bler - self.sla.bler_max) / (1.0 - self.sla.bler_max))
        viol_penalty = min(1.0, max(thr_deficit, sinr_deficit, bler_deficit))

        reward = (
            w["throughput"] * thr_norm
            + w["latency"] * (e2e_latency_ms / 100.0)
            + w["bler"] * dl.bler
            + w["power"] * power_norm
            + w["violation"] * viol_penalty
        )
        return float(reward)

    def render(self):
        """Render environment state (for debugging)"""
        if len(self.state_history) > 0:
            state = self.state_history[-1]
            print(f"\nRIC State (Step {self.current_step}):")
            print(f"  Throughput DL: {state.ue_throughput_dl_mbps:.2f} Mbps")
            print(f"  Latency E2E: {state.e2e_latency_ms:.2f} ms")
            print(f"  PRB Util DL: {state.prb_utilization_dl_percent:.1f}%")
            print(f"  BLER DL: {state.bler_dl*100:.3f}%")
            print(f"  SINR: {state.sinr_db:.1f} dB")

            if len(self.reward_history) > 0:
                print(f"  Reward: {self.reward_history[-1]:.4f}")
