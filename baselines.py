#!/usr/bin/env python3
"""
Pre-registered analytic baselines + evaluation harness for NTN power control.

All baselines act on the SAME causal physics (ntn_link_budget) and the SAME
RICEnvironment seeds as the RL agent, so the QoS-power comparison is apples-to-apples.
This is the anti-"trivial-baseline-wins" guardrail: the OLPC and max-power policies
define the endpoints of any honest Pareto frontier.

Baselines
---------
- OLPC (3GPP TS 38.213 fractional open-loop power control). With the 3GPP-typical default
  P0 = -76 dBm it saturates at P_max in the NTN handheld regime (a single near-max point),
  and sweeping ALPHA cliffs (link-dead below ~0.55 -- the wrong knob). But sweeping the
  TARGET-POWER knob P0 (at alpha=1) DOES trace a smooth, pathloss-adaptive classical frontier
  across a range of mean powers (build_c2_frontiers.py) -- this is the FAIR classical baseline.
  Below that range even adaptive OLPC goes into outage at leo550, which bounds the classical
  controllable range from below.
- Max-power: always P_max (23 dBm) -- the upper-QoS / worst-power anchor.
- Min-power: always P_min -- the cheap / worst-QoS anchor.
- Threshold-reactive: raise power toward P_max when measured SINR < gamma, else back off.

All policies share one link-adaptation rule (MCS matched to the channel SINR for a
~10% BLER target) so the comparison isolates the power (and PRB) decision, not MCS luck.

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
from scipy.stats import norm as _NORM

from ntn_link_budget import (
    LinkBudgetConfig,
    compute_link,
    cqi_from_sinr,
    free_space_path_loss_db,
    link_adaptive_mcs,
    SLACriteria,
)

TX_POWER_MIN_DBM = -10.0
TX_POWER_MAX_DBM = 23.0
MCS_MAX = 28
_SLA = SLACriteria()  # shared SLA check for the greedy-PRB classical baselines


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def path_loss_estimate_db(geom: Dict[str, float], cfg: LinkBudgetConfig) -> float:
    """Pathloss the controller can estimate from SIB19 ephemeris + GNSS geometry.

    In NTN the UE knows the satellite ephemeris (SIB19) and its own GNSS position,
    so it can compute the geometric pathloss -- this is a realistic, not privileged,
    input for OLPC. Excludes the random shadow-fading realization (unknowable a priori).
    """
    return (
        free_space_path_loss_db(geom["slant_range_km"], cfg.carrier_freq_hz)
        + cfg.atmospheric_loss_db
        + cfg.scintillation_loss_db
    )


# Inner-loop AMC (link_adaptive_mcs) now lives in ntn_link_budget and is applied by the env;
# every controller below outputs only the OUTER-LOOP action [prb, tx_power] and lets the env
# set the MCS via AMC. This removes MCS as a confound AND mirrors real PC + AMC separation.


# Physical OUTER-LOOP action bounds [prb, tx_power], identical to RICEnvironment._act_low/high
# (PRB capped at 8 = realistic handheld UL allocation, TR 38.821).
_ACT_LOW = np.array([1.0, TX_POWER_MIN_DBM], dtype=np.float32)
_ACT_HIGH = np.array([8.0, TX_POWER_MAX_DBM], dtype=np.float32)


def _action(n_prb: int, tx_power: float) -> np.ndarray:
    """Build a NORMALIZED [-1, 1]^2 outer-loop action [prb, tx_power] (the env rescales to
    physical and sets MCS via inner-loop AMC), so baselines and the RL agent share one
    action convention."""
    phys = np.array([n_prb, tx_power], dtype=np.float32)
    return np.clip(2.0 * (phys - _ACT_LOW) / (_ACT_HIGH - _ACT_LOW) - 1.0, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Controllers  (policy(obs, geom, cfg) -> action)
# ---------------------------------------------------------------------------
@dataclass
class OLPCController:
    """3GPP TS 38.213 sec 7.1.1 fractional open-loop PC.

        P_tx = min(P_max, P0 + 10*log10(M_RB) + alpha * PL)

    P0 = -76 dBm, alpha = 1.0 are the 3GPP-typical open-loop defaults (saturate at
    P_max here). Backing ALPHA below ~0.55 cliffs the link; but sweeping P0 (the target-power
    knob, at alpha=1) traces a smooth pathloss-adaptive frontier -- the fair
    classical baseline built in build_c2_frontiers.py.
    """
    p0_dbm: float = -76.0
    alpha: float = 1.0
    n_prb: int = 4

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        pl = path_loss_estimate_db(geom, cfg)
        p_tx = self.p0_dbm + 10.0 * np.log10(self.n_prb) + self.alpha * pl
        p_tx = float(np.clip(p_tx, TX_POWER_MIN_DBM, TX_POWER_MAX_DBM))
        return _action(self.n_prb, p_tx)


@dataclass
class FixedPowerController:
    """Constant transmit power (P_max anchor at 23 dBm, P_min anchor at -10 dBm)."""
    tx_power_dbm: float = TX_POWER_MAX_DBM
    n_prb: int = 4

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        return _action(self.n_prb, self.tx_power_dbm)


@dataclass
class ThresholdReactiveController:
    """SINR-threshold reactive PC: ramp toward P_max when SINR < gamma, else back off.

    Mirrors the classical reactive controller but on the
    shared causal physics. Uses the previous step's measured SINR (from obs) as feedback.
    """
    gamma_db: float = 3.0
    step_db: float = 3.0
    n_prb: int = 4
    _p_tx: float = TX_POWER_MAX_DBM

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        # obs[7] = sinr_db / 30 (see RICState.to_numpy); recover measured SINR.
        measured_sinr = float(obs[7]) * 30.0
        if measured_sinr < self.gamma_db:
            self._p_tx = min(TX_POWER_MAX_DBM, self._p_tx + self.step_db)
        else:
            self._p_tx = max(TX_POWER_MIN_DBM, self._p_tx - self.step_db)
        return _action(self.n_prb, self._p_tx)


@dataclass
class OLPCGreedyPRBController:
    """STRONGEST classical baseline: OLPC target-power (P0 knob) + per-step greedy PRB.

    Combines BOTH classical adaptive knobs the RL agent has -- pathloss-adaptive transmit
    power (OLPC, TS 38.213) AND adaptive PRB -- so any DRL win over THIS controller cannot be
    attributed to "the agent merely has an extra knob". For each candidate PRB it sets the OLPC
    power for that allocation, runs the shared inner-loop AMC, and keeps the (PRB, power) that
    minimizes expected SLA violation (fading-free), tie-broken by throughput. Sweeping P0 traces
    the strongest classical QoS-power frontier (see build_c2_frontiers.py); note the greedy proxy
    (throughput) is not the true objective (SLA violation), which limits it.
    """
    p0_dbm: float = -144.0
    alpha: float = 1.0
    prb_max: int = 8
    objective: str = "throughput"   # "throughput" (as-coded) or "sla_margin" (SLA-aligned)

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        pl = path_loss_estimate_db(geom, cfg)
        best_prb, best_score, best_p = 1, (-1e9, -1e9), self.p0_dbm   # score is a lexicographic tuple
        for n in range(1, self.prb_max + 1):
            p = float(np.clip(self.p0_dbm + 10.0 * np.log10(n) + self.alpha * pl,
                              TX_POWER_MIN_DBM, TX_POWER_MAX_DBM))
            mcs = link_adaptive_mcs(p, n, geom, cfg)
            o = compute_link(p, n, mcs, geom, cfg, fading_db=0.0)
            if self.objective == "sla_margin":
                # SLA-ALIGNED greedy: minimize the WORST SLA-margin deficit --
                # the SAME graded criterion the reward and the evaluation use -- instead of chasing raw
                # throughput (which over-allocates PRB and spreads power thin). This is the truly
                # strongest classical foe, matched to the metric being scored.
                thr_def = max(0.0, (_SLA.throughput_min_mbps - o.throughput_mbps) / _SLA.throughput_min_mbps)
                sinr_def = max(0.0, (_SLA.sinr_min_db - o.sinr_db) / 10.0)
                bler_def = max(0.0, (o.bler - _SLA.bler_max) / (1.0 - _SLA.bler_max))
                # EXACT lexicographic: primary = minimize the WORST deficit; tie-break = MORE
                # throughput (margin). A tuple compare is unit-robust and PROVABLY deficit-primary -- no
                # epsilon a unit change (e.g. kbps) could make swamp the deficit. Ties otherwise collapse
                # to the min-PRB throughput edge, which is fragile under realized fading and made the
                # SLA-margin greedy UNDERPERFORM the throughput greedy.
                score = (-max(thr_def, sinr_def, bler_def), o.throughput_mbps)
            else:
                viol = _SLA.is_violation(o.sinr_db, o.throughput_mbps, o.bler)
                score = (o.throughput_mbps - (5.0 if viol else 0.0), 0.0)
            if score > best_score:
                best_score, best_prb, best_p = score, n, p
        return _action(best_prb, best_p)


@dataclass
class ModelBasedMPCController:
    """Informed model-based controller: a per-step optimizer over the KNOWN geometry + link-budget
    model (fair, NOT a realized-fading genie). At each step it picks the MINIMUM power (over the
    PRB x tx_power grid) that meets the SLA assuming the fading is `margin_db` worse than its mean;
    if no grid point is feasible even at max power it uses best effort (highest SINR). `margin_db`
    is the efficiency<->robustness knob (the model-based analogue of OLPC's P0): margin=0 is the
    aggressive min-power point but FRAGILE to realized AR(1) fading (a low-power point trades
    margin for outage, underperforming a margin-carrying OLPC point); larger margin over-provisions for
    robustness. Sweeping margin_db traces the model-based frontier -- the informed reference the
    learned + formula (OLPC) controllers are measured against."""
    margin_db: float = 0.0
    n_grid: int = 24
    prb_max: int = 8

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        feasible = None      # (power_lin, n_prb, p_tx) meeting the SLA at minimum power (derated)
        best_effort = None   # (sinr_db, n_prb, p_tx) highest-SINR point, used when NO grid point
                             # meets the SLA even at max power. Try hardest -- do NOT give up at
                             # min power: under the pessimistic margin the realized channel is
                             # usually better, so giving up would cause a spurious outage cliff.
        for n in range(1, self.prb_max + 1):
            for p_tx in np.linspace(TX_POWER_MIN_DBM, TX_POWER_MAX_DBM, self.n_grid):
                mcs = link_adaptive_mcs(p_tx, n, geom, cfg)
                # Plan against a PESSIMISTIC fading (mean - margin) so the provisioned power holds
                # up under adverse realized fading -- this margin is what makes tuned OLPC robust.
                o = compute_link(p_tx, n, mcs, geom, cfg, fading_db=-self.margin_db)
                if not _SLA.is_violation(o.sinr_db, o.throughput_mbps, o.bler):
                    p_lin = 10.0 ** (p_tx / 10.0)
                    if feasible is None or p_lin < feasible[0]:
                        feasible = (p_lin, n, p_tx)
                else:
                    # Closest-to-feasible = minimize the WORST SLA deficit across all criteria.
                    # (max-SINR alone picks 1 PRB and starves throughput -> spurious outage.)
                    sev = max((_SLA.throughput_min_mbps - o.throughput_mbps) / _SLA.throughput_min_mbps,
                              (_SLA.sinr_min_db - o.sinr_db) / 10.0,
                              (o.bler - _SLA.bler_max) / (1.0 - _SLA.bler_max))
                    if best_effort is None or sev < best_effort[0]:
                        best_effort = (sev, n, p_tx)
        pick = feasible if feasible is not None else best_effort
        return _action(pick[1], pick[2])


class KalmanMPCController:
    """Proper model-based controller -- fixes the fragile fixed-margin ModelBasedMPCController.

    The shadow fade is AR(1) with high correlation (cfg.shadow_fading_corr = 0.95), so the one-step
    innovation std sqrt(1-rho^2)*sigma ~ 1.25 dB is far below the 4 dB stationary sigma. This
    controller INFERS the last realized fade from the delayed CSI (obs[7] = realized SINR / 30 --
    the SAME information the RL policy sees, so it is FAIR, not a genie that reads the hidden fade),
    Kalman-predicts the next fade as rho*f_{t-1}, and provisions the MINIMUM power/PRB meeting the
    SLA under a CHANCE CONSTRAINT: it plans against the eps-quantile of the predicted fade,
        f_plan = rho*f_{t-1} - z(1-eps) * sqrt(1-rho^2)*sigma.
    The margin is derived from the (small, smooth) innovation std and a smooth target-outage knob
    eps, so the frontier is smooth by construction -- unlike ModelBasedMPCController, whose fixed
    margin_db ignores f_{t-1} and yields a jagged, non-monotonic frontier. STATEFUL within an
    episode (evaluate_policy calls make_controller() once per episode -> a fresh instance, so _last
    resets at every episode boundary): it stores (last p_tx, last n_prb, last geom) to recompute
    SINR_model(last action, fade=0) and thus recover f_{t-1} = SINR_realized - SINR_model. SINR is
    independent of the MCS choice, so any valid MCS is used for that back-out. The operating knob is
    the per-step target outage eps (swept to trace the model-based frontier)."""

    def __init__(self, eps: float = 0.1, n_grid: int = 24, prb_max: int = 8):
        self.eps = float(eps)
        self.n_grid = int(n_grid)
        self.prb_max = int(prb_max)
        self._last = None                      # (p_tx_dbm, n_prb, geom) from the previous step, or None

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        rho = float(cfg.shadow_fading_corr)
        sigma = float(cfg.shadow_fading_sigma_db)
        if self._last is not None:
            lp, ln, lgeom = self._last
            sinr_realized = float(obs[7]) * 30.0                     # un-normalize delayed CSI (ric_state idx 7)
            lmcs = link_adaptive_mcs(lp, ln, lgeom, cfg)             # SINR is MCS-independent; use a valid MCS
            sinr_nominal = compute_link(lp, ln, lmcs, lgeom, cfg, fading_db=0.0).sinr_db
            f_pred = rho * (sinr_realized - sinr_nominal)            # AR(1) one-step-ahead prediction
            plan_std = sigma * np.sqrt(max(0.0, 1.0 - rho * rho))    # innovation std (~1.25 dB at rho=0.95)
        else:
            f_pred = 0.0                                            # cold start: no CSI observed yet
            plan_std = sigma                                        # plan against full stationary sigma
        z = float(_NORM.ppf(1.0 - self.eps))                        # eps-quantile; eps<0.5 -> conservative margin
        plan_fade = f_pred - z * plan_std
        feasible = None       # (p_lin, n, p_tx): minimum-power SLA-feasible point at the planned fade
        best_effort = None    # (severity, n, p_tx): closest-to-feasible when nothing meets the SLA
        for n in range(1, self.prb_max + 1):
            for p_tx in np.linspace(TX_POWER_MIN_DBM, TX_POWER_MAX_DBM, self.n_grid):
                mcs = link_adaptive_mcs(p_tx, n, geom, cfg)
                o = compute_link(p_tx, n, mcs, geom, cfg, fading_db=plan_fade)
                if not _SLA.is_violation(o.sinr_db, o.throughput_mbps, o.bler):
                    p_lin = 10.0 ** (p_tx / 10.0)
                    if feasible is None or p_lin < feasible[0]:
                        feasible = (p_lin, n, p_tx)
                else:
                    sev = max((_SLA.throughput_min_mbps - o.throughput_mbps) / _SLA.throughput_min_mbps,
                              (_SLA.sinr_min_db - o.sinr_db) / 10.0,
                              (o.bler - _SLA.bler_max) / (1.0 - _SLA.bler_max))
                    if best_effort is None or sev < best_effort[0]:
                        best_effort = (sev, n, p_tx)
        pick = feasible if feasible is not None else best_effort
        n_chosen, p_chosen = pick[1], pick[2]
        self._last = (p_chosen, n_chosen, geom)                     # store for next-step fade back-out
        return _action(n_chosen, p_chosen)


@dataclass
class RLController:
    """Adapter so a trained SB3 policy is scored by evaluate_policy on identical seeds.
    Outputs a normalized [-1,1]^2 outer-loop action [prb, tx_power] that the env rescales
    (same path as the baselines). If trained with VecNormalize, pass `vecnorm` so the raw env
    observation is normalized with the (frozen) training stats before predict()."""
    model: object
    vecnorm: object = None

    def __call__(self, obs, geom, cfg) -> np.ndarray:
        o = self.vecnorm.normalize_obs(obs) if self.vecnorm is not None else obs
        action, _ = self.model.predict(o, deterministic=True)
        return np.asarray(action, dtype=np.float32)


@dataclass
class ClosedLoopTPCController:
    """3GPP-style closed-loop transmit power control (TS 38.213 sec 7.1.1 f(i) + Table 7.1.1-1):
    an open-loop base (P0 + 10log10(M) + alpha*PL) PLUS an ACCUMULATING adjustment f driven by the
    MEASURED SINR error against a target, using the 4-value command set {-1, 0, +1, +3} dB. The
    measured SINR is read from the observation (obs[7] = sinr_db/30), so under the
    DelayedFeedbackWrapper it is RTT-STALE and the loop mis-corrects -- the empirical demonstration
    for contribution B (closed-loop TPC degrades at NTN round-trip delay -> open-loop/feedforward
    control is preferred). Cornerstone: Monk & Milstein, IEEE JSAC 1995."""
    sinr_target_db: float = 3.0
    p0_dbm: float = -95.0
    alpha: float = 1.0
    n_prb: int = 4
    _f: float = 0.0     # accumulated closed-loop power adjustment (dB); reset per episode

    def __call__(self, obs, geom, cfg: LinkBudgetConfig) -> np.ndarray:
        measured_sinr = float(obs[7]) * 30.0                 # RICState.to_numpy index 7 = sinr_db / 30
        err = self.sinr_target_db - measured_sinr
        cmd = 3 if err > 3.0 else 1 if err > 0.5 else -1 if err < -1.0 else 0   # TS 38.213 Table 7.1.1-1
        self._f = float(np.clip(self._f + cmd, -25.0, 25.0))
        pl = path_loss_estimate_db(geom, cfg)
        p_tx = float(np.clip(self.p0_dbm + 10.0 * np.log10(self.n_prb) + self.alpha * pl + self._f,
                             TX_POWER_MIN_DBM, TX_POWER_MAX_DBM))
        return _action(self.n_prb, p_tx)


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------
@dataclass
class PolicyResult:
    violation_rate: float
    mean_power_mw: float
    p95_power_mw: float
    mean_throughput_mbps: float
    energy_per_mbit_mj: float   # mean power (mW) integrated per delivered Mbit
    n_episodes: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "violation_rate": self.violation_rate,
            "mean_power_mw": self.mean_power_mw,
            "p95_power_mw": self.p95_power_mw,
            "mean_throughput_mbps": self.mean_throughput_mbps,
            "energy_per_mbit_mj": self.energy_per_mbit_mj,
            "n_episodes": self.n_episodes,
        }


def evaluate_policy(make_controller: Callable[[], Callable], env_factory: Callable,
                    seeds: List[int]) -> PolicyResult:
    """Run a controller over one episode per seed; aggregate QoS-power metrics.

    make_controller: zero-arg factory returning a fresh stateful controller per episode.
    env_factory:     zero-arg factory returning a fresh RICEnvironment.
    """
    viol, powers, p95s, thr, e_per_bit = [], [], [], [], []
    for seed in seeds:
        env = env_factory()
        obs, _ = env.reset(seed=seed)
        controller = make_controller()
        step_powers, ep_viol, ep_thr_mbit, n = [], 0, 0.0, 0
        done = False
        while not done:
            geom = env.geom.state_at(env.current_step, env.cfg.carrier_freq_hz)
            action = controller(obs, geom, env.cfg)
            obs, _, term, trunc, info = env.step(action)
            step_powers.append(info["tx_power_mw"])
            ep_viol += info["violation"]
            ep_thr_mbit += info["throughput_dl"]   # Mbit delivered this 1 s step
            n += 1
            done = term or trunc
        step_powers = np.asarray(step_powers)
        viol.append(ep_viol / n)
        powers.append(step_powers.mean())
        p95s.append(np.percentile(step_powers, 95))
        thr.append(ep_thr_mbit / n)
        # Energy per delivered Mbit = sum(power*dt) / sum(throughput*dt); dt=1s cancels.
        # Undefined in outage (~0 bits delivered) -> inf, reported as "outage" (review M2).
        e_per_bit.append(step_powers.sum() / ep_thr_mbit if ep_thr_mbit > 0.05 else float("inf"))
    return PolicyResult(
        violation_rate=float(np.mean(viol)),
        mean_power_mw=float(np.mean(powers)),
        p95_power_mw=float(np.mean(p95s)),
        mean_throughput_mbps=float(np.mean(thr)),
        energy_per_mbit_mj=float(np.mean(e_per_bit)),
        n_episodes=len(seeds),
    )


# ---------------------------------------------------------------------------
# Quick self-check / OLPC-alpha Pareto preview
# ---------------------------------------------------------------------------
def _demo():
    from drl_trainer import RICEnvironment

    def env_factory():
        return RICEnvironment(max_steps=300,
                              fixed_regime={"max_elevation_deg": 60.0, "sat_altitude_km": 550.0})

    seeds = list(range(5))
    print(f"{'policy':<22}{'viol':>8}{'meanP(mW)':>11}{'p95P':>9}{'thr(Mbps)':>11}{'mJ/Mbit':>9}")

    def row(name, mk):
        r = evaluate_policy(mk, env_factory, seeds)
        ev = "   outage" if not np.isfinite(r.energy_per_mbit_mj) else f"{r.energy_per_mbit_mj:>9.1f}"
        print(f"{name:<22}{r.violation_rate:>8.3f}{r.mean_power_mw:>11.2f}"
              f"{r.p95_power_mw:>9.1f}{r.mean_throughput_mbps:>11.3f}{ev}")

    print("# classical QoS-power frontier = fixed-power sweep:")
    for p in [23, 18, 13, 8, 3, -10]:
        row(f"fixed-power({p}dBm)", lambda p=p: FixedPowerController(p))
    print("# reference points:")
    row("OLPC(alpha=1.0)", lambda: OLPCController(alpha=1.0))
    row("reactive(gamma=3)", lambda: ThresholdReactiveController())


if __name__ == "__main__":
    _demo()
