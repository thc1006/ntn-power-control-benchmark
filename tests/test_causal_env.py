#!/usr/bin/env python3
"""
Causality + physics regression tests for the RICEnvironment / ntn_link_budget.

The scientific core of the paper is that the agent's action CAUSALLY drives the
state (the legacy ``_generate_simulated_state()`` sampled KPIs independent of the
action, so no control was possible). These tests assert the action->state coupling
holds in the physically-correct direction, and that the link budget reproduces the
3GPP TR 38.821 operating point. They are the machine-checkable evidence behind the
abstract's "physically grounded, action-to-state-coupled RL environment" claim.

Run:  ../../.venv/bin/python -m pytest tests/test_causal_env.py -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ntn_link_budget as lb  # noqa: E402
from drl_trainer import RICEnvironment  # noqa: E402

CFG = lb.LinkBudgetConfig()
PEAK = lb.PassGeometry(max_elevation_deg=85.0, sat_altitude_km=550.0, n_steps=300)
GEO_PEAK = PEAK.state_at(150, CFG.carrier_freq_hz)   # ~zenith
GEO_LOW = PEAK.state_at(0, CFG.carrier_freq_hz)       # pass edge (~10 deg)


# ---------------------------------------------------------------------------
# Physics-layer coupling
# ---------------------------------------------------------------------------
def test_sinr_monotonic_in_tx_power():
    """Higher Tx power -> strictly higher SINR (the power-control lever)."""
    sinrs = [lb.compute_link(p, 4, 10, GEO_PEAK, CFG).sinr_db for p in range(-10, 24, 2)]
    assert all(b > a for a, b in zip(sinrs, sinrs[1:])), sinrs


def test_calibration_matches_3gpp_operating_point():
    """Zenith + max power + 1 PRB reproduces the TR 38.821 ~+14.5 dB UL CNR at the
    conservative Rel-16 Set-1 operating point (G/T=1.1 dB/K, noise-limited)."""
    cfg = lb.LinkBudgetConfig(sat_gt_dbk=1.1, interference_ci_db=None)
    o = lb.compute_link(23.0, 1, 15, GEO_PEAK, cfg)
    assert 13.5 <= o.sinr_db <= 15.5, o.sinr_db


def test_geometry_couples_sinr():
    """Low elevation (long slant range) -> lower SINR than zenith at equal power."""
    hi = lb.compute_link(23.0, 1, 8, GEO_PEAK, CFG).sinr_db
    lo = lb.compute_link(23.0, 1, 8, GEO_LOW, CFG).sinr_db
    assert lo < hi - 5.0, (lo, hi)
    assert GEO_LOW["slant_range_km"] > GEO_PEAK["slant_range_km"]


def test_prb_spread_lowers_per_prb_sinr():
    """Spreading fixed power over more PRBs lowers per-PRB SINR by ~10log10(N)
    (validated noise-limited to isolate the power-spreading physics)."""
    cfg = lb.LinkBudgetConfig(sat_gt_dbk=1.1, interference_ci_db=None)
    s1 = lb.compute_link(23.0, 1, 8, GEO_PEAK, cfg).sinr_db
    s16 = lb.compute_link(23.0, 16, 8, GEO_PEAK, cfg).sinr_db
    assert s16 < s1, (s1, s16)
    assert abs((s1 - s16) - 10.0 * np.log10(16)) < 1.5


def test_aggressive_mcs_raises_bler():
    """Choosing an MCS far above what the SINR supports drives BLER -> 1."""
    o_lo = lb.compute_link(23.0, 4, 2, GEO_PEAK, CFG)    # conservative MCS
    o_hi = lb.compute_link(23.0, 4, 28, GEO_PEAK, CFG)   # over-aggressive MCS
    assert o_lo.bler < 0.1
    assert o_hi.bler > 0.5
    assert o_hi.throughput_mbps < o_lo.throughput_mbps


def test_throughput_zero_when_starved():
    """Min power at the pass edge -> outage (zero throughput, violation regime)."""
    o = lb.compute_link(-10.0, 16, 10, GEO_LOW, CFG)
    assert o.throughput_mbps < 0.05
    assert CFG and lb.SLACriteria().is_violation(o.sinr_db, o.throughput_mbps, o.bler)


# ---------------------------------------------------------------------------
# Environment-level coupling
# ---------------------------------------------------------------------------
def test_sb3_check_env():
    from stable_baselines3.common.env_checker import check_env
    env = RICEnvironment(max_steps=50)
    check_env(env, warn=True, skip_render_check=True)


def _episode_stats(txp, seed, mcs=8, prb=8):
    env = RICEnvironment(max_steps=300,
                         fixed_regime={"max_elevation_deg": 60.0, "sat_altitude_km": 550.0})
    env.reset(seed=seed)
    viol = power = thr = 0.0
    n = 0
    done = False
    while not done:
        a = env.to_normalized(np.array([prb, txp], dtype=np.float32))  # outer-loop [prb, tx_power]
        _, _, term, trunc, info = env.step(a)
        viol += info["violation"]; power += info["tx_power_mw"]; thr += info["throughput_dl"]
        n += 1; done = term or trunc
    return viol / n, power / n, thr / n


def test_power_reduces_violations_but_costs_power():
    """The QoS-power trade-off: max power -> fewer violations at higher power cost."""
    vr_hi, pw_hi, _ = _episode_stats(23, seed=0)
    vr_lo, pw_lo, _ = _episode_stats(0, seed=0)
    assert vr_hi < vr_lo          # more power -> fewer SLA violations
    assert pw_hi > pw_lo          # ... but strictly more power spent


def test_determinism_with_seed():
    """Same seed + same actions -> identical trajectory (reproducibility)."""
    a = _episode_stats(15, seed=123)
    b = _episode_stats(15, seed=123)
    assert a == pytest.approx(b)


def test_reward_responds_to_power_penalty():
    """Raising the power-penalty weight lowers the reward of a max-power step."""
    base = RICEnvironment(max_steps=10)
    base.reset(seed=7)
    act = RICEnvironment  # type: ignore
    from drl_trainer import RICAction
    ric = RICAction(mcs_dl=8, mcs_ul=8, prb_allocation_dl=8, prb_allocation_ul=8, tx_power_dbm=23.0)
    _, dl, _, (e2e, _, _), viol = base._simulate(ric, 0, 0.0)
    r_cheap = base._calculate_reward(dl, ric, viol, e2e)
    base.reward_weights["power"] = -5.0
    r_pricey = base._calculate_reward(dl, ric, viol, e2e)
    assert r_pricey < r_cheap


def test_obs_includes_upcoming_geometry():
    """Observation must expose the (known) upcoming geometry, not just faded KPIs (M5)."""
    env = RICEnvironment(max_steps=300,
                         fixed_regime={"max_elevation_deg": 80.0, "sat_altitude_km": 550.0})
    o0, _ = env.reset(seed=1)
    assert o0.shape == (14,)
    assert env.observation_space.contains(o0)
    els = [float(o0[11])]
    for _ in range(60):
        o, _, term, trunc, _ = env.step(env.action_space.sample())
        els.append(float(o[11]))
        if term or trunc:
            break
    assert max(els) - min(els) > 0.05   # elevation feature varies across the real pass


def test_geometry_is_real_sgp4_pass():
    """reset() must sample a real SGP4 pass (RealPass), not the parabolic toy."""
    from ntn_geometry import RealPass
    env = RICEnvironment(max_steps=300)
    env.reset(seed=2)
    assert isinstance(env.geom, RealPass)
    assert env.geom.n_steps > 30


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
