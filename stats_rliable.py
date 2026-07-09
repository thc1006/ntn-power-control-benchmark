#!/usr/bin/env python3
"""
rliable-style FAIR statistics for the learned-vs-classical comparison.

The SLA-violation metric is a COST; rliable-style estimators assume higher=better, so we score
SATISFACTION = 1 - violation. Every policy is scored on IDENTICAL held-out passes, giving a
(seeds x passes) matrix per policy; the pass is therefore a MATCHED unit and the headline test is
a PAIRED per-pass difference.

Hand-rolled (rliable is archived read-only Oct-2025; this reproduces its estimators):
  IQM = mean of the middle 50% of pooled run-task scores; stratified percentile bootstrap
  resamples seeds within each pass (or resamples passes when a policy is deterministic, seeds==1).
Refs: Agarwal et al. NeurIPS 2021 (arXiv:2108.13264); Patterson et al. 2023 (arXiv:2304.01315).
"""
import glob

import numpy as np

try:
    from scipy import stats as sps
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

from drl_trainer import RICEnvironment
from ntn_link_budget import LinkBudgetConfig
from baselines import (OLPCController, FixedPowerController, RLController, TX_POWER_MAX_DBM)

REGIME = {"max_elevation_deg": 60.0, "sat_altitude_km": 550.0}


def mkenv(gt=None):
    kw = {"fixed_regime": REGIME}
    if gt is not None:
        kw["link_cfg"] = LinkBudgetConfig(sat_gt_dbk=gt)
    e = RICEnvironment(**kw)
    e.pass_split = "test"
    return e


def per_pass_satisfaction(make_controller, seeds, gt=None):
    """Per-pass SLA-satisfaction (1 - per-episode violation rate) over `seeds` (same passes for all)."""
    out = []
    for seed in seeds:
        env = mkenv(gt)
        obs, _ = env.reset(seed=seed)
        ctrl = make_controller()
        ev, n, done = 0, 0, False
        while not done:
            geom = env.geom.state_at(env.current_step, env.cfg.carrier_freq_hz)
            a = ctrl(obs, geom, env.cfg)
            obs, _, term, trunc, info = env.step(a)
            ev += info["violation"]; n += 1; done = term or trunc
        out.append(1.0 - ev / n)
    return np.array(out)


def iqm(x):
    x = np.sort(np.asarray(x).ravel()); n = len(x); k = n // 4
    return x[k:n - k].mean() if n - 2 * k > 0 else x.mean()


def boot_ci(x, stat=iqm, reps=20000, alpha=0.05, rng=None):
    """Stratified percentile bootstrap CI. x=(seeds,passes). Deterministic (seeds==1) -> resample
    passes; else resample seeds within each pass."""
    rng = rng or np.random.default_rng(0)
    x = np.atleast_2d(x); S, P = x.shape; est = []
    for _ in range(reps):
        if S == 1:
            est.append(stat(x[:, rng.integers(0, P, P)]))
        else:
            samp = np.stack([x[rng.integers(0, S, S), p] for p in range(P)], axis=1)
            est.append(stat(samp))
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(x)), float(lo), float(hi)


def prob_improvement(a, b, rng=None, reps=2000):
    """P(A>B) averaged per-pass (ties count 0.5), with a bootstrap CI over passes."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)

    def point(aa, bb):
        ps = []
        for p in range(aa.shape[1]):
            gt = (aa[:, p][:, None] > bb[:, p][None, :]).mean()
            eq = (aa[:, p][:, None] == bb[:, p][None, :]).mean()
            ps.append(gt + 0.5 * eq)
        return float(np.mean(ps))
    rng = rng or np.random.default_rng(1); P = a.shape[1]; base = point(a, b); est = []
    for _ in range(reps):
        idx = rng.integers(0, P, P); est.append(point(a[:, idx], b[:, idx]))
    lo, hi = np.percentile(est, [2.5, 97.5]); return base, float(lo), float(hi)


def paired_per_pass(a, b, rng=None, reps=20000):
    """Paired test on the per-pass mean-over-seeds difference D = mean_s(A) - mean_s(B)."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    da = a.mean(0) - b.mean(0)
    rng = rng or np.random.default_rng(2); P = len(da); est = []
    for _ in range(reps):
        est.append(da[rng.integers(0, P, P)].mean())
    lo, hi = np.percentile(est, [2.5, 97.5])
    w = float(sps.wilcoxon(da).pvalue) if (_HAVE_SCIPY and np.any(da != 0)) else float("nan")
    return float(da.mean()), float(lo), float(hi), w


def main():
    import argparse
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo-glob", default="results/frontier/ppo_pw-0.5_s*.zip",
                    help="glob of trained-model .zip (the operating-point learner seeds)")
    ap.add_argument("--gt", type=float, default=None)
    ap.add_argument("--p0", type=float, default=-147.0, help="tuned OLPC P0 to compare against")
    ap.add_argument("--n-passes", type=int, default=100)
    a = ap.parse_args()
    seeds = list(range(10000, 10000 + a.n_passes))

    stems = sorted(g[:-4] for g in glob.glob(a.ppo_glob))
    if not stems:
        raise SystemExit(f"no models match {a.ppo_glob}")
    rows = []
    for stem in stems:
        model = PPO.load(stem + ".zip", device="cpu")
        vn = VecNormalize.load(stem + "_vecnorm.pkl", DummyVecEnv([lambda: mkenv(a.gt)]))
        vn.training = False
        rows.append(per_pass_satisfaction(lambda: RLController(model, vn), seeds, a.gt))
    ppo = np.stack(rows)
    olpc = per_pass_satisfaction(lambda: OLPCController(p0_dbm=a.p0), seeds, a.gt)[None, :]
    mp = per_pass_satisfaction(lambda: FixedPowerController(TX_POWER_MAX_DBM), seeds, a.gt)[None, :]

    print(f"learned={len(stems)} seeds x {a.n_passes} passes vs OLPC(P0={a.p0}), G/T={a.gt or 'default(6.5)'}")
    print("SLA-SATISFACTION (1 - violation; higher=better):")
    for name, m in [("PPO", ppo), (f"OLPC({a.p0:.0f})", olpc), ("max-power", mp)]:
        v, lo, hi = boot_ci(m)
        print(f"  {name:12} IQM = {v:.3f}  95%CI[{lo:.3f}, {hi:.3f}]")
    p, plo, phi = prob_improvement(olpc, ppo)
    print(f"  P(OLPC > PPO) per-pass = {p:.3f}  95%CI[{plo:.3f}, {phi:.3f}]")
    d, dlo, dhi, w = paired_per_pass(olpc, ppo)
    print(f"  PAIRED per-pass D (OLPC - PPO satisfaction) = {d:+.3f}  95%CI[{dlo:+.3f}, {dhi:+.3f}]  Wilcoxon p={w:.1e}")
    print("  => D>0 with CI excluding 0 means OLPC is SIGNIFICANTLY better on SLA-satisfaction.")


if __name__ == "__main__":
    main()
