#!/usr/bin/env python3
"""
Rigorous, conceptually-correct statistics for the headline claims.

The two quantities have different, non-interchangeable uncertainties:
  * DRL: a random object over TRAINING seeds. We report its mean + IQM + a 95% percentile
    bootstrap CI over the 5 trained policies (each policy's score is itself an eval-mean).
  * Classical: a DETERMINISTIC algorithm. Its "score" is its expected SLA-violation over the
    pass distribution, which we estimate TIGHTLY on 50 held-out passes (point reference, not a
    training-variance object). For OLPC and OLPC+greedy-PRB we sweep P0 and take the BEST
    (lowest-violation) operating point -- the strongest, fairest classical.

Significance of "DRL beats classical" = the classical expected-violation point lies OUTSIDE
the DRL 95% CI (every trained policy beats it). This is the correct test; bootstrapping the
classical's per-pass variance (as a first cut did) compares mismatched uncertainties.

Caveat reported honestly: the saved DRL scores were evaluated on 5 passes/seed (models were not
persisted); the classical reference uses 50 passes. A full per-pass paired test needs persisted
models (added as future work / a background re-train).
"""
import glob
import json

import numpy as np

from drl_trainer import RICEnvironment
from ntn_link_budget import LinkBudgetConfig
from baselines import (evaluate_policy, OLPCController, FixedPowerController,
                       OLPCGreedyPRBController, TX_POWER_MAX_DBM)
from fairness_check import GreedyPRBController

RNG = np.random.default_rng(0)
PASSES = list(range(10000, 10050))  # 50 held-out passes for the classical reference


def boot_ci(x, B=20000):
    x = np.asarray(x, float)
    bs = [np.mean(RNG.choice(x, len(x), replace=True)) for _ in range(B)]
    return float(np.mean(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def iqm(x):
    x = np.sort(np.asarray(x, float)); k = len(x) // 4
    return float(np.mean(x[k:len(x) - k])) if len(x) - 2 * k > 0 else float(np.mean(x))


def drl_vals(pat, reg="leo550"):
    return [json.load(open(fp))["policy"][reg]["violation_rate"] for fp in sorted(glob.glob(pat))]


def classical(make, gt, alt=550.0, el=60.0):
    def ef(): return RICEnvironment(link_cfg=LinkBudgetConfig(sat_gt_dbk=gt),
                                    fixed_regime={"max_elevation_deg": el, "sat_altitude_km": alt})
    return evaluate_policy(make, ef, PASSES).violation_rate


def best_olpc(gt, cls):
    return min(classical(lambda p0=p0: cls(p0_dbm=p0), gt) for p0 in [-150, -148, -146, -144, -142, -140, -138])


def drl_line(tag, vals):
    m, lo, hi = boot_ci(vals)
    print(f"  {tag:<22} DRL mean={m:.3f} IQM={iqm(vals):.3f} 95%CI=[{lo:.3f},{hi:.3f}] (n={len(vals)} seeds)")
    return m, lo, hi


def verdict(name, point, ci):
    rel = "ABOVE" if point > ci[2] else ("BELOW" if point < ci[1] else "INSIDE")
    sig = "significant (DRL better)" if point > ci[2] else ("significant (DRL worse)" if point < ci[1] else "NOT significant")
    print(f"    vs {name:<26} = {point:.3f}  [{rel} DRL CI] -> {sig}")


if __name__ == "__main__":
    print("=== G/T=6.5 / leo550 (headline) -- classical reference on 50 passes ===")
    a = drl_line("pw=0 (full power)", drl_vals("results/frontier/ppo_pw0.0_s*.json"))
    drl_line("pw=-1 (frontier knee)", drl_vals("results/frontier/ppo_pw-1.0_s*.json"))
    mp = classical(lambda: FixedPowerController(TX_POWER_MAX_DBM), 6.5)
    olpc = best_olpc(6.5, OLPCController)
    strong = best_olpc(6.5, OLPCGreedyPRBController)
    greedy = classical(lambda: GreedyPRBController(), 6.5)
    verdict("max-power", mp, a); verdict("adaptive-OLPC (best P0)", olpc, a)
    verdict("greedy-PRB", greedy, a); verdict("OLPC+greedy-PRB (strongest)", strong, a)

    print("\n=== G/T=1.1 / leo550 (boundary) -- classical reference on 50 passes ===")
    b = drl_line("DRL@500k", drl_vals("results/frontier_gt1.1/*.json"))
    mp1 = classical(lambda: FixedPowerController(TX_POWER_MAX_DBM), 1.1)
    greedy1 = classical(lambda: GreedyPRBController(), 1.1)
    strong1 = best_olpc(1.1, OLPCGreedyPRBController)
    verdict("max-power", mp1, b); verdict("greedy-PRB", greedy1, b)
    verdict("OLPC+greedy-PRB (strongest)", strong1, b)
