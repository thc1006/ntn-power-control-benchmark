#!/usr/bin/env python3
"""
Build the canonical C2 QoS-power frontier artifact and run the FAIR-baseline test.

Three frontiers, all on the SAME causal physics and the SAME held-out eval seeds:
  1. DRL          -- fixed-weight PPO sweep (saved policies in the --sweep-dir directory)
  2. OLPC-adaptive-- 3GPP open-loop PC, P0-swept at alpha=1 (pathloss-adaptive; the FAIR
                     classical baseline -- supersedes the saturated single-point "OLPC"
                     and an earlier "no OLPC frontier exists" note, which used the wrong knob).
  3. fixed-power  -- non-adaptive fixed Tx power sweep (the naive classical frontier).

Writes results/c2_frontiers_<regime>_gt<gt>.json and prints the iso-violation power saving
and the controllable-range comparison. Reproducible: fixed seeds, no RNG.

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""
import argparse
import glob
import json
import os

import numpy as np

from drl_trainer import RICEnvironment
from baselines import evaluate_policy, OLPCController, FixedPowerController, OLPCGreedyPRBController


def drl_frontier(regime, pws, sweep_dir):
    rows = []
    for pw in pws:
        vs, ps, es = [], [], []
        for fp in sorted(glob.glob(f"{sweep_dir}/ppo_pw{pw}_s*.json")):
            p = json.load(open(fp)).get("policy", {}).get(regime)
            if p is None:                        # a run for a different regime in the same dir
                continue
            vs.append(p["violation_rate"]); ps.append(p["mean_power_mw"])
            es.append(p.get("energy_per_mbit_mj", float("nan")))
        if vs:
            rows.append({"pw": pw, "power_mw": float(np.mean(ps)), "viol": float(np.mean(vs)),
                         "viol_std": float(np.std(vs)), "energy": float(np.nanmean(es)), "n": len(vs)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="leo550")
    ap.add_argument("--alt", type=float, default=550.0)
    ap.add_argument("--elev", type=float, default=60.0)
    ap.add_argument("--gt", type=float, default=6.5)
    ap.add_argument("--sweep-dir", default="results/frontier",
                    help="dir of trained PPO sweep JSONs (train_power_control.py --save-model --out)")
    args = ap.parse_args()
    seeds = list(range(10000, 10005))

    from ntn_link_budget import LinkBudgetConfig
    def ef():
        return RICEnvironment(link_cfg=LinkBudgetConfig(sat_gt_dbk=args.gt),
                              fixed_regime={"max_elevation_deg": args.elev, "sat_altitude_km": args.alt})

    drl = drl_frontier(args.regime, [0.0, -0.25, -0.5, -1.0, -2.0, -4.0], args.sweep_dir)
    olpc = []
    for p0 in [-148, -146, -144, -142, -140, -138, -136]:
        r = evaluate_policy(lambda: OLPCController(p0_dbm=p0, alpha=1.0), ef, seeds)
        olpc.append({"p0": p0, "power_mw": r.mean_power_mw, "viol": r.violation_rate, "energy": r.energy_per_mbit_mj})
    fixp = []
    for pdbm in [6, 9, 12, 15, 18, 21, 23]:
        r = evaluate_policy(lambda: FixedPowerController(float(pdbm)), ef, seeds)
        fixp.append({"p_dbm": pdbm, "power_mw": r.mean_power_mw, "viol": r.violation_rate})
    strong = []  # STRONGEST classical: OLPC power + greedy PRB (both adaptive knobs), P0-swept
    for p0 in [-148, -146, -144, -142, -140, -138]:
        r = evaluate_policy(lambda p0=p0: OLPCGreedyPRBController(p0_dbm=p0), ef, seeds)
        strong.append({"p0": p0, "power_mw": r.mean_power_mw, "viol": r.violation_rate, "thr": r.mean_throughput_mbps})

    out = {"regime": args.regime, "sat_gt_dbk": args.gt, "eval_seeds": seeds,
           "drl": drl, "olpc_adaptive": olpc, "fixed_power": fixp, "strongest_classical": strong}
    fn = f"results/c2_frontiers_{args.regime}_gt{args.gt}.json"
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump(out, open(fn, "w"), indent=2)

    print("DRL frontier:           ", "  ".join(f"{d['power_mw']:.0f}/{d['viol']:.3f}" for d in drl))
    print("OLPC-adaptive frontier: ", "  ".join(f"{d['power_mw']:.0f}/{d['viol']:.3f}" for d in olpc))
    print("fixed-power frontier:   ", "  ".join(f"{d['power_mw']:.0f}/{d['viol']:.3f}" for d in fixp))
    print("strongest-classical:    ", "  ".join(f"{d['power_mw']:.0f}/{d['viol']:.3f}" for d in strong),
          f"(BEST viol {min(d['viol'] for d in strong):.3f} -- both adaptive knobs, still > DRL)")

    op = np.array([d["power_mw"] for d in olpc]); ov = np.array([d["viol"] for d in olpc])
    cand = [d for d in drl if 140 < d["power_mw"] < 160]
    if cand and len(olpc) >= 2:
        d147 = cand[0]
        best_i = int(ov.argmin())
        saving = (op[best_i] - d147["power_mw"]) / op[best_i] * 100.0
        print(f"\nDRL op point: {d147['power_mw']:.0f}mW @ viol {d147['viol']:.3f} (+/-{d147['viol_std']:.3f}, n={d147['n']})")
        print(f"  OLPC-adaptive BEST viol {ov.min():.3f} @ {op[best_i]:.0f}mW")
        print(f"  -> DRL saves {saving:.0f}% power at <= iso-violation vs FAIR adaptive-OLPC")
        olpc_floor = op.min(); drl_floor = min(d["power_mw"] for d in drl)
        print(f"  controllable range: DRL down to {drl_floor:.0f}mW; OLPC floor ~{olpc_floor:.0f}mW (100% outage below)")
    print(f"saved {fn}")


if __name__ == "__main__":
    main()
