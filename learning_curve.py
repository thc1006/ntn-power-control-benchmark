#!/usr/bin/env python3
"""
Convergence evidence: held-out-test SLA violation vs training budget for the h=4 frontier, per
power-weight. Reads the convergence-sweep model JSONs (per training budget) (each was trained --eval-split test,
so policy.leo550.violation_rate is the held-out-test rate). Shows the frontier is CONVERGED by 1M (the
300k->1M drop shrinks, 1M~2M flat) -- so the crossover comparison is not an under-training artifact.
Numbers only; the user writes the conclusion.
"""
import argparse
import glob
import json
import os
import numpy as np

KS = [300, 500, 1000, 2000]


def load_pw(tag, K, pw):
    fs = glob.glob(os.path.join("results", f"conv{K}k_{tag}", f"ppo_pw{pw}_s*.json"))
    v = []
    for f in fs:
        try:
            v.append(json.load(open(f))["policy"]["leo550"]["violation_rate"])
        except (KeyError, json.JSONDecodeError, OSError):
            pass
    return np.array(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gtdef", help="gtdef (G/T=6.5) or gt1.1")
    ap.add_argument("--pws", default="-0.5,-0.25,-1.0")
    a = ap.parse_args()

    print(f"=== convergence: held-out-test SLA violation vs training budget ({a.tag}) ===")
    print(f"{'pw':>6} " + " ".join(f"{K}k".rjust(16) for K in KS) + "   (mean +- std violation; n)")
    for pw in [float(x) for x in a.pws.split(",")]:
        cells = []
        prev = None
        for K in KS:
            v = load_pw(a.tag, K, pw)
            if v.size:
                cells.append(f"{v.mean():.3f}+-{v.std():.3f}({v.size})".rjust(16))
                prev = v.mean()
            else:
                cells.append("--".rjust(16))
        print(f"{pw:>6} " + " ".join(cells))
    # convergence gap: 300k->1M vs 1M->2M (should shrink toward 0 => converged)
    print("\nconvergence gap (mean-violation change): shrinking + ~0 by 1M->2M => converged frontier")
    for pw in [float(x) for x in a.pws.split(",")]:
        v300, v1000, v2000 = load_pw(a.tag, 300, pw), load_pw(a.tag, 1000, pw), load_pw(a.tag, 2000, pw)
        if v300.size and v1000.size:
            d1 = v1000.mean() - v300.mean()
            d2 = (v2000.mean() - v1000.mean()) if v2000.size else float("nan")
            print(f"  pw={pw:>5}: 300k->1M = {d1:+.3f}   1M->2M = {d2:+.3f}")


if __name__ == "__main__":
    main()
