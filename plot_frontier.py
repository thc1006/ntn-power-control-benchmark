#!/usr/bin/env python3
"""Plot the QoS-power frontiers written by build_c2_frontiers.py.

Reads results/c2_frontiers_<regime>_gt<gt>.json and renders a satisfaction-vs-power
scatter of the DRL, adaptive-OLPC, fixed-power, and strongest-classical frontiers to
figures/frontier.png. Self-contained (json + matplotlib only).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier-json", default=None,
                    help="path to a c2_frontiers_*.json (default: results/c2_frontiers_<regime>_gt<gt>.json)")
    ap.add_argument("--regime", default="leo550")
    ap.add_argument("--gt", type=float, default=6.5)
    ap.add_argument("--out", default="figures/frontier.png")
    a = ap.parse_args()

    fj = a.frontier_json or f"results/c2_frontiers_{a.regime}_gt{a.gt}.json"
    d = json.load(open(fj))

    plt.figure(figsize=(5.5, 4.0))
    series = [
        ("drl", "PPO (learned)", "o", "-"),
        ("olpc_adaptive", "OLPC (adaptive P0)", "s", "--"),
        ("strongest_classical", "greedy-PRB (strongest classical)", "^", "-."),
        ("fixed_power", "fixed power (naive)", "x", ":"),
    ]
    for key, label, mk, ls in series:
        rows = d.get(key) or []
        pts = sorted(((r["power_mw"], r["viol"]) for r in rows), key=lambda t: t[0])
        if not pts:
            continue
        xs = [p for p, _ in pts]
        ys = [1.0 - v for _, v in pts]     # satisfaction = 1 - violation
        plt.plot(xs, ys, ls, marker=mk, label=label)

    plt.xlabel("mean transmit power (mW)")
    plt.ylabel("SLA satisfaction (1 - violation)")
    plt.title(f"QoS-power frontier ({a.regime}, G/T={d.get('sat_gt_dbk', a.gt)} dB/K)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
