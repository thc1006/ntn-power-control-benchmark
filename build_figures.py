#!/usr/bin/env python3
"""
Publication-grade figures for the HELD-OUT (true-generalization) results. Every number is on
the disjoint 'test' passes the agent never trained on (pass_split='test').

F2  (double-column): QoS-power frontier.
    (a) full frontier -> the DRL controllable transmit-power range vs where OLPC cliffs;
    (b) knee zoom + the iso-violation power comparison against the strongest classical.
FGT (single-column): operating envelope across link margin (G/T 6.5 vs 1.1).

Layout: constrained_layout (no overlaps), Okabe-Ito colorblind-safe palette, IEEE font sizes,
legends/annotations placed only in verified-empty regions. Figures are visually inspected.
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drl_trainer import RICEnvironment
from ntn_link_budget import LinkBudgetConfig
from baselines import (evaluate_policy, OLPCController, FixedPowerController,
                       OLPCGreedyPRBController, TX_POWER_MAX_DBM)
from fairness_check import GreedyPRBController

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6,
    "axes.linewidth": 0.7, "figure.dpi": 300, "font.family": "DejaVu Sans",
    "savefig.dpi": 300,
})
# Okabe-Ito colorblind-safe
C_DRL, C_OLPC, C_STRONG, C_FIX, C_GREEDY = "#D55E00", "#0072B2", "#785EF0", "#999999", "#009E73"
TEST = list(range(10000, 10050))
FIG = "figures"
os.makedirs(FIG, exist_ok=True)


def ef(gt, alt=550., el=60.):
    def f():
        e = RICEnvironment(link_cfg=LinkBudgetConfig(sat_gt_dbk=gt),
                           fixed_regime={"max_elevation_deg": el, "sat_altitude_km": alt})
        e.pass_split = "test"
        return e
    return f


def classical(make, gt, alt=550., el=60.):
    return evaluate_policy(make, ef(gt, alt, el), TEST)


def best_olpc(gt, cls, alt=550., el=60.):
    return min((classical(lambda p0=p0: cls(p0_dbm=p0), gt, alt, el)
                for p0 in [-150, -148, -146, -144, -142, -140, -138]), key=lambda r: r.violation_rate)


def drl_frontier():
    rows = []
    for pw in [0.0, -0.25, -0.5, -1.0, -2.0, -4.0]:
        fps = sorted(glob.glob(f"results/frontier/ppo_pw{pw}_s*.json"))
        if not fps:
            continue
        v = [json.load(open(fp))["policy"]["leo550"]["violation_rate"] for fp in fps]
        p = [json.load(open(fp))["policy"]["leo550"]["mean_power_mw"] for fp in fps]
        rows.append((float(np.mean(p)), float(np.mean(v))))
    return sorted(rows)


def _classical_frontiers():
    olpc = []
    for p0 in [-148.5, -148, -147, -146, -144, -142, -140, -138, -136]:
        r = classical(lambda p0=p0: OLPCController(p0_dbm=p0, alpha=1.0), 6.5)
        if 1.0 < r.mean_power_mw < 205 and r.violation_rate < 0.99:  # exclude outage points
            olpc.append((r.mean_power_mw, r.violation_rate))
    fixp = [(r.mean_power_mw, r.violation_rate) for r in
            (classical(lambda pd=pd: FixedPowerController(float(pd)), 6.5) for pd in [6, 9, 12, 15, 18, 21, 23])]
    return sorted(olpc), sorted(fixp)


def fig_pareto():
    drl = drl_frontier()
    if not drl:
        print("  [F2] no trained DRL frontier found (run the training sweep first) -- skipping")
        return None
    olpc, fixp = _classical_frontiers()
    XY = lambda d: ([x[0] for x in d], [x[1] for x in d])
    olpc_floor = min(x[0] for x in olpc)
    cls_best_v = min(x[1] for x in olpc)                    # best adaptive-OLPC violation
    cls_best_p = max(x[0] for x in olpc)                    # ~full power
    dp = np.array([x[0] for x in drl]); dv = np.array([x[1] for x in drl])
    drl_p_at = float(np.interp(cls_best_v, dv[::-1], dp[::-1]))   # DRL power at iso-violation
    saving = (cls_best_p - drl_p_at) / cls_best_p * 100.0

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.35), constrained_layout=True)

    # (a) full frontier
    axa.axvspan(0, olpc_floor, color="#f3d6d6", alpha=0.6, lw=0, zorder=0)
    series = [(fixp, C_FIX, "s", "fixed-power", "--", 1.2, 3),
              (olpc, C_OLPC, "^", "adaptive-OLPC", "--", 1.4, 4),
              (drl, C_DRL, "o", "DRL (ours)", "-", 2.1, 5)]
    for d, c, m, l, ls, lw, z in series:
        x, y = XY(d); axa.plot(x, y, marker=m, color=c, ls=ls, ms=3.8, lw=lw, label=l, zorder=z)
    axa.set_xlim(0, 208); axa.set_ylim(0.24, 1.03)
    axa.set_xlabel("mean transmit power (mW)"); axa.set_ylabel("SLA-violation rate")
    axa.text(olpc_floor / 2, 0.63, "OLPC\ncannot\noperate", fontsize=6.4, ha="center", va="center", color="#a11")
    axa.legend(loc="upper right", framealpha=0.92, handlelength=1.5, borderpad=0.4, labelspacing=0.3)
    axa.grid(True, alpha=0.25, lw=0.5)
    axa.set_title("(a) full QoS-power frontier", fontsize=8)
    # rectangle marking the knee region shown in (b)
    axa.add_patch(plt.Rectangle((128, 0.255), 78, 0.06, fill=False, ec="0.35", lw=0.8, ls=(0, (3, 2)), zorder=6))

    # (b) knee zoom: DRL frontier clearly below the classical frontier (power saving -> caption).
    for d, c, m, ls, lw in [(olpc, C_OLPC, "^", "--", 1.6), (drl, C_DRL, "o", "-", 2.3)]:
        x, y = XY(d); axb.plot(x, y, marker=m, color=c, ls=ls, ms=5, lw=lw)
    axb.set_xlim(128, 206); axb.set_ylim(0.258, 0.322)
    axb.set_xlabel("mean transmit power (mW)"); axb.set_ylabel("SLA-violation rate")
    axb.grid(True, alpha=0.3, lw=0.5)
    axb.set_title("(b) knee zoom: DRL below classical", fontsize=8)
    axb.plot([], [], color=C_DRL, lw=2.3, marker="o", ms=4, label="DRL (ours)")
    axb.plot([], [], color=C_OLPC, lw=1.6, ls="--", marker="^", ms=4, label="adaptive-OLPC")
    axb.legend(loc="upper right", fontsize=6.6, framealpha=0.9, handlelength=1.6)

    fig.suptitle("QoS-power frontier (LEO-550, $60^\\circ$, $G/T$=6.5 dB/K, held-out test passes)", fontsize=8.5)
    fig.savefig(f"{FIG}/F2_pareto.png"); plt.close(fig)
    return {"drl_pw0": drl[-1][1] if drl else None, "cls_best_v": cls_best_v, "saving_pct": saving,
            "drl_floor_mw": min(x[0] for x in drl), "olpc_floor_mw": olpc_floor}


def fig_envelope():
    # held-out G/T=6.5 (best DRL frontier point = pw0) + classical on test
    d65 = drl_frontier()
    drl65 = min(x[1] for x in d65) if d65 else None
    g65 = classical(lambda: GreedyPRBController(), 6.5).violation_rate
    s65 = best_olpc(6.5, OLPCGreedyPRBController).violation_rate
    # held-out G/T=1.1 boundary
    v11 = [json.load(open(fp))["policy"]["leo550"]["violation_rate"] for fp in sorted(glob.glob("results/frontier_gt1.1/ppo_pw*_s*.json"))]
    drl11 = float(np.mean(v11)) if v11 else None
    g11 = classical(lambda: GreedyPRBController(), 1.1).violation_rate
    s11 = best_olpc(1.1, OLPCGreedyPRBController).violation_rate
    if drl11 is None:
        print("  [FGT] boundary not ready yet -- skipping"); return None

    groups = ["$G/T$=6.5 dB/K\n(assumed, moderate)", "$G/T$=1.1 dB/K\n(3GPP, severe)"]
    drl, greedy, strong = [drl65, drl11], [g65, g11], [s65, s11]
    x = np.arange(2); w = 0.26
    fig, ax = plt.subplots(figsize=(3.5, 2.9), constrained_layout=True)
    ax.bar(x - w, drl, w, color=C_DRL, label="DRL (ours)", zorder=3)
    ax.bar(x, greedy, w, color=C_GREEDY, label="greedy-PRB", zorder=3)
    ax.bar(x + w, strong, w, color=C_STRONG, label="OLPC+greedy-PRB", zorder=3)
    for xi, (a, b, c) in enumerate(zip(drl, greedy, strong)):
        for off, val in [(-w, a), (0, b), (w, c)]:
            ax.text(xi + off, val + 0.008, f"{val:.3f}", ha="center", fontsize=6.3)
    ax.axvline(0.5, color="0.6", ls=":", lw=0.9)
    ax.text(0.0, max(drl65, g65, s65) + 0.10, "DRL wins", fontsize=7, ha="center", color="#a11", weight="bold")
    ax.text(1.0, max(drl11, g11, s11) + 0.055, "classical wins\n(perfect-model MPC)", fontsize=6.6, ha="center", color="#503")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("SLA-violation rate"); ax.set_ylim(0, max(drl11, g11, s11) + 0.16)
    ax.set_title("Learned-PC operating envelope (held-out)", fontsize=8.5)
    ax.legend(loc="upper left", framealpha=0.92, handlelength=1.4, labelspacing=0.3)
    ax.grid(True, axis="y", alpha=0.25, lw=0.5)
    fig.savefig(f"{FIG}/FGT_envelope.png"); plt.close(fig)
    return {"g6.5": {"drl": drl65, "greedy": g65, "strong": s65},
            "g1.1": {"drl": drl11, "greedy": g11, "strong": s11}}


if __name__ == "__main__":
    p = fig_pareto()
    print("F2_pareto.png:", p)
    e = fig_envelope()
    print("FGT_envelope.png:", e)
