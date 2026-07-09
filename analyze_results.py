#!/usr/bin/env python3
"""
Statistics + figures for the NTN PPO power-control paper.

Loads the PPO power-penalty sweep result JSONs (results/frontier/*.json), aggregates across
seeds with IQM + 95% (stratified) bootstrap CIs in the style of rliable (Agarwal et al.,
NeurIPS 2021, "Deep RL at the Edge of the Statistical Precipice", arXiv:2108.13264), and
emits the paper's core figures + a headline table whose every number traces back to the
raw result files (the headline<->raw audit).

We deliberately RE-IMPLEMENT the IQM + stratified percentile bootstrap rather than call the
rliable package: its pinned `arch` dependency is incompatible with this frozen stack and its
import raises. The fallback in iqm_ci() reproduces rliable's estimator faithfully and is the
one actually used here; we cite Agarwal et al. (2021) for the methodology.

Figures (matplotlib Agg, no display, no torch):
  F2 QoS-power Pareto : SLA-violation vs mean Tx power; DRL frontier (per power_weight, IQM
                        with 2-D 95% CI error bars) + baseline points; empirical Pareto-
                        efficient set ringed; hypervolume region shaded to the reference.
  F3 violation bars   : per-policy SLA-violation rate with 95% CI, plus a PAIRED bootstrap
                        test of DRL-best vs OLPC and vs max-power (P[DRL<baseline] + effect
                        size with CI).
  F4 cross-orbit OOS  : grouped violation bars for in-dist leo550 vs OOS leo1200 / lowelev
                        for the headline DRL policy (+ in-dist max-power reference), with the
                        generalization gap (OOS - in-dist) and its CI.

Tables:
  headline_table.json / headline_table.md : every reported number + the source files it came
                        from. Re-running this script reproduces them exactly (bootstrap seeded).

Usage:
  python analyze_results.py --sweep-dir results/frontier --out-dir figures --reps 10000

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""

import argparse
import glob
import json
import os
from collections import OrderedDict, defaultdict

import numpy as np

try:
    from rliable import library as rly
    from rliable import metrics
    RLIABLE = True
except Exception:
    RLIABLE = False


# --------------------------------------------------------------------------------------------
# Pre-registered physical anchors (NOT derived from the DRL results -> no data snooping).
# P_max = 23 dBm is baselines.TX_POWER_MAX_DBM (handheld UL power ceiling, TR 38.821).
# The hypervolume reference point is the worst feasible corner: max transmit power AND certain
# SLA failure (violation = 1.0, which is exactly the measured min-power baseline outcome).
# --------------------------------------------------------------------------------------------
P_MAX_DBM = 23.0
P_MAX_MW = 10.0 ** (P_MAX_DBM / 10.0)          # = 199.526 mW
REF_POWER_MW = P_MAX_MW                          # hypervolume reference: worst (highest) power
REF_VIOL = 1.0                                   # hypervolume reference: certain SLA violation

TRAIN_REGIME_DEFAULT = "leo550"
OOS_REGIMES = ["leo1200", "lowelev"]
# marker, colour, pretty-name for the analytic baselines
BASELINE_STYLE = OrderedDict([
    ("max_power", ("s", "C3", "max-power")),
    ("olpc",      ("D", "C2", "OLPC(alpha=1)")),
    ("min_power", ("v", "C7", "min-power")),
])


# ============================================================================================
# iqm_ci  --  KEEP VERBATIM (working IQM + percentile-bootstrap fallback; rliable when present)
# ============================================================================================
def iqm_ci(values, reps=5000):
    """Interquartile mean + 95% stratified bootstrap CI for a 1-D array of per-seed scores.
    Uses rliable when available (the 2026 standard), else a manual percentile bootstrap."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(x) == 0:
        return float("nan"), (float("nan"), float("nan"))
    if RLIABLE and len(x) >= 3:
        scores = {"m": x.reshape(-1, 1)}
        point, interval = rly.get_interval_estimates(
            scores, lambda d: np.array([metrics.aggregate_iqm(d)]), reps=reps)
        return float(point["m"][0]), (float(interval["m"][0, 0]), float(interval["m"][1, 0]))
    # manual IQM + percentile bootstrap fallback
    def _iqm(a):
        a = np.sort(a); n = len(a); lo, hi = int(0.25 * n), int(np.ceil(0.75 * n))
        return a[lo:hi].mean() if hi > lo else a.mean()
    boots = [_iqm(np.random.choice(x, len(x), replace=True)) for _ in range(reps)]
    return float(_iqm(x)), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


# ============================================================================================
# Aggregation primitives
# ============================================================================================
def _iqm(a):
    """Interquartile mean of a 1-D array (drops the top/bottom 25%)."""
    a = np.sort(np.asarray(a, dtype=np.float64).reshape(-1))
    n = len(a)
    if n == 0:
        return float("nan")
    lo, hi = int(0.25 * n), int(np.ceil(0.75 * n))
    return float(a[lo:hi].mean() if hi > lo else a.mean())


def summarize(values, reps=10000):
    """IQM (+95% bootstrap CI), mean and median for a 1-D sample. Non-finite values dropped."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        nan = float("nan")
        return dict(n=0, iqm=nan, ci=(nan, nan), mean=nan, median=nan)
    point, ci = iqm_ci(x, reps=reps)
    return dict(n=int(x.size), iqm=float(point), ci=(float(ci[0]), float(ci[1])),
                mean=float(x.mean()), median=float(np.median(x)))


def stratified_bootstrap(per_config, stat_fn, reps, rng):
    """rliable-style stratified bootstrap (Agarwal et al. 2021).

    per_config : {config_key: ndarray (n_seeds, k)} -- seeds are the resampling unit, resampled
                 WITH REPLACEMENT *within each config independently* (preserving per-config n),
                 so the task/config structure is respected.
    stat_fn    : maps a {config_key: ndarray} dict to a scalar aggregate.
    Returns (point_on_full_data, (lo95, hi95)).
    """
    point = stat_fn(per_config)
    boots = np.empty(reps, dtype=np.float64)
    keys = list(per_config)
    for b in range(reps):
        res = {}
        for k in keys:
            arr = per_config[k]
            n = arr.shape[0]
            res[k] = arr[rng.integers(0, n, size=n)] if n > 0 else arr
        boots[b] = stat_fn(res)
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return float(point), (float("nan"), float("nan"))
    return float(point), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def pareto_efficient_min(points):
    """Boolean mask of non-dominated rows for a (m,2) array, minimizing BOTH columns."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    eff = np.ones(n, dtype=bool)
    for i in range(n):
        if not eff[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if (pts[j, 0] <= pts[i, 0] and pts[j, 1] <= pts[i, 1]
                    and (pts[j, 0] < pts[i, 0] or pts[j, 1] < pts[i, 1])):
                eff[i] = False
                break
    return eff


def hypervolume_2d_min(points, ref):
    """Dominated hypervolume (area) of a 2-D minimization front w.r.t. nadir reference `ref`.

    Only points strictly better than `ref` on both axes contribute; the non-dominated subset is
    swept in order of ascending objective-0 (violation descending) and rectangles are unioned.
    Units here: mW x violation-fraction. Larger = a better-spread frontier toward (0 power, 0 viol).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts[(pts[:, 0] < ref[0]) & (pts[:, 1] < ref[1])]
    if len(pts) == 0:
        return 0.0
    eff = pts[pareto_efficient_min(pts)]
    eff = eff[np.argsort(eff[:, 0])]            # power ascending -> viol descending
    hv, prev_v = 0.0, ref[1]
    for p, v in eff:
        hv += (ref[0] - p) * (prev_v - v)
        prev_v = v
    return float(hv)


# ============================================================================================
# Load
# ============================================================================================
def load_sweep(sweep_dir):
    """Parse results/frontier/*.json into seed-aligned, provenance-tracked structures.

    Returns a dict with:
      pol[pw][regime]   = {"viol":[], "power":[], "thr":[], "energy":[], "seed":[], "files":[]}
      base[regime][nm]  = {"viol":[], "power":[], "thr":[], "energy":[], "seed":[], "files":[]}
      pol_dr[pw][regime]= same as pol but for domain-randomized runs (config.domain_randomize)
      files             = sorted list of all parsed file paths
    Baselines are stored under the regime they were evaluated on (config.train_regime); in the
    current harness that is ONLY the train regime, so OOS baselines are absent by construction.
    """
    def _node():
        return {"viol": [], "power": [], "thr": [], "energy": [], "seed": [], "files": []}

    pol = defaultdict(lambda: defaultdict(_node))
    pol_dr = defaultdict(lambda: defaultdict(_node))
    base = defaultdict(lambda: defaultdict(_node))
    files = sorted(glob.glob(os.path.join(sweep_dir, "*.json")))
    for fp in files:
        try:
            d = json.load(open(fp))
        except Exception as e:                  # skip a half-written file (sweep is live)
            print(f"  (skipping unreadable {os.path.basename(fp)}: {e})")
            continue
        cfg = d.get("config", {})
        pw = cfg.get("power_weight")
        seed = cfg.get("seed")
        train_regime = cfg.get("train_regime", TRAIN_REGIME_DEFAULT)
        dr = bool(cfg.get("domain_randomize", False))
        dst_pol = pol_dr if dr else pol
        for regime, r in d.get("policy", {}).items():
            node = dst_pol[pw][regime]
            node["viol"].append(r["violation_rate"])
            node["power"].append(r["mean_power_mw"])
            node["thr"].append(r["mean_throughput_mbps"])
            node["energy"].append(r.get("energy_per_mbit_mj", float("nan")))
            node["seed"].append(seed)
            node["files"].append(os.path.basename(fp))
        for name, r in d.get("baselines", {}).items():
            node = base[train_regime][name]
            node["viol"].append(r["violation_rate"])
            node["power"].append(r["mean_power_mw"])
            node["thr"].append(r["mean_throughput_mbps"])
            node["energy"].append(r.get("energy_per_mbit_mj", float("nan")))
            node["seed"].append(seed)
            node["files"].append(os.path.basename(fp))
    return {"pol": pol, "pol_dr": pol_dr, "base": base, "files": files}


def seed_aligned(node_a, node_b):
    """Align two metric nodes on their common seeds; returns (seeds, a_viol[], b_viol[])."""
    a = {s: v for s, v in zip(node_a["seed"], node_a["viol"])}
    b = {s: v for s, v in zip(node_b["seed"], node_b["viol"])}
    common = sorted(set(a) & set(b))
    return common, np.array([a[s] for s in common]), np.array([b[s] for s in common])


def per_config_powerviol(pol, regime):
    """{pw: ndarray (n_seeds, 2) of [power_mw, viol]} for the given regime (for HV bootstrap)."""
    out = {}
    for pw, regs in pol.items():
        node = regs.get(regime)
        if not node or not node["viol"]:
            continue
        out[pw] = np.column_stack([np.asarray(node["power"], float),
                                   np.asarray(node["viol"], float)])
    return out


# ============================================================================================
# Statistical tests
# ============================================================================================
def paired_vs_constant(drl_seed_viol, baseline_viol, reps, rng):
    """DRL-vs-baseline where the analytic baseline is deterministic across training seeds.

    Effect size = IQM(DRL viol) - baseline_viol (negative => DRL violates LESS). The per-seed
    pairing collapses to a one-sample bootstrap of the DRL distribution against the fixed
    baseline value (the baseline shares the SAME held-out eval seeds, so it is a paired contrast
    with zero baseline variance). P[DRL<baseline] is the bootstrap mass with effect < 0.
    """
    x = np.asarray(drl_seed_viol, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    n = len(x)
    nan = float("nan")
    if n == 0 or not np.isfinite(baseline_viol):
        return dict(n=n, baseline=float(baseline_viol), effect=nan, ci=(nan, nan), p_drl_less=nan)
    diffs = np.array([_iqm(x[rng.integers(0, n, size=n)]) - baseline_viol for _ in range(reps)])
    return dict(n=n, baseline=float(baseline_viol),
                effect=float(_iqm(x) - baseline_viol),
                ci=(float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
                p_drl_less=float(np.mean(diffs < 0.0)))


def generalization_gap(node_in, node_oos, reps, rng):
    """Paired (same seed, same model) OOS - in-dist violation gap, IQM with bootstrap CI."""
    seeds, a, b = seed_aligned(node_in, node_oos)   # a=in-dist, b=oos
    nan = float("nan")
    n = len(seeds)
    if n == 0:
        return dict(n=0, gap=nan, ci=(nan, nan), p_worse=nan,
                    in_iqm=nan, oos_iqm=nan, seeds=[])
    d = b - a
    boots = np.array([_iqm(d[rng.integers(0, n, size=n)]) for _ in range(reps)])
    return dict(n=n, gap=float(_iqm(d)),
                ci=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
                p_worse=float(np.mean(boots > 0.0)),
                in_iqm=_iqm(a), oos_iqm=_iqm(b), seeds=seeds)


# ============================================================================================
# Stats cache  --  compute every per-config summary ONCE so the console, figures and table all
# read identical numbers (no re-drawn bootstrap CIs between a figure's error bar and the table).
# ============================================================================================
def precompute_stats(pol, base, reps):
    """Returns (pstats, bstats):
        pstats[pw][regime][metric] = summarize(...)   metric in {viol, power, thr}
        bstats[regime][name][metric] = summarize(...)
    Call exactly once with the global RNG already seeded -> fully reproducible and consistent."""
    def node_stats(node):
        return {m: summarize(node[m], reps) for m in ("viol", "power", "thr")}
    pstats = {pw: {rg: node_stats(nd) for rg, nd in regs.items()} for pw, regs in pol.items()}
    bstats = {rg: {nm: node_stats(nd) for nm, nd in names.items()} for rg, names in base.items()}
    return pstats, bstats


def _node_ok(s):
    """True if a per-node stats dict {viol,power,thr -> summary} has >=1 seed."""
    return bool(s) and s.get("viol", {}).get("n", 0) > 0


# ============================================================================================
# Figures
# ============================================================================================
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def make_F2_pareto(pstats, bstats, train_regime, hv_point, out_path):
    """QoS-power Pareto: DRL frontier (IQM, 2-D CI) + baselines; efficient set ringed; HV shaded.

    A zoomed inset resolves the DRL frontier + near-max-power baselines, which the full-range
    main axes compress against the min-power anchor at violation = 1.0. All point/CI values come
    from the precomputed stats cache, so error bars match the headline table exactly.
    """
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6.0, 4.4))

    # ---- DRL frontier points (one per power_weight), with 2-D 95% CI error bars
    drl = []        # (pw, pi, pci, vi, vci)
    for pw in sorted(pstats, reverse=True):
        s = pstats.get(pw, {}).get(train_regime)
        if not _node_ok(s):
            continue
        pi, pci = s["power"]["iqm"], s["power"]["ci"]
        vi, vci = s["viol"]["iqm"], s["viol"]["ci"]
        drl.append((pw, pi, pci, vi, vci))

    # ---- analytic baselines
    bs = bstats.get(train_regime, {})
    bpts = []       # (mk, col, pretty, pi, vi)
    for name, (mk, col, pretty) in BASELINE_STYLE.items():
        s = bs.get(name)
        if not _node_ok(s):
            continue
        bpts.append((mk, col, pretty, s["power"]["iqm"], s["viol"]["iqm"]))

    # ---- empirical Pareto-efficient set over EVERYTHING plotted
    labelled = [(pi, vi) for _, pi, _, vi, _ in drl] + [(pi, vi) for *_, pi, vi in bpts]
    eff_pts = np.empty((0, 2))
    if labelled:
        allp = np.array(labelled)
        eff_pts = allp[pareto_efficient_min(allp)]

    def draw(target, primary):
        """Plot frontier + baselines + efficient rings on `target` (legend labels only if primary)."""
        if drl:
            xs = [pi for _, pi, _, _, _ in drl]; ys = [vi for _, _, _, vi, _ in drl]
            xerr = [[pi - pci[0], pci[1] - pi] for _, pi, pci, _, _ in drl]
            yerr = [[vi - vci[0], vci[1] - vi] for _, _, _, vi, vci in drl]
            o = np.argsort(xs)
            target.errorbar(np.array(xs)[o], np.array(ys)[o],
                            xerr=np.array(xerr)[o].T, yerr=np.array(yerr)[o].T,
                            fmt="o-", capsize=3, lw=1.4, ms=5, color="C0", zorder=3,
                            label="PPO power-penalty (ours)" if primary else None)
        for mk, col, pretty, pi, vi in bpts:
            target.scatter([pi], [vi], marker=mk, s=80, color=col, edgecolor="k",
                           linewidth=0.5, zorder=4, label=pretty if primary else None)
        if len(eff_pts):
            target.scatter(eff_pts[:, 0], eff_pts[:, 1], s=190, facecolors="none",
                           edgecolors="k", linewidths=1.6, zorder=5,
                           label="Pareto-efficient" if primary else None)
            ef = eff_pts[np.argsort(eff_pts[:, 0])]
            if len(ef) >= 2:
                target.step(ef[:, 0], ef[:, 1], where="post", color="0.4", ls="--", lw=1.0, zorder=2)

    draw(ax, primary=True)

    # ---- hypervolume reference + shaded dominated region of the DRL frontier
    ax.scatter([REF_POWER_MW], [REF_VIOL], marker="*", s=130, color="k", zorder=4,
               label=f"HV ref ({REF_POWER_MW:.0f} mW, {REF_VIOL:g})")
    if drl:
        fpts = np.array([[pi, vi] for _, pi, _, vi, _ in drl])
        ef = fpts[pareto_efficient_min(fpts)]; ef = ef[np.argsort(ef[:, 0])]
        prev_v = REF_VIOL
        for p, v in ef:
            ax.add_patch(plt.Rectangle((p, v), REF_POWER_MW - p, prev_v - v,
                                       color="C0", alpha=0.07, zorder=0))
            prev_v = v
        ax.text(0.72, 0.86, f"DRL-frontier\nHV = {hv_point:.2f} mW$\\cdot$viol",
                transform=ax.transAxes, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))

    ax.set_xlabel("mean transmit power (mW)")
    ax.set_ylabel("SLA-violation rate")
    ax.set_title(f"QoS-power Pareto ({train_regime})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))

    # ---- zoomed inset on the frontier + near-max-power baselines (exclude the viol~1 anchor).
    # Window spans the CI extremes so error-bar caps are not clipped.
    cx, cy = [], []
    for _, pi, pci, vi, vci in drl:
        cx += [pci[0], pci[1]]; cy += [vci[0], vci[1]]
    for *_, pi, vi in bpts:
        if vi < 0.9:
            cx.append(pi); cy.append(vi)
    if len(cx) >= 2:
        padx = max(2.0, 0.08 * (max(cx) - min(cx) + 1e-9))
        pady = max(0.004, 0.12 * (max(cy) - min(cy) + 1e-9))
        axin = ax.inset_axes([0.10, 0.30, 0.46, 0.42])
        draw(axin, primary=False)
        axin.set_xlim(min(cx) - padx, max(cx) + padx)
        axin.set_ylim(min(cy) - pady, max(cy) + pady)
        axin.tick_params(labelsize=6)
        axin.set_title("frontier detail", fontsize=7)
        axin.grid(alpha=0.3)
        ax.indicate_inset_zoom(axin, edgecolor="0.5", alpha=0.6)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_F3_violation_bars(pstats, bstats, train_regime, best_pw, tests, out_path):
    """Per-policy violation bar with 95% CI; annotate paired DRL-best vs baselines."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels, vals, los, his, cols = [], [], [], [], []

    for pw in sorted(pstats, reverse=True):
        s = pstats.get(pw, {}).get(train_regime)
        if not _node_ok(s):
            continue
        vi, vci = s["viol"]["iqm"], s["viol"]["ci"]
        labels.append(f"PPO\npw={pw:g}" + ("\n(best)" if pw == best_pw else ""))
        vals.append(vi); los.append(vi - vci[0]); his.append(vci[1] - vi)
        cols.append("C0" if pw != best_pw else "navy")
    bs = bstats.get(train_regime, {})
    for name, (_, col, pretty) in BASELINE_STYLE.items():
        s = bs.get(name)
        if not _node_ok(s):
            continue
        vi, vci = s["viol"]["iqm"], s["viol"]["ci"]
        labels.append(pretty.split("(")[0])    # short axis label (drop "(alpha=1)")
        vals.append(vi)
        los.append(vi - vci[0]); his.append(vci[1] - vi); cols.append(col)

    x = np.arange(len(labels))
    ax.bar(x, vals, yerr=[los, his], capsize=4, color=cols, edgecolor="k", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("SLA-violation rate (IQM, 95% CI)")
    ax.set_title(f"Per-policy SLA violation ({train_regime})")
    ax.grid(axis="y", alpha=0.3)

    # annotate the paired-bootstrap tests
    lines = []
    for tgt, t in tests.items():
        if t is None or not np.isfinite(t["effect"]):
            continue
        lines.append(f"DRL-best vs {tgt}: P(DRL<base)={t['p_drl_less']:.2f}, "
                     f"d={t['effect']:+.3f} [{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}]")
    if lines:
        ax.text(0.5, 0.97, "\n".join(lines), transform=ax.transAxes, ha="center", va="top",
                fontsize=7.5, bbox=dict(boxstyle="round", fc="lightyellow", ec="0.7", alpha=0.9))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_F4_cross_orbit(pstats, pstats_dr, bstats, train_regime, best_pw, gaps, out_path):
    """Grouped violation bars across in-dist + OOS regimes for the headline DRL policy.

    max-power baseline shown where evaluated (in-dist only, by harness construction); the
    domain-randomized DRL arm is overlaid if such runs exist.
    """
    plt = _mpl()
    regimes = [train_regime] + OOS_REGIMES
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    groups = np.arange(len(regimes))

    series = []   # (label, color, [(viol, lo, hi) per regime or None])
    def collect(src, pw):
        out = []
        for rg in regimes:
            s = src.get(pw, {}).get(rg)
            if _node_ok(s):
                vi, vci = s["viol"]["iqm"], s["viol"]["ci"]
                out.append((vi, vi - vci[0], vci[1] - vi))
            else:
                out.append(None)
        return out
    series.append((f"PPO pw={best_pw:g} (naive)", "C0", collect(pstats, best_pw)))
    if best_pw in pstats_dr:
        series.append((f"PPO pw={best_pw:g} (+DR)", "C4", collect(pstats_dr, best_pw)))
    # max-power baseline per regime (present only where evaluated)
    base_series = []
    for rg in regimes:
        s = bstats.get(rg, {}).get("max_power")
        if _node_ok(s):
            vi, vci = s["viol"]["iqm"], s["viol"]["ci"]
            base_series.append((vi, vi - vci[0], vci[1] - vi))
        else:
            base_series.append(None)
    series.append(("max-power", "C3", base_series))

    nb = len(series)
    width = 0.8 / nb
    for i, (label, col, vals) in enumerate(series):
        xs = groups + (i - (nb - 1) / 2.0) * width
        for g, cell in enumerate(vals):
            if cell is None:
                ax.text(xs[g], 0.01, "n/a", rotation=90, ha="center", va="bottom",
                        fontsize=6, color="0.5")
                continue
            v, lo, hi = cell
            ax.bar(xs[g], v, width=width * 0.95, yerr=[[lo], [hi]], capsize=3,
                   color=col, edgecolor="k", linewidth=0.4,
                   label=label if g == 0 else None)

    # generalization-gap annotations over the OOS groups (for the naive DRL policy)
    for rg, g in zip(OOS_REGIMES, range(1, len(regimes))):
        gp = gaps.get(rg)
        if gp and np.isfinite(gp["gap"]):
            ax.annotate(f"gap +{gp['gap']:.3f}\n[{gp['ci'][0]:+.3f},{gp['ci'][1]:+.3f}]",
                        xy=(groups[g], gp["oos_iqm"]), xytext=(groups[g], min(0.98, gp["oos_iqm"] + 0.08)),
                        ha="center", fontsize=7,
                        bbox=dict(boxstyle="round", fc="mistyrose", ec="0.7", alpha=0.9))

    ax.set_xticks(groups)
    ax.set_xticklabels([f"{r}\n({'in-dist' if r == train_regime else 'OOS'})" for r in regimes])
    ax.set_ylabel("SLA-violation rate (IQM, 95% CI)")
    ax.set_title("Cross-orbit generalization (headline DRL policy)")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ============================================================================================
# Headline table (json + md) with raw-file provenance
# ============================================================================================
def _fmt_ci(point, ci, p="{:.3f}"):
    return f"{p.format(point)} [{p.format(ci[0])}, {p.format(ci[1])}]"


def _json_default(o):
    """Serialize stray numpy scalars/arrays as numbers (never silently null them in the audit)."""
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"unserializable {type(o).__name__} in headline table: {o!r}")


def build_headline(data, pstats, bstats, train_regime, best_pw, tests, gaps, hv, reps):
    pol, base = data["pol"], data["base"]
    rows = []

    # 1) in-distribution per-policy QoS-power (numbers from the cache; files from raw data)
    for pw in sorted(pstats, reverse=True):
        s = pstats.get(pw, {}).get(train_regime)
        if not _node_ok(s):
            continue
        sv, sp, st = s["viol"], s["power"], s["thr"]
        rows.append(OrderedDict(
            section="in_distribution", policy=f"PPO(pw={pw:g})", regime=train_regime,
            n_seeds=sv["n"], headline=(pw == best_pw),
            violation_iqm=sv["iqm"], violation_ci=list(sv["ci"]),
            violation_mean=sv["mean"], violation_median=sv["median"],
            power_mw_iqm=sp["iqm"], power_mw_ci=list(sp["ci"]),
            throughput_mbps_iqm=st["iqm"],
            source_files=sorted(set(pol.get(pw, {}).get(train_regime, {}).get("files", [])))))
    bs = bstats.get(train_regime, {})
    for name in BASELINE_STYLE:
        s = bs.get(name)
        if not _node_ok(s):
            continue
        sv, sp, st = s["viol"], s["power"], s["thr"]
        rows.append(OrderedDict(
            section="in_distribution", policy=name, regime=train_regime,
            n_seeds=sv["n"], headline=False,
            violation_iqm=sv["iqm"], violation_ci=list(sv["ci"]),
            violation_mean=sv["mean"], violation_median=sv["median"],
            power_mw_iqm=sp["iqm"], power_mw_ci=list(sp["ci"]),
            throughput_mbps_iqm=st["iqm"],
            note="analytic baseline: deterministic across training seeds (zero variance)",
            source_files=sorted(set(base.get(train_regime, {}).get(name, {}).get("files", [])))))

    # 2) paired tests DRL-best vs baselines
    best_files = sorted(set(pol[best_pw][train_regime]["files"])) if best_pw in pol else []
    for tgt, t in tests.items():
        if t is None:
            continue
        bfiles = sorted(set(base.get(train_regime, {}).get(tgt, {}).get("files", [])))
        rows.append(OrderedDict(
            section="paired_test", test=f"PPO(pw={best_pw:g}) vs {tgt}", regime=train_regime,
            n_seeds=t["n"], baseline_violation=t["baseline"],
            effect_size_iqm_diff=t["effect"], effect_ci=list(t["ci"]),
            p_drl_lt_baseline=t["p_drl_less"],
            interpretation="effect<0 and P>~0.95 => DRL violates significantly less",
            source_files=sorted(set(best_files + bfiles))))

    # 3) cross-orbit generalization gaps (naive DRL headline policy)
    for rg, gp in gaps.items():
        if gp is None:
            continue
        node = pol.get(best_pw, {}).get(rg, {})
        in_node = pol.get(best_pw, {}).get(train_regime, {})
        rows.append(OrderedDict(
            section="generalization", policy=f"PPO(pw={best_pw:g})",
            comparison=f"{rg} (OOS) - {train_regime} (in-dist)", n_seeds=gp["n"],
            in_dist_violation_iqm=gp["in_iqm"], oos_violation_iqm=gp["oos_iqm"],
            gen_gap_iqm=gp["gap"], gen_gap_ci=list(gp["ci"]),
            p_oos_worse=gp["p_worse"],
            source_files=sorted(set(in_node.get("files", []) + node.get("files", [])))))

    # 4) hypervolume of the DRL frontier
    pw_files = sorted({f for pw in pol for f in pol[pw].get(train_regime, {}).get("files", [])})
    rows.append(OrderedDict(
        section="hypervolume", metric="DRL-frontier dominated hypervolume", regime=train_regime,
        reference_point={"power_mw": REF_POWER_MW, "violation": REF_VIOL},
        reference_note="pre-registered nadir: P_max=23 dBm power AND certain SLA violation",
        units="mW * violation-fraction",
        hypervolume=hv[0], hypervolume_ci=list(hv[1]),
        n_power_weights=len([pw for pw in pol if pol[pw].get(train_regime, {}).get("viol")]),
        source_files=pw_files))

    meta = OrderedDict(
        train_regime=train_regime, headline_power_weight=best_pw,
        bootstrap_reps=reps, aggregator="IQM + 95% percentile bootstrap CI (Agarwal et al. 2021)",
        rliable_package="unavailable (arch dep incompatible) -> faithful re-implementation used",
        n_result_files=len(data["files"]),
        all_source_files=sorted(os.path.basename(f) for f in data["files"]))
    return {"meta": meta, "rows": rows}


def write_markdown(headline, out_path):
    m = headline["meta"]; rows = headline["rows"]
    L = []
    L.append("# Headline table — NTN PPO power control\n")
    L.append(f"- train regime: **{m['train_regime']}**  | headline power_weight: **{m['headline_power_weight']:g}**")
    L.append(f"- aggregator: {m['aggregator']}, {m['bootstrap_reps']} reps")
    L.append(f"- rliable: {m['rliable_package']}")
    L.append(f"- result files parsed: **{m['n_result_files']}**")
    L.append("\nEvery number below is computed by `analyze_results.py` from the listed raw files "
             "(headline<->raw audit). Re-running the CLI reproduces them exactly (bootstrap seeded).\n")

    L.append("## 1. In-distribution QoS-power (IQM [95% CI]; mean/median)\n")
    L.append("| policy | n | violation IQM [95% CI] | mean | median | power mW IQM [CI] | thr Mbps | source files |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["section"] != "in_distribution":
            continue
        tag = " **(headline)**" if r.get("headline") else ""
        L.append("| {p}{t} | {n} | {v} | {mn:.3f} | {md:.3f} | {pw} | {thr:.3f} | {src} |".format(
            p=r["policy"], t=tag, n=r["n_seeds"],
            v=_fmt_ci(r["violation_iqm"], r["violation_ci"]),
            mn=r["violation_mean"], md=r["violation_median"],
            pw=_fmt_ci(r["power_mw_iqm"], r["power_mw_ci"], "{:.1f}"),
            thr=r["throughput_mbps_iqm"], src=", ".join(r["source_files"])))

    L.append("\n## 2. Paired bootstrap tests: DRL-best vs baselines\n")
    L.append("| test | n | baseline viol | effect (IQM diff) [95% CI] | P(DRL<baseline) | source files |")
    L.append("|---|---|---|---|---|---|")
    for r in rows:
        if r["section"] != "paired_test":
            continue
        L.append("| {t} | {n} | {b:.3f} | {e} | {p:.3f} | {src} |".format(
            t=r["test"], n=r["n_seeds"], b=r["baseline_violation"],
            e=_fmt_ci(r["effect_size_iqm_diff"], r["effect_ci"]),
            p=r["p_drl_lt_baseline"], src=", ".join(r["source_files"])))

    L.append("\n## 3. Cross-orbit generalization gap (OOS - in-dist), headline DRL policy\n")
    L.append("| comparison | n | in-dist viol | OOS viol | gen-gap [95% CI] | P(OOS worse) | source files |")
    L.append("|---|---|---|---|---|---|---|")
    for r in rows:
        if r["section"] != "generalization":
            continue
        L.append("| {c} | {n} | {i:.3f} | {o:.3f} | {g} | {p:.3f} | {src} |".format(
            c=r["comparison"], n=r["n_seeds"], i=r["in_dist_violation_iqm"], o=r["oos_violation_iqm"],
            g=_fmt_ci(r["gen_gap_iqm"], r["gen_gap_ci"]), p=r["p_oos_worse"],
            src=", ".join(r["source_files"])))

    L.append("\n## 4. Hypervolume of the DRL frontier\n")
    for r in rows:
        if r["section"] != "hypervolume":
            continue
        L.append(f"- reference point (pre-registered nadir): power = {r['reference_point']['power_mw']:.3f} mW, "
                 f"violation = {r['reference_point']['violation']:g}")
        L.append(f"- **hypervolume = {r['hypervolume']:.4f}** "
                 f"[{r['hypervolume_ci'][0]:.4f}, {r['hypervolume_ci'][1]:.4f}] {r['units']} "
                 f"(over {r['n_power_weights']} power_weight(s))")
        L.append(f"- source files: {', '.join(r['source_files'])}")
    L.append("")
    open(out_path, "w").write("\n".join(L))


# ============================================================================================
# Main
# ============================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", default="results/frontier")
    ap.add_argument("--train-regime", default=TRAIN_REGIME_DEFAULT)
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--reps", type=int, default=10000, help="bootstrap replications")
    ap.add_argument("--bootstrap-seed", type=int, default=0, help="rng seed for reproducibility")
    args = ap.parse_args()

    np.random.seed(args.bootstrap_seed)              # for iqm_ci's global-rng bootstrap
    rng = np.random.default_rng(args.bootstrap_seed)  # for the new stratified/paired bootstraps
    tr = args.train_regime

    data = load_sweep(args.sweep_dir)
    if not data["files"]:
        print(f"no result JSONs in {args.sweep_dir}")
        return
    os.makedirs(args.out_dir, exist_ok=True)
    pol, pol_dr, base = data["pol"], data["pol_dr"], data["base"]
    print(f"loaded {len(data['files'])} result files; rliable={'on' if RLIABLE else 'fallback (re-impl)'}; "
          f"reps={args.reps}")

    # ---- compute every per-config summary ONCE (seeded) so figures==table==console exactly
    pstats, bstats = precompute_stats(pol, base, args.reps)
    pstats_dr = precompute_stats(pol_dr, {}, args.reps)[0] if pol_dr else {}

    pws_present = sorted([pw for pw in pstats if _node_ok(pstats[pw].get(tr))], reverse=True)
    print(f"power_weights present @ {tr}: {[f'{p:g}' for p in pws_present]} "
          f"(DR runs: {sorted(pstats_dr) if pstats_dr else 'none'})")
    if not pws_present:
        print(f"no DRL policy rows for regime {tr}; nothing to do")
        return

    # headline DRL policy = lowest in-distribution IQM violation (best deployed QoS operating point)
    best_pw = min(pws_present, key=lambda pw: pstats[pw][tr]["viol"]["iqm"])
    print(f"headline DRL policy: pw={best_pw:g} "
          f"(in-dist viol IQM={pstats[best_pw][tr]['viol']['iqm']:.3f})")

    # ---- paired tests: DRL-best vs OLPC and vs max-power (own bootstrap on per-seed arrays)
    bnode = base.get(tr, {})
    tests = OrderedDict()
    for tgt in ("olpc", "max_power"):
        bn = bnode.get(tgt)
        tests[tgt] = (paired_vs_constant(pol[best_pw][tr]["viol"], _iqm(bn["viol"]), args.reps, rng)
                      if bn and bn["viol"] else None)

    # ---- generalization gaps for the headline policy (paired per seed)
    gaps = OrderedDict()
    for rg in OOS_REGIMES:
        oos = pol.get(best_pw, {}).get(rg)
        gaps[rg] = (generalization_gap(pol[best_pw][tr], oos, args.reps, rng)
                    if oos and oos["viol"] else None)

    # ---- hypervolume of the DRL frontier (stratified bootstrap over seeds within each pw)
    per_cfg = per_config_powerviol(pol, tr)
    def _hv_stat(pc):
        pts = [[_iqm(arr[:, 0]), _iqm(arr[:, 1])] for arr in pc.values() if arr.shape[0] > 0]
        return hypervolume_2d_min(np.array(pts), (REF_POWER_MW, REF_VIOL)) if pts else 0.0
    hv = stratified_bootstrap(per_cfg, _hv_stat, args.reps, rng)

    # ---- console summary (all from the cache)
    print(f"\n{'policy':<16}{'n':>3}  {'viol IQM[95%CI]':<26}{'power mW IQM[95%CI]':<26}{'thr':>7}")
    for pw in pws_present:
        s = pstats[pw][tr]
        vi, vci = s["viol"]["iqm"], s["viol"]["ci"]; pi, pci = s["power"]["iqm"], s["power"]["ci"]
        print(f"{'PPO(pw=%g)' % pw:<16}{s['viol']['n']:>3}  "
              f"{vi:.3f} [{vci[0]:.3f},{vci[1]:.3f}]      "
              f"{pi:7.1f} [{pci[0]:.0f},{pci[1]:.0f}]      {s['thr']['iqm']:.3f}")
    for name in BASELINE_STYLE:
        s = bstats.get(tr, {}).get(name)
        if not _node_ok(s):
            continue
        vi, vci = s["viol"]["iqm"], s["viol"]["ci"]; pi, pci = s["power"]["iqm"], s["power"]["ci"]
        print(f"{name:<16}{s['viol']['n']:>3}  {vi:.3f} [{vci[0]:.3f},{vci[1]:.3f}]      "
              f"{pi:7.1f} [{pci[0]:.0f},{pci[1]:.0f}]")
    print(f"\nDRL-frontier hypervolume = {hv[0]:.4f} [{hv[1][0]:.4f}, {hv[1][1]:.4f}] "
          f"mW*viol  (ref={REF_POWER_MW:.1f}mW, viol={REF_VIOL:g})")
    for tgt, t in tests.items():
        if t:
            print(f"paired DRL-best vs {tgt}: P(DRL<base)={t['p_drl_less']:.3f}, "
                  f"effect={t['effect']:+.3f} [{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}]")
    for rg, gp in gaps.items():
        if gp:
            print(f"gen-gap {rg}: +{gp['gap']:.3f} [{gp['ci'][0]:+.3f},{gp['ci'][1]:+.3f}] "
                  f"(in {gp['in_iqm']:.3f} -> OOS {gp['oos_iqm']:.3f}), P(worse)={gp['p_worse']:.3f}")

    # ---- figures (consume the cache -> error bars identical to the table)
    figs = {
        "F2_pareto.png": lambda p: make_F2_pareto(pstats, bstats, tr, hv[0], p),
        "F3_violation.png": lambda p: make_F3_violation_bars(pstats, bstats, tr, best_pw, tests, p),
        "F4_cross_orbit.png": lambda p: make_F4_cross_orbit(pstats, pstats_dr, bstats, tr, best_pw, gaps, p),
    }
    for fname, fn in figs.items():
        path = os.path.join(args.out_dir, fname)
        try:
            fn(path)
            print(f"wrote {path}")
        except Exception as e:
            import traceback
            print(f"(figure {fname} skipped: {e})")
            traceback.print_exc()

    # ---- headline table (json + md)
    headline = build_headline(data, pstats, bstats, tr, best_pw, tests, gaps, hv, args.reps)
    jpath = os.path.join(args.out_dir, "headline_table.json")
    mpath = os.path.join(args.out_dir, "headline_table.md")
    json.dump(headline, open(jpath, "w"), indent=2, default=_json_default)
    write_markdown(headline, mpath)
    print(f"wrote {jpath}\nwrote {mpath}")


if __name__ == "__main__":
    main()
