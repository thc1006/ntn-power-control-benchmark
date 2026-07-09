#!/usr/bin/env python3
"""
Operating-envelope / crossover evaluation: a statistically careful comparison of the
learned policy against the strongest classical, closed-loop, and model-based baselines
on held-out orbital passes.

Statistics: a cluster-bootstrap over the 35 distinct held-out passes; a hierarchical
seed x pass bootstrap so each confidence interval carries both pass and training-seed
variance; paired resampling (the same passes for both controllers); Holm correction
across the whole baseline family; graded SLA-satisfaction recomputed from per-step
info; and operating points selected on the training passes only.

Each baseline has its own knob grid, matched to the policy's training power and
paired-tested, so a superiority or equivalence claim must survive the strongest foe.
Point estimates are mean-based so the per-bin policy and baseline means reconcile with
their difference and its CI; the region flag comes from the measured baseline test
satisfaction rather than a hardcoded power floor; the residual test power gap is
reported (only called "matched" when it is below one grid step); a guard asserts that
the models' training G/T equals the requested G/T; and a graded-margin difference is
reported alongside the binary difference that carries the inference.

Refs: Agarwal et al. 2021 (rliable); Patterson et al. 2023; Jordan et al. 2024.
"""
import argparse
import collections
import glob
import json
import re

import numpy as np

from drl_trainer import RICEnvironment
from ntn_geometry import SGP4PassLibrary
from ntn_link_budget import LinkBudgetConfig, SLACriteria
from baselines import (OLPCController, OLPCGreedyPRBController, ModelBasedMPCController, KalmanMPCController,
                       ClosedLoopTPCController, RLController)

REGIME = {"max_elevation_deg": 60.0, "sat_altitude_km": 550.0}
SLA = SLACriteria()
MHQ = 4       # HARQ depth of the eval env (sensitivity); must match the arm's trained models
BMAX = 0.1    # SLA bler_max for eval env + graded metric + baselines; must match the models (0.15 robustness)


# --------------------------------------------------------------------------------------------------
# Verified-correct helpers# --------------------------------------------------------------------------------------------------
def mkenv(gt):
    kw = {"fixed_regime": REGIME}
    cfg_kw = {"max_harq_tx": MHQ}            # eval under the same HARQ depth the models trained on
    if gt is not None:
        cfg_kw["sat_gt_dbk"] = gt
    kw["link_cfg"] = LinkBudgetConfig(**cfg_kw)
    kw["sla"] = SLACriteria(bler_max=BMAX)   # eval SLA must match the models' training bler_max
    return RICEnvironment(**kw)


def _graded_sat(info):
    """Graded SLA-margin satisfaction (1 - viol_penalty), recomputed from step info to match
    drl_trainer._calculate_reward exactly (worst of throughput / SINR / BLER deficits)."""
    thr_def = max(0.0, (SLA.throughput_min_mbps - info["throughput_dl"]) / SLA.throughput_min_mbps)
    sinr_def = max(0.0, (SLA.sinr_min_db - info["sinr_db"]) / 10.0)
    bler_def = max(0.0, (info["bler"] - SLA.bler_max) / (1.0 - SLA.bler_max))
    return 1.0 - min(1.0, max(thr_def, sinr_def, bler_def))


def eval_pass(env, make_ctrl, pass_index, fading_seed):
    """One rollout on a SPECIFIC pass + fading realization -> (binary_sat, graded_sat, mean power mW)."""
    obs, _ = env.reset(seed=fading_seed, options={"pass_index": int(pass_index)})
    ctrl = make_ctrl()
    b, g, pw, n, done = 0.0, 0.0, [], 0, False
    while not done:
        gs = env.geom.state_at(env.current_step, env.cfg.carrier_freq_hz)
        a = ctrl(obs, gs, env.cfg)
        obs, _, term, trunc, info = env.step(a)
        b += 0.0 if info["violation"] else 1.0
        g += _graded_sat(info)
        pw.append(info["tx_power_mw"]); n += 1
        done = term or trunc
    return b / n, g / n, float(np.mean(pw))


def eval_controller(make_ctrl, passes, fading_seeds, gt):
    """Per-pass fading-averaged (binary_sat[P], graded_sat[P], power[P]) over the given `passes`."""
    env = mkenv(gt)
    B, G, W = np.zeros(len(passes)), np.zeros(len(passes)), np.zeros(len(passes))
    for i, j in enumerate(passes):
        bs, gs, ws = [], [], []
        for fs in fading_seeds:
            b, g, w = eval_pass(env, make_ctrl, j, fs)
            bs.append(b); gs.append(g); ws.append(w)
        B[i], G[i], W[i] = np.mean(bs), np.mean(gs), np.mean(ws)
    return B, G, W


def load_ppo(stem, gt):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
    model = PPO.load(stem + ".zip", device="cpu")
    vn = VecNormalize.load(stem + "_vecnorm.pkl", DummyVecEnv([lambda: mkenv(gt)]))
    vn.training = False
    return model, vn


def hier_paired(base_P, ppo_SP, rng, reps=10000):
    """Hierarchical paired difference D = mean_pass( BASE - mean_seed(PPO) ), cluster-resampling
    passes AND resampling PPO seeds (propagates BOTH pass and seed variance,
    paired resampling, unbiased). Returns (D, two-sided p, ci) where ci = {95:(lo,hi), 90:(lo,hi)}
    -- the 95% CI is for superiority, the 90% CI is the alpha=0.05 TOST band."""
    P = len(base_P); S = ppo_SP.shape[0]
    base = float(np.mean(base_P - ppo_SP.mean(0)))
    est = np.empty(reps)
    for r in range(reps):
        pi = rng.integers(0, P, P); si = rng.integers(0, S, S)
        est[r] = base_P[pi].mean() - ppo_SP[np.ix_(si, pi)].mean()
    lo95, hi95, lo90, hi90 = np.percentile(est, [2.5, 97.5, 5.0, 95.0])
    p = 2.0 * min(float(np.mean(est <= 0.0)), float(np.mean(est >= 0.0)))
    return base, min(1.0, p), {95: (float(lo95), float(hi95)), 90: (float(lo90), float(hi90))}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i]); adj[i] = min(1.0, run)
    return adj


# --------------------------------------------------------------------------------------------------
# The family of classical baselines (each with its own knob grid)
# --------------------------------------------------------------------------------------------------
def make_baselines(grid_step, include_mpc):
    p0 = np.round(np.arange(-120.0, -151.5, -grid_step), 1)           # OLPC target-power knob (dBm)
    tpc = np.round(np.arange(-9.0, 16.5, 1.5), 1)                     # closed-loop SINR-target knob (dB)
    # FAIR family: OLPC(prb4) = fixed-PRB open-loop; greedy-thr = adaptive-PRB
    # open-loop; CL-TPC = 3GPP TS 38.213 closed-loop TPC, the ONLY FADING-AWARE classical (it tracks the
    # measured-SINR error each step -> ~1-step AR(1) fade prediction), which addresses the reviewer gap
    # that all prior baselines were fading-blind mean-channel planners. greedy-SLA is DROPPED: it was
    # byte-identical to greedy-thr here (per-PRB SINR is invariant under the OLPC power law until
    # saturation, so its SLA-margin objective collapses to throughput), so it only duplicated a Holm
    # hypothesis (probe-verified). MPC = informed model-based, free power x PRB grid (its own margin knob).
    bl = [("OLPC(prb4)", lambda k: OLPCController(p0_dbm=float(k)), p0),
          ("greedy-thr", lambda k: OLPCGreedyPRBController(p0_dbm=float(k), objective="throughput"), p0),
          ("CL-TPC", lambda k: ClosedLoopTPCController(p0_dbm=-158.0, sinr_target_db=float(k)), tpc)]
    if include_mpc:                                                    # informed model-based (Kalman + chance-constraint)
        eps = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 0.6, 0.8])
        bl.append(("MPC", lambda k: KalmanMPCController(eps=float(k)), eps))
    return bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/frontier", help="converged PPO frontier dir")
    ap.add_argument("--gt", type=float, default=None, help="satellite G/T dB/K (must match the models)")
    ap.add_argument("--n-train", type=int, default=40, help="train passes for knob* selection")
    ap.add_argument("--kf-train", type=int, default=2, help="fading realizations per train pass")
    ap.add_argument("--kf-test", type=int, default=4, help="fading realizations per test pass")
    ap.add_argument("--reps", type=int, default=10000, help="hierarchical bootstrap resamples")
    ap.add_argument("--only-pw", type=float, default=None)
    ap.add_argument("--max-seeds", type=int, default=0)
    ap.add_argument("--grid-step", type=float, default=0.5, help="OLPC P0 grid step dB")
    ap.add_argument("--mpc", action="store_true", help="also compare vs ModelBasedMPC (slow)")
    ap.add_argument("--max-harq-tx", type=int, default=4, help="HARQ depth of the eval env (must match the models)")
    ap.add_argument("--seed-lo", type=int, default=0, help="min PPO seed index (per-box subset)")
    ap.add_argument("--seed-hi", type=int, default=999, help="max PPO seed index (per-box subset)")
    ap.add_argument("--bler-max", type=float, default=0.1, help="SLA bler_max (h=1 robustness arm 0.15; must match models)")
    ap.add_argument("--elev", type=float, default=60.0, help="C3 OOS: max-elevation regime (deg); 60 = in-dist")
    ap.add_argument("--alt", type=float, default=550.0, help="C3 OOS: satellite altitude regime (km); 550 = in-dist")
    a = ap.parse_args()
    gt = a.gt
    REGIME["max_elevation_deg"] = a.elev   # C3 OOS: override eval orbital regime (mkenv reads the REGIME global)
    REGIME["sat_altitude_km"] = a.alt
    print(f"cross-orbit regime  elev={a.elev}deg  alt={a.alt}km  ({'in-dist' if a.elev==60.0 and a.alt==550.0 else 'OOS'})")
    rng = np.random.default_rng(20260702)

    global MHQ, BMAX, SLA
    MHQ = a.max_harq_tx
    BMAX = a.bler_max
    SLA = SLACriteria(bler_max=BMAX)          # graded metric (_graded_sat) + region gates use this
    import baselines as _bl                   # keep the classical baselines' SLA threshold in sync
    _bl._SLA = SLACriteria(bler_max=BMAX)

    # --- G/T and HARQ-depth footgun guards (refuse wrong-regime policies) ---
    jsons = sorted(glob.glob(f"{a.dir}/ppo_pw*_s*.json"))
    if jsons:
        c0 = json.load(open(jsons[0])).get("config", {})
        cfg_gt = c0.get("sat_gt")
        norm = lambda x: "6.5" if x is None else f"{float(x):.4g}"
        if norm(cfg_gt) != norm(gt):
            raise SystemExit(f"G/T MISMATCH: models in {a.dir} trained at sat_gt={cfg_gt} but --gt={gt}. "
                             "Refusing (would evaluate wrong-G/T policies).")
        cfg_h = c0.get("max_harq_tx")            # None == older keyless models
        if cfg_h is None:
            # Keyless dirs cannot self-certify their HARQ depth -> WARN and trust the
            # --max-harq-tx flag (the caller must match --dir to --max-harq-tx).
            print(f"WARNING: {a.dir} models are keyless (older config); ASSUMING max_harq_tx="
                  f"{a.max_harq_tx} from the flag -- verify the dir matches the intended HARQ depth.")
        elif int(cfg_h) != a.max_harq_tx:
            raise SystemExit(f"HARQ MISMATCH: models in {a.dir} trained at max_harq_tx={int(cfg_h)} but "
                             f"--max-harq-tx={a.max_harq_tx}. Refusing (would eval under wrong HARQ depth).")
        cfg_b = float(c0.get("bler_max", 0.1))   # keyless == pre-robustness models == 0.1
        if abs(cfg_b - a.bler_max) > 1e-9:
            raise SystemExit(f"BLER_MAX MISMATCH: models in {a.dir} trained at bler_max={cfg_b} but "
                             f"--bler-max={a.bler_max}. Refusing (would eval under wrong SLA ceiling).")

    lib = SGP4PassLibrary()
    test_passes = [int(x) for x in lib.pool_indices(a.alt, a.elev, "test")]   # C3: pool is regime-specific
    train_passes = [int(x) for x in lib.pool_indices(a.alt, a.elev, "train")][:a.n_train]
    fs_train = list(range(30000, 30000 + a.kf_train))
    fs_test = list(range(40000, 40000 + a.kf_test))
    baselines = make_baselines(a.grid_step, a.mpc)

    stems = sorted(g[:-4] for g in glob.glob(f"{a.dir}/ppo_pw*_s*.zip"))
    by_pw = collections.defaultdict(list)
    for s in stems:
        m = re.search(r"_pw(-?\d+(?:\.\d+)?)_s(\d+)(?:_[a-z0-9]+)?$", s)   # optional trailing _<regime>
        if m and a.seed_lo <= int(m.group(2)) <= a.seed_hi:      # per-box seed-subset filter
            by_pw[float(m.group(1))].append(s)
    if not by_pw:
        raise SystemExit(f"no PPO models (ppo_pw*_s*.zip) in {a.dir}")
    pws = sorted(by_pw) if a.only_pw is None else [a.only_pw]

    # --- each baseline's TRAIN-power curve (action power is deterministic in fading -> kf=1) ---
    bl_train_pw = {}
    for name, make, grid in baselines:
        bl_train_pw[name] = {float(k): float(eval_controller(
            lambda k=k, make=make: make(k), train_passes, fs_train[:1], gt)[2].mean()) for k in grid}

    print(f"harvest_eval  dir={a.dir}  G/T={gt or 'default(6.5)'}  | {len(test_passes)} distinct test "
          f"passes x {a.kf_test} fading; select on {len(train_passes)} train; {a.reps} resamples; "
          f"baselines={[b[0] for b in baselines]}")

    SESOI = 0.02       # TOST: smallest satisfaction effect of interest for a statistical "equivalent"
    rows, pvals, ppo_frontier = [], [], []
    for pw in pws:
        seeds_stems = by_pw[pw][:a.max_seeds] if a.max_seeds else by_pw[pw]
        if not seeds_stems:
            print(f"{pw:>6}  (no models)"); continue
        ppo_train_p, ppo_train_b, ppo_bin, ppo_grd, ppo_tst_p = [], [], [], [], []
        for st in seeds_stems:
            mv = load_ppo(st, gt)
            Btr, _, Wtr = eval_controller(lambda mv=mv: RLController(*mv), train_passes, fs_train, gt)
            B, G, W = eval_controller(lambda mv=mv: RLController(*mv), test_passes, fs_test, gt)
            ppo_train_p.append(Wtr.mean()); ppo_train_b.append(Btr.mean())
            ppo_bin.append(B); ppo_grd.append(G); ppo_tst_p.append(W.mean())
        ppo_bin = np.stack(ppo_bin); ppo_grd = np.stack(ppo_grd)
        ptrn = float(np.mean(ppo_train_p)); pptp = float(np.mean(ppo_tst_p)); ppb = float(ppo_bin.mean())
        ptrb = float(np.mean(ppo_train_b))            # PPO TRAIN binary sat (sample-split selection)
        ppo_frontier.append((pptp, ppb, ppo_bin, ptrb, ptrn))   # (tstP, tstSat, [S,P], trnSat, trnP)
        for name, make, grid in baselines:
            kstar = min(grid, key=lambda k: abs(bl_train_pw[name][float(k)] - ptrn))  # matched on TRAIN
            ob, og, ow = eval_controller(lambda make=make, kstar=kstar: make(kstar), test_passes, fs_test, gt)
            db, p, ci = hier_paired(ob, ppo_bin, rng, a.reps)            # binary (primary)
            dg, _, _ = hier_paired(og, ppo_grd, rng, a.reps)            # graded margin (secondary, reported)
            lo, hi = ci[95]; lo90, hi90 = ci[90]
            oltp = float(ow.mean()); olb = float(ob.mean()); gap = abs(pptp - oltp)
            grid_mw = pptp * (10.0 ** (a.grid_step / 10.0) - 1.0)
            region = ("BL-outage" if olb < 0.10 else
                      "matched" if gap <= grid_mw else "gap>grid")
            # TOST at alpha=0.05 uses the 90% CI; equivalence only meaningful at matched power.
            equiv = "equiv" if (region == "matched" and lo90 > -SESOI and hi90 < SESOI) else ""
            rows.append([pw, name, pptp, oltp, gap, ppb, olb, db, lo, hi, dg, region, equiv])
            pvals.append(p)
    padj = holm(np.array(pvals)) if pvals else []
    print(f"{'pw':>6} {'baseline':>12} {'PPOtstP':>8} {'BLtstP':>7} {'gap':>4} {'PPObin':>7} {'BLbin':>6} "
          f"{'Dbin':>7} {'95%CI':>16} {'Dgrad':>7} {'pHolm':>7} {'region':>9} {'TOST':>6}")
    for r, pa in zip(rows, padj):
        pw, name, pptp, oltp, gap, ppb, olb, db, lo, hi, dg, region, equiv = r
        print(f"{pw:>6} {name:>12} {pptp:>8.0f} {oltp:>7.0f} {gap:>4.0f} {ppb:>7.3f} {olb:>6.3f} "
              f"{db:>+7.3f} [{lo:>+.3f},{hi:>+.3f}] {dg:>+7.3f} {pa:>7.3f} {region:>9} {equiv:>6}")
    print(f"=> Dbin=(BL-PPO) binary sat, Dgrad=graded-margin sat; Dbin>0 & 95%CI-excl-0 & pHolm<.05 => "
          f"classical>PPO; <0 => PPO>classical. TOST 'equiv' (matched only) = 90%CI within +-{SESOI}. "
          f"BL-outage = classical in outage (PPO-only band).")

    # === satisfaction-power PARETO FRONTIER (descriptive) + SAMPLE-SPLIT dominance test ===
    # To avoid double-dipping: BOTH PPO's anchor point AND each baseline's dominating knob are
    # selected on the TRAIN passes; the paired CI is then evaluated on the DISJOINT TEST passes and Holm-
    # corrected across baselines. This removes the winner's-curse an all-on-test selection would suffer.
    # The verdict stays EXPLORATORY (single highest-power anchor) -- the inferential crossover claim is
    # the matched-power table above.
    if ppo_frontier:
        ppo_pts = sorted(ppo_frontier, key=lambda t: t[0])                    # by test power (display)
        ppo_best = max(ppo_frontier, key=lambda t: t[3])                      # anchor: max TRAIN sat
        ppo_pk = max(ppo_frontier, key=lambda t: t[1])                        # PPO PEAK by test sat (deploy)
        print("\n=== PARETO FRONTIER (each method at own operating points) ===")
        print("  PPO (test)  : " + "  ".join(f"{int(round(t[0]))}:{t[1]:.3f}" for t in ppo_pts))
        print(f"  PPO peak {int(round(ppo_pk[0]))}mW/{ppo_pk[1]:.3f} ; train-selected anchor "
              f"{int(round(ppo_best[0]))}mW/{ppo_best[1]:.3f} (train-sat {ppo_best[3]:.3f}, "
              f"train-P {int(round(ppo_best[4]))}mW)")
        fdom = []                                                            # (name, teP, teSat, D, ci, p)
        for name, make, grid in baselines:
            gg = np.asarray(grid, dtype=float)                              # FIX: each baseline's OWN knob
            npts = min(len(gg), 13 if name == "MPC" else 40)               # fine for fast baselines so the
            idx = np.unique(np.linspace(0, len(gg) - 1, npts).round().astype(int))  # peak-vs-peak isn't
            fsub = gg[idx]                                                  # aliased (MPC coarser: slow)
            tr, te = [], []
            for k in fsub:
                bt, _, wt = eval_controller(lambda k=k, make=make: make(k), train_passes, fs_train, gt)
                be, _, we = eval_controller(lambda k=k, make=make: make(k), test_passes, fs_test, gt)
                tr.append((float(wt.mean()), float(bt.mean())))
                te.append((float(we.mean()), float(be.mean()), be))
            order = sorted(range(len(fsub)), key=lambda i: te[i][0])
            print(f"  {name:11}(te): " + "  ".join(f"{int(round(te[i][0]))}:{te[i][1]:.3f}" for i in order))
            bp = max(range(len(fsub)), key=lambda i: te[i][1])             # baseline PEAK (deployment point)
            pk_rel = "BL-peak>=PPO-peak" if te[bp][1] >= ppo_pk[1] - 1e-9 else "PPO-peak>BL-peak"
            print(f"    peak: {name} {int(round(te[bp][0]))}mW/{te[bp][1]:.3f} vs PPO {int(round(ppo_pk[0]))}"
                  f"mW/{ppo_pk[1]:.3f}  [{pk_rel}]")
            # dominators chosen on TRAIN vs the (frugal) PPO anchor; disjoint-test CI (exploratory)
            cand = [i for i in range(len(fsub))
                    if tr[i][1] >= ppo_best[3] - 1e-9 and tr[i][0] <= ppo_best[4] + 1e-9]
            if not cand:
                print(f"    => no {name} knob TRAIN-dominates the (frugal) PPO anchor")
                continue
            bi = max(cand, key=lambda i: tr[i][1])                           # strongest dominator on TRAIN
            d, p, ci = hier_paired(te[bi][2], ppo_best[2], rng, a.reps)      # CI on the DISJOINT test set
            fdom.append((name, te[bi][0], te[bi][1], d, ci, p))
        fadj = holm(np.array([x[5] for x in fdom])) if fdom else []          # multiplicity across baselines
        for x, pa in zip(fdom, fadj):
            name, teP, teSat, d, ci, _ = x; lo, hi = ci[95]
            verdict = "dominates (test 95%CI>0 & Holm<.05)" if (lo > 0 and pa < 0.05) else "NOT confirmed = TIE"
            print(f"    => {name} {int(round(teP))}mW/{teSat:.3f} vs PPO anchor: D={d:+.3f} "
                  f"95%CI[{lo:+.3f},{hi:+.3f}] pHolm={pa:.3f} -> {verdict}")
        print("=> exploratory (train-selected anchor) (single highest-power anchor; TRAIN-selected knobs, DISJOINT-test CI, "
              "Holm). The inferential crossover claim is the matched-power table above.")


if __name__ == "__main__":
    main()
