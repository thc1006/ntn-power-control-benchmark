#!/usr/bin/env python3
"""Smoke test for KalmanMPCController (sanity acceptance gates).
Checks: (a) no crash, (b) MONOTONIC power vs eps, (c) SMOOTH frontier (no old-MPC 0.13->0.49 jumps
at one power), (d) competitive with greedy."""
import numpy as np
from drl_trainer import RICEnvironment
from baselines import (KalmanMPCController, ModelBasedMPCController,
                       OLPCGreedyPRBController, evaluate_policy)


def env_factory():
    return RICEnvironment(max_steps=300,
                          fixed_regime={"max_elevation_deg": 60.0, "sat_altitude_km": 550.0})


SEEDS = list(range(10000, 10006))  # 6 held-out passes (smoke; full harvest uses 35)


def sweep(name, thunk_of, knobs):
    print(f"=== {name} ===", flush=True)
    rows = []
    for k in knobs:
        r = evaluate_policy(thunk_of(k), env_factory, SEEDS)
        rows.append((k, r.mean_power_mw, 1.0 - r.violation_rate))
        print(f"  knob={k:<7} P={r.mean_power_mw:7.1f} mW   sat={1.0 - r.violation_rate:.3f}", flush=True)
    return rows


kal = sweep("KalmanMPC eps-sweep (expect MONOTONIC power down, SMOOTH sat)",
            lambda eps: (lambda: KalmanMPCController(eps=eps)),
            [0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7])
old = sweep("old fragile MPC margin-sweep (contrast: jaggedness)",
            lambda m: (lambda: ModelBasedMPCController(margin_db=m)),
            [0.0, 1.0, 2.0, 4.0, 6.0, 8.0])
grd = sweep("greedy reference (p0-sweep)",
            lambda p0: (lambda: OLPCGreedyPRBController(p0_dbm=p0, objective="throughput")),
            [-125.0, -135.0, -145.0])


def peak(rows):
    return max(rows, key=lambda t: t[2])


kp, op, gp = peak(kal), peak(old), peak(grd)
powers = [p for _, p, _ in kal]
sats = [s for _, _, s in kal]
mono = all(powers[i] >= powers[i + 1] - 5.0 for i in range(len(powers) - 1))  # eps up -> power down (5mW noise slack)
maxjump = max(abs(sats[i] - sats[i + 1]) for i in range(len(sats) - 1))
oldjump = max(abs(old[i][2] - old[i + 1][2]) for i in range(len(old) - 1))

print("\n=== ACCEPTANCE (smoke) ===", flush=True)
print(f"  KalmanMPC peak sat {kp[2]:.3f} @ {kp[1]:.1f} mW   (frontier max adjacent-sat jump {maxjump:.3f})")
print(f"  old MPC   peak sat {op[2]:.3f} @ {op[1]:.1f} mW   (max adjacent-sat jump {oldjump:.3f})")
print(f"  greedy    peak sat {gp[2]:.3f} @ {gp[1]:.1f} mW")
print(f"  (a) no crash:                 PASS")
print(f"  (b) power monotonic vs eps:   {'PASS' if mono else 'FAIL'}  ({powers})")
print(f"  (c) smooth (maxjump < 0.25):  {'PASS' if maxjump < 0.25 else 'FAIL'}  (Kalman {maxjump:.3f} vs old {oldjump:.3f})")
print(f"  (d) competitive (peak>=greedy-0.02): {'PASS' if kp[2] >= gp[2] - 0.02 else 'FAIL'}  ({kp[2]:.3f} vs {gp[2]:.3f})")
allp = mono and (maxjump < 0.25) and (kp[2] >= gp[2] - 0.02)
print(f"\n  SMOKE VERDICT: {'PASS -> proceed to harvest' if allp else 'FAIL -> fix before harvest'}")
