#!/usr/bin/env python3
"""
Workhorse: train a PPO power-control policy at a given power-penalty weight and
seed, evaluate the trained policy through the shared harness against the pre-registered
baselines (in-distribution + cross-orbit OOS), and save a results JSON.

Single-process, CPU policy (the env is the bottleneck, the MLP is tiny) so the launcher can
run one job per core (4-wide on this box). Eval seeds are disjoint from training (held out).

Usage:
  python train_power_control.py --power-weight -0.5 --seed 0 --timesteps 300000 --train-regime leo550
  python train_power_control.py --power-weight -2.0 --seed 1 --domain-randomize

Author: Hsiu-Chi Tsai (ORCID 0000-0001-7421-8027)
"""

import argparse
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from drl_trainer import RICEnvironment
from ntn_link_budget import LinkBudgetConfig, SLACriteria
from baselines import (
    evaluate_policy, RLController, OLPCController, FixedPowerController,
    TX_POWER_MAX_DBM, TX_POWER_MIN_DBM,
)

# Orbital-geometry regimes (train one, test on the others for cross-orbit OOS / C3).
REGIMES = {
    "leo550": {"max_elevation_deg": 60.0, "sat_altitude_km": 550.0},
    "leo1200": {"max_elevation_deg": 60.0, "sat_altitude_km": 1200.0},
    "lowelev": {"max_elevation_deg": 20.0, "sat_altitude_km": 550.0},
    "highelev": {"max_elevation_deg": 85.0, "sat_altitude_km": 550.0},
}


def reward_weights(power_weight: float) -> dict:
    # Violation-primary: the (margin-based) SLA-violation penalty is the DOMINANT term, so the
    # agent's first job is to MEET the SLA, not to maximize raw throughput; throughput is a
    # small bounded bonus (throughput_ref=3 Mbps caps thr_norm ~ [0,1]); power is the swept
    # Pareto knob. A throughput-dominated reward made the agent over-reach on MCS/PRB and
    # ignore violations (validate_pw0: viol 0.73 > max-power 0.41 at full power).
    return {"throughput": TP_WEIGHT, "latency": -0.05, "bler": -0.5, "power": power_weight, "violation": -2.0}


# Throughput reward weight (--tp-weight; set 0 for a PURE-violation-minimizing agent, which is
# the fair comparison to a violation-tuned OLPC on the SLA-violation metric).
TP_WEIGHT = 0.2


# Optional satellite G/T override (set by --sat-gt; None -> env default 6.5 dB/K). 1.1 dB/K is
# the 3GPP-exact Set-1 LEO value (harder link) used for the G/T-sensitivity ablation.
SAT_GT = None


# HARQ retransmission depth: residual (delivered) BLER = first_tx_BLER^MAX_HARQ_TX. Default
# 4 == NR default == prior behaviour, so h=4 runs are byte-identical to the committed frontier. The
# sensitivity arm retrains at h in {1,2} to test whether the DRL-vs-classical verdict is robust to the
# HARQ assumption (h=1 == the no-HARQ regime where "more power hurts").
MAX_HARQ_TX = 4


# SLA block-error ceiling (bler_max). Default 0.1 == prior behaviour. The h=1 headline's robustness arm
# retrains at 0.15 (looser than the ~10% AMC first-tx target) to check the DRL win is not an artifact of
# the AMC-target == SLA-threshold coincidence.
BLER_MAX = 0.1


def make_env(power_weight: float, domain_randomize: bool, regime: str,
             pass_split: str = None) -> RICEnvironment:
    kw = dict(reward_weights=reward_weights(power_weight),
              domain_randomize=domain_randomize, fixed_regime=REGIMES[regime])
    # Always thread the HARQ depth (default 4 == prior behaviour); add sat_gt only when overridden.
    cfg_kw = {"max_harq_tx": MAX_HARQ_TX}
    if SAT_GT is not None:
        cfg_kw["sat_gt_dbk"] = SAT_GT
    kw["link_cfg"] = LinkBudgetConfig(**cfg_kw)
    kw["sla"] = SLACriteria(bler_max=BLER_MAX)     # bler_max default 0.1 == prior; 0.15 = robustness arm
    env = RICEnvironment(**kw)
    env.pass_split = pass_split   # 'train' for learning, 'test' for held-out eval (disjoint passes)
    return env


def train(power_weight, seed, timesteps, domain_randomize, train_regime, device="cpu",
          lr=3e-4, ent_coef=0.01, net_arch=(128, 128), algo="ppo", log_std_init=-0.7, gamma=0.99):
    # TRAIN only on held-out-'train' passes; the agent never sees a 'test' pass.
    venv = DummyVecEnv([lambda: make_env(power_weight, domain_randomize, train_regime, pass_split="train")])
    venv.seed(seed)
    # VecNormalize (obs + return): the single highest-impact stabilizer -- it removes the
    # per-seed gradient-scale variance from the heterogeneous-unit state (SINR/CQI/throughput/
    # power) that drove the bimodal learn-or-collapse (Andrychowicz 2006.05990).
    # norm_reward only for ON-policy PPO. For OFF-policy SAC the replay buffer would store rewards
    # normalized with drifting running stats (an SB3 caveat) -> unfair handicap; SAC uses raw
    # rewards + auto entropy. obs normalization is applied to BOTH.
    venv = VecNormalize(venv, norm_obs=True, norm_reward=(algo != "sac"), clip_obs=10.0, gamma=0.99)
    if algo == "sac":
        # Off-policy continuous-control learner (2nd family for the benchmark). Auto entropy
        # temperature; shares VecNormalize + net_arch so the comparison isolates the algorithm.
        from stable_baselines3 import SAC
        model = SAC(
            "MlpPolicy", venv, seed=seed,
            learning_rate=lr, buffer_size=200_000, batch_size=256,
            tau=0.005, gamma=gamma, ent_coef="auto", learning_starts=1000,
            train_freq=1, gradient_steps=1,
            policy_kwargs={"net_arch": list(net_arch)},
            device=device, verbose=0,
        )
    else:
        model = PPO(
            "MlpPolicy", venv, seed=seed,
            n_steps=2048, batch_size=256, n_epochs=10,
            gamma=gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=ent_coef,
            learning_rate=lr, max_grad_norm=0.5,
            # log_std_init (initial action std) is a top-leverage PPO knob (Andrychowicz 2006.05990);
            # exposed so the matched-budget tuning search can sweep it.
            policy_kwargs={"net_arch": list(net_arch), "log_std_init": log_std_init},
            device=device, verbose=0,
        )
    model.learn(total_timesteps=timesteps)
    return model, venv


def eval_on(make_controller, regime, eval_seeds, split="test"):
    """Evaluate on held-out 'test' passes, or 'train' passes for hyperparameter selection."""
    return evaluate_policy(make_controller, lambda: make_env(0.0, False, regime, pass_split=split), eval_seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power-weight", type=float, default=-0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--domain-randomize", action="store_true")
    ap.add_argument("--train-regime", default="leo550", choices=list(REGIMES))
    ap.add_argument("--eval-seeds", type=int, default=10)
    ap.add_argument("--oos-regimes", default="leo550,leo1200,lowelev")
    ap.add_argument("--sat-gt", type=float, default=None,
                    help="satellite G/T override dB/K (1.1 = 3GPP-exact harder link; None = env default 6.5)")
    ap.add_argument("--tp-weight", type=float, default=0.2,
                    help="throughput reward weight; set 0 for a pure-violation-minimizing agent")
    ap.add_argument("--save-model", action="store_true",
                    help="persist the trained PPO model + VecNormalize stats next to --out (repro/re-eval)")
    ap.add_argument("--device", default="cpu", help="torch device for PPO ('cpu' or 'cuda')")
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"], help="RL learner family")
    ap.add_argument("--log-std-init", type=float, default=-0.7, help="PPO initial log action std (tuning knob)")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount factor (tuning knob)")
    ap.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate (fair-tuning sweep knob)")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="PPO entropy coefficient (exploration)")
    ap.add_argument("--arch", default="128,128", help="policy/value MLP widths, comma-separated")
    ap.add_argument("--eval-split", default="test", choices=["train", "test"],
                    help="pass split for eval: 'train' = hyperparameter selection, 'test' = held-out")
    ap.add_argument("--max-harq-tx", type=int, default=4,
                    help="HARQ retransmissions; residual BLER = first_tx^h (sensitivity: 1=no-HARQ, 4=NR default)")
    ap.add_argument("--bler-max", type=float, default=0.1,
                    help="SLA block-error ceiling (h=1 headline robustness arm: 0.15 loosens above the AMC target)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global SAT_GT, TP_WEIGHT, MAX_HARQ_TX, BLER_MAX
    SAT_GT = args.sat_gt
    TP_WEIGHT = args.tp_weight
    MAX_HARQ_TX = args.max_harq_tx
    BLER_MAX = args.bler_max

    t0 = time.time()
    net_arch = tuple(int(x) for x in args.arch.split(","))
    model, venv = train(args.power_weight, args.seed, args.timesteps,
                        args.domain_randomize, args.train_regime, device=args.device,
                        lr=args.lr, ent_coef=args.ent_coef, net_arch=net_arch, algo=args.algo,
                        log_std_init=args.log_std_init, gamma=args.gamma)
    venv.training = False  # freeze VecNormalize stats for evaluation
    train_s = time.time() - t0

    eval_seeds = list(range(10_000, 10_000 + args.eval_seeds))  # held out from training
    results = {
        "config": vars(args), "train_seconds": round(train_s, 1),
        "policy": {}, "baselines": {},
    }
    for regime in args.oos_regimes.split(","):
        results["policy"][regime] = eval_on(lambda: RLController(model, venv), regime, eval_seeds, split=args.eval_split).as_dict()
    for name, mk in [
        ("max_power", lambda: FixedPowerController(TX_POWER_MAX_DBM)),
        ("min_power", lambda: FixedPowerController(TX_POWER_MIN_DBM)),
        # Default P0=-76 dBm SATURATES to P_max here (== max_power); labelled so no reader mistakes
        # it for the fair baseline. The tuned swept-P0 OLPC + greedy-OLPC frontier is build_c2_frontiers.py.
        ("olpc_p0-76_saturated", lambda: OLPCController(alpha=1.0)),
        ("olpc_p0-147_tuned", lambda: OLPCController(p0_dbm=-147.0)),
    ]:
        results["baselines"][name] = eval_on(mk, args.train_regime, eval_seeds, split=args.eval_split).as_dict()

    out = args.out or f"results/ppo_pw{args.power_weight}_s{args.seed}_{args.train_regime}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    if args.save_model:
        stem = out[:-5] if out.endswith(".json") else out
        model.save(stem + ".zip")            # PPO weights
        venv.save(stem + "_vecnorm.pkl")     # VecNormalize stats -- required to re-eval the policy

    p = results["policy"][args.train_regime]
    b = results["baselines"]["max_power"]
    print(f"[done {train_s:.0f}s] {out}")
    print(f"  {args.algo.upper()}(pw={args.power_weight}) @ {args.train_regime}: "
          f"viol={p['violation_rate']:.3f} power={p['mean_power_mw']:.1f}mW thr={p['mean_throughput_mbps']:.3f}")
    print(f"  max-power baseline       : viol={b['violation_rate']:.3f} power={b['mean_power_mw']:.1f}mW")


if __name__ == "__main__":
    main()
