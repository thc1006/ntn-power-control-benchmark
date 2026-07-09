# ntn-power-control-benchmark

A causal, physics-grounded reinforcement-learning environment for **LEO
non-terrestrial (NTN) uplink power control**, together with a fair family of
classical / closed-loop / model-based baselines, a leakage-free evaluation
protocol, and an **E2SM-NTN** E2 service-model design.

This repository accompanies the paper *"Physics-Grounded Deep Reinforcement
Learning for Power Control in LEO Non-Terrestrial O-RAN: A QoS-Power Pareto and
Cross-Orbit Robustness Study"* and reproduces its environment, baselines, and
figures.

License: Apache-2.0. Training runs on CPU (small MLP policy); no GPU is required.

## What this is (and what it is not)

Many published RAN-control "RL environments" sample the next channel/KPI state
*independently of the agent's action*. If the next SINR does not depend on the
chosen transmit power, no power-control policy can actually be learned or fairly
evaluated on them. The core of this repository is an environment where the
action is genuinely causal:

```
action (Tx power, PRB)
        |
        v
  SGP4 LEO geometry  ->  3GPP TR-38.811 link budget  ->  SINR
        ->  CQI / MCS  ->  BLER  ->  throughput  ->  SLA violation  ->  reward
```

On top of that environment it provides a *fair* comparison protocol: every
controller (learned or classical) is scored on identical physics and on
**disjoint** orbital passes (operating points selected on training passes, all
reported numbers measured on held-out test passes).

The honest headline result is an **operating-envelope map**: a fairly-benchmarked
account of *where* a learned policy helps for NTN uplink power control and *where*
a well-tuned classical or perfect-model controller matches or beats it. This
repository lets you reproduce that map rather than a single cherry-picked point.

## Repository layout

```
ntn_link_budget.py     Closed-form 3GPP TR-38.811 link budget: FSPL, atmospheric
                       loss, shadow fading, SINR, CQI/MCS (TS 38.214), BLER, throughput
ntn_geometry.py        SGP4 LEO pass library (Starlink ~550 km, OneWeb ~1200 km);
                       deterministic train/test split; binning by altitude / elevation
ric_state.py           Observation vector (11 KPIs + 3 geometry), picklable
drl_trainer.py         RICEnvironment (Gymnasium): the causal env + AR(1) shadow fade
baselines.py           OLPC (TS 38.213), greedy adaptive-PRB, closed-loop TPC, and a
                       Kalman / chance-constrained perfect-model MPC oracle
harvest_eval.py        Fair operating-envelope evaluation (paired cluster-bootstrap,
                       Holm correction, train/test pass split)
train_power_control.py PPO / SAC training + held-out evaluation (Stable-Baselines3)
calibrate_3gpp.py      Link-budget calibration to a 3GPP TR-38.821 operating point
build_c2_frontiers.py  Classical + DRL QoS-power frontiers (writes results/c2_frontiers_*.json)
plot_frontier.py       Renders the QoS-power frontier figure from that JSON
run_pipeline.sh        End-to-end: train a small frontier -> harvest -> frontiers -> figure
fairness_check.py      Graded SLA-margin scoring + the greedy-PRB classical controller
stats_rliable.py       Stratified bootstrap / IQM statistics
build_stats.py         Paired DRL-vs-classical bootstrap statistics
build_figures.py       Pareto frontier + G/T operating-envelope figures
analyze_results.py     Headline tables + figures from the per-run result files
learning_curve.py      Convergence evidence (held-out violation vs training budget)
smoke_kalman_mpc.py    Sanity check for the MPC oracle
tests/test_causal_env.py   Asserts action->state coupling + link-budget calibration
data/ntn_pass_library.npz  Prebuilt SGP4 pass library (from data/tle/)
data/tle/                  Source TLEs (CelesTrak) for rebuilding the pass library
e2sm-ntn/                  E2SM-NTN service model: ASN.1 spec, PER codec, size benchmark
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
# For a byte-exact reproduction of the paper's environment, use the lock file:
#   pip install -r requirements-lock.txt
```

## Quickstart

```bash
# 1. Verify the environment is causal (12 tests: action->state coupling,
#    3GPP operating-point calibration, SINR monotonic in Tx power)
python -m pytest tests/ -q

# 2. Train a single-seed PPO policy (short; the paper uses >=10 seeds x 1M steps)
python train_power_control.py --timesteps 200000 --seed 0 --power-weight 0.02 \
    --train-regime leo550 --eval-split test --save-model --out results/demo.json

# 3. Inspect any script's options
python train_power_control.py --help
python harvest_eval.py --help
```

## Reproducing the paper

The fastest path is the end-to-end script: it trains a small frontier, evaluates it
fairly, and writes `figures/frontier.png` (CPU, a few minutes).

```bash
bash run_pipeline.sh     # small defaults; see the script header for the full-scale settings
```

To run the stages manually (or at the paper's full scale), note that each training run
writes its **own** file so the evaluator can find them, and the power-penalty grid is
negative:

```bash
# (a) Confirm the link budget matches the 3GPP TR-38.821 operating point
python calibrate_3gpp.py

# (b) Train a QoS-power frontier: sweep the power-penalty weight over several seeds.
#     --sat-gt selects the link margin (6.5 = default; 1.1 = harder link); --max-harq-tx
#     the HARQ depth (1 or 4 in the paper's envelope map).
mkdir -p results/frontier
for pw in 0.0 -0.25 -0.5 -1.0 -2.0 -4.0; do
  for s in 0 1 2 3; do
    python train_power_control.py --power-weight $pw --seed $s --timesteps 1000000 \
        --train-regime leo550 --eval-split test --save-model --sat-gt 6.5 \
        --out results/frontier/ppo_pw${pw}_s${s}.json
  done
done

# (c) Fair operating-envelope evaluation against the strongest baselines, on held-out
#     passes, with paired bootstrap + Holm correction. Add --mpc for the (slow) oracle;
#     --elev / --alt set the cross-orbit out-of-sample regime (e.g. --alt 1200).
python harvest_eval.py --dir results/frontier --gt 6.5

# (d) QoS-power frontiers + the figure
python build_c2_frontiers.py --sweep-dir results/frontier --gt 6.5
python plot_frontier.py --gt 6.5
```

Notes:
- Operating points and reported numbers use disjoint passes (selected on 30
  training passes, measured on 35 held-out test passes), so results are a
  generalization test, not an in-distribution one.
- `rliable` is optional; `analyze_results.py` falls back to an identical built-in
  IQM + percentile-bootstrap estimator if it is not installed.

## The E2SM-NTN service model

`e2sm-ntn/` contains the E2 service-model design used in the paper's systems
contribution: an ASN.1 module exposing NTN link-budget state and a transmit-power
/ PRB control action, a PER codec, and a size benchmark showing a 93.2% wire-size
reduction versus JSON for the same messages. See `e2sm-ntn/README.md`.

```bash
pip install asn1tools
cd e2sm-ntn && python -m pytest test_asn1_codec.py -q && python benchmark_asn1.py
```

## Data provenance

`data/tle/` contains two-line element sets retrieved from
[CelesTrak](https://celestrak.org) (Starlink, OneWeb, Iridium-NEXT). The prebuilt
`data/ntn_pass_library.npz` is generated from them by `ntn_geometry.py` with a
fixed split seed, and is committed for convenience and exact reproducibility.

## Citation

If you use this software or benchmark, please cite the accompanying paper (see
`CITATION.cff`). A preprint DOI will be added here once available.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
