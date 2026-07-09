import numpy as np
from drl_trainer import RICEnvironment
from baselines import evaluate_policy, FixedPowerController, OLPCController, _action, TX_POWER_MAX_DBM
from ntn_link_budget import compute_link, link_adaptive_mcs, SLACriteria
_sla = SLACriteria()

class GreedyPRBController:
    """Adaptive-PRB at full power: each step pick PRB in [1,8] minimizing expected SLA
    violation (fading-free, AMC MCS), tie-break by throughput. A FAIR strong baseline."""
    def __init__(self, tx=TX_POWER_MAX_DBM, prb_max=8): self.tx, self.prb_max = tx, prb_max
    def __call__(self, obs, geom, cfg):
        best_prb, best = 1, -1e9
        for nprb in range(1, self.prb_max + 1):
            mcs = link_adaptive_mcs(self.tx, nprb, geom, cfg)
            o = compute_link(self.tx, nprb, mcs, geom, cfg, fading_db=0.0)
            viol = _sla.is_violation(o.sinr_db, o.throughput_mbps, o.bler)
            s = o.throughput_mbps - (5.0 if viol else 0.0)
            if s > best: best, best_prb = s, nprb
        return _action(best_prb, self.tx)

if __name__ == "__main__":
    def ef(): return RICEnvironment(fixed_regime={"max_elevation_deg": 60.0, "sat_altitude_km": 550.0})
    seeds = list(range(10000, 10005))
    print(f"{'policy':<20}{'viol':>7}{'power':>8}{'thr':>7}")
    for name, mk in [("greedy-PRB@maxpow", lambda: GreedyPRBController()),
                     ("max-power(PRB=4)", lambda: FixedPowerController(TX_POWER_MAX_DBM)),
                     ("OLPC(a=1)", lambda: OLPCController(alpha=1.0))]:
        r = evaluate_policy(mk, ef, seeds)
        print(f"{name:<20}{r.violation_rate:>7.3f}{r.mean_power_mw:>8.0f}{r.mean_throughput_mbps:>7.2f}")
