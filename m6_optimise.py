from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.mutation import Mutation
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from m5_simulator import MarketSimulator, BID_LEVELS

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
RESULTS.mkdir(exist_ok=True)
N_LEVELS = len(BID_LEVELS)

class AuctionProblem(Problem):
    def __init__(self, sim):
        self.sim = sim
        super().__init__(n_var=sim.N, n_obj=3, n_ieq_constr=2, xl=0, xu=N_LEVELS - 1, vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        F, G, _ = self.sim.evaluate(X.astype(int))
        out["F"], out["G"] = F, G

def _rng(random_state):
    """pymoo >= 0.6.1 passes a seeded generator to operators; older versions seed np.random."""
    return random_state if random_state is not None else np.random.default_rng(np.random.randint(2**31))

class SparseSampling(Sampling):
    """Start from realistic plans: bid on ~5-20% of cars, not on all 200."""
    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        rng = _rng(random_state)
        share = rng.uniform(0.05, 0.20, (n_samples, 1))
        bid = rng.random((n_samples, problem.n_var)) < share
        return np.where(bid, rng.integers(1, N_LEVELS, (n_samples, problem.n_var)), 0)

class GeneResetMutation(Mutation):
    """Each gene changes with small probability: half the time to 'no bid', half to a random bid level."""
    def __init__(self, rate=2.0):
        super().__init__()
        self.rate = rate  # expected number of genes changed per child

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        rng = _rng(random_state)
        X = X.copy()
        hit = rng.random(X.shape) < self.rate / problem.n_var
        new = np.where(rng.random(X.shape) < 0.5, 0, rng.integers(1, N_LEVELS, X.shape))
        X[hit] = new[hit]
        return X


def run_nsga2(sim, pop_size=200, n_gen=400, seed=1, crossover_prob=0.9, mutation_rate=2.0, verbose=False):
    algo = NSGA2(pop_size=pop_size, sampling=SparseSampling(),
                 crossover=UniformCrossover(prob=crossover_prob),
                 mutation=GeneResetMutation(rate=mutation_rate),
                 eliminate_duplicates=True)
    res = minimize(AuctionProblem(sim), algo, ("n_gen", n_gen), seed=seed,
                   save_history=True, verbose=verbose)
    return res


def greedy_baseline(sim):
    """What a sensible dealer might do by hand: score each car alone at each bid level,
    keep its best level if profitable, then add cars from most to least profitable
    while the chance constraints still hold."""
    best_lvl, best_ep = np.zeros(sim.N, int), np.zeros(sim.N)
    for lvl in range(1, N_LEVELS):
        b = BID_LEVELS[lvl] * sim.p50
        ep = np.where(b > sim.C, sim.margin_before_bid - b, 0).mean(0)
        better = ep > best_ep
        best_lvl[better], best_ep[better] = lvl, ep[better]
    x = np.zeros(sim.N, int)
    for i in np.argsort(-best_ep):
        if best_ep[i] <= 0:
            break
        trial = x.copy(); trial[i] = best_lvl[i]
        _, G, _ = sim.evaluate(trial[None])
        if (G <= 0).all():
            x = trial
    return x


def feasible_front(res):
    """Non-dominated, feasible solutions from a pymoo result."""
    X, F, G = res.pop.get("X"), res.pop.get("F"), res.pop.get("G")
    ok = (G <= 0).all(1)
    X, F = X[ok], F[ok]
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    return X[nd].astype(int), F[nd]


if __name__ == "__main__":
    lot = pd.read_parquet(DATA / "auction_lot.parquet")
    sim = MarketSimulator(lot, n_scenarios=200, seed=0)        
    test_sim = MarketSimulator(lot, n_scenarios=1000, seed=999)  

    t0 = time.time()
    res = run_nsga2(sim, verbose=False)
    X, F = feasible_front(res)
    print(f"NSGA-II done in {time.time() - t0:.0f}s: {len(X)} feasible Pareto-optimal plans")

    order = np.argsort(F[:, 0])    
    X, F = X[order], F[order]
    np.save(RESULTS / "pareto_X.npy", X)       
    front = pd.DataFrame([test_sim.summary(x) for x in X])
    front.insert(0, "plan_id", np.arange(len(X)))
    front.to_csv(RESULTS / "pareto_front.csv", index=False)

    g = greedy_baseline(sim)
    greedy = test_sim.summary(g)
    print("\nGreedy baseline (out-of-sample):", greedy)

    ok = front[(front.p_over_budget <= 0.05) & (front.p_over_capacity <= 0.05)]
    print(f"{len(ok)}/{len(front)} plans stay feasible on fresh weeks")
    obj = ok[["exp_profit_eur", "cvar10_profit_eur", "exp_capital_k_eur_days"]].to_numpy(float)
    scaled = (obj - obj.min(0)) / np.ptp(obj, 0).clip(min=1e-9)
    scaled[:, 2] = 1 - scaled[:, 2]
    knee = ok.iloc[np.argmin(np.linalg.norm(1 - scaled, axis=1))]
    picks = {"highest profit": ok.loc[ok.exp_profit_eur.idxmax()],
             "safest (best CVaR10)": ok.loc[ok.cvar10_profit_eur.idxmax()],
             "knee (best balance)": knee}
    print("\nThree plans from the Pareto front, scored on 1,000 fresh weeks:")
    print(pd.DataFrame(picks).T[["plan_id", "bids_placed", "exp_profit_eur", "cvar10_profit_eur",
                                 "exp_capital_k_eur_days", "exp_cars_won", "p_over_budget",
                                 "p_over_capacity"]].to_string())
    best = picks["highest profit"]
    gain = best.exp_profit_eur - greedy["exp_profit_eur"]
    rel = f" ({gain / greedy['exp_profit_eur']:+.0%})" if greedy["exp_profit_eur"] > 0 else ""
    print(f"\nBest-profit plan vs greedy: EUR {gain:+,.0f} expected profit per week{rel}")
    with open(RESULTS / "m6_summary.json", "w") as fh:
        json.dump({"greedy": greedy, "n_front": len(X), "n_feasible_fresh": len(ok),
                   "picks": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in picks.items()}}, fh, indent=2)