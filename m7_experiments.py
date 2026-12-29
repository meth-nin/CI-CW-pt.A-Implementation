from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from m4_lot import make_lot
from m5_simulator import MarketSimulator
from m6_optimise import (AuctionProblem, SparseSampling, GeneResetMutation, run_nsga2,
                         greedy_baseline, feasible_front)

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
FIG = ROOT / "reports" / "figures"
for d in (RESULTS, FIG):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

QUICK = "--quick" in sys.argv
SEEDS = [1, 2, 3] if QUICK else [1, 2, 3, 4, 5]
TUNE_SEEDS = [1, 2] if QUICK else [1, 2, 3]
POP, GEN = 100, 200             # experiment budget: 20,000 plan evaluations per run
BLUE, ORANGE, GREY, RED = "#2a6f97", "#e09f3e", "#8a8f9c", "#c8553d"

BOUNDS = dict(profit=(0, 16_000), cvar=(-3_000, 3_000), capital=(0, 2_500))

def normalise(F):
    p0, p1 = BOUNDS["profit"]; c0, c1 = BOUNDS["cvar"]; k0, k1 = BOUNDS["capital"]
    return np.column_stack([(p1 - (-F[:, 0])) / (p1 - p0),
                            (c1 - (-F[:, 1])) / (c1 - c0),
                            (F[:, 2] - k0) / (k1 - k0)])

HV_IND = HV(ref_point=np.array([1.1, 1.1, 1.1]))

def hv(F):
    return float(HV_IND(normalise(F))) if len(F) else 0.0

def best_profit_oos(X, test_sim):
    """Best out-of-sample expected profit among plans that stay feasible on fresh weeks."""
    if not len(X):
        return np.nan
    F, G, _ = test_sim.evaluate(X)
    ok = (G <= 0).all(1)
    return float(-F[ok, 0].min()) if ok.any() else np.nan 

def run_nsga3(sim, seed):
    ref = get_reference_directions("das-dennis", 3, n_partitions=12)   
    pop = len(ref) + 1                                                 
    n_gen = round(POP * GEN / pop)                         
    algo = NSGA3(ref_dirs=ref, pop_size=pop, sampling=SparseSampling(),
                 crossover=UniformCrossover(prob=0.9), mutation=GeneResetMutation(2.0),
                 eliminate_duplicates=True)
    return minimize(AuctionProblem(sim), algo, ("n_gen", n_gen), seed=seed)

def random_search(sim, seed, n_evals=POP * GEN):
    """Same number of plan evaluations as one GA run, but no evolution."""
    prob = AuctionProblem(sim)
    rs = np.random.default_rng(seed)
    X = SparseSampling()._do(prob, n_evals, random_state=rs).astype(int)
    F, G, _ = sim.evaluate(X)
    ok = (G <= 0).all(1)
    X, F = X[ok], F[ok]
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    return X[nd], F[nd]

def timed(label, fn):
    t = time.time(); out = fn(); print(f"  {label:<44} {time.time() - t:5.0f}s"); return out

def plot_tuning(e3):
    e3s = e3.groupby(["parameter", "value"]).hypervolume.agg(["mean", "std"])
    lo = (e3s["mean"] - e3s["std"].fillna(0)).min() * 0.98
    hi = (e3s["mean"] + e3s["std"].fillna(0)).max() * 1.01
    params = list(dict.fromkeys(e3.parameter))
    fig, ax = plt.subplots(1, len(params), figsize=(12, 3.6))
    for a, p in zip(ax, params):
        sub = e3s.loc[p]
        a.bar([f"{v:g}" for v in sub.index], sub["mean"], yerr=sub["std"].fillna(0), color=BLUE, alpha=0.8, capsize=4)
        a.set_title(p); a.set_ylim(lo, hi)
    ax[0].set_ylabel("Hypervolume (mean +/- std)")
    fig.suptitle(f"Parameter tuning at an equal budget of {POP * GEN:,} evaluations (default: 100, 2, 0.9)")
    fig.tight_layout(); plt.savefig(FIG / "10_parameter_tuning.png", dpi=150, bbox_inches="tight"); plt.close()

if __name__ == "__main__":
    T0 = time.time()
    lot = pd.read_parquet(DATA / "auction_lot.parquet")
    sim = MarketSimulator(lot, 200, seed=0)
    test_sim = MarketSimulator(lot, 1000, seed=999)
    greedy_x = greedy_baseline(sim)
    greedy_oos = test_sim.summary(greedy_x)
    greedy_in = sim.summary(greedy_x)
    print(f"Mode: {'QUICK' if QUICK else 'FULL'} | seeds {SEEDS} | GA budget {POP}x{GEN}")

    #E1 convergence
    print("E1 convergence")
    res = timed("NSGA-II 200x400 with history", lambda: run_nsga2(sim, 200, 400, seed=1))
    conv = []
    for gen, h in enumerate(res.history, 1):
        pop = h.pop
        ok = (pop.get("G") <= 0).all(1)
        F = pop.get("F")[ok]
        if len(F):
            F = F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
        conv.append({"generation": gen, "hypervolume": hv(F), "n_feasible": int(ok.sum()),
                     "best_profit_in_sample": float(-F[:, 0].min()) if len(F) else np.nan})
    conv = pd.DataFrame(conv); conv.to_csv(RESULTS / "e1_convergence.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(conv.generation, conv.hypervolume, color=BLUE, lw=2)
    ax[0].set_xlabel("Generation"); ax[0].set_ylabel("Hypervolume (normalised)")
    g90 = int(conv.generation[conv.hypervolume >= 0.9 * conv.hypervolume.iloc[-1]].iloc[0])
    late = conv.hypervolume.iloc[-1] - conv.hypervolume.iloc[len(conv) // 2]
    ax[0].set_title(f"90% of final quality by generation {g90};\n+{late:.2f} in the second half (near-converged)")
    ax[1].plot(conv.generation, conv.best_profit_in_sample, color=BLUE, lw=2, label="NSGA-II best plan")
    ax[1].axhline(greedy_in["exp_profit_eur"], color=GREY, ls="--", label="greedy baseline")
    ax[1].set_xlabel("Generation"); ax[1].set_ylabel("Expected profit, optimisation weeks (EUR)")
    ax[1].set_title("Best profit per generation (in-sample; both lines\non the same 200 weeks)"); ax[1].legend()
    plt.tight_layout(); plt.savefig(FIG / "07_convergence.png", dpi=150, bbox_inches="tight"); plt.close()

    #Pareto front figures
    X, F = feasible_front(res)
    front = pd.DataFrame([test_sim.summary(x) for x in X])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sc = ax[0].scatter(front.exp_profit_eur, front.cvar10_profit_eur, c=front.exp_capital_k_eur_days,
                       cmap="viridis", s=18)
    ax[0].scatter(greedy_oos["exp_profit_eur"], greedy_oos["cvar10_profit_eur"], marker="X", s=120,
                  color=RED, label="greedy baseline", zorder=3)
    ax[0].set_xlabel("Expected profit (EUR / week)"); ax[0].set_ylabel("CVaR10: avg of worst 10% weeks (EUR)")
    ax[0].set_title("Pareto front: profit vs risk"); ax[0].legend(loc="upper left")
    plt.colorbar(sc, ax=ax[0], label="Capital tied up (k EUR x days)")
    ax[1].scatter(front.exp_capital_k_eur_days, front.exp_profit_eur, color=BLUE, s=18)
    ax[1].scatter(greedy_oos["exp_capital_k_eur_days"], greedy_oos["exp_profit_eur"], marker="X", s=120,
                  color=RED, label="greedy baseline", zorder=3)
    ax[1].set_xlabel("Capital tied up (k EUR x days)"); ax[1].set_ylabel("Expected profit (EUR / week)")
    ax[1].set_title("Profit vs capital: more profit needs more capital"); ax[1].legend(loc="lower right")
    plt.tight_layout(); plt.savefig(FIG / "08_pareto_front.png", dpi=150, bbox_inches="tight"); plt.close()

    #E2 algorithm comparison
    print("E2 algorithms")
    rows = []
    for s in SEEDS:
        r2 = timed(f"NSGA-II seed {s}", lambda: run_nsga2(sim, POP, GEN, seed=s))
        X2, F2 = feasible_front(r2)
        rows.append({"algorithm": "NSGA-II", "seed": s, "hypervolume": hv(F2), "best_profit_oos": best_profit_oos(X2, test_sim)})
        r3 = timed(f"NSGA-III seed {s}", lambda: run_nsga3(sim, s))
        X3, F3 = feasible_front(r3)
        rows.append({"algorithm": "NSGA-III", "seed": s, "hypervolume": hv(F3), "best_profit_oos": best_profit_oos(X3, test_sim)})
        Xr, Fr = timed(f"Random search seed {s} (20k plans)", lambda: random_search(sim, s))
        rows.append({"algorithm": "Random search", "seed": s, "hypervolume": hv(Fr), "best_profit_oos": best_profit_oos(Xr, test_sim)})
    e2 = pd.DataFrame(rows); e2.to_csv(RESULTS / "e2_algorithms.csv", index=False)
    e2s = e2.groupby("algorithm")[["hypervolume", "best_profit_oos"]].agg(["mean", "std"]).round(3)
    print(e2s.to_string())

    order = ["NSGA-II", "NSGA-III", "Random search"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, col, lab in [(ax[0], "hypervolume", "Hypervolume (higher = better front)"),
                        (ax[1], "best_profit_oos", "Best expected profit, fresh weeks (EUR)")]:
        data = [e2[e2.algorithm == o][col].dropna() for o in order]
        a.boxplot(data, tick_labels=order, widths=0.5)
        for i, d in enumerate(data, 1):
            a.scatter(np.full(len(d), i), d, color=BLUE, s=16, zorder=3)
        a.set_ylabel(lab)
    ax[1].axhline(greedy_oos["exp_profit_eur"], color=RED, ls="--", label="greedy baseline"); ax[1].legend()
    ax[0].set_title(f"Same budget ({POP * GEN:,} evaluations), {len(SEEDS)} seeds each")
    m = e2.groupby("algorithm").best_profit_oos.mean()
    ax[1].set_title(f"Best profit: NSGA-II EUR {m['NSGA-II']:,.0f}, random EUR {m['Random search']:,.0f},\ngreedy EUR {greedy_oos['exp_profit_eur']:,.0f}")
    plt.tight_layout(); plt.savefig(FIG / "09_algorithm_comparison.png", dpi=150, bbox_inches="tight"); plt.close()

    #E3 parameter tuning
    print("E3 parameter tuning")
    grid = ([("population size", v, dict(pop_size=v, n_gen=POP * GEN // v)) for v in (50, 100, 200)] +
            [("mutation rate (genes/child)", v, dict(mutation_rate=v)) for v in (0.5, 2.0, 5.0)] +
            [("crossover probability", v, dict(crossover_prob=v)) for v in (0.6, 0.9)])
    rows = []
    for param, val, kw in grid:
        kw = {"pop_size": POP, "n_gen": GEN, **kw}
        for s in TUNE_SEEDS:
            r = timed(f"{param}={val} seed {s}", lambda: run_nsga2(sim, seed=s, **kw))
            Xt, Ft = feasible_front(r)
            rows.append({"parameter": param, "value": val, "seed": s, "hypervolume": hv(Ft)})
    e3 = pd.DataFrame(rows); e3.to_csv(RESULTS / "e3_tuning.csv", index=False)
    e3s = e3.groupby(["parameter", "value"]).hypervolume.agg(["mean", "std"]).round(4)
    print(e3s.to_string())
    plot_tuning(e3)

    #E4 robustness across auction lots
    print("E4 robustness across lots")
    rows = []
    for lot_seed in (7, 11, 21, 33, 42):
        lot_i = make_lot(seed=lot_seed)
        sim_i, test_i = MarketSimulator(lot_i, 200, 0), MarketSimulator(lot_i, 1000, 999)
        r = timed(f"lot seed {lot_seed}", lambda: run_nsga2(sim_i, POP, GEN, seed=1))
        Xi, Fi = feasible_front(r)
        g = test_i.summary(greedy_baseline(sim_i))
        best = best_profit_oos(Xi, test_i)
        rows.append({"lot_seed": lot_seed, "lot_value_eur": round(lot_i.p50.sum()), "ga_best_profit": best,
                     "greedy_profit": g["exp_profit_eur"], "greedy_p_over_budget": g["p_over_budget"],
                     "ga_gain_pct": 100 * (best / g["exp_profit_eur"] - 1) if g["exp_profit_eur"] > 0 else np.nan})
    e4 = pd.DataFrame(rows); e4.to_csv(RESULTS / "e4_robustness.csv", index=False)
    print(e4.round({"ga_best_profit": 0, "ga_gain_pct": 1, "greedy_p_over_budget": 3}).to_string(index=False))
    print(f"greedy breaks the 5% budget rule on {(e4.greedy_p_over_budget > 0.05).sum()}/{len(e4)} lots")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(e4))
    ax.bar(x - 0.2, e4.greedy_profit, 0.4, color=GREY, label="greedy")
    ax.bar(x + 0.2, e4.ga_best_profit, 0.4, color=BLUE, label="NSGA-II best")
    ax.set_xticks(x); ax.set_xticklabels([f"lot {s}" for s in e4.lot_seed])
    ax.set_ylabel("Expected profit, fresh weeks (EUR / week)")
    wins = int((e4.ga_best_profit > e4.greedy_profit).sum())
    ax.set_title(f"GA beats greedy on {wins}/{len(e4)} lots: {e4.ga_gain_pct.mean():+.0f}% on average;\n"
                 f"greedy breaks the budget rule on {(e4.greedy_p_over_budget > 0.05).sum()}/{len(e4)}"); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "11_robustness_lots.png", dpi=150, bbox_inches="tight"); plt.close()

    #E5 sensitivity to the competitor assumption
    print("E5 sensitivity")
    rows = []
    for name, over in [("base (0.85, info 0.3)", {}),
                       ("rivals bid 80%", {"comp_factor": 0.80}), ("rivals bid 90%", {"comp_factor": 0.90}),
                       ("rivals see no true value (info 0)", {"comp_info": 0.0}),
                       ("rivals see more (info 0.5)", {"comp_info": 0.5})]:
        sim_s, test_s = MarketSimulator(lot, 200, 0, **over), MarketSimulator(lot, 1000, 999, **over)
        r = timed(name, lambda: run_nsga2(sim_s, POP, GEN, seed=1))
        Xs, Fs = feasible_front(r)
        g = test_s.summary(greedy_baseline(sim_s))
        rows.append({"scenario": name, "ga_best_profit": best_profit_oos(Xs, test_s),
                     "greedy_profit": g["exp_profit_eur"], "greedy_p_over_budget": g["p_over_budget"]})
    e5 = pd.DataFrame(rows); e5.to_csv(RESULTS / "e5_sensitivity.csv", index=False)
    print(e5.round({"ga_best_profit": 0, "greedy_p_over_budget": 3}).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(len(e5))[::-1]
    ax.barh(y + 0.2, e5.greedy_profit, 0.4, color=GREY, label="greedy")
    ax.barh(y - 0.2, e5.ga_best_profit, 0.4, color=BLUE, label="NSGA-II best")
    ax.set_yticks(y); ax.set_yticklabels(e5.scenario)
    ax.set_xlabel("Expected profit, fresh weeks (EUR / week)")
    lead = int((e5.ga_best_profit > e5.greedy_profit).sum())
    ax.set_title(f"Profit depends on the rival assumption;\nGA leads greedy in {lead}/{len(e5)} scenarios")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(FIG / "12_sensitivity.png", dpi=150, bbox_inches="tight"); plt.close()

    print(f"\nAll experiments done in {(time.time() - T0) / 60:.1f} min. CSVs in results/, figures 07-12 in reports/figures/")