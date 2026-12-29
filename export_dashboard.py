from pathlib import Path
import json
import numpy as np
import pandas as pd

from m5_simulator import MarketSimulator, BID_LEVELS, ASSUMPTIONS
from m6_optimise import greedy_baseline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
DATA, RESULTS, OUT = ROOT / "data", ROOT / "results", ROOT / "dashboard"
OUT.mkdir(exist_ok=True)

lot = pd.read_parquet(DATA / "auction_lot.parquet")
X = np.load(RESULTS / "pareto_X.npy")
front = pd.read_csv(RESULTS / "pareto_front.csv")
sim = MarketSimulator(lot, 200, seed=0)
test = MarketSimulator(lot, 1000, seed=999)  
greedy_x = greedy_baseline(sim)

plans = np.vstack([X, greedy_x[None]])
profits = test.simulate(plans)["profit"]     
edges = np.linspace(np.floor(profits.min() / 1000) * 1000, np.ceil(profits.max() / 1000) * 1000, 41)

def bid_sheet(x):
    bid = BID_LEVELS[x] * test.p50
    win = (bid[None] > test.C) & (bid[None] > 0)
    car_profit = np.where(win, test.margin_before_bid - bid[None], 0).mean(0)
    idx = np.flatnonzero(x > 0)
    idx = idx[np.argsort(-car_profit[idx])]
    return [[int(i), round(float(BID_LEVELS[x[i]]), 2), int(round(bid[i], -1)), round(float(win[:, i].mean()), 3),
             int(round(car_profit[i])), round(float(np.median(test.D[:, i])), 1)] for i in idx]


def pack(x, summary, p):
    hist = np.histogram(p, edges)[0].tolist()
    return {**{k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in summary.items()},
            "loss_share": round(float((p < 0).mean()), 4), "hist": hist, "sheet": bid_sheet(x)}


cols = ["bids_placed", "exp_profit_eur", "cvar10_profit_eur", "exp_capital_k_eur_days",
        "exp_cars_won", "exp_spend_eur", "p_over_budget", "p_over_capacity"]
out = {
    "assumptions": {k: v for k, v in ASSUMPTIONS.items()},
    "lot": lot[["brand", "model", "age_years", "kilometer", "damage", "p50"]]
           .assign(brand=lambda d: d.brand.astype(str), model=lambda d: d.model.astype(str),
                   damage=lambda d: d.damage.astype(str), age_years=lambda d: d.age_years.round(0),
                   p50=lambda d: d.p50.round(0)).values.tolist(),
    "edges": edges.tolist(),
    "plans": [{"id": int(r.plan_id), **pack(X[int(r.plan_id)], r[cols].to_dict(), profits[int(r.plan_id)])}
              for _, r in front.iterrows()],
    "greedy": {"id": -1, **pack(greedy_x, test.summary(greedy_x), profits[-1])},
}
(OUT / "data.js").write_text("window.DASH = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"Wrote dashboard/data.js: {len(out['plans'])} plans + greedy, {len(lot)} cars "
      f"({(OUT / 'data.js').stat().st_size / 1e6:.2f} MB). Open dashboard/index.html")