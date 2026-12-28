from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"

BID_LEVELS = np.array([0.0, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])

ASSUMPTIONS = dict(
    comp_factor=0.85, #competitors bid ard 85% of market value
    comp_noise=0.10, #noise in competitors' valuations
    comp_info=0.3, #how much rivals see the car's TRUE value
    buyer_fee=150.0, #auction buyer's fee per car won
    hold_fixed=10.0, #holding cost per car per day = lot space, insurance
    hold_share=0.0005, #0.05% of the car's value per day = financing, depreciation
    list_markup=1.00, #dealer lists each car at its true market value V
    max_days=120, #cap = a car unsold after 120 days is sent back to auction
    budget=150_000.0, #weekly buying budget
    lot_capacity=30, #free spaces on the dealer's lot
    risk_alpha=0.10, #CVaR = average profit of the worst 10% of weeks
    max_violation=0.05, #chance constraints = allowed probability of breaking them
)

Z90 = 1.2815515655446004  #z score of the 90th percentile

class MarketSimulator:
    def __init__(self, lot, n_scenarios=200, seed=0, **overrides):
        self.a = {**ASSUMPTIONS, **overrides}
        self.lot = lot.reset_index(drop=True)
        self.N, self.K = len(lot), n_scenarios
        rng = np.random.default_rng(seed)
        p10, p50, p90 = (self.lot[c].to_numpy(float) for c in ("p10", "p50", "p90"))
        self.p50 = p50

        #resale value - log normal around P50 with separate spreads below/above
        z = rng.standard_normal((self.K, self.N))
        s_lo = np.log(p50 / p10) / Z90
        s_hi = np.log(p90 / p50) / Z90
        self.V = p50 * np.exp(np.where(z < 0, z * s_lo, z * s_hi))

        #competitors' best bid - based on a blend of book value P50 and true value V
        rho_c = self.a["comp_info"]
        seen_value = p50 ** (1 - rho_c) * self.V ** rho_c
        self.C = self.a["comp_factor"] * seen_value * np.exp(self.a["comp_noise"] * rng.standard_normal((self.K, self.N)))

        #days to sell from the Weibull AFT
        aft = joblib.load(MODELS / "time_to_sell.joblib")["model"]
        rho = np.exp(aft.params_.loc["rho_"]["Intercept"])
        b_ratio = aft.params_.loc["lambda_"]["log_price_ratio"]
        log_ratio = np.clip(np.log(self.a["list_markup"]), -1.5, 1.5)
        lam = np.exp(self.lot.surv_base_lp.to_numpy() + b_ratio * log_ratio)
        u = rng.uniform(1e-12, 1.0, (self.K, self.N))
        self.D = np.minimum(lam * (-np.log(u)) ** (1 / rho), self.a["max_days"])

        #profit of a car if won before subtracting our bid K x N
        sale = self.a["list_markup"] * self.V
        stuck = self.D >= self.a["max_days"]
        sale = np.where(stuck, self.a["comp_factor"] * self.V, sale)
        hold = (self.a["hold_fixed"] + self.a["hold_share"] * self.V) * self.D
        self.margin_before_bid = sale - self.a["buyer_fee"] - self.lot.recon_cost.to_numpy() - hold

    def bids(self, X):
        """X: (P plans x N cars) integer genes -> bid amounts in EUR."""
        return BID_LEVELS[np.asarray(X, int)] * self.p50

    def simulate(self, X, chunk=25):
        """Per-scenario outcomes for each plan: dict of (P x K) arrays."""
        X = np.atleast_2d(X)
        out = {k: [] for k in ("profit", "spend", "wins", "capital_days")}
        for i in range(0, len(X), chunk):
            b = self.bids(X[i:i + chunk])[:, None, :] #P x 1 x N
            win = (b > self.C[None]) & (b > 0) #P x K x N
            out["profit"].append(np.where(win, self.margin_before_bid[None] - b, 0).sum(-1))
            out["spend"].append(np.where(win, b, 0).sum(-1))
            out["wins"].append(win.sum(-1))
            out["capital_days"].append(np.where(win, b * self.D[None], 0).sum(-1) / 1000)
        return {k: np.concatenate(v) for k, v in out.items()}

    def evaluate(self, X):
        """Objectives (all minimised, pymoo style) + chance constraints (<= 0 is feasible)."""
        s = self.simulate(X)
        k = max(1, int(round(self.a["risk_alpha"] * self.K)))
        exp_profit = s["profit"].mean(1)
        cvar = np.sort(s["profit"], axis=1)[:, :k].mean(1)
        capital = s["capital_days"].mean(1)
        F = np.column_stack([-exp_profit, -cvar, capital])
        G = np.column_stack([(s["spend"] > self.a["budget"]).mean(1) - self.a["max_violation"],
                             (s["wins"] > self.a["lot_capacity"]).mean(1) - self.a["max_violation"]])
        return F, G, s

    def summary(self, x):
        """Readable numbers for one plan."""
        F, G, s = self.evaluate(np.atleast_2d(x))
        return {"bids_placed": int((np.asarray(x) > 0).sum()),
                "exp_profit_eur": round(float(-F[0, 0])),
                "cvar10_profit_eur": round(float(-F[0, 1])),
                "exp_capital_k_eur_days": round(float(F[0, 2]), 1),
                "exp_cars_won": round(float(s["wins"].mean()), 1),
                "exp_spend_eur": round(float(s["spend"].mean())),
                "p_over_budget": round(float((s["spend"] > self.a["budget"]).mean()), 3),
                "p_over_capacity": round(float((s["wins"] > self.a["lot_capacity"]).mean()), 3)}


if __name__ == "__main__":
    lot = pd.read_parquet(DATA / "auction_lot.parquet")
    sim = MarketSimulator(lot)
    print(f"Simulated {sim.K} auction weeks x {sim.N} cars")
    print(f"Median days to sell in sim: {np.median(sim.D):.1f}  (data: ~8.4)")
    for lvl in range(1, len(BID_LEVELS)):
        p_win = (BID_LEVELS[lvl] * sim.p50 > sim.C).mean()
        print(f"bid {BID_LEVELS[lvl]:.0%} of value -> win chance {p_win:.0%}")
    print("\nSanity plans:")
    for name, x in [("bid 85% on every car", np.full(sim.N, 4)),
                    ("bid 90% on 20 priciest", np.where(lot.p50.rank(ascending=False) <= 20, 5, 0)),
                    ("no bids", np.zeros(sim.N, int))]:
        print(f"  {name:<24}", sim.summary(x))