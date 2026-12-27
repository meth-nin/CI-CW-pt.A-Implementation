from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from time_model import design

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
DATA, MODELS = ROOT / "data", ROOT / "models"

LOT_SIZE = 200
SEED = 7

RECON_BASE_EUR = 300
RECON_DAMAGE_SHARE = {"yes": 0.15, "unknown": 0.075, "no": 0.0}

def make_lot(size=LOT_SIZE, seed=SEED):
    test = pd.read_parquet(DATA / "test.parquet")
    q = pd.read_parquet(DATA / "test_price_quantiles.parquet")
    lot = test.join(q).sample(size, random_state=seed).reset_index(names="car_id")

    surv = joblib.load(MODELS / "time_to_sell.joblib")
    aft, brands = surv["model"], surv["brands"]
    beta = aft.params_.loc["lambda_"]
    X = design(lot.assign(price=lot.p50), lot.p50, brands)
    lot["surv_base_lp"] = X[beta.drop("Intercept").index].values @ beta.drop("Intercept").values + beta["Intercept"]

    share = lot.damage.astype(str).map(RECON_DAMAGE_SHARE).fillna(0.0)
    lot["recon_cost"] = RECON_BASE_EUR + share * lot.p50
    cols = ["car_id", "brand", "model", "vehicle_type", "fuel_type", "gearbox", "damage",
            "age_years", "kilometer", "power_ps", "p10", "p50", "p90", "surv_base_lp", "recon_cost"]
    return lot[cols]

if __name__ == "__main__":
    lot = make_lot()
    lot.to_parquet(DATA / "auction_lot.parquet")
    print(f"Auction lot: {len(lot)} unseen cars | total predicted value EUR {lot.p50.sum():,.0f}")
    print(f"P50 per car: median EUR {lot.p50.median():,.0f}, range EUR {lot.p50.min():,.0f}-{lot.p50.max():,.0f}")
    print("Damage:", lot.damage.astype(str).value_counts().to_dict())
    print(lot.head(5)[["brand", "model", "age_years", "kilometer", "p10", "p50", "p90", "recon_cost"]].round(0).to_string())