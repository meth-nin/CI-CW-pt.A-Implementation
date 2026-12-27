from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.model_selection import train_test_split, KFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

CAT = ["brand", "model", "vehicle_type", "gearbox", "fuel_type", "damage"]
NUM = ["age_years", "kilometer", "power_ps"]
FEATS = CAT + NUM
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63,
              min_child_samples=40, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, n_jobs=2)


def fit_quantile(X, y, alpha):
    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **PARAMS)
    m.fit(X, y, categorical_feature=CAT)
    return m


def predict_price(models, X):
    """Return dict of EUR price quantiles for feature frame X."""
    out = {k: np.exp(m.predict(X[FEATS])) for k, m in models.items()}
    out["p10"] = np.minimum(out["p10"], out["p50"])
    out["p90"] = np.maximum(out["p90"], out["p50"])
    return out


if __name__ == "__main__":
    df = pd.read_parquet(DATA / "cars_clean.parquet")
    train, test = train_test_split(df, test_size=0.15, random_state=42)
    train.to_parquet(DATA / "train.parquet")
    test.to_parquet(DATA / "test.parquet")
    print(f"train {len(train):,}  test (held out, future auction lots) {len(test):,}")

    y = np.log(train.price)
    models = {k: fit_quantile(train[FEATS], y, a) for k, a in QUANTILES.items()}
    joblib.dump(models, MODELS / "price_quantiles.joblib")

    #evaluation on unseen test cars
    q = predict_price(models, test)
    yt = test.price.values
    mae = np.mean(np.abs(q["p50"] - yt))
    mape = np.median(np.abs(q["p50"] - yt) / yt)
    r2 = 1 - np.sum((np.log(yt) - np.log(q["p50"])) ** 2) / np.sum((np.log(yt) - np.log(yt).mean()) ** 2)
    cover = np.mean((yt >= q["p10"]) & (yt <= q["p90"]))
    metrics = {"MAE_eur": round(float(mae)), "median_APE": round(float(mape), 3),
               "R2_log": round(float(r2), 3), "P10_P90_coverage": round(float(cover), 3)}
    print("Test metrics:", metrics)

    oof = np.zeros(len(train))
    for tr, va in KFold(3, shuffle=True, random_state=0).split(train):
        m = fit_quantile(train.iloc[tr][FEATS], y.iloc[tr], 0.5)
        oof[va] = np.exp(m.predict(train.iloc[va][FEATS]))
    pd.Series(oof, index=train.index, name="p50_oof").to_frame().to_parquet(DATA / "train_p50_oof.parquet")
    pd.DataFrame(q, index=test.index).to_parquet(DATA / "test_price_quantiles.parquet")
    json.dump(metrics, open(MODELS / "price_metrics.json", "w"), indent=2)
    print("saved models + predictions")