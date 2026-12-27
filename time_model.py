from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from lifelines import WeibullAFTFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"
TOP_BRANDS = 15

def design(df, p50, brands):
    """Build the numeric design matrix for the survival model."""
    X = pd.DataFrame(index=df.index)
    X["log_price_ratio"] = np.log(df.price / p50).clip(-1.5, 1.5)
    X["log_price"] = np.log(p50)
    X["age"] = df.age_years
    X["km_100k"] = df.kilometer / 1e5
    X["power_100"] = df.power_ps / 100
    for col, levels in [("damage", ["yes", "unknown"]), ("gearbox", ["automatic", "unknown"]),
                        ("fuel_type", ["diesel", "lpg", "unknown"]),
                        ("vehicle_type", ["small_car", "estate", "van", "convertible", "coupe", "suv", "unknown"])]:
        for lv in levels:
            X[f"{col}_{lv}"] = (df[col].astype(str) == lv).astype(float)
    for b in brands:
        X[f"brand_{b}"] = (df.brand.astype(str) == b).astype(float)
    return X


if __name__ == "__main__":
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    oof = pd.read_parquet(DATA / "train_p50_oof.parquet").p50_oof
    tq = pd.read_parquet(DATA / "test_price_quantiles.parquet")
    
    #most common = baseline
    brands = train.brand.astype(str).value_counts().index[1:TOP_BRANDS].tolist()
    Xtr = design(train, oof.loc[train.index], brands)
    Xtr["T"], Xtr["E"] = train.duration_days.values, train.sold.values
    fit_rows = Xtr.sample(80_000, random_state=1)

    aft = WeibullAFTFitter(penalizer=0.01)
    aft.fit(fit_rows, duration_col="T", event_col="E")
    joblib.dump({"model": aft, "brands": brands}, MODELS / "time_to_sell.joblib")

    Xte = design(test, tq.p50.loc[test.index], brands)
    pred_median = aft.predict_median(Xte).values
    ci = concordance_index(test.duration_days, pred_median, test.sold)

    km = KaplanMeierFitter().fit(test.duration_days, test.sold)
    coefs = aft.params_.loc["lambda_"].sort_values()
    metrics = {"concordance_test": round(float(ci), 3),
               "KM_median_days_test": round(float(km.median_survival_time_), 1),
               "model_median_of_medians_days": round(float(np.median(pred_median)), 1),
               "effect_price_ratio_+10pct": round(float(np.exp(coefs["log_price_ratio"] * np.log(1.1)) - 1), 3)}
    print("Test metrics:", metrics)
    print("\nTop slow-down (+) / speed-up (-) effects on time-to-sell (log-time coefficients):")
    print(coefs.drop("Intercept").round(3).to_string())
    json.dump(metrics, open(MODELS / "time_metrics.json", "w"), indent=2)