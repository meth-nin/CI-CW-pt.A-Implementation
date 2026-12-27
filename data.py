from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "autos.csv"
OUT = ROOT / "data" / "cars_clean.parquet"

TRANSLATE = {
    "vehicleType": {"limousine": "sedan", "kleinwagen": "small_car", "kombi": "estate",
                    "bus": "van", "cabrio": "convertible", "coupe": "coupe", "suv": "suv",
                    "andere": "other"},
    "gearbox": {"manuell": "manual", "automatik": "automatic"},
    "fuelType": {"benzin": "petrol", "diesel": "diesel", "lpg": "lpg", "cng": "cng",
                 "hybrid": "hybrid", "elektro": "electric", "andere": "other"},
    "notRepairedDamage": {"ja": "yes", "nein": "no"},
}

FEATURES_CAT = ["brand", "model", "vehicle_type", "gearbox", "fuel_type", "damage"]
FEATURES_NUM = ["age_years", "kilometer", "power_ps"]

def load_and_clean(raw_path=RAW):
    df = pd.read_csv(raw_path, encoding="latin-1",
                     parse_dates=["dateCrawled", "dateCreated", "lastSeen"])
    n0 = len(df)
    log = [("raw listings", n0)]

    def step(mask, label):
        nonlocal df
        df = df[mask].copy()
        log.append((label, len(df)))

    #only genuine private sale offers
    step((df.offerType == "Angebot") & (df.seller == "privat"), "sale offers only")
    #realistic dealer relevant price band = <500 = scrap/typos, >50k = luxury
    step(df.price.between(500, 50_000), "price 500-50,000 EUR")
    #plausible registration years and power
    step(df.yearOfRegistration.between(1995, 2016), "registered 1995-2016")
    step(df.powerPS.between(40, 500), "power 40-500 PS")
    #avoid left truncation keep ads created inside the crawl window
    crawl_start = df.dateCrawled.min().normalize()
    step(df.dateCreated >= crawl_start, "ad created inside crawl window")

    #target 1 = time on market + censoring flag
    crawl_end = df.dateCrawled.max()
    df["duration_days"] = (df.lastSeen - df.dateCreated).dt.total_seconds() / 86400
    #ads seen in the final 24h were still online when crawling stopped = censored
    df["sold"] = (df.lastSeen < crawl_end - pd.Timedelta(days=1)).astype(int)
    step(df.duration_days > 0, "positive duration")

    #features
    reg_month = df.monthOfRegistration.replace(0, 6)  #0 = unknown mid year
    df["age_years"] = (2016 + 3 / 12) - (df.yearOfRegistration + (reg_month - 1) / 12)
    df["age_years"] = df.age_years.clip(lower=0)
    df["power_ps"] = df.powerPS
    df["vehicle_type"] = df.vehicleType.map(TRANSLATE["vehicleType"]).fillna("unknown")
    df["gearbox"] = df.gearbox.map(TRANSLATE["gearbox"]).fillna("unknown")
    df["fuel_type"] = df.fuelType.map(TRANSLATE["fuelType"]).fillna("unknown")
    df["damage"] = df.notRepairedDamage.map(TRANSLATE["notRepairedDamage"]).fillna("unknown")
    df["model"] = df.model.fillna("other")
    #rare models = 'other'
    counts = df.model.value_counts()
    df.loc[df.model.isin(counts[counts < 30].index), "model"] = "other"

    #reposted ads = the same car listed again
    #merge each group into one car first time it appeared to last time it was seen
    key = ["name", "price", "kilometer", "age_years", "brand", "model", "power_ps"]
    n_before = len(df)
    df = df.sort_values("dateCreated")
    agg = df.groupby(key, observed=True, sort=False).agg(
        first_created=("dateCreated", "min"), last_seen=("lastSeen", "max"))
    df = df.drop_duplicates(key, keep="last").merge(agg, on=key, how="left")
    df["dateCreated"] = df.first_created
    df["duration_days"] = (df.last_seen - df.first_created).dt.total_seconds() / 86400
    df["sold"] = (df.last_seen < crawl_end - pd.Timedelta(days=1)).astype(int)
    log.append((f"reposts merged ({n_before - len(df):,} copies)", len(df)))

    keep = ["name"] + FEATURES_CAT + FEATURES_NUM + ["price", "duration_days", "sold", "dateCreated"]
    df = df[keep].reset_index(drop=True)
    for c in FEATURES_CAT:
        df[c] = df[c].astype("category")
    return df, log, crawl_start, crawl_end

if __name__ == "__main__":
    df, log, cs, ce = load_and_clean()
    print("Cleaning log:")
    for label, n in log:
        print(f"  {label:<35} {n:>8,}")
    print(f"\nCrawl window: {cs.date()} to {ce}")
    print(f"Final cars: {len(df):,}  |  brands {df.brand.nunique()}  models {df.model.nunique()}")
    print(f"Price EUR: median {df.price.median():,.0f}  mean {df.price.mean():,.0f}")
    print(f"Days online: median {df.duration_days.median():.1f}  |  sold (observed) {df.sold.mean():.1%}, still online (censored) {1-df.sold.mean():.1%}")
    df.to_parquet(OUT)
    print("saved", OUT)