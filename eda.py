from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 120, 
    "axes.spines.top": False, 
    "axes.spines.right": False
    })

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close()
    print("saved", name)

raw = pd.read_csv(ROOT / "data" / "autos.csv", encoding="latin-1", usecols=["price", "yearOfRegistration", "powerPS"])
df = pd.read_parquet(ROOT / "data" / "cars_clean.parquet")

#raw junk = share of raw listings each filter catches
checks = {
    "price < EUR 500\n(scrap, typos, 0)": (raw.price < 500).mean(),
    "price > EUR 50,000\n(luxury / fake e.g. 99,999,999)": (raw.price > 50000).mean(),
    "registered before 1995\nor after 2016": (~raw.yearOfRegistration.between(1995, 2016)).mean(),
    "power < 40 or > 500 PS\n(0 = missing, 20,000 = typo)": (~raw.powerPS.between(40, 500)).mean(),
}
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(list(checks)[::-1], [v * 100 for v in list(checks.values())[::-1]], color="#c8553d")
for i, v in enumerate(list(checks.values())[::-1]):
    ax.text(v * 100 + 0.2, i, f"{v:.1%}", va="center")
ax.set_xlabel("% of raw listings (371,528)")
ax.set_title(f"Raw data problems:\nmax price EUR {raw.price.max():,}, years {raw.yearOfRegistration.min()}-{raw.yearOfRegistration.max()}")
save("01_raw_junk.png")

#clean price distribution
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(df.price, bins=np.logspace(np.log10(500), np.log10(50000), 60), color="#2a6f97")
ax.set_xscale("log"); ax.set_xlabel("Asking price (EUR, log scale)"); ax.set_ylabel("Cars")
ax.axvline(df.price.median(), color="k", ls="--", lw=1)
ax.set_title(f"Clean prices: median EUR {df.price.median():,.0f} (right-skewed, so models use log price)")
save("02_price_distribution.png")

#depreciation
fig, ax = plt.subplots(figsize=(7, 3.6))
g = df.assign(age=df.age_years.round()).groupby("age").price
q = g.quantile([0.1, 0.5, 0.9]).unstack()
q = q[(g.size() > 200) & (q.index >= 1)]
ax.fill_between(q.index, q[0.1], q[0.9], alpha=0.25, color="#2a6f97", label="10th-90th percentile")
ax.plot(q.index, q[0.5], color="#2a6f97", lw=2, label="median")
ax.set_yscale("log"); ax.set_xlabel("Car age (years)"); ax.set_ylabel("Price (EUR, log)")
ax.set_title("Depreciation: price falls with age, with a wide spread at every age"); ax.legend()
save("03_price_vs_age.png")

#same car different prices - uncertainty
top = (df.assign(age=df.age_years.round())
         .groupby(["brand", "model", "age"], observed=True).price
         .agg(["size", "median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)]))
top.columns = ["n", "p50", "p10", "p90"]
top = top[top.n >= 300].sort_values("n", ascending=False).head(10).iloc[::-1]
labels = [f"{b} {m}, {int(a)}y (n={n})" for (b, m, a), n in zip(top.index, top.n)]
fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(top))
ax.hlines(y, top.p10, top.p90, color="#2a6f97", lw=6, alpha=0.4)
ax.plot(top.p50, y, "o", color="#2a6f97")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Price (EUR): dot = median, bar = 10th-90th percentile")
ax.set_title("Same model, same age, very different prices\n-> predict a range, not one number")
save("04_same_car_spread.png")

#time online + censoring
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist([df.duration_days[df.sold == 1], df.duration_days[df.sold == 0]], bins=np.arange(0, 35, 1),
           stacked=True, color=["#2a6f97", "#e09f3e"], label=["disappeared (sold)", "still online (censored)"])
ax[0].set_xlabel("Days online"); ax[0].set_ylabel("Cars"); ax[0].legend(); ax[0].set_title("Days on market")
km = KaplanMeierFitter().fit(df.duration_days, df.sold, label="Kaplan-Meier (uses censored cars)")
km.plot_survival_function(ax=ax[1], ci_show=False, color="#2a6f97")
naive = df[df.sold == 1].duration_days
t = np.linspace(0, 32, 200)
ax[1].plot(t, [(naive > x).mean() for x in t], ls="--", color="#999", label="naive (censored cars deleted)")
ax[1].set_xlabel("Days"); ax[1].set_ylabel("Share of cars still unsold"); ax[1].legend(fontsize=8)
ax[1].set_title(f"Deleting censored cars makes cars look faster\nKM median {km.median_survival_time_:.1f} d vs naive {naive.median():.1f} d")
save("05_time_to_sell_censoring.png")

#price vs selling speed within the same car type compare each car with near identical cars
d = df.assign(age=df.age_years.round(), km_band=pd.cut(df.kilometer, [0, 50e3, 100e3, 125e3, 150e3]))
g = d.groupby(["brand", "model", "age", "km_band"], observed=True).price
d = d.assign(rel=d.price / g.transform("median"), n=g.transform("size"))
d = d[d.n >= 20]
d["band"] = pd.cut(d.rel, [0, 0.7, 0.9, 1.1, 1.3, 10], labels=["<70%", "70-90%", "90-110%", "110-130%", ">130%"])
fig, ax = plt.subplots(figsize=(7, 3.6))
for band, c in zip(d.band.cat.categories, plt.cm.viridis(np.linspace(0.1, 0.9, 5))):
    sub = d[d.band == band]
    KaplanMeierFitter().fit(sub.duration_days, sub.sold, label=f"{band} of similar cars' median (n={len(sub):,})").plot_survival_function(ax=ax, ci_show=False, color=c)
ax.set_xlabel("Days"); ax.set_ylabel("Share still unsold")
ax.set_title("Priced above similar cars (same model, age, km) -> sells slower")
ax.legend(fontsize=8)
save("06_price_vs_time_to_sell.png")