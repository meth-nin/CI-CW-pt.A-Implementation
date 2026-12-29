# CM4607 Computational Intelligence CW Part A
Used-Car Auction Bidding with a Multi-Objective GA

## Setup
download the requirements first using - pip install -r requirements.txt
then ownload `autos.csv` from Kaggle: Used Cars Data from eBay Kleinanzeigen - https://www.kaggle.com/datasets/sijovm/used-cars-data-from-ebay-kleinanzeigen/data?select=autos.csv and put it in `data/autos.csv`.

## Run order

go with this order
1. `data.py` | Cleans the listings and merges re-posts | `data/cars_clean.parquet` |
2. `eda.py` | Draws the exploratory figures | `reports/figures/01–06` |
3. `price.py` | Trains the price quantile models | `models/price_quantiles.joblib`, train/test splits in `data/` |
4. `time_model.py` | Trains the time-to-sell survival model | `models/time_to_sell.joblib` |
5. `m4_lot.py` | Builds the 200-car auction lot | `data/auction_lot.parquet` |
6. `m5_simulator.py` | Sanity-checks the simulator | console only |
7. `m6_optimise.py` | Runs NSGA-II (1–1.5 min) | `results/pareto_*`, `m6_summary.json` |
8. `m7_experiments.py` | Runs experiments E1–E5 (~17 min) | `results/e1–e5*.csv`, figures 07–12 |
9. `export_dashboard.py` | Exports results for the dashboard | `dashboard/data.js` |

Re-running a script overwrites its previous output.

## Dashboard

Open `dashboard/index.html` in any browser. Pick a preset or click a plan on the Pareto front to get its bid sheet, then download it as CSV. Re-run `export_dashboard.py` after any change to the results.