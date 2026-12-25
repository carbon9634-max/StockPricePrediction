# Do common technical indicators improve short-term stock return prediction?

Code, data and results for a study of whether RSI, MACD, A/D, OBV and Bollinger Bands help a small neural network predict three-hour returns for Apple (AAPL), JPMorgan (JPM) and Coca-Cola (KO).

## Run everything

Install the packages:

```
pip install yfinance TA-Lib tensorflow scikit-learn pandas numpy matplotlib
```

Then, from this folder:

```
python run_all.py
```

`run_all.py` is a driver script. It runs the full study for all three stocks by running each step below in order, using the saved prices in `data/`. It replaces the files in `results/`. Network and boosted-tree results can differ slightly on another computer or with other package versions. The files in `results/` are the ones used in the paper.

## Run order

These are the steps that `run_all.py` runs, in order. They can also be run one at a time.

| Order | Script | What it does | Where it is used |
| --- | --- | --- | --- |
| 1 | `run_study.py` | Main experiment. Trains the network on five seeds for one stock and one set of inputs. Runs 24 times (3 stocks, 8 sets of inputs). | Tables 1-3 |
| 2 | `Baseline_comparisons.py` | Compares each indicator model with its baseline. | Table 4 |
| 3 | `extra_checks.py` | Runs the simpler models and draws two figures. | Table 5, Figures 2 and 3 |
| 4 | `final_checks.py` | Accuracy of the averaged forecasts, test counts, and other bootstrap block lengths. | Tables 1-3, Sections 3.4, 4.4 and 5 |
| 5 | `training_curves.py` | Training curves and number of epochs for the Coca-Cola baseline. | Figure 1, Section 3.3 |

To run one configuration of the main experiment: `python run_study.py AAPL RSI`. The input sets are `BASELINE`, `RSI`, `MACD`, `BB`, `OBV`, `AD_BASELINE`, `AD` and `ALL`. Each run adds a row to `results/all_runs.csv`.

## Folders and other files

| Name | Contents |
| --- | --- |
| `data/` | Saved hourly prices from Yahoo Finance: `AAPL_1h_2y.csv`, `JPM_1h_2y.csv` and `KO_1h_2y.csv`. The `_with_indicators.csv` files are the same data with indicators added. |
| `results/` | Result tables, saved forecasts and figures. |
| `initial_experiment.ipynb` | Notebook for the initial experiment described in Section 5.1. Its accuracy was scored on validation data and most of its targets ended on a later day, so its results should not be used. |

## Data

Hourly prices from December 20, 2024 to December 14, 2026, downloaded with `yfinance` on December 16, 2026. A new download may not return the same data, because Yahoo Finance only provides about two years of hourly history.
