# Do common technical indicators improve short-term stock return prediction?

Code, data and results for a study of whether RSI, MACD, A/D, OBV and Bollinger Bands help a small neural network predict three-hour returns for Apple (AAPL), JPMorgan (JPM) and Coca-Cola (KO).

## Files

| File | What it does |
| --- | --- |
| `Revised_ProjectV1.py` | Main experiment. Trains the network on five seeds for one stock and one set of inputs. |
| `Baseline_comparisons.py` | Compares each indicator model with its baseline (Table 4). |
| `extra_checks.py` | Runs the simpler models (Table 5) and draws Figures 2 and 3. |
| `Original_version.ipynb` | Notebook used for the original submission. It contains errors that are corrected in the revised code, so its results should not be used. |
| `data/` | Hourly prices from Yahoo Finance, and the same data with indicators added. |
| `results/` | Result tables, saved forecasts and figures. |

## Data

Hourly prices from December 20, 2024 to December 14, 2026, downloaded with `yfinance` on December 16, 2026. The scripts read the saved files in `data/`. A new download may not return the same data, because Yahoo Finance only provides about two years of hourly history.

## How to run

Install the packages:

```
pip install yfinance TA-Lib tensorflow scikit-learn pandas numpy matplotlib
```

Each run of the main script adds a row to `results/all_runs.csv`, so delete that file before a full rerun. Then run all 24 configurations:

```
for t in AAPL JPM KO; do
  for r in BASELINE RSI MACD BB OBV AD_BASELINE AD ALL; do
    python Revised_ProjectV1.py $t $r
  done
done
```

Then run the comparisons and extra checks:

```
python Baseline_comparisons.py
python extra_checks.py
```
