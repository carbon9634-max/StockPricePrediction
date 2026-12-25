"""Small checks on the saved forecasts. No training, takes about a minute.

Prints, and saves in results/:
  seed_averaged_accuracy.csv  accuracy of the seed-averaged forecast, with its interval (Tables 1-3)
  test_counts.csv             test rows, rows with a return of exactly zero, and ups and downs
  block_sensitivity.csv       the 36 comparisons with bootstrap blocks of 3, 6 and 12 (Section 3.4)
  all_vs_ad_baseline.csv      all-indicators model against the A/D baseline (Section 4.4)
  forecast_spread.csv         spread of the forecasts compared with actual returns (Section 5)

Run from the project folder after Revised_ProjectV1.py has been run for every stock:
    python final_checks.py
"""
import numpy as np, pandas as pd

TICKERS = ['AAPL', 'JPM', 'KO']
RUNS = ['BASELINE', 'RSI', 'MACD', 'BB', 'OBV', 'AD_BASELINE', 'AD', 'ALL']
PAIRS = {'RSI': 'BASELINE', 'MACD': 'BASELINE', 'BB': 'BASELINE', 'OBV': 'BASELINE',
         'ALL': 'BASELINE', 'AD': 'AD_BASELINE'}
B = 2000
P = {(t, r): np.load(f'results/{t}_{r}_ens.npy') for t in TICKERS for r in RUNS}
Y = {t: np.load(f'results/{t}_y.npy') for t in TICKERS}


def acc(p, y):
    m = y != 0
    return ((p[m] > 0) == (y[m] > 0)).mean() * 100


def boot(n, stat, block=6):
    rng, nb = np.random.default_rng(0), int(np.ceil(n / block))
    out = []
    for _ in range(B):
        s = rng.integers(0, n - block + 1, nb)
        out.append(stat(np.concatenate([np.arange(q, q + block) for q in s])[:n]))
    return np.percentile(out, [2.5, 97.5], axis=0)


def compare(t, run, base, block):
    y, p, q = Y[t], P[t, run], P[t, base]
    f = lambda i: (np.mean((p[i] - y[i]) ** 2) - np.mean((q[i] - y[i]) ** 2), acc(p[i], y[i]) - acc(q[i], y[i]))
    d = f(np.arange(len(y)))
    lo, hi = boot(len(y), f, block)
    return dict(ticker=t, indicator=run, baseline=base, block=block,
                mse_diff=d[0], mse_lo=lo[0], mse_hi=hi[0], mse_excludes_zero=bool(lo[0] > 0 or hi[0] < 0),
                dir_diff=d[1], dir_lo=lo[1], dir_hi=hi[1], dir_excludes_zero=bool(lo[1] > 0 or hi[1] < 0))


def save(name, rows):
    d = pd.DataFrame(rows)
    d.to_csv(f'results/{name}.csv', index=False)
    print('\n' + name)
    print(d.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return d


rows = []
for t in TICKERS:
    for r in RUNS:
        lo, hi = boot(len(Y[t]), lambda i: acc(P[t, r][i], Y[t][i]))
        rows.append(dict(ticker=t, run=r, dir_seed_averaged=acc(P[t, r], Y[t]), dir_lo=lo, dir_hi=hi))
save('seed_averaged_accuracy', rows)
save('test_counts', [dict(ticker=t, test_rows=len(Y[t]), zero_returns=int((Y[t] == 0).sum()),
                          used_for_direction=int((Y[t] != 0).sum()), up=int((Y[t] > 0).sum()),
                          down=int((Y[t] < 0).sum())) for t in TICKERS])
s = save('block_sensitivity', [compare(t, r, b, k) for k in (3, 6, 12) for t in TICKERS for r, b in PAIRS.items()])
print('\nIntervals that exclude zero, by block length:')
print(s.groupby('block')[['mse_excludes_zero', 'dir_excludes_zero']].sum())
save('all_vs_ad_baseline', [compare(t, 'ALL', 'AD_BASELINE', 6) for t in TICKERS])
save('forecast_spread', [dict(ticker=t, run=r, sd_ratio=P[t, r].std() / Y[t].std()) for t in TICKERS for r in RUNS])
