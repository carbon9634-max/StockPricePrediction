import numpy as np, pandas as pd

tickers = ['AAPL', 'JPM', 'KO']
pairs = {'RSI': 'BASELINE', 'MACD': 'BASELINE', 'BB': 'BASELINE', 'OBV': 'BASELINE',
         'ALL': 'BASELINE', 'AD': 'AD_BASELINE'}      # A/D is compared with the baseline that has High/Low
BLOCK, B = 6, 2000
d = lambda a, y, mm: ((a[mm] > 0) == (y[mm] > 0)).mean() * 100
rows = []
for t in tickers:
    y = np.load(f'results/{t}_y.npy')
    for run, base in pairs.items():
        a = np.load(f'results/{t}_{run}_ens.npy')
        b = np.load(f'results/{t}_{base}_ens.npy')
        rng = np.random.default_rng(0)
        nb = int(np.ceil(len(y) / BLOCK))
        mse_d, dir_d = [], []
        for _ in range(B):
            starts = rng.integers(0, len(y) - BLOCK + 1, nb)
            i = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:len(y)]
            mm = y[i] != 0
            mse_d.append(np.mean((a[i] - y[i])**2) - np.mean((b[i] - y[i])**2))
            dir_d.append(d(a[i], y[i], mm) - d(b[i], y[i], mm))
        mm = y != 0
        rows.append(dict(ticker=t, indicator=run, baseline=base,
                         mse_diff=np.mean((a - y)**2) - np.mean((b - y)**2),
                         mse_lo=np.percentile(mse_d, 2.5), mse_hi=np.percentile(mse_d, 97.5),
                         dir_diff=d(a, y, mm) - d(b, y, mm),
                         dir_lo=np.percentile(dir_d, 2.5), dir_hi=np.percentile(dir_d, 97.5)))
out = pd.DataFrame(rows)
out.to_csv('results/comparison.csv', index=False)
print(out.to_string(index=False, float_format=lambda v: f'{v:.3g}'))