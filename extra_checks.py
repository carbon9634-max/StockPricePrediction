"""Extra checks requested by reviewers.
1) Ridge regression and gradient-boosted trees on the same split (Reviewer 2)
2) Figures: return distributions, predicted vs actual returns (Reviewer 3)
Run from the project folder, after Revised_ProjectV1.py has been run for every stock:
    python extra_checks.py
Needs: numpy, pandas, scikit-learn, matplotlib. TA-Lib and TensorFlow are not needed.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

ROOT = os.environ.get('PROJECT_ROOT', '.')
OUT = os.environ.get('OUT_DIR', os.path.join(ROOT, 'results'))
NAMES = {'AAPL': 'Apple', 'JPM': 'JPMorgan', 'KO': 'Coca-Cola'}
BASE = ['ret_1', 'ret_3', 'vol_ratio']
SETS = {'BASELINE': BASE,
        'ALL': BASE + ['RSI', 'MACD_n', 'MACD_sig_n', 'MACD_hist_n', 'pctB', 'bandwidth', 'OBV_chg', 'AD_chg']}
BLOCK, B = 6, 2000

def load(t):
    # price and volume features from the saved raw bars; RSI, MACD and bands from the saved indicator file
    raw = pd.read_csv(f'{ROOT}/data/{t}_1h_2y.csv', index_col=0)
    ind = pd.read_csv(f'{ROOT}/data/{t}_with_indicators.csv', index_col=0)
    c, v = raw['Close'], raw['Volume']
    volavg = v.rolling(20).mean()
    f = pd.DataFrame({'ret_1': c.pct_change(), 'ret_3': c.pct_change(3), 'vol_ratio': v / volavg})
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    rng_ = (raw['High'] - raw['Low']).replace(0, np.nan)
    ad = (((2 * c - raw['High'] - raw['Low']) / rng_).fillna(0) * v).cumsum()
    f['OBV_chg'], f['AD_chg'] = obv.diff(3) / volavg, ad.diff(3) / volavg
    df = ind[['Close', 'Target', 'RSI', 'MACD', 'MACD_Signal', 'MACD_Hist', 'BBH', 'BBM', 'BBL']].join(f)
    df['MACD_n'], df['MACD_sig_n'], df['MACD_hist_n'] = df['MACD'] / df['Close'], df['MACD_Signal'] / df['Close'], df['MACD_Hist'] / df['Close']
    df['pctB'] = (df['Close'] - df['BBL']) / (df['BBH'] - df['BBL'])
    df['bandwidth'] = (df['BBH'] - df['BBL']) / df['BBM']
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(df)
    return df, int(n * 0.60), int(n * 0.80)

def boot(y, stat):
    rng, nb = np.random.default_rng(0), int(np.ceil(len(y) / BLOCK))
    out = []
    for _ in range(B):
        s = rng.integers(0, len(y) - BLOCK + 1, nb)
        out.append(stat(np.concatenate([np.arange(q, q + BLOCK) for q in s])[:len(y)]))
    return np.percentile(out, [2.5, 97.5])

def acc(p, y, i=slice(None)):
    p, y = p[i], y[i]; m = y != 0
    return ((p[m] > 0) == (y[m] > 0)).mean() * 100

rows, pred = [], {}
for t in NAMES:
    df, a, b = load(t)
    Y = df['Target'].values
    y = Y[b:]
    p = np.full(len(y), Y[:a].mean())          # always predict the average training return
    lo, hi = boot(y, lambda i: np.mean((p[i] - y[i]) ** 2 - y[i] ** 2))
    rows.append(dict(ticker=t, model='Training mean', run='NONE', mse=np.mean((p - y) ** 2), zero_mse=np.mean(y ** 2),
                     mse_diff_lo=lo, mse_diff_hi=hi, dir=acc(p, y), dir_lo=np.nan, dir_hi=np.nan, alpha=np.nan))
    for run, cols in SETS.items():
        X = df[cols].values
        # ridge: penalty picked on validation, model fitted on training data only
        fits = [make_pipeline(StandardScaler(), Ridge(alpha=al)).fit(X[:a], Y[:a]) for al in 10.0 ** np.arange(-2, 6)]
        ridge = min(fits, key=lambda f: np.mean((f.predict(X[a:b]) - Y[a:b]) ** 2))
        # boosted trees: fixed small settings; target in percent so tiny values are not a numerical problem
        gb = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42).fit(X[:a], Y[:a] * 100)
        for name, p in [('Ridge', ridge.predict(X[b:])), ('Boosted trees', gb.predict(X[b:]) / 100)]:
            pred[t, name, run] = p
            lo, hi = boot(y, lambda i: np.mean((p[i] - y[i]) ** 2 - y[i] ** 2))
            dlo, dhi = boot(y, lambda i: acc(p, y, i))
            rows.append(dict(ticker=t, model=name, run=run, mse=np.mean((p - y) ** 2), zero_mse=np.mean(y ** 2),
                             mse_diff_lo=lo, mse_diff_hi=hi, dir=acc(p, y), dir_lo=dlo, dir_hi=dhi,
                             alpha=ridge[-1].alpha if name == 'Ridge' else np.nan))
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/simple_models.csv', index=False)
print(res.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

cmp_rows = []
for t in NAMES:
    df, a, b = load(t); y = df['Target'].values[b:]
    for name in ['Ridge', 'Boosted trees']:
        p, q = pred[t, name, 'ALL'], pred[t, name, 'BASELINE']
        lo, hi = boot(y, lambda i: np.mean((p[i] - y[i]) ** 2) - np.mean((q[i] - y[i]) ** 2))
        dlo, dhi = boot(y, lambda i: acc(p, y, i) - acc(q, y, i))
        cmp_rows.append(dict(ticker=t, model=name, mse_diff=np.mean((p - y) ** 2) - np.mean((q - y) ** 2), mse_lo=lo, mse_hi=hi,
                             dir_diff=acc(p, y) - acc(q, y), dir_lo=dlo, dir_hi=dhi))
cmp_ = pd.DataFrame(cmp_rows)
cmp_.to_csv(f'{OUT}/simple_models_comparison.csv', index=False)
print(cmp_.to_string(index=False, float_format=lambda v: f'{v:.3g}'))

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400})
BLUE = '#1F5A99'
# Shows: Return distributions: three histograms, three-hour return across, observations up, for Apple, JPMorgan and Coca-Cola, all on one scale.
# Methods: fig_return_distributions.png
# 1. Took every three-hour return that stays inside one trading day, after indicator warm-up rows were removed.
# 2. Counted returns in equal-width bins, the same bins for each stock.
# 3. Marked zero, and printed each stock's standard deviation.
fig1, axs = plt.subplots(3, 1, figsize=(3.4, 4.3), sharex=True, sharey=True, layout='constrained')
R3 = {t: load(t)[0]['Target'].values * 100 for t in NAMES}
lim = np.ceil(max(np.abs(r).max() for r in R3.values()))
bins = np.arange(-lim, lim + 0.1, 0.25)
for ax, t in zip(axs, NAMES):
    ax.hist(R3[t], bins=bins, color=BLUE)
    ax.axvline(0, color='black', lw=0.8, ls='--')
    ax.set_title(NAMES[t], loc='left')
    ax.text(0.98, 0.9, f'n = {len(R3[t]):,}\nSD = {R3[t].std():.2f}%', transform=ax.transAxes, ha='right', va='top', fontsize=8)
axs[1].set_ylabel('Number of observations')
axs[2].set_xlabel('Three-hour return (%)')
fig1.savefig(f'{OUT}/fig_return_distributions.png', bbox_inches='tight')

# Shows: Predicted against actual returns: three scatter plots, actual three-hour return across, predicted up, for the all-indicators network on Apple, JPMorgan and Coca-Cola.
# Methods: fig_predicted_vs_actual.png
# 1. Averaged the all-indicators network's test-set forecasts over its five random seeds.
# 2. Plotted each forecast against the actual return, with the same scale on both axes.
# 3. Drew the diagonal where a perfect forecast would fall.
fig2, axs = plt.subplots(3, 1, figsize=(3.4, 7.6), sharex=True, sharey=True, layout='constrained')
P = {t: (np.load(f'{ROOT}/results/{t}_y.npy') * 100, np.load(f'{ROOT}/results/{t}_ALL_ens.npy') * 100) for t in NAMES}
L = 1.05 * max(np.abs(v).max() for pair in P.values() for v in pair)
for ax, t in zip(axs, NAMES):
    y, p = P[t]
    ax.plot([-L, L], [-L, L], color='#6B6B6B', lw=1, ls='--')
    ax.scatter(y, p, s=7, color=BLUE, alpha=0.5, lw=0)
    ax.set(xlim=(-L, L), ylim=(-L, L), aspect='equal')
    ax.set_title(NAMES[t], loc='left')
axs[0].text(0.03, 0.96, 'dashed line:\nperfect forecast', transform=axs[0].transAxes, va='top', fontsize=8)
axs[1].set_ylabel('Predicted three-hour return (%)')
axs[2].set_xlabel('Actual three-hour return (%)')
fig2.savefig(f'{OUT}/fig_predicted_vs_actual.png', bbox_inches='tight')
