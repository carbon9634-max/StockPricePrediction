
#Imported from original code in colab.

#Imports Librarys
import sys
import yfinance as yf
import talib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import preprocessing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import callbacks
#------------------------------------------------------------------------------------------------------------------------
#Dataset Creation
end_date = pd.Timestamp('2026-12-15')
ticker = sys.argv[1] if len(sys.argv) > 1 else 'KO'
start_date = pd.Timestamp('2024-12-20')

import os
os.makedirs('data', exist_ok=True)
csv_path = f'data/{ticker}_1h_2y.csv'

if os.path.exists(csv_path):
    raw = pd.read_csv(csv_path, index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True).tz_convert('America/New_York')
else:
    raw = yf.download(
        ticker,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        interval='1h'
    )
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    raw = raw[['Open', 'High', 'Low', 'Close', 'Volume']]
    raw.to_csv(csv_path)
    print("Saved to:", os.path.abspath(csv_path))

df = raw.copy()
if not df.empty:




    df['Open'] = df['Open'].astype(np.float64)
    df['High'] = df['High'].astype(np.float64)
    df['Low'] = df['Low'].astype(np.float64)
    df['Close'] = df['Close'].astype(np.float64)
    df['Volume'] = df['Volume'].astype(np.float64)

    #
    df['BBH'], df['BBM'], df['BBL'] = talib.BBANDS(
        df['Close'].values,
        timeperiod=20, # Default timeperiod for Bollinger Bands
        nbdevup=2,     # Default upper band deviation
        nbdevdn=2,     # Default lower band deviation
        matype=0       # MA_TYPE: 0 for SMA (Simple Moving Average)
    )

    # Calculate RSI (Relative Strength Index)
    df['RSI'] = talib.RSI(df['Close'].values, timeperiod=14)

    # Calculate MACD (Moving Average Convergence Development)
    # MACD returns three series: MACD, MACD Signal, and MACD Histogram
    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = talib.MACD(
        df['Close'].values,
        fastperiod=12,  # Default for MACD
        slowperiod=26,  # Default for MACD
        signalperiod=9  # Default for MACD Signal Line
    )

    # Calculate A/D (Accumulation/Distribution Line)
    df['AD'] = talib.AD(df['High'].values, df['Low'].values, df['Close'].values, df['Volume'].values)


    # Calculate OBV (On-Balance Volume)
    df['OBV'] = talib.OBV(df['Close'].values, df['Volume'].values)
    volavg = df['Volume'].rolling(20).mean()

    df['ret_1'] = df['Close'].pct_change()
    df['ret_3'] = df['Close'].pct_change(3)
    df['vol_ratio'] = df['Volume'] / volavg

    df['MACD_n'] = df['MACD'] / df['Close']
    df['MACD_sig_n'] = df['MACD_Signal'] / df['Close']
    df['MACD_hist_n'] = df['MACD_Hist'] / df['Close']
    df['pctB'] = (df['Close'] - df['BBL']) / (df['BBH'] - df['BBL'])
    df['bandwidth'] = (df['BBH'] - df['BBL']) / df['BBM']
    df['OBV_chg'] = df['OBV'].diff(3) / volavg
    df['AD_chg'] = df['AD'].diff(3) / volavg
    df['range'] = (df['High'] - df['Low']) / df['Close']




#_________________________________________________________________________________________________________________________
print(f"Dataset shape: {df.shape}")

df['Target'] = df['Close'].shift(-3)/df['Close']-1
dates = df.index.to_series().dt.date
same_day = dates.shift(-3) == dates
df['Target'] = df['Target'].where(same_day)
df = df[~df['Target'].isnull()]

print(df['Target'].describe())

df.to_csv(f'data/{ticker}_with_indicators.csv')


print("DataFrame after removing 'High' and 'Low' columns:")
print(df.head())
print(f"New DataFrame shape: {df.shape}")

# Remove all rows with NaN values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

print(f"New DataFrame shape after dropping NaNs: {df.shape}")


BASE = ['ret_1', 'ret_3', 'vol_ratio']

RUN_NAME = sys.argv[2] if len(sys.argv) > 2 else 'BASELINE'
extra = {'BASELINE': [], 'RSI': ['RSI'], 'MACD': ['MACD_n', 'MACD_sig_n', 'MACD_hist_n'],
         'BB': ['pctB', 'bandwidth'], 'OBV': ['OBV_chg'], 'AD_BASELINE': ['range'],
         'AD': ['range', 'AD_chg'],
         'ALL': ['RSI', 'MACD_n', 'MACD_sig_n', 'MACD_hist_n', 'pctB', 'bandwidth', 'OBV_chg', 'AD_chg']}
FEATURES = BASE + extra[RUN_NAME]
X = df[FEATURES].values
print(df[FEATURES].describe().T[['min', 'max', 'mean']])
print(X.shape)

Y = df['Target'].values.reshape(-1,1)
print(Y.shape)

print(df.shape)

n = len(X)
train_end = int(n * 0.60)
val_end = int(n * 0.80)

x_train, x_val, x_test = X[:train_end], X[train_end:val_end], X[val_end:]
y_train, y_val, y_test = Y[:train_end], Y[train_end:val_end], Y[val_end:]

print(x_train.shape, x_val.shape, x_test.shape)

scaler_X = preprocessing.StandardScaler()
scaler_X.fit(x_train)
X_train_scaled = scaler_X.transform(x_train)
X_val_scaled = scaler_X.transform(x_val)
X_test_scaled = scaler_X.transform(x_test)


scaler_Y = preprocessing.StandardScaler()
scaler_Y.fit(y_train)
Y_train_scaled = scaler_Y.transform(y_train)
Y_val_scaled = scaler_Y.transform(y_val)


from tensorflow.keras.regularizers import l2


import tensorflow as tf

SEEDS = [7, 42, 50, 100, 123]
val_preds, test_preds, epochs_run = [], [], []
os.makedirs('results', exist_ok=True)
tf.config.experimental.enable_op_determinism()
for seed in SEEDS:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)


    early_stopping = callbacks.EarlyStopping(
        min_delta = 0.001,
        monitor = 'val_loss',
        patience = 20,
        restore_best_weights = True
    )
    model = Sequential([
        Input(shape=(X_train_scaled.shape[1],)),
        Dense(12, activation='relu', kernel_regularizer=l2(0.05)),
        Dense(10, activation='relu'),
        Dense(1, activation='linear'),
    ])


    model.compile(loss = 'mean_squared_error', optimizer = Adam(learning_rate = 0.001))

    history = model.fit(X_train_scaled, Y_train_scaled, epochs = 200,batch_size = 32, verbose = 0, validation_data = (X_val_scaled, Y_val_scaled), callbacks = early_stopping)

    epochs_run.append(len(history.history['loss']))
    test_preds.append(scaler_Y.inverse_transform(model.predict(X_test_scaled, verbose=0)).flatten())

test_preds = np.array(test_preds)
yt = y_test.flatten()
m = yt != 0                                   # a return of exactly 0 has no direction

test_mse = ((test_preds - yt) ** 2).mean(axis=1)
test_dir = ((test_preds[:, m] > 0) == (yt[m] > 0)).mean(axis=1) * 100
majority_acc = ((yt[m] > 0) == ((y_val > 0).mean() >= 0.5)).mean() * 100




test_ens = test_preds.mean(axis=0)      # average forecast across the 5 seeds

rng = np.random.default_rng(0)
BLOCK, B = 6, 2000
def boot(stat_fn):
    nb = int(np.ceil(len(yt) / BLOCK))
    out = []
    for _ in range(B):
        starts = rng.integers(0, len(yt) - BLOCK + 1, nb)
        idx = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:len(yt)]
        out.append(stat_fn(idx))
    return np.percentile(out, [2.5, 97.5])

def dir_fn(i):
    mm = yt[i] != 0
    return ((test_ens[i][mm] > 0) == (yt[i][mm] > 0)).mean() * 100

dir_ci = boot(dir_fn)
mse_ci = boot(lambda i: np.mean((test_ens[i] - yt[i])**2 - yt[i]**2))
row = dict(ticker=ticker, run=RUN_NAME, mse=test_mse.mean(), mse_sd=test_mse.std(ddof=1), zero_mse=np.mean(yt**2),
           mse_diff_lo=mse_ci[0], mse_diff_hi=mse_ci[1], dir=test_dir.mean(), dir_sd=test_dir.std(ddof=1),
           dir_lo=dir_ci[0], dir_hi=dir_ci[1], majority=majority_acc)
pd.DataFrame([row]).to_csv('results/all_runs.csv', mode='a', header=not os.path.exists('results/all_runs.csv'), index=False)
np.save(f'results/{ticker}_{RUN_NAME}_ens.npy', test_ens)
np.save(f'results/{ticker}_y.npy', yt)
print(out.to_string(index=False, float_format=lambda v: f'{v:.3g}'))