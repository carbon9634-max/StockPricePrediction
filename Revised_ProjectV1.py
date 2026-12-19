
#Imported from original code in colab.

#Imports Librarys
import yfinance as yf
import talib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import preprocessing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.metrics import mean_absolute_error
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import callbacks
#------------------------------------------------------------------------------------------------------------------------
#Dataset Creation
end_date = pd.Timestamp('2026-12-15')
ticker = 'KO'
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

df = df.drop(columns=['High', 'Low'])

print("DataFrame after removing 'High' and 'Low' columns:")
print(df.head())
print(f"New DataFrame shape: {df.shape}")

# Remove all rows with NaN values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

print(f"New DataFrame shape after dropping NaNs: {df.shape}")

df.shape

BASE = ['ret_1', 'ret_3', 'vol_ratio']

FEATURES = BASE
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

seed = 42
tf.keras.backend.clear_session()
tf.config.experimental.enable_op_determinism()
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
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend();
os.makedirs('results', exist_ok=True)
plt.savefig(f'results/{ticker}_curves.png', dpi=200)
plt.close()
print("Epochs actually run:", len(history.history['loss']))


from sklearn.metrics import mean_squared_error

y_val_hat_scaled = model.predict(X_val_scaled)
y_val_hat_original_scale = scaler_Y.inverse_transform(y_val_hat_scaled)
print('Validation Mean Squared Error:', mean_squared_error(y_val, y_val_hat_original_scale))

y_train_hat_scaled = model.predict(X_train_scaled)
y_train_hat_original_scale = scaler_Y.inverse_transform(y_train_hat_scaled)
print('Training Mean Squared Error:', mean_squared_error(y_train, y_train_hat_original_scale))


val_mae = mean_absolute_error(
    y_val,
    y_val_hat_original_scale
)
print("Validation MAE", val_mae)

actual_direction = y_val>0
predicted_direction = y_val_hat_original_scale>0
direction_accuracy = (actual_direction == predicted_direction).mean() * 100
print(f"Direction Accuracy {direction_accuracy:.2f}%")

baseline_mse = np.mean(y_val**2)
print("Zero-return baseline MSE:", np.mean(y_val ** 2))



#test set results.
y_test_hat = scaler_Y.inverse_transform(model.predict(X_test_scaled))

test_mse = mean_squared_error(y_test, y_test_hat)
zero_mse = np.mean(y_test ** 2)

mask = y_test.flatten() != 0          # a return of exactly 0 has no direction
test_dir = ((y_test.flatten()[mask] > 0) == (y_test_hat.flatten()[mask] > 0)).mean() * 100

majority_up = (y_val > 0).mean() >= 0.5            # majority direction learned from validation
majority_acc = ((y_test.flatten()[mask] > 0) == majority_up).mean() * 100

print("Test rows:", len(y_test))
print("Test MSE:", test_mse)
print("Zero-return MSE (test):", zero_mse)
print(f"Test directional accuracy: {test_dir:.2f}%")
print(f"Majority benchmark (from validation): {majority_acc:.2f}%")






