"""Training curves for the Coca-Cola price-and-volume baseline (Figure 1, Section 3.3).

Trains the same network as Revised_ProjectV1.py, saves one plot per seed in results/ and
prints how many epochs each seed ran.

Run from the project folder:
    python training_curves.py
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import callbacks
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler

tf.config.experimental.enable_op_determinism()
df = pd.read_csv('data/KO_with_indicators.csv', index_col=0).replace([np.inf, -np.inf], np.nan).dropna()
a, b = int(len(df) * 0.60), int(len(df) * 0.80)
X, Y = df[['ret_1', 'ret_3', 'vol_ratio']].values, df['Target'].values.reshape(-1, 1)
sx, sy = StandardScaler().fit(X[:a]), StandardScaler().fit(Y[:a])

os.makedirs('results', exist_ok=True)
rows = []
for seed in [7, 42, 50, 100, 123]:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = Sequential([Input(shape=(3,)), Dense(12, activation='relu', kernel_regularizer=l2(0.05)),
                        Dense(10, activation='relu'), Dense(1, activation='linear')])
    model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.001))
    stop = callbacks.EarlyStopping(min_delta=0.001, monitor='val_loss', patience=20, restore_best_weights=True)
    h = model.fit(sx.transform(X[:a]), sy.transform(Y[:a]), epochs=200, batch_size=32, verbose=0,
                  validation_data=(sx.transform(X[a:b]), sy.transform(Y[a:b])), callbacks=[stop]).history
    rows.append(dict(seed=seed, epochs=len(h['loss'])))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(h['loss'], label='train')
    ax.plot(h['val_loss'], label='validation')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    fig.savefig(f'results/KO_curves_seed{seed}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
out = pd.DataFrame(rows)
out.to_csv('results/KO_epochs.csv', index=False)
print(out.to_string(index=False))
