"""Runs the whole study, for all three stocks, in order.

    python run_all.py

Uses the saved prices in data/, so no download is needed. Replaces the files in results/.
"""
import os
import subprocess
import sys


def run(*args):
    print('\n>>>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


if os.path.exists('results/all_runs.csv'):
    os.remove('results/all_runs.csv')              # the main script adds rows to this file

for ticker in ['AAPL', 'JPM', 'KO']:
    for features in ['BASELINE', 'RSI', 'MACD', 'BB', 'OBV', 'AD_BASELINE', 'AD', 'ALL']:
        run('Revised_ProjectV1.py', ticker, features)   # Tables 1-3

run('Baseline_comparisons.py')                     # Table 4
run('extra_checks.py')                             # Table 5, Figures 2 and 3
run('final_checks.py')                             # seed-averaged accuracy, counts, block lengths
run('training_curves.py')                          # Figure 1 and the number of epochs
print('\nDone. Results are in results/')
