#!/usr/bin/env python3
"""
Step 6: The Dual-Model Experiment.
Trains Model A (Natural) and Model B (Post-Intervention), 
and routes between them.
"""

import argparse
import glob
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.signal import find_peaks

warnings.filterwarnings("ignore")

TIME_FORMAT = "%m/%d/%y %H:%M"
HORIZON = 30
TRAIN_SPLIT = 0.70

PEAK_MIN_HEIGHT = 10.0
PEAK_MIN_DISTANCE_MIN = 60
POST_INTERVENTION_MIN = 60
BUFFER_MIN = 10

def find_time_column(columns):
    for cand in ("Time", "time", "Timestamp", "DateTime"):
        if cand in columns:
            return cand
    return None

def parse_time(series):
    ts = pd.to_datetime(series, format=TIME_FORMAT, errors="coerce")
    if ts.notna().mean() < 0.5:
        ts = pd.to_datetime(series, errors="coerce")
    return ts

def detect_pm_events(pm_series, times):
    smoothed = pm_series.rolling(window=3, center=True, min_periods=1).mean()
    peaks, _ = find_peaks(smoothed, height=PEAK_MIN_HEIGHT, distance=PEAK_MIN_DISTANCE_MIN)
    events = []
    for idx in peaks:
        onset_time = times.iloc[idx]
        end_time = onset_time + pd.Timedelta(minutes=POST_INTERVENTION_MIN)
        if end_time > times.iloc[-1]:
            end_time = times.iloc[-1]
        events.append({"onset": onset_time, "end": end_time})
    return pd.DataFrame(events)

def label_regimes(index, times, events):
    labels = pd.Series(0, index=index, dtype=int)
    for _, ev in events.iterrows():
        onset, end = ev["onset"], ev["end"]
        labels[(times >= onset - pd.Timedelta(minutes=BUFFER_MIN)) & (times < onset)] = -1
        labels[(times >= onset) & (times <= end)] = 1
        labels[(times > end) & (times <= end + pd.Timedelta(minutes=BUFFER_MIN))] = -1
    return labels

def get_route(current_label):
    # If we are in a buffer (-1), look back to see if we just came from a post-intervention event
    # For simplicity, if we are in a post-intervention window (1), use Model B.
    # Otherwise, use Model A.
    return "B" if current_label == 1 else "A"

def evaluate_home(home, path):
    print(f"\n=== Home {home} ===")
    df = pd.read_csv(path, low_memory=False)
    times = parse_time(df[find_time_column(list(df.columns))])
    keep = times.notna().values
    df = df.loc[keep].reset_index(drop=True)
    times = times.loc[keep].reset_index(drop=True)
    
    pm_col = "AVP_IN1_PM25_adj" if "AVP_IN1_PM25_adj" in df.columns else "PMin_adj"
    pm = df[pm_col].ffill().bfill().fillna(0)
    
    events = detect_pm_events(pm, times)
    labels = label_regimes(df.index, times, events)
    
    split_idx = int(len(pm) * TRAIN_SPLIT)
    
    # --- 1. Build Datasets ---
    train_idx = df.index[:split_idx]
    test_idx = df.index[split_idx:]
    
    train_A = pm[train_idx][labels[train_idx] == 0].reset_index(drop=True)
    train_B = pm[train_idx][labels[train_idx] == 1].reset_index(drop=True)
    
    # Baseline gets ALL data
    train_C = pm[train_idx]
    
    print(f"  Training sizes: Baseline={len(train_C)}, Model A={len(train_A)}, Model B={len(train_B)}")
    
    # --- 2. Fit Models ---
    print("  Fitting Baseline...")
    model_C = ARIMA(train_C, order=(2, 0, 1)).fit()
    
    print("  Fitting Model A (Natural)...")
    model_A = ARIMA(train_A, order=(2, 0, 1)).fit() if len(train_A) > 100 else None
    
    print("  Fitting Model B (Post-Int)...")
    model_B = ARIMA(train_B, order=(2, 0, 1)).fit() if len(train_B) > 100 else None
    
    # --- 3. Evaluate ---
    print("  Evaluating...")
    actuals_C, preds_C = [], []
    actuals_dual, preds_dual = [], []
    
    for i in range(0, len(test_idx) - HORIZON, 15):
        hist = pm.iloc[:split_idx + i]
        actual = pm.iloc[split_idx + i + HORIZON]
        
        # Baseline Prediction
        pred_C = model_C.forecast(steps=HORIZON).iloc[-1]
        actuals_C.append(actual)
        preds_C.append(pred_C)
        
        # Dual Prediction (Routing)
        current_label = labels.iloc[split_idx + i - 1] if (split_idx + i - 1) > 0 else 0
        route = get_route(current_label)
        
        if route == "B" and model_B is not None:
            # We are in a post-intervention event. Ask Model B.
            # Note: Model B was trained on a subset, so we just ask it for the forecast
            pred_dual = model_B.forecast(steps=HORIZON).iloc[-1]
        elif model_A is not None:
            # We are in natural state. Ask Model A.
            pred_dual = model_A.forecast(steps=HORIZON).iloc[-1]
        else:
            # Fallback if a model failed to train
            pred_dual = pred_C
            
        actuals_dual.append(actual)
        preds_dual.append(pred_dual)
        
    mae_C = mean_absolute_error(actuals_C, preds_C)
    rmse_C = np.sqrt(mean_squared_error(actuals_C, preds_C))
    
    mae_dual = mean_absolute_error(actuals_dual, preds_dual)
    rmse_dual = np.sqrt(mean_squared_error(actuals_dual, preds_dual))
    
    print(f"  Baseline  -> MAE: {mae_C:.2f}, RMSE: {rmse_C:.2f}")
    print(f"  Dual-Model-> MAE: {mae_dual:.2f}, RMSE: {rmse_dual:.2f}")
    
    if mae_dual < mae_C:
        print("  🎉 SUCCESS: Dual model beat the baseline!")
    else:
        print("  ❌ FAIL: Baseline was better.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir")
    ap.add_argument("--homes", nargs="+", default=["901", "913", "916"])
    args = ap.parse_args()

    for home in args.homes:
        path = glob.glob(os.path.join(args.csv_dir, f"DataTable{home}.csv"))[0]
        evaluate_home(home, path)

if __name__ == "__main__":
    main()