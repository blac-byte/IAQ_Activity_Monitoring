#!/usr/bin/env python3
"""
Dual model with CAUSAL pollutant-only routing.

- Training labels: retrospective find_peaks on the 70% training slice.
- Routing at minute t (test set): uses only pm[:t] via trailing slope.
- Reports baseline, oracle-router, and causal-router MAE/RMSE.
"""

import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

TIME_FORMAT = "%m/%d/%y %H:%M"
HORIZON = 30
TRAIN_SPLIT = 0.70

# Event/label settings (training labels only)
PEAK_MIN_HEIGHT = 10.0
PEAK_MIN_DISTANCE_MIN = 60
POST_INTERVENTION_MIN = 60
BUFFER_MIN = 10

# Causal router settings
SLOPE_WINDOW_MIN = 10
RISE_THRESH = 3.0     # ug/m3 over SLOPE_WINDOW_MIN -> source-active
FALL_THRESH = -3.0    # ug/m3 over SLOPE_WINDOW_MIN -> sink-active

TRUST_MODEL_B_MIN = 500   # min training minutes for Model B to be trusted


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


def detect_events_retro(pm_series, times):
    """Retrospective peak detection for TRAINING labels only."""
    smoothed = pm_series.rolling(window=3, center=True, min_periods=1).mean()
    peaks, _ = find_peaks(
        smoothed,
        height=PEAK_MIN_HEIGHT,
        distance=PEAK_MIN_DISTANCE_MIN,
    )
    events = []
    for idx in peaks:
        onset_time = times.iloc[idx]
        end_time = onset_time + pd.Timedelta(minutes=POST_INTERVENTION_MIN)
        if end_time > times.iloc[-1]:
            end_time = times.iloc[-1]
        events.append({"onset": onset_time, "end": end_time})
    return pd.DataFrame(events)


def label_regimes_retro(index, times, events):
    """0 natural, 1 post-intervention, -1 buffer. Retrospective (uses events)."""
    labels = pd.Series(0, index=index, dtype=int)
    for _, ev in events.iterrows():
        onset, end = ev["onset"], ev["end"]
        labels[(times >= onset - pd.Timedelta(minutes=BUFFER_MIN)) & (times < onset)] = -1
        labels[(times >= onset) & (times <= end)] = 1
        labels[(times > end) & (times <= end + pd.Timedelta(minutes=BUFFER_MIN))] = -1
    return labels


def causal_regime_pollutant(pm, t, w=SLOPE_WINDOW_MIN,
                            rise=RISE_THRESH, fall=FALL_THRESH):
    """
    Causal regime using ONLY pm[:t] (inclusive). Returns 'natural' or 'post'.
    """
    if t < w:
        return "natural"
    delta = pm.iloc[t] - pm.iloc[t - w]
    if delta >= rise or delta <= fall:
        return "post"
    return "natural"


def evaluate_home(home, path):
    print(f"\n=== Home {home} ===")
    df = pd.read_csv(path, low_memory=False)
    times = parse_time(df[find_time_column(list(df.columns))])
    keep = times.notna().values
    df = df.loc[keep].reset_index(drop=True)
    times = times.loc[keep].reset_index(drop=True)

    pm_col = "AVP_IN1_PM25_adj" if "AVP_IN1_PM25_adj" in df.columns else "PMin_adj"
    pm = df[pm_col].ffill().bfill().fillna(0)

    split_idx = int(len(pm) * TRAIN_SPLIT)

    # --- TRAINING labels: retrospective, computed ONLY on the 70% slice ---
    train_pm = pm.iloc[:split_idx]
    train_times = times.iloc[:split_idx]
    train_events = detect_events_retro(train_pm, train_times)
    train_labels = label_regimes_retro(train_pm.index, train_times, train_events)

    train_A = train_pm[train_labels == 0].reset_index(drop=True)
    train_B = train_pm[train_labels == 1].reset_index(drop=True)
    train_C = train_pm.reset_index(drop=True)

    print(f"  train mins: C={len(train_C)}, A={len(train_A)}, B={len(train_B)}")

    # --- ORACLE labels for test set: full-series peak detection (reporting only) ---
    # Used ONLY to report an upper bound; NOT used by the causal router.
    full_events = detect_events_retro(pm, times)
    oracle_labels = label_regimes_retro(df.index, times, full_events)

    model_C = ARIMA(train_C, order=(2, 0, 1)).fit()
    model_A = ARIMA(train_A, order=(2, 0, 1)).fit() if len(train_A) > 100 else None
    model_B = ARIMA(train_B, order=(2, 0, 1)).fit() if len(train_B) > 100 else None
    trust_B = len(train_B) >= TRUST_MODEL_B_MIN

    actuals, p_base, p_oracle, p_causal = [], [], [], []

    for i in range(0, len(pm) - split_idx - HORIZON, 15):
        t = split_idx + i
        actual = pm.iloc[t + HORIZON]
        actuals.append(actual)

        # Baseline
        p_base.append(model_C.forecast(steps=HORIZON).iloc[-1])

        # Oracle router (upper bound)
        lab = oracle_labels.iloc[t]
        if lab != 0 and trust_B and model_B is not None:
            p_oracle.append(model_B.forecast(steps=HORIZON).iloc[-1])
        else:
            p_oracle.append(model_A.forecast(steps=HORIZON).iloc[-1] if model_A is not None
                            else model_C.forecast(steps=HORIZON).iloc[-1])

        # Causal router (pollutant-only, uses pm[:t] only)
        regime = causal_regime_pollutant(pm, t)
        if regime == "post" and trust_B and model_B is not None:
            p_causal.append(model_B.forecast(steps=HORIZON).iloc[-1])
        else:
            p_causal.append(model_A.forecast(steps=HORIZON).iloc[-1] if model_A is not None
                            else model_C.forecast(steps=HORIZON).iloc[-1])

    def mae_rmse(preds):
        return (mean_absolute_error(actuals, preds),
                float(np.sqrt(mean_squared_error(actuals, preds))))

    b_mae, b_rmse = mae_rmse(p_base)
    o_mae, o_rmse = mae_rmse(p_oracle)
    c_mae, c_rmse = mae_rmse(p_causal)

    print(f"  Baseline        MAE {b_mae:6.2f}   RMSE {b_rmse:6.2f}")
    print(f"  Dual (oracle)   MAE {o_mae:6.2f}   RMSE {o_rmse:6.2f}")
    print(f"  Dual (causal)   MAE {c_mae:6.2f}   RMSE {c_rmse:6.2f}")
    print(f"  Oracle-causal gap: MAE {o_mae - c_mae:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir")
    ap.add_argument("--homes", nargs="+", default=["901", "913", "916"])
    args = ap.parse_args()
    for home in args.homes:
        matches = glob.glob(os.path.join(args.csv_dir, f"DataTable{home}.csv"))
        if not matches:
            print(f"[warn] no file for home {home}")
            continue
        evaluate_home(home, matches[0])


if __name__ == "__main__":
    main()