#!/usr/bin/env python3
"""
Dual model with CAUSAL actuator-assisted routing.

Routing at minute t uses only:
  - current actuator state at minute t (door/window/fan/burner), OR
  - trailing pollutant slope over a short window.

Training labels remain retrospective (find_peaks on 70% train slice).
Reports baseline / oracle / causal MAE/RMSE and the oracle-causal gap.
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

PEAK_MIN_HEIGHT = 10.0
PEAK_MIN_DISTANCE_MIN = 60
POST_INTERVENTION_MIN = 60
BUFFER_MIN = 10

SLOPE_WINDOW_MIN = 10
RISE_THRESH = 3.0
FALL_THRESH = -3.0

STA_OPEN_THRESH = 50
FAN_ON_THRESH = 0.1
IBU_DELTA_C = 10.0

TRUST_MODEL_B_MIN = 500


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
    smoothed = pm_series.rolling(window=3, center=True, min_periods=1).mean()
    peaks, _ = find_peaks(smoothed, height=PEAK_MIN_HEIGHT,
                          distance=PEAK_MIN_DISTANCE_MIN)
    events = []
    for idx in peaks:
        onset_time = times.iloc[idx]
        end_time = onset_time + pd.Timedelta(minutes=POST_INTERVENTION_MIN)
        if end_time > times.iloc[-1]:
            end_time = times.iloc[-1]
        events.append({"onset": onset_time, "end": end_time})
    return pd.DataFrame(events)


def label_regimes_retro(index, times, events):
    labels = pd.Series(0, index=index, dtype=int)
    for _, ev in events.iterrows():
        onset, end = ev["onset"], ev["end"]
        labels[(times >= onset - pd.Timedelta(minutes=BUFFER_MIN)) & (times < onset)] = -1
        labels[(times >= onset) & (times <= end)] = 1
        labels[(times > end) & (times <= end + pd.Timedelta(minutes=BUFFER_MIN))] = -1
    return labels


def causal_regime_pollutant(pm, t, w=SLOPE_WINDOW_MIN,
                            rise=RISE_THRESH, fall=FALL_THRESH):
    if t < w:
        return "natural"
    delta = pm.iloc[t] - pm.iloc[t - w]
    if delta >= rise or delta <= fall:
        return "post"
    return "natural"


def resolve_actuators(df):
    cols = list(df.columns)
    sta = [c for c in cols if c.startswith("STA_")]
    # exclude continuous bathroom fan ANM_BA1; keep kitchen/other intermittent fans
    fan = [c for c in cols if c.startswith("ANM_") or c.startswith("MTR_")]
    fan = [c for c in fan if c not in ("ANM_BA1", "MTR_BA1")]
    ibu = [c for c in cols if c.startswith("IBU_")]
    amb = "IN1_T" if "IN1_T" in cols else ("AVP_IN1_T" if "AVP_IN1_T" in cols else None)
    return sta, fan, ibu, amb


def actuator_active(df, t, sta, fan, ibu, amb):
    """Causal: uses only the row at minute t."""
    row = df.iloc[t]
    for c in sta:
        v = row.get(c, np.nan)
        if pd.notna(v) and v >= STA_OPEN_THRESH:
            return True
    for c in fan:
        v = row.get(c, np.nan)
        if pd.notna(v) and v > FAN_ON_THRESH:
            return True
    if amb is not None:
        amb_v = row.get(amb, np.nan)
        if pd.notna(amb_v):
            for c in ibu:
                v = row.get(c, np.nan)
                if pd.notna(v) and v > amb_v + IBU_DELTA_C:
                    return True
    return False


def evaluate_home(home, path):
    print(f"\n=== Home {home} ===")
    df = pd.read_csv(path, low_memory=False)
    times = parse_time(df[find_time_column(list(df.columns))])
    keep = times.notna().values
    df = df.loc[keep].reset_index(drop=True)
    times = times.loc[keep].reset_index(drop=True)

    pm_col = "AVP_IN1_PM25_adj" if "AVP_IN1_PM25_adj" in df.columns else "PMin_adj"
    pm = df[pm_col].ffill().bfill().fillna(0)

    sta, fan, ibu, amb = resolve_actuators(df)

    split_idx = int(len(pm) * TRAIN_SPLIT)

    # Training labels retrospective, on training slice only
    train_pm = pm.iloc[:split_idx]
    train_times = times.iloc[:split_idx]
    train_events = detect_events_retro(train_pm, train_times)
    train_labels = label_regimes_retro(train_pm.index, train_times, train_events)

    train_A = train_pm[train_labels == 0].reset_index(drop=True)
    train_B = train_pm[train_labels == 1].reset_index(drop=True)
    train_C = train_pm.reset_index(drop=True)

    print(f"  train mins: C={len(train_C)}, A={len(train_A)}, B={len(train_B)}")

    # Oracle labels on full series — reporting only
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

        p_base.append(model_C.forecast(steps=HORIZON).iloc[-1])

        # Oracle
        lab = oracle_labels.iloc[t]
        if lab != 0 and trust_B and model_B is not None:
            p_oracle.append(model_B.forecast(steps=HORIZON).iloc[-1])
        else:
            p_oracle.append(model_A.forecast(steps=HORIZON).iloc[-1] if model_A is not None
                            else model_C.forecast(steps=HORIZON).iloc[-1])

        # Causal: actuator OR pollutant-slope
        act = actuator_active(df, t, sta, fan, ibu, amb)
        pol = causal_regime_pollutant(pm, t)
        regime = "post" if (act or pol == "post") else "natural"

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