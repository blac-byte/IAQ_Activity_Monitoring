#!/usr/bin/env python3
"""
Final hybrid causal predictor.

Architecture:
  - Regime segmentation:
      * Training labels: retrospective find_peaks on the training slice only.
      * Routing labels at minute t: CAUSAL trailing slope (rises only).
  - Model A (natural regime): ARIMA(2,0,1) trained on natural minutes only.
  - Model B (post-intervention regime): NAIVE PERSISTENCE (y_hat = y_t).
  - Fallback if A fails to fit: train-on-all ARIMA baseline C.

Reports, per home and pooled:
  - Natural MAE
  - Post-intervention MAE and RMSE
  - Naive persistence on post (sanity check)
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

# Retrospective training labels
POST_INTERVENTION_MIN = 60
BUFFER_MIN = 10
PEAK_MIN_DISTANCE_MIN = 60

# Scales per target
TARGET_CONFIG = {
    "pm": {
        "col_candidates": ["AVP_IN1_PM25_adj", "PMin_adj"],
        "peak_min_height": 10.0,       # ug/m3
        "rise_thresh": 3.0,            # ug/m3 over SLOPE_WINDOW_MIN
        "slope_window_min": 10,
    },
    "co2": {
        "col_candidates": ["AVP_IN1_CO2", "CO2_IN1"],
        "peak_min_height": 70.0,       # ppm over local baseline
        "rise_thresh": 15.0,           # ppm over SLOPE_WINDOW_MIN
        "slope_window_min": 10,
    },
}


# ---------------------------------------------------------------------------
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


def first_present(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def load_home(home, csv_dir, cfg):
    matches = glob.glob(os.path.join(csv_dir, f"DataTable{home}.csv"))
    if not matches:
        return None
    df = pd.read_csv(matches[0], low_memory=False)
    times = parse_time(df[find_time_column(list(df.columns))])
    keep = times.notna().values
    df = df.loc[keep].reset_index(drop=True)
    times = times.loc[keep].reset_index(drop=True)

    col = first_present(list(df.columns), cfg["col_candidates"])
    if col is None:
        print(f"[warn] home {home} missing target column: {cfg['col_candidates']}")
        return None
    series = df[col].ffill().bfill().fillna(0)
    return series, times


def detect_events_retro(series, times, cfg):
    """Peak detection using excess over a rolling median baseline."""
    smoothed = series.rolling(window=3, center=True, min_periods=1).mean()
    baseline = series.rolling(window=120, min_periods=30, center=True).median()
    excess = (smoothed - baseline).fillna(0)
    peaks, _ = find_peaks(excess, height=cfg["peak_min_height"],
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


def causal_is_post(series, t, cfg):
    w = cfg["slope_window_min"]
    if t < w:
        return False
    delta = series.iloc[t] - series.iloc[t - w]
    return delta >= cfg["rise_thresh"]


def mae_rmse(y_true, y_pred):
    if len(y_true) == 0:
        return np.nan, np.nan
    return (mean_absolute_error(y_true, y_pred),
            float(np.sqrt(mean_squared_error(y_true, y_pred))))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir")
    ap.add_argument("--homes", nargs="+", default=["901", "913", "916"])
    ap.add_argument("--target", choices=["pm", "co2"], default="pm")
    args = ap.parse_args()

    cfg = TARGET_CONFIG[args.target]
    print(f"Target: {args.target.upper()}")

    homes = {}
    train_A_parts, train_C_parts = [], []

    for home in args.homes:
        loaded = load_home(home, args.csv_dir, cfg)
        if loaded is None:
            continue
        series, times = loaded
        split_idx = int(len(series) * TRAIN_SPLIT)
        train_series = series.iloc[:split_idx]
        train_times = times.iloc[:split_idx]
        test_series = series.iloc[split_idx:]
        test_times = times.iloc[split_idx:]

        train_events = detect_events_retro(train_series, train_times, cfg)
        train_labels = label_regimes_retro(train_series.index, train_times, train_events)

        train_A = train_series[train_labels == 0].reset_index(drop=True)
        train_C = train_series.reset_index(drop=True)

        # Oracle labels on full series (reporting only)
        full_events = detect_events_retro(series, times, cfg)
        oracle_labels = label_regimes_retro(series.index, times, full_events)
        oracle_test_labels = oracle_labels.iloc[split_idx:].reset_index(drop=True)

        homes[home] = {
            "series": series,
            "split_idx": split_idx,
            "test_series": test_series,
            "test_labels_oracle": oracle_test_labels,
        }
        train_A_parts.append(train_A)
        train_C_parts.append(train_C)

        print(f"Home {home}: train C={len(train_C)}  A={len(train_A)}  "
              f"test={len(test_series)}")

    if not homes:
        print("No homes loaded.")
        return

    pooled_A = pd.concat(train_A_parts, ignore_index=True)
    pooled_C = pd.concat(train_C_parts, ignore_index=True)
    print(f"\nPooled training: C={len(pooled_C)}  A={len(pooled_A)}")

    print("\nFitting Model A (natural-only ARIMA)...")
    model_A = ARIMA(pooled_A, order=(2, 0, 1)).fit()
    print("Fitting Baseline C (all-data ARIMA)...")
    model_C = ARIMA(pooled_C, order=(2, 0, 1)).fit()

    # Pooled accumulators
    pooled = {
        "base_nat": ([], []), "base_post": ([], []),
        "hybrid_nat": ([], []), "hybrid_post": ([], []),
        "naive_post": ([], []),
    }

    for home, h in homes.items():
        series = h["series"]
        split_idx = h["split_idx"]
        test_series = h["test_series"]
        oracle_test_labels = h["test_labels_oracle"]

        y_base, p_base = [], []
        y_hyb, p_hyb = [], []
        y_naive, p_naive = [], []

        for i in range(0, len(test_series) - HORIZON, 15):
            t_global = split_idx + i
            actual = series.iloc[t_global + HORIZON]

            # Baseline
            pb = model_C.forecast(steps=HORIZON).iloc[-1]
            y_base.append(actual); p_base.append(pb)

            # Hybrid causal
            if causal_is_post(series, t_global, cfg):
                # Post-intervention: naive persistence
                ph = series.iloc[t_global]
            else:
                # Natural: Model A ARIMA
                ph = model_A.forecast(steps=HORIZON).iloc[-1]
            y_hyb.append(actual); p_hyb.append(ph)

            # Naive last (always)
            pn = series.iloc[t_global]
            y_naive.append(actual); p_naive.append(pn)

        def split_by_oracle(y, p):
            y = np.array(y); p = np.array(p)
            labs = oracle_test_labels.iloc[
                np.arange(0, len(test_series) - HORIZON, 15)
            ].values[:len(y)]
            nat_mask = labs == 0
            post_mask = labs == 1
            return (y[nat_mask], p[nat_mask]), (y[post_mask], p[post_mask])

        base_nat, base_post = split_by_oracle(y_base, p_base)
        hyb_nat, hyb_post = split_by_oracle(y_hyb, p_hyb)
        naive_nat, naive_post = split_by_oracle(y_naive, p_naive)

        print(f"\n=== Home {home} ===")
        print(f"  Test windows: natural={len(base_nat[0])}, post={len(base_post[0])}")

        for name, (yn, pn), (yp, pp) in [
            ("Baseline", base_nat, base_post),
            ("Hybrid", hyb_nat, hyb_post),
        ]:
            mae_n, _ = mae_rmse(yn, pn)
            mae_p, rmse_p = mae_rmse(yp, pp)
            print(f"  {name:<10}  MAE_nat={mae_n:7.1f}   MAE_post={mae_p:7.1f}   "
                  f"RMSE_post={rmse_p:7.1f}")

        mae_nv, rmse_nv = mae_rmse(naive_post[0], naive_post[1])
        print(f"  {'Naive last':<10}  MAE_post={mae_nv:7.1f}   RMSE_post={rmse_nv:7.1f}")

        for key, (yy, pp) in [
            ("base_nat", base_nat), ("base_post", base_post),
            ("hybrid_nat", hyb_nat), ("hybrid_post", hyb_post),
            ("naive_post", naive_post),
        ]:
            pooled[key][0].extend(yy.tolist())
            pooled[key][1].extend(pp.tolist())

    print("\n" + "=" * 72)
    print(f"POOLED RESULTS — {args.target.upper()}")
    print("=" * 72)
    for label, kn, kp in [
        ("Baseline", "base_nat", "base_post"),
        ("Hybrid Causal", "hybrid_nat", "hybrid_post"),
    ]:
        yn, pn = pooled[kn]
        yp, pp = pooled[kp]
        mae_n, _ = mae_rmse(yn, pn)
        mae_p, rmse_p = mae_rmse(yp, pp)
        print(f"  {label:<14}  MAE_nat={mae_n:7.1f}   MAE_post={mae_p:7.1f}   "
              f"RMSE_post={rmse_p:7.1f}   (n_post={len(yp)})")

    ynv, pnv = pooled["naive_post"]
    mae_nv, rmse_nv = mae_rmse(ynv, pnv)
    print(f"  {'Naive last':<14}  MAE_post={mae_nv:7.1f}   RMSE_post={rmse_nv:7.1f}")


if __name__ == "__main__":
    main()