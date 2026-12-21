#!/usr/bin/env python3
"""
Pooled evaluation of the dual-model experiment.

Fixes:
  1. Pools training data across homes so Model B has enough data.
  2. Evaluates separately on natural vs post-intervention test minutes.
  3. Causal router triggers on rises only (no false trigger on natural decay).

Reports, per home and pooled:
  - Baseline MAE/RMSE overall, on natural minutes, on post-intervention minutes
  - Dual (oracle) same breakdown
  - Dual (causal) same breakdown
  - Naive last-value baseline (on post-intervention minutes) for reference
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
PEAK_MIN_HEIGHT = 10.0
PEAK_MIN_DISTANCE_MIN = 60
POST_INTERVENTION_MIN = 60
BUFFER_MIN = 10

# Causal router (rise only)
SLOPE_WINDOW_MIN = 10
RISE_THRESH = 3.0

# Trust gate: keep it small since pooling should give Model B enough data
TRUST_MODEL_B_MIN = 200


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


def causal_regime_pollutant(pm, t, w=SLOPE_WINDOW_MIN, rise=RISE_THRESH):
    if t < w:
        return "natural"
    delta = pm.iloc[t] - pm.iloc[t - w]
    if delta >= rise:
        return "post"
    return "natural"


def load_home(home, csv_dir):
    matches = glob.glob(os.path.join(csv_dir, f"DataTable{home}.csv"))
    if not matches:
        return None
    df = pd.read_csv(matches[0], low_memory=False)
    times = parse_time(df[find_time_column(list(df.columns))])
    keep = times.notna().values
    df = df.loc[keep].reset_index(drop=True)
    times = times.loc[keep].reset_index(drop=True)

    pm_col = "AVP_IN1_PM25_adj" if "AVP_IN1_PM25_adj" in df.columns else "PMin_adj"
    pm = df[pm_col].ffill().bfill().fillna(0)
    return pm, times


def mae_rmse(y_true, y_pred):
    if len(y_true) == 0:
        return np.nan, np.nan
    return (mean_absolute_error(y_true, y_pred),
            float(np.sqrt(mean_squared_error(y_true, y_pred))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir")
    ap.add_argument("--homes", nargs="+", default=["901", "913", "916"])
    args = ap.parse_args()

    # ------------------------------------------------------------------
    # 1. Load all homes and split each temporally (no cross-home leakage)
    # ------------------------------------------------------------------
    homes = {}
    train_A_parts, train_B_parts, train_C_parts = [], [], []

    for home in args.homes:
        loaded = load_home(home, args.csv_dir)
        if loaded is None:
            print(f"[warn] no file for home {home}")
            continue
        pm, times = loaded
        split_idx = int(len(pm) * TRAIN_SPLIT)

        train_pm = pm.iloc[:split_idx]
        train_times = times.iloc[:split_idx]
        test_pm = pm.iloc[split_idx:]
        test_times = times.iloc[split_idx:]

        # Retrospective training labels — computed on TRAINING slice only
        train_events = detect_events_retro(train_pm, train_times)
        train_labels = label_regimes_retro(train_pm.index, train_times, train_events)

        train_A = train_pm[train_labels == 0].reset_index(drop=True)
        train_B = train_pm[train_labels == 1].reset_index(drop=True)
        train_C = train_pm.reset_index(drop=True)

        # Oracle labels on full series for reporting only
        full_events = detect_events_retro(pm, times)
        oracle_labels = label_regimes_retro(pm.index, times, full_events)
        oracle_test_labels = oracle_labels.iloc[split_idx:].reset_index(drop=True)

        homes[home] = {
            "pm": pm,
            "times": times,
            "split_idx": split_idx,
            "train_A": train_A,
            "train_B": train_B,
            "train_C": train_C,
            "test_pm": test_pm,
            "test_labels_oracle": oracle_test_labels,
        }
        train_A_parts.append(train_A)
        train_B_parts.append(train_B)
        train_C_parts.append(train_C)

        print(f"Home {home}: train C={len(train_C)}  A={len(train_A)}  B={len(train_B)}  "
              f"test={len(test_pm)}")

    if not homes:
        print("No homes loaded.")
        return

    # ------------------------------------------------------------------
    # 2. Pool the training data
    # ------------------------------------------------------------------
    pooled_A = pd.concat(train_A_parts, ignore_index=True)
    pooled_B = pd.concat(train_B_parts, ignore_index=True)
    pooled_C = pd.concat(train_C_parts, ignore_index=True)

    print(f"\nPooled training: C={len(pooled_C)}  A={len(pooled_A)}  B={len(pooled_B)}")
    trust_B = len(pooled_B) >= TRUST_MODEL_B_MIN
    print(f"TRUST_MODEL_B = {trust_B}")

    print("\nFitting models on pooled data...")
    model_C = ARIMA(pooled_C, order=(2, 0, 1)).fit()
    model_A = ARIMA(pooled_A, order=(2, 0, 1)).fit() if len(pooled_A) > 100 else None
    model_B = ARIMA(pooled_B, order=(2, 0, 1)).fit() if len(pooled_B) > 100 else None

    # ------------------------------------------------------------------
    # 3. Evaluate per home, breaking results down by regime
    # ------------------------------------------------------------------
    pooled_results = {
        "base_nat": ([], []), "base_post": ([], []),
        "oracle_nat": ([], []), "oracle_post": ([], []),
        "causal_nat": ([], []), "causal_post": ([], []),
        "naive_post": ([], []),
    }

    for home, h in homes.items():
        pm = h["pm"]
        split_idx = h["split_idx"]
        test_pm = h["test_pm"]
        oracle_test_labels = h["test_labels_oracle"]

        y_base, p_base = [], []
        y_oracle, p_oracle = [], []
        y_causal, p_causal = [], []
        y_naive, p_naive = [], []

        # Loop over test positions in steps of 15 min
        for i in range(0, len(test_pm) - HORIZON, 15):
            t_global = split_idx + i
            actual = pm.iloc[t_global + HORIZON]
            oracle_lab = oracle_test_labels.iloc[i]

            # Baseline
            pb = model_C.forecast(steps=HORIZON).iloc[-1]
            y_base.append(actual); p_base.append(pb)

            # Oracle router
            if oracle_lab != 0 and trust_B and model_B is not None:
                po = model_B.forecast(steps=HORIZON).iloc[-1]
            elif model_A is not None:
                po = model_A.forecast(steps=HORIZON).iloc[-1]
            else:
                po = pb
            y_oracle.append(actual); p_oracle.append(po)

            # Causal router (rise-only slope)
            regime = causal_regime_pollutant(pm, t_global)
            if regime == "post" and trust_B and model_B is not None:
                pc = model_B.forecast(steps=HORIZON).iloc[-1]
            elif model_A is not None:
                pc = model_A.forecast(steps=HORIZON).iloc[-1]
            else:
                pc = pb
            y_causal.append(actual); p_causal.append(pc)

            # Naive last-value baseline
            pn = pm.iloc[t_global]
            y_naive.append(actual); p_naive.append(pn)

        # Split results into natural vs post using ORACLE labels
        # (this is the ground truth for regime)
        def split_by_oracle(y, p):
            y = np.array(y); p = np.array(p)
            labs = oracle_test_labels.iloc[
                np.arange(0, len(test_pm) - HORIZON, 15)
            ].values[:len(y)]
            # oracle_lab == 1 => post-intervention; == 0 => natural; == -1 => buffer
            nat_mask = labs == 0
            post_mask = labs == 1
            return (y[nat_mask], p[nat_mask]), (y[post_mask], p[post_mask])

        base_nat, base_post = split_by_oracle(y_base, p_base)
        orac_nat, orac_post = split_by_oracle(y_oracle, p_oracle)
        caus_nat, caus_post = split_by_oracle(y_causal, p_causal)
        naive_nat, naive_post = split_by_oracle(y_naive, p_naive)

        print(f"\n=== Home {home} ===")
        print(f"  Test windows: natural={len(base_nat[0])}, post={len(base_post[0])}")

        for name, (yn, pn) in [("Baseline", base_nat), ("Oracle", orac_nat), ("Causal", caus_nat)]:
            mae_n, _ = mae_rmse(yn, pn)
            mae_p, rmse_p = mae_rmse(base_post[0] if name == "Baseline" else
                                      orac_post[0] if name == "Oracle" else caus_post[0],
                                      base_post[1] if name == "Baseline" else
                                      orac_post[1] if name == "Oracle" else caus_post[1])
            print(f"  {name:<10}  MAE_nat={mae_n:6.2f}   MAE_post={mae_p:6.2f}   RMSE_post={rmse_p:6.2f}")

        mae_nv, rmse_nv = mae_rmse(naive_post[0], naive_post[1])
        print(f"  {'Naive last':<10}  MAE_post={mae_nv:6.2f}   RMSE_post={rmse_nv:6.2f}")

        # Append to pooled breakdown
        for key, (yy, pp) in [
            ("base_nat", base_nat), ("base_post", base_post),
            ("oracle_nat", orac_nat), ("oracle_post", orac_post),
            ("causal_nat", caus_nat), ("causal_post", caus_post),
            ("naive_post", naive_post),
        ]:
            pooled_results[key][0].extend(yy.tolist())
            pooled_results[key][1].extend(pp.tolist())

    # ------------------------------------------------------------------
    # 4. Pooled results across homes
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("POOLED RESULTS (all homes combined)")
    print("=" * 70)
    for label, key_nat, key_post in [
        ("Baseline", "base_nat", "base_post"),
        ("Dual Oracle", "oracle_nat", "oracle_post"),
        ("Dual Causal", "causal_nat", "causal_post"),
    ]:
        yn, pn = pooled_results[key_nat]
        yp, pp = pooled_results[key_post]
        mae_n, _ = mae_rmse(yn, pn)
        mae_p, rmse_p = mae_rmse(yp, pp)
        print(f"  {label:<12}  MAE_nat={mae_n:6.2f}   MAE_post={mae_p:6.2f}   "
              f"RMSE_post={rmse_p:6.2f}   (n_post={len(yp)})")

    ynv, pnv = pooled_results["naive_post"]
    mae_nv, rmse_nv = mae_rmse(ynv, pnv)
    print(f"  {'Naive last':<12}  MAE_post={mae_nv:6.2f}   RMSE_post={rmse_nv:6.2f}")


if __name__ == "__main__":
    main()