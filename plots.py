#!/usr/bin/env python3
"""
Step 4 (Peak Detection) - Final Final Validation.
Finds events by looking for local maxima in PM2.5.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.signal import find_peaks

TIME_FORMAT = "%m/%d/%y %H:%M"

# --- EVENT SETTINGS ---
# A peak must be at least this high to count as an event
PEAK_MIN_HEIGHT = 10.0 
# A peak must be separated from other peaks by at least this many minutes
PEAK_MIN_DISTANCE_MIN = 60 
# How long the "post-intervention" recovery window lasts
POST_INTERVENTION_MIN = 60  
BUFFER_MIN = 10

HISTORY_MIN = 30
HORIZON_MIN = 30
INDEP_STRIDE = HISTORY_MIN + HORIZON_MIN

GO_MIN_POST = 15  # We lowered this slightly because 1 hour windows are big
GO_MIN_NAT = 50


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
    """
    Finds events using scipy peak finding.
    """
    # 1. Smooth slightly just to avoid single-minute sensor glitches
    smoothed = pm_series.rolling(window=3, center=True, min_periods=1).mean()
    
    # 2. Find peaks
    # distance is in number of samples (minutes)
    peaks, properties = find_peaks(
        smoothed, 
        height=PEAK_MIN_HEIGHT, 
        distance=PEAK_MIN_DISTANCE_MIN
    )
    
    events = []
    for idx in peaks:
        onset_time = times.iloc[idx]
        end_time = onset_time + pd.Timedelta(minutes=POST_INTERVENTION_MIN)
        
        if end_time > times.iloc[-1]:
            end_time = times.iloc[-1]
            
        events.append({
            "onset": onset_time,
            "end": end_time,
            "types": "pm_peak",
            "duration_min": (end_time - onset_time).total_seconds() / 60.0
        })
        
    return pd.DataFrame(events)


def label_regimes(index, times, events):
    labels = pd.Series(0, index=index, dtype=int)
    for _, ev in events.iterrows():
        onset, end = ev["onset"], ev["end"]
        labels[(times >= onset - pd.Timedelta(minutes=BUFFER_MIN)) & (times < onset)] = -1
        labels[(times >= onset) & (times <= end)] = 1
        labels[(times > end) & (times <= end + pd.Timedelta(minutes=BUFFER_MIN))] = -1
    return labels


def count_windows(labels, regime_value, stride):
    need = HISTORY_MIN + HORIZON_MIN
    arr = labels.values
    n_windows = total_min = 0
    start = None
    for i, v in enumerate(arr):
        if v == regime_value:
            if start is None:
                start = i
        else:
            if start is not None:
                length = i - start
                total_min += length
                if length >= need:
                    n_windows += 1 + (length - need) // stride
                start = None
    if start is not None:
        length = len(arr) - start
        total_min += length
        if length >= need:
            n_windows += 1 + (length - need) // stride
    return n_windows, total_min


def plot_home(df, times, labels, events, home, pm_col, out_path):
    fig, ax = plt.subplots(1, 1, figsize=(14, 5))

    lab = labels.values.astype(int)
    runs = []
    start = 0
    for i in range(1, len(lab)):
        if lab[i] != lab[start]:
            runs.append((start, i - 1, lab[start]))
            start = i
    runs.append((start, len(lab) - 1, lab[start]))

    ax.plot(times, df[pm_col], lw=0.8, color="black", label=pm_col)
    
    for a, b, v in runs:
        if v == 1:
            ax.axvspan(times.iloc[a], times.iloc[b], color="tab:orange", alpha=0.25, lw=0)
        elif v == -1:
            ax.axvspan(times.iloc[a], times.iloc[b], color="gray", alpha=0.10, lw=0)
            
    for _, ev in events.iterrows():
        ax.axvline(ev["onset"], color="tab:red", lw=1.5, alpha=0.8)
        
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.legend(loc="upper right", fontsize=8)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    fig.suptitle(f"Home {home} — Peak-Based PM2.5 Events ({len(events)} events)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_dir")
    ap.add_argument("--out", default="step4_peaks")
    ap.add_argument("--plotdir", default="step4_plots_peaks")
    ap.add_argument("--homes", nargs="+", default=["901", "913", "916", "903"])
    args = ap.parse_args()

    plot_dir = os.path.abspath(args.plotdir)
    os.makedirs(plot_dir, exist_ok=True)
    print(f"Plots will be saved in: {plot_dir}\n")

    files = {}
    for h in args.homes:
        m = glob.glob(os.path.join(args.csv_dir, f"DataTable{h}.csv"))
        if m:
            files[h] = m[0]
    if not files:
        sys.exit(1)

    window_rows = []
    
    for home, path in files.items():
        print(f"=== Home {home} ===")
        df = pd.read_csv(path, low_memory=False)
        times = parse_time(df[find_time_column(list(df.columns))])
        keep = times.notna().values
        df = df.loc[keep].reset_index(drop=True)
        times = times.loc[keep].reset_index(drop=True)

        pm_col = "AVP_IN1_PM25_adj"
        if pm_col not in df.columns:
            pm_col = "PMin_adj"
            
        pm_clean = df[pm_col].ffill().bfill().fillna(0)

        events = detect_pm_events(pm_clean, times)
        labels = label_regimes(df.index, times, events)

        nat_indep, nat_min = count_windows(labels, 0, INDEP_STRIDE)
        post_indep, post_min = count_windows(labels, 1, INDEP_STRIDE)

        verdict = "GO" if (post_indep >= GO_MIN_POST and nat_indep >= GO_MIN_NAT) else "DROP"

        print(f"  events detected: {len(events)}")
        print(f"  natural: {nat_min} min -> {nat_indep} indep windows")
        print(f"  post   : {post_min} min -> {post_indep} indep windows")
        print(f"  verdict: {verdict}")

        window_rows.append({
            "home": home, "n_events": len(events),
            "nat_min": nat_min, "post_min": post_min,
            "n_nat_windows": nat_indep, "n_post_windows": post_indep,
            "verdict": verdict,
        })

        plot_home(df, times, labels, events, home, pm_col, 
                  os.path.join(plot_dir, f"{home}_peaks.png"))

    pd.DataFrame(window_rows).to_csv(f"{args.out}_windows.csv", index=False)
    print(f"\nSaved: {args.out}_windows.csv\nPlots: {plot_dir}")


if __name__ == "__main__":
    main()