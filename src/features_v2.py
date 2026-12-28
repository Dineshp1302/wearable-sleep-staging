"""Feature engineering round 2: physiology-driven features added on top of round 1.

New feature groups (each motivated by what round 1 showed):
  1. HRV-style irregularity  - REM has irregular heart rate, Deep is very steady
  2. Longer context (20-30 min) - the 10-minute windows were the most useful in round 1
  3. Transitions              - is heart rate / movement rising or falling around this epoch?
  4. Robust within-night ranks - where this epoch sits relative to the person's own night
  5. Stillness bouts          - how long the current still period lasts in total
  6. Detected sleep onset     - time since the person actually fell asleep, estimated from
                                the data, instead of time since the recording started.
                                This would still work outside a sleep lab.
"""
import numpy as np
import pandas as pd

from .config import EPOCH_SEC
from .features import add_features

LONG_WINDOWS = [41, 61]       # 20.5 and 30.5 minutes
TREND_WINDOW = 10             # 5 minutes before vs. 5 minutes after
ONSET_QUIET_EPOCHS = 20       # 10 minutes of continuous quiet = asleep
CYCLE_MIN = 90                # typical sleep cycle length

# Time features based on when the RECORDING started (only reliable in a lab)
RECORDING_TIME_FEATURES = ["hours_since_start", "night_frac"]
# Time features based on DETECTED sleep onset (would transfer to real life)
ONSET_TIME_FEATURES = ["hours_since_onset", "cycle_sin", "cycle_cos"]


def _detect_onset(log_act):
    """Index of the first epoch that begins 10 minutes of continuous quiet."""
    quiet = (log_act <= log_act.quantile(0.6)).astype(int).to_numpy()
    n = ONSET_QUIET_EPOCHS
    if len(quiet) < n:
        return 0
    # sum of quiet[i : i+n] for every i
    forward = np.convolve(quiet, np.ones(n, dtype=int), mode="valid")
    hits = np.flatnonzero(forward == n)
    return int(hits[0]) if len(hits) else 0


def _per_subject(g):
    g = g.sort_values("epoch").copy()
    new = {}

    # 1. HRV-style irregularity: RMS of successive differences in heart rate
    sq_diff = g["hr_norm"].diff().fillna(0) ** 2
    for w in [5, 11, 21]:
        new[f"hr_rmssd_{w}"] = np.sqrt(sq_diff.rolling(w, center=True, min_periods=1).mean())

    # 2. Longer context
    for w in LONG_WINDOWS:
        for col in ["log_act", "hr_norm"]:
            r = g[col].rolling(w, center=True, min_periods=1)
            new[f"{col}_mean_{w}"] = r.mean()
            new[f"{col}_std_{w}"] = r.std().fillna(0)

    # 3. Transitions: average of the next 5 minutes minus average of the previous 5
    for col in ["log_act", "hr_norm"]:
        past = g[col].rolling(TREND_WINDOW, min_periods=1).mean()
        future = g[col][::-1].rolling(TREND_WINDOW, min_periods=1).mean()[::-1]
        new[f"{col}_trend"] = future - past

    # 4. Robust within-night position
    new["hr_rank"] = g["hr_mean"].rank(pct=True)
    new["act_rank"] = g["log_act"].rank(pct=True)
    new["hr_local_dev"] = g["hr_norm"] - g["hr_norm"].rolling(61, center=True, min_periods=1).median()

    # 5. Stillness bouts (periods between big movements, as defined in round 1)
    big = g["log_act"] >= g["log_act"].quantile(0.9)
    bout = big.cumsum()
    new["min_until_big_move"] = g.groupby(bout).cumcount(ascending=False) * EPOCH_SEC / 60
    new["still_bout_min"] = g.groupby(bout)["epoch"].transform("size") * EPOCH_SEC / 60

    # 6. Time since detected sleep onset, plus position in a ~90-minute sleep cycle
    onset = _detect_onset(g["log_act"])
    minutes = (np.arange(len(g)) - onset) * EPOCH_SEC / 60
    new["hours_since_onset"] = minutes / 60
    new["cycle_sin"] = np.sin(2 * np.pi * minutes / CYCLE_MIN)
    new["cycle_cos"] = np.cos(2 * np.pi * minutes / CYCLE_MIN)

    return pd.concat([g, pd.DataFrame(new, index=g.index)], axis=1)


def add_features_v2(df):
    df, feats_v1 = add_features(df)
    out = pd.concat([_per_subject(g) for _, g in df.groupby("subject", sort=False)],
                    ignore_index=True)
    feats_v2 = feats_v1 + [c for c in out.columns if c not in df.columns]
    return out, feats_v2
