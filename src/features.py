"""Day 2: hand-crafted features for the classical models (and inputs for the neural net).

Rolling windows are centered, i.e. they use a few minutes before AND after each epoch.
That is fine for scoring a night after it ends (how sleep apps produce the morning report),
but say so in your README.
"""
import numpy as np
import pandas as pd

from .config import EPOCH_SEC

WINDOWS = [5, 11, 21]   # in epochs: 2.5, 5.5 and 10.5 minutes


def _per_subject(g):
    g = g.sort_values("epoch").copy()

    # Normalize heart rate to the person's own night: baselines differ a lot between people
    med, sd = g["hr_mean"].median(), g["hr_mean"].std()
    sd = sd if sd and sd > 0 else 1.0
    g["hr_norm"] = (g["hr_mean"] - med) / sd
    g["hr_std_norm"] = g["hr_std"] / sd
    g["hr_diff"] = g["hr_norm"].diff().fillna(0)

    # Movement on a log scale (raw values are very skewed)
    g["log_act"] = np.log1p(g["act_std"] * 1000)
    g["log_enmo"] = np.log1p(g["enmo"] * 1000)
    g["log_diff"] = np.log1p(g["act_diff"] * 1000)

    for w in WINDOWS:
        for col in ["log_act", "log_enmo", "hr_norm"]:
            r = g[col].rolling(w, center=True, min_periods=1)
            g[f"{col}_mean_{w}"] = r.mean()
            g[f"{col}_std_{w}"] = r.std().fillna(0)
        g[f"log_act_max_{w}"] = g["log_act"].rolling(w, center=True, min_periods=1).max()

    # Time of night: deep sleep clusters early, REM late
    hours = (g["epoch"] - g["epoch"].min()) * EPOCH_SEC / 3600
    g["hours_since_start"] = hours
    g["night_frac"] = hours / max(hours.max(), 1e-6)

    # Minutes since the last big movement (top 10% of this person's movement)
    big = g["log_act"] >= g["log_act"].quantile(0.9)
    g["min_since_big_move"] = g.groupby(big.cumsum()).cumcount() * EPOCH_SEC / 60
    return g


def add_features(df):
    out = pd.concat([_per_subject(g) for _, g in df.groupby("subject", sort=False)],
                    ignore_index=True)
    feature_cols = (
        ["log_act", "log_enmo", "log_diff", "mag_mean", "hr_norm", "hr_std_norm", "hr_diff"]
        + [c for c in out.columns if any(c.endswith(f"_{w}") for w in WINDOWS)]
        + ["hours_since_start", "night_frac", "min_since_big_move"]
    )
    return out, feature_cols
