"""Day 1: plot one night - heart rate, movement and true sleep stages on a shared timeline.

Run:  python -m src.explore            (picks the longest night)
      python -m src.explore 46343      (a specific subject)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import CLASS_NAMES, EPOCH_SEC, FIG_DIR, PROCESSED_DIR
from .evaluate import hypnogram_levels


def plot_night(df, sid):
    g = df[df["subject"] == sid].sort_values("epoch")
    hours = (g["epoch"] - g["epoch"].min()) * EPOCH_SEC / 3600
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(hours, g["hr_mean"], lw=0.8, color="tab:red")
    axes[0].set_ylabel("Heart rate (bpm)")
    axes[1].plot(hours, g["act_std"], lw=0.8, color="tab:blue")
    axes[1].set_ylabel("Movement (g, std)")
    levels, ticks = hypnogram_levels(g["label"].to_numpy())
    axes[2].step(hours, levels, where="post", color="black", lw=0.9)
    axes[2].set_yticks(list(ticks.keys()), list(ticks.values()))
    axes[2].set_ylabel("Sleep stage (PSG)")
    axes[2].set_xlabel("Hours since start of recording")
    fig.suptitle(f"Subject {sid}: one night of wrist data vs. sleep lab stages")
    fig.tight_layout()
    out = FIG_DIR / f"night_{sid}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


def main():
    df = pd.read_parquet(PROCESSED_DIR / "epochs.parquet")
    sid = sys.argv[1] if len(sys.argv) > 1 else df["subject"].value_counts().idxmax()
    plot_night(df, str(sid))
    print("\nStage distribution (% of epochs):")
    pct = df["label"].value_counts(normalize=True).sort_index() * 100
    for k, v in pct.items():
        print(f"  {CLASS_NAMES[k]:>5}: {v:5.1f}%")


if __name__ == "__main__":
    main()
