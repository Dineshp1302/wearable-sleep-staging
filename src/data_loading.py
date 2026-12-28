"""Day 1: turn raw Apple Watch + PSG files into one table with a row per 30-second epoch.

Run:  python -m src.data_loading
Output: data/processed/epochs.parquet
"""
import numpy as np
import pandas as pd

from .config import EPOCH_SEC, LABEL_MAP, PROCESSED_DIR, RAW_DIR
from .utils import read_numeric_txt


def list_subjects():
    files = sorted((RAW_DIR / "labels").glob("*_labeled_sleep.txt"))
    if not files:
        raise FileNotFoundError(
            f"No label files in {RAW_DIR / 'labels'}. Run scripts/download_data.sh first."
        )
    return [f.name.split("_")[0] for f in files]


def load_subject(sid):
    labels = read_numeric_txt(RAW_DIR / "labels" / f"{sid}_labeled_sleep.txt", ["t", "stage"])
    motion = read_numeric_txt(RAW_DIR / "motion" / f"{sid}_acceleration.txt", ["t", "x", "y", "z"])
    hr = read_numeric_txt(RAW_DIR / "heart_rate" / f"{sid}_heartrate.txt", ["t", "hr"])

    # Labels: keep scored stages only, index by epoch number
    labels = labels[labels["stage"].isin(LABEL_MAP.keys())].copy()
    labels["epoch"] = (labels["t"] // EPOCH_SEC).astype(int)
    labels["stage_raw"] = labels["stage"].astype(int)
    labels["label"] = labels["stage_raw"].map(LABEL_MAP)
    labels = labels.drop_duplicates("epoch")[["epoch", "stage_raw", "label"]]

    # Motion: summarize high-frequency acceleration per epoch
    motion = motion[motion["t"] >= 0].copy()
    motion["epoch"] = (motion["t"] // EPOCH_SEC).astype(int)
    mag = np.sqrt(motion["x"] ** 2 + motion["y"] ** 2 + motion["z"] ** 2)
    motion["mag"] = mag
    motion["enmo"] = np.clip(mag - 1.0, 0, None)          # movement beyond gravity
    motion["dmag"] = mag.diff().abs()
    mot = motion.groupby("epoch").agg(
        mag_mean=("mag", "mean"),
        act_std=("mag", "std"),
        enmo=("enmo", "mean"),
        act_diff=("dmag", "mean"),
        n_motion=("mag", "size"),
    ).reset_index()

    # Heart rate: irregularly sampled, so average within each epoch
    hr = hr[hr["t"] >= 0].copy()
    hr["epoch"] = (hr["t"] // EPOCH_SEC).astype(int)
    hr_ep = hr.groupby("epoch").agg(hr_mean=("hr", "mean"), hr_std=("hr", "std")).reset_index()

    df = labels.merge(mot, on="epoch", how="inner").merge(hr_ep, on="epoch", how="left")
    df = df.sort_values("epoch").set_index("epoch")

    # Drop epochs with too little motion data (e.g. watch battery died)
    df = df[df["n_motion"] >= 0.25 * df["n_motion"].median()]

    # Fill short heart-rate gaps (up to 5 minutes); drop the rest
    df["hr_interpolated"] = df["hr_mean"].isna()
    df["hr_mean"] = df["hr_mean"].interpolate(method="index", limit=10, limit_direction="both")
    df["hr_std"] = df["hr_std"].interpolate(method="index", limit=10, limit_direction="both").fillna(0)
    df = df.dropna(subset=["hr_mean", "act_std"]).reset_index()
    df.insert(0, "subject", sid)
    return df


def main():
    subjects = list_subjects()
    frames = []
    for i, sid in enumerate(subjects, 1):
        df = load_subject(sid)
        print(f"[{i}/{len(subjects)}] subject {sid}: {len(df)} epochs "
              f"({len(df) * EPOCH_SEC / 3600:.1f} h)")
        frames.append(df)
    epochs = pd.concat(frames, ignore_index=True)
    out = PROCESSED_DIR / "epochs.parquet"
    epochs.to_parquet(out, index=False)
    print(f"\nSaved {len(epochs)} epochs from {len(subjects)} subjects -> {out}")
    print("Label counts:\n", epochs["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
