"""Train LightGBM on the round-2 features. Saves three experiments alongside your
earlier results (nothing is overwritten):

  lightgbm_v2          all features (round 1 + round 2)
  lightgbm_v2_onset    without recording-start time, but WITH detected-onset time
                       -> the "would this work outside the lab?" version
  lightgbm_v2_no_time  no time features at all -> pure physiology

Run:  python -m src.train_features_v2
Then: python -m src.evaluate
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone

from .config import FIG_DIR, PROCESSED_DIR
from .evaluate import save_results
from .features_v2 import ONSET_TIME_FEATURES, RECORDING_TIME_FEATURES, add_features_v2
from .train_classical import MODELS, cross_validate
from .utils import assign_folds


def plot_importance(df, feats, top=20):
    m = clone(MODELS["lightgbm"]).fit(df[feats], df["label"])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).nlargest(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.plot.barh(ax=ax, color="tab:green")
    ax.set_xlabel("Total gain")
    ax.set_title("LightGBM (round 2 features): most useful features")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance_lightgbm_v2.png", dpi=150)
    plt.close(fig)


def main():
    df = pd.read_parquet(PROCESSED_DIR / "epochs.parquet")
    df, feats = add_features_v2(df)
    df["fold"] = assign_folds(df["subject"])

    experiments = {
        "lightgbm_v2": feats,
        "lightgbm_v2_onset": [f for f in feats if f not in RECORDING_TIME_FEATURES],
        "lightgbm_v2_no_time": [f for f in feats
                                if f not in RECORDING_TIME_FEATURES + ONSET_TIME_FEATURES],
    }
    for name, cols in experiments.items():
        print(f"Training {name} ({len(cols)} features)...")
        pred = cross_validate(MODELS["lightgbm"], df, cols)
        save_results(name, df[["subject", "epoch", "label", "fold"]].assign(pred=pred))
        print()
    plot_importance(df, feats)
    print("Saved results/figures/feature_importance_lightgbm_v2.png")


if __name__ == "__main__":
    main()
