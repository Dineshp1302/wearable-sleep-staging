"""Day 2: logistic regression baseline + LightGBM, with subject-grouped cross-validation.
Also runs the ablation without time-of-night features (lightgbm_no_time).

Run:  python -m src.train_classical
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FIG_DIR, N_FOLDS, PROCESSED_DIR, SEED
from .evaluate import save_results
from .features import add_features
from .utils import assign_folds

MODELS = {
    "logreg": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced"),
    ),
    "lightgbm": LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        class_weight="balanced", random_state=SEED, verbose=-1,
    ),
}


def cross_validate(model, df, feats):
    pred = np.zeros(len(df), dtype=int)
    for k in range(N_FOLDS):
        tr, te = df["fold"] != k, df["fold"] == k
        m = clone(model).fit(df.loc[tr, feats], df.loc[tr, "label"])
        pred[te.to_numpy()] = m.predict(df.loc[te, feats])
        print(f"  fold {k + 1}/{N_FOLDS} done ({df.loc[te, 'subject'].nunique()} test subjects)")
    return pred


def plot_importance(df, feats, top=15):
    m = clone(MODELS["lightgbm"]).fit(df[feats], df["label"])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).nlargest(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="tab:green")
    ax.set_xlabel("Total gain")
    ax.set_title("LightGBM: most useful features")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance_lightgbm.png", dpi=150)
    plt.close(fig)


def main():
    df = pd.read_parquet(PROCESSED_DIR / "epochs.parquet")
    df, feats = add_features(df)
    df["fold"] = assign_folds(df["subject"])
    print(f"{len(df)} epochs, {df['subject'].nunique()} subjects, {len(feats)} features\n")

    no_time = [f for f in feats if f not in ("hours_since_start", "night_frac")]
    experiments = [("logreg", MODELS["logreg"], feats),
                   ("lightgbm", MODELS["lightgbm"], feats),
                   ("lightgbm_no_time", MODELS["lightgbm"], no_time)]   # ablation
    for name, model, cols in experiments:
        print(f"Training {name} ({len(cols)} features)...")
        pred = cross_validate(model, df, cols)
        preds = df[["subject", "epoch", "label", "fold"]].assign(pred=pred)
        save_results(name, preds)
        print()
    plot_importance(df, feats)
    print("Saved feature importance plot.")


if __name__ == "__main__":
    main()
