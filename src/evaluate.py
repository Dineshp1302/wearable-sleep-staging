"""Metrics, plots, and the final model comparison table.

Run after training:  python -m src.evaluate
Output: results/summary.md plus figures in results/figures/
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from .config import CLASS_NAMES, EPOCH_SEC, FIG_DIR, RESULTS_DIR

# Conventional hypnogram order, top to bottom
_DISPLAY = {"Wake": 4, "REM": 3, "Light": 2, "NREM": 2, "Deep": 1}


def hypnogram_levels(labels):
    levels = np.array([_DISPLAY[CLASS_NAMES[int(l)]] for l in labels])
    ticks = {_DISPLAY[n]: n for n in CLASS_NAMES}
    return levels, ticks


def compute_metrics(y_true, y_pred, subjects):
    labels = list(range(len(CLASS_NAMES)))
    per_subj = [cohen_kappa_score(y_true[subjects == s], y_pred[subjects == s])
                for s in np.unique(subjects)]
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_class_f1": {n: float(f) for n, f in zip(CLASS_NAMES, f1s)},
        "per_subject_kappa_mean": float(np.nanmean(per_subj)),
        "per_subject_kappa_std": float(np.nanstd(per_subj)),
    }


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (PSG)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hypnogram(preds, sid, title, path):
    g = preds[preds["subject"] == sid].sort_values("epoch")
    hours = (g["epoch"] - g["epoch"].min()) * EPOCH_SEC / 3600
    t_lv, ticks = hypnogram_levels(g["label"].to_numpy())
    p_lv, _ = hypnogram_levels(g["pred"].to_numpy())
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True, sharey=True)
    axes[0].step(hours, t_lv, where="post", color="black", lw=0.9)
    axes[0].set_title("True (sleep lab)", fontsize=10, loc="left")
    axes[1].step(hours, p_lv, where="post", color="tab:purple", lw=0.9)
    axes[1].set_title("Predicted (wrist data only)", fontsize=10, loc="left")
    for ax in axes:
        ax.set_yticks(list(ticks.keys()), list(ticks.values()))
    axes[1].set_xlabel("Hours since start of recording")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_results(name, preds):
    """Called by each training script with its out-of-fold predictions."""
    preds.to_csv(RESULTS_DIR / f"preds_{name}.csv", index=False)
    m = compute_metrics(preds["label"].to_numpy(), preds["pred"].to_numpy(),
                        preds["subject"].astype(str).to_numpy())
    with open(RESULTS_DIR / f"metrics_{name}.json", "w") as f:
        json.dump(m, f, indent=2)
    plot_confusion(preds["label"], preds["pred"], f"{name} (kappa={m['kappa']:.2f})",
                   FIG_DIR / f"confusion_{name}.png")
    sid = preds["subject"].value_counts().idxmax()
    plot_hypnogram(preds, sid, f"{name}: subject {sid}", FIG_DIR / f"hypnogram_{name}.png")
    print(f"{name}: accuracy={m['accuracy']:.3f}  kappa={m['kappa']:.3f}  "
          f"macro-F1={m['macro_f1']:.3f}")
    return m


def main():
    rows = []
    for path in sorted(RESULTS_DIR.glob("metrics_*.json")):
        m = json.loads(path.read_text())
        row = {"model": path.stem.replace("metrics_", ""),
               "accuracy": m["accuracy"], "kappa": m["kappa"], "macro_f1": m["macro_f1"],
               "subject_kappa": f"{m['per_subject_kappa_mean']:.3f} ± {m['per_subject_kappa_std']:.3f}"}
        row.update({f"F1 {k}": v for k, v in m["per_class_f1"].items()})
        rows.append(row)
    if not rows:
        print("No results yet. Run the training scripts first.")
        return
    table = pd.DataFrame(rows).sort_values("kappa", ascending=False)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    md = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    md += "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in table.itertuples(index=False))
    (RESULTS_DIR / "summary.md").write_text("# Model comparison\n\n" + md + "\n")
    print(md)


if __name__ == "__main__":
    main()
