"""Paired statistical comparisons of models across subjects.

For each pair, computes Cohen's kappa per subject for both models and runs a Wilcoxon
signed-rank test on the differences. Bonferroni correction for the number of comparisons.

Run (after all training scripts):  python -m src.stats_tests
Output: results/stats.md
"""
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score

from .config import RESULTS_DIR

COMPARISONS = [
    ("lightgbm_v2", "lightgbm"),                   # do round 2 features help overall?
    ("lightgbm_v2_onset", "lightgbm"),             # does detected onset replace the lab clock?
    ("lightgbm_v2_no_time", "lightgbm_no_time"),   # do round 2 features help physiology alone?
    ("lightgbm_v2", "cnn_gru_w30"),                # best classical vs. best deep learning
]
ALPHA = 0.05


def subject_kappa(name):
    p = pd.read_csv(RESULTS_DIR / f"preds_{name}.csv")
    return pd.Series({s: cohen_kappa_score(g["label"], g["pred"]) for s, g in p.groupby("subject")})


def main():
    available = [c for c in COMPARISONS
                 if all((RESULTS_DIR / f"preds_{m}.csv").exists() for m in c)]
    threshold = ALPHA / max(len(available), 1)
    lines = [f"# Paired Wilcoxon signed-rank tests (per-subject kappa)\n",
             f"Bonferroni-corrected threshold: p < {threshold:.4f} ({len(available)} comparisons)\n",
             "| Model A | Model B | A better for | Median difference | p | Significant |",
             "|---|---|---|---|---|---|"]
    for a, b in available:
        d = (subject_kappa(a) - subject_kappa(b)).dropna()
        p = wilcoxon(d).pvalue
        lines.append(f"| {a} | {b} | {(d > 0).sum()}/{len(d)} | {d.median():+.3f} | "
                     f"{p:.3f} | {'yes' if p < threshold else 'no'} |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "stats.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
