# Paired Wilcoxon signed-rank tests (per-subject kappa)

Bonferroni-corrected threshold: p < 0.0125 (4 comparisons)

| Model A | Model B | A better for | Median difference | p | Significant |
|---|---|---|---|---|---|
| lightgbm_v2 | lightgbm | 19/31 | +0.015 | 0.039 | no |
| lightgbm_v2_onset | lightgbm | 20/31 | +0.015 | 0.327 | no |
| lightgbm_v2_no_time | lightgbm_no_time | 20/31 | +0.056 | 0.003 | yes |
| lightgbm_v2 | cnn_gru_w30 | 17/31 | +0.006 | 0.992 | no |
