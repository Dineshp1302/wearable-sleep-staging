#!/usr/bin/env bash
# Reproduce every result in the README. Run from the project root:  bash scripts/run_all.sh
set -euo pipefail
python -m src.data_loading                                   # raw files -> epoch table
python -m src.explore                                        # plot one night
python -m src.train_classical                                # logreg, LightGBM, no-time ablation
python -m src.train_features_v2                              # round 2 features (3 variants)
python -m src.train_dl                                       # CNN-GRU, ~10 min context
python -m src.train_dl --half-window 30 --name cnn_gru_w30   # CNN-GRU, ~30 min context
python -m src.evaluate                                       # comparison table
python -m src.stats_tests                                    # paired significance tests
