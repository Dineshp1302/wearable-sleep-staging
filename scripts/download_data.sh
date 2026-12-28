#!/usr/bin/env bash
# Download the Walch et al. (2019) Apple Watch + PSG dataset from PhysioNet (~2.2 GB).
# Run from the project root:  bash scripts/download_data.sh
set -euo pipefail
mkdir -p data/raw
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P data/raw \
    https://physionet.org/files/sleep-accel/1.0.0/
echo
echo "Files per folder:"
for d in labels motion heart_rate; do
    echo "  $d: $(ls data/raw/$d | wc -l)"
done
