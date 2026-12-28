#!/usr/bin/env bash
# Set up the Python environment. Run from the project root:  bash scripts/setup_env.sh
# First checks whether the current Python already has everything (JupyterLab ML often does).
set -euo pipefail
if python -c "import numpy, pandas, sklearn, matplotlib, torch, lightgbm, pyarrow" 2>/dev/null; then
    echo "All packages already available. You're ready."
else
    echo "Installing missing packages into your user site-packages..."
    pip install --user -r requirements.txt
fi
python -c "import torch; print('PyTorch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
