"""Generate a tiny fake dataset in the same format as the real one, to test the pipeline
in a couple of minutes before (or without) downloading 2.2 GB.

Run:  python tests/make_fake_data.py
      SLEEP_RAW_DIR=data/fake python -m src.data_loading
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "fake"
rng = np.random.default_rng(0)
STAGES = [0, 1, 2, 3, 5]
HR_BY_STAGE = {0: 68, 1: 62, 2: 58, 3: 54, 5: 64}
MOVE_BY_STAGE = {0: 0.05, 1: 0.01, 2: 0.006, 3: 0.004, 5: 0.003}

for d in ("labels", "motion", "heart_rate"):
    (OUT / d).mkdir(parents=True, exist_ok=True)

for s in range(8):
    sid = str(100000 + s)
    n = rng.integers(500, 900)                       # 4 to 7.5 hours
    stages, cur = [], 0
    for i in range(n):                               # sticky random stage sequence
        if rng.random() < 0.06:
            cur = rng.choice(STAGES, p=[0.15, 0.15, 0.35, 0.15 if i < n / 2 else 0.05,
                                        0.20 if i < n / 2 else 0.30])
        stages.append(cur)
    t_lab = np.arange(n) * 30
    np.savetxt(OUT / "labels" / f"{sid}_labeled_sleep.txt",
               np.c_[t_lab, stages], fmt="%d", delimiter=" ")

    t_m = np.arange(0, n * 30, 0.2)                  # 5 Hz (real data is faster)
    st_m = np.array(stages)[(t_m // 30).astype(int)]
    noise = np.array([MOVE_BY_STAGE[x] for x in st_m])[:, None] * rng.standard_normal((len(t_m), 3))
    acc = np.array([0.0, 0.0, -1.0]) + noise
    np.savetxt(OUT / "motion" / f"{sid}_acceleration.txt",
               np.c_[t_m, acc], fmt="%.4f", delimiter=" ")

    t_h = np.sort(rng.uniform(0, n * 30, n * 5))
    st_h = np.array(stages)[(t_h // 30).astype(int)]
    hr = np.array([HR_BY_STAGE[x] for x in st_h]) + rng.normal(0, 3, len(t_h)) + s
    np.savetxt(OUT / "heart_rate" / f"{sid}_heartrate.txt",
               np.c_[t_h, hr], fmt="%.2f", delimiter=",")

print(f"Fake dataset written to {OUT}")
