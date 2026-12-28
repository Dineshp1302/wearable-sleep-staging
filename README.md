# Sleep Staging from Wrist-Worn Wearable Data

Can a wrist device estimate sleep stages as well as a sleep lab? This project classifies
30-second epochs into **Wake, Light, Deep and REM** using only heart rate and motion from an
Apple Watch, validated against clinical polysomnography (PSG). It compares classical machine
learning with a deep learning sequence model, tests what the models actually rely on, and
replaces a lab-only signal with one that would also work in everyday life.

## Key results

- **Best model: LightGBM with physiology-driven features, Cohen's kappa 0.43** on people the
  model never saw (subject-grouped cross-validation), up from 0.34 for a logistic regression
  baseline.
- **A lab-dependent shortcut, found and fixed.** Removing time-of-night features reduced kappa
  from 0.40 to 0.32: physiological signals carry most of the predictive power, but
  sleep-architecture priors add meaningful signal that may not transfer to free-living settings
  with irregular sleep schedules. Deep sleep and Wake relied most on timing (F1 drops of 0.09
  and 0.07), while REM was the most physiologically distinct (drop of 0.04).
  Replacing "time since the recording started" with **time since sleep onset detected from the
  data** recovered essentially all of that signal (kappa 0.424 vs. 0.429 with the lab clock).
- **Deep learning matched, but did not beat, good features.** A small CNN-GRU (19k parameters)
  reading raw sequences reached kappa 0.42 once given ~30 minutes of context, statistically
  indistinguishable from the best LightGBM (p = 0.99).

![Predicted vs. true sleep stages for one night](results/figures/hypnogram_lightgbm_v2.png)

## Why it matters
Sleep stage estimates feed the sleep and recovery scores of consumer wearables. They are only
useful if they hold up against the clinical gold standard for people the model has never seen,
and outside the controlled conditions of a sleep lab.

## Data
[Motion and heart rate from a wrist-worn wearable and labeled sleep from polysomnography](https://physionet.org/content/sleep-accel/1.0.0/)
(Walch, PhysioNet, 2019): 31 adults wore an Apple Watch during one night of PSG at the
University of Michigan. Signals used: tri-axial acceleration and PPG heart rate.

- **25,136 epochs (~210 hours)** after preprocessing
- **Stage distribution:** Wake 8.7%, Light (N1+N2) 56.6%, Deep (N3) 12.7%, REM 22.0%
- Several recordings are short (one subject has ~1 hour) because the watch data was cropped
  when its battery ran out. These subjects were kept; short nights mostly cover early sleep.

**Motivation from the original work:** the dataset authors scored each epoch in isolation and
studied only 2- and 3-class problems, and they invite sequence-aware methods and finer
classification. This project uses 4 classes and models context explicitly.

![One night of wrist data vs. sleep lab stages](results/figures/night_4426783.png)

## Approach
1. **Preprocessing:** signals aligned to 30-second epochs; short heart-rate gaps (≤ 5 min)
   interpolated; epochs with missing watch data removed.
2. **Features, round 1 (31):** movement intensity, heart rate normalized to each person's own
   night, rolling statistics over 2.5–10.5 minutes, time of night, time since last big movement.
3. **Features, round 2 (+21),** each motivated by round 1 results:
   HRV-style heart rate irregularity (RMS of successive differences), longer context (20–30 min),
   transition features (next 5 min minus previous 5), within-night ranks, stillness bout length,
   and **detected sleep onset** (first 10 minutes of continuous low movement).
4. **Models:** logistic regression (baseline), LightGBM, and a 1D CNN + bidirectional GRU that
   classifies each epoch from a window of surrounding epochs (6 input signals).
5. **Validation:** 5-fold cross-validation **grouped by subject**, so each person is tested by a
   model that never saw their data. All models share identical folds. Class weights compensate
   for rare stages. The CNN-GRU uses early stopping on held-out training subjects, never test subjects.
6. **Statistics:** per-subject kappas compared with paired Wilcoxon signed-rank tests,
   Bonferroni-corrected for four comparisons (α = 0.0125).

```mermaid
flowchart LR
    A["PhysioNet data<br/>31 subjects<br/>Apple Watch + PSG"] --> B["Preprocessing<br/>30-second epochs<br/>25,136 epochs"]
    B --> C["Round 1 features<br/>31 features"]
    B --> F["Raw sequences<br/>~30 min windows<br/>6 signals"]
    C --> M1["Logistic regression<br/>κ = 0.34"]
    C --> M2["LightGBM<br/>κ = 0.40"]
    C --> D["Ablation<br/>remove time features<br/>κ drops to 0.32"]
    D --> E["Round 2 features<br/>+21, incl. detected<br/>sleep onset"]
    E --> M3["LightGBM v2<br/>κ = 0.43"]
    F --> M4["CNN-GRU<br/>κ = 0.42"]
    M1 & M2 & M3 & M4 --> V["Subject-grouped<br/>5-fold CV<br/>kappa, F1, confusion"]
    V --> S["Paired Wilcoxon<br/>+ Bonferroni"]

    classDef best fill:#d4edda,stroke:#28a745,stroke-width:2px
    classDef insight fill:#fff3cd,stroke:#d39e00
    class M3 best
    class D insight
```

## Models: what each one is for

Three model families were chosen so that each answers a different question.

**Logistic regression: the baseline.** A linear model that predicts each stage from a weighted
sum of the features (standardized first, with class weights for rare stages). It is simple, fast
and interpretable, so it sets the floor: any more complex model has to beat it to justify its
complexity. If a linear model already did well, the problem would not need anything more.

**LightGBM: the main classical model.** Gradient-boosted decision trees: many small trees are
built one after another, each correcting the errors of the previous ones. It suits this problem
because:
- it captures non-linear effects and interactions (e.g. low heart rate means something different
  early vs. late in the night) without them being specified by hand;
- it handles features on very different scales without normalization;
- it is a consistently strong choice for tabular data of this size, trains in seconds, and
  reports which features it relies on, which drove the round 2 feature design.

Its settings were kept conservative (15 leaves per tree, at least 40 epochs per leaf, row and
feature subsampling) to limit overfitting with only 31 subjects.

**CNN-GRU: the deep learning model.** Instead of hand-crafted summaries, it reads a window of
neighboring epochs (6 basic signals: movement intensity, movement change, normalized heart rate,
heart rate variability, time of night, plus a padding mask) and classifies the center epoch.
- **1D convolution layers** learn local patterns across a few consecutive epochs, such as a
  burst of movement or a short rise in heart rate.
- **A bidirectional GRU** (a recurrent layer) reads the sequence forwards and backwards, so it
  can learn how stages typically follow each other, e.g. that REM tends to follow a period of
  Light sleep.

It tests whether a model can learn useful patterns directly from the sequence rather than from
features designed by hand. It is deliberately small (19,364 parameters) with dropout, class
weights and early stopping, because larger architectures such as transformers would mostly
memorize a 31-person dataset.

## Evaluation: how the models are judged

### Validation scheme
**5-fold cross-validation grouped by subject.** Every person's data is in exactly one test fold,
and a model is never tested on anyone it was trained on. A random split of epochs would leak
information: neighboring epochs from the same night are nearly identical, and each person has
their own heart rate baseline, so the model could score well by recognizing the person rather
than the sleep stage. Grouping by subject measures what matters for a product: performance on a
new user. All models use identical folds, so their results can be compared person by person.

### Metrics
**Cohen's kappa (primary metric).** Agreement between predicted and true stages, corrected for
the agreement expected by chance:

κ = (observed agreement − chance agreement) / (1 − chance agreement)

0 means no better than chance and 1 means perfect agreement. It is the standard metric in sleep
research, the same one used to measure agreement between human sleep scorers. It is the main
metric here because stages are very imbalanced: a model that only predicts Light gets 56.6%
accuracy but a kappa of 0.

**Accuracy.** The share of epochs classified correctly. Easy to understand, but misleading with
imbalanced classes, so it is reported only alongside the majority-class reference of 56.6%.

**F1 score per stage and macro F1.** For each stage, F1 combines *precision* (of the epochs
predicted as that stage, how many really were) and *recall* (of the true epochs of that stage,
how many were found) into one number: F1 = 2 × precision × recall / (precision + recall).
Per-stage F1 shows which stages the model handles well; macro F1 is their unweighted average,
so rare stages like Wake and Deep count as much as common Light sleep.

**Per-subject kappa (mean ± SD).** Kappa computed separately for each person, then averaged.
The mean describes how the model does for a typical person; the standard deviation shows how
consistent it is across people, which matters for a product used by many different users.

**Confusion matrix.** Rows are the true stages, columns the predicted stages, and each row is
normalized so the diagonal shows the share of each stage found correctly (its recall). It shows
*which* mistakes the model makes, e.g. that Deep sleep is often mistaken for Light but almost
never for Wake.

**Hypnogram plots.** Predicted vs. true stages across one night, a qualitative check that the
predictions look like realistic sleep, not only that the numbers are good.

### Statistical tests
**Paired Wilcoxon signed-rank test.** To check whether one model is really better than another,
each person's kappa under model A is compared with their kappa under model B. The Wilcoxon test
asks whether these per-person differences are consistently positive or negative. It is used
instead of a paired t-test because it makes no assumption that the differences are normally
distributed, which suits a small sample of 31 people.

**Bonferroni correction.** Running several tests increases the chance that one looks significant
by luck. With four comparisons, each is judged at α = 0.05 / 4 = 0.0125 instead of 0.05.

## Results

| Model | Accuracy | Kappa | Macro F1 | Per-subject kappa | F1 Wake | F1 Light | F1 Deep | F1 REM |
|---|---|---|---|---|---|---|---|---|
| **LightGBM, round 2 features** | 0.643 | **0.429** | 0.598 | 0.413 ± 0.097 | 0.585 | 0.707 | 0.513 | 0.588 |
| LightGBM, round 2, detected onset instead of lab clock | 0.638 | 0.424 | 0.592 | 0.401 ± 0.109 | 0.559 | 0.700 | 0.516 | 0.594 |
| CNN-GRU, ~30 min context | 0.607 | 0.416 | 0.580 | 0.411 ± 0.130 | 0.562 | 0.650 | 0.490 | 0.619 |
| LightGBM, round 1 features | 0.616 | 0.401 | 0.572 | 0.383 ± 0.122 | 0.530 | 0.676 | 0.497 | 0.587 |
| LightGBM, round 2, no time features | 0.600 | 0.369 | 0.550 | 0.357 ± 0.116 | 0.538 | 0.671 | 0.430 | 0.561 |
| CNN-GRU, ~10 min context | 0.554 | 0.354 | 0.531 | 0.345 ± 0.127 | 0.505 | 0.594 | 0.439 | 0.584 |
| Logistic regression, round 1 | 0.517 | 0.336 | 0.509 | 0.321 ± 0.124 | 0.456 | 0.522 | 0.503 | 0.554 |
| LightGBM, round 1, no time features | 0.554 | 0.324 | 0.509 | 0.315 ± 0.119 | 0.457 | 0.622 | 0.410 | 0.545 |

**Why kappa rather than accuracy:** always predicting "Light" would score 56.6% accuracy.
Class weighting trades some easy Light predictions for better detection of rare stages, which
can lower accuracy while raising kappa (e.g. logistic regression: 51.7% accuracy, kappa 0.34).

### Statistical comparisons

| Comparison | Better for | Median Δ kappa | p | Significant (α = 0.0125) |
|---|---|---|---|---|
| Round 2 vs. round 1 features, no time features | 20/31 | +0.056 | 0.003 | **yes** |
| Round 2 vs. round 1 features, all features | 19/31 | +0.015 | 0.039 | no |
| Detected-onset model vs. round 1 lab-clock model | 20/31 | +0.015 | 0.327 | no |
| Best LightGBM vs. CNN-GRU (~30 min) | 17/31 | +0.006 | 0.992 | no |

Round 2 physiological features significantly improved performance without time information
(kappa 0.32 → 0.37, p = 0.003). The overall gain with all features (0.40 → 0.43) was consistent
but modest and did not survive correction. Replacing recording-start time with detected sleep
onset produced no detectable performance loss; note that a non-significant difference is not
proof of equivalence.

## Key findings

**1. Where the model fails: Light is the catch-all stage.** Most errors are predictions of
Light: in round 1, 39% of true Deep and 28% of true REM epochs were labeled Light. Light sleep
sits between Deep and REM in heart rate and movement, and its boundaries are where even human
scorers disagree most. "Absurd" errors are rare: Deep and Wake are confused only ~2% of the time.

![Confusion matrix, best model](results/figures/confusion_lightgbm_v2.png)

**2. The time-of-night shortcut and its fix.** Time since recording start was the most important
round 1 feature. That is valid in a sleep lab, where everyone starts at lights-out, but fragile
in real life (naps, shift work, irregular bedtimes). Removing time-of-night features reduced
kappa from 0.40 to 0.32: physiological signals carry most of the predictive power, but
sleep-architecture priors add meaningful signal that may not transfer to free-living settings
with irregular sleep schedules. Deep sleep and Wake relied most on timing (F1 drops of 0.09 and
0.07), while REM was the most physiologically distinct (drop of 0.04). A detected-onset feature,
computed only from movement, replaced the lab clock with essentially no loss (0.424 vs. 0.429).

**3. What the best model uses.** 7 of the top 11 features come from round 2: 30-minute movement
variability (#2), HRV-style heart rate irregularity, detected sleep onset, and stillness bout
length. This matches known physiology: Deep sleep is still and has a steady heart rate, REM has
an irregular heart rate with near-total stillness. Features encoding a fixed 90-minute sleep
cycle did not reach the top 20, plausibly because real cycle lengths vary between people and
across the night.

![Feature importance, round 2](results/figures/feature_importance_lightgbm_v2.png)

**4. Context is what made deep learning competitive.** With ~30 minutes of context, the CNN-GRU
(kappa 0.42) matched LightGBM (0.40); a paired Wilcoxon test across subjects found no
significant difference (p = 0.47, network better for 17 of 31 subjects). Extending context from
~10 to ~30 minutes was what made the network competitive (kappa 0.35 → 0.42), consistent with
feature importance showing longer windows were most informative. The network was strongest on
REM (F1 0.62, best of all models). With 31 subjects, well-designed features remain as good as
learned representations; larger datasets are where deep learning would be expected to pull ahead.

## Limitations
- 31 subjects, one night each, one device type; results vary considerably between people
  (per-subject kappa SD ≈ 0.10–0.13)
- Lab setting, not free-living sleep; onset detection was validated only indirectly
- Centered windows use data after each epoch: suits next-morning scoring, not real-time staging
- The CNN-GRU's early stopping relies on only 4–5 validation subjects per fold, so training is noisy
- Several configurations were compared on the same cross-validation folds. The ~30 min window
  was the only alternative tested, chosen in advance from feature importance results, but some
  optimism from model selection remains possible

## Next steps
- Larger multi-sensor data, e.g. PhysioNet DREAMT (~100 participants, adds skin temperature
  and EDA), where deep learning should benefit more
- Validate detected sleep onset directly against PSG sleep onset
- Personalization across multiple nights of the same person
- Causal (real-time) models and combining LightGBM with the CNN-GRU

## Reproduce
```bash
bash scripts/setup_env.sh        # check / install packages
bash scripts/download_data.sh    # ~2.2 GB from PhysioNet
bash scripts/run_all.sh          # every result above -> results/
```
Runs on CPU (a few minutes for the classical models, ~10–30 min for the neural networks).
Quick test without the real data:
```bash
python tests/make_fake_data.py
SLEEP_RAW_DIR=data/fake python -m src.data_loading
```

## Project structure
```
src/
  config.py             paths, epoch length, class mapping (NUM_CLASSES = 3 for Wake/NREM/REM)
  data_loading.py       raw files -> epoch table
  explore.py            plot one night
  features.py           round 1 features
  features_v2.py        round 2 features
  train_classical.py    logistic regression, LightGBM, no-time ablation
  train_features_v2.py  LightGBM on round 2 features (all / detected onset / no time)
  train_dl.py           CNN-GRU in PyTorch (--half-window sets context)
  evaluate.py           metrics, plots, comparison table
  stats_tests.py        paired Wilcoxon tests with Bonferroni correction
scripts/                setup, download, run everything
tests/                  fake-data generator for quick checks
results/                metrics, predictions, figures
```

## Acknowledgements
This project would not be possible without openly shared data. The dataset was collected by
**Olivia Walch, Yitong Huang, Daniel Forger and Cathy Goldstein** at the University of Michigan,
with the support of the University of Michigan Sleep and Circadian Research Laboratory, and
shared on **PhysioNet** under the Open Data Commons Attribution License v1.0. Thanks also to the
study participants who wore the watch and spent a night in the sleep lab, and to the PhysioNet
team for maintaining open access to biomedical data.

This is an independent portfolio project. It is not affiliated with or endorsed by Apple, the
dataset authors, or any wearable company.

## References
- Walch O, Huang Y, Forger D, Goldstein C. Sleep stage prediction with raw acceleration and
  photoplethysmography heart rate data derived from a consumer wearable device. *SLEEP*, 2019.
  https://doi.org/10.1093/sleep/zsz180
- Walch O. Motion and heart rate from a wrist-worn wearable and labeled sleep from
  polysomnography (v1.0.0). PhysioNet, 2019. https://doi.org/10.13026/hmhs-py35
- Pollard T, Moody BE, Lehman L, Gow B, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T.
  PhysioNet as a global platform for biomedical research. *Nature Health*, 2026.
  https://doi.org/10.1038/s44360-026-00096-z
