# Explainable Model for Wine Quality Inference

NYCU **Big Data Analytics Techniques and Applications (Fall 2026)** — Assignment 3.
Kaggle competition: *Big Data Course (2026 Fall) - Assignment 3*.

Infer each wine's **quality score (0–10)** from 11 physicochemical features, with a model
that is **explainable**. Metric: **Quadratic Weighted Kappa (QWK)**.

## Approach (short)

Quality is **ordinal** and QWK penalizes large errors quadratically, so we:

1. **Regress** a continuous quality score with **CatBoost**, then
2. map it to integer classes with **cut points tuned to maximize QWK** (`OptimizedRounder`), and
3. **average over 5 random seeds** to reduce the variance of the predicted scores and thresholds.

Explainability is **post-hoc via SHAP** (TreeExplainer) plus CatBoost's native importance:
global beeswarm, an `alcohol` dependence plot, and per-wine force-plot case studies.

**5-fold CV OOF QWK ≈ 0.417** (optimistic ≈ honest, fold std ≈ 0.009).

Why not something fancier? See the ablation (`src/ablation.py`): equal-weight GBDT blending
*hurts*, an MLP/BPNN and KNN are clearly worse, and a linear Ridge nearly matches CatBoost —
the signal is dominated by `alcohol` and is largely monotonic, so CatBoost is at the data's
ceiling under the competition's "official data only" rule.

## Repository layout

```
wine-quality-asg3/
├── README.md
├── requirements.txt
├── .gitignore
├── data/          # put train.csv / test.csv / sample_submission.csv here (gitignored)
├── outputs/       # generated figures + submission.csv (gitignored)
└── src/
    ├── common.py     # shared paths, features, QWK, OptimizedRounder
    ├── eda.py        # preliminary analysis / figures (report Q1)
    ├── train.py      # reproduces both submissions (final, --monotonic for v5)
    ├── ablation.py   # ablation + model-family / preprocessing comparison (report Q3)
    └── explain.py    # SHAP global + dependence + case studies (report Q4)
```

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate       (macOS/Linux:  source .venv/bin/activate)
pip install -r requirements.txt
```

## Data

Competition data is **not** redistributed here (Kaggle rules). Download it from the
competition **Data** tab and place the three files in `data/`:

```
data/train.csv
data/test.csv
data/sample_submission.csv
```

## Reproduce

Run from the repository root:

```bash
python src/train.py              # -> outputs/submission.csv            (final submission)
python src/train.py --monotonic  # -> outputs/submission_monotonic.csv  (v5 submission)
python src/eda.py                # -> outputs/ EDA figures + eda_summary.txt
python src/explain.py            # -> outputs/ SHAP figures + case studies
python src/ablation.py           # -> outputs/ablation.txt  (slower; multi-model CV)
```

`src/train.py` reproduces both selected Kaggle submissions. Runs are seeded, so the OOF
QWK and the submission files are deterministic.

## Selected Kaggle submissions

| Submission | Command | OOF QWK (optimistic / honest) | Public LB |
|---|---|---|---|
| final | `python src/train.py` | 0.4175 / 0.4170 | 0.4355 |
| v5 (monotonic constraints) | `python src/train.py --monotonic` | 0.4173 / 0.4156 | 0.4354 |

`--monotonic` constrains CatBoost to be monotone in six features chosen from domain
knowledge: alcohol (+), sulphates (+), volatile acidity (−), chlorides (−),
total sulfur dioxide (−), density (−). It makes the model partly interpretable by design
at almost no cost on the public leaderboard.
