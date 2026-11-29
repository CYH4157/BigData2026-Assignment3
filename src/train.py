"""
Reproducible pipeline for the two selected Kaggle submissions.
Model: CatBoost regressor + chemistry features + 5-seed averaging + optimized QWK rounding.

  python -I src/train.py               -> outputs/submission.csv            (final,  public 0.4355)
  python -I src/train.py --monotonic   -> outputs/submission_monotonic.csv  (v5,     public 0.4354)

--monotonic adds domain-knowledge monotonic constraints to CatBoost:
  alcohol (+), sulphates (+), volatile acidity (-), chlorides (-),
  total sulfur dioxide (-), density (-); all other features unconstrained.
Prints optimistic and honest (nested) OOF QWK.
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostRegressor, Pool
from common import (ALL_FEATURES, TARGET, LABELS, OUT_DIR, data_path,
                    add_features, qwk, OptimizedRounder)

parser = argparse.ArgumentParser()
parser.add_argument("--monotonic", action="store_true",
                    help="add monotonic constraints (reproduces the v5 submission)")
args = parser.parse_args()

N_SPLITS = 5
SEEDS = [42, 7, 2024, 99, 123]
CB_PARAMS = dict(loss_function="RMSE", iterations=3000, learning_rate=0.03, depth=6,
                 l2_leaf_reg=5.0, subsample=0.85, random_strength=1.0,
                 early_stopping_rounds=150, verbose=False, allow_writing_files=False)
OUT_NAME = "submission.csv"

if args.monotonic:
    directions = {"alcohol": 1, "sulphates": 1, "volatile acidity": -1, "chlorides": -1,
                  "total sulfur dioxide": -1, "density": -1}
    CB_PARAMS["monotone_constraints"] = [directions.get(f, 0) for f in ALL_FEATURES]
    # the v5 submission was produced with early stopping patience 120
    CB_PARAMS["early_stopping_rounds"] = 120
    OUT_NAME = "submission_monotonic.csv"

train = add_features(pd.read_csv(data_path("train.csv")))
test = add_features(pd.read_csv(data_path("test.csv")))
X = train[ALL_FEATURES].values
y = train[TARGET].astype(int).values
Xt = test[ALL_FEATURES].values

oof = np.zeros(len(y))
test_raw = np.zeros(len(Xt))
for seed in SEEDS:
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    oof_s = np.zeros(len(y))
    for a, b in skf.split(X, y):
        m = CatBoostRegressor(random_seed=seed, **CB_PARAMS)
        m.fit(Pool(X[a], y[a]), eval_set=Pool(X[b], y[b]))
        oof_s[b] = m.predict(X[b])
        test_raw += m.predict(Xt)
    oof += oof_s
oof /= len(SEEDS)
test_raw /= (len(SEEDS) * N_SPLITS)

# honest nested QWK: thresholds fit on each fold's train, applied to its val
nested = np.zeros(len(y), dtype=int)
for a, b in StratifiedKFold(N_SPLITS, shuffle=True, random_state=42).split(X, y):
    nested[b] = OptimizedRounder().fit(oof[a], y[a]).predict(oof[b])

rounder = OptimizedRounder().fit(oof, y)
print(f"mode               = {'monotonic (v5)' if args.monotonic else 'final'}")
print(f"OOF QWK optimistic = {qwk(y, rounder.predict(oof)):.4f}")
print(f"OOF QWK honest     = {qwk(y, nested):.4f}")
print(f"thresholds         = {np.sort(rounder.coef_).round(4).tolist()}")

pred = rounder.predict(test_raw).astype(int)
sub = pd.DataFrame({"id": test["id"].values, "quality": pred})
out = os.path.join(OUT_DIR, OUT_NAME)
sub.to_csv(out, index=False)
print(f"submission -> {out}  shape={sub.shape}")
print("predicted distribution:", sub["quality"].value_counts().sort_index().to_dict())
