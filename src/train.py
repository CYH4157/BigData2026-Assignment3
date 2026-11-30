"""
Reproducible pipeline for the Kaggle submissions.
Model: CatBoost regressor + chemistry features + seed averaging + optimized QWK rounding.

  python -I src/train.py                          -> outputs/submission.csv            (final, public 0.4355)
  python -I src/train.py --monotonic              -> outputs/submission_monotonic.csv  (v5,    public 0.4354)
  python -I src/train.py --blend                  -> outputs/submission_blend.csv      (final + v5 scores averaged)
  python -I src/train.py --seeds 1,13,77,500,2025 -> same model, different random seeds
                                                     (file name gets a _seeds-... suffix)

--monotonic adds domain-knowledge monotonic constraints to CatBoost:
  alcohol (+), sulphates (+), volatile acidity (-), chlorides (-),
  total sulfur dioxide (-), density (-); all other features unconstrained.
--blend averages the continuous scores of the final and the monotonic model (same seeds),
  then fits the QWK cut points on the averaged out-of-fold scores.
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
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--monotonic", action="store_true",
                  help="add monotonic constraints (reproduces the v5 submission)")
mode.add_argument("--blend", action="store_true",
                  help="average the final and monotonic models' scores")
parser.add_argument("--seeds", default="42,7,2024,99,123",
                    help="comma-separated random seeds (default reproduces the submissions)")
args = parser.parse_args()

N_SPLITS = 5
DEFAULT_SEEDS = "42,7,2024,99,123"
SEEDS = [int(s) for s in args.seeds.split(",")]
BASE_PARAMS = dict(loss_function="RMSE", iterations=3000, learning_rate=0.03, depth=6,
                   l2_leaf_reg=5.0, subsample=0.85, random_strength=1.0,
                   early_stopping_rounds=150, verbose=False, allow_writing_files=False)
DIRECTIONS = {"alcohol": 1, "sulphates": 1, "volatile acidity": -1, "chlorides": -1,
              "total sulfur dioxide": -1, "density": -1}


def params_for(monotonic):
    p = dict(BASE_PARAMS)
    if monotonic:
        p["monotone_constraints"] = [DIRECTIONS.get(f, 0) for f in ALL_FEATURES]
        p["early_stopping_rounds"] = 120  # the v5 submission was produced with patience 120
    return p


train = add_features(pd.read_csv(data_path("train.csv")))
test = add_features(pd.read_csv(data_path("test.csv")))
X = train[ALL_FEATURES].values
y = train[TARGET].astype(int).values
Xt = test[ALL_FEATURES].values


def fit_config(monotonic):
    """Seed- and fold-averaged OOF and test scores for one model configuration."""
    cb_params = params_for(monotonic)
    oof = np.zeros(len(y))
    test_raw = np.zeros(len(Xt))
    for seed in SEEDS:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
        oof_s = np.zeros(len(y))
        for a, b in skf.split(X, y):
            m = CatBoostRegressor(random_seed=seed, **cb_params)
            m.fit(Pool(X[a], y[a]), eval_set=Pool(X[b], y[b]))
            oof_s[b] = m.predict(X[b])
            test_raw += m.predict(Xt)
        oof += oof_s
    oof /= len(SEEDS)
    test_raw /= (len(SEEDS) * N_SPLITS)
    return oof, test_raw


if args.blend:
    oof_f, test_f = fit_config(monotonic=False)
    oof_m, test_m = fit_config(monotonic=True)
    oof, test_raw = (oof_f + oof_m) / 2, (test_f + test_m) / 2
    name, out_name = "blend (final + v5)", "submission_blend"
elif args.monotonic:
    oof, test_raw = fit_config(monotonic=True)
    name, out_name = "monotonic (v5)", "submission_monotonic"
else:
    oof, test_raw = fit_config(monotonic=False)
    name, out_name = "final", "submission"
if args.seeds != DEFAULT_SEEDS:
    out_name += "_seeds-" + "-".join(str(s) for s in SEEDS)

# honest nested QWK: thresholds fit on each fold's train, applied to its val
nested = np.zeros(len(y), dtype=int)
for a, b in StratifiedKFold(N_SPLITS, shuffle=True, random_state=42).split(X, y):
    nested[b] = OptimizedRounder().fit(oof[a], y[a]).predict(oof[b])

rounder = OptimizedRounder().fit(oof, y)
print(f"mode               = {name}   seeds = {SEEDS}")
print(f"OOF QWK optimistic = {qwk(y, rounder.predict(oof)):.4f}")
print(f"OOF QWK honest     = {qwk(y, nested):.4f}")
print(f"thresholds         = {np.sort(rounder.coef_).round(4).tolist()}")

pred = rounder.predict(test_raw).astype(int)
sub = pd.DataFrame({"id": test["id"].values, "quality": pred})
out = os.path.join(OUT_DIR, out_name + ".csv")
sub.to_csv(out, index=False)
print(f"submission -> {out}  shape={sub.shape}")
print("predicted distribution:", sub["quality"].value_counts().sort_index().to_dict())
