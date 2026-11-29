"""
Ablation study + model-family / preprocessing comparison (report Q3).
All stages share the 5-fold split and OptimizedRounder, so deltas are attributable.
Outputs: outputs/ablation.txt
Run:  python -I src/ablation.py
"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from common import (BASE_FEATURES, ALL_FEATURES, TARGET, LABELS, OUT_DIR,
                    data_path, add_features, qwk, OptimizedRounder)

N, SEED = 5, 42
train = add_features(pd.read_csv(data_path("train.csv")))
y = train[TARGET].astype(int).values
lines = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

def opt(oof):  # optimistic: thresholds on full OOF
    return qwk(y, OptimizedRounder().fit(oof, y).predict(oof))

def run(feats, make, prep=None):
    X = train[feats].values; oof = np.zeros(len(y)); nested = np.zeros(len(y), dtype=int)
    for a, b in StratifiedKFold(N, shuffle=True, random_state=SEED).split(X, y):
        Xa, Xb = X[a], X[b]
        if prep == "std":
            sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
        elif prep == "quantile":
            qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                     random_state=SEED).fit(Xa)
            Xa, Xb = qt.transform(Xa), qt.transform(Xb)
        m = make()
        if isinstance(m, CatBoostRegressor): m.fit(Pool(Xa, y[a]), eval_set=Pool(Xb, y[b]))
        else:
            try: m.fit(Xa, y[a], eval_set=[(Xb, y[b])])
            except TypeError: m.fit(Xa, y[a])
        oof[b] = m.predict(Xb)
        nested[b] = OptimizedRounder().fit(m.predict(Xa), y[a]).predict(oof[b])
    return oof, opt(oof), qwk(y, nested)

cb = lambda: CatBoostRegressor(loss_function="RMSE", iterations=3000, depth=6,
    learning_rate=0.03, l2_leaf_reg=5, subsample=0.85, random_strength=1.0,
    early_stopping_rounds=150, random_seed=SEED, verbose=False, allow_writing_files=False)
lgb = lambda: LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31,
    max_depth=6, subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
    min_child_samples=40, random_state=SEED, verbose=-1, n_jobs=-1)
xgb = lambda: XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=5,
    subsample=0.85, colsample_bytree=0.8, reg_lambda=5, min_child_weight=5,
    random_state=SEED, verbosity=0, n_jobs=-1, early_stopping_rounds=150)
mlp = lambda: MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3,
    learning_rate_init=1e-3, max_iter=400, early_stopping=True,
    n_iter_no_change=20, random_state=SEED)

log("="*70); log("A. INCREMENTAL ABLATION (optimistic OOF QWK)"); log("="*70)
oofA, qA, hA = run(BASE_FEATURES, cb)
log(f"A. CatBoost + base feats            opt={qA:.4f}  honest={hA:.4f}")
oofB, qB, hB = run(ALL_FEATURES, cb)
log(f"B. + feature engineering            opt={qB:.4f}  honest={hB:.4f}  (d {qB-qA:+.4f})")

# C. equal blend
Xall = ALL_FEATURES
oof_lg, _, _ = run(Xall, lgb); oof_xg, _, _ = run(Xall, xgb)
blend = np.vstack([oofB, oof_lg, oof_xg]).mean(0)
log(f"C. + equal blend (cb+lgb+xgb)       opt={opt(blend):.4f}            (d {opt(blend)-qB:+.4f})")

# optimized blend weights
M = np.vstack([oofB, oof_lg, oof_xg]).T
def bl(w):
    w = np.clip(w, 0, None); s = w.sum()
    return 0 if s == 0 else -opt(M @ (w/s))
w = np.clip(minimize(bl, [1,0,0], method="Nelder-Mead", options={"maxiter":2000}).x, 0, None)
w /= w.sum()
log(f"   optimized blend weights cb/lgb/xgb = {w.round(2).tolist()}  opt={opt(M@w):.4f}")

log("\n" + "="*70); log("B. MODEL FAMILY / PREPROCESSING (feats = base+eng)"); log("="*70)
for name, mk, pr in [("CatBoost", cb, None), ("Ridge+std", lambda: Ridge(1.0), "std"),
                     ("LightGBM", lgb, None), ("XGBoost", xgb, None),
                     ("MLP+std", mlp, "std"), ("MLP+quantile", mlp, "quantile")]:
    _, o, h = run(Xall, mk, pr)
    log(f"  {name:16s} opt={o:.4f}  honest={h:.4f}")

log("\n(fold std ~0.009; differences under ~0.01 are within CV noise)")
with open(os.path.join(OUT_DIR, "ablation.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
log(f"DONE -> {OUT_DIR}/ablation.txt")
