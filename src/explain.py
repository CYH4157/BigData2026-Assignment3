"""
Explainability artifacts (report Q4): SHAP global + dependence + local case studies.
Trains one CatBoost on all data (post-hoc TreeExplainer).
Outputs: outputs/shap_*.png , catboost_importance.png
Run:  python -I src/explain.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from catboost import CatBoostRegressor, Pool
from common import (ALL_FEATURES, TARGET, OUT_DIR, data_path, add_features,
                    OptimizedRounder)

SEED = 42
train = add_features(pd.read_csv(data_path("train.csv")))
test = add_features(pd.read_csv(data_path("test.csv")))
X = train[ALL_FEATURES].values
y = train[TARGET].astype(int).values
Xt = test[ALL_FEATURES].values

model = CatBoostRegressor(loss_function="RMSE", iterations=600, depth=6,
                          learning_rate=0.03, l2_leaf_reg=5, subsample=0.85,
                          random_strength=1.0, random_seed=SEED, verbose=False,
                          allow_writing_files=False)
model.fit(Pool(X, y))
raw = model.predict(Xt)
test_pred = OptimizedRounder().fit(model.predict(X), y).predict(raw).astype(int)

# CatBoost native importance
imp = pd.Series(model.get_feature_importance(), index=ALL_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 5)); ax.barh(imp.index, imp.values, color="#7b1e3b")
ax.set_xlabel("CatBoost importance"); ax.set_title("CatBoost feature importance")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "catboost_importance.png"), dpi=150); plt.close()

# SHAP global
expl = shap.TreeExplainer(model)
Xs = pd.DataFrame(X, columns=ALL_FEATURES)
samp = Xs.sample(n=2000, random_state=SEED)
sv = expl.shap_values(samp)
plt.figure(); shap.summary_plot(sv, samp, show=False, max_display=len(ALL_FEATURES))
plt.title("SHAP summary (global)"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_summary_beeswarm.png"), dpi=150); plt.close()
plt.figure(); shap.summary_plot(sv, samp, plot_type="bar", show=False, max_display=len(ALL_FEATURES))
plt.title("SHAP mean |value|"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_summary_bar.png"), dpi=150); plt.close()
plt.figure(); shap.dependence_plot("alcohol", sv, samp, show=False)
plt.title("SHAP dependence: alcohol"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_dependence_alcohol.png"), dpi=150); plt.close()

# local case studies: highest & lowest predicted test wines
tsv = expl.shap_values(pd.DataFrame(Xt, columns=ALL_FEATURES))
for tag, idx in [("high", int(np.argmax(raw))), ("low", int(np.argmin(raw)))]:
    plt.figure()
    shap.force_plot(expl.expected_value, tsv[idx],
                    pd.DataFrame(Xt, columns=ALL_FEATURES).iloc[idx],
                    matplotlib=True, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"shap_case_{tag}_quality.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"case {tag}: test id={int(test['id'].iloc[idx])} pred quality={int(test_pred[idx])}")
    c = pd.Series(tsv[idx], index=ALL_FEATURES).sort_values(key=abs, ascending=False)
    for f, v in c.head(5).items():
        print(f"   {f:22s} value={Xt[idx][ALL_FEATURES.index(f)]:8.3f} SHAP={v:+.4f}")

print(f"DONE -> {OUT_DIR}")
