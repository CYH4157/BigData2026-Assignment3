"""
Preliminary analysis (EDA) for the report (Q1).
Outputs figures + summary.txt to outputs/.
Run:  python -I src/eda.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold
from common import (BASE_FEATURES as FEATURES, TARGET, OUT_DIR, data_path, qwk)

train = pd.read_csv(data_path("train.csv"))
test = pd.read_csv(data_path("test.csv"))

lines = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

log("="*70); log("DATASET"); log("="*70)
log(f"train {train.shape}  test {test.shape}")
log(f"missing: train {int(train.isnull().sum().sum())}, test {int(test.isnull().sum().sum())}")
log(f"duplicate rows (excl id): {int(train[FEATURES+[TARGET]].duplicated().sum())}")

# target distribution
log("\n" + "="*70); log("TARGET DISTRIBUTION"); log("="*70)
vc = train[TARGET].value_counts().sort_index()
for k, v in vc.items():
    log(f"  quality={int(k)}: {v:6d} ({v/len(train)*100:5.2f}%)")
log(f"  mean={train[TARGET].mean():.4f} std={train[TARGET].std():.4f}")
log(f"  imbalance ratio = {vc.max()/vc.min():.1f}x")

fig, ax = plt.subplots(figsize=(7, 4.5))
b = ax.bar(vc.index.astype(int).astype(str), vc.values, color="#7b1e3b", edgecolor="black")
for bar, v in zip(b, vc.values):
    ax.text(bar.get_x()+bar.get_width()/2, v+40, str(v), ha="center", va="bottom", fontsize=9)
ax.set_xlabel("quality"); ax.set_ylabel("count")
ax.set_title("Target distribution (train) - strong class imbalance")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "01_target_distribution.png"), dpi=150); plt.close()

# feature distributions train vs test
fig, axes = plt.subplots(3, 4, figsize=(16, 10)); axes = axes.ravel()
for i, f in enumerate(FEATURES):
    lo, hi = min(train[f].min(), test[f].min()), max(train[f].max(), test[f].max())
    bins = np.linspace(lo, hi, 40)
    axes[i].hist(train[f], bins=bins, density=True, alpha=0.55, label="train", color="#7b1e3b")
    axes[i].hist(test[f], bins=bins, density=True, alpha=0.45, label="test", color="#2f6f8f")
    axes[i].set_title(f, fontsize=10)
    if i == 0: axes[i].legend(fontsize=8)
for j in range(len(FEATURES), len(axes)): axes[j].axis("off")
fig.suptitle("Feature distributions: train vs test (no drift)", fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "02_feature_distributions.png"), dpi=130); plt.close()

log("\n" + "="*70); log("TRAIN vs TEST mean (standardized diff)"); log("="*70)
for f in FEATURES:
    log(f"  {f:22s} std-diff={abs(train[f].mean()-test[f].mean())/train[f].std():6.3f}")

# correlation with target
log("\n" + "="*70); log("CORRELATION WITH quality"); log("="*70)
pear = train[FEATURES+[TARGET]].corr("pearson")[TARGET].drop(TARGET)
spear = train[FEATURES+[TARGET]].corr("spearman")[TARGET].drop(TARGET)
tbl = pd.DataFrame({"pearson": pear, "spearman": spear})
tbl = tbl.reindex(tbl["spearman"].abs().sort_values(ascending=False).index)
log(tbl.round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
order = tbl.index[::-1]
ax.barh(order, tbl.loc[order, "spearman"],
        color=["#7b1e3b" if v > 0 else "#2f6f8f" for v in tbl.loc[order, "spearman"]])
ax.axvline(0, color="black", lw=0.8); ax.set_xlabel("Spearman corr with quality")
ax.set_title("Feature correlation with wine quality")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "03_corr_with_target.png"), dpi=150); plt.close()

corr = train[FEATURES].corr()
fig, ax = plt.subplots(figsize=(9, 7.5)); im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES, rotation=90, fontsize=8)
ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(FEATURES, fontsize=8)
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, fraction=0.046, pad=0.04); ax.set_title("Feature-feature correlation")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "04_feature_corr_heatmap.png"), dpi=150); plt.close()

# top features by quality boxplot
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5)); qs = sorted(train[TARGET].unique())
for ax, f in zip(axes, tbl.index[:4]):
    ax.boxplot([train.loc[train[TARGET]==q, f].values for q in qs],
               tick_labels=[int(q) for q in qs], showfliers=False)
    ax.set_title(f"{f} by quality"); ax.set_xlabel("quality")
fig.suptitle("Top-4 features vs quality", fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "05_topfeat_by_quality.png"), dpi=140); plt.close()

# baseline QWK
log("\n" + "="*70); log("BASELINE QWK"); log("="*70)
y = train[TARGET].astype(int).values
log(f"  predict majority class: QWK={qwk(y, np.full(len(y), int(train[TARGET].mode()[0]))):.4f}")
skf = StratifiedKFold(5, shuffle=True, random_state=42); X = train[FEATURES].values
oof = np.zeros(len(y))
for tr, va in skf.split(X, y):
    rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X[tr], y[tr]); oof[va] = rf.predict(X[va])
log(f"  RandomForest regressor (rounded) OOF QWK={qwk(y, np.clip(np.round(oof),3,8).astype(int)):.4f}")

rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42).fit(X, y)
imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 5)); ax.barh(imp.index, imp.values, color="#7b1e3b")
ax.set_xlabel("importance"); ax.set_title("RandomForest feature importance (reference)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "06_rf_importance.png"), dpi=150); plt.close()
log("\nRF importance:\n" + imp.sort_values(ascending=False).round(4).to_string())

with open(os.path.join(OUT_DIR, "eda_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
log(f"\nDONE -> {OUT_DIR}")
