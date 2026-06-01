import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

# =========================
# 1. 路径设置
# =========================
feature_file = "data/diluent-feature.csv"
target_file  = "results/EMImCl_poly2_fit/EMImCl_poly2_fit.csv"

fig_dir = "Figures/EMImCl_feature_analysis"
res_dir = "results/EMImCl_feature_analysis"

os.makedirs(fig_dir, exist_ok=True)
os.makedirs(res_dir, exist_ok=True)

# =========================
# 2. 读取数据
# =========================
df_feature = pd.read_csv(feature_file)
df_target  = pd.read_csv(target_file)

df_feature.columns = df_feature.columns.str.strip()
df_target.columns  = df_target.columns.str.strip()

# =========================
# 3. 合并数据
# =========================
df = pd.merge(df_feature, df_target, on="Diluent")

y = df["Optimal Ionic Conductivity"]

X = df.drop(columns=[
    "Diluent",
    "Optimal Ionic Conductivity",
    "Optimal Content",
    "R2_LOOCV",
    "RMSE_LOOCV"
])

X.columns = X.columns.str.strip()

print("特征列名：", X.columns.tolist())

# =========================
# 4. 自动匹配列名（带 exclude 防止误匹配）
# =========================
def find_col(keyword_list, exclude=None):
    exclude = exclude or []
    for col in X.columns:
        col_low = col.lower()
        if any(e.lower() in col_low for e in exclude):
            continue
        for key in keyword_list:
            if key.lower() in col_low:
                return col
    return None

feature_pairs = [
    ("HOMO energy",        find_col(["homo"],        exclude=["gap", "lumo"])),
    ("LUMO energy",        find_col(["lumo"],        exclude=["gap", "homo"])),
    ("HOMO/LUMO gap",      find_col(["gap"])),
    ("viscosity",          find_col(["viscosity", "eta"])),
    ("molecular weight",   find_col(["weight", "mw"])),
    ("dipole moment",      find_col(["dipole"])),
    ("dielectric constant",find_col(["dielectric"])),
]

missing = [name for name, col in feature_pairs if col is None]
if missing:
    print("❌ 这些特征没找到：", missing)
    raise ValueError("列名匹配失败，请检查 diluent-feature.csv 的列名")

feature_names = [p[0] for p in feature_pairs]
feature_cols  = [p[1] for p in feature_pairs]

X = X[feature_cols].copy()
X.columns = feature_names

# =========================
# 5. 相关性分析（只用 X + y，不含辅助列）
# =========================
corr_df = X.copy()
corr_df["Ionic Conductivity"] = y.values

spearman_corr = corr_df.corr(method='spearman')
spearman_corr.to_csv(f"{res_dir}/spearman_correlation.csv")

kendall_corr = corr_df.corr(method='kendall')
kendall_corr.to_csv(f"{res_dir}/kendall_correlation.csv")

# =========================
# 6. Random Forest（训练一次，后续全部复用）
# =========================
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X, y)

importance = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature":    X.columns,
    "Importance": importance
})
importance_df.to_csv(f"{res_dir}/rf_feature_importance.csv", index=False)

# ===== RF 绘图 =====
plt.figure(figsize=(6, 4))
plt.barh(importance_df["Feature"], importance_df["Importance"], color='grey')
plt.gca().invert_yaxis()
plt.xlim(0, 0.4)
plt.xlabel("RF Importance", fontsize=12, fontname='Arial')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12, fontname='Arial')
for spine in plt.gca().spines.values():
    spine.set_linewidth(1.2)
plt.tight_layout()
plt.savefig(f"{fig_dir}/rf_feature_importance.pdf", dpi=600)
plt.close()

# =========================
# 7. Permutation Importance（复用同一个 rf_model）
# =========================
perm = permutation_importance(
    rf_model, X, y,
    n_repeats=50,
    random_state=42
)

perm_df = pd.DataFrame({
    "Feature":                   X.columns,
    "Permutation Importance Mean": perm.importances_mean,
    "Permutation Importance Std":  perm.importances_std
})
perm_df.to_csv(f"{res_dir}/permutation_importance.csv", index=False)

# ===== Permutation 绘图 =====
plt.figure(figsize=(6, 4))
plt.barh(
    perm_df["Feature"],
    perm_df["Permutation Importance Mean"],
    xerr=perm_df["Permutation Importance Std"],
    color='grey',
    capsize=3
)
ax = plt.gca()
ax.invert_yaxis()
ax.set_xlim(0, 0.4)
plt.xlabel("Permutation Importance", fontsize=12, fontname='Arial')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12, fontname='Arial')
for spine in ax.spines.values():
    spine.set_linewidth(1.2)
plt.tight_layout()
plt.savefig(f"{fig_dir}/permutation_importance.pdf", dpi=600)
plt.close()

# =========================
# 8. SHAP 分析
# ✅ 直接复用上面训练好的 rf_model，不标准化，不重新训练
# =========================
explainer  = shap.Explainer(rf_model, X)
shap_values = explainer(X)

shap.summary_plot(
    shap_values,
    X,
    plot_type="dot",
    show=False,
    color_bar=True,
    plot_size=(6, 4)   # 用 plot_size 控制尺寸，plt.figure() 对 shap 无效
)

ax = plt.gca()
ax.set_xlim(-1, 1)
ax.set_xticks(np.arange(-1, 1.1, 0.5))
ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
ax.set_title("")
ax.tick_params(axis='x', labelsize=12)
ax.tick_params(axis='y', labelsize=12)
for side in ["left", "right", "top", "bottom"]:
    ax.spines[side].set_visible(True)
    ax.spines[side].set_linewidth(1.2)

plt.tight_layout()
plt.savefig(f"{fig_dir}/shap_summary.pdf", dpi=600)
plt.close()

print("EMImCl feature analysis DONE")
