import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
from matplotlib.ticker import MultipleLocator

# =========================
# 1. 读取数据
# =========================
file_path = "data/EMImCl-diluent-ionic-conductivity.csv"
df = pd.read_csv(file_path)   # 第一行是列名

# wt% 列作为 X，其余列是各添加剂的电导率
x_col = df.columns[0]
additives = df.columns[1:].tolist()

# 创建输出文件夹
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

results_list = []

# =========================
# 2. 遍历每个添加剂
# =========================
for additive in additives:

    # -------- 取原始数据并过滤非数字 --------
    X_numeric = pd.to_numeric(df[x_col], errors='coerce')
    y_numeric = pd.to_numeric(df[additive], errors='coerce')

    valid_mask = X_numeric.notna() & y_numeric.notna()

    X_all = X_numeric[valid_mask].values.reshape(-1, 1)
    y_all = y_numeric[valid_mask].values

    # =========================
    # 3. 二次多项式回归
    # =========================
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X_all)

    model = LinearRegression()
    model.fit(X_poly, y_all)

    # =========================
    # 提取 poly2 系数
    # =========================
    coef = model.coef_
    intercept = model.intercept_

    a = coef[2]   # x^2
    b = coef[1]   # x
    c = intercept # 常数项

    # =========================
    # 4. LOOCV
    # =========================
    loo = LeaveOneOut()
    y_true_all = []
    y_pred_all = []

    for train_index, test_index in loo.split(X_poly):
        X_train, X_test = X_poly[train_index], X_poly[test_index]
        y_train, y_test = y_all[train_index], y_all[test_index]

        model_loo = LinearRegression()
        model_loo.fit(X_train, y_train)

        y_pred_test = model_loo.predict(X_test)

        y_true_all.append(y_test[0])
        y_pred_all.append(y_pred_test[0])

    r2 = r2_score(y_true_all, y_pred_all)
    rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))

    # =========================
    # 5. 找最优点（曲线峰值）
    # =========================
    X_range = np.linspace(min(X_all), max(X_all), 200).reshape(-1, 1)
    X_range_poly = poly.transform(X_range)
    y_range_pred = model.predict(X_range_poly)

    # ⚠️ 检查抛物线方向：只有开口向下（a < 0）才有真正的峰值
    if a >= 0:
        print(f"⚠️  {additive}: a={a:.4f} >= 0，抛物线开口向上，'最优含量'为区间端点而非真正峰值")

    best_idx = np.argmax(y_range_pred)
    best_X = X_range[best_idx][0]
    best_y = y_range_pred[best_idx]

    # =========================
    # 6. 绘图
    # =========================
    plt.figure()

    plt.scatter(X_all, y_all, color='black')
    plt.plot(X_range, y_range_pred, color='red')

    plt.ylim(5, 35)
    plt.xlim(-5, 65)

    plt.yticks([5, 10, 15, 20, 25, 30, 35], fontname='Arial', fontsize=18)
    plt.gca().yaxis.set_minor_locator(MultipleLocator(1))

    plt.gca().xaxis.set_major_locator(MultipleLocator(10))
    plt.gca().xaxis.set_minor_locator(MultipleLocator(5))

    plt.xticks(fontname='Arial', fontsize=18)
    plt.tick_params(direction='in', which='both')

    plt.xlabel("Diluent content (wt%)", fontname='Arial', fontsize=18)
    plt.ylabel("Ionic Conductivity (mS cm$^{-1}$)", fontname='Arial', fontsize=18)

    plt.text(
        0.03, 0.95,
        f"{additive}-EMImCl-AlCl$_3$",
        transform=plt.gca().transAxes,
        fontsize=18,
        fontname='Arial',
        verticalalignment='top'
    )

    fig_dir = "figures/EMImCl_poly2_fit"
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(f"{fig_dir}/{additive}.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # =========================
    # 7. 保存结果
    # =========================
    results_list.append({
        "Diluent": additive,
        "a (x^2)": a,
        "b (x)": b,
        "c (const)": c,
        "Optimal Content": best_X,
        "Optimal Ionic Conductivity": best_y,
        "R2_LOOCV": r2,
        "RMSE_LOOCV": rmse
    })

# =========================
# 8. 输出 CSV
# =========================
results_dir = "results/EMImCl_poly2_fit"
os.makedirs(results_dir, exist_ok=True)

results_df = pd.DataFrame(results_list)
results_df.to_csv(f"{results_dir}/EMImCl_poly2_fit.csv", index=False)

print("Done.")
