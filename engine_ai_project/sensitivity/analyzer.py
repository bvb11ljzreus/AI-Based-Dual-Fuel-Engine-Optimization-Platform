from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
# 强制使用无 GUI 后端，避免 Windows/Tkinter 在线程环境下析构报错
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap

from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import r2_score
from sklearn.base import BaseEstimator, RegressorMixin
from SALib.sample import saltelli, morris as morris_sample, fast_sampler
from SALib.analyze import sobol, morris, fast

from data.io import load_dataset_auto, detect_xy_columns
from data.preprocess import preprocess_pipeline


def _build_problem(x_cols):
    return {
        "num_vars": len(x_cols),
        "names": x_cols,
        "bounds": [[0.0, 1.0] for _ in x_cols],
    }


def _safe_name(name: str) -> str:
    keep = []
    for ch in str(name):
        if ch.isalnum() or ch in ["_", "-", "."]:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def run_sensitivity_suite(cfg: dict, out_dir: Path):
    df = load_dataset_auto(cfg["data"]["file_path"])
    x_cols, y_cols = detect_xy_columns(df, cfg["data"].get("target_columns"))
    data_pack = preprocess_pipeline(df, x_cols, y_cols, cfg)

    model_path = out_dir / "models" / "RandomForest.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        raise FileNotFoundError("请先执行 --train，生成模型后再进行敏感性分析。")

    x_test, y_test = data_pack.x_test, data_pack.y_test
    sens_dir = out_dir / "sensitivity"
    sens_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    class _SingleOutputWrapper(RegressorMixin, BaseEstimator):
        def __init__(self, base_model, idx: int):
            self.base_model = base_model
            self.idx = idx
            # base_model 已训练好；提供一个 sklearn 识别的拟合标记，避免 PDP/ICE 的 check_is_fitted 报错
            self.is_fitted_ = True

        def fit(self, X, y=None):
            # permutation_importance 需要 estimator 实现 fit 接口；此处模型已训练好，fit 为占位
            self.is_fitted_ = True
            return self

        def predict(self, X):
            return self.base_model.predict(X)[:, self.idx]

        def score(self, X, y):
            pred = self.predict(X)
            return r2_score(y, pred)

    # 相关性热力图（与输出无关，仅对输入特征）
    plt.style.use("seaborn-v0_8-whitegrid")
    corr = pd.DataFrame(data_pack.x_train, columns=x_cols).corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", annot=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "sensitivity_heatmap.png", dpi=600)
    plt.close()

    # Sobol / Morris / FAST（每个输出单独计算）
    problem = _build_problem(x_cols)

    # 统一采样（对所有输出复用 X，节省时间）
    x_sobol = saltelli.sample(problem, 256, calc_second_order=False)
    x_morris = morris_sample.sample(problem, N=200, num_levels=4)
    x_fast = fast_sampler.sample(problem, N=256)

    all_perm_rows = []
    for target_idx, target_name in enumerate(y_cols):
        safe_target = _safe_name(target_name)
        single_model = _SingleOutputWrapper(model, target_idx)

        # Permutation Importance
        perm = permutation_importance(
            single_model, x_test, y_test[:, target_idx],
            n_repeats=10, random_state=42, scoring="r2"
        )
        perm_df = pd.DataFrame({"feature": x_cols, "importance": perm.importances_mean})
        perm_df.sort_values("importance", ascending=False).to_csv(
            sens_dir / f"permutation_importance_{safe_target}.csv", index=False
        )
        for _, r in perm_df.iterrows():
            all_perm_rows.append({"target": target_name, "feature": r["feature"], "importance": float(r["importance"])})

        # Tornado 图（该输出）
        sorted_perm = perm_df.sort_values("importance", ascending=True)
        plt.figure(figsize=(8, 6))
        plt.barh(sorted_perm["feature"], sorted_perm["importance"])
        plt.title(f"Tornado Plot - Permutation Importance ({target_name})")
        plt.tight_layout()
        plt.savefig(fig_dir / f"tornado_plot_{safe_target}.png", dpi=600)
        plt.close()

        # 雷达图（该输出）
        theta = np.linspace(0, 2 * np.pi, len(x_cols), endpoint=False)
        values = perm_df.set_index("feature").loc[x_cols]["importance"].values
        values = np.append(values, values[0])
        theta2 = np.append(theta, theta[0])
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="polar")
        ax.plot(theta2, values)
        ax.fill(theta2, values, alpha=0.2)
        ax.set_xticks(theta)
        ax.set_xticklabels(x_cols, fontsize=8)
        ax.set_title(f"Radar - Permutation ({target_name})", pad=18)
        plt.tight_layout()
        plt.savefig(fig_dir / f"radar_importance_{safe_target}.png", dpi=600)
        plt.close()

        # SHAP
        try:
            explainer = shap.Explainer(single_model.predict, x_test)
            shap_values = explainer(x_test[:300])
            shap.summary_plot(shap_values, features=x_test[:300], feature_names=x_cols, show=False)
            plt.tight_layout()
            plt.savefig(fig_dir / f"shap_summary_{safe_target}.png", dpi=600)
            plt.close()
        except Exception:
            # 某些环境/模型下 SHAP 解释器可能不兼容，这里不中断整体流程
            pass

        # PDP + ICE（取该输出下最重要的3个输入）
        top_features = np.argsort(perm.importances_mean)[-3:]
        for idx in top_features:
            fig, ax = plt.subplots(figsize=(6, 4))
            PartialDependenceDisplay.from_estimator(single_model, x_test, [idx], kind="both", ax=ax, n_jobs=1)
            ax.set_title(f"PDP/ICE - {target_name} vs {x_cols[idx]}")
            plt.tight_layout()
            plt.savefig(fig_dir / f"pdp_ice_{safe_target}_{_safe_name(x_cols[idx])}.png", dpi=600)
            plt.close()

        # Sobol / Morris / FAST
        y_sobol = model.predict(x_sobol)[:, target_idx]
        sob = sobol.analyze(problem, y_sobol, calc_second_order=False, print_to_console=False)
        pd.DataFrame({"feature": x_cols, "S1": sob["S1"], "ST": sob["ST"]}).to_csv(
            sens_dir / f"sobol_{safe_target}.csv", index=False
        )

        y_morris = model.predict(x_morris)[:, target_idx]
        mor = morris.analyze(problem, x_morris, y_morris, print_to_console=False)
        pd.DataFrame({"feature": x_cols, "mu_star": mor["mu_star"], "sigma": mor["sigma"]}).to_csv(
            sens_dir / f"morris_{safe_target}.csv", index=False
        )

        y_fast = model.predict(x_fast)[:, target_idx]
        fas = fast.analyze(problem, y_fast, print_to_console=False)
        pd.DataFrame({"feature": x_cols, "S1": fas["S1"], "ST": fas["ST"]}).to_csv(
            sens_dir / f"fast_{safe_target}.csv", index=False
        )

    # 汇总表：Permutation Importance（所有输出）
    if all_perm_rows:
        pd.DataFrame(all_perm_rows).to_csv(sens_dir / "permutation_importance_all_targets.csv", index=False)
