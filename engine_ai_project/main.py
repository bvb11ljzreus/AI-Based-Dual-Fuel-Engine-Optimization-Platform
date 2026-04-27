import argparse
from pathlib import Path
from datetime import datetime

from data.io import load_dataset_auto, detect_xy_columns
from data.doe import generate_doe
from data.preprocess import preprocess_pipeline
from models.trainer import train_all_models, train_stacking_model
from models.surrogate import run_surrogate_benchmark
from models.automl import run_optuna_search
from rl.trainers import run_rl_optimization
from optimization.multi_objective import run_multi_objective_optimization
from sensitivity.analyzer import run_sensitivity_suite
from reports.report_generator import build_report
from visualization.plotter import plot_prediction_scatter, plot_residuals
from utils.config import load_config
from utils.common import ensure_dirs, save_json
from utils.real_params import export_real_params


def run_train(cfg: dict):
    out_dir = Path(cfg["project"]["output_dir"])
    ensure_dirs([out_dir, out_dir / "models", out_dir / "figures", out_dir / "tables"])

    print(f"[TRAIN] 开始训练: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[TRAIN] 数据路径: {cfg['data']['file_path']}")
    df = load_dataset_auto(cfg["data"]["file_path"])
    x_cols, y_cols = detect_xy_columns(df, cfg["data"].get("target_columns"))
    print(f"[TRAIN] 输入特征数: {len(x_cols)}，输出指标数: {len(y_cols)}")

    print("[TRAIN] 数据预处理: 缺失值/异常值/标准化/划分训练测试 ...")
    data_pack = preprocess_pipeline(df, x_cols, y_cols, cfg)
    print(f"[TRAIN] 训练集: {data_pack.x_train.shape}，测试集: {data_pack.x_test.shape}")

    print("[TRAIN] 开始多模型训练（传统ML + 深度学习）...")
    result = train_all_models(data_pack, cfg, out_dir)

    if cfg["training"].get("enable_stacking", True):
        print("[TRAIN] Stacking 集成训练 ...")
        stack_res = train_stacking_model(data_pack, result, out_dir)
        result["stacking"] = stack_res

    if cfg["training"].get("enable_automl", True):
        print("[TRAIN] Optuna 自动调参（XGBoost） ...")
        automl_res = run_optuna_search(data_pack, cfg, out_dir)
        result["automl"] = automl_res

    print("[TRAIN] 代理模型（Surrogate）基准测试与自动选择 ...")
    sur_res = run_surrogate_benchmark(data_pack, cfg, out_dir)
    result["surrogate"] = sur_res

    best_name = result["best_model"]["name"]
    y_true = result["best_model"]["y_test"]
    y_pred = result["best_model"]["y_pred"]
    print("[TRAIN] 生成论文级图：True vs Pred、Residuals ...")
    plot_prediction_scatter(y_true, y_pred, y_cols, out_dir / "figures", "best_model_scatter")
    plot_residuals(y_true, y_pred, y_cols, out_dir / "figures", "best_model_residuals")

    save_json(result["leaderboard"], out_dir / "tables" / "model_leaderboard.json")
    print(f"[TRAIN] 完成，最佳模型: {best_name}")


def run_optimize(cfg: dict):
    out_dir = Path(cfg["project"]["output_dir"])
    ensure_dirs([out_dir, out_dir / "optimization", out_dir / "figures", out_dir / "real_params"])
    run_multi_objective_optimization(cfg, out_dir)
    export_real_params(cfg, out_dir)
    print("[OPTIMIZE] 多目标优化完成。")


def run_rl(cfg: dict):
    out_dir = Path(cfg["project"]["output_dir"])
    ensure_dirs([out_dir, out_dir / "rl", out_dir / "figures", out_dir / "real_params"])
    run_rl_optimization(cfg, out_dir)
    export_real_params(cfg, out_dir)
    print("[RL] 强化学习优化完成。")


def run_report(cfg: dict):
    out_dir = Path(cfg["project"]["output_dir"])
    build_report(cfg, out_dir)
    print("[REPORT] 报告已生成。")


def run_sensitivity(cfg: dict):
    out_dir = Path(cfg["project"]["output_dir"])
    ensure_dirs([out_dir, out_dir / "sensitivity", out_dir / "figures"])
    run_sensitivity_suite(cfg, out_dir)
    print("[SENSITIVITY] 敏感性分析完成。")


def run_doe(cfg: dict, method: str, n_samples: int):
    df = load_dataset_auto(cfg["data"]["file_path"])
    x_cols, _ = detect_xy_columns(df, cfg["data"].get("target_columns"))
    design_df = generate_doe(df[x_cols], method=method, n_samples=n_samples)
    out_file = Path(cfg["project"]["output_dir"]) / f"doe_{method.lower()}.csv"
    ensure_dirs([out_file.parent])
    design_df.to_csv(out_file, index=False)
    print(f"[DOE] 已输出设计矩阵: {out_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="甲醇/柴油双燃料发动机智能优化平台")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--rl", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--doe", type=str, default=None, help="full_factorial|lhs|bbd|ccd|sobol")
    parser.add_argument("--n_samples", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    if args.train:
        run_train(cfg)
    if args.optimize:
        run_optimize(cfg)
    if args.rl:
        run_rl(cfg)
    if args.report:
        run_report(cfg)
    if args.sensitivity:
        run_sensitivity(cfg)
    if args.doe:
        run_doe(cfg, args.doe, args.n_samples)
