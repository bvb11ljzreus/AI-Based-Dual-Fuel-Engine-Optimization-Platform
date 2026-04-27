from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from data.io import load_dataset_auto, detect_xy_columns


def _get_feature_bounds(cfg: dict) -> tuple[List[str], np.ndarray, np.ndarray]:
    df = load_dataset_auto(cfg["data"]["file_path"])
    x_cols, _ = detect_xy_columns(df, cfg["data"].get("target_columns"))
    x_min = df[x_cols].min().values.astype(float)
    x_max = df[x_cols].max().values.astype(float)
    return x_cols, x_min, x_max


def _denormalize(x_norm: np.ndarray, x_min: np.ndarray, x_max: np.ndarray) -> np.ndarray:
    return x_norm * (x_max - x_min) + x_min


def _find_x_columns(df: pd.DataFrame) -> List[str]:
    # 兼容 x1/x2/... 的命名
    return [c for c in df.columns if str(c).lower().startswith("x")]


def export_real_params(cfg: Dict, out_dir: Path) -> None:
    """将归一化参数输出转换为真实量纲参数并落盘到 outputs/real_params。"""
    real_dir = out_dir / "real_params"
    (real_dir / "optimization").mkdir(parents=True, exist_ok=True)
    (real_dir / "rl").mkdir(parents=True, exist_ok=True)

    x_cols, x_min, x_max = _get_feature_bounds(cfg)

    # -------- Optimization: pareto/top10/knee --------
    opt_dir = out_dir / "optimization"
    opt_files = ["pareto_solutions.csv", "top10_recommendations.csv", "knee_point.csv"]
    for fname in opt_files:
        src = opt_dir / fname
        if not src.exists():
            continue
        df = pd.read_csv(src)
        x_cols_norm = _find_x_columns(df)
        if not x_cols_norm:
            continue
        x_norm = df[x_cols_norm].values.astype(float)
        x_real = _denormalize(x_norm, x_min, x_max)
        x_real_df = pd.DataFrame(x_real, columns=x_cols)
        other_cols = [c for c in df.columns if c not in x_cols_norm]
        out_df = pd.concat([x_real_df, df[other_cols].reset_index(drop=True)], axis=1)
        out_df.to_csv(real_dir / "optimization" / f"real_{fname}", index=False)

    # -------- RL: best_state --------
    best_state_file = out_dir / "rl" / "best_state.npy"
    if best_state_file.exists():
        best_state = np.load(best_state_file).reshape(1, -1).astype(float)
        best_state_real = _denormalize(best_state, x_min, x_max)
        pd.DataFrame(best_state_real, columns=x_cols).to_csv(real_dir / "rl" / "real_best_state.csv", index=False)
