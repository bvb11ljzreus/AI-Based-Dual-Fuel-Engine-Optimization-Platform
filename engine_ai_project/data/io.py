from pathlib import Path
from typing import List, Tuple, Optional

import pandas as pd


def load_dataset_auto(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {file_path}")
    if file_path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    raise ValueError("仅支持 CSV/Excel 数据。")


def detect_xy_columns(df: pd.DataFrame, target_columns: Optional[List[str]] = None) -> Tuple[List[str], List[str]]:
    if target_columns:
        y_cols = [c for c in target_columns if c in df.columns]
        x_cols = [c for c in df.columns if c not in y_cols]
        return x_cols, y_cols

    y_keywords = ["Pcyl", "HRR", "BMEP", "BSFC", "BTE", "NOx", "CO"]
    y_cols = [c for c in df.columns if any(k.lower() in c.lower() for k in y_keywords)]
    if not y_cols:
        y_cols = [df.columns[-1]]
    x_cols = [c for c in df.columns if c not in y_cols]
    return x_cols, y_cols
