from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class DataPack:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    x_cols: list
    y_cols: list
    preprocess_artifacts: Dict[str, Any]


def _remove_outliers_iqr(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    clean = df.copy()
    q1 = clean[cols].quantile(0.25)
    q3 = clean[cols].quantile(0.75)
    iqr = q3 - q1
    mask = ~((clean[cols] < (q1 - 1.5 * iqr)) | (clean[cols] > (q3 + 1.5 * iqr))).any(axis=1)
    return clean[mask]


def preprocess_pipeline(df: pd.DataFrame, x_cols: list, y_cols: list, cfg: dict) -> DataPack:
    data_cfg = cfg["data"]
    work_df = df.copy()

    if data_cfg.get("outlier_method", "none") == "iqr":
        work_df = _remove_outliers_iqr(work_df, x_cols)
    elif data_cfg.get("outlier_method") == "isolation_forest":
        clf = IsolationForest(random_state=cfg["project"]["random_state"])
        outlier_flag = clf.fit_predict(work_df[x_cols])
        work_df = work_df[outlier_flag == 1]

    x_imputer = SimpleImputer(strategy=data_cfg.get("handle_missing", "median"))
    y_imputer = SimpleImputer(strategy="median")

    x = x_imputer.fit_transform(work_df[x_cols])
    y = y_imputer.fit_transform(work_df[y_cols])

    scaler_name = data_cfg.get("scaler", "standard").lower()
    x_scaler = StandardScaler() if scaler_name == "standard" else MinMaxScaler()
    x = x_scaler.fit_transform(x)

    pca = None
    if data_cfg.get("use_pca", False):
        pca = PCA(n_components=data_cfg.get("pca_n_components", 0.95))
        x = pca.fit_transform(x)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=data_cfg.get("test_size", 0.2), random_state=cfg["project"]["random_state"]
    )

    return DataPack(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        x_cols=x_cols,
        y_cols=y_cols,
        preprocess_artifacts={"x_imputer": x_imputer, "y_imputer": y_imputer, "x_scaler": x_scaler, "pca": pca},
    )
