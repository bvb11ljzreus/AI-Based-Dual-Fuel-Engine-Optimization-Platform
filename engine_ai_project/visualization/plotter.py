from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _setup():
    plt.style.use("seaborn-v0_8-whitegrid")


def plot_prediction_scatter(y_true, y_pred, y_cols, out_dir: Path, name: str):
    _setup()
    out_dir.mkdir(parents=True, exist_ok=True)
    n = y_true.shape[1]
    fig, axes = plt.subplots(int(np.ceil(n / 3)), 3, figsize=(15, 4 * int(np.ceil(n / 3))))
    axes = np.array(axes).reshape(-1)
    for i in range(n):
        ax = axes[i]
        ax.scatter(y_true[:, i], y_pred[:, i], s=10, alpha=0.7)
        low = min(y_true[:, i].min(), y_pred[:, i].min())
        high = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([low, high], [low, high], "r--", lw=1)
        ax.set_title(f"{y_cols[i]}: True vs Pred")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}.png", dpi=600)
    plt.close()


def plot_residuals(y_true, y_pred, y_cols, out_dir: Path, name: str):
    _setup()
    out_dir.mkdir(parents=True, exist_ok=True)
    residual = y_true - y_pred
    n = residual.shape[1]
    fig, axes = plt.subplots(int(np.ceil(n / 3)), 3, figsize=(15, 4 * int(np.ceil(n / 3))))
    axes = np.array(axes).reshape(-1)
    for i in range(n):
        ax = axes[i]
        ax.hist(residual[:, i], bins=30, alpha=0.8)
        ax.set_title(f"{y_cols[i]} Residual")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}.png", dpi=600)
    plt.close()
