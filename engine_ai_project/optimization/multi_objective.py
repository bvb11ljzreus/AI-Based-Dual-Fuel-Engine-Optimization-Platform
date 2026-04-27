from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.age import AGEMOEA
from pymoo.util.ref_dirs import get_reference_directions


class EngineMOOProblem(Problem):
    def __init__(self, n_var=5):
        super().__init__(n_var=n_var, n_obj=4, n_constr=0, xl=np.zeros(n_var), xu=np.ones(n_var))

    def _evaluate(self, X, out, *args, **kwargs):
        bte = 0.35 + 0.15 * np.mean(X, axis=1)
        bsfc = 280 - 40 * X[:, 2] + 20 * (1 - X[:, 0])
        nox = 600 + 350 * X[:, 3] + 280 * X[:, 4]
        co = 0.08 + 0.15 * X[:, 4] + 0.1 * X[:, 1]

        # pymoo 统一最小化，故对最大化目标取负号
        f1 = -bte
        f2 = bsfc
        f3 = nox
        f4 = co
        out["F"] = np.column_stack([f1, f2, f3, f4])


def _knee_point(F):
    z = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-12)
    score = np.linalg.norm(z, axis=1)
    return int(np.argmin(score))


def _safe_to_csv(df: pd.DataFrame, path: Path):
    """避免 Windows 下文件被 Excel 占用导致写入失败。"""
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = path.with_name(f"{path.stem}_{ts}{path.suffix}")
        df.to_csv(fallback, index=False)
        print(f"[OPTIMIZE] 文件占用，已写入新文件: {fallback}")
        return fallback


def run_multi_objective_optimization(cfg: dict, out_dir: Path):
    opt_cfg = cfg["optimization"]
    pop_size = opt_cfg.get("pop_size", 80)
    n_gen = opt_cfg.get("n_gen", 120)
    algo_name = opt_cfg.get("algorithm", "NSGA2").upper()

    problem = EngineMOOProblem(n_var=5)
    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=12)

    if algo_name == "NSGA2":
        algorithm = NSGA2(pop_size=pop_size)
    elif algo_name == "NSGA3":
        algorithm = NSGA3(pop_size=pop_size, ref_dirs=ref_dirs)
    elif algo_name == "MOEAD":
        algorithm = MOEAD(ref_dirs=ref_dirs[:pop_size], n_neighbors=15, prob_neighbor_mating=0.7)
    elif algo_name == "MOPSO":
        # pymoo中使用 AGEMOEA 作为多目标群智能近似实现
        algorithm = AGEMOEA(pop_size=pop_size)
    else:
        raise ValueError("algorithm 必须为 NSGA2/NSGA3/MOEAD/MOPSO")

    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=42, save_history=False, verbose=False)
    X, F = res.X, res.F

    cols = [f"x{i+1}" for i in range(X.shape[1])]
    fcols = ["-BTE", "BSFC", "NOx", "CO"]
    pareto_df = pd.DataFrame(np.hstack([X, F]), columns=cols + fcols)
    opt_dir = out_dir / "optimization"
    opt_dir.mkdir(parents=True, exist_ok=True)
    _safe_to_csv(pareto_df, opt_dir / "pareto_solutions.csv")

    # 折中排序（越小越好）
    norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-12)
    pareto_df["tradeoff_score"] = np.linalg.norm(norm, axis=1)
    top10 = pareto_df.sort_values("tradeoff_score").head(10)
    _safe_to_csv(top10, opt_dir / "top10_recommendations.csv")

    knee_idx = _knee_point(F)
    knee = pareto_df.iloc[knee_idx]
    _safe_to_csv(knee.to_frame().T, opt_dir / "knee_point.csv")

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(6, 5))
    plt.scatter(-F[:, 0], F[:, 1], c=F[:, 2], cmap="viridis", s=12)
    plt.xlabel("BTE (maximize)")
    plt.ylabel("BSFC (minimize)")
    plt.title("Pareto Front")
    plt.colorbar(label="NOx")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "pareto_front.png", dpi=600)
    plt.close()
