import itertools
import numpy as np
import pandas as pd
from scipy.stats import qmc

try:
    from pyDOE2 import bbdesign, ccdesign
except Exception:
    bbdesign, ccdesign = None, None


def _bounds_from_df(x_df: pd.DataFrame):
    return x_df.min().values, x_df.max().values, list(x_df.columns)


def _scale_unit_to_bounds(unit_samples, low, high):
    return qmc.scale(unit_samples, low, high)


def generate_doe(x_df: pd.DataFrame, method: str = "lhs", n_samples: int = 100) -> pd.DataFrame:
    low, high, cols = _bounds_from_df(x_df)
    d = len(cols)
    method = method.lower()

    if method == "full_factorial":
        levels = [np.linspace(low[i], high[i], 3) for i in range(d)]
        samples = np.array(list(itertools.product(*levels)))
    elif method == "lhs":
        sampler = qmc.LatinHypercube(d=d)
        samples = _scale_unit_to_bounds(sampler.random(n_samples), low, high)
    elif method == "sobol":
        sampler = qmc.Sobol(d=d, scramble=True)
        n = 2 ** int(np.ceil(np.log2(max(n_samples, 8))))
        samples = _scale_unit_to_bounds(sampler.random_base2(int(np.log2(n))), low, high)
        samples = samples[:n_samples]
    elif method == "bbd":
        if bbdesign is None:
            raise ImportError("需要 pyDOE2 才能生成 Box-Behnken 设计。")
        coded = bbdesign(d, center=1)
        samples = (coded + 1) / 2
        samples = _scale_unit_to_bounds(np.clip(samples, 0, 1), low, high)
    elif method == "ccd":
        if ccdesign is None:
            raise ImportError("需要 pyDOE2 才能生成 Central Composite 设计。")
        coded = ccdesign(d, center=(2, 2))
        coded = (coded - coded.min(axis=0)) / (coded.max(axis=0) - coded.min(axis=0) + 1e-12)
        samples = _scale_unit_to_bounds(coded, low, high)
    else:
        raise ValueError("method 必须是 full_factorial/lhs/bbd/ccd/sobol")

    return pd.DataFrame(samples, columns=cols)
