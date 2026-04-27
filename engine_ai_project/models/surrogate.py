from pathlib import Path
import numpy as np
import joblib
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
from xgboost import XGBRegressor


def _eval(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100),
    }


def run_surrogate_benchmark(data_pack, cfg: dict, out_dir: Path):
    x_train, x_test = data_pack.x_train, data_pack.x_test
    y_train, y_test = data_pack.y_train, data_pack.y_test

    models = {
        "GPR_Kriging": MultiOutputRegressor(GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0), normalize_y=True)),
        "RBF_Surrogate": MultiOutputRegressor(KernelRidge(kernel="rbf", alpha=1.0, gamma=0.1)),
        "ANN_Surrogate": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
        "XGB_Surrogate": MultiOutputRegressor(XGBRegressor(n_estimators=400, objective="reg:squarederror", random_state=42)),
    }

    leaderboard = {}
    best_name = None
    best_score = -1e9
    best_model = None
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        met = _eval(y_test, pred)
        leaderboard[name] = met
        if met["R2"] > best_score:
            best_score = met["R2"]
            best_name = name
            best_model = model

    joblib.dump(best_model, out_dir / "models" / f"Best_Surrogate_{best_name}.joblib")
    return {"best_surrogate": best_name, "metrics": leaderboard}
