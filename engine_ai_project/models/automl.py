from pathlib import Path
import joblib
import optuna
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor


def run_optuna_search(data_pack, cfg: dict, out_dir: Path):
    x_train, x_test = data_pack.x_train, data_pack.x_test
    y_train, y_test = data_pack.y_train, data_pack.y_test
    n_trials = cfg["training"].get("optuna_trials", 20)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 700),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "objective": "reg:squarederror",
            "random_state": cfg["project"]["random_state"],
        }
        model = MultiOutputRegressor(XGBRegressor(**params))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        return r2_score(y_test, pred, multioutput="uniform_average")

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_model = MultiOutputRegressor(XGBRegressor(**study.best_params, objective="reg:squarederror"))
    best_model.fit(x_train, y_train)
    joblib.dump(best_model, out_dir / "models" / "AutoML_Optuna_XGB.joblib")
    return {"best_value": study.best_value, "best_params": study.best_params}
