from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


def build_model_zoo(random_state: int = 42):
    base = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "Lasso": Lasso(alpha=0.001, random_state=random_state),
        "SVR": MultiOutputRegressor(SVR(C=10, epsilon=0.05, kernel="rbf")),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=random_state, n_jobs=-1),
        "XGBoost": MultiOutputRegressor(
            XGBRegressor(
                n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                objective="reg:squarederror", random_state=random_state, n_jobs=-1
            )
        ),
        "LightGBM": MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                random_state=random_state,
                verbosity=-1,
                force_col_wise=True,
            )
        ),
        "CatBoost": MultiOutputRegressor(
            CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, random_seed=random_state, verbose=False)
        ),
    }
    return base
