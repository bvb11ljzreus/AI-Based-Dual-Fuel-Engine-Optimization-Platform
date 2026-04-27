from pathlib import Path
import time
import numpy as np
import joblib
import torch
import warnings
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor

from models.model_zoo import build_model_zoo
from models.deep_models import MLPRegressorNet, CNN1DRegressorNet, LSTMRegressorNet
from utils.common import get_device

# 降低训练日志噪声：该告警不影响数值结果，仅与特征名元数据有关
warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMRegressor was fitted with feature names")


def _metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred, multioutput="uniform_average"))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape}


def _train_torch_model(model, x_train, y_train, x_test, cfg, out_model_path: Path):
    device = get_device()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"].get("learning_rate", 1e-3))
    criterion = torch.nn.MSELoss()
    epochs = cfg["training"].get("deep_epochs", 50)
    batch_size = cfg["training"].get("batch_size", 32)

    x_t = torch.tensor(x_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    ckpt_path = out_model_path.with_suffix(".pth")
    start_epoch = 0

    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optim_state"])
        start_epoch = checkpoint.get("epoch", 0)

    print(f"  [DL] 断点续训: {ckpt_path.name}，起始 epoch={start_epoch}/{epochs}")
    for ep in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        idx = torch.randperm(x_t.size(0))
        for s in range(0, x_t.size(0), batch_size):
            batch_idx = idx[s:s + batch_size]
            xb = x_t[batch_idx].to(device)
            yb = y_t[batch_idx].to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (ep + 1) % cfg["training"].get("checkpoint_every", 10) == 0:
            torch.save({"model_state": model.state_dict(), "optim_state": optimizer.state_dict(), "epoch": ep + 1}, ckpt_path)
            dt = time.time() - t0
            print(f"  [DL] epoch {ep+1:>4d}/{epochs} | loss={loss.item():.6f} | {dt:.2f}s | checkpoint saved")

    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(x_test, dtype=torch.float32).to(device)).cpu().numpy()
    return y_pred


def train_all_models(data_pack, cfg: dict, out_dir: Path):
    x_train, x_test = data_pack.x_train, data_pack.x_test
    y_train, y_test = data_pack.y_train, data_pack.y_test
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    leaderboard = {}
    best = {"score": -1e9, "name": None, "y_test": y_test, "y_pred": None}

    zoo = build_model_zoo(cfg["project"]["random_state"])
    total_ml = len(zoo)
    for i, (name, model) in enumerate(zoo.items(), start=1):
        print(f"[ML] ({i}/{total_ml}) 训练模型: {name}")
        t0 = time.time()
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        met = _metrics(y_test, pred)
        leaderboard[name] = met
        joblib.dump(model, model_dir / f"{name}.joblib")
        dt = time.time() - t0
        print(f"[ML] ({i}/{total_ml}) 完成: {name} | R2={met['R2']:.4f} RMSE={met['RMSE']:.4f} | {dt:.2f}s")
        if met["R2"] > best["score"]:
            best.update({"score": met["R2"], "name": name, "y_pred": pred})

    deep_models = {
        "MLP": MLPRegressorNet(x_train.shape[1], y_train.shape[1]),
        "CNN1D": CNN1DRegressorNet(x_train.shape[1], y_train.shape[1]),
        "LSTM": LSTMRegressorNet(x_train.shape[1], y_train.shape[1]),
    }
    total_dl = len(deep_models)
    for j, (name, model) in enumerate(deep_models.items(), start=1):
        print(f"[DL] ({j}/{total_dl}) 训练深度模型: {name}")
        t0 = time.time()
        pred = _train_torch_model(model, x_train, y_train, x_test, cfg, model_dir / name)
        met = _metrics(y_test, pred)
        leaderboard[name] = met
        dt = time.time() - t0
        print(f"[DL] ({j}/{total_dl}) 完成: {name} | R2={met['R2']:.4f} RMSE={met['RMSE']:.4f} | {dt:.2f}s")
        if met["R2"] > best["score"]:
            best.update({"score": met["R2"], "name": name, "y_pred": pred})

    return {"leaderboard": leaderboard, "best_model": best}


def train_stacking_model(data_pack, train_result: dict, out_dir: Path):
    x_train, x_test = data_pack.x_train, data_pack.x_test
    y_train, y_test = data_pack.y_train, data_pack.y_test
    base = build_model_zoo()
    estimators = [(k, v) for k, v in base.items() if k in ["RandomForest", "ExtraTrees"]]
    stack_single = StackingRegressor(estimators=estimators, final_estimator=Ridge(alpha=1.0))
    stack = MultiOutputRegressor(stack_single)
    stack.fit(x_train, y_train)
    pred = stack.predict(x_test)
    met = _metrics(y_test, pred)
    joblib.dump(stack, out_dir / "models" / "Stacking.joblib")
    return {"metrics": met}
