from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

from rl.env import EngineOptimizationEnv


class RewardLoggerCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self) -> bool:
        if "rewards" in self.locals:
            self.rewards.append(float(np.mean(self.locals["rewards"])))
        return True


def run_rl_optimization(cfg: dict, out_dir: Path):
    rl_cfg = cfg["rl"]
    env = Monitor(EngineOptimizationEnv(n_features=5, max_steps=rl_cfg.get("max_steps_per_episode", 50)))
    algo = rl_cfg.get("algo", "PPO").upper()
    total_steps = rl_cfg.get("total_timesteps", 30000)
    ckpt_freq = rl_cfg.get("checkpoint_freq", 5000)
    save_dir = out_dir / "rl"
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = CheckpointCallback(save_freq=ckpt_freq, save_path=str(save_dir), name_prefix=f"{algo}_engine")
    reward_callback = RewardLoggerCallback()

    if algo == "DQN":
        model = DQN("MlpPolicy", env, verbose=0)
    elif algo == "PPO":
        model = PPO("MlpPolicy", env, verbose=0)
    elif algo == "SAC":
        model = SAC("MlpPolicy", env, verbose=0)
    elif algo == "TD3":
        model = TD3("MlpPolicy", env, verbose=0)
    else:
        raise ValueError("RL算法需为 DQN/PPO/SAC/TD3")

    model.learn(total_timesteps=total_steps, callback=[checkpoint_callback, reward_callback])
    model.save(str(save_dir / f"{algo}_final"))

    obs, _ = env.reset()
    best_reward = -1e9
    best_state = None
    for _ in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        if reward > best_reward:
            best_reward = reward
            best_state = obs.copy()
        if done:
            obs, _ = env.reset()

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(8, 4))
    plt.plot(reward_callback.rewards)
    plt.xlabel("Step")
    plt.ylabel("Reward")
    plt.title("RL Training Reward Curve")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "rl_training_curve.png", dpi=600)
    plt.close()

    np.save(save_dir / "best_state.npy", best_state)
