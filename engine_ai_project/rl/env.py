import numpy as np
import gymnasium as gym
from gymnasium import spaces


class EngineOptimizationEnv(gym.Env):
    """发动机参数强化学习环境"""

    metadata = {"render_modes": []}

    def __init__(self, n_features=5, max_steps=50):
        super().__init__()
        self.n_features = n_features
        self.max_steps = max_steps
        self.action_space = spaces.Box(low=-0.05, high=0.05, shape=(n_features,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(n_features,), dtype=np.float32)
        self.state = None
        self.steps = 0

    def _engine_response(self, state):
        pcyl = 8.0 + 2.0 * state[0] + 0.8 * state[2]
        hrr = 55.0 + 12.0 * state[1] + 6.0 * state[3]
        bte = 0.35 + 0.15 * np.mean(state)
        bsfc = 280 - 40 * state[2] + 20 * (1 - state[0])
        nox = 600 + 350 * state[3] + 280 * state[4]
        co = 0.08 + 0.15 * state[4] + 0.1 * state[1]
        return pcyl, hrr, bte, bsfc, nox, co

    def _reward(self, state):
        pcyl, hrr, bte, bsfc, nox, co = self._engine_response(state)
        # 奖励目标：Pcyl/HRR/BTE 越高越好，BSFC/NOx/CO 越低越好
        reward = +(pcyl / 12.0) + (hrr / 80.0) + bte - (bsfc / 400.0) - (nox / 2000.0) - co
        return float(reward)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.random.uniform(0.1, 0.9, self.n_features).astype(np.float32)
        self.steps = 0
        return self.state, {}

    def step(self, action):
        self.steps += 1
        self.state = np.clip(self.state + action.astype(np.float32), 0.0, 1.0)
        reward = self._reward(self.state)
        terminated = self.steps >= self.max_steps
        truncated = False
        info = {}
        return self.state, reward, terminated, truncated, info
