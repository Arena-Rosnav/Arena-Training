"""DelayedSubprocVecEnv in gathered mode hands every worker its own action before the shared sim step."""

from __future__ import annotations

import sys

import cloudpickle
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from arena_training.arena_rosnav_rl.stable_baselines3.vec_wrapper.delayed_subproc_vec_env import DelayedSubprocVecEnv

cloudpickle.register_pickle_by_value(sys.modules[__name__])


class _EchoEnv(gym.Env):
    """Observes the action applied before the last step."""

    lockstep = True

    def __init__(self) -> None:
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self._applied = np.zeros(1, dtype=np.float32)

    def _initialize_environment(self) -> None:
        return None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        return self._applied.copy(), {}

    def apply_action(self, action: np.ndarray) -> None:
        self._applied = np.asarray(action, dtype=np.float32)

    def step_sim(self) -> None:
        return None

    def step(self, action: np.ndarray):
        return self._applied.copy(), 0.0, False, False, {}


def test_each_worker_observes_its_own_applied_action():
    venv = DelayedSubprocVecEnv([_EchoEnv for _ in range(3)], start_method="forkserver")
    try:
        venv.reset()
        for value in (0.25, -0.5):
            actions = np.array([[value], [value / 2], [-value]], dtype=np.float32)
            obs, _, dones, _ = venv.step(actions)
            assert not dones.any()
            np.testing.assert_allclose(obs, actions)
    finally:
        venv.close()
