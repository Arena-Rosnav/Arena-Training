"""DelayedSubprocVecEnv in gathered mode hands every worker its own action before the shared sim step."""

from __future__ import annotations

import os
import sys
import time
from functools import partial
from pathlib import Path

import cloudpickle
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from arena_training.arena_rosnav_rl.stable_baselines3.vec_wrapper.delayed_subproc_vec_env import DelayedSubprocVecEnv

cloudpickle.register_pickle_by_value(sys.modules[__name__])

_RENDEZVOUS_TIMEOUT_S = 5.0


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


class _RendezvousEnv(_EchoEnv):
    """Applies its action only once every worker of the step has received one."""

    def __init__(self, idx: int, root: Path, n_envs: int) -> None:
        super().__init__()
        self._idx = idx
        self._root = root
        self._n_envs = n_envs
        self._step = 0

    def apply_action(self, action: np.ndarray) -> None:
        (self._root / f"{self._step}-{self._idx}").touch()
        deadline = time.monotonic() + _RENDEZVOUS_TIMEOUT_S
        while not all((self._root / f"{self._step}-{i}").exists() for i in range(self._n_envs)):
            if time.monotonic() > deadline:
                raise TimeoutError(f"step {self._step} rendezvous")
            time.sleep(0.01)
        self._step += 1
        super().apply_action(action)


class _FailOnceEnv(_EchoEnv):
    """Fails its first apply_action, by exiting or raising, and behaves once rebuilt."""

    def __init__(self, marker: Path, exit_process: bool) -> None:
        super().__init__()
        self._marker = marker
        self._exit_process = exit_process

    def apply_action(self, action: np.ndarray) -> None:
        if not self._marker.exists():
            self._marker.touch()
            if self._exit_process:
                os._exit(1)
            raise RuntimeError("apply_action failed")
        super().apply_action(action)


def test_every_worker_receives_its_action_before_any_reply_is_read(tmp_path: Path):
    n_envs = 3
    venv = DelayedSubprocVecEnv([partial(_RendezvousEnv, idx, tmp_path, n_envs) for idx in range(n_envs)], start_method="forkserver")
    try:
        venv.reset()
        for value in (0.25, -0.5):
            actions = np.array([[value], [value / 2], [-value]], dtype=np.float32)
            obs, _, dones, infos = venv.step(actions)
            assert not dones.any(), infos
            np.testing.assert_allclose(obs, actions)
    finally:
        venv.close()


def _assert_failed_apply_restarts_only_that_worker(tmp_path: Path, exit_process: bool) -> None:
    marker = tmp_path / "failed"
    env_fns = [_EchoEnv, partial(_FailOnceEnv, marker, exit_process), _EchoEnv]
    venv = DelayedSubprocVecEnv(env_fns, start_method="forkserver")
    try:
        venv.reset()
        old_pid = venv.processes[1].pid
        actions = np.array([[0.25], [0.5], [-0.75]], dtype=np.float32)
        obs, _, dones, infos = venv.step(actions)
        assert marker.exists()
        assert venv.processes[1].pid != old_pid
        assert dones.tolist() == [False, True, False]
        assert infos[1]["worker_restarted"] is True
        assert infos[1]["done_reason"] == "worker_restarted"
        np.testing.assert_allclose(obs[[0, 2]], actions[[0, 2]])
        np.testing.assert_allclose(obs[1], np.zeros(1, dtype=np.float32))

        actions = np.array([[-0.1], [0.2], [0.3]], dtype=np.float32)
        obs, _, dones, _ = venv.step(actions)
        assert not dones.any()
        np.testing.assert_allclose(obs, actions)
    finally:
        venv.close()


def test_worker_that_exits_in_apply_action_is_restarted(tmp_path: Path):
    _assert_failed_apply_restarts_only_that_worker(tmp_path, exit_process=True)


def test_worker_that_raises_in_apply_action_is_restarted(tmp_path: Path):
    _assert_failed_apply_restarts_only_that_worker(tmp_path, exit_process=False)


def test_worker_dead_before_apply_action_is_restarted():
    venv = DelayedSubprocVecEnv([_EchoEnv for _ in range(3)], start_method="forkserver")
    try:
        venv.reset()
        dead = venv.processes[1]
        dead.kill()
        dead.join()
        actions = np.array([[0.25], [0.5], [-0.75]], dtype=np.float32)
        obs, _, dones, infos = venv.step(actions)
        assert venv.processes[1] is not dead
        assert dones.tolist() == [False, True, False]
        assert infos[1]["done_reason"] == "worker_restarted"
        np.testing.assert_allclose(obs[[0, 2]], actions[[0, 2]])
    finally:
        venv.close()
