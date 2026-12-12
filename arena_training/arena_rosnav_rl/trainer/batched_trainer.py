from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any

from rosnav_rl.utils.stable_baselines3.tick_callbacks import TickCheckpointCallback
from stable_baselines3.common.callbacks import BaseCallback

from ...environments.batched_env import BatchedVecEnv, batch_robot, stage_episodes, world_map
from ..cfg import TrainingCfg
from ..utils import paths as Paths
from ..utils.hooks import HookManager
from .sb3_trainer import SB3Environment, StableBaselines3Trainer

logger = logging.getLogger(__name__)


class EpisodeLog(BaseCallback):
    """Writes every finished episode (steps, outcome, return) and the wall time to a CSV."""

    def __init__(self, path: Path | None) -> None:
        super().__init__()
        self._path = path
        self._rows: list[list[Any]] = []
        self._t0 = time.monotonic()

    def _on_step(self) -> bool:
        for info in self.locals['infos']:
            if 'episode' in info:
                reason = info['done_reason']
                self._rows.append([self.num_timesteps, round(time.monotonic() - self._t0, 3), info['episode_length'], info['is_success'], None if reason is None else reason.name, round(info['episode']['r'], 4)])
        return True

    def _on_rollout_end(self) -> None:
        if self._path is None or not self._rows:
            return
        fresh = not self._path.exists()
        with self._path.open('a', newline='') as f:
            writer = csv.writer(f)
            if fresh:
                writer.writerow(['timesteps', 'wall_s', 'length', 'success', 'reason', 'return'])
            writer.writerows(self._rows)
        self._rows.clear()


class BatchedSB3Trainer(StableBaselines3Trainer):
    """SB3 training on BatchedVecEnv: the agent config, model and agent directory of the ROS trainer, no ROS in the loop."""

    def __init__(self, config: TrainingCfg, *, world: str, device: str | None = None, seed: int = 0, physics_dt: float = 0.0333) -> None:
        self._world = world
        self._device = device
        self._seed = seed
        self._physics_dt = physics_dt
        self.hook_manager = HookManager()
        super().__init__(config, namespace_fn=lambda index: f'batched_{index}')

    def _setup_supervisor_node(self) -> None:
        self._supervisor_node = None

    @property
    def is_debug_mode(self) -> bool:
        return self.config.arena_cfg.general.debug_mode

    def _create_environments(self) -> None:
        from flatsim.batch import BatchSim

        cfg = self.config.arena_cfg
        general = cfg.general
        staged = cfg.task.staged
        if staged is None or not staged.curriculum_definition:
            raise ValueError('batched training runs the starting stage of task.staged.curriculum_definition, which is empty')
        if staged.stage_ticks is not None:
            raise ValueError('batched training runs only the starting stage, remove task.staged.stage_ticks or train with arena train')
        stage = staged.curriculum_definition[staged.starting_stage].model_dump(by_alias=True)
        episodes, tolerance = stage_episodes(stage, start_clearance=general.safety_distance)
        robot = batch_robot(cfg.robot.robot_description)
        sim = BatchSim([world_map(self._world)], robot, general.n_envs, dt=self._physics_dt, episodes=episodes, device=self._device, seed=self._seed)
        env = BatchedVecEnv(sim, self.agent, self.agent_parameters, max_steps=general.max_num_moves_per_eps, physics_steps=max(1, round(1.0 / (general.control_hz * self._physics_dt))), goal_radius=tolerance)
        env = self._sb3_model().setup_environment(env)
        self.environment = SB3Environment(train_env=env, eval_env=env)

    def _setup_callbacks(self, environment: SB3Environment) -> None:
        callbacks = self._arena_sb3_cfg().callbacks
        if callbacks.periodic_evaluation is not None:
            logger.warning('batched training skips callbacks.periodic_evaluation, episodes.csv logs the training episodes instead')
        self.eval_cb = EpisodeLog(None if self.is_debug_mode else self.paths[Paths.Agent].path / 'episodes.csv')
        self.tick_callbacks = []
        if callbacks.checkpoint_ticks and not self.is_debug_mode:
            self.tick_callbacks.append(TickCheckpointCallback(self.paths[Paths.Agent].path, callbacks.checkpoint_ticks, ticks_per_step=1))

    def close(self) -> None:
        self.environment.close()
