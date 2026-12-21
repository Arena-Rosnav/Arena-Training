"""The stop-training threshold ends a tick-scheduled curriculum only on its last stage."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, cast
import gymnasium as gym
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from arena_training.arena_rosnav_rl.cfg.sb3_cfg import ArenaSB3Cfg
from arena_training.arena_rosnav_rl.stable_baselines3.eval_callbacks.initialization import init_sb3_callbacks
from arena_training.arena_rosnav_rl.utils.config import load_training_config

if TYPE_CHECKING:
    from arena_training.arena_rosnav_rl.node import SupervisorNode

CONFIG = pathlib.Path(__file__).parents[1] / "configs" / "sb_training_config.yaml"


@pytest.fixture
def stop_after_eval(tmp_path, require_installed, config_requirements):
    require_installed(*config_requirements(CONFIG))
    cfg = load_training_config(str(CONFIG)).arena_cfg
    assert isinstance(cfg, ArenaSB3Cfg)
    task = cfg.task
    assert task.staged is not None
    staged = task.staged.model_copy(update={"stage_ticks": [i * 1000 for i in range(len(task.staged.curriculum_definition))]})

    def verdict(on_last_stage: bool) -> bool:
        env = DummyVecEnv([lambda: gym.make("CartPole-v1")])
        eval_cb = init_sb3_callbacks(
            node=cast("SupervisorNode", None),
            eval_env=env,
            env_nodes=[],
            model_save_path=str(tmp_path),
            eval_log_path=str(tmp_path),
            callback_cfg=cfg.callbacks,
            debug_mode=True,
            train_max_steps=100,
            eval_max_steps=100,
            task_cfg=task.model_copy(update={"staged": staged}),
            is_last_stage=lambda: on_last_stage,
        )
        eval_cb.init_callback(PPO("MlpPolicy", env, n_steps=8, device="cpu"))
        eval_cb.last_success_rate = 1.0
        assert eval_cb.callback_on_new_best is not None
        return eval_cb.callback_on_new_best.on_step()

    return verdict


def test_a_tick_scheduled_curriculum_trains_on_past_the_threshold_before_its_last_stage(stop_after_eval):
    assert stop_after_eval(on_last_stage=False) is True


def test_a_tick_scheduled_curriculum_stops_at_the_threshold_on_its_last_stage(stop_after_eval):
    assert stop_after_eval(on_last_stage=True) is False
