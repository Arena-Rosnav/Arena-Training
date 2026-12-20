"""Dreamer trains a fresh continuous agent on normalized actions and leaves a resumed one as it was saved."""

from __future__ import annotations

import pathlib

import rclpy
from rosnav_rl.cfg.action_spaces import DifferentialDriveActionSpace, DiscretizationCfg, DiscretizationStrategy

from arena_training.arena_rosnav_rl.trainer.dreamerv3_trainer import DreamerV3Environment, DreamerV3Trainer, dreamer_agent_config
from arena_training.arena_rosnav_rl.utils.config import load_training_config

CONFIGS = pathlib.Path(__file__).parents[1] / "configs"
FORWARD = DifferentialDriveActionSpace(linear_range=(0.0, 0.5), angular_range=(-1.5, 1.5))


def _agent_config(**update: object):
    config = load_training_config(str(CONFIGS / "dreamer_training_config.yaml"))
    return config.agent_config.model_copy(update={"action_space": FORWARD, "normalized_actions": False, **update})


def test_a_fresh_continuous_training_acts_on_normalized_actions():
    assert dreamer_agent_config(_agent_config(), resume=False).normalized_actions


def test_a_resumed_training_keeps_its_saved_action_mapping():
    assert not dreamer_agent_config(_agent_config(), resume=True).normalized_actions


def test_a_discrete_action_space_keeps_its_action_mapping():
    uniform = DiscretizationCfg(strategy=DiscretizationStrategy.UNIFORM, buckets_linear=3, buckets_angular=3)
    discrete = FORWARD.model_copy(update={"discretization": uniform}).resolve_discretization()

    assert not dreamer_agent_config(_agent_config(action_space=discrete), resume=False).normalized_actions


class _TrainerWithoutSimulation(DreamerV3Trainer):
    def _setup_agent(self, *args: object, **kwargs: object) -> None:
        return None

    def _setup_environment(self, *args: object, **kwargs: object) -> None:
        self.environment = DreamerV3Environment()


def test_the_saved_training_config_records_the_normalized_actions(tmp_path, monkeypatch):
    if not rclpy.ok():
        rclpy.init()
    monkeypatch.setenv("ROSNAV_AGENTS_DIR", str(tmp_path))
    config = load_training_config(str(CONFIGS / "dreamer_training_config.yaml"))
    config.agent_config = config.agent_config.model_copy(update={"action_space": FORWARD, "normalized_actions": False})

    trainer = _TrainerWithoutSimulation(config, namespace_fn=lambda env_id: f"env_{env_id}")
    try:
        saved = tmp_path / config.agent_config.name / "training_config.yaml"
        assert load_training_config(str(saved)).agent_config.normalized_actions
    finally:
        trainer.close()
