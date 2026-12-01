"""The mobile manipulator training config drives the base and the arm and loads the arm datasources."""

from __future__ import annotations

import pathlib
import types

import pytest
import rclpy
from rosnav_rl.utils.yaml_io import loads_yaml
from rclpy.node import Node
from rosnav_rl.cfg.action_spaces import CompositeActionSpace, DiscretizationCfg, ManipulatorActionSpace, GripperActionSpace
from rosnav_rl.cfg.parameters import AgentParameters
from rosnav_rl.observations.data_sources.collectors import ImageColorCollector, JointStateCollector
from rosnav_rl.observations.data_sources.generators import ObjectPoseTFGenerator
from rosnav_rl.observations.factory.factory import ObservationFactory, set_object_pose_frames, set_robot_pose_frames
from rosnav_rl.reward import RewardUnitFactory

from arena_training.arena_rosnav_rl.trainer.arena_trainer import ArenaTrainer
from arena_training.arena_rosnav_rl.utils.config import load_training_config

CONFIGS = pathlib.Path(__file__).parents[1] / "configs"
MANIPULATOR = pytest.mark.requires_installed("rbkairos", "arm/ur", "gripper/robotiq_2f_85", "camera/d435_color", "lidar/sick_s300")


def _action_space(config_name: str, **agent_update: object) -> object:
    config = load_training_config(str(CONFIGS / config_name))
    config.agent_config = config.agent_config.model_copy(update=agent_update)
    ArenaTrainer._populate_agent_spec(types.SimpleNamespace(config=config))
    return config.agent_config.action_space


@pytest.fixture
def node():
    if not rclpy.ok():
        rclpy.init()
    node = Node("mobile_manipulator_config_test")
    yield node
    node.destroy_node()


@MANIPULATOR
def test_manipulator_config_contains_components():
    space = _action_space("sb_mobile_manipulator_config.yaml")
    assert isinstance(space, CompositeActionSpace)

    assert any(base.type in ("differential_drive", "omnidirectional") for base in space.action_spaces)
    assert any(isinstance(component, ManipulatorActionSpace) for component in space.action_spaces)
    assert any(isinstance(component, GripperActionSpace) for component in space.action_spaces)


@MANIPULATOR
def test_manipulator_config_drives_the_base():
    space = _action_space("sb_mobile_manipulator_config.yaml")

    base = next(component for component in space.action_spaces if component.type in ("differential_drive", "omnidirectional"))
    assert space.num_dof == base.num_dof + 7


@MANIPULATOR
def test_manipulator_config_drives_the_arm():
    space = _action_space("sb_mobile_manipulator_config.yaml")

    arm = next(component for component in space.action_spaces if isinstance(component, ManipulatorActionSpace))
    assert (arm.controller, arm.tip_link, len(arm.joint_names)) == ("arm_controller", "robot_arm_tool0", 6)
    assert arm.stow_positions is not None


@MANIPULATOR
def test_manipulator_config_drives_the_gripper():
    space = _action_space("sb_mobile_manipulator_config.yaml")

    gripper = next(component for component in space.action_spaces if isinstance(component, GripperActionSpace))
    assert gripper.num_dof == 1


def test_a_robot_without_an_arm_keeps_its_drive_space():
    assert not isinstance(_action_space("sb_training_config.yaml"), CompositeActionSpace)


@MANIPULATOR
def test_discrete_drive_actions_cannot_drive_an_arm():
    with pytest.raises(ValueError, match="continuous sub-spaces only"):
        _action_space("sb_mobile_manipulator_config.yaml", discretization=DiscretizationCfg(strategy="navigational"))


def test_the_manipulator_observations_build_the_arm_datasources(node):
    config = loads_yaml((CONFIGS / "observations" / "manipulator.yaml").read_text())
    set_robot_pose_frames(config, "env_0/rbkairos", "base_link")
    set_object_pose_frames(config, env_frame="env_0", robot_frame="env_0/rbkairos")

    sources = ObservationFactory().create_data_sources(config, node=node, simulation_state_container=AgentParameters())

    assert isinstance(sources["end_effector_pose"], ObjectPoseTFGenerator)
    assert isinstance(sources["joint_states"], JointStateCollector)
    assert isinstance(sources["wrist_color"], ImageColorCollector)
    assert sources["left_fingertip_contact"].expiry == sources["right_fingertip_contact"].expiry == 0.2
    reward_units = loads_yaml((CONFIGS / "sb_mobile_manipulator_config.yaml").read_text())["agent_config"]["reward"]["reward_function_dict"]
    required = {key for unit in reward_units for key in RewardUnitFactory.instantiate(unit).requires}
    assert required - {"simulation_state_container"} <= sources.keys()
