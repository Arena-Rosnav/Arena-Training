"""The mobile manipulator training config drives the base and the arm and loads the arm datasources."""

from __future__ import annotations

import math
import pathlib

import attrs
import pytest
import rclpy
from rosnav_rl.utils.yaml_io import loads_yaml
from rclpy.node import Node
from rosnav_rl.cfg.action_spaces import CompositeActionSpace, DifferentialDriveActionSpace, DiscretizationCfg, GripperActionSpace, ManipulatorActionSpace
from rosnav_rl.cfg.parameters import AgentParameters
from rosnav_rl.observations.data_sources.collectors import ImageColorCollector, JointStateCollector
from rosnav_rl.observations.data_sources.generators import ObjectPoseTFGenerator
from rosnav_rl.observations.factory.factory import ObservationFactory, set_object_pose_frames, set_robot_pose_frames
from rosnav_rl.reward import RewardUnitFactory

from arena_training.arena_rosnav_rl.cfg.train import TrainingCfg
from arena_training.arena_rosnav_rl.trainer.arena_trainer import populate_agent_spec
from arena_training.arena_rosnav_rl.utils.config import load_training_config

CONFIGS = pathlib.Path(__file__).parents[1] / "configs"
MANIPULATOR = pytest.mark.requires_installed("rbkairos", "arm/ur", "gripper/robotiq_2f_85", "camera/d435_color", "lidar/sick_s300")


def _action_space(config_name: str, **agent_update: object) -> object:
    config = load_training_config(str(CONFIGS / config_name))
    config.agent_config = config.agent_config.model_copy(update=agent_update)
    populate_agent_spec(config)
    return config.agent_config.action_space


def _config_without_laser(config_name: str) -> TrainingCfg:
    config = load_training_config(str(CONFIGS / config_name))
    robot = config.arena_cfg.robot
    mobile = attrs.evolve(robot.robot_description, laser_block=None)
    config.arena_cfg.robot = robot.model_copy(update={"robot_description": mobile})
    return config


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


@MANIPULATOR
def test_a_parked_base_leaves_only_the_arm_and_gripper_to_the_policy():
    space = _action_space("sb_pick_and_lift_config.yaml")

    assert [component.type for component in space.action_spaces] == ["arm", "gripper"]


@MANIPULATOR
def test_a_parked_base_needs_no_laser_and_a_driving_one_does():
    populate_agent_spec(_config_without_laser("sb_pick_and_lift_config.yaml"))
    with pytest.raises(ValueError, match="needs a laser"):
        populate_agent_spec(_config_without_laser("sb_mobile_manipulator_config.yaml"))


@MANIPULATOR
def test_a_parked_base_refuses_a_drive_action_space():
    with pytest.raises(ValueError, match=r"mobile\.drive is false"):
        _action_space("sb_pick_and_lift_config.yaml", action_space=DifferentialDriveActionSpace())


@MANIPULATOR
def test_the_target_distance_scale_is_the_diagonal_of_the_arm_workspace():
    config = load_training_config(str(CONFIGS / "sb_pick_and_lift_config.yaml"))
    workspace = next(iter(config.arena_cfg.robot.effective_caps.arm.values())).workspace

    populate_agent_spec(config)

    assert config.agent_config.parameters.max_reach == pytest.approx(math.dist(workspace["min"], workspace["max"]))


def test_a_robot_without_an_arm_keeps_its_drive_space():
    assert not isinstance(_action_space("sb_training_config.yaml"), CompositeActionSpace)


@MANIPULATOR
def test_discrete_drive_actions_cannot_drive_an_arm():
    with pytest.raises(ValueError, match="continuous sub-spaces only"):
        _action_space("sb_mobile_manipulator_config.yaml", discretization=DiscretizationCfg(strategy="navigational"))


def test_the_driving_config_rewards_the_drive_and_the_arm():
    units = loads_yaml((CONFIGS / "sb_mobile_manipulator_config.yaml").read_text())["agent_config"]["reward"]["reward_function_dict"]

    assert {"goal_reached", "approach_goal", "safe_distance", "factored_safe_distance", "collision"} <= units.keys()
    assert {"grasp", "object_lifted", "object_retention", "arm_reach"} <= units.keys()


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
