from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from rclpy.parameter import Parameter
from rosnav_rl.rl_agent import RL_Agent
from rosnav_rl.utils.interrupts import handle_interrupts
from rosnav_rl.utils.type_aliases import SupportedRLFrameworks

import arena_training.arena_rosnav_rl.cfg as arena_cfg

from ..node import LaneSupervisorNode, SupervisorNode
from ..utils import paths as Paths
from ..utils.hooks import HookManager, TrainingHookStages, bind_hooks
from ..utils.launch_args import lane_domains
from ..utils.paths import PathDictionary
from ..utils.training import (
    print_base_model,
    setup_paths_dictionary,
)
from ..utils.type_alias.observation import ClosableEnvironment

if TYPE_CHECKING:
    from arena_robots.caps import ArmSpec, MobileSpec
    from rosnav_rl.cfg.action_spaces import ActionSpaceSpec, DifferentialDriveActionSpace, OmnidirectionalActionSpace

_init_log = logging.getLogger("arena_training.init")


def action_ranges(robot: MobileSpec) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """(linear, lateral, angular) policy command bounds from the robot's velocity_limits, lateral defaulting to linear."""
    limits = robot.velocity_limits
    if limits is None:
        raise ValueError(f"{robot.path}: caps.yaml mobile needs velocity_limits to bound the policy's commands")
    lateral = limits.lateral if limits.lateral is not None else limits.linear
    return (limits.linear.min, limits.linear.max), (lateral.min, lateral.max), (limits.angular.min, limits.angular.max)


def command_ranges(space: DifferentialDriveActionSpace | OmnidirectionalActionSpace) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """(linear, lateral, angular) bounds of a mobile action space, lateral equal to linear on a differential drive."""
    from rosnav_rl.cfg.action_spaces import OmnidirectionalActionSpace

    if isinstance(space, OmnidirectionalActionSpace):
        return space.linear_range_x, space.linear_range_y, space.angular_range
    return space.linear_range, space.linear_range, space.angular_range


def mobile_action_space(robot: MobileSpec, configured: ActionSpaceSpec | None) -> DifferentialDriveActionSpace | OmnidirectionalActionSpace:
    """The agent_config action_space when the YAML sets a mobile one, else the robot's rated velocity_limits."""
    from rosnav_rl.cfg.action_spaces import DifferentialDriveActionSpace, OmnidirectionalActionSpace

    if isinstance(configured, (DifferentialDriveActionSpace, OmnidirectionalActionSpace)):
        return configured
    if configured is not None:
        raise ValueError(f"agent_config.action_space takes type differential_drive or omnidirectional, got {configured.type!r}; arm spaces come from the robot's caps")
    linear, lateral, angular = action_ranges(robot)
    if robot.is_holonomic:
        return OmnidirectionalActionSpace(
            linear_range_x=linear,
            linear_range_y=lateral,
            angular_range=angular,
        )
    return DifferentialDriveActionSpace(
        linear_range=linear,
        angular_range=angular,
    )


def workspace_diagonal(arm: ArmSpec) -> float | None:
    """Longest distance in m between two points of the arm's workspace box, None without a workspace in its cap."""
    if arm.workspace is None:
        return None
    box = cast("dict[str, list[float]]", arm.workspace)
    return math.dist(box["min"], box["max"])


def populate_agent_spec(config: arena_cfg.TrainingCfg) -> None:
    """Derive action_space and parameters from the robot description.

    The robot description (loaded from ``arena_robots``) is the
    single source of truth for kinematics and sensor geometry.
    :class:`~rosnav_rl.cfg.parameters.AgentParameters` is built
    directly from the robot description and arena config.
    """
    from rosnav_rl.cfg.action_spaces import CompositeActionSpace, DifferentialDriveActionSpace, GripperActionSpace, ManipulatorActionSpace, OmnidirectionalActionSpace
    from rosnav_rl.spaces.observation_space.observation_space_factory import SpaceFactory

    robot_cfg = config.arena_cfg.robot
    caps = robot_cfg.effective_caps
    robot_desc = robot_cfg.robot_description
    assert caps is not None
    assert robot_desc is not None
    general = config.arena_cfg.general
    arm_specs = list((caps.arm or {}).values())
    arm_spaces = [ManipulatorActionSpace.from_config(arm_spec) for arm_spec in arm_specs]
    gripper_spaces = [GripperActionSpace.from_config(gripper_spec) for gripper_spec in (caps.gripper or {}).values()]

    # --- unified parameters from robot description + arena config ---
    # Start from whatever the user set in the YAML (preserves normalize,
    # normalizer, and any other overrides), then stamp in the
    # values that must always come from the robot desc and the action space.
    parameter_update: dict[str, object] = dict(
        robot_radius=robot_desc.radius,
        safety_distance=general.safety_distance,
        goal_radius=general.goal_radius,
        max_steps=general.max_num_moves_per_eps,
    )

    if robot_desc.drive:
        action_space = mobile_action_space(robot_desc, config.agent_config.action_space)
        linear, lateral, angular = command_ranges(action_space)
        parameter_update.update(
            min_linear_vel=linear[0],
            max_linear_vel=linear[1],
            min_angular_vel=angular[0],
            max_angular_vel=angular[1],
            min_translational_vel=lateral[0],
            max_translational_vel=lateral[1],
        )

        # Carry over the discretization config from the agent_config YAML, then
        # resolve it immediately using the robot's built-in discrete action list.
        discretization_cfg = config.agent_config.discretization
        if discretization_cfg is not None and action_space.discrete_actions is None:
            action_space = action_space.model_copy(update={"discretization": discretization_cfg})
            action_space = action_space.resolve_discretization(robot_discrete_actions=robot_desc.actions.discrete if robot_desc.actions is not None else None)
        if arm_spaces or gripper_spaces:
            action_space = CompositeActionSpace(action_spaces=[action_space, *arm_spaces, *gripper_spaces])
    else:
        if isinstance(config.agent_config.action_space, (DifferentialDriveActionSpace, OmnidirectionalActionSpace)) or config.agent_config.discretization is not None:
            raise ValueError(f"{robot_desc.path}: mobile.drive is false, agent_config.action_space and discretization only apply to a base that drives")
        if not arm_spaces and not gripper_spaces:
            raise ValueError(f"{robot_desc.path}: mobile.drive is false and the robot has neither an arm nor a gripper to act with")
        action_space = CompositeActionSpace(action_spaces=[*arm_spaces, *gripper_spaces])

    laser = robot_desc.laser
    if laser is not None:
        parameter_update.update(
            laser_num_beams=laser.num_beams,
            laser_angle_min=laser.angle.min,
            laser_angle_increment=laser.angle.increment,
            laser_max_range=laser.range,
        )
    elif robot_desc.drive:
        raise ValueError(f"{robot_desc.path}: caps.yaml mobile needs a laser to size the policy's scan observation")

    if arm_spaces:
        arm = arm_spaces[0]
        parameter_update.update(
            arm_joint_names=list(arm.joint_names),
            arm_position_limits=list(arm.position_limits),
            arm_velocity_limits=list(arm.velocity_limits),
        )
        max_reach = workspace_diagonal(arm_specs[0])
        if max_reach is not None:
            parameter_update["max_reach"] = max_reach
    if gripper_spaces:
        gripper = gripper_spaces[0]
        parameter_update.update(
            gripper_positions=dict(gripper.positions),
            gripper_max_effort=gripper.max_effort,
        )
    parameters = config.agent_config.parameters.model_copy(update=parameter_update)

    update: dict[str, object] = {"robot": robot_cfg.robot_model, "action_space": action_space, "parameters": parameters}
    if not config.resume:
        update["observation_encodings"] = SpaceFactory.current_encodings()
    config.agent_config = config.agent_config.model_copy(update=update)


@dataclass
class TrainingArguments:
    """Arguments for training."""

    def to_dict(self) -> dict:
        return self.__dict__


class ArenaTrainer[EnvironmentType: ClosableEnvironment](ABC):
    """
    Abstract base class for reinforcement learning trainers in the Arena-Rosnav framework.

    ArenaTrainer handles the setup, training, and management of RL agents and their environments.
    It uses a hook-based system to manage the training workflow and provides a structured approach
    to implementing different RL frameworks.

    Attributes:
        __framework (SupportedRLFrameworks): The RL framework being used (e.g., SB3, RLlib).
        config_cls (TrainingCfg): Configuration settings for the training process.
        paths (PathDictionary): Dictionary containing paths for model saving, logging, etc.
        agent (RL_Agent): The reinforcement learning agent being trained.
        environment (EnvironmentType): The training environment for the agent.
        hook_manager (HookManager): Manager for registering and executing hooks at various training stages.

    Methods:
        train: Executes the training process for the RL agent.
        save: Saves the trained model to a specified checkpoint.
        close: Cleans up resources and exits gracefully.

    The class uses a hook system through the @bind_hooks decorator to allow for
    custom callbacks at different stages of the training process.

    Implementing classes must provide concrete implementations for:
    - _setup_agent: Initialize the RL agent
    - _setup_environment: Create the training environment
    - _setup_monitoring: Set up monitoring and logging tools
    """

    _framework: SupportedRLFrameworks
    _config_type: type[arena_cfg.ArenaBaseCfg]

    config: arena_cfg.TrainingCfg
    paths: PathDictionary

    agent: RL_Agent
    environment: EnvironmentType

    hook_manager: HookManager = HookManager()

    @bind_hooks(before_stage=TrainingHookStages.ON_INIT)
    def __init__(
        self,
        config: arena_cfg.TrainingCfg,
        namespace_fn: Callable[[int], str] | None = None,
    ) -> None:
        """
        Initializes the ArenaTrainer with the given configuration.

        Args:
            config (TrainingCfg): The configuration object for training.
        """
        if namespace_fn is None:
            raise ValueError("namespace_fn is required")
        self._validate_config(config)
        self.config = config
        self.__resume = config.resume
        self.namespace_fn = namespace_fn

        self._setup_supervisor_node()

        self._register_default_hooks()
        self._register_framework_specific_hooks()
        self._setup_trainer()

    def _validate_config(self, config: arena_cfg.TrainingCfg) -> None:
        if not isinstance(config.arena_cfg, self._config_type):
            raise TypeError(f"Invalid configuration type: {type(config.arena_cfg)} for {self._framework}. Expected one of: {self._config_type}")

    def _setup_supervisor_node(self):
        domains = lane_domains(self.config.arena_cfg.general)
        self._supervisor_node = LaneSupervisorNode(node_name="Arena_Trainer", lanes=dict(zip(self.env_nodes, domains, strict=True))) if domains else SupervisorNode(node_name="Arena_Trainer")
        self._supervisor_node.start_spinning()

    @bind_hooks(
        before_stage=TrainingHookStages.BEFORE_SETUP,
        after_stage=TrainingHookStages.AFTER_SETUP,
    )
    def _setup_trainer(self) -> None:
        """
        Sets up the trainer by sequentially executing the following setup steps:
        1. Sets up simulation state container
        2. Sets up agent state container
        3. Sets up the agent
        4. Sets up the environment

        This method orchestrates the initialization process in a structured order
        to ensure all components are properly initialized before training.

        Returns:
            None
        """
        setup_steps = [
            ("_populate_agent_spec", self._populate_agent_spec),
            ("_setup_agent_parameters", self._setup_agent_parameters),
            ("setup_paths_dictionary", lambda: setup_paths_dictionary(self, self.is_debug_mode)),
            ("_write_config", lambda: self._write_config()),
            ("_setup_agent", self._setup_agent),
            ("_setup_environment", self._setup_environment),
        ]

        for name, step in setup_steps:
            t0 = time.monotonic()
            step()
            _init_log.debug("trainer step %s done in %.1fs", name, time.monotonic() - t0)

    @bind_hooks(
        before_stage=TrainingHookStages.BEFORE_TRAINING,
        after_stage=TrainingHookStages.AFTER_TRAINING,
    )
    def train(self, *args: object, **kwargs: object) -> None:
        """
        Execute the training process for the reinforcement learning agent.

        This method acts as a wrapper that calls the internal implementation
        of the training procedure through the `_train_impl` method.

        Args:
            *args: Variable length argument list to be passed to the training implementation.
            **kwargs: Arbitrary keyword arguments to be passed to the training implementation.

        Returns:
            None
        """
        with handle_interrupts():
            self._train_impl()

    def save(self, checkpoint: str, *args: object, **kwargs: object) -> None:
        """
        Save the model checkpoint.
        This method saves the model to the specified checkpoint path.
        Args:
            checkpoint (str): Path where the model checkpoint will be saved.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        Returns:
            None
        """
        self._save_model(checkpoint=checkpoint)

    @bind_hooks(before_stage=TrainingHookStages.ON_CLOSE)
    def close(self):
        self.environment.close()
        self._supervisor_node.stop_spinning()
        self._supervisor_node.destroy_node()

    def _register_default_hooks(self) -> None:
        """Register default hooks common across implementations."""
        default_hooks = {
            TrainingHookStages.BEFORE_SETUP: [
                lambda _: print_base_model(self.config),
            ],
            TrainingHookStages.AFTER_SETUP: [
                lambda _: self._set_resume_true(),
                # lambda _: self.simulation_state_container.distribute(),
            ],
            TrainingHookStages.BEFORE_TRAINING: [lambda _: self._setup_monitoring()],
        }

        for hook, callbacks in default_hooks.items():
            self.hook_manager.register(hook, callbacks)

    def _set_resume_true(self):
        """Set resume to True to make sure one can directly load and resume training."""
        self.config.resume = True

    def _write_config(self):
        """Write configuration to file if not in debug mode."""
        if not self.is_debug_mode:
            self.config.to_yaml(self.paths[Paths.Agent].path / "training_config.yaml")

    @bind_hooks(before_stage=TrainingHookStages.ON_SAVE)
    def _save_model(self, checkpoint: str) -> None:
        """Save the trained model."""
        if not self.is_debug_mode:
            directory = self.paths[Paths.Agent].path
            print(f"Saving {checkpoint} to {directory}, Ctrl-C again quits without it.", flush=True)
            self.agent.model.save(dirpath=directory, file_name=checkpoint)
            print(f"Saved {checkpoint}.", flush=True)

    @abstractmethod
    def _register_framework_specific_hooks(self) -> None:
        """Register hooks that are specific to the framework."""

    def _train_impl(self, *args: object, **kwargs: object) -> None:
        """Implementation of training logic."""
        self.agent.model.train()
        self._save_model(checkpoint="last_model")

    def _setup_agent_parameters(self, *args: object, **kwargs: object) -> None:
        """Store the fully-populated AgentParameters on the trainer."""
        self.agent_parameters = self.config.agent_config.parameters

    def _populate_agent_spec(self) -> None:
        populate_agent_spec(self.config)

    @abstractmethod
    def _setup_agent(self, *args: object, **kwargs: object) -> None:
        """Initialize the RL agent."""
        raise NotImplementedError()

    @abstractmethod
    def _setup_environment(self, *args: object, **kwargs: object) -> None:
        """Setup training Gym environment."""
        raise NotImplementedError()

    @abstractmethod
    def _setup_monitoring(self, *args: object, **kwargs: object) -> None:
        """Setup monitoring tools."""
        raise NotImplementedError()

    @property
    def is_debug_mode(self) -> bool:
        return bool(self.node.get_parameter_or("debug_mode", Parameter("debug_mode", value=False)).value)

    @property
    def is_resume(self) -> bool:
        return self.__resume

    @property
    def env_nodes(self) -> list[str]:
        """Fully qualified env node names of the spawned envs."""
        return [f"/{self.namespace_fn(i).lstrip('/')}" for i in range(self.config.arena_cfg.general.n_envs)]

    @property
    def node(self) -> SupervisorNode:
        """Return the supervisor node for this trainer."""
        return self._supervisor_node
