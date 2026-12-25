import contextlib
import itertools
import json
import os
import posixpath
import threading
import time
from abc import ABC
from typing import Any, cast

import gymnasium
import numpy as np
import rclpy
import rclpy.callback_groups
import rclpy.parameter
import rclpy.qos
import rclpy.time
from arena_rclpy_mixins.params import Param, Range, declare
from arena_runtime_msgs.msg import EpisodeRecord, LockstepChannel, LockstepRegistration, RobotFleet
from arena_runtime_msgs.srv import LifecycleHold as LifecycleHoldSrv
from arena_runtime_msgs.srv import LockstepAdvance, LockstepRegister, LockstepStart, ResetEpisode
from control_msgs.action import ParallelGripperCommand
from geometry_msgs.msg import Twist
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.client import Client
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.publisher import Publisher
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future
from rosnav_rl.cfg.action_spaces import CompositeActionSpace, GripperActionSpace, ManipulatorActionSpace
from rosnav_rl.cfg.parameters import AgentParameters
from rosnav_rl.observations import DONE_REASONS
from rosnav_rl.observations.factory.factory import (
    create_observation_manager_from_config,
    set_grasp_frames,
    set_object_pose_frames,
    set_pedestrians_topic,
    set_robot_pose_frames,
)
from rosnav_rl.reward.reward_function import RewardFunction
from rosnav_rl.reward.reward_units.reward_units import RewardCollision
from rosnav_rl.spaces import BaseSpaceManager
from rosnav_rl.utils.logging import flush_errors_decorator
from rosnav_rl.utils.rostopic import Namespace
from rosnav_rl.utils.type_aliases import DecodedAction, EncodedObservationDict, ObservationDict
from rosnav_rl.utils.yaml_io import load_yaml
from trajectory_msgs.msg import JointTrajectory

from arena_training.arena_rosnav_rl.cfg.arena_cfg.robot import RobotCfg
from arena_training.arena_rosnav_rl.node import ManipulationTargetRelay, SupervisorNode
from arena_training.arena_rosnav_rl.utils.constants import GRACE_STEPS
from arena_training.arena_rosnav_rl.utils.envs import (
    determine_termination,
    get_gripper_command,
    get_joint_trajectory_from_action,
    get_twist_from_action,
    joint_target_from_velocity,
    set_laser_topic,
    stow_duration,
    without_laser,
)
from arena_training.arena_rosnav_rl.utils.frames import RobotFrames
from arena_training.arena_rosnav_rl.utils.type_alias.observation import InformationDict

_LOCKSTEP = "/arena/sim_lifecycle/lockstep"
_GATE_WARMUP_STEPS = 20
_RESET_PUBLISH_WAIT_S = 1.0
_TF_NAMESPACE_TIMEOUT_S = 30.0
_GATE_MIN_STAMPS = 5
_GATE_PERIOD_MARGIN = 1.5
_GRIPPER_WAIT_LOG_PERIOD = 10.0


def call_sync[ResponseT](client: Client, request: object, response_type: type[ResponseT], timeout: float | None, name: str) -> ResponseT | None:
    """One blocking service call, None when no response arrives within `timeout`."""
    completion_event = threading.Event()
    result_container: dict[str, object] = {"result": None, "exception": None}

    def done_callback(future: Future):
        try:
            result_container["result"] = future.result()
        except Exception as e:
            result_container["exception"] = e
        finally:
            completion_event.set()

    future = client.call_async(request)
    future.add_done_callback(done_callback)
    if not completion_event.wait(timeout=timeout):
        future.cancel()
        return None
    if result_container["exception"] is not None:
        raise RuntimeError(f"{name} failed: {result_container['exception']}")
    result = result_container["result"]
    assert isinstance(result, response_type)
    return result


def env_tf_namespace(env_node: str, timeout: float) -> str:
    """The env node's tf_namespace parameter, empty when the env's tf lives on the global /tf."""
    probe = rclpy.create_node(f"{env_node.strip('/').replace('/', '_')}_tf_probe")
    try:
        client = probe.create_client(GetParameters, f"{env_node}/get_parameters")
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"{env_node}/get_parameters not available after {timeout}s")
        future = client.call_async(GetParameters.Request(names=["tf_namespace"]))
        rclpy.spin_until_future_complete(probe, future, timeout_sec=timeout)
        response = future.result()
        if response is None or not response.values:
            raise RuntimeError(f"{env_node} did not answer its tf_namespace within {timeout}s")
        return response.values[0].string_value
    finally:
        probe.destroy_node()


def tf_remap_args(tf_namespace: str) -> list[str]:
    """ROS arguments that move /tf and /tf_static under tf_namespace, none for the global topics."""
    if not tf_namespace:
        return []
    return ["--ros-args", *(arg for topic in ("/tf", "/tf_static") for arg in ("-r", f"{topic}:={tf_namespace}{topic}"))]


def start_driven_lockstep(client: Client, timeout: float, attempts: int = 3) -> None:
    """Starts the runtime's driven lockstep run, re-sending a start whose response was lost, which a running driven run answers without a restart."""
    for _ in range(attempts):
        response = call_sync(client, LockstepStart.Request(target_rtf=0.0, ungated=False, driven=True), LockstepStart.Response, timeout, "lockstep/start")
        if response is None:
            continue
        if not response.success:
            raise RuntimeError(f"lockstep/start refused: {response.error_msg}")
        return
    raise RuntimeError(f"lockstep/start timed out {attempts} times after {timeout}s each")


def wait_for_action_server(client: ActionClient, timeout: float | None, logger: RcutilsLogger, name: str) -> None:
    """Waits for the action server up to `timeout` seconds (None waits forever), warning every `_GRIPPER_WAIT_LOG_PERIOD` seconds, and raises at the deadline."""
    start = time.monotonic()
    while True:
        waited = time.monotonic() - start
        period = _GRIPPER_WAIT_LOG_PERIOD if timeout is None else min(_GRIPPER_WAIT_LOG_PERIOD, max(timeout - waited, 0.0))
        if client.wait_for_server(timeout_sec=period):
            if waited >= _GRIPPER_WAIT_LOG_PERIOD:
                logger.warning(f"{name} is up after {time.monotonic() - start:.1f} s")
            return
        waited = time.monotonic() - start
        if timeout is not None and waited >= timeout:
            raise RuntimeError(f"{name} not available after {waited:.1f} s")
        logger.warning(f"{name} not available after {waited:.1f} s, still waiting")


def gate_period(stamps: list[float], floor: float) -> float | None:
    """Gate period of a stream from its distinct stamps: the median gap with margin, at least `floor`, None for too few stamps."""
    gaps = sorted(b - a for a, b in itertools.pairwise(stamps) if b > a)
    if len(gaps) + 1 < _GATE_MIN_STAMPS:
        return None
    return max(_GATE_PERIOD_MARGIN * gaps[len(gaps) // 2], floor)


def goal_tolerance(record: EpisodeRecord, robot: str) -> float | None:
    """Tolerance radius of the robot's first goto phase in the episode record, None without one."""
    phases = json.loads(record.phases or "{}").get(robot, {}).get("phases", [])
    return next((float(phase["tolerance_radius"]) for phase in phases if "tolerance_radius" in phase), None)


def suppress_grace_collision(steps: int, reward: float, done: bool, info: InformationDict, reward_function: RewardFunction) -> tuple[float, bool]:
    """Undoes a collision in the first `GRACE_STEPS` steps of an episode: no termination, no latch, no penalty."""
    reason = info.get("done_reason")
    if steps > GRACE_STEPS or not done or not (reason == DONE_REASONS.COLLISION or str(reason) == str(DONE_REASONS.COLLISION)):
        return reward, done
    info.clear()
    for unit in reward_function.reward_units:
        if isinstance(unit, RewardCollision):
            unit._collision_latched = False
            reward -= reward_function.state.reward_overview.pop(type(unit).__name__, 0.0)
    return reward, False


class ArenaBaseEnv(ABC, gymnasium.Env):
    """Abstract base class for Arena reinforcement learning environments.

    This class provides a foundational structure for creating Gymnasium-compliant
    environments that interact with a ROS2-based simulation.  It handles
    observation collection, reward computation, and episode management.

    In **train_mode** (default) the environment publishes velocity commands
    directly to the ``cmd_vel`` topic, completely bypassing the nav2
    controller_server.  This decouples the RL training loop from the nav2
    planning/control pipeline so that planner failures, ``follow_path``
    aborts, or bt_navigator restarts never stall training.

    Attributes:
        node (SupervisorNode): The ROS2 node used for communication.
        env_ns (Namespace): The env's arena_env_node namespace (lifecycle/state).
        robot_ns (Namespace): The robot's namespace (cmd_vel, sensor topics). Set by `_resolve_robot`.
        action_space (gymnasium.spaces.Space): The action space, defined by the space manager.
        observation_space (gymnasium.spaces.Space): The observation space, defined by the space manager.
        is_train_mode (bool): Flag indicating if the environment is in training mode.
        observation_collector (ObservationManager): Manages the collection of observations.
        metadata (dict): Standard Gymnasium metadata.
    """

    metadata = {"render_modes": ["human"]}

    _TIMEOUT_PARAMS = (
        Param[float]("reset_task_timeout", 30.0, "Seconds to wait for the reset task service (negative = no limit)."),
        Param[float]("service_wait_timeout", 30.0, "Seconds to wait for a runtime service to appear (negative = no limit)."),
        Param[float]("episode_wait_timeout", 60.0, "Seconds to wait for the next episode to start (negative = no limit)."),
        Param[float]("fleet_wait_timeout", 60.0, "Seconds to wait for the robot fleet to be published (negative = no limit)."),
        Param[float]("gripper_wait_timeout", 120.0, "Seconds a reset waits for each gripper action server (negative = no limit)."),
    )

    def __init__(
        self,
        ns: str | Namespace,
        space_manager: BaseSpaceManager | dict[str, Any],
        reward_function: RewardFunction | dict[str, Any],
        node: SupervisorNode | None = None,
        simulation_state_container: AgentParameters | None = None,
        max_steps_per_episode: int = 100,
        init_by_call: bool = False,
        wait_for_obs: bool = False,
        obs_unit_kwargs: dict[str, Any] | None = None,
        train_mode: bool = True,
        observations_config: str | None = None,
        lockstep: bool = False,
        lockstep_step_seconds: float = 0.0999,
        robot_cfg: RobotCfg | None = None,
        *args: object,
        **kwargs: object,
    ):
        """Initializes the ArenaBaseEnv.

        Args:
            node (SupervisorNode): The ROS2 node instance.
            ns (Union[str, Namespace]): The namespace for ROS2 topics and services.
            space_manager (Union[BaseSpaceManager, Dict[str, Any]]): An instance or configuration
                dict for a class that defines the action and observation spaces.
            reward_function (Union[RewardFunction, Dict[str, Any]]): An instance or configuration
                dict for a class that calculates the reward.
            simulation_state_container (Optional[AgentParameters]): A container for sharing
                state data across different components. Defaults to None.
            max_steps_per_episode (int): The maximum number of steps before an episode is
                truncated. Defaults to 100.
            init_by_call (bool): If True, ROS-dependent components are not initialized in the
                constructor but must be initialized by a manual call to `_initialize_environment()`.
                Defaults to False.
            wait_for_obs (bool): If True, the ObservationManager will wait for all observation
                sources to publish at least once before proceeding. Defaults to False.
            obs_unit_kwargs (Optional[Dict[str, Any]]): A dictionary of keyword arguments to be
                passed to the constructors of individual observation units. Defaults to None.
            observations_config (Optional[str]): Path to the observations YAML config file.
                If None, uses the default bundled config.
            lockstep (bool): Default of the `lockstep` node parameter. Defaults to False.
            lockstep_step_seconds (float): Default of the `lockstep_step_seconds` node parameter.
                Defaults to 0.0999.
            robot_cfg (Optional[RobotCfg]): The robot with its parts. If None, the fleet's robot model with default parts.
        """
        super().__init__()
        self._node = node
        self._owns_node = False
        self.env_ns = Namespace(ns) if isinstance(ns, str) else ns

        self._is_train_mode = train_mode
        if self.is_train_mode and reward_function is None:
            raise ValueError("A reward function is required for training mode.")

        self._initialize_agent_components(space_manager, reward_function)
        self.__agent_parameters = simulation_state_container

        self._last_step_time = None
        self._default_dt = 0.0999
        self._traj_min_dt: float = 1e-3
        self._traj_max_dt: float = 0.5
        self._measured_positions: dict[str, np.ndarray] = {}
        self._last_arm_targets: dict[str, np.ndarray] = {}

        self._obs_unit_kwargs = obs_unit_kwargs or {}
        self.__wait_for_obs = wait_for_obs
        self.__observations_config_path = observations_config
        self._robot_cfg = robot_cfg

        self._steps_curr_episode = 0
        self._episode_reward_terms: dict[str, float] = {}
        self._episode = 0
        self._max_steps_per_episode = max_steps_per_episode
        self.__is_first_step = True

        # ROS interfaces (initialised in _initialize_environment)
        self._reset_task_srv = None
        self._pause_srv = None
        self._cmd_vel_pub = None
        self._joint_trajectory_pubs: dict[str, Publisher] = {}
        self._gripper_action_clients: dict[str, ActionClient] = {}
        self._target_relay: ManipulationTargetRelay | None = None
        self._episode_state_sub = None
        self._latest_episode: EpisodeRecord | None = None
        self._episode_event = threading.Event()
        self._fleet_sub = None
        self._latest_fleet: RobotFleet | None = None
        self._fleet_event = threading.Event()
        self.robot_ns: Namespace | None = None
        self.frames: RobotFrames | None = None
        # Set on first step(); reset() blocks here so we don't fire a fresh
        # task_generator reset until the model has cleared its first inference.
        self._ready_event = threading.Event()
        self._first_reset_done = False
        # Lazy-pause: pause(True) only takes effect if inference exceeds threshold.
        self._pause_pending_timer: threading.Timer | None = None
        self._pause_pending_token: object = None
        self._pause_lock = threading.Lock()
        self._pause_lazy_threshold: float = 1.5
        # Lockstep: gym-exact stepping through the runtime's driven lockstep run, lazy pause stays idle while on.
        self._lockstep: bool = lockstep
        self._lockstep_step_seconds: float = lockstep_step_seconds
        self._advance_srv: Client | None = None
        self._register_srv: Client | None = None
        self._gate_steps = 0
        self._gate_stamps: dict[str, list[float]] = {}
        self._gates_registered = False
        self._action_applied: bool = False
        self._initialized = False

        if not init_by_call:
            self._initialize_environment()

    @property
    def node(self) -> SupervisorNode:
        if self._node is None:
            raise RuntimeError("Environment node is not initialized, call _initialize_environment() first.")
        return self._node

    def _initialize_environment(self):
        """Initializes ROS-dependent components and the observation manager."""
        if self._initialized:
            return  # Already initialized

        if self._node is None:
            if not rclpy.ok():
                # Initialize ROS in worker process (e.g. Parallel daemon subprocess)
                rclpy.init(signal_handler_options=SignalHandlerOptions.SIGINT)  # pyright: ignore[reportAttributeAccessIssue]
            env_node_name = f"{self.env_ns.to_string()}_env".replace("/", "_")
            self._node = SupervisorNode(node_name=env_node_name, cli_args=tf_remap_args(env_tf_namespace(self.env_ns.to_string(), _TF_NAMESPACE_TIMEOUT_S)))
            self._owns_node = True
            self._node.set_parameters([rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
            self._node.start_spinning()

        self._declare_timeout_params()
        self._declare_lockstep_params()

        self._setup_fleet_subscription()
        self._resolve_robot()

        if self.is_train_mode:
            self._setup_ros_services()

        self._setup_observation_manager()
        self._initialized = True

    def _setup_fleet_subscription(self) -> None:
        robots_topic = (self.env_ns / "state" / "robots").to_string()
        self._fleet_sub = self.node.create_subscription(
            RobotFleet,
            robots_topic,
            self._on_fleet,
            qos_profile=rclpy.qos.QoSProfile(
                depth=1,
                durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )

    def _on_fleet(self, msg: RobotFleet) -> None:
        self._latest_fleet = msg
        self._fleet_event.set()

    def _resolve_robot(self) -> None:
        robots_topic = (self.env_ns / "state" / "robots").to_string()
        if not self._fleet_event.wait(timeout=self._timeout_param("fleet_wait_timeout")):
            raise RuntimeError(f"No robots fleet snapshot on '{robots_topic}'; task_generator did not publish state/robots.")
        assert self._latest_fleet is not None
        if not self._latest_fleet.robots:
            raise RuntimeError(f"Robots fleet on '{robots_topic}' is empty; training requires at least one robot.")

        robot = self._latest_fleet.robots[0].descriptor
        self._robot_name = robot.name
        if self._robot_cfg is None:
            self._robot_cfg = RobotCfg(robot_model=robot.model)

        assert self._robot_cfg.view is not None

        self.robot_ns = Namespace(robot.ns)
        self.frames = RobotFrames.from_descriptor(robot)

    def _setup_ros_services(self):
        """Creates ROS2 services and clients required for training."""
        task_srv_name = (self.env_ns / "lifecycle/reset_episode").to_string()
        self._reset_task_srv = self.node.create_client(
            ResetEpisode,
            task_srv_name,
            callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup(),
        )

        service_wait = self._timeout_param("service_wait_timeout")
        if not self._reset_task_srv.wait_for_service(timeout_sec=service_wait):
            self.node.get_logger().warning(f"Service '{task_srv_name}' not available. Ensure the simulation and task_generator are running.")

        pause_srv_name = "/arena/sim_lifecycle/hold"
        self._pause_srv = self.node.create_client(
            LifecycleHoldSrv,
            pause_srv_name,
            callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup(),
        )
        if not self._pause_srv.wait_for_service(timeout_sec=10.0):
            self.node.get_logger().warning(f"Service '{pause_srv_name}' not available after 10s. Simulation pause/unpause will be disabled.")
            self._pause_srv = None

        if self._lockstep:
            start_srv = self.node.create_client(LockstepStart, f"{_LOCKSTEP}/start", callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup())
            self._advance_srv = self.node.create_client(LockstepAdvance, f"{_LOCKSTEP}/advance", callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup())
            self._register_srv = self.node.create_client(LockstepRegister, f"{_LOCKSTEP}/register", callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup())
            for client in (start_srv, self._advance_srv, self._register_srv):
                if not client.wait_for_service(timeout_sec=10.0):
                    raise RuntimeError(f"Service '{client.srv_name}' not available after 10s; lockstep mode cannot function.")
            start_driven_lockstep(start_srv, 10.0)
            start_srv.destroy()

        # Direct cmd_vel publisher, the sole source of velocity commands
        # during training.  Completely bypasses the nav2 controller_server.
        assert self.robot_ns is not None
        cmd_vel_topic = self.robot_ns("cmd_vel").to_string()
        self._cmd_vel_pub = self.node.create_publisher(Twist, cmd_vel_topic, 10)
        self.node.get_logger().info(f"Created direct cmd_vel publisher at: {cmd_vel_topic}")

        for arm in self._arm_specs():
            joint_trajectory_topic = self.robot_ns(f"{arm.controller}/joint_trajectory").to_string()
            self._joint_trajectory_pubs[arm.controller] = self.node.create_publisher(JointTrajectory, joint_trajectory_topic, 10)
            self.node.get_logger().info(f"Created direct JointTrajectory publisher at: {joint_trajectory_topic}")

        for gripper in self._gripper_specs():
            gripper_cmd_topic = self.robot_ns(f"{gripper.controller}/gripper_cmd").to_string()
            self._gripper_action_clients[gripper.controller] = ActionClient(self.node, ParallelGripperCommand, gripper_cmd_topic)
            self.node.get_logger().info(f"Created ParallelGripperCommand action client at: {gripper_cmd_topic}")

        # Episode-state feed from task_generator (TRANSIENT_LOCAL).
        episode_topic = (self.env_ns / "state" / "episode").to_string()
        self._episode_state_sub = self.node.create_subscription(
            EpisodeRecord,
            episode_topic,
            self._on_episode_state,
            qos_profile=rclpy.qos.QoSProfile(
                depth=1,
                durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            ),
            callback_group=rclpy.callback_groups.MutuallyExclusiveCallbackGroup(),
        )

    def _declare_timeout_params(self) -> None:
        self._timeouts = {param.name: declare(self.node, param) for param in self._TIMEOUT_PARAMS}

    def _declare_lockstep_params(self) -> None:
        self._lockstep = declare(self.node, Param[bool]("lockstep", self._lockstep, "Hold the sim between gym steps and advance it by lockstep_step_seconds per step.")).value
        self._lockstep_step_seconds = declare(self.node, Param[float]("lockstep_step_seconds", self._lockstep_step_seconds, "Sim seconds one gym step advances in lockstep.", constraint=Range(lo=0.0, lo_open=True))).value

    def _timeout_param(self, name: str) -> float | None:
        """Read a timeout ROS param. Negative sentinel means infinite (None)."""
        val = self._timeouts[name].value
        return None if val < 0 else val

    def _setup_observation_manager(self):
        """Configures and initializes the ObservationManager."""
        import importlib.resources

        # Use configured path, or fall back to bundled default
        obs_config_path = self.__observations_config_path
        if obs_config_path is None:
            obs_config_path = str(importlib.resources.files("rosnav_rl") / "observations" / "observations.yaml")

        config = load_yaml(obs_config_path)

        assert self.frames is not None
        assert self.robot_ns is not None
        set_robot_pose_frames(config, *posixpath.split(self.frames.base))

        if self._arm_specs():
            self._target_relay = ManipulationTargetRelay(self.node, self.robot_ns)

        if self._gripper_specs():
            set_grasp_frames(config, self.frames.robot)

        set_object_pose_frames(config, self.frames.env, self.frames.robot)

        set_pedestrians_topic(config, self.robot_ns.to_string())
        assert self._robot_cfg is not None
        assert self._robot_cfg.robot_description is not None
        if self._robot_cfg.laser_topic is None and not self._robot_cfg.robot_description.drive:
            config = without_laser(config)
        set_laser_topic(config, self._robot_cfg.laser_topic)

        # Create the observation manager from the configuration
        self.observation_collector = create_observation_manager_from_config(
            config=config,
            node=self.node,
            ns=self.robot_ns.to_string(),
            simulation_state_container=self.__agent_parameters,
            wait_for_obs=self.__wait_for_obs,  # Wait for topics to be available
        )

    @property
    def action_space(self) -> gymnasium.spaces.Space:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._model_space_manager.action_space

    @property
    def observation_space(self) -> gymnasium.spaces.Space:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._model_space_manager.observation_space

    @property
    def agent_parameters(self) -> AgentParameters:
        assert self.__agent_parameters is not None
        return self.__agent_parameters

    @property
    def is_train_mode(self) -> bool:
        return self._is_train_mode

    @property
    def lockstep(self) -> bool:
        return self._lockstep

    def _initialize_agent_components(
        self,
        space_manager: BaseSpaceManager | dict[str, Any],
        reward_function: RewardFunction | dict[str, Any],
    ):
        """Initializes space manager and reward function from instances or dicts."""
        self._model_space_manager = BaseSpaceManager(**space_manager) if isinstance(space_manager, dict) else space_manager
        self._reward_function = RewardFunction(**reward_function) if isinstance(reward_function, dict) else reward_function

        assert isinstance(self._model_space_manager, BaseSpaceManager)
        assert isinstance(self._reward_function, RewardFunction)

    def _decode_split_action(self, action: np.ndarray) -> list[DecodedAction]:
        """Decode action into its sub-spaces and their commands."""
        return self._model_space_manager.decode_split_action(action)

    def _arm_specs(self) -> list[ManipulatorActionSpace]:
        """The arm sub-spaces of the action space."""
        spec = self._model_space_manager.action_space_manager.spec
        specs = spec.action_spaces if isinstance(spec, CompositeActionSpace) else [spec]
        return [s for s in specs if isinstance(s, ManipulatorActionSpace)]

    def _stow_seconds(self, arm: ManipulatorActionSpace) -> float:
        """Seconds a stow trajectory of *arm* takes within its joint velocity limits."""
        assert self._robot_cfg is not None
        assert self._robot_cfg.effective_caps is not None
        assert arm.stow_positions is not None
        caps = (self._robot_cfg.effective_caps.arm or {}).values()
        joint_limits = next((caps_arm.joint_limits for caps_arm in caps if caps_arm.controller == arm.controller), {})
        return stow_duration(arm.joint_names, arm.stow_positions, arm.position_limits, joint_limits)

    def _gripper_specs(self) -> list[GripperActionSpace]:
        """The gripper sub-spaces of the action space."""
        spec = self._model_space_manager.action_space_manager.spec
        specs = spec.action_spaces if isinstance(spec, CompositeActionSpace) else [spec]
        return [s for s in specs if isinstance(s, GripperActionSpace)]

    def _encode_observation(self, observation: ObservationDict) -> EncodedObservationDict:
        """Encodes the given observation using the model space encoder."""
        return cast(EncodedObservationDict, self._model_space_manager.encode_observation(observation))

    def _get_dt(self) -> float:
        """Returns the fixed lockstep duration or dynamically calculates elapsed time."""
        now = self.node.sim_time
        if self.lockstep:
            self._last_step_time = now
            return self._lockstep_step_seconds

        if self._last_step_time is None:
            dt = self._default_dt
        else:
            dt = (now - self._last_step_time).to_seconds()
            dt = min(max(dt, self._traj_min_dt), self._traj_max_dt)

        self._last_step_time = now
        return dt

    def _cache_arm_state(self, obs_dict: dict[str, Any]) -> None:
        joint_states = obs_dict.get("joint_states")
        if not isinstance(joint_states, dict):
            return
        for arm in self._arm_specs():
            try:
                self._measured_positions[arm.controller] = np.asarray([float(joint_states[n]["position"]) for n in arm.joint_names], dtype=np.float32)
            except (KeyError, TypeError):
                continue

    def _publish_arm_action(self, spec: ManipulatorActionSpace, velocity: np.ndarray, dt: float):
        measured = self._measured_positions.get(spec.controller)
        last_targets = self._last_arm_targets.get(spec.controller)
        target = joint_target_from_velocity(spec, velocity, measured, last_targets, dt)
        if target is None:
            return
        self._last_arm_targets[spec.controller] = target
        self._joint_trajectory_pubs[spec.controller].publish(get_joint_trajectory_from_action(target, spec.joint_names, dt))

    @flush_errors_decorator
    def step(self, action: np.ndarray) -> tuple[EncodedObservationDict, float, bool, bool, InformationDict]:
        """
        Processes a single step in the environment.

        1. Decodes the action provided by the RL agent.
        2. Publishes the velocity command directly to ``cmd_vel``.
        3. Collects the new observation from the simulation.
        4. Calculates the reward and determines if the episode has terminated.
        5. Returns the standard Gymnasium step tuple.
        """
        if self._action_applied:
            self._action_applied = False
        else:
            self._publish_action(action)
            if self._lockstep:
                self.step_sim()
        return self._observe()

    def apply_action(self, action: np.ndarray) -> None:
        """Publishes the action ahead of a shared sim step, the next step() only observes."""
        self._publish_action(action)
        self._action_applied = True

    def _publish_action(self, action: np.ndarray) -> None:
        decoded_action = self._decode_split_action(action)

        # First step() means agent inference returned at least once: model is loaded.
        if not self._ready_event.is_set():
            self._ready_event.set()

        dt = self._get_dt() if self._joint_trajectory_pubs else 0.0
        for spec, decoded in decoded_action:
            if isinstance(spec, ManipulatorActionSpace):
                self._publish_arm_action(spec, decoded, dt)
            elif isinstance(spec, GripperActionSpace):
                client = self._gripper_action_clients[spec.controller]
                if client.server_is_ready():
                    client.send_goal_async(get_gripper_command(spec.joint, float(decoded[0]), spec.max_effort))
                else:
                    self.node.get_logger().warning(f"[{self.env_ns.to_string()}] {spec.controller}/gripper_cmd is not ready, gripper command dropped", throttle_duration_sec=5.0)
            elif spec.type in ("differential_drive", "omnidirectional"):
                # Publish velocity command directly, no nav2 controller dependency.
                assert self._cmd_vel_pub is not None
                self._cmd_vel_pub.publish(get_twist_from_action(decoded))

    def step_sim(self) -> None:
        """Advances the driven lockstep run by one step, returning once its gates cover the new sim time."""
        assert self._advance_srv is not None
        response = call_sync(self._advance_srv, LockstepAdvance.Request(seconds=self._lockstep_step_seconds), LockstepAdvance.Response, self._timeout_param("service_wait_timeout"), "lockstep/advance")
        if response is None:
            raise RuntimeError("lockstep/advance timed out")
        if not response.success:
            raise RuntimeError(f"lockstep/advance failed: {response.error_msg}")

    def _learn_gates(self) -> None:
        """Registers the stamped fresh-data observation streams as lockstep gates once a warmup has measured their periods."""
        if not self._lockstep or self._gates_registered:
            return
        types: dict[str, type] = {}
        for topic, (msg_type, stamp) in self.observation_collector.fresh_stamps().items():
            types[topic] = msg_type
            seen = self._gate_stamps.setdefault(topic, [])
            if stamp is not None and (not seen or stamp.nanoseconds / 1e9 != seen[-1]):
                seen.append(stamp.nanoseconds / 1e9)
        self._gate_steps += 1
        if self._gate_steps < _GATE_WARMUP_STEPS:
            return
        channels = []
        for topic, stamps in self._gate_stamps.items():
            period = gate_period(stamps, self._lockstep_step_seconds)
            if period is None:
                self.node.get_logger().warning(f"[{self.env_ns.to_string()}] {topic} published {len(stamps)} stamps in {_GATE_WARMUP_STEPS} steps, not gated")
                continue
            msg_type = types[topic]
            channels.append(LockstepChannel(name=f"obs{topic}", topic=topic, type=f"{msg_type.__module__.split('.')[0]}/msg/{msg_type.__name__}", period_s=period, hard=True))
        self._register_gates(channels)
        self._gates_registered = True
        self.node.get_logger().info(f"[{self.env_ns.to_string()}] lockstep gates on {', '.join(f'{ch.topic} ({ch.period_s:.3f}s)' for ch in channels) or 'no observation streams'}")

    def _register_gates(self, channels: list[LockstepChannel]) -> None:
        assert self._register_srv is not None
        registration = LockstepRegistration(caller=f"{self.env_ns.to_string().rstrip('/')}/train", env=self.env_ns.to_string(), channels=channels)
        response = call_sync(self._register_srv, LockstepRegister.Request(registration=registration), LockstepRegister.Response, 10.0, "lockstep/register")
        if response is None or not response.success:
            raise RuntimeError(f"lockstep/register failed: {'timeout' if response is None else response.error_msg}")

    def _observe(self) -> tuple[EncodedObservationDict, float, bool, bool, InformationDict]:
        self._learn_gates()
        try:
            obs_dict = self.observation_collector.get_observations(
                simulation_state_container=self.__agent_parameters,
                is_first=self.__is_first_step,
            )
        except RuntimeError as exc:
            # Sensor stall detected (e.g. GPU lidar stopped publishing).
            # os._exit bypasses Python cleanup so THIS worker process dies
            # immediately; the DreamerV3 multiprocessing pool restarts the
            # worker, which creates a fresh ArenaBaseEnv and respawns the
            # robot model in Gazebo, re-initialising the GPU lidar sensor.
            self.node.get_logger().fatal(f"[{self.env_ns.to_string()}] {exc}  Exiting worker to force respawn.")
            os._exit(1)

        self._cache_arm_state(obs_dict)

        reward, reward_info = self._reward_function.get_reward(
            obs_dict=obs_dict,
            simulation_state_container=self.agent_parameters,
        )

        self._steps_curr_episode += 1
        info, done = determine_termination(
            reward_info=reward_info,
            curr_steps=self._steps_curr_episode,
            max_steps=self._max_steps_per_episode,
        )

        tg = self._latest_episode
        if tg is not None and tg.outcome_state not in (EpisodeRecord.QUEUED, EpisodeRecord.RUNNING):
            done = True
            info["done_reason"] = tg.outcome_info or f"task_generator:{tg.outcome_state}"
            info["is_success"] = int(tg.outcome_state == EpisodeRecord.SUCCESS)
            info["episode_length"] = self._steps_curr_episode

        # Grace-period: suppress collision terminations on the first 3 steps of
        # an episode.  Gazebo pedestrian repositioning after reset has a 1-2 step
        # lag: the pedestrian that caused the previous collision may still occupy
        # the robot's collision zone for steps 1-3 (≈300 ms at 10 Hz) before
        # Gazebo fully processes the spawn/move command.  Data confirms 98% of
        # steps 2-5 collisions immediately follow a collision episode.
        # Use string comparison as a fallback because the task_generator may store
        # the collision reason as str(DONE_REASONS.COLLISION) rather than the enum.
        reward, done = suppress_grace_collision(self._steps_curr_episode, reward, done, info, self._reward_function)
        for term, value in self._reward_function.state.reward_overview.items():
            self._episode_reward_terms[term] = self._episode_reward_terms.get(term, 0.0) + value
        obs_dict["is_terminal"] = done
        self.__is_first_step = False

        if done:
            info["reward_terms"] = dict(self._episode_reward_terms)
            done_reason = info.get("done_reason", "unknown")
            is_success = info.get("is_success", False)
            episode_id = self._latest_episode.episode_id if self._latest_episode else self._episode
            msg = f"[{self.env_ns.to_string()}] Episode {episode_id} ended, reason: {done_reason}, steps: {self._steps_curr_episode}, reward: {reward:.3f}"
            if is_success:
                # Log world-frame goal position if available in the observation dict.
                goal = obs_dict.get("goal_pose")
                subgoal = obs_dict.get("subgoal_pose")
                robot = obs_dict.get("robot_pose")
                if goal is not None:
                    msg += f", goal: {goal}"
                if subgoal is not None:
                    msg += f", subgoal: {subgoal}"
                if robot is not None:
                    msg += f", robot: {robot}"
            self.node.get_logger().info(msg)

        return (
            self._encode_observation(obs_dict),
            reward,
            done,
            False,
            info,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[EncodedObservationDict, InformationDict]:
        """
        Resets the environment to its initial state and returns an initial observation.
        """
        # Ensure initialization has happened (for init_by_call=True case)
        if not self._initialized:
            self._initialize_environment()

        super().reset(seed=seed)

        # Stop the robot immediately.
        if self._cmd_vel_pub is not None:
            self._cmd_vel_pub.publish(Twist())

        self._measured_positions.clear()
        self._last_arm_targets.clear()

        for arm in self._arm_specs():
            if arm.stow_positions is not None and arm.controller in self._joint_trajectory_pubs:
                trajectory = get_joint_trajectory_from_action(np.asarray(arm.stow_positions), arm.joint_names, self._stow_seconds(arm))
                self._joint_trajectory_pubs[arm.controller].publish(trajectory)

        self._last_step_time = None

        try:
            steps_this_episode = self._steps_curr_episode
            self._steps_curr_episode = 0
            self._episode_reward_terms = {}
            self.__is_first_step = True
            since: dict[str, int] | None = None

            if not self._first_reset_done:
                # Managed mode: task_generator does not auto-spawn episode 1
                # on activate (auto_reset=false), drive the first reset here.
                self._first_reset_done = True
                self._before_task_reset()
                since = self.observation_collector.update_counts()
                self.reset_task()
                self._wait_for_new_episode(prev_id=0)
                self._after_task_reset()
                self._episode = self._latest_episode.episode_id if self._latest_episode is not None else 1
            elif self._latest_episode is not None and self._latest_episode.outcome_state in (EpisodeRecord.QUEUED, EpisodeRecord.RUNNING) and steps_this_episode == 0:
                # No-op fresh reset (e.g. simulate-loop's iter-1 double reset).
                pass
            else:
                # Hold off real resets until the model has finished its first
                # inference (compile pass), so the pause/unpause loop is reliable.
                if not self._ready_event.is_set():
                    self.node.get_logger().info(f"[{self.env_ns.to_string()}] Holding reset until model is loaded...")
                    if not self._ready_event.wait(timeout=120.0):
                        self.node.get_logger().warning("Ready signal timed out at 120 s, proceeding anyway.")

                prev_id = self._latest_episode.episode_id if self._latest_episode is not None else 0

                self.node.get_logger().info(f"[{self.env_ns.to_string()}] Resetting environment after episode {prev_id}...")

                self.pause(False)
                self._before_task_reset()
                since = self.observation_collector.update_counts()
                self.reset_task()
                self._wait_for_new_episode(prev_id)
                self._after_task_reset()
                self._episode = self._latest_episode.episode_id if self._latest_episode is not None else prev_id + 1

            self._open_grippers()
            self._reward_function.reset()
            self._model_space_manager.reset_spaces()

            if self._latest_episode is not None and not self._wait_for_episode_sensors(rclpy.time.Time.from_msg(self._latest_episode.start_time), since):
                self.node.get_logger().warning(f"[{self.env_ns.to_string()}] no sensor message from episode {self._latest_episode.episode_id} yet, the first observation may predate the reset")

            # Get the initial observation after reset.
            obs_dict = self.observation_collector.get_observations(is_terminal=False, is_first=True)
            obs_dict["is_first"] = True  # Indicate it's the first observation

            self._cache_arm_state(obs_dict)

        finally:
            pass

        info = {}
        return self._encode_observation(obs_dict), info

    def _wait_for_episode_sensors(self, start: rclpy.time.Time, since: dict[str, int] | None) -> bool:
        """Waits for every fresh-data sensor to deliver a message received after `since` and stamped at or after `start`, stepping a held lockstep sim once if none arrives."""
        timeout = self._timeout_param("service_wait_timeout")
        if not self._lockstep:
            return self.observation_collector.wait_for_stamp(start, timeout, since)
        if self.observation_collector.wait_for_stamp(start, _RESET_PUBLISH_WAIT_S, since):
            return True
        self.step_sim()
        return self.observation_collector.wait_for_stamp(start, timeout, since)

    def _open_grippers(self) -> None:
        """Waits for every gripper action server and sends it the open position."""
        for gripper in self._gripper_specs():
            client = self._gripper_action_clients[gripper.controller]
            wait_for_action_server(client, self._timeout_param("gripper_wait_timeout"), self.node.get_logger(), f"[{self.env_ns.to_string()}] gripper action server '{gripper.controller}/gripper_cmd'")
            client.send_goal_async(get_gripper_command(gripper.joint, gripper.positions["open"], gripper.max_effort))

    def close(self):
        """Cleans up ROS2 resources."""
        self.node.get_logger().info("Closing environment and shutting down ROS components.")

        self.observation_collector.shutdown()
        if self._gates_registered:
            with contextlib.suppress(RuntimeError):
                self._register_gates([])
        if self._cmd_vel_pub is not None:
            self.node.destroy_publisher(self._cmd_vel_pub)
        for client in self._gripper_action_clients.values():
            client.destroy()
        if self._target_relay is not None:
            self._target_relay.destroy()
        if self._reset_task_srv is not None:
            self._reset_task_srv.destroy()
        if self._pause_srv is not None:
            self._pause_srv.destroy()
        if self._advance_srv is not None:
            self._advance_srv.destroy()
        if self._register_srv is not None:
            self._register_srv.destroy()
        if self._episode_state_sub is not None:
            self.node.destroy_subscription(self._episode_state_sub)
        if self._owns_node:
            self.node.destroy_node()

    def pause(self, paused: bool) -> None:
        """Lazy pause/unpause: pause(True) only fires if inference takes longer
        than ``_pause_lazy_threshold``; pause(False) cancels any pending pause
        and unconditionally issues an unpause. Race-safe: a token is checked in
        the timer callback so a late-firing timer that lost the race against
        ``pause(False)`` does not send a stray PAUSE."""
        if self._lockstep or self._pause_srv is None:
            return
        with self._pause_lock:
            if self._pause_pending_timer is not None:
                self._pause_pending_timer.cancel()
                self._pause_pending_timer = None
            self._pause_pending_token = None
            if paused:
                token = object()
                self._pause_pending_token = token
                timer = threading.Timer(
                    self._pause_lazy_threshold,
                    self._maybe_fire_pause,
                    args=(token,),
                )
                timer.daemon = True
                self._pause_pending_timer = timer
                timer.start()
            else:
                self._fire_pause_request(False)

    def _maybe_fire_pause(self, token: object) -> None:
        with self._pause_lock:
            if self._pause_pending_token is not token:
                return
            self._pause_pending_token = None
            self._pause_pending_timer = None
            self._fire_pause_request(True)

    def _fire_pause_request(self, paused: bool) -> None:
        if self._pause_srv is None:
            return
        req = LifecycleHoldSrv.Request()
        req.caller_id = self.node.get_fully_qualified_name()
        req.reason = "training_env_pause"
        req.action = LifecycleHoldSrv.Request.ACQUIRE if paused else LifecycleHoldSrv.Request.RELEASE
        self._pause_srv.call_async(req)

    def reset_task(self, timeout: float | None = None, retries: int = 2) -> bool:
        """Call task-generator's lifecycle/reset_episode and block until it completes.

        Args:
            timeout:  Per-attempt seconds; None reads `reset_task_timeout` param.
            retries:  Number of additional attempts after the first failure.
        """
        if timeout is None:
            timeout = self._timeout_param("reset_task_timeout")
        if self._reset_task_srv is None:
            self.node.get_logger().warning("Reset task service client is not available (client not created).")
            return False

        if not self._reset_task_srv.service_is_ready():
            self.node.get_logger().warning("Reset task service not ready, waiting for task_generator...")
            if not self._reset_task_srv.wait_for_service(timeout_sec=self._timeout_param("service_wait_timeout")):
                self.node.get_logger().error("Reset task service still unavailable. Episode will use stale goal. Verify that the simulation and task_generator are running.")
                return False

        for attempt in range(1 + retries):
            completion_event = threading.Event()
            result_container = {"success": False, "exception": None}

            def done_callback(
                future: Future,
                result_container: dict[str, object] = result_container,
                completion_event: threading.Event = completion_event,
            ):
                try:
                    result = future.result()
                    result_container["success"] = result is not None and result.success
                    if result is not None and not result.success:
                        result_container["exception"] = result.error_msg
                except Exception as e:
                    result_container["exception"] = e
                finally:
                    completion_event.set()

            req = ResetEpisode.Request()
            req.world = ""
            req.seed = -1
            future = self._reset_task_srv.call_async(req)
            future.add_done_callback(done_callback)

            if completion_event.wait(timeout=timeout):
                if result_container["success"]:
                    self.node.get_logger().debug("Service call successful.")
                    return True
                else:
                    self.node.get_logger().error(f"Service call failed (attempt {attempt + 1}): {result_container['exception']}")
            else:
                self.node.get_logger().error(f"Service call timeout after {timeout}s (attempt {attempt + 1}/{1 + retries}).")
                future.cancel()

        self.node.get_logger().error("reset_episode failed after all retries – episode will use stale goals.")
        return False

    def _before_task_reset(self):
        """Hook for executing actions before the task is reset."""
        pass

    def _after_task_reset(self):
        """Point the goal-reached radius at the tolerance task_generator judges the new episode with."""
        tolerance = goal_tolerance(self._latest_episode, self._robot_name) if self._latest_episode is not None else None
        if tolerance is not None and tolerance != self.agent_parameters.goal_radius:
            self.__agent_parameters = self.agent_parameters.model_copy(update={"goal_radius": tolerance})

    def _on_episode_state(self, msg: EpisodeRecord) -> None:
        self._latest_episode = msg
        self._episode_event.set()

    def _wait_for_new_episode(self, prev_id: int, timeout: float | None = None) -> bool:
        """Block until task_generator publishes an episode after `prev_id` as started or ended."""
        if timeout is None:
            timeout = self._timeout_param("episode_wait_timeout")
        deadline = float("inf") if timeout is None else time.monotonic() + timeout
        while time.monotonic() < deadline:
            tg = self._latest_episode
            if tg is not None and tg.episode_id > prev_id and tg.outcome_state != EpisodeRecord.QUEUED:
                return True
            self._episode_event.clear()
            self._episode_event.wait(timeout=0.1)
        self.node.get_logger().warning(f"Timeout waiting for new episode after id={prev_id} ({timeout}s)")
        return False
