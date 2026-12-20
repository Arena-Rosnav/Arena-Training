"""SB3 vector env on flatsim's BatchSim, observing, rewarding and ending episodes like ArenaBaseEnv for the rosnav_rl spaces it supports."""

from __future__ import annotations

import inspect
import logging
import math
import pathlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp
import yaml
from gymnasium import spaces
from PIL import Image
from rosnav_rl.observations.data_sources.generators import StraightLineSubgoalGenerator
from rosnav_rl.observations.utils.static import DONE_REASONS
from rosnav_rl.reward.reward_units.reward_units import RewardApproachGoal, RewardCollision, RewardFactoredSafeDistance, RewardGoalReached, RewardSafeDistance
from rosnav_rl.spaces.observation_space.spaces.perception.laser.basic_laser_spaces import ReducedLaserScanSpace
from rosnav_rl.utils.agent_paths import resolve_observations_config_path
from rosnav_rl.utils.yaml_io import load_yaml
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs, VecEnvStepReturn

from arena_training.arena_rosnav_rl.utils.constants import GRACE_STEPS
from flatsim.batch import BatchSim, Episodes, GridMap, Lidar, Robot
from flatsim.drive import DEFAULT_TIMEOUT, Axis, DriveModel

if TYPE_CHECKING:
    from arena_robots.caps import MobileSpec
    from rosnav_rl.cfg.agent import AgentConfig
    from rosnav_rl.cfg.parameters import AgentParameters
    from rosnav_rl.rl_agent import RL_Agent
    from rosnav_rl.spaces.observation_space.spaces.base_observation_space import BaseObservationSpace

SUPPORTED_SPACES = ('ReducedLaserScanSpace', 'DistAngleToSubgoalSpace', 'DistAngleToGoalSpace', 'LastActionSpace')
SUPPORTED_UNITS = (RewardGoalReached, RewardSafeDistance, RewardFactoredSafeDistance, RewardApproachGoal, RewardCollision)

logger = logging.getLogger(__name__)


def load_map(path: pathlib.Path, zones: Sequence[Sequence[Sequence[float]]] = ()) -> GridMap:
    """Occupancy grid of a ROS map yaml, spawning on its free cells inside `zones` (anywhere free without zones)."""
    meta = yaml.safe_load(path.read_text())
    image = np.asarray(Image.open(path.parent / meta['image']).convert('L'), dtype=np.float64)[::-1]
    p = image / 255.0 if meta.get('negate', 0) else (255.0 - image) / 255.0
    resolution = float(meta['resolution'])
    origin = (float(meta['origin'][0]), float(meta['origin'][1]))
    spawn = p < meta['free_thresh']
    if zones:
        rows, cols = np.meshgrid(np.arange(p.shape[0]), np.arange(p.shape[1]), indexing='ij')
        x = origin[0] + (cols + 0.5) * resolution
        y = origin[1] + (rows + 0.5) * resolution
        inside = np.zeros(p.shape, bool)
        for zone in zones:
            inside |= _inside(np.asarray(zone, dtype=np.float64), x, y)
        spawn &= inside
    return GridMap(p > meta['occupied_thresh'], resolution, origin, spawn)


def _inside(polygon: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    inside = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < at)
    return inside


def world_map(world: str) -> GridMap:
    """Ground-level map of an arena_simulation_setup world, spawning inside its level-0 zones."""
    from ament_index_python.packages import get_package_share_directory

    root = pathlib.Path(get_package_share_directory('arena_simulation_setup')) / 'worlds' / world
    zones: list[list[list[float]]] = []
    spec = root / 'world.yaml'
    if spec.is_file():
        levels = yaml.safe_load(spec.read_text()).get('levels') or []
        zones = [zone['polygon'] for level in levels[:1] for zone in level.get('zones') or []]
    return load_map(root / 'map' / '0.yaml', zones)


def batch_robot(mobile: MobileSpec) -> Robot:
    """Body of the robot's footprint hull (a disc of its radius without one), flatsim's drive model of its planar block and its laser."""
    planar = mobile.planar
    if planar is None:
        free = Axis()
        drive = DriveModel(linear=free, lateral=free if mobile.is_holonomic else Axis(0.0, 0.0), angular=free, timeout=DEFAULT_TIMEOUT, min_turning_radius=mobile.min_turning_radius or 0.0)
    else:

        def axis(name: str) -> Axis:
            bounds = planar.velocity.get(name)
            accel = planar.acceleration.get(name, math.inf)
            return Axis(accel=accel) if bounds is None else Axis(bounds.min, bounds.max, accel)

        drive = DriveModel(
            linear=axis('linear'),
            lateral=axis('lateral'),
            angular=axis('angular'),
            gain=(planar.gain.get('linear', 1.0), planar.gain.get('lateral', 1.0), planar.gain.get('angular', 1.0)),
            lag=planar.lag,
            traction=planar.traction if planar.traction is not None else math.inf,
            pivot=planar.pivot,
            timeout=planar.timeout if planar.timeout is not None else DEFAULT_TIMEOUT,
            min_turning_radius=mobile.min_turning_radius or 0.0,
        )
    laser = mobile.laser
    if laser is None:
        raise ValueError(f'{mobile.path}: caps.yaml mobile needs a laser for the batched lidar')
    if mobile.radius is None:
        raise ValueError(f'{mobile.path}: caps.yaml mobile needs a radius or a footprint for the batched body')
    footprint = tuple((float(x), float(y)) for x, y in mobile.footprint) if mobile.footprint else None
    return Robot(radius=mobile.radius, drive=drive, lidar=Lidar(beams=laser.num_beams, angle_min=laser.angle.min, angle_increment=laser.angle.increment, range_max=laser.range), footprint=footprint)


def stage_episodes(stage: dict[str, Any], start_clearance: float) -> tuple[Episodes, float | None]:
    """Episodes of one curriculum stage (static obstacles as discs, dynamic ones as pedestrians) and its goal tolerance radius."""
    for key in ('task.random.static.n', 'task.random.dynamic.n'):
        if key not in stage:
            logger.warning('curriculum stage has no %s, the batched core places none', key)
    if max(stage.get('task.random.interactive.n', (0, 0))) > 0:
        logger.warning('the batched core places no interactive obstacles, task.random.interactive.n is ignored')
    static = tuple(stage.get('task.random.static.n', (0, 0)))
    dynamic = tuple(stage.get('task.random.dynamic.n', (0, 0)))
    tolerance = stage.get('task.episode.goto_pose.tolerance.radius')
    episodes = Episodes(
        start_clearance=start_clearance,
        obstacles=(int(static[0]), int(static[1])),
        peds=(int(dynamic[0]), int(dynamic[1])),
    )
    return episodes, None if tolerance is None else float(tolerance)


def subgoal_lookahead(agent_config: AgentConfig) -> tuple[float, float, float]:
    """Minimum, maximum and time of the subgoal lookahead in the agent's observations config, the generator defaults where unset."""
    path = resolve_observations_config_path(agent_config)
    source = load_yaml(path)['datasources'].get('subgoal_pose', {'type': StraightLineSubgoalGenerator.__name__})
    if source['type'] != StraightLineSubgoalGenerator.__name__:
        raise ValueError(f'batched env computes subgoal_pose as {StraightLineSubgoalGenerator.__name__}, {path} asks for {source["type"]}')
    given = source.get('params', {})
    defaults = inspect.signature(StraightLineSubgoalGenerator).parameters
    lo, hi, horizon = (float(given.get(key, defaults[key].default)) for key in ('min_lookahead_dist', 'max_lookahead_dist', 'lookahead_time'))
    return lo, hi, horizon


class _Encoder:
    """One rosnav_rl observation space applied to a batch, with the space's own bounds and normalizer."""

    def __init__(self, space: BaseObservationSpace, device: torch.device, normalizer: str) -> None:
        self.name = space.name
        if self.name not in SUPPORTED_SPACES:
            raise ValueError(f'batched env has no encoder for {self.name}, supported: {", ".join(SUPPORTED_SPACES)}')
        box = space.get_gym_space()
        if not isinstance(box, spaces.Box):
            raise ValueError(f'batched env encodes Box spaces only, {self.name} is {type(box).__name__}')
        self.dim = int(box.shape[0])
        self.low = torch.as_tensor(box.low, dtype=torch.float32, device=device)
        self.high = torch.as_tensor(box.high, dtype=torch.float32, device=device)
        normalized = space._norm_low is not None
        if normalized and normalizer not in ('max_abs', 'min_max'):
            raise ValueError(f'batched env supports the max_abs and min_max normalizers, got {normalizer}')
        self.normalizer = normalizer if normalized else 'identity'
        self.indices = torch.as_tensor(space.get_indices(), device=device) if isinstance(space, ReducedLaserScanSpace) else None
        self.max_range = float(space._max_range) if isinstance(space, ReducedLaserScanSpace) else 0.0

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[1] != self.dim:
            raise ValueError(f'{self.name} expects {self.dim} values per env, the batched core gives {values.shape[1]}')
        span = self.high - self.low
        span = torch.where(span == 0, torch.full_like(span, 1e-8), span)
        if self.normalizer == 'max_abs':
            return 2.0 * (values - self.low) / span - 1.0
        if self.normalizer == 'min_max':
            return (values - self.low) / span
        return values


class BatchedVecEnv(VecEnv):
    """`sim.n_envs` worlds stepped as one SB3 vector env, every finished env reset at once."""

    def __init__(self, sim: BatchSim, agent: RL_Agent, params: AgentParameters, *, max_steps: int, physics_steps: int, goal_radius: float | None = None, lookahead: tuple[float, float, float] = (0.5, 2.5, 1.5)) -> None:
        self._sim = sim
        self._agent = agent
        self._params = params
        self._max_steps = max_steps
        self._physics_steps = physics_steps
        self._goal_radius = params.goal_radius if goal_radius is None else goal_radius
        self._lookahead = lookahead
        self._device = torch.device('cuda', wp.get_device(sim.device).ordinal) if sim.device.startswith('cuda') else torch.device('cpu')
        manager = agent.space_manager
        if manager.action_chunk != 1:
            raise ValueError('batched env runs action_chunk 1 only')
        super().__init__(sim.n_envs, manager.observation_space, manager.policy_action_space)
        self._encoders = [_Encoder(space, self._device, params.normalizer) for space in manager.observation_space_list]
        command_space = manager.action_space_manager.action_space
        if not isinstance(command_space, spaces.Box):
            raise ValueError(f'batched env drives Box action spaces only, got {type(command_space).__name__}')
        self._normalized = manager._normalized
        self._command_low = torch.as_tensor(command_space.low, dtype=torch.float32, device=self._device)
        self._command_high = torch.as_tensor(command_space.high, dtype=torch.float32, device=self._device)
        self._holonomic = manager.action_space_manager.spec.is_holonomic
        self._units = self._reward_units(agent)
        n = sim.n_envs
        self._steps = torch.zeros(n, dtype=torch.int64, device=self._device)
        self._return = torch.zeros(n, dtype=torch.float64, device=self._device)
        self._last_distance = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._last_target = torch.zeros((n, 2), dtype=torch.float32, device=self._device)
        self._tracking = torch.zeros(n, dtype=torch.bool, device=self._device)
        self._actions: torch.Tensor | None = None

    @staticmethod
    def _reward_units(agent: RL_Agent) -> dict[type, Any]:
        reward_function = agent.reward_function
        if reward_function is None:
            raise ValueError('the agent has no reward function')
        units = {type(unit): unit for unit in reward_function.reward_units}
        unknown = [name.__name__ for name in units if name not in SUPPORTED_UNITS]
        if unknown:
            raise ValueError(f'batched env has no reward for {", ".join(unknown)}, supported: {", ".join(u.__name__ for u in SUPPORTED_UNITS)}')
        return units

    @property
    def sim(self) -> BatchSim:
        return self._sim

    def _view(self, array: wp.array, *shape: int) -> torch.Tensor:
        return wp.to_torch(array).view(*shape)

    def commands(self, actions: torch.Tensor) -> torch.Tensor:
        """Body twists (vx, vy, wz) of policy actions, as ArenaBaseEnv decodes and publishes them."""
        if self._normalized:
            actions = self._command_low + (actions.clamp(-1.0, 1.0) + 1.0) / 2.0 * (self._command_high - self._command_low)
        zero = torch.zeros_like(actions[:, 0])
        if self._holonomic:
            return torch.stack([actions[:, 0], actions[:, 1], actions[:, 2]], dim=1)
        return torch.stack([actions[:, 0], zero, actions[:, 1]], dim=1)

    def observe(self) -> dict[str, torch.Tensor]:
        """Every observation key the supported spaces and rewards read, per env."""
        n = self.num_envs
        laser = self._view(self._sim.ranges, n, -1)
        range_max = self._sim.robot.lidar.range_max
        laser = torch.nan_to_num(laser, nan=range_max, posinf=range_max, neginf=range_max)
        pose = self._view(self._sim.pose, n, 3)
        goal = self._view(self._sim.goal, n, 2)
        lo, hi, horizon = self._lookahead
        to_goal = goal - pose[:, :2]
        distance = torch.linalg.norm(to_goal, dim=1)
        command = self._view(self._sim.command, n, 3)
        reach = (torch.hypot(command[:, 0], command[:, 1]) * horizon).clamp(lo, hi)
        near = (distance <= reach) | (distance < 1e-6)
        subgoal = torch.where(near[:, None], goal, pose[:, :2] + to_goal * (reach / distance.clamp_min(1e-12))[:, None])
        cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])

        def robot_frame(point: torch.Tensor) -> torch.Tensor:
            d = point - pose[:, :2]
            return torch.stack([cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1]], dim=1)

        goal_rel = robot_frame(goal)
        sub_rel = robot_frame(subgoal)
        return {
            'front_laser': laser,
            'robot_pose': pose,
            'goal_pose': goal,
            'subgoal_pose': subgoal,
            'goal_in_robot_frame': goal_rel,
            'subgoal_in_robot_frame': sub_rel,
            'dist_angle_to_goal': torch.stack([torch.linalg.norm(goal_rel, dim=1), torch.atan2(goal_rel[:, 1], goal_rel[:, 0])], dim=1),
            'dist_angle_to_subgoal': torch.stack([torch.linalg.norm(sub_rel, dim=1), torch.atan2(sub_rel[:, 1], sub_rel[:, 0])], dim=1),
            'last_action': command.clone(),
            'laser_safety_violation': laser.min(dim=1).values <= self._params.safety_distance,
        }

    def encode(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The encoded observation of each space, as rosnav_rl's space manager gives it."""
        out = {}
        for encoder in self._encoders:
            if encoder.name == 'ReducedLaserScanSpace':
                assert encoder.indices is not None
                values = obs['front_laser'].clamp(max=encoder.max_range)[:, encoder.indices]
            elif encoder.name == 'DistAngleToSubgoalSpace':
                values = obs['dist_angle_to_subgoal']
            elif encoder.name == 'DistAngleToGoalSpace':
                values = obs['dist_angle_to_goal']
            else:
                values = obs['last_action']
            out[encoder.name] = encoder(values)
        return out

    def reward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Reward, done, success and the per-unit terms of this step, updating the approach-goal tracking."""
        n = self.num_envs
        reward = torch.zeros(n, dtype=torch.float32, device=self._device)
        done = torch.zeros(n, dtype=torch.bool, device=self._device)
        success = torch.zeros(n, dtype=torch.bool, device=self._device)
        terms: dict[str, torch.Tensor] = {}
        collided = torch.zeros(n, dtype=torch.bool, device=self._device)
        violation = obs['laser_safety_violation']
        laser_min = obs['front_laser'].min(dim=1).values
        for kind, unit in self._units.items():
            active = torch.ones_like(violation) if unit._on_safe_dist_violation else ~violation
            term = torch.zeros(n, dtype=torch.float32, device=self._device)
            if kind is RewardGoalReached:
                target = obs['dist_angle_to_subgoal'][:, 0] if unit._follow_subgoal else obs['dist_angle_to_goal'][:, 0]
                hit = active & (target < self._goal_radius)
                term = torch.where(hit, unit._reward, 0.0)
                done = torch.where(active, hit, done)
                success = torch.where(hit, True, success)
            elif kind is RewardSafeDistance:
                term = torch.where(active & violation, unit._reward, 0.0)
            elif kind is RewardFactoredSafeDistance:
                term = torch.where(active & violation, unit._factor * (self._params.safety_distance - laser_min), 0.0)
            elif kind is RewardApproachGoal:
                rel = obs['subgoal_in_robot_frame'] if unit._follow_subgoal else obs['goal_in_robot_frame']
                distance = torch.linalg.norm(rel, dim=1)
                pose = obs['robot_pose']
                cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
                world = torch.stack([pose[:, 0] + cos * rel[:, 0] - sin * rel[:, 1], pose[:, 1] + sin * rel[:, 0] + cos * rel[:, 1]], dim=1)
                jumped = self._tracking & (((world - self._last_target) ** 2).sum(dim=1) > unit._goal_update_threshold_sq)
                change = self._last_distance - distance
                factor = torch.where(change > 0, unit._pos_factor, unit._neg_factor)
                term = torch.where(active & self._tracking & ~jumped, factor * change, 0.0)
                self._last_distance = torch.where(active, distance, self._last_distance)
                self._last_target = torch.where(active[:, None], world, self._last_target)
                self._tracking |= active
            elif kind is RewardCollision:
                hit = active & (laser_min <= self._params.robot_radius + unit._bumper_zone)
                term = torch.where(hit, unit._reward, 0.0)
                done |= hit
                success = torch.where(hit, False, success)
                collided = hit
            reward += term
            terms[kind.__name__] = term
        terms['_collided'] = collided & done
        success &= done
        return reward, done, success, terms

    def reset(self) -> VecEnvObs:
        if self._seeds[0] is not None:
            self._sim.seed(self._seeds[0])
            self._reset_seeds()
        self._sim.reset()
        self._steps.zero_()
        self._return.zero_()
        self._tracking.zero_()
        return {name: value.cpu().numpy() for name, value in self.encode(self.observe()).items()}

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = torch.as_tensor(actions, dtype=torch.float32, device=self._device).reshape(self.num_envs, -1)

    def step_wait(self) -> VecEnvStepReturn:
        assert self._actions is not None
        self._sim.set_command(wp.from_torch(self.commands(self._actions).contiguous(), dtype=wp.vec3))
        self._sim.step(self._physics_steps)
        obs = self.observe()
        reward, done, success, terms = self.reward(obs)
        self._steps += 1
        collided = terms.pop('_collided', torch.zeros_like(done))
        graced = done & collided & (self._steps <= GRACE_STEPS)
        if RewardCollision in self._units:
            reward = torch.where(graced, reward - terms[RewardCollision.__name__], reward)
        done &= ~graced
        success &= ~graced
        limit = self._steps >= self._max_steps
        reason_limit = limit.clone()
        success &= ~limit
        done |= limit
        self._return += reward.double()
        encoded = self.encode(obs)
        obs_np = {name: value.cpu().numpy() for name, value in encoded.items()}
        done_np = done.cpu().numpy()
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        if done_np.any():
            success_np = success.cpu().numpy()
            limit_np = reason_limit.cpu().numpy()
            collided_np = (collided & ~graced).cpu().numpy()
            steps_np = self._steps.cpu().numpy()
            return_np = self._return.cpu().numpy()
            for i in np.flatnonzero(done_np):
                reason = DONE_REASONS.STEP_LIMIT if limit_np[i] else DONE_REASONS.SUCCESS if success_np[i] else DONE_REASONS.COLLISION if collided_np[i] else None
                infos[i] = {
                    'done_reason': reason,
                    'is_success': int(success_np[i]),
                    'episode_length': int(steps_np[i]),
                    'episode': {'r': float(return_np[i]), 'l': int(steps_np[i])},
                    'terminal_observation': {name: value[i].copy() for name, value in obs_np.items()},
                }
            self._sim.reset(wp.from_torch(done.to(torch.int32)))
            self._steps = torch.where(done, 0, self._steps)
            self._return = torch.where(done, 0.0, self._return)
            self._tracking &= ~done
            fresh = {name: value.cpu().numpy() for name, value in self.encode(self.observe()).items()}
            for name in obs_np:
                obs_np[name][done_np] = fresh[name][done_np]
        return obs_np, reward.cpu().numpy(), done_np, infos

    def close(self) -> None:
        return None

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        value = getattr(self, attr_name)
        return [value for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: object, indices: VecEnvIndices = None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args: Any, indices: VecEnvIndices = None, **method_kwargs: Any) -> list[Any]:
        result = getattr(self, method_name)(*method_args, **method_kwargs)
        return [result for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class: type, indices: VecEnvIndices = None) -> list[bool]:
        return [False for _ in self._get_indices(indices)]
