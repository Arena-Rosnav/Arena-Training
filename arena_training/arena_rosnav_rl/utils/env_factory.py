"""Environment factory functions, create and wrap gym environments for RL training."""

import copy
from collections.abc import Callable

import gymnasium as gym
import rosnav_rl
from rosnav_rl.utils.rostopic import Namespace
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from ... import environments as arena_envs
from ...environments.base_env import ArenaBaseEnv
from ..cfg import (
    GeneralCfg,
    MonitoringCfg,
    ProfilingCfg,
    RobotCfg,
)
from ..node import SupervisorNode
from ..stable_baselines3.vec_wrapper import (
    DelayedSubprocVecEnv,
    GatheredDummyVecEnv,
    ProfilingVecEnv,
    VecStatsRecorder,
)
from .constants import Simulator
from .launch_args import lane_domains


def load_vec_framestack(stack_size: int, env: VecEnv) -> VecEnv:
    """Load a vectorized environment with frame stacking."""
    return VecFrameStack(env, n_stack=stack_size, channels_order="first")


def determine_env_class(simulator: Simulator | None) -> type[ArenaBaseEnv]:
    """Determines the environment class based on the specified simulator."""
    return arena_envs.GazeboEnv


def _init_env_fnc(
    node: SupervisorNode,
    env_class: type[ArenaBaseEnv],
    ns: str | Namespace,
    space_manager: rosnav_rl.BaseSpaceManager,
    reward_function: rosnav_rl.RewardFunction,
    simulation_state_container: rosnav_rl.AgentParameters,
    max_steps_per_episode: int,
    robot_cfg: RobotCfg | None = None,
    init_by_call: bool = False,
    obs_unit_kwargs: dict | None = None,
    seed: int = 0,
    wrappers: list[Callable[..., gym.Env]] | None = None,
) -> Callable[[], gym.Env]:

    def _init_env() -> gym.Env:
        env: gym.Env = env_class(
            node=node,
            ns=ns,
            space_manager=space_manager,
            reward_function=reward_function,
            simulation_state_container=simulation_state_container,
            max_steps_per_episode=max_steps_per_episode,
            robot_cfg=robot_cfg,
            init_by_call=init_by_call,
            obs_unit_kwargs=obs_unit_kwargs,
            wait_for_obs=True,
        )
        for wrapper in wrappers or []:
            env = wrapper(env)
        return env

    set_random_seed(seed)
    return _init_env


def _test_init_env_fnc(
    env_class: type[ArenaBaseEnv],
    ns: str | Namespace,
    space_manager: rosnav_rl.BaseSpaceManager,
    reward_function: rosnav_rl.RewardFunction,
    simulation_state_container: rosnav_rl.AgentParameters,
    max_steps_per_episode: int,
    robot_cfg: RobotCfg | None = None,
    node: SupervisorNode | None = None,
    init_by_call: bool = False,
    obs_unit_kwargs: dict | None = None,
    seed: int = 0,
    wrappers: list[Callable[..., gym.Env]] | None = None,
    observations_config: str | None = None,
    lockstep: bool = False,
    lockstep_step_seconds: float = 0.0999,
) -> Callable[[], gym.Env]:

    def _init_env() -> gym.Env:
        env: gym.Env = env_class(
            node=node,
            ns=ns,
            space_manager=space_manager,
            reward_function=reward_function,
            simulation_state_container=simulation_state_container,
            max_steps_per_episode=max_steps_per_episode,
            robot_cfg=robot_cfg,
            init_by_call=init_by_call,
            obs_unit_kwargs=obs_unit_kwargs,
            observations_config=observations_config,
            lockstep=lockstep,
            lockstep_step_seconds=lockstep_step_seconds,
            wait_for_obs=True,
        )
        for wrapper in wrappers or []:
            env = wrapper(env)
        return env

    set_random_seed(seed)
    return _init_env


def sb3_wrap_env(
    node: SupervisorNode,
    env_fncs: list[Callable[[], gym.Env]],
    general_cfg: GeneralCfg,
    monitoring_cfg: MonitoringCfg,
    profiling_cfg: ProfilingCfg | None,
) -> VecEnv:
    """
    Creates and wraps a single vectorized environment used for both training and
    evaluation (shared-env mode).
    """

    def create_env(fncs: list[Callable[[], gym.Env]]) -> VecEnv:
        return DelayedSubprocVecEnv(fncs, start_method="forkserver", domains=lane_domains(general_cfg)) if not general_cfg.debug_mode else GatheredDummyVecEnv(fncs)

    def apply_vec_stats_recorder(env: VecEnv) -> VecEnv:
        return (
            VecStatsRecorder(
                env,
                after_x_eps=monitoring_cfg.episode_logging.last_n_episodes,
                record_actions=monitoring_cfg.episode_logging.record_actions,
            )
            if monitoring_cfg is not None and monitoring_cfg.episode_logging is not None
            else env
        )

    def apply_profiling(env: VecEnv, enable_subscribers: bool = True) -> VecEnv:
        return (
            ProfilingVecEnv(
                node=node,
                env=env,
                profile_step=profiling_cfg.do_profile_step,
                profile_reset=profiling_cfg.do_profile_reset,
                per_call=profiling_cfg.per_call,
                log_file=profiling_cfg.log_file,
                print_stats=profiling_cfg.print_stats,
                enable_subscribers=enable_subscribers,
            )
            if profiling_cfg is not None and node is not None
            else env
        )

    env = create_env(env_fncs)
    env = apply_vec_stats_recorder(env)
    env = apply_profiling(env)
    return env


def make_envs(
    rl_agent: rosnav_rl.RL_Agent,
    simulation_state_container: rosnav_rl.AgentParameters,
    n_envs: int,
    max_steps: int,
    robot_cfg: RobotCfg,
    init_env_by_call: bool,
    namespace_fn: Callable[[int], str],
    node: SupervisorNode | None = None,
    wrappers: list[Callable[..., gym.Env]] | None = None,
    observations_config: str | None = None,
    lockstep: bool = False,
    lockstep_step_seconds: float = 0.0999,
) -> list[Callable[[], gym.Env]]:
    """
    Creates a list of environment initialization functions.

    Args:
        rl_agent: The RL agent containing space manager and reward function.
        simulation_state_container: AgentParameters shared across environments.
        n_envs: Number of environments to create.
        max_steps: Maximum steps per episode.
        robot_cfg: The trained robot with its parts.
        init_env_by_call: If True, environments initialize when their function is called.
        namespace_fn: Function mapping index → environment namespace string.
        wrappers: Optional gym wrappers to apply to each environment.
        observations_config: Path to a custom observations YAML config file.
        lockstep: Gym-exact stepping through the runtime's driven lockstep run.
        lockstep_step_seconds: Sim seconds advanced per gym step under lockstep.

    Returns:
        List of callables, each initializing a gym environment when called.
    """

    def create_env_fnc(ns: str | Namespace) -> Callable[[], gym.Env]:
        reward_function = rl_agent.reward_function
        if reward_function is None:
            raise ValueError("Training environments need an agent with a reward function.")
        return _test_init_env_fnc(
            node=node,
            env_class=determine_env_class(None),
            ns=ns,
            space_manager=copy.deepcopy(rl_agent.space_manager),
            reward_function=reward_function.copy(),
            simulation_state_container=simulation_state_container,
            max_steps_per_episode=max_steps,
            robot_cfg=robot_cfg,
            init_by_call=init_env_by_call,
            wrappers=wrappers,
            observations_config=observations_config,
            lockstep=lockstep,
            lockstep_step_seconds=lockstep_step_seconds,
        )

    return [create_env_fnc(ns=namespace_fn(idx)) for idx in range(n_envs)]
