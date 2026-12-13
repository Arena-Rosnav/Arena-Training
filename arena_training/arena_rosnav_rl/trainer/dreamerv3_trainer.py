from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, cast

import rosnav_rl
import rosnav_rl.model.dreamerv3 as dreamerv3
from gymnasium import spaces
from rosnav_rl import SupportedRLFrameworks
from rosnav_rl.model.dreamerv3.cfg import DreamerV3Cfg
from rosnav_rl.model.dreamerv3.envs.wrappers import DreamerEnv
from rosnav_rl.spaces import ActionSpaceManager

import arena_training.arena_rosnav_rl.cfg as arena_cfg

from ...environments.wrappers import TimeSyncWrapper
from ..trainer.arena_trainer import ArenaTrainer
from ..utils.env_factory import make_envs

if TYPE_CHECKING:
    from rosnav_rl.cfg.agent import AgentConfig

    from ..dreamerv3.dreamerv3_curriculum import DreamerV3Curriculum
from ..utils.monitoring import setup_wandb

logger = logging.getLogger(__name__)

# Logger used inside the DreamerV3 helper / tools modules
_HELPER_LOGGER = logging.getLogger("rosnav_rl.model.dreamerv3.helper")


@dataclass
class DreamerV3Environment:
    """Container for DreamerV3 training/eval environment lists."""

    train_envs: list = field(default_factory=list)
    eval_envs: list = field(default_factory=list)

    def close(self) -> None:
        """Safely close all environment instances."""
        seen = set()
        for env in self.train_envs + self.eval_envs:
            if id(env) in seen:
                continue
            seen.add(id(env))
            try:
                env.close()
            except Exception:
                pass


def dreamer_agent_config(agent_config: AgentConfig, resume: bool) -> AgentConfig:
    """The agent config Dreamer trains with: normalized actions on a fresh training of a continuous space."""
    assert agent_config.action_space is not None
    if resume or agent_config.normalized_actions or not isinstance(ActionSpaceManager(agent_config.action_space).action_space, spaces.Box):
        return agent_config
    return agent_config.model_copy(update={"normalized_actions": True})


class DreamerV3Trainer(ArenaTrainer[DreamerV3Environment]):
    """Trainer for DreamerV3 reinforcement learning framework.

    Handles agent setup, environment configuration, and training
    for the DreamerV3 world-model-based RL approach.

    Attributes:
        environment (DreamerV3Environment): Container with train/eval environment lists.
    """

    _framework = SupportedRLFrameworks.DREAMER_V3
    _config_type = arena_cfg.ArenaBaseCfg
    environment: DreamerV3Environment
    _curriculum: DreamerV3Curriculum | None = None

    def __init__(self, config: arena_cfg.TrainingCfg, namespace_fn: Callable[[int], str]):
        super().__init__(config, namespace_fn=namespace_fn)

    def _setup_monitoring(self, *args: object, **kwargs: object):
        """Set up monitoring tools (Weights & Biases) if enabled."""
        if not self.config.arena_cfg.general.debug_mode and self.config.arena_cfg.monitoring is not None and self.config.arena_cfg.monitoring.wandb is not None and self.config.arena_cfg.monitoring.wandb.enabled:
            setup_wandb(
                run_name=self.config.agent_config.name,
                group=self.config.arena_cfg.monitoring.wandb.group,
                config=self.config,
                to_watch=[self._dreamer()],
                agent_id=self.config.agent_config.name,
            )

    def _populate_agent_spec(self) -> None:
        super()._populate_agent_spec()
        self.config.agent_config = dreamer_agent_config(self.config.agent_config, self.config.resume)

    def _setup_agent(self, *args: object, **kwargs: object):
        """Set up the DreamerV3 RL agent.

        Sets the framework logdir from the trainer's paths dictionary (if
        not already specified in the config) so that checkpoints, episodes,
        and logs land next to the training_config.yaml.
        """
        from ..utils import paths as Paths

        # Ensure logdir is set before DreamerV3Model.__init__ runs
        fw_cfg = self._framework_cfg()
        if fw_cfg.general.logdir is None:
            fw_cfg.general.logdir = str(self.paths[Paths.Agent].path)

        self.agent = rosnav_rl.RL_Agent(self.config.agent_config)
        self.agent.initialize_model()

    def _setup_environment(self, *args: object, **kwargs: object):
        """Set up the training and evaluation environments for DreamerV3.

        Creates gym environments wrapped with DreamerV3-specific wrappers and
        wraps them in either Parallel (daemon) or Damy (debug) executors.

        Wrapper chain (innermost to outermost):
            GazeboEnv -> TimeSyncWrapper -> WoTruncatedFlag -> TimeLimit
            -> SelectAction -> UUID -> ResetWoInfo -> ChannelFirsttoLast
        """
        general_cfg = self.config.arena_cfg.general
        if general_cfg.lanes:
            raise ValueError("lanes run on the SB3 vec env only, the DreamerV3 workers stay on the trainer's ROS domain")
        self._configure_verbose(general_cfg.verbose)

        logger.info(
            "[Setup] Creating %d DreamerV3 environment(s) (control_hz=%.1f, max_steps=%d, debug=%s)",
            general_cfg.n_envs,
            general_cfg.control_hz,
            general_cfg.max_num_moves_per_eps,
            general_cfg.debug_mode,
        )

        train_env_fncs = make_envs(
            node=self.node if general_cfg.debug_mode else None,
            rl_agent=self.agent,
            n_envs=general_cfg.n_envs,
            max_steps=general_cfg.max_num_moves_per_eps,
            robot_cfg=self.config.arena_cfg.robot,
            init_env_by_call=False,
            namespace_fn=self.namespace_fn,
            simulation_state_container=self.agent_parameters,
            wrappers=[
                partial(TimeSyncWrapper, control_hz=general_cfg.control_hz),
                dreamerv3.WoTruncatedFlag,
                partial(
                    dreamerv3.TimeLimit,
                    duration=general_cfg.max_num_moves_per_eps,
                ),
                partial(dreamerv3.SelectAction, key="action"),
                dreamerv3.UUID,
                dreamerv3.ResetWoInfo,
                dreamerv3.ChannelFirsttoLast,
                dreamerv3.RenameObsForDreamer,
            ],
            observations_config=self.config.agent_config.observations_config,
            lockstep=general_cfg.lockstep,
            lockstep_step_seconds=general_cfg.lockstep_step_seconds,
        )

        if general_cfg.debug_mode:
            train_envs = [dreamerv3.Damy(cast(DreamerEnv, init_fnc())) for init_fnc in train_env_fncs]
        else:
            # Capture via default argument to avoid late-binding closure bug
            train_envs = [dreamerv3.Parallel(lambda _f=fnc: cast(DreamerEnv, _f()), "daemon") for fnc in train_env_fncs]
        # Shared envs for train and eval (same pattern as SB3 trainer)
        self.environment = DreamerV3Environment(train_envs=train_envs, eval_envs=train_envs)
        self._setup_curriculum()

    def _register_framework_specific_hooks(self) -> None:
        return None

    def _setup_curriculum(self) -> None:
        """Instantiate DreamerV3Curriculum from task config, if configured."""
        from ..dreamerv3.dreamerv3_curriculum import DreamerV3Curriculum

        self._curriculum = None
        task_cfg = self.config.arena_cfg.task
        if not task_cfg.has_curriculum():
            return

        general_cfg = self.config.arena_cfg.general
        staged = task_cfg.staged
        assert staged is not None
        self._curriculum = DreamerV3Curriculum(
            node=self.node,
            staged_cfg=staged,
            env_nodes=self.env_nodes,
            verbose=int(general_cfg.verbose),
            modes=task_cfg.env_mode_names(),
        )
        logger.info(
            "[Setup] Curriculum learning enabled, %d stages, threshold_type=%s, advance>=%.2f, retreat<=%.2f",
            len(staged.curriculum_definition),
            staged.threshold_type,
            staged.upper_threshold,
            staged.lower_threshold,
        )

    def _configure_verbose(self, verbose: int | bool) -> None:
        """Apply log levels for rosnav_rl namespaces and this trainer."""
        from ..utils.log_utils import configure_trainer_logging

        configure_trainer_logging(
            logging_cfg=self.config.arena_cfg.logging,
            verbose=int(verbose),
            framework_logger=_HELPER_LOGGER,
            trainer_logger=logger,
        )

    def _train_impl(self, *args: object, **kwargs: object):
        """Run the DreamerV3 training loop via the model's own train() method."""
        fw_cfg = self._framework_cfg()
        logger.info(
            "[Train] Starting DreamerV3 training, total_steps=%d  eval_every=%d  batch=%dx%d  device=%s",
            fw_cfg.training.steps,
            fw_cfg.training.eval_every,
            fw_cfg.training.batch_size,
            fw_cfg.training.batch_length,
            fw_cfg.general.device,
        )
        self.agent.model.train(
            train_envs=self.environment.train_envs,
            eval_envs=self.environment.eval_envs,
            after_eval_fn=self._curriculum.after_eval_hook if self._curriculum else None,
        )
        logger.info("[Train] Training complete.")

    def _framework_cfg(self) -> DreamerV3Cfg:
        framework = self.config.agent_config.framework
        assert isinstance(framework, DreamerV3Cfg)
        return framework

    def _dreamer(self) -> dreamerv3.Dreamer:
        dreamer = self.agent.model.model
        assert isinstance(dreamer, dreamerv3.Dreamer)
        return dreamer
