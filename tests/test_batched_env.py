"""BatchedVecEnv against rosnav_rl's own observation generators, space encoders, reward units and ArenaBaseEnv's episode rules."""

from __future__ import annotations

import json
import logging
import math
import pathlib
import signal
from collections.abc import Callable

import numpy as np
import pytest
import torch
import yaml

wp = pytest.importorskip("warp")
pytest.importorskip("flatsim.batch")

from arena_training.arena_rosnav_rl.trainer.batched_trainer import BatchedSB3Trainer
from arena_training.arena_rosnav_rl.utils.config import load_training_config
from arena_training.arena_rosnav_rl.utils.envs import determine_termination
from arena_training.arena_rosnav_rl.utils.hooks import TrainingHookStages
from arena_training.environments.batched_env import BatchedVecEnv, load_map, stage_episodes, subgoal_lookahead
from rosnav_rl.cfg.agent import AgentConfig
from rosnav_rl.observations.utils.pose import Pose2DType
from rosnav_rl.observations.utils.semantic import get_relative_pos_to_robot, straight_line_subgoal
from rosnav_rl.observations.utils.static import DONE_REASONS
from rosnav_rl.reward.reward_function import RewardFunction
from stable_baselines3.common.callbacks import BaseCallback

CONFIGS = pathlib.Path(__file__).resolve().parents[1] / "configs"


def _trainer(tmp_path: pathlib.Path, n_envs: int, stage: int = 1, max_steps: int = 600, edit: Callable[[dict], None] | None = None) -> BatchedSB3Trainer:
    raw = yaml.safe_load((CONFIGS / "sb_training_config.yaml").read_text())
    raw["agent_config"]["name"] = "batched_test"
    raw["agent_config"]["framework"]["algorithm"]["parameters"]["device"] = "cpu"
    raw["agent_config"]["framework"]["algorithm"]["parameters"]["total_batch_size"] = 64 * n_envs
    raw["agent_config"]["framework"]["algorithm"]["parameters"]["batch_size"] = 32
    general = raw["arena_cfg"]["general"]
    general.update(debug_mode=True, n_envs=n_envs, no_gpu=True, max_num_moves_per_eps=max_steps)
    raw["arena_cfg"]["task"]["staged"]["starting_stage"] = stage
    if edit is not None:
        edit(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(json.loads(json.dumps(raw)), sort_keys=False))
    return BatchedSB3Trainer(load_training_config(str(path)), world="map_empty", device="cpu", seed=7)


def _env(trainer: BatchedSB3Trainer) -> BatchedVecEnv:
    env = trainer.environment.train_env
    assert isinstance(env, BatchedVecEnv)
    return env


def _rosnav_obs(env: BatchedVecEnv, i: int) -> dict:
    """Observation dict of env i built by rosnav_rl's generator functions from the batched state."""
    sim = env.sim
    pose = sim.pose.numpy()[i].astype(np.float64)
    goal = sim.goal.numpy()[i].astype(np.float64)
    command = sim.command.numpy()[i].astype(np.float64)
    laser = sim.ranges.numpy().reshape(sim.n_envs, -1)[i].astype(np.float32)
    laser[~np.isfinite(laser)] = sim.robot.lidar.range_max
    robot_pose = np.array(tuple(pose), dtype=Pose2DType)
    sub = straight_line_subgoal((pose[0], pose[1]), (goal[0], goal[1]), math.hypot(command[0], command[1]), 0.5, 2.5, 1.5)
    goal_rel = get_relative_pos_to_robot(robot_pose, np.array([[goal[0], goal[1], 1]])).squeeze(0)
    sub_rel = get_relative_pos_to_robot(robot_pose, np.array([[sub[0], sub[1], 1]])).squeeze(0)
    return {
        "front_laser": laser,
        "robot_pose": robot_pose,
        "goal_in_robot_frame": goal_rel,
        "subgoal_in_robot_frame": sub_rel,
        "dist_angle_to_goal": np.array([np.linalg.norm(goal_rel), np.arctan2(goal_rel[1], goal_rel[0])], dtype=np.float32),
        "dist_angle_to_subgoal": np.array([np.linalg.norm(sub_rel), np.arctan2(sub_rel[1], sub_rel[0])], dtype=np.float32),
        "last_action": command,
        "laser_safety_violation": bool(np.min(laser) <= env._params.safety_distance),
        "collision_monitor": None,
    }


def _drive(env: BatchedVecEnv, rng: np.random.Generator, forward: float = -1.0) -> None:
    actions = torch.as_tensor(np.column_stack([rng.uniform(forward, 1.0, env.num_envs), rng.uniform(-0.3, 0.3, env.num_envs)]), dtype=torch.float32)
    env.sim.set_command(wp.from_torch(env.commands(actions).contiguous(), dtype=wp.vec3))
    env.sim.step(env._physics_steps)


def test_map_loader_keeps_free_cells_inside_the_zones_for_spawning(tmp_path: pathlib.Path):
    from PIL import Image

    pixels = np.full((10, 20), 254, np.uint8)
    pixels[:, 0] = pixels[:, -1] = 0
    pixels[0, 5] = 205
    Image.fromarray(pixels).save(tmp_path / "0.png")
    (tmp_path / "0.yaml").write_text("image: 0.png\nresolution: 0.5\norigin: [-1.0, 2.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    grid = load_map(tmp_path / "0.yaml", [[[0.0, 2.0], [4.0, 2.0], [4.0, 7.0], [0.0, 7.0]]])
    assert grid.origin == (-1.0, 2.0)
    assert grid.occupied[:, 0].all() and grid.occupied[:, -1].all() and grid.occupied.sum() == 20
    assert not grid.spawn[9, 5]
    assert grid.spawn[0, 2] and grid.spawn[0, 9] and not grid.spawn[0, 10] and not grid.spawn[0, 1]


def test_seed_reaches_episode_placement_at_the_next_reset(tmp_path: pathlib.Path):
    def placed(seed: int, name: str) -> np.ndarray:
        (tmp_path / name).mkdir()
        env = _env(_trainer(tmp_path / name, n_envs=4))
        env.seed(seed)
        env.reset()
        return np.concatenate([env.sim.pose.numpy()[:, :2], env.sim.goal.numpy()], axis=1)

    assert np.array_equal(placed(11, "a"), placed(11, "b"))
    assert not np.allclose(placed(11, "c"), placed(12, "d"))


def test_the_trainer_seed_places_episodes_over_the_model_seed(tmp_path: pathlib.Path):
    def model_seed(raw: dict) -> None:
        raw["agent_config"]["framework"]["algorithm"]["parameters"]["seed"] = 3

    def placed(name: str, edit: Callable[[dict], None] | None = None) -> np.ndarray:
        (tmp_path / name).mkdir()
        env = _env(_trainer(tmp_path / name, n_envs=4, edit=edit))
        env.reset()
        return np.concatenate([env.sim.pose.numpy()[:, :2], env.sim.goal.numpy()], axis=1)

    assert np.array_equal(placed("plain"), placed("seeded", model_seed))


def test_encoder_refuses_a_batch_of_the_wrong_width(tmp_path: pathlib.Path):
    env = _env(_trainer(tmp_path, n_envs=2))
    env.reset()
    encoder = env._encoders[0]
    with pytest.raises(ValueError, match=f"expects {encoder.dim} values"):
        encoder(torch.zeros((env.num_envs, encoder.dim + 1)))


def test_tick_scheduled_curriculum_is_refused(tmp_path: pathlib.Path):
    def ticks(raw: dict) -> None:
        stages = raw["arena_cfg"]["task"]["staged"]
        stages["stage_ticks"] = [1000 * k for k in range(len(stages["curriculum_definition"]))]

    with pytest.raises(ValueError, match="stage_ticks"):
        _trainer(tmp_path, n_envs=1, edit=ticks)


def test_checkpoint_ticks_save_the_model(tmp_path: pathlib.Path):
    def keep(raw: dict) -> None:
        raw["agents_dir"] = str(tmp_path / "agents")
        raw["arena_cfg"]["general"]["debug_mode"] = False
        raw["agent_config"]["framework"]["algorithm"]["parameters"]["total_timesteps"] = 256
        raw["arena_cfg"]["monitoring"]["wandb"]["enabled"] = False
        raw["arena_cfg"]["callbacks"]["checkpoint_ticks"] = [128]

    trainer = _trainer(tmp_path, n_envs=2, edit=keep)
    try:
        trainer.train()
    finally:
        trainer.close()
    assert (tmp_path / "agents" / "batched_test" / "tick_128.zip").is_file()


def test_a_fresh_run_starts_its_own_episode_log(tmp_path: pathlib.Path):
    def keep(raw: dict) -> None:
        raw["agents_dir"] = str(tmp_path / "agents")
        raw["arena_cfg"]["general"]["debug_mode"] = False
        raw["arena_cfg"]["general"]["max_num_moves_per_eps"] = 20
        raw["agent_config"]["framework"]["algorithm"]["parameters"]["total_timesteps"] = 256
        raw["arena_cfg"]["monitoring"]["wandb"]["enabled"] = False

    log = tmp_path / "agents" / "batched_test" / "episodes.csv"
    log.parent.mkdir(parents=True)
    log.write_text("timesteps,wall_s,length,success,reason,return\n999,1.0,5,0,STEP_LIMIT,0.0\n")
    trainer = _trainer(tmp_path, n_envs=2, edit=keep)
    try:
        trainer.train()
    finally:
        trainer.close()
    rows = log.read_text().splitlines()
    assert rows[0] == "timesteps,wall_s,length,success,reason,return"
    assert len(rows) > 1
    assert not any(row.startswith("999,") for row in rows)


def test_stage_without_obstacle_counts_warns(caplog: pytest.LogCaptureFixture):
    logger = logging.getLogger("arena_training.environments.batched_env")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=logger.name):
            episodes, _ = stage_episodes({}, start_clearance=1.0)
    finally:
        logger.removeHandler(caplog.handler)
    assert episodes.obstacles == (0, 0)
    assert "task.random.static.n" in caplog.text
    assert "task.random.dynamic.n" in caplog.text


def test_stage_with_interactive_obstacles_warns(caplog: pytest.LogCaptureFixture):
    logger = logging.getLogger("arena_training.environments.batched_env")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=logger.name):
            stage_episodes({"task.random.static.n": [1, 2], "task.random.interactive.n": [1, 2], "task.random.dynamic.n": [0, 0]}, start_clearance=1.0)
    finally:
        logger.removeHandler(caplog.handler)
    assert "task.random.interactive.n" in caplog.text


def test_subgoal_lookahead_follows_the_observations_config(tmp_path: pathlib.Path):
    observations = yaml.safe_load((CONFIGS / "observations" / "observations.yaml").read_text())
    observations["datasources"]["subgoal_pose"]["params"] = {"min_lookahead_dist": 1.0, "max_lookahead_dist": 4.0, "lookahead_time": 3.0}
    (tmp_path / "observations.yaml").write_text(yaml.safe_dump(observations, sort_keys=False))
    env = _env(_trainer(tmp_path, n_envs=4, edit=lambda raw: raw["agent_config"].update(observations_config=str(tmp_path / "observations.yaml"))))
    env.reset()
    subgoal = env.observe()["subgoal_pose"].cpu().numpy()
    pose, goal = env.sim.pose.numpy(), env.sim.goal.numpy()
    for i in range(env.num_envs):
        assert subgoal[i] == pytest.approx(straight_line_subgoal(tuple(pose[i, :2]), tuple(goal[i]), 0.0, 1.0, 4.0, 3.0), abs=1e-5)


def _agent_config(tmp_path: pathlib.Path, edit: Callable[[dict], None]) -> AgentConfig:
    observations = yaml.safe_load((CONFIGS / "observations" / "observations.yaml").read_text())
    edit(observations["datasources"])
    (tmp_path / "observations.yaml").write_text(yaml.safe_dump(observations, sort_keys=False))
    raw = yaml.safe_load((CONFIGS / "sb_training_config.yaml").read_text())
    raw["agent_config"]["observations_config"] = str(tmp_path / "observations.yaml")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(raw)), sort_keys=False))
    return load_training_config(str(tmp_path / "config.yaml")).agent_config


def test_subgoal_from_another_generator_is_refused(tmp_path: pathlib.Path):
    agent_config = _agent_config(tmp_path, lambda sources: sources.update(subgoal_pose={"type": "SubgoalLocationInRobotFrameGenerator"}))
    with pytest.raises(ValueError, match="StraightLineSubgoalGenerator"):
        subgoal_lookahead(agent_config)


def test_config_without_a_subgoal_source_keeps_the_generator_defaults(tmp_path: pathlib.Path):
    (tmp_path / "bundled").mkdir()
    (tmp_path / "without").mkdir()
    bundled = _agent_config(tmp_path / "bundled", lambda sources: None).model_copy(update={"observations_config": None})
    assert subgoal_lookahead(_agent_config(tmp_path / "without", lambda sources: sources.pop("subgoal_pose"))) == subgoal_lookahead(bundled)


def test_encoded_observations_match_the_rosnav_space_manager(tmp_path: pathlib.Path):
    trainer = _trainer(tmp_path, n_envs=6)
    env = _env(trainer)
    manager = trainer.agent.space_manager
    env.reset()
    rng = np.random.default_rng(1)
    for _ in range(25):
        _drive(env, rng)
        encoded = {name: value.numpy() for name, value in env.encode(env.observe()).items()}
        for i in range(env.num_envs):
            expected = manager.encode_observation(_rosnav_obs(env, i))
            for name, value in expected.items():
                assert encoded[name][i] == pytest.approx(np.asarray(value, dtype=np.float32), abs=2e-5), name


def test_rewards_and_episode_ends_match_the_rosnav_reward_function(tmp_path: pathlib.Path):
    trainer = _trainer(tmp_path, n_envs=8, stage=2)
    env = _env(trainer)
    reward_dict = trainer.config.agent_config.reward.reward_function_dict
    params = env._params.model_copy(update={"goal_radius": env._goal_radius})
    functions = [RewardFunction(function_dict=reward_dict) for _ in range(env.num_envs)]
    env.reset()
    rng = np.random.default_rng(2)
    ends = {DONE_REASONS.SUCCESS: 0, DONE_REASONS.COLLISION: 0}
    for _ in range(300):
        _drive(env, rng, forward=0.5)
        reward, done, success, _ = env.reward(env.observe())
        for i in range(env.num_envs):
            expected, info = functions[i].get_reward(obs_dict={**_rosnav_obs(env, i), "simulation_state_container": params}, simulation_state_container=params)
            info, terminated = determine_termination(info, 1, 10**9)
            assert float(reward[i]) == pytest.approx(expected, abs=1e-4)
            assert bool(done[i]) == terminated
            if terminated:
                assert bool(success[i]) == bool(info["is_success"])
                ends[info["done_reason"]] += 1
        if done.any():
            env.reset()
            for function in functions:
                function.reset()
    assert ends[DONE_REASONS.COLLISION] > 0


def test_step_limit_ends_an_episode_and_resets_it(tmp_path: pathlib.Path):
    trainer = _trainer(tmp_path, n_envs=4, stage=0, max_steps=5)
    env = _env(trainer)
    env.reset()
    zero = np.zeros((env.num_envs, 2), np.float32)
    for step in range(1, 6):
        env.step_async(zero)
        obs, reward, done, infos = env.step_wait()
        if step < 5:
            assert not done.any()
    assert done.all()
    assert all(info["done_reason"] == DONE_REASONS.STEP_LIMIT and info["is_success"] == 0 and info["episode_length"] == 5 for info in infos)
    assert all("terminal_observation" in info for info in infos)
    assert (env.sim.episode.numpy() == 2).all()
    assert (env._steps.numpy() == 0).all()


def test_terminal_observation_keeps_the_last_state_of_the_finished_episode(tmp_path: pathlib.Path):
    trainer = _trainer(tmp_path, n_envs=4, stage=0, max_steps=2)
    env = _env(trainer)
    env.reset()
    zero = np.zeros((env.num_envs, 2), np.float32)
    env.step_async(zero)
    last, *_ = env.step_wait()
    env.step_async(zero)
    obs, _, done, infos = env.step_wait()
    assert done.all()
    for i, info in enumerate(infos):
        terminal = info["terminal_observation"]
        assert all(terminal[name] == pytest.approx(last[name][i], abs=1e-4) for name in last)
        assert not all(np.allclose(terminal[name], obs[name][i]) for name in obs)


def test_collision_in_the_first_steps_is_forgiven_and_later_ends_the_episode(tmp_path: pathlib.Path):
    trainer = _trainer(tmp_path, n_envs=2, stage=0)
    env = _env(trainer)
    env.reset()
    pose = env.sim.pose.numpy()
    radius = env.sim.robot.radius
    env.sim.discs.pos.assign(pose[:, :2] + np.array([radius + 0.3, 0.0], np.float32))
    env.sim.discs.radius.assign(np.full(env.num_envs, 0.3, np.float32))
    env.sim.discs.ped.assign(np.ones(env.num_envs, np.int32))
    env.sim.pose.assign(np.column_stack([pose[:, :2], np.zeros(env.num_envs)]).astype(np.float32))
    zero = np.zeros((env.num_envs, 2), np.float32)
    for step in range(1, 5):
        env.step_async(zero)
        _, reward, done, infos = env.step_wait()
        if step <= 3:
            assert not done.any()
            assert (reward > -15.0).all()
    assert done.all()
    assert all(info["done_reason"] == DONE_REASONS.COLLISION for info in infos)


def test_batched_robot_takes_the_footprint_of_the_training_robot(tmp_path: pathlib.Path):
    trainer = _trainer(tmp_path, n_envs=1)
    mobile = trainer.config.arena_cfg.robot.robot_description
    assert mobile.footprint
    assert _env(trainer).sim.robot.footprint == tuple((float(x), float(y)) for x, y in mobile.footprint)


class _CtrlC(BaseCallback):
    """Presses Ctrl-C in the second rollout."""

    def _on_step(self) -> bool:
        if self.num_timesteps > self.model.n_steps * self.training_env.num_envs:
            signal.raise_signal(signal.SIGINT)
        return True


def test_a_training_stopped_with_ctrl_c_keeps_a_model_that_resumes(tmp_path: pathlib.Path):
    def edit(raw: dict, resume: bool = False) -> None:
        raw["arena_cfg"]["general"]["debug_mode"] = False
        raw["agents_dir"] = str(tmp_path / "agents")
        raw["resume"] = resume

    trainer = _trainer(tmp_path, n_envs=2, edit=edit)
    trainer.tick_callbacks.append(_CtrlC())
    trainer.hook_manager.register(TrainingHookStages.ON_SAVE, lambda _: signal.raise_signal(signal.SIGINT))

    trainer.train()
    trainer.close()

    steps = trainer._sb3_algorithm().num_timesteps
    agent_dir = tmp_path / "agents" / "batched_test"
    assert sorted(path.name for path in agent_dir.iterdir() if "model" in path.name) == ["last_model.zip"]
    resumed = _trainer(tmp_path, n_envs=2, edit=lambda raw: edit(raw, resume=True))
    assert resumed._sb3_algorithm().num_timesteps == steps > 0
    resumed.close()
