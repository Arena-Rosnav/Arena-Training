"""The command line of a training over its config, and the arguments that have no effect."""

import pathlib

import pytest
from arena_training.arena_rosnav_rl.cfg.arena_cfg import ArenaBaseCfg, GeneralCfg, RobotCfg, TaskCfg
from arena_training.arena_rosnav_rl.cfg.arena_cfg.task import CurriculumStage, StagedCfg
from arena_training.arena_rosnav_rl.utils.argsparser import take_launch_args
from arena_training.arena_rosnav_rl.utils.env_args import merge_args
from arena_training.arena_rosnav_rl.utils.launch_args import env_launch_args


def envs(arena: ArenaBaseCfg) -> list[dict[str, str]]:
    return [dict(arg.split(":=", 1) for arg in args) for args in env_launch_args(arena.general, arena.robot)]


def arena(**general: object) -> ArenaBaseCfg:
    return ArenaBaseCfg(general=GeneralCfg.model_validate(general), robot=RobotCfg(robot_model="jackal"))


def test_the_command_line_wins_over_every_env_entry() -> None:
    config = arena(n_envs=3, env_seed=7, env_launch_args=[["world:=a", "human:=none"], ["world:=b"]])
    replaced, notes = merge_args(config, ["world:=c", "run_seed:=5", "task.episode.spawn.robot_clearance:=0.9"], launched=False)
    assert notes == []
    assert [env["world"] for env in envs(config)] == ["c", "c", "c"]
    assert [env.get("human") for env in envs(config)] == ["none", None, "none"]
    assert {(env["run_seed"], env["task.episode.spawn.robot_clearance"]) for env in envs(config)} == {("5", "0.9")}
    assert all(part in "\n".join(replaced) for part in ("[0] world:=a", "[1] world:=b", "env_seed 7", "safety_distance 1.0"))


def test_runtime_args_stay_out_of_the_envs_and_are_named_for_a_start_by_hand() -> None:
    entries = ["sim:=mujoco", "lockstep:=true", "sim.isaac.physics:=x", "viz.theme:=dark", "humansim.local_planner:=orca"]
    config = arena()
    assert merge_args(config, entries, launched=True)[1] == []
    assert config.general.env_launch_args == [["humansim.local_planner:=orca"]]
    _, notes = merge_args(arena(), entries, launched=False)
    assert len(notes) == 4
    assert all("give it to arena train" in note for note in notes)


@pytest.mark.parametrize(
    ("key", "meant"),
    [
        ("wrold", "world"),
        ("robot.mobil", "robot.mobile"),
        ("task.random.dynamic.m", "task.random.dynamic.n"),
        ("humansim.local_planer", "humansim.local_planner"),
        ("robot.mobile.agnt", "robot.mobile.agent"),
        ("robot.mobile.rosnav_rl.agnt", "robot.mobile.rosnav_rl.agent"),
        ("robot.mobile.radus", "robot.mobile.radius"),
        ("task.prompt.user_promt", "task.prompt.user_prompt"),
    ],
)
def test_a_misspelled_name_is_noted_and_the_start_goes_on(key: str, meant: str) -> None:
    config = arena(env_launch_args=[[f"{key}:=2"]])
    _, notes = merge_args(config, [f"{key}:=1", "world:=c"], launched=True)
    assert notes
    assert all(f"{key}:=" in note and meant in note for note in notes)
    assert envs(config)[0]["world"] == "c"
    assert key not in envs(config)[0]


@pytest.mark.parametrize("key", ["robot.mobile.agent", "robot.mobile.mapping", "robot.mobile.planner", "robot.mobile.config.max_speed", "robot.arm.anything", "optim.obstacles", "debug.map_source", "task.params", "task.prompt.top_p"])
def test_a_name_that_is_read_or_cannot_be_judged_is_passed_on(key: str) -> None:
    config = arena()
    assert merge_args(config, [f"{key}:=x"], launched=True)[1] == []
    assert envs(config)[0][key] == "x"


def test_what_the_training_sets_itself_stays() -> None:
    config = arena(env_launch_args=[["robot.train:=false", "sim:=gazebo", "nonsense"]])
    _, notes = merge_args(config, ["task.episode.auto_reset:=true"], launched=True)
    assert len(notes) == 4
    assert (envs(config)[0]["robot.train"], envs(config)[0]["task.episode.auto_reset"]) == ("true", "false")


def test_env_n_sets_the_number_of_envs() -> None:
    config = arena(n_envs=2)
    assert merge_args(config, ["env.n:=3"], launched=True)[1] == []
    assert len(envs(config)) == 3
    assert len(merge_args(config, ["env.n:=many"], launched=True)[1]) == 1
    assert len(envs(config)) == 3


@pytest.mark.parametrize("entries", [["robot:=jackal[mobile.radius=0.4]"], ["robot.mobile.radius:=0.4"], ["robot:=jackal", "robot.mobile.radius:=0.4"]])
def test_a_robot_field_reaches_the_trainer_and_every_env(entries: list[str]) -> None:
    config = arena(n_envs=2, env_launch_args=[["robot:=turtlebot"], ["robot.mobile.radius:=0.9"]])
    config.robot = RobotCfg(robot_model="jackal", caps={"mobile.radius": 0.2})
    assert merge_args(config, entries, launched=True)[1] == []
    assert (config.robot.robot_model, config.robot.caps["mobile.radius"]) == ("jackal", 0.4)
    assert [env["robot"] for env in envs(config)] == ["turtlebot[mobile.radius=0.4]" if entries == ["robot.mobile.radius:=0.4"] else "jackal[mobile.radius=0.4]", "jackal[mobile.radius=0.4]"]
    assert all("robot.mobile.radius" not in env for env in envs(config))


@pytest.mark.parametrize("spec", ["jackal,turtlebot", "jakal", "jackal[mobile.radius"])
def test_a_robot_a_training_cannot_run_leaves_the_one_of_the_config(spec: str) -> None:
    config = arena()
    assert len(merge_args(config, [f"robot:={spec}"], launched=True)[1]) == 1
    assert envs(config)[0]["robot"] == "jackal"


def test_the_curriculum_keeps_to_the_given_task_values(tmp_path: pathlib.Path) -> None:
    params = tmp_path / "params.yaml"
    params.write_text("/**:\n  ros__parameters:\n    task:\n      random:\n        static: {n: [1, 2], models: [chair]}\n")
    config = arena()
    config.task = TaskCfg(staged=StagedCfg(curriculum_definition=[CurriculumStage(), CurriculumStage.model_validate({"task.random.dynamic.n": [4, 6]})]))
    _, notes = merge_args(config, ["task.random.dynamic.n:=[3, 3]", "task.obstacles:=scenario", "task.modules:=sounds", f"task.params:={params}", "task.episode.goto_pose.tolerance.radius:=far", "task.random.interactive.n:=[1,many]"], launched=True)
    assert config.task.staged is not None
    assert [(stage.task_random_dynamic_n, stage.task_random_static_n, stage.task_random_static_models) for stage in config.task.staged.curriculum_definition] == [([3, 3], [1, 2], ["chair"])] * 2
    assert config.task.modes == {"robots": "random", "obstacles": "scenario", "modules": "staged,sounds"}
    assert len(notes) == 2


def test_a_plain_log_level_reaches_the_trainer() -> None:
    config = arena()
    merge_args(config, ["log_level:=debug"], launched=True)
    assert config.logging is not None
    assert config.logging.ros_level == "DEBUG"


def test_a_merged_config_merges_again_to_itself() -> None:
    config = arena(env_launch_args=[["world:=a"]])
    merge_args(config, ["world:=c", "robot.mobile.radius:=0.4"], launched=True)
    before = config.model_dump()
    assert merge_args(config, [], launched=True)[1] == []
    assert config.model_dump() == before


def test_launch_args_leave_the_command_line_before_ros_reads_it() -> None:
    argv = ["train_agent.py", "--config", "x.yaml", "world:=hospital_1", "--ros-args", "-r", "a:=b"]
    assert take_launch_args(argv) == (["world:=hospital_1"], ["train_agent.py", "--config", "x.yaml", "--ros-args", "-r", "a:=b"])
