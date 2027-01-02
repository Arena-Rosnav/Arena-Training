"""The launch arguments given to a training, merged into its config, whose values they replace."""

import difflib
import functools
import inspect
import logging
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import rclpy
import yaml
from arena_bringup.substitutions import resolve_deprecated_args
from arena_rclpy_mixins.launch_argument import UnreadableLaunchFile, declared_arguments
from arena_rclpy_mixins.launch_params import launch_str_to_value
from arena_rclpy_mixins.params import declared
from arena_rclpy_mixins.ROSParamServer import ROSParamServer
from arena_robots.inline import format_inline_override, parse_inline_override
from arena_runtime.env.adapters import ADAPTERS
from arena_runtime.env.task_layer import DEFAULT_TASK_LAYER, TASK_PARAM_PREFIX, declare_mode_schemas, mode_param, task_layer, task_layer_name

from arena_training.arena_rosnav_rl.cfg.arena_cfg import ArenaBaseCfg
from arena_training.arena_rosnav_rl.cfg.arena_cfg.general import GeneralCfg
from arena_training.arena_rosnav_rl.cfg.arena_cfg.robot import RobotCfg
from arena_training.arena_rosnav_rl.cfg.arena_cfg.task import TRAINING_MODULES, CurriculumStage, TaskCfg
from arena_training.arena_rosnav_rl.utils.launch_args import given_env_count

logger = logging.getLogger(__name__)

_RUNTIME_SETS = frozenset({"sim", "sim.physics", "sim.dt.render", "env.n"})
_SPAWN_SETS = frozenset({"env.id", "env.ns", "env.managed", "sim.loop.physics", "sim.loop.ros"})
_TRAINER_SETS = {"robot.train": "true", "task.episode.auto_reset": "false"}
_BACKENDS = (
    ("arena_auditory", "arena_auditory.launch.py", "auditory.", {"namespace", "env.ns", "hearing"}),
    ("arena_hearing", "hearing.launch.py", "", {"env.ns", "tg_node", "frontend", "policy"}),
    ("arena_humansim", "arena_humansim.launch.py", "humansim.", {"namespace", "mode", "use_sim_time", "rviz"}),
)
_ROBOT_PREFIXES = tuple(f"robot.{cap}." for cap in ADAPTERS)
_OPEN_PREFIXES = ("optim.", "debug.", *_ROBOT_PREFIXES)
_ROS_LEVELS = {"debug": "DEBUG", "info": "INFO", "warn": "WARNING", "error": "ERROR", "fatal": "CRITICAL"}


def _names(package: str, file: str) -> set[str]:
    return {argument.name for argument in declared_arguments(package, file)}


def _mode_args(layer_name: str) -> set[str]:
    """Every `task.*` argument the modes of a task layer read."""
    layer = task_layer(layer_name)
    context = rclpy.Context()
    rclpy.init(args=[], context=context)
    try:
        node = ROSParamServer("training_mode_args", context=context)
        try:
            declare_mode_schemas(layer, node)
            names = {*declared(node), *map(mode_param, layer.mode_namespaces())}
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown(context=context)
    if task_layer_name(layer_name) == DEFAULT_TASK_LAYER:
        from task_generator.tasks.obstacles.prompt import NS, PromptParams

        names |= PromptParams.by_name(str(NS)).keys()
    return names


@functools.cache
def _known_names(layer_name: str) -> tuple[frozenset[str], frozenset[str]] | None:
    """The arguments an env takes and the ones only the runtime takes, None when they cannot be read."""
    try:
        env = _names("arena_runtime", "env.launch.py") | _mode_args(layer_name)
        runtime = _names("arena_bringup", "arena_runtime.launch.py")
    except Exception as error:
        logger.warning("launch arguments are not checked for misspelled names: %s", error)
        return None
    for package, file, prefix, pinned in _BACKENDS:
        try:
            env |= {prefix + name for name in _names(package, file) - pinned}
        except UnreadableLaunchFile:
            continue
    env -= _SPAWN_SETS | _RUNTIME_SETS
    return frozenset(env), frozenset((runtime - env) | _SPAWN_SETS | _RUNTIME_SETS)


def _suggestion(name: str, names: Collection[str]) -> str:
    close = difflib.get_close_matches(name, names, n=3)
    return f", did you mean {' or '.join(close)}?" if close else ""


def parse_args(entries: Iterable[str], source: str, notes: list[str]) -> dict[str, str]:
    """key:=value entries by their current names, a note for any other form."""
    args: dict[str, str] = {}
    for entry in entries:
        key, separator, value = entry.partition(":=")
        if separator and key:
            args[key] = value
        else:
            notes.append(f"{source}: {entry!r} is no key:=value argument and has no effect")
    resolve_deprecated_args(args, lambda old, new: notes.append(f"{source}: {old} is deprecated, use {new}"))
    return args


def _drop_unused(args: dict[str, str], layer_name: str, source: str, notes: list[str], *, launched: bool = False) -> None:
    """Take out every argument no env takes or the training sets itself, with a note unless the runtime of `arena train` took it."""
    known = _known_names(layer_name)
    env_names, runtime_names = known or (None, _RUNTIME_SETS | _SPAWN_SETS)
    for key, value in list(args.items()):
        if key in _TRAINER_SETS:
            if value.strip().lower() != _TRAINER_SETS[key]:
                notes.append(f"{source}: {key}:={value} has no effect, a training runs its envs with {key}:={_TRAINER_SETS[key]}")
        elif key in runtime_names:
            if not launched:
                notes.append(f"{source}: {key}:={value} has no effect, it belongs to the runtime all envs share, give it to arena train")
        elif env_names is not None and key not in env_names and not key.startswith(_OPEN_PREFIXES):
            notes.append(f"{source}: nothing takes {key}:={value}, it has no effect{_suggestion(key, env_names)}")
        else:
            continue
        del args[key]


def robot_cfg(spec: str) -> RobotCfg:
    """The one robot a `robot:=` value asks for, with its parts, frames and cap overrides."""
    from arena_robots.SetupFile import Config
    from arena_runtime.env.robot_manager.robots_manager import desugar_robot_entry, split_robot_arg
    from arena_runtime.shared import Robot

    setups = [setup for entry in split_robot_arg(spec) for setup in Config.parse(desugar_robot_entry(entry))]
    if len(setups) != 1:
        raise ValueError(f"it asks for {len(setups)} robots and a training env has one")
    (setup,) = setups
    robot = Robot.parse({"name": "", "model": setup.robot, "parts": setup.parts, "frames": setup.frames, "caps": setup.caps}, validate=False)
    request = robot.instance_request
    return RobotCfg(robot_model=setup.robot, parts=request.parts if setup.parts else {}, frames=request.frames, caps=request.caps)


@functools.cache
def _adapter_settings(cap: str) -> frozenset[str] | None:
    """The settings the adapters of a cap read, None when one of them takes any name."""
    names = {"planner"}
    for kind in ADAPTERS[cap].keys():
        try:
            adapter = ADAPTERS[cap].get(kind)
        except ImportError:
            return None
        bringup = adapter._meta().bringup
        reads = next(name for name in ("_launch_arguments", "_launch_actions") if name in dir(bringup))
        parameters = inspect.signature(getattr(bringup, reads)).parameters
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD and name != "_" for name, parameter in parameters.items()):
            return None
        names |= {*parameters, *inspect.signature(adapter).parameters, *bringup.renamed}
    return frozenset(name for name in names if not name.startswith("_"))


def _cap_fields(robot: RobotCfg, cap: str) -> set[str]:
    """What the robot's caps file holds for a cap: fields of the mobile cap, instances of the others."""
    from arena_runtime.env.robot_manager.robot_manager import cap_file_fields

    assert robot.effective_caps is not None
    if cap not in robot.effective_caps.available:
        return set()
    raw = robot.effective_caps.cap_section(cap)
    kinds = ADAPTERS[cap].keys()
    return (set(raw) - set(kinds)) | cap_file_fields(cap, raw, kinds)


def _sets_cap_field(key: str, robot: RobotCfg) -> bool:
    """Whether `robot.<cap>.<field>` names what the robot's caps file holds."""
    root, cap, field = (*key.split("."), "", "")[:3]
    return root == "robot" and cap in ADAPTERS and bool(field) and field in _cap_fields(robot, cap)


def _take_robot(args: dict[str, str], robot: RobotCfg, notes: list[str]) -> RobotCfg:
    """The robot args ask for, else the given one, with every `robot.<cap>.<field>` of its caps file moved from args onto it."""
    if "robot" in args:
        robot = robot_cfg(args.pop("robot"))
    for key, value in list(args.items()):
        root, _, rest = key.partition(".")
        cap, _, path = rest.partition(".")
        if root != "robot" or not path or cap not in ADAPTERS:
            continue
        if _sets_cap_field(key, robot):
            del args[key]
            try:
                override = parse_inline_override(value)
                format_inline_override(override)
                changed = RobotCfg(robot_model=robot.robot_model, parts=robot.parts, frames=robot.frames, caps={**robot.caps, f"{cap}.{path}": override})
            except ValueError as error:
                notes.append(f"{key}:={value} has no effect: {error}")
            else:
                robot = changed
            continue
        head, _, below = path.partition(".")
        setting = below if head in ADAPTERS[cap].keys() else path
        settings = _adapter_settings(cap)
        if settings is not None and "." not in setting and setting not in settings:
            del args[key]
            notes.append(f"nothing takes {key}:={value}, it has no effect{_suggestion(key, {key.removesuffix(setting) + name for name in settings} | {f'robot.{cap}.{field}' for field in _cap_fields(robot, cap)})}")
    return robot


def _names_robot(args: Mapping[str, str]) -> bool:
    return any(key == "robot" or key.startswith(_ROBOT_PREFIXES) for key in args)


def merge_env_args(general: GeneralCfg, robot: RobotCfg, given: Mapping[str, str], notes: list[str], replaced: list[str]) -> RobotCfg:
    """Lay the given arguments over every entry of general.env_launch_args and return the robot the training runs."""
    layer_name = given.get("task_layer", "")
    own = dict(given)
    config_robot = robot
    robot = _take_robot(own, robot, notes) if _names_robot(own) else robot
    merged = []
    for i, entry in enumerate(general.env_launch_args):
        source = f"general.env_launch_args[{i}]"
        args = parse_args(entry, source, notes)
        _drop_unused(args, layer_name or args.get("task_layer", ""), source, notes)
        over = {key for key, value in args.items() if given.get(key, value) != value or ("robot" in given and _sets_cap_field(key, robot))}
        replaced += [f"{source} {key}:={args[key]}" for key in args if key in over]
        args = {key: value for key, value in args.items() if key not in over}
        both = {**args, **given}
        if _names_robot(given) or any(key.startswith(_ROBOT_PREFIXES) for key in args):
            try:
                env_robot = _take_robot(both, config_robot, notes)
            except Exception as error:
                notes.append(f"{source}: its robot is left to the env: {error}")
                both = {**args, **own}
            else:
                if env_robot.launch_arg != robot.launch_arg:
                    both["robot"] = env_robot.launch_arg.removeprefix("robot:=")
        merged.append([f"{key}:={value}" for key, value in both.items()])
    general.env_launch_args = merged or ([[f"{key}:={value}" for key, value in own.items()]] if own else [])
    return robot


def _file_args(path: str) -> dict[str, str]:
    """The `task.*` parameters of a `task.params` file as launch arguments, empty when it cannot be read."""
    args: dict[str, str] = {}

    def collect(prefix: str, value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                collect(f"{prefix}.{key}" if prefix else str(key), item)
        elif prefix.startswith(TASK_PARAM_PREFIX):
            args[prefix] = value if isinstance(value, str) else yaml.safe_dump(value, default_flow_style=True).removesuffix("\n...\n").strip()

    try:
        nodes = yaml.safe_load(Path(path).read_text()) or {}
        for node in nodes.values():
            collect("", node["ros__parameters"])
    except (OSError, yaml.YAMLError, AttributeError, KeyError, TypeError):
        return {}
    return args


def _merge_task(task: TaskCfg, given: Mapping[str, str], notes: list[str], replaced: list[str]) -> None:
    """Give every curriculum stage the given `task.*` values and the task the given modes."""
    for axis, names in task.modes.items():
        if (value := given.get(mode_param(axis))) is None:
            continue
        kept = [name for name in names.split(",") if name in TRAINING_MODULES] if axis == "modules" else []
        mode = ",".join(dict.fromkeys([*kept, *filter(None, value.split(","))]))
        if mode != names:
            replaced.append(f"task.modes.{axis} {names}")
            task.modes = {**task.modes, axis: mode}
    if task.staged is None:
        return
    for field in CurriculumStage.model_fields.values():
        key = field.alias
        if key is None or key not in given:
            continue
        value = launch_str_to_value(given[key])
        try:
            stages = [CurriculumStage.model_validate({**stage.model_dump(by_alias=True), key: value}) for stage in task.staged.curriculum_definition]
        except ValueError:
            notes.append(f"{key}:={given[key]} does not fit the curriculum, its stages keep their own values")
            continue
        if stages != task.staged.curriculum_definition:
            replaced.append(f"{key} of the curriculum stages")
            task.staged.curriculum_definition = stages


def merge_args(arena: ArenaBaseCfg, entries: Iterable[str], *, launched: bool) -> tuple[list[str], list[str]]:
    """Lay the launch arguments of the command line over a training config, return what they replace in it and a note per argument without effect."""
    source = "command line"
    notes: list[str] = []
    replaced: list[str] = []
    general = arena.general
    given = parse_args(entries, source, notes)
    if "env.n" in given:
        value = given.pop("env.n")
        n_envs = given_env_count(value)
        if n_envs is None:
            notes.append(f"{source}: env.n:={value} is no number of envs and has no effect")
        elif n_envs != general.n_envs:
            replaced.append(f"general.n_envs {general.n_envs}")
            general.n_envs = n_envs
    given = {**_file_args(given.get("task.params", "")), **given}
    _drop_unused(given, given.get("task_layer", ""), source, notes, launched=launched)
    if "robot" in given:
        try:
            robot_cfg(given["robot"])
        except Exception as error:
            notes.append(f"{source}: robot:={given.pop('robot')} has no effect: {error}")
    robot = merge_env_args(general, arena.robot, given, notes, replaced)
    if robot.launch_arg != arena.robot.launch_arg:
        replaced.append(f"arena_cfg.robot {arena.robot.launch_arg.removeprefix('robot:=')}")
        arena.robot = robot
    if (clearance := given.get("task.episode.spawn.robot_clearance", str(general.safety_distance))) != str(general.safety_distance):
        replaced.append(f"general.safety_distance {general.safety_distance} as the spawn clearance {clearance}")
    if "run_seed" in given and general.env_seed is not None:
        replaced.append(f"general.env_seed {general.env_seed}")
    _merge_task(arena.task, given, notes, replaced)
    if arena.logging is not None and (level := _ROS_LEVELS.get(given.get("log_level", ""))) and level != arena.logging.ros_level:
        replaced.append(f"logging.ros_level {arena.logging.ros_level}")
        arena.logging = arena.logging.model_copy(update={"ros_level": level})
    return replaced, list(dict.fromkeys(notes))
