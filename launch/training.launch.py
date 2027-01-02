import launch
from arena_bringup.actions import IncludeLaunchDescriptionForward
from arena_rclpy_mixins.launch_argument import LaunchArgument
from arena_bringup.substitutions import deprecated_launch_args
from arena_training.arena_rosnav_rl.utils.config import get_config_path
from arena_training.arena_rosnav_rl.utils.lane_launch import lane_actions
from arena_training.arena_rosnav_rl.utils.launch_args import config_lanes
from launch.actions import ExecuteProcess, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import launch_config
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import ExecutableInPackage, FindPackageShare


def generate_launch_description():
    ld_items = []
    LaunchArgument.auto_append(ld_items)

    train_config = LaunchArgument(
        name='train_config',
        description='Path to training config YAML.',
    )

    LaunchArgument(
        name='robot.mobile',
        default_value='rosnav_rl',
        description='Mobile adapter of the training envs.',
    )

    LaunchArgument(
        name='lockstep',
        default_value='false',
        description='Start the runtime lockstep scheduler, off since the envs step the sim per gym step.',
    )

    def _runtime() -> IncludeLaunchDescriptionForward:
        return IncludeLaunchDescriptionForward(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([
                    FindPackageShare('arena_bringup'),
                    'launch', 'arena_runtime.launch.py',
                ]),
            ),
        )

    def _runtimes(context: launch.LaunchContext) -> list[launch.Action]:
        lanes = config_lanes(get_config_path(train_config.substitution.perform(context)), given_args.get('env.n', ''))
        if not lanes:
            return [_runtime()]
        return lane_actions(lanes, context.environment, launch_config.log_dir, _runtime)

    given_args: dict[str, str] = {}

    def _train_agent(_: launch.LaunchContext) -> list[launch.Action]:
        return [
            ExecuteProcess(
                cmd=[ExecutableInPackage('train_agent.py', 'arena_training'),
                     '--config', train_config.substitution, '--launched',
                     *(f'{key}:={value}' for key, value in given_args.items() if key != 'train_config')],
                output='screen',
                sigterm_timeout='60',
                on_exit=launch.actions.Shutdown(reason='train_agent exited'),
            ),
        ]

    def _aliases(context: launch.LaunchContext) -> None:
        deprecated_launch_args(context)
        given_args.update(context.launch_configurations)
        for key in given_args:
            if key.startswith('robot.') and key.count('.') > 1:
                del context.launch_configurations[key]

    return launch.LaunchDescription([
        OpaqueFunction(function=_aliases),
        *ld_items,
        OpaqueFunction(function=_runtimes),
        OpaqueFunction(function=_train_agent),
    ])
