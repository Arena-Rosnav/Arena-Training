"""The world an env node reports to the trainer, which never ends a training."""

import asyncio
import threading

import rclpy
from arena_rclpy_mixins.Async import AsyncNode
from arena_training.arena_rosnav_rl.utils.sim_bootstrap import _env_world
from rclpy.context import Context
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node


async def _reported(context: Context) -> tuple[str, str]:
    node, env = AsyncNode("env_world_test", context=context), Node("env_world_test_env", context=context)
    env.declare_parameter("world", "hospital_1")
    executor = MultiThreadedExecutor(context=context)
    executor.add_node(node)
    executor.add_node(env)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        return await _env_world(node, "env_world_test_env"), await _env_world(node, "nobody", timeout=0.5)
    finally:
        executor.shutdown()
        node.destroy_node()
        env.destroy_node()


def test_an_env_reports_its_world_and_a_silent_one_an_empty_string() -> None:
    context = Context()
    rclpy.init(args=[], context=context)
    try:
        assert asyncio.run(_reported(context)) == ("hospital_1", "")
    finally:
        rclpy.shutdown(context=context)
