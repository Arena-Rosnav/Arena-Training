"""A reset waits out a gripper action server that comes up late and fails on one that never comes up."""

from __future__ import annotations

import threading
import time
import uuid

import pytest
import rclpy
from control_msgs.action import ParallelGripperCommand
from rclpy.action import ActionClient, ActionServer
from rclpy.node import Node

from arena_training.environments.base_env import wait_for_action_server


@pytest.fixture
def client_node():
    if not rclpy.ok():
        rclpy.init()
    node = Node("gripper_wait_test_client")
    action = f"/gripper_wait_test_{uuid.uuid4().hex}/gripper_controller/gripper_cmd"
    client = ActionClient(node, ParallelGripperCommand, action)
    yield node, client, action
    client.destroy()
    node.destroy_node()


def _serve_after(delay: float, action: str, servers: list[Node]) -> threading.Timer:
    def start() -> None:
        node = Node("gripper_wait_test_server")
        ActionServer(node, ParallelGripperCommand, action, lambda goal: goal.succeed() or ParallelGripperCommand.Result())
        servers.append(node)

    timer = threading.Timer(delay, start)
    timer.start()
    return timer


@pytest.mark.parametrize("timeout", [6.0, None])
def test_a_server_that_comes_up_late_is_waited_for(client_node, timeout):
    node, client, action = client_node
    servers: list[Node] = []
    timer = _serve_after(1.5, action, servers)
    try:
        start = time.monotonic()
        wait_for_action_server(client, timeout, node.get_logger(), "late gripper")
        assert time.monotonic() - start >= 1.0
        assert client.server_is_ready()
    finally:
        timer.join()
        for server in servers:
            server.destroy_node()


def test_a_server_that_never_comes_up_fails_at_the_deadline(client_node):
    node, client, _ = client_node
    start = time.monotonic()
    with pytest.raises(RuntimeError, match=r"dead gripper not available after 1\.\d s"):
        wait_for_action_server(client, 1.0, node.get_logger(), "dead gripper")
    assert time.monotonic() - start < 3.0
