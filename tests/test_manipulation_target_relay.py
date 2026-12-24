"""The relay turns the objects of a robot's task phases into the policy's target pose and name topics."""

from __future__ import annotations

import time
import uuid

import pytest
import rclpy
from arena_runtime_msgs.msg import PhaseObject, TaskPhase
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosnav_rl.utils.rostopic import Namespace
from std_msgs.msg import String

from arena_training.arena_rosnav_rl.node import ManipulationTargetRelay

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
CUP = PhaseObject(key=PhaseObject.KEY_OBJECT, name="cup_1", frame="env_0/cup_1")
SHELF = PhaseObject(key=PhaseObject.KEY_TARGET, name="shelf", frame="env_0/shelf")


@pytest.fixture
def relayed():
    if not rclpy.ok():
        rclpy.init()
    node = Node("manipulation_target_relay_test")
    ns = Namespace(f"/relay_{uuid.uuid4().hex}/robot")
    relay = ManipulationTargetRelay(node, ns)
    phases = node.create_publisher(TaskPhase, ns("task_phase").to_string(), LATCHED)
    frames: list[str] = []
    names: list[str] = []
    node.create_subscription(PoseStamped, ns("manipulation_target/pose").to_string(), lambda msg: frames.append(msg.header.frame_id), LATCHED)
    node.create_subscription(String, ns("manipulation_target/name").to_string(), lambda msg: names.append(msg.data), LATCHED)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def send(episode: str, phase: int, *objects: PhaseObject) -> tuple[str, str]:
        seen = len(frames), len(names)
        phases.publish(TaskPhase(episode=episode, phase=phase, objects=list(objects)))
        deadline = time.monotonic() + 10.0
        while (len(frames) == seen[0] or len(names) == seen[1]) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        return frames[-1], names[-1]

    yield send
    relay.destroy()
    executor.shutdown()
    node.destroy_node()


def test_the_target_lasts_until_a_phase_names_another_or_the_episode_ends(relayed):
    assert relayed("1", 0, CUP) == ("env_0/cup_1", "cup_1")
    assert relayed("1", 1) == ("env_0/cup_1", "cup_1")
    assert relayed("1", 2, SHELF) == ("env_0/shelf", "shelf")
    assert relayed("2", -1) == ("", "")


def test_the_grasped_object_goes_before_a_goto_target(relayed):
    assert relayed("1", 0, SHELF, CUP) == ("env_0/cup_1", "cup_1")
