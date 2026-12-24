from arena_runtime_msgs.msg import PhaseObject, TaskPhase
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosnav_rl.utils.rostopic import Namespace
from std_msgs.msg import String

_LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
_TARGET_KEYS = (PhaseObject.KEY_OBJECT, PhaseObject.KEY_FRAME, PhaseObject.KEY_TARGET)


class ManipulationTargetRelay:
    """Publishes the last object the robot's task phases named in an episode as the policy's target pose and name."""

    def __init__(self, node: Node, robot_ns: Namespace):
        self._node = node
        self._episode = ""
        self._target = PhaseObject()
        self._pose_pub = node.create_publisher(PoseStamped, robot_ns("manipulation_target/pose").to_string(), _LATCHED)
        self._name_pub = node.create_publisher(String, robot_ns("manipulation_target/name").to_string(), _LATCHED)
        self._phase_sub = node.create_subscription(TaskPhase, robot_ns("task_phase").to_string(), self._on_phase, _LATCHED)

    def _on_phase(self, msg: TaskPhase) -> None:
        if msg.episode != self._episode:
            self._episode = msg.episode
            self._target = PhaseObject()
        if msg.phase >= 0:
            named = {obj.key: obj for obj in msg.objects if obj.name}
            self._target = next((named[key] for key in _TARGET_KEYS if key in named), self._target)

        pose = PoseStamped()
        pose.header.frame_id = self._target.frame
        self._pose_pub.publish(pose)
        self._name_pub.publish(String(data=self._target.name))

    def destroy(self) -> None:
        self._node.destroy_subscription(self._phase_sub)
        self._node.destroy_publisher(self._pose_pub)
        self._node.destroy_publisher(self._name_pub)
