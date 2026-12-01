import posixpath
from typing import Self

import attrs
from arena_runtime_msgs.msg import RobotDescriptor


@attrs.frozen
class RobotFrames:
    env: str
    robot: str
    base: str
    odom: str

    @classmethod
    def from_descriptor(cls, descriptor: RobotDescriptor) -> Self:
        if not descriptor.frame:
            raise ValueError(f"robot {descriptor.name!r} has no frame in its fleet descriptor")
        robot = descriptor.frame
        if posixpath.basename(robot) != descriptor.name:
            raise ValueError(f"robot frame {robot!r} is not <env>/{descriptor.name}")
        return cls(
            env=str(posixpath.dirname(descriptor.frame)),
            robot=str(robot),
            base=descriptor.base_frame,
            odom=posixpath.join(robot, "odom"),
        )
