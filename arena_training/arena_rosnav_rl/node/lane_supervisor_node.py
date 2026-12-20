from collections.abc import Mapping
from typing import Any

import rclpy
from rclpy.client import Client
from rclpy.context import Context

from .supervisor_node import SupervisorNode


class LaneSupervisorNode(SupervisorNode):
    """Supervisor that creates the clients of an env node's services on a node in the ROS domain of that env's lane."""

    def __init__(self, node_name: str, lanes: Mapping[str, int], **kwargs: Any):
        super().__init__(node_name, **kwargs)
        self._lanes = dict(lanes)
        self._lane_nodes: dict[int, SupervisorNode] = {}
        for domain in sorted(set(self._lanes.values()) - {self.context.get_domain_id()}):
            context = Context()
            rclpy.init(context=context, domain_id=domain)
            node = SupervisorNode(f"{node_name}_lane_{domain}", context=context)
            node.start_spinning()
            self._lane_nodes[domain] = node

    def create_client(self, srv_type: type, srv_name: str, **kwargs: Any) -> Client:
        """Client on the node of the lane whose env node owns srv_name, on this node for every other service."""
        for env_node, domain in self._lanes.items():
            if srv_name.startswith(f"{env_node}/") and domain in self._lane_nodes:
                return self._lane_nodes[domain].create_client(srv_type, srv_name, **kwargs)
        return super().create_client(srv_type, srv_name, **kwargs)

    def destroy_node(self):
        for node in self._lane_nodes.values():
            context = node.context
            node.destroy_node()
            rclpy.shutdown(context=context)
        self._lane_nodes.clear()
        super().destroy_node()
