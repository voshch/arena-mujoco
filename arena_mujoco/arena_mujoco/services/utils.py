"""Service registration helper."""

from collections.abc import Awaitable, Callable
from typing import Any

import rclpy.node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from arena_mujoco.gather import get_gather

SERVICE_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1000, reliability=ReliabilityPolicy.RELIABLE)


class Service:
    """Descriptor for a single ROS 2 service registration. Its callback runs after the build other requests wait for, shared takes the request into that build."""

    def __init__(self, srv_type: type, srv_name: str, callback: Callable[..., object], shared: Callable[..., Awaitable[object]] | None = None) -> None:
        self._shared = shared
        self.kwargs: dict[str, object] = {
            'srv_type': srv_type,
            'srv_name': srv_name,
            'callback': callback,
        }

    def create(self, node: rclpy.node.Node) -> None:
        """Register this service on node."""
        if self._shared is not None:
            node.create_service(**{**self.kwargs, 'callback': self._shared}, callback_group=ReentrantCallbackGroup(), qos_profile=SERVICE_QOS)  # type: ignore[arg-type]
            return
        node.create_service(**{**self.kwargs, 'callback': self._run}, qos_profile=SERVICE_QOS)  # type: ignore[arg-type]

    def _run(self, request: Any, response: Any) -> object:  # noqa: ANN401
        if gather := get_gather():
            gather.finish()
        return self.kwargs['callback'](request, response)  # type: ignore[operator]
