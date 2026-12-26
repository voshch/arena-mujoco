"""One build of the world for robots that are spawned together while the sim is paused."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.task import Future

if TYPE_CHECKING:
    from collections.abc import Callable

    import rclpy.node

    from arena_mujoco.scene import SceneStore

_T = TypeVar('_T')
_QUIET_S = 0.01


@dataclass
class _Request:
    """The bodies one request added and what it does once they are built."""

    names: set[str]
    built: Callable[[], None]
    answer: Future = field(default_factory=Future)


class Gather:
    """Holds the answers of requests back until one build has taken all of their additions, once none has come for quiet_s or a tenth of the last build."""

    def __init__(self, node: rclpy.node.Node, store: SceneStore) -> None:
        self.open = False
        self.quiet_s = _QUIET_S
        self._node = node
        self._store = store
        self._waiting: dict[int, list[_Request]] = {}
        self._quiet = node.create_timer(_QUIET_S, self.finish, callback_group=ReentrantCallbackGroup(), clock=Clock(clock_type=ClockType.STEADY_TIME))
        self._quiet.cancel()

    @property
    def waiting(self) -> bool:
        return bool(self._waiting)

    async def add(self, env_id: int, add: Callable[[], _T], built: Callable[[], None]) -> _T | None:
        """What add returned once a build holds the bodies it added, None with nothing of it left in the spec when the gather is closed, add failed or the build was rejected."""
        if not self.open:
            return None
        before = self._store.pending_names(env_id)
        try:
            result = add()
        except Exception:  # noqa: BLE001 - the caller runs into it again on its own
            for name in self._store.pending_names(env_id) - before:
                self._store.remove(env_id, name)
            self.finish()
            return None
        request = _Request(self._store.pending_names(env_id) - before, built)
        self._waiting.setdefault(env_id, []).append(request)
        self._quiet.timer_period_ns = int(1e9 * max(self.quiet_s, self._store.quiet_s(env_id)))
        self._quiet.reset()
        if await request.answer:
            return result
        self.finish()
        return None

    def finish(self) -> None:
        """Build every env with waiting requests now and settle their answers."""
        self._quiet.cancel()
        waiting, self._waiting = self._waiting, {}
        for env_id, requests in waiting.items():
            self._settle(env_id, requests)

    def _settle(self, env_id: int, requests: list[_Request]) -> None:
        added = self._store.pending_names(env_id)
        try:
            self._store.build(env_id)
        except ValueError as exc:
            if lost := added.difference(*(request.names for request in requests)):
                self._node.get_logger().error(f'env {env_id}: {", ".join(sorted(lost))} lost, added together with something that does not compile: {exc}')
            for request in requests:
                request.answer.set_result(False)
            return
        for request in requests:
            request.built()
            request.answer.set_result(True)


_gather: Gather | None = None


def set_gather(gather: Gather | None) -> None:
    """Install the process-wide Gather, called once during node startup."""
    global _gather
    _gather = gather


def get_gather() -> Gather | None:
    """Return the installed Gather, None if it was never set."""
    return _gather


__all__ = ['Gather', 'get_gather', 'set_gather']
