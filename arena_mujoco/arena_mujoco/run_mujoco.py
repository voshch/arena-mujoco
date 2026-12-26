"""MuJoCo simulation server entry point."""

import faulthandler
import os
import signal
import sys
import threading
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import rosgraph_msgs.msg  # noqa: E402
import std_srvs.srv  # noqa: E402
from arena_mujoco_msgs.srv import SetLoopRates, Step  # noqa: E402
from arena_rclpy_mixins.step_socket import OnExecutor, enabled, serve, socket_path
from rclpy.executors import ExternalShutdownException  # noqa: E402

import arena_mujoco.control  # noqa: F401, E402 (registers pre_compile + post_spawn + pump hooks at import time)
import arena_mujoco.object_poses  # noqa: F401, E402 (registers a pump hook at import time)
import arena_mujoco.odom  # noqa: F401, E402 (registers post_spawn + pump hooks at import time)
import arena_mujoco.sensors  # noqa: E402
from arena_mujoco import context, hooks  # noqa: E402
from arena_mujoco.lights import lighting  # noqa: E402
from arena_mujoco.render_only import RenderController
from arena_mujoco.scene import LoopRates, SceneStore, parse_capture_size  # noqa: E402
from arena_mujoco.scene_node import SceneNode
from arena_mujoco.services.SpawnCeilings import CEILING_GROUP  # noqa: E402
from arena_mujoco.services.utils import SERVICE_QOS  # noqa: E402
from arena_mujoco.stamp import make_stamp
from arena_mujoco.viewport.cutaway import HIDDEN_GROUP, grouped
from arena_mujoco.viewport.surface import Viewport  # noqa: E402

try:
    import mujoco.viewer as _mj_viewer
except Exception:  # noqa: BLE001 - a missing GL stack must not break headless runs
    _mj_viewer = None

_VIEWER_PERIOD_S = 1.0 / 30.0
_VIEWER_COPY_TIMEOUT_S = 5.0

_VIEWER_ENV = 0
_VIEWER_ELEVATION_DEG = -50.0
_VIEWER_MIN_DISTANCE_M = 4.0
_PARKED_BELOW_Z = -100.0


def _arg_bool(name: str, default: bool) -> bool:
    """Parse a boolean CLI argument in --name value or name:=value form."""
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1].lower() in ('true', '1')
    prefix = f"{name.lstrip('-')}:="
    for arg in sys.argv:
        if arg.startswith(prefix):
            return arg[len(prefix) :].lower() in ('true', '1')
    return default


def _arg_str(name: str, default: str) -> str:
    """Read a string CLI argument in --name value or name:=value form."""
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    prefix = f"{name.lstrip('-')}:="
    for arg in sys.argv:
        if arg.startswith(prefix):
            return arg[len(prefix) :]
    return default


class MujocoController(SceneNode):
    """ROS 2 node that exposes MuJoCo simulation control services."""

    def __init__(self, scene_store: SceneStore, headless: bool = False, viewport: bool = True) -> None:
        super().__init__(scene_store)

        self._paused = False
        self._headless = headless or _mj_viewer is None
        self._viewer = None
        self._viewer_loaded: tuple[mujoco.MjModel, mujoco.MjData] | None = None
        self._viewer_frame: tuple[mujoco.MjModel, mujoco.MjData, tuple[int, bytes]] | None = None
        self._viewer_edits = (0, b'')
        self._viewer_view: tuple[tuple[float, ...], float] | None = None
        self._viewer_idle = threading.Event()
        self._viewer_due = 0.0
        self._viewer_wake = threading.Event()
        self._viewer_thread: threading.Thread | None = None

        self.__pause_srv = self.create_service(
            std_srvs.srv.Trigger,
            'mujoco/PauseSimulation',
            self._cb_pause,
            qos_profile=SERVICE_QOS,
        )
        self.__unpause_srv = self.create_service(
            std_srvs.srv.Trigger,
            'mujoco/UnpauseSimulation',
            self._cb_unpause,
            qos_profile=SERVICE_QOS,
        )
        self.__step_srv = self.create_service(
            Step,
            'mujoco/Step',
            self._cb_step,
            qos_profile=SERVICE_QOS,
        )
        self.__set_loop_rates_srv = self.create_service(
            SetLoopRates,
            'mujoco/SetLoopRates',
            self._cb_set_loop_rates,
            qos_profile=SERVICE_QOS,
        )
        self._clock_pub = self.create_publisher(rosgraph_msgs.msg.Clock, '/clock', 10)
        self._viewport = Viewport(self, scene_store, _VIEWER_ENV, lambda: self._viewer, served=viewport)
        self._steps_per_tick = scene_store.rates.steps_per_tick
        self._timer = self.create_timer(scene_store.rates.ros, self._tick)
        self._step_socket = serve(socket_path(), OnExecutor(self, self._step_n), self.get_logger().error) if enabled() else None

    def _cb_pause(
        self,
        request: std_srvs.srv.Trigger.Request,
        response: std_srvs.srv.Trigger.Response,
    ) -> std_srvs.srv.Trigger.Response:
        self._paused = True
        self._gather.open = True
        self._publish_clock()
        response.success = True
        return response

    def _cb_unpause(
        self,
        request: std_srvs.srv.Trigger.Request,
        response: std_srvs.srv.Trigger.Response,
    ) -> std_srvs.srv.Trigger.Response:
        self._gather.finish()
        self._gather.open = False
        self._paused = False
        response.success = True
        return response

    def _cb_set_loop_rates(
        self,
        request: SetLoopRates.Request,
        response: SetLoopRates.Response,
    ) -> SetLoopRates.Response:
        self._gather.finish()
        rates = LoopRates(request.physics, request.ros, request.render)
        try:
            self._scene_store.set_rates(rates)
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
            return response
        self._steps_per_tick = rates.steps_per_tick
        self.destroy_timer(self._timer)
        self._timer = self.create_timer(rates.ros, self._tick)
        self.get_logger().info(f'loop periods: dt.physics {rates.physics} s, dt.ros {rates.ros} s, dt.render {rates.render} s')
        response.success = True
        return response

    def _cb_step(
        self,
        request: Step.Request,
        response: Step.Response,
    ) -> Step.Response:
        response.sim_time = self._step_n(int(request.n))
        response.success = True
        return response

    def _step_n(self, n: int) -> float:
        self._gather.finish()
        if self._paused:
            self._scene_store.compile_movable()
        else:
            self._scene_store.compile_dirty()
        self._advance(n)
        return self._scene_store.time

    def _tick(self) -> None:
        if not self._gather.waiting:
            self._scene_store.compile_dirty(idle=self._paused)
        if self._paused:
            hooks.run_pumps()
        else:
            self._advance(self._steps_per_tick)
        self._viewport.release()
        self._viewport.apply()
        self._update_viewer()

    def _advance(self, n: int) -> None:
        """Step every env n physics steps, draining the pumps after each tick."""
        while n > 0:
            chunk = min(n, self._steps_per_tick)
            self._scene_store.step(chunk)
            hooks.run_pumps()
            n -= chunk
            self._publish_clock()
        self._viewport.release()

    def _publish_clock(self) -> None:
        self._clock_pub.publish(rosgraph_msgs.msg.Clock(clock=make_stamp(self._scene_store.time)))

    def _update_viewer(self) -> None:
        """Hand env 0's state to the native passive viewer at most every _VIEWER_PERIOD_S wall seconds, skipping while it still draws the last one."""
        if self._headless:
            return
        now = time.monotonic()
        if now < self._viewer_due:
            return
        self._viewer_due = now + _VIEWER_PERIOD_S
        model = self._scene_store.get_model(_VIEWER_ENV)
        data = self._scene_store.get_data(_VIEWER_ENV)
        if model is None or data is None:
            return
        if self._viewer is None:
            frame = (model, mujoco.MjData(model))
            assert _mj_viewer is not None
            try:
                self._viewer = _mj_viewer.launch_passive(*frame)
            except Exception as exc:  # noqa: BLE001 - no display, fall back to headless
                self.get_logger().warn(f'MuJoCo viewer unavailable, continuing headless: {exc}')
                self._headless = True
                return
            self._viewer.opt.geomgroup[CEILING_GROUP] = 0
            self._viewer.opt.geomgroup[HIDDEN_GROUP] = 0
            self._viewer_loaded = frame
            self._viewer_frame = (*frame, (self._scene_store.model_edits(_VIEWER_ENV), b''))
            self._viewer_edits = self._viewer_frame[2]
            self._viewer_idle.set()
            self._viewer_thread = threading.Thread(target=self._draw_frames, name='mj_viewer', daemon=True)
            self._viewer_thread.start()
            self.get_logger().info('MuJoCo passive viewer attached to env 0')
        if not self._viewer.is_running():
            self._close_viewer()
            self._headless = True
            return
        if not self._viewer_idle.is_set():
            return
        if lighting(_VIEWER_ENV).dress(model, data, self._viewport.eye):
            self._scene_store.note_model_edit(_VIEWER_ENV)
        assert self._viewer_frame is not None
        shown = self._viewer_frame[1] if self._viewer_frame[0] is model else mujoco.MjData(model)
        mujoco.mj_copyData(shown, model, data)
        hidden = self._viewport.hidden_in_viewer(model, data)
        edits = (self._scene_store.model_edits(_VIEWER_ENV), hidden.tobytes())
        self._viewer_frame = (model, shown, edits)
        self._viewer_idle.clear()
        if not len(hidden) or (edits == self._viewer_edits and self._viewer_loaded is not None and self._viewer_loaded[0] is model):
            self._viewer_wake.set()
            return
        with grouped(model, hidden):
            self._viewer_wake.set()
            self._viewer_idle.wait(_VIEWER_COPY_TIMEOUT_S)

    def _draw_frames(self) -> None:
        """Viewer thread: show each handed-over frame, loading the model first when a recompile swapped it."""
        while True:
            self._viewer_wake.wait()
            self._viewer_wake.clear()
            viewer, frame, loaded = self._viewer, self._viewer_frame, self._viewer_loaded
            if viewer is None or frame is None or loaded is None:
                return
            model, shown, edits = frame
            if loaded[0] is not model:
                sim = viewer._get_sim()  # noqa: SLF001 - the only entry to swap a passive viewer's model
                if sim is None:
                    return
                sim.load(model, shown, '')
                self._viewer_loaded = (model, shown)
                self._viewer_edits = edits
                self._frame_world(viewer, model, shown)
            viewer.sync(state_only=edits == self._viewer_edits)
            self._viewer_edits = edits
            self._viewer_idle.set()

    def _frame_world(self, viewer: "mujoco.viewer.Handle", model: mujoco.MjModel, shown: mujoco.MjData) -> None:
        """Point the free camera at everything standing in the env, unless the user moved it since the last framing."""
        camera = viewer.cam
        if self._viewer_view is not None and (tuple(camera.lookat), camera.distance) != self._viewer_view:
            return
        standing = (model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE) & (shown.geom_xpos[:, 2] > _PARKED_BELOW_Z)
        if not standing.any():
            return
        low = shown.geom_xpos[standing].min(axis=0)
        high = shown.geom_xpos[standing].max(axis=0)
        with viewer.lock():
            camera.lookat[:] = (low + high) / 2.0
            camera.distance = max(float(np.linalg.norm((high - low)[:2])), _VIEWER_MIN_DISTANCE_M)
            camera.elevation = _VIEWER_ELEVATION_DEG
        self._viewer_view = (tuple(camera.lookat), camera.distance)

    def _close_viewer(self) -> None:
        viewer, self._viewer = self._viewer, None
        self._viewer_wake.set()
        if self._viewer_thread is not None:
            self._viewer_thread.join(timeout=2.0)
            self._viewer_thread = None
        if viewer is not None:
            viewer.close()
        self._viewer_loaded = None
        self._viewer_frame = None
        self._viewer_view = None

    def destroy_node(self) -> None:
        if self._step_socket is not None:
            self._step_socket.close()
        self._close_viewer()
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    """Initialize MuJoCo server node and spin."""
    headless = _arg_bool('--headless', False)
    capture_size = parse_capture_size(_arg_str('--viewport.resolution', ''))

    faulthandler.register(signal.SIGUSR1, all_threads=True)

    scene_store = SceneStore(capture_size)
    context.set_scene_store(scene_store)

    rclpy.init(args=[])
    controller: SceneNode
    if _arg_bool('--render_only', False):
        hooks.clear()
        controller = RenderController(scene_store)
    else:
        controller = MujocoController(scene_store, headless=headless, viewport=_arg_bool('--viewport', True))
    hooks.set_node(controller)
    arena_mujoco.sensors.install_sensor_hooks()

    try:
        rclpy.spin(controller)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        controller.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
