"""MuJoCo's own window, drawing the model and data it was given in place."""

from __future__ import annotations

import atexit
import contextlib
import queue
import threading

import glfw
import mujoco
import mujoco.viewer

_Simulate = mujoco.viewer._Simulate  # noqa: SLF001 - launch_passive keeps a copy of every model it ever loaded
_EXIT_TIMEOUT_S = 5.0


def open_window(model: mujoco.MjModel, data: mujoco.MjData) -> mujoco.viewer.Handle:
    """A window on model and data, both read on its own thread under handle.lock(). Raises when no window can be opened."""
    opened: queue.Queue[mujoco.viewer.Handle | Exception] = queue.Queue(1)
    thread = threading.Thread(target=_run, args=([(model, data)], opened), name='mj_window', daemon=True)
    thread.start()
    handle = opened.get()
    if isinstance(handle, Exception):
        raise handle
    atexit.register(_finish, handle, thread)
    return handle


def _finish(handle: mujoco.viewer.Handle, thread: threading.Thread) -> None:
    """End the window thread before GLFW, which asserts when a thread still holds a context."""
    with contextlib.suppress(mujoco.UnexpectedError):
        handle.close()
    thread.join(_EXIT_TIMEOUT_S)
    if not thread.is_alive():
        glfw.terminate()


def load(handle: mujoco.viewer.Handle, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Show another model, blocking until the window let go of the one before. False when the window is closed."""
    sim = handle._get_sim()  # noqa: SLF001 - the only entry to swap a window's model
    if sim is None:
        return False
    sim.load(model, data, '')
    return True


def _run(first: list[tuple[mujoco.MjModel, mujoco.MjData]], opened: queue.Queue[mujoco.viewer.Handle | Exception]) -> None:
    """Window thread. Empties first, so that no reference to the first model outlives its turn."""
    camera, option, perturb = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.MjvPerturb()
    try:
        if not glfw.init():
            raise mujoco.FatalError('could not initialize GLFW')
        sim = _Simulate(camera, option, perturb, None, True, None)
        sim.ui0_enable = sim.ui1_enable = False
    except Exception as exc:  # noqa: BLE001 - handed to the caller of open_window
        opened.put(exc)
        return

    def _first_load() -> None:
        try:
            sim.load(*first.pop(), '')
        except Exception as exc:  # noqa: BLE001 - handed to the caller of open_window
            opened.put(exc)
            sim.exit()
            return
        opened.put(mujoco.viewer.Handle(sim, camera, option, perturb, None))

    loader = threading.Thread(target=_first_load, name='mj_window_load', daemon=True)
    loader.start()
    sim.render_loop()
    loader.join(_EXIT_TIMEOUT_S)
    if loader.is_alive():
        glfw.destroy_window(glfw.get_current_context())
        opened.put(mujoco.FatalError('the window closed before it showed the model'))
        return
    sim.destroy()
