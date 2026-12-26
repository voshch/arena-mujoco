from __future__ import annotations

import ctypes
import gc
import os
import threading
import time
import weakref

import mujoco
import numpy as np
import pytest

window = pytest.importorskip('arena_mujoco.viewport.window')

_TEXTURE = 2048
_TEXTURES = 6
_LIBC = ctypes.CDLL('libc.so.6')
_XA_CARDINAL = 6
_CLIENT_MESSAGE = 33


def _model(shift: float) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    for index in range(_TEXTURES):
        texture = spec.add_texture(name=f't{index}', type=mujoco.mjtTexture.mjTEXTURE_2D, width=_TEXTURE, height=_TEXTURE, nchannel=3)
        texture.data = np.full(_TEXTURE * _TEXTURE * 3, index, dtype=np.uint8).tobytes()
        material = spec.add_material(name=f'm{index}')
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f't{index}'
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.4], pos=[index, shift, 0.0], material=f'm{index}')
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _resident_mb() -> float:
    _LIBC.malloc_trim(0)
    with open('/proc/self/status') as status:
        return next(int(line.split()[1]) / 1024 for line in status if line.startswith('RssAnon'))


@pytest.fixture
def handle():
    try:
        opened = window.open_window(*_model(0.0))
    except Exception as exc:
        pytest.skip(f'no display: {exc}')
    yield opened
    opened.close()


def test_a_window_keeps_no_model_it_was_shown_before(handle):
    size_mb = _TEXTURES * _TEXTURE * _TEXTURE * 3 / 1e6
    for shift in range(1, 4):
        assert window.load(handle, *_model(float(shift)))
    before = _resident_mb()
    for shift in range(4, 12):
        assert window.load(handle, *_model(float(shift)))
    assert _resident_mb() - before < 2 * size_mb


def test_a_window_lets_go_of_the_model_it_opened_with():
    model, data = _model(0.0)
    first = weakref.ref(model)
    try:
        opened = window.open_window(model, data)
    except Exception as exc:
        pytest.skip(f'no display: {exc}')
    try:
        del model, data
        assert window.load(opened, *_model(1.0))
        gc.collect()
        assert first() is None
    finally:
        opened.close()


class _ClientMessage(ctypes.Structure):
    _fields_ = [
        ('type', ctypes.c_int),
        ('serial', ctypes.c_ulong),
        ('send_event', ctypes.c_int),
        ('display', ctypes.c_void_p),
        ('window', ctypes.c_ulong),
        ('message_type', ctypes.c_ulong),
        ('format', ctypes.c_int),
        ('data', ctypes.c_long * 5),
        ('padding', ctypes.c_long * 12),
    ]


def _owner(x11: ctypes.CDLL, display: ctypes.c_void_p, window_id: int) -> int | None:
    """Process id a window states in _NET_WM_PID, None for one that states none."""
    kind, layout, count, left = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_ulong(), ctypes.c_ulong()
    value = ctypes.POINTER(ctypes.c_ulong)()
    pid_atom = ctypes.c_ulong(x11.XInternAtom(display, b'_NET_WM_PID', 0))
    results = (ctypes.byref(result) for result in (kind, layout, count, left, value))
    x11.XGetWindowProperty(display, ctypes.c_ulong(window_id), pid_atom, ctypes.c_long(0), ctypes.c_long(1), 0, ctypes.c_ulong(_XA_CARDINAL), *results)
    if not value:
        return None
    owner = int(value[0]) if count.value else None
    x11.XFree(value)
    return owner


def _close_own_on_sight(done: threading.Event, left: list[int]) -> None:
    """Ask the MuJoCo windows of this process to close, as a window manager does, from the moment they exist. Left holds the ones still there at the last look."""
    x11 = ctypes.CDLL('libX11.so.6')
    x11.XOpenDisplay.restype = x11.XSetErrorHandler.restype = ctypes.c_void_p
    x11.XDefaultRootWindow.restype = x11.XInternAtom.restype = ctypes.c_ulong
    display = ctypes.c_void_p(x11.XOpenDisplay(None))
    protocols, delete = x11.XInternAtom(display, b'WM_PROTOCOLS', 0), x11.XInternAtom(display, b'WM_DELETE_WINDOW', 0)
    ignore = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(lambda *_: 0)
    previous = x11.XSetErrorHandler(ignore)
    try:
        while not done.is_set():
            root, parent, children, count = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.POINTER(ctypes.c_ulong)(), ctypes.c_uint()
            x11.XQueryTree(display, ctypes.c_ulong(x11.XDefaultRootWindow(display)), *(ctypes.byref(value) for value in (root, parent, children, count)))
            left[:] = [window_id for window_id in children[: count.value] if _owner(x11, display, window_id) == os.getpid()]
            for window_id in left:
                message = _ClientMessage(type=_CLIENT_MESSAGE, send_event=1, window=window_id, message_type=protocols, format=32)
                message.data[0] = delete
                x11.XSendEvent(display, ctypes.c_ulong(window_id), 0, ctypes.c_long(0), ctypes.byref(message))
            if children:
                x11.XFree(children)
            x11.XSync(display, 0)
    finally:
        x11.XSync(display, 0)
        x11.XSetErrorHandler(ctypes.c_void_p(previous))
        x11.XCloseDisplay(display)


def test_a_window_closed_before_its_first_load_raises_instead_of_hanging(handle):
    if not os.environ.get('DISPLAY'):
        pytest.skip('no X display')
    handle.close()
    done = threading.Event()
    left: list[int] = []
    closer = threading.Thread(target=_close_own_on_sight, args=(done, left), daemon=True)
    closer.start()
    outcome = []

    def _open() -> None:
        try:
            outcome.append(window.open_window(*_model(0.0)))
        except Exception as exc:
            outcome.append(exc)

    opening = threading.Thread(target=_open, daemon=True)
    opening.start()
    opening.join(30.0)
    time.sleep(0.5)
    done.set()
    closer.join()
    assert outcome
    assert isinstance(outcome[0], mujoco.FatalError) or not outcome[0].is_running()
    assert not left


def test_a_first_load_that_fails_raises(handle):
    handle.close()
    model, _ = _model(0.0)
    with pytest.raises(TypeError):
        window.open_window(model, None)


def test_a_closed_window_takes_no_model(handle):
    handle.close()
    deadline = time.monotonic() + 10.0
    while handle.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not window.load(handle, *_model(1.0))
