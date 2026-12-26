import math

import mujoco
import numpy as np
import pytest
from arena_mujoco_msgs.msg import Prim, Scale
from geometry_msgs.msg import Point, Pose as PoseMsg, Quaternion

from arena_mujoco import context
from arena_mujoco.mesh_mat import add_box_body
from arena_mujoco.scene import SceneStore
from arena_mujoco.services.SpawnPrims import _add_prim
from arena_mujoco.viewport.camera import Lens, extent_of, render
from arena_mujoco.viewport.controller import Pose, look_at
from arena_mujoco.viewport.cutaway import Cutaway, park

_EYE = (-8.0, 0.0, 6.0)
_POSE = Pose(_EYE, look_at(_EYE, (2.0, 0.0, 0.0)))
_UPRIGHT = (1.0, 0.0, 0.0, 0.0)


@pytest.fixture
def room() -> SceneStore:
    """Walls 0 and 3 across the view at x = 0 and 4, wall 0 in two pieces with a frame, and an object named like a wall."""
    store = SceneStore(capture_size=(160, 120))
    store.ensure_env(0)
    for name, pos, size in (
        ('env_0/Walls/wall_0_0', (0.0, -2.5, 1.5), (0.2, 3.0, 3.0)),
        ('env_0/Walls/wall_0_1', (0.0, 2.5, 1.5), (0.2, 3.0, 3.0)),
        ('env_0/Walls/wall_0_obj_0', (0.0, 0.0, 2.8), (0.2, 2.0, 0.4)),
        ('env_0/Walls/wall_3_0', (4.0, 0.0, 1.5), (0.2, 8.0, 3.0)),
        ('env_0/wall_7_0', (-1.0, 0.0, 0.5), (0.2, 2.0, 1.0)),
    ):
        store.add_body(0, lambda spec, name=name, pos=pos, size=size: add_box_body(spec, name, pos, _UPRIGHT, size))
    store.recompile(0)
    mujoco.mj_forward(store.get_model(0), store.get_data(0))
    return store


def _bodies(store: SceneStore, geoms: np.ndarray) -> set[str]:
    model = store.get_model(0)
    return {model.body(model.geom_bodyid[geom]).name for geom in geoms}


def _hidden(store: SceneStore, depth: int) -> np.ndarray:
    cutaway = Cutaway()
    cutaway.depth = depth
    return cutaway.hidden(store.get_model(0), store.get_data(0), _POSE, extent_of(_POSE, Lens(), 4.0 / 3.0))


def test_a_wall_hides_with_every_piece_and_frame_of_it(room):
    assert _bodies(room, _hidden(room, 1)) == {'env_0_Walls_wall_0_0', 'env_0_Walls_wall_0_1', 'env_0_Walls_wall_0_obj_0'}


def test_a_door_leaf_hides_like_a_wall_and_only_while_it_blocks_the_view(room):
    context.set_scene_store(room)
    pose = PoseMsg(position=Point(z=1.3), orientation=Quaternion(w=1.0))
    assert _add_prim(0, Prim(name='env_0/front_door', pose=pose, scale=Scale(x=0.1, y=2.0, z=2.6), is_static=True, in_wall=True))
    room.recompile(0)
    model, data = room.get_model(0), room.get_data(0)
    mujoco.mj_forward(model, data)
    cutaway = Cutaway()
    cutaway.depth = 1
    extent = extent_of(_POSE, Lens(), 4.0 / 3.0)
    assert 'env_0_front_door' in _bodies(room, cutaway.hidden(model, data, _POSE, extent))
    data.geom_xpos[model.body('env_0_front_door').geomadr[0], 1] = 30.0
    assert 'env_0_front_door' not in _bodies(room, cutaway.hidden(model, data, _POSE, extent))


def test_depth_zero_hides_nothing(room):
    assert len(_hidden(room, 0)) == 0


def test_walls_follow_the_camera_and_a_recompile(room):
    cutaway = Cutaway()
    cutaway.depth = 1
    model, data = room.get_model(0), room.get_data(0)
    assert len(cutaway.hidden(model, data, _POSE, extent_of(_POSE, Lens(), 1.0))) == 3
    behind = Pose((12.0, 0.0, 6.0), look_at((12.0, 0.0, 6.0), (2.0, 0.0, 0.0)))
    assert _bodies(room, cutaway.hidden(model, data, behind, extent_of(behind, Lens(), 1.0))) == {'env_0_Walls_wall_3_0'}
    room.remove_by_prefix(0, 'env_0/Walls/wall_0')
    room.recompile(0)
    mujoco.mj_forward(room.get_model(0), room.get_data(0))
    assert len(cutaway.hidden(room.get_model(0), room.get_data(0), _POSE, extent_of(_POSE, Lens(), 1.0))) == 0


def test_the_lidar_and_the_next_camera_keep_the_wall_a_capture_hides(room):
    model, data = room.get_model(0), room.get_data(0)
    try:
        renderer = mujoco.Renderer(model, 120, 160)
    except Exception as exc:
        pytest.skip(f'no offscreen GL: {exc}')
    pose, lens = _POSE, Lens()
    full = render(renderer, data, pose, lens, mujoco.MjvOption())
    cutaway = Cutaway()
    cutaway.depth = 1
    geom = np.zeros(1, dtype=np.int32)
    before = mujoco.mj_ray(model, data, np.array([-2.0, 2.5, 1.5]), np.array([1.0, 0.0, 0.0]), None, 1, -1, geom)
    cut = render(renderer, data, pose, lens, mujoco.MjvOption(), cutaway=cutaway)
    after = mujoco.mj_ray(model, data, np.array([-2.0, 2.5, 1.5]), np.array([1.0, 0.0, 0.0]), None, 1, -1, geom)
    again = render(renderer, data, pose, lens, mujoco.MjvOption())
    renderer.close()
    assert not np.array_equal(full, cut)
    assert np.array_equal(full, again)
    assert before == after == pytest.approx(1.9)


def test_parked_walls_leave_the_viewer_and_stay_in_the_sim(room):
    model, data = room.get_model(0), room.get_data(0)
    hidden = _hidden(room, 1)
    before = data.geom_xpos.copy()
    shown = mujoco.MjData(model)
    mujoco.mj_copyData(shown, model, data)
    park(shown, hidden)
    assert set(np.flatnonzero(shown.geom_xpos[:, 2] < -100.0)) == set(hidden)
    assert np.array_equal(data.geom_xpos, before)


def test_a_perspective_extent_is_the_tangent_of_the_half_angle():
    extent = extent_of(Pose(), Lens(hfov=math.pi / 2), 2.0)
    assert (extent.width, extent.height) == pytest.approx((1.0, 0.5))
