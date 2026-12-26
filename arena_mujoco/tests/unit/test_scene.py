import ctypes
import gc
import time
import io
import logging
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from arena_mujoco.scene import _LIBC, MOVING_BODY_KG, LoopRates, MeshAsset, RejectedBodies, SceneStore


def _box(name: str, pos: tuple[float, float, float], free: bool = False):
    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name=name, pos=list(pos))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        if free:
            body.add_freejoint().name = f'{name}_free'
        return body

    return build


def test_wire_names_resolve_after_sanitizing(store: SceneStore):
    name = store.add_body(0, _box('env_0/Obstacles/box-1', (1.0, 0.0, 0.1)))
    store.recompile(0)
    assert name == 'env_0_Obstacles_box_1'
    assert store.find(0, 'env_0/Obstacles/box-1')
    assert store.get_body_pose(0, 'env_0/Obstacles/box-1')[0] == pytest.approx((1.0, 0.0, 0.1))


def test_prefix_delete_keeps_other_namespaces(store: SceneStore):
    store.add_body(0, _box('env_0/Walls/a', (1.0, 0.0, 0.1)))
    store.add_body(0, _box('env_0/Walls/b', (2.0, 0.0, 0.1)))
    store.add_body(0, _box('env_0/Obstacles/c', (3.0, 0.0, 0.1)))
    assert store.remove_by_prefix(0, 'env_0/Walls') == 2
    store.recompile(0)
    assert not store.find(0, 'env_0/Walls/a')
    assert store.find(0, 'env_0/Obstacles/c')


def test_empty_prefix_deletes_every_body(store: SceneStore):
    store.add_body(0, _box('env_0/Walls/a', (1.0, 0.0, 0.1)))
    store.add_body(0, _box('env_0/Obstacles/c', (3.0, 0.0, 0.1)))
    assert store.remove_by_prefix(0, '') == 2
    store.recompile(0)
    assert store.get_model(0).nbody == 1


def test_clearing_an_env_empties_it_and_leaves_the_others_alone(store: SceneStore):
    store.ensure_env(1)
    for env_id in (0, 1):
        store.add_body(env_id, _box(f'env_{env_id}/Obstacles/crate', (1.0, 0.0, 0.1)))
        store.recompile(env_id)
    store.step(5)
    other = store.get_model(1)
    assert store.clear(0)
    assert not store.find(0, 'env_0/Obstacles/crate')
    assert store.get_model(0).nbody == 1
    assert store.get_model(1) is other
    assert store.find(1, 'env_1/Obstacles/crate')
    assert store.get_data(0).time == pytest.approx(store.time)
    assert not store.clear(0)
    store.add_body(0, _box('env_0/Obstacles/crate', (2.0, 0.0, 0.1)))
    store.recompile(0)
    assert store.get_body_pose(0, 'env_0/Obstacles/crate')[0] == pytest.approx((2.0, 0.0, 0.1))


def test_moved_static_body_stays_moved_across_a_recompile(store: SceneStore):
    store.add_body(0, _box('env_0/Obstacles/crate', (1.0, 0.0, 0.1)))
    store.recompile(0)
    assert store.set_body_pose(0, 'env_0/Obstacles/crate', (4.0, 5.0, 0.1), (0.0, 0.0, 0.0, 1.0))
    store.add_body(0, _box('late', (9.0, 9.0, 0.1)))
    store.recompile(0)
    mujoco.mj_forward(store.get_model(0), store.get_data(0))
    pos, quat = store.get_body_pose(0, 'env_0/Obstacles/crate')
    assert pos == pytest.approx((4.0, 5.0, 0.1))
    assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_model_edits_count_static_moves_but_not_free_body_moves(store: SceneStore):
    store.add_body(0, _box('crate', (1.0, 0.0, 0.1)))
    store.add_body(0, _box('mover', (0.0, 0.0, 1.0), free=True))
    store.recompile(0)
    assert store.model_edits(0) == 0
    store.set_body_pose(0, 'mover', (4.0, 5.0, 0.1), (1.0, 0.0, 0.0, 0.0))
    assert store.model_edits(0) == 0
    store.set_body_pose(0, 'crate', (4.0, 5.0, 0.1), (1.0, 0.0, 0.0, 0.0))
    assert store.model_edits(0) == 1
    assert store.model_edits(7) == 0


def test_recompile_carries_named_free_joint_state(store: SceneStore):
    store.add_body(0, _box('mover', (0.0, 0.0, 1.0), free=True))
    store.recompile(0)
    store.set_body_pose(0, 'mover', (4.0, 5.0, 0.1), (1.0, 0.0, 0.0, 0.0))
    store.step(5)
    mujoco.mj_forward(store.get_model(0), store.get_data(0))
    before = store.get_body_pose(0, 'mover')[0]
    store.add_body(0, _box('late', (9.0, 9.0, 0.1)))
    store.recompile(0)
    assert store.get_body_pose(0, 'mover')[0] == pytest.approx(before, abs=1e-6)


def test_step_advances_one_clock_for_every_env(store: SceneStore):
    store.step(10)
    store.ensure_env(1)
    store.step(15)
    assert store.time == pytest.approx(25 * store.rates.physics)
    assert store.get_clock_time(0) == store.get_clock_time(1) == store.time
    assert store.get_data(1).time == pytest.approx(store.time)


def test_mocap_pool_moves_and_recycles_without_recompiling(store: SceneStore):
    handles = store.alloc_mocap(0, 3)
    model = store.get_model(0)
    store.set_mocap_pose(0, handles[1], (2.0, 3.0, 0.85), (1.0, 0.0, 0.0, 0.0))
    store.step(1)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'env0_mocap_1')
    assert tuple(store.get_data(0).xpos[body]) == pytest.approx((2.0, 3.0, 0.85))
    store.free_mocap(0, handles[1])
    store.step(1)
    assert store.get_data(0).xpos[body][2] == pytest.approx(-1000.0)
    assert store.get_model(0) is model


def test_mocap_capsule_blocks_a_ray_at_lidar_height(store: SceneStore):
    handle = store.alloc_mocap(0, 1)[0]
    store.set_mocap_pose(0, handle, (3.0, 0.0, 0.85), (1.0, 0.0, 0.0, 0.0))
    store.step(1)
    geomid = np.array([-1], dtype=np.int32)
    dist = mujoco.mj_ray(store.get_model(0), store.get_data(0), np.array([0.0, 0.0, 0.3]), np.array([1.0, 0.0, 0.0]), None, 1, -1, geomid)
    assert dist == pytest.approx(2.75, abs=1e-3)


def test_mocap_capsule_never_pushes_a_body_it_overlaps(store: SceneStore):
    handle = store.alloc_mocap(0, 1)[0]
    store.add_body(0, _box('robot', (0.0, 0.0, 0.85), free=True))
    store.recompile(0)
    store.set_mocap_pose(0, handle, (0.0, 0.0, 0.85), (1.0, 0.0, 0.0, 0.0))
    store.get_model(0).opt.gravity[:] = 0.0
    store.step(50)
    assert store.get_body_pose(0, 'robot')[0] == pytest.approx((0.0, 0.0, 0.85), abs=1e-6)


def _flat_box(spec: mujoco.MjSpec) -> mujoco.MjsBody:
    body = spec.worldbody.add_body(name='flat')
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.0])
    return body


def test_uncompilable_additions_are_dropped_and_the_env_keeps_working(store: SceneStore):
    store.add_body(0, _box('kept', (1.0, 0.0, 0.1)))
    store.recompile(0)

    cache = store.asset_cache(0)

    def tinted(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        material = spec.add_material(name='tint')
        cache.add(('rgba', 'tint'), material)
        return _box('tinted', (2.0, 0.0, 0.1))(spec)

    store.add_body(0, tinted)
    store.add_body(0, _flat_box)
    with pytest.raises(RejectedBodies):
        store.recompile(0)

    assert store.find(0, 'kept')
    assert not store.find(0, 'tinted')
    assert not store.find(0, 'flat')
    assert cache.get(('rgba', 'tint')) is None
    assert store.get_model(0).nmat == 0

    store.add_body(0, _box('later', (3.0, 0.0, 0.1)))
    store.recompile(0)
    assert store.get_model(0).nbody == 3


def test_discarding_pending_bodies_also_drops_what_references_them(store: SceneStore):
    def robot(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name='robot')
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        body.add_joint(name='wheel', type=mujoco.mjtJoint.mjJNT_HINGE)
        body.add_site(name='imu')
        actuator = spec.add_actuator()
        actuator.name = 'drive'
        actuator.target = 'wheel'
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        gyro = spec.add_sensor()
        gyro.name = 'gyro'
        gyro.type = mujoco.mjtSensor.mjSENS_GYRO
        gyro.objtype = mujoco.mjtObj.mjOBJ_SITE
        gyro.objname = 'imu'
        return body

    store.add_body(0, robot)
    store.discard_pending(0)
    model = store.get_model(0)
    assert (model.nbody, model.nu, model.nsensor) == (1, 0, 0)
    assert not store.find(0, 'robot')


def _tread(name: str, pos: tuple[float, float, float]):
    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name=name, pos=list(pos))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.05])
        return body

    return build


def _settled_pos(store: SceneStore, name: str) -> tuple[float, float, float]:
    mujoco.mj_forward(store.get_model(0), store.get_data(0))
    return store.get_body_pose(0, name)[0]


def test_moving_box_travels_at_its_velocity_and_carries_a_box_resting_on_it(store: SceneStore):
    store.add_body(0, _tread('tread', (0.0, 0.0, 1.0)), velocity=(0.5, 0.0, 0.2))
    store.add_body(0, _box('load', (0.0, 0.0, 1.15), free=True))
    store.recompile(0)
    store.step(500)
    assert _settled_pos(store, 'tread') == pytest.approx((0.5, 0.0, 1.2), abs=1e-3)
    assert _settled_pos(store, 'load') == pytest.approx((0.5, 0.0, 1.35), abs=0.03)
    assert store.get_model(0).body_mass[mujoco.mj_name2id(store.get_model(0), mujoco.mjtObj.mjOBJ_BODY, 'tread')] == pytest.approx(MOVING_BODY_KG)


def test_moving_box_keeps_its_drive_across_a_teleport_and_a_recompile_until_removed(store: SceneStore):
    store.add_body(0, _tread('tread', (0.0, 0.0, 1.0)), velocity=(0.5, 0.0, 0.0))
    store.add_body(0, _box('crate', (5.0, 0.0, 0.1)))
    store.recompile(0)
    assert store.set_body_velocity(0, 'tread', (0.0, -1.0, 0.0))
    assert not store.set_body_velocity(0, 'crate', (1.0, 0.0, 0.0))
    assert not store.set_body_velocity(0, 'ghost', (1.0, 0.0, 0.0))
    assert store.set_body_pose(0, 'tread', (2.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0))
    store.add_body(0, _box('late', (9.0, 9.0, 0.1)))
    store.recompile(0)
    store.step(250)
    assert _settled_pos(store, 'tread') == pytest.approx((2.0, -0.5, 1.0), abs=1e-3)
    assert store.remove(0, 'tread')
    store.recompile(0)
    assert not store.set_body_velocity(0, 'tread', (0.5, 0.0, 0.0))
    store.step(10)


def test_comb_and_moving_boxes_pass_through_each_other_but_plain_boxes_keep_default_contacts(store: SceneStore):
    store.add_body(0, _box('plate', (0.0, 0.0, 1.2)), comb=True)
    store.add_body(0, _tread('tread', (0.0, 0.0, 1.0)), velocity=(0.5, 0.0, 0.0))
    store.add_body(0, _box('crate', (5.0, 0.0, 0.1)))
    store.recompile(0)
    model = store.get_model(0)

    def contacts(name: str) -> tuple[int, int]:
        geom = model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]
        return int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])

    assert contacts('plate') == (1, 0)
    assert contacts('tread') == (1, 0)
    assert contacts('crate') == (1, 1)


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks', 'fsmblks', 'uordblks', 'fordblks', 'keepcost')]


_LIBC.mallinfo2.restype = _Mallinfo2
_LIBC.malloc.restype = ctypes.c_void_p


def _allocated_mb() -> float:
    """What malloc has handed out and not got back, whatever of it is resident."""
    gc.collect()
    info = _LIBC.mallinfo2()
    return (info.uordblks + info.hblkhd) / 2**20


def _held_mb() -> float:
    """The process's own pages, in memory or swapped out."""
    return sum(int(line.split()[1]) for line in Path('/proc/self/status').read_text().splitlines() if line.startswith(('RssAnon', 'VmSwap'))) / 1024


def test_redressing_a_pooled_body_frees_the_skins_it_wore(store: SceneStore):
    handle = store.alloc_mocap(0, 1)[0]
    verts = 60000
    rng = np.random.default_rng(0)
    vert, face = rng.random(verts * 3).tolist(), rng.integers(0, verts, verts * 3).tolist()

    def dress() -> None:
        (bone,) = store.set_bones(0, handle, 1)

        def edit(spec: mujoco.MjSpec, _body: mujoco.MjsBody) -> None:
            skin = spec.add_skin()
            skin.name = f'skin_{handle}'
            skin.vert, skin.face = vert, face
            skin.bodyname, skin.bindpos, skin.bindquat = [bone], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
            skin.vertid, skin.vertweight = [list(range(verts))], [[1.0] * verts]

        store.edit_mocap(0, handle, edit)
        store.recompile(0)

    dress()
    before = _allocated_mb()
    for _ in range(12):
        dress()
    assert len(store.get_spec(0).skins) == 1
    assert _allocated_mb() - before < 8.0  # each skin holds ~2.4 MB: kept after delete, 12 rounds grow ~30 MB


def test_discarding_a_spawn_frees_what_it_added(store: SceneStore):
    verts = 100000
    rng = np.random.default_rng(0)
    vert, face = rng.random(verts * 3).tolist(), rng.integers(0, verts, verts * 3).tolist()

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        mesh = spec.add_mesh()
        mesh.name, mesh.uservert, mesh.userface = 'hull', vert, face
        store.asset_cache(0).add(None, mesh)
        body = spec.worldbody.add_body(name='hulled')
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='hull')
        return body

    def spawn() -> None:
        store.add_body(0, build)
        store.discard_pending(0)

    spawn()
    before = _allocated_mb()
    for _ in range(12):
        spawn()
    assert not store.find(0, 'hulled')
    assert not store.get_spec(0).meshes
    assert _allocated_mb() - before < 8.0


def test_loop_rates_default_to_one_render_per_tick():
    rates = LoopRates()
    assert (rates.steps_per_tick, rates.ticks_per_render) == (10, 1)


def test_set_rates_changes_step_and_existing_model_timestep(store: SceneStore):
    store.set_rates(LoopRates(0.001, 0.02, 0.04))
    assert store.get_model(0).opt.timestep == pytest.approx(0.001)
    store.step(5)
    assert store.time == pytest.approx(0.005)
    assert (store.rates.steps_per_tick, store.rates.ticks_per_render) == (20, 2)


def test_set_rates_reaches_envs_compiled_later(store: SceneStore):
    store.set_rates(LoopRates(0.004, 0.02, 0.02))
    store.ensure_env(1)
    assert store.get_model(1).opt.timestep == pytest.approx(0.004)


@pytest.mark.parametrize(
    'rates',
    [LoopRates(0.0, 0.02, 0.02), LoopRates(0.002, 0.015, 0.015), LoopRates(0.002, 0.02, 0.03)],
)
def test_set_rates_rejects_inconsistent_periods_and_changes_nothing(store: SceneStore, rates: LoopRates):
    with pytest.raises(ValueError, match='dt\\.'):
        store.set_rates(rates)
    assert store.rates == LoopRates()
    assert store.get_model(0).opt.timestep == pytest.approx(0.002)


def _servo_arm(spec: mujoco.MjSpec) -> mujoco.MjsBody:
    base = spec.worldbody.add_body(name='arm', pos=[0.0, 0.0, 5.0])
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    base.add_freejoint().name = 'arm_free'
    link = base.add_body(name='arm_link', pos=[0.0, 0.0, 0.3])
    link.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.1])
    link.add_joint(name='elbow', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0])
    servo = spec.add_actuator(name='elbow_pos', trntype=mujoco.mjtTrn.mjTRN_JOINT, target='elbow', gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE)
    servo.gainprm = [100.0, *([0.0] * 9)]
    servo.biasprm = [0.0, -100.0, -10.0, *([0.0] * 7)]
    return base


def test_a_teleport_follows_servo_gains_switched_since_the_last_teleport(store: SceneStore):
    store.add_body(0, _servo_arm)
    store.recompile(0)
    model, data = store.get_model(0), store.get_data(0)
    servo = model.actuator('elbow_pos').id
    elbow = int(model.joint('elbow').qposadr[0])
    data.ctrl[servo] = 0.4
    assert store.set_body_pose(0, 'arm', (0.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    assert data.qpos[elbow] == pytest.approx(0.4)
    model.actuator_gainprm[servo, 0] = 0.0
    model.actuator_biasprm[servo, 1:3] = 0.0
    data.qpos[elbow] = -0.2
    assert store.set_body_pose(0, 'arm', (1.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    assert data.qpos[elbow] == pytest.approx(-0.2)
    model.actuator_gainprm[servo, 0] = 100.0
    model.actuator_biasprm[servo, 1:3] = (-100.0, -10.0)
    assert store.set_body_pose(0, 'arm', (2.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    assert data.qpos[elbow] == pytest.approx(0.4)


def _add_part(spec: mujoco.MjSpec, name: str) -> mujoco.MjsBody:
    body = spec.worldbody.add_body(name=name)
    body.add_joint(name=f'{name}_hinge')
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0.0, 0.0])
    spec.add_actuator(name=f'{name}_servo', trntype=mujoco.mjtTrn.mjTRN_JOINT, target=f'{name}_hinge')
    spec.add_exclude(bodyname1=name, bodyname2='world')
    return body


def test_removed_bodies_take_what_references_them_and_leave_the_rest(store: SceneStore):
    for name in ('old/a', 'old/b', 'new/a'):
        store.add_body(0, lambda spec, name=name: _add_part(spec, name.replace('/', '_')))
    store.recompile(0)
    assert store.remove(0, 'old/a')
    assert not store.remove(0, 'old/a')
    assert store.remove_by_prefix(0, 'old/') == 1
    store.compile_dirty()
    model = store.get_model(0)
    assert (model.nbody, model.nu, model.nexclude) == (2, 1, 1)
    assert model.body(1).name == 'new_a'


def test_a_name_removed_and_added_again_without_a_compile_between_is_the_new_body(store: SceneStore):
    store.add_body(0, _box('crate', (0.0, 0.0, 1.0)))
    store.recompile(0)
    store.remove(0, 'crate')
    store.add_body(0, _box('crate', (0.0, 0.0, 2.0)))
    store.recompile(0)
    assert store.get_model(0).nbody == 2
    assert store.get_body_pose(0, 'crate')[0] == pytest.approx((0.0, 0.0, 2.0))


def test_a_body_removed_before_its_first_compile_never_appears(store: SceneStore):
    store.add_body(0, _box('crate', (0.0, 0.0, 1.0)))
    store.remove(0, 'crate')
    store.compile_dirty()
    assert store.get_model(0).nbody == 1


def test_an_idle_server_compiles_a_row_of_removals_once_they_settle(store: SceneStore, monkeypatch: pytest.MonkeyPatch):
    now = 100.0
    monkeypatch.setattr('time.monotonic', lambda: now)
    store.add_body(0, _box('crate', (0.0, 0.0, 1.0)))
    store.recompile(0)
    model, data = store.get_model(0), store.get_data(0)
    above, down, hit = np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, -1.0]), np.zeros(1, dtype=np.int32)
    assert mujoco.mj_ray(model, data, above, down, None, 1, -1, hit, None) == pytest.approx(1.9)
    store.remove(0, 'crate')
    store.compile_dirty(idle=True)
    assert store.get_model(0).nbody == 2
    assert mujoco.mj_ray(model, data, above, down, None, 1, -1, hit, None) == pytest.approx(6.0)
    camera = mujoco.MjvCamera()
    scene = mujoco.MjvScene(model, maxgeom=100)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
    assert all(geom.objtype != mujoco.mjtObj.mjOBJ_GEOM or model.geom_bodyid[geom.objid] == 0 for geom in scene.geoms[: scene.ngeom])
    now += 1.0
    store.compile_dirty(idle=True)
    assert store.get_model(0).nbody == 1


def test_emptying_a_large_scene_costs_no_deletion_per_mesh(store: SceneStore, monkeypatch: pytest.MonkeyPatch):
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name='shelf')
        for index in range(50):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=store.asset_cache(0).add_mesh(('part', index), MeshAsset((1.0, 1.0, 1.0), vertices=(corners * (1 + index)).ravel())))
        return body

    store.add_body(0, build)
    store.recompile(0)
    assert store.get_model(0).nmesh == 50
    assert not store.get_spec(0).meshes
    store.remove(0, 'shelf')
    store.compile_dirty()
    assert store.get_model(0).nmesh == 0
    assert not store.asset_cache(0).meshes


def test_a_broken_addition_is_dropped_by_name_when_another_body_is_removed(store: SceneStore):
    lines = io.StringIO()
    handler = logging.StreamHandler(lines)
    logging.getLogger('arena_mujoco.scene').addHandler(handler)
    store.add_body(0, _box('kept', (0.0, 0.0, 1.0)))
    store.add_body(0, _box('leaving', (1.0, 0.0, 1.0)))
    store.recompile(0)
    store.add_body(0, _flat_box)
    store.remove(0, 'leaving')
    store.compile_dirty()
    logging.getLogger('arena_mujoco.scene').removeHandler(handler)
    model = store.get_model(0)
    assert [model.body(index).name for index in range(model.nbody)] == ['world', 'kept']
    assert 'flat' in lines.getvalue()


def test_what_stays_keeps_its_state_when_a_world_leaves(store: SceneStore):
    for index in range(20):
        store.add_body(0, _box(f'world/wall{index}', (5.0 + index, 0.0, 1.0)))
    store.add_body(0, _box('robot', (0.0, 0.0, 1.0), free=True))
    store.add_body(0, _box('cup', (0.0, 0.25, 1.0)))
    handle = store.alloc_mocap(0, 1)[0]
    (bone,) = store.set_bones(0, handle, 1)

    def wear(spec: mujoco.MjSpec, _body: mujoco.MjsBody) -> None:
        skin = spec.add_skin(name='shirt')
        skin.vert, skin.face = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]
        skin.bodyname, skin.bindpos, skin.bindquat = [bone], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        skin.vertid, skin.vertweight = [[0, 1, 2]], [[1.0, 1.0, 1.0]]

    store.edit_mocap(0, handle, wear)
    store.recompile(0)
    assert store.attach(0, 'robot', ['cup'], 0.2) == 'cup'
    assert store.set_body_pose(0, 'robot', (0.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    store.get_data(0).qvel[:3] = (0.5, 0.0, 0.0)
    store.step(1)
    robot, cup, speed = store.get_body_pose(0, 'robot'), store.get_body_pose(0, 'cup'), store.get_data(0).qvel.copy()
    assert store.remove_by_prefix(0, 'world/') == 20
    store.compile_dirty()
    assert store.get_model(0).nskin == 1
    assert store.get_data(0).qvel == pytest.approx(speed)
    for name, before in (('robot', robot), ('cup', cup)):
        assert np.hstack(store.get_body_pose(0, name)) == pytest.approx(np.hstack(before), abs=1e-3)
    store.step(10)
    offset = np.subtract(store.get_body_pose(0, 'cup')[0], store.get_body_pose(0, 'robot')[0])
    assert offset == pytest.approx((0.0, 0.25, 0.0), abs=2e-3)


def test_an_addition_removed_beside_a_broken_one_is_dropped_once(store: SceneStore):
    cache = store.asset_cache(0)
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64).ravel()

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name='shelf')
        material = cache.add(('rgba', 'oak'), spec.add_material(name='oak'))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=cache.add_mesh(('part', 0), MeshAsset((1.0, 1.0, 1.0), vertices=corners)), material=material)
        return body

    store.add_body(0, build)
    store.remove(0, 'shelf')
    store.add_body(0, _flat_box)
    store.compile_dirty()
    store.add_body(0, build)
    store.recompile(0)
    model = store.get_model(0)
    assert (model.nbody, model.nmesh, model.nmat) == (2, 1, 1)


@pytest.mark.parametrize('tick', [False, True])
def test_a_body_added_again_starts_at_its_own_pose(store: SceneStore, tick: bool):
    store.add_body(0, _box('cup', (0.0, 0.0, 1.0)), dynamic_name='cup')
    store.compile_dirty()
    store.set_body_pose(0, 'cup', (3.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0))
    store.get_data(0).qvel[:] = 0.5
    store.remove(0, 'cup')
    if tick:
        store.compile_dirty(idle=True)
    store.add_body(0, _box('cup', (-2.0, 0.0, 1.0)), dynamic_name='cup')
    store.compile_dirty()
    assert store.get_body_pose(0, 'cup')[0] == pytest.approx((-2.0, 0.0, 1.0))
    assert not store.get_data(0).qvel.any()


@pytest.mark.parametrize('tick', [False, True])
def test_a_robot_added_again_starts_in_its_own_state(store: SceneStore, tick: bool):
    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        base = spec.worldbody.add_body(name='robot', pos=[0.0, 0.0, 1.0])
        base.add_freejoint().name = 'robot_free'
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        arm = base.add_body(name='robot_arm', pos=[0.0, 0.0, 0.2])
        arm.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05])
        arm.add_joint(name='robot_elbow', type=mujoco.mjtJoint.mjJNT_HINGE)
        motor = spec.add_actuator(name='robot_motor', trntype=mujoco.mjtTrn.mjTRN_JOINT, target='robot_elbow')
        motor.gainprm[0] = 1.0
        return base

    def spawn() -> None:
        store.add_body(0, build)
        store.hold_body(0, store.get_spec(0).body('robot'))

    spawn()
    store.add_body(0, _box('cup', (0.0, 0.3, 1.2)))
    store.recompile(0)
    assert store.attach(0, 'robot_arm', ['cup'], 0.5) == 'cup'
    store.set_body_pose(0, 'robot', (3.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0))
    model, data = store.get_model(0), store.get_data(0)
    data.qpos[model.joint('robot_elbow').qposadr] = 0.7
    data.qvel[:] = 0.5
    data.ctrl[:] = 2.0
    store.remove_by_prefix(0, 'robot')
    if tick:
        store.compile_dirty(idle=True)
    spawn()
    store.recompile(0)
    model, data = store.get_model(0), store.get_data(0)
    assert store.get_body_pose(0, 'robot')[0] == pytest.approx((0.0, 0.0, 1.0))
    assert data.qpos[model.joint('robot_elbow').qposadr] == pytest.approx(0.0)
    assert not data.qvel.any()
    assert not data.ctrl.any()
    assert data.eq_active.all()
    assert store.detach(0, 'robot_arm') == []


@pytest.mark.parametrize('tick', [False, True])
def test_a_robot_with_meshes_is_added_again_under_its_name(store: SceneStore, tick: bool):
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64).ravel()

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        robot = mujoco.MjSpec()
        robot.add_mesh(name='hull', uservert=corners)
        robot.add_material(name='paint')
        robot.worldbody.add_body(name='base').add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='hull', material='paint')
        spec.attach(robot, prefix='robot_', frame=spec.worldbody.add_frame())
        return spec.body('robot_base')

    store.add_body(0, build)
    store.add_body(0, _box('crate', (2.0, 0.0, 1.0)))
    store.recompile(0)
    for _ in range(2):
        store.remove(0, 'robot_base')
        if tick:
            store.compile_dirty(idle=True)
        store.add_body(0, build)
        store.recompile(0)
        model = store.get_model(0)
        assert (model.nbody, model.nmesh, model.nmat) == (3, 1, 1)


def test_an_addition_ends_the_wait_for_more_removals(store: SceneStore):
    store.add_body(0, _box('old', (0.0, 0.0, 1.0)))
    store.recompile(0)
    store.remove(0, 'old')
    store.compile_dirty(idle=True)
    before = store.get_model(0)
    store.add_body(0, _box('new', (1.0, 0.0, 1.0)))
    store.compile_dirty(idle=True)
    model = store.get_model(0)
    assert model is not before
    assert [model.body(index).name for index in range(model.nbody)] == ['world', 'new']


def test_a_compile_hands_freed_memory_back(store: SceneStore):
    blocks = [ctypes.c_void_p(_LIBC.malloc(65536)) for _ in range(1600)]
    for block in blocks:
        ctypes.memset(block, 1, 65536)
    for block in blocks[:-1]:
        _LIBC.free(block)
    held = _held_mb()
    store.add_body(0, _box('crate', (0.0, 0.0, 1.0)))
    store.recompile(0)
    assert held - _held_mb() > 80.0
    _LIBC.free(blocks[-1])


def _half_body(spec: mujoco.MjSpec) -> None:
    spec.worldbody.add_body(name='env_0/half').add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='nowhere')


def _refused_name(spec: mujoco.MjSpec) -> None:
    spec.worldbody.add_body(name='crate')


def _attached_with_a_taken_name(spec: mujoco.MjSpec) -> None:
    other = mujoco.MjSpec()
    other.worldbody.add_body(name='crate')
    spec.worldbody.add_frame().attach_body(other.body('crate'), '', '')


@pytest.mark.parametrize('leave', [_half_body, _refused_name, _attached_with_a_taken_name])
def test_a_builder_that_fails_leaves_no_body_behind(store: SceneStore, leave: Callable[[mujoco.MjSpec], None]):
    def fail(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        leave(spec)
        raise ValueError('half')

    store.add_body(0, _box('crate', (0.0, 0.0, 1.0)))
    store.alloc_mocap(0, 1)
    with pytest.raises(ValueError):
        store.add_body(0, fail)
    store.recompile(0)
    assert [body.name for body in store.get_spec(0).worldbody.bodies] == ['crate', store._envs[0].mocap_names[0]]
    assert store.get_model(0).body('crate').pos[2] == 1.0


def test_boxes_added_one_by_one_while_idle_share_a_build_once_they_pause(store: SceneStore, monkeypatch: pytest.MonkeyPatch):
    clock = [time.monotonic()]
    monkeypatch.setattr('time.monotonic', lambda: clock[0])
    store._envs[0].build_s = 0.6
    model = store.get_model(0)
    for index in range(5):
        store.add_body(0, _box(f'leaf_{index}', (float(index), 0.0, 1.0)))
        clock[0] += 0.2
        store.compile_dirty(idle=True)
        assert store.get_model(0) is model
    clock[0] += 0.3
    store.compile_dirty(idle=True)
    assert store.get_model(0).nbody == model.nbody + 5
    store.add_body(0, _box('late', (9.0, 0.0, 1.0)))
    assert store.place_body(0, 'late', (9.0, 1.0, 1.0), (1.0, 0.0, 0.0, 0.0))


def test_the_time_another_env_builds_is_no_pause_between_boxes(store: SceneStore, monkeypatch: pytest.MonkeyPatch):
    clock = [time.monotonic()]
    monkeypatch.setattr('time.monotonic', lambda: clock[0])
    store.ensure_env(1)
    store._envs[0].build_s = 2.0
    model = store.get_model(0)
    store.add_body(0, _box('leaf_0', (0.0, 0.0, 1.0)))
    clock[0] += 3.0
    store.recompile(1)
    store.compile_dirty(idle=True)
    assert store.get_model(0) is model
    clock[0] += 0.3
    store.compile_dirty(idle=True)
    assert store.get_model(0) is not model


@pytest.mark.parametrize(('built', 'added', 'waits'), [(False, False, True), (True, False, False), (False, True, False)])
def test_only_an_env_without_a_joint_steps_before_its_additions_are_built(store: SceneStore, built: bool, added: bool, waits: bool):
    store.add_body(0, _box('floor', (0.0, 0.0, 0.0), free=built))
    store.recompile(0)
    model = store.get_model(0)
    store.add_body(0, _box('leaf', (3.0, 0.0, 1.0), free=added))
    store.compile_movable()
    assert (store.get_model(0) is model) is waits
    store.step(5)
    assert store.get_data(0).time == pytest.approx(store.time)
    store.compile_dirty()
    assert store.find(0, 'leaf')
    assert store.get_model(0).body('leaf').pos[0] == 3.0


def test_an_env_without_a_model_is_built_before_a_step(store: SceneStore):
    scene = store._envs[0]
    scene.model, scene.data, scene.dirty = None, None, True
    store.compile_movable()
    assert store.get_model(0) is not None
