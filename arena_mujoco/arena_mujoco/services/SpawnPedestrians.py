"""SpawnPedestrians service: kinematic pedestrians backed by the mocap pool."""

from __future__ import annotations

import array
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from arena_people_msgs.msg import BodyPose, Pedestrian, PedestrianFrame
from arena_people_msgs.srv import SpawnPedestrians
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from sensor_msgs.msg import JointState

from arena_mujoco import context, hooks
from arena_mujoco.humans import Rig, Wire, actor_rig, add_skin, joint_poses, quaternion_matrix
from arena_mujoco.scene import MOCAP_CAPSULE_SUFFIX, RejectedBodies

from .utils import Service

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

_POOL_SIZE = 64

_ENV_PREFIX_RE = re.compile(r'^env_(\d+)/')

_registry: dict[str, tuple[int, int]] = {}

_env_pool_allocated: set[int] = set()

_env_free_handles: dict[int, list[int]] = {}

_dressed: dict[tuple[int, int], str] = {}

_kept: dict[tuple[int, int], str] = {}

_rigs: dict[tuple[int, int], Rig] = {}

_requested: dict[str, str] = {}


_PED_CENTER_Z = 0.85

_LIDAR_ONLY_GROUP = 4

_IDLE_SPEED_MPS = 0.05
_TELEPORT_SPEED_MPS = 10.0
_WALK_CLIP = 'walk'
_IDLE_CLIP = 'idle'


@dataclass
class _Gait:
    """Where one pedestrian is in which clip, and the pose and sim time that was measured at."""

    clip: str = _IDLE_CLIP
    cursor: float = 0.0
    xy: tuple[float, float] | None = None
    time: float = 0.0


_gaits: dict[str, _Gait] = {}


def _advance(gait: _Gait, rig: Rig, xy: tuple[float, float], now: float) -> None:
    """Advance the clip cursor by the distance covered while walking, by sim time while standing."""
    if gait.xy is None:
        gait.xy, gait.time = xy, now
        return
    elapsed = now - gait.time
    if elapsed <= 0.0:
        return
    moved = math.dist(xy, gait.xy)
    walk = rig.clips.get(_WALK_CLIP)
    speed = moved / elapsed
    if speed > _TELEPORT_SPEED_MPS:
        clip, step = gait.clip, 0.0
    elif walk is not None and walk.stride > 0.0 and speed >= _IDLE_SPEED_MPS:
        clip, step = _WALK_CLIP, moved * walk.duration / walk.stride
    else:
        clip, step = _IDLE_CLIP, elapsed
    gait.cursor = gait.cursor + step if clip == gait.clip else 0.0
    gait.clip, gait.xy, gait.time = clip, xy, now


def _quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product of one wxyz quaternion with a stack (n, 4)."""
    w, x, y, z = left
    rw, rx, ry, rz = right.T
    return np.stack(
        [
            w * rw - x * rx - y * ry - z * rz,
            w * rx + x * rw + y * rz - z * ry,
            w * ry - x * rz + y * rw + z * rx,
            w * rz + x * ry - y * rx + z * rw,
        ],
        axis=1,
    )


def _root(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """Position and wxyz quaternion of a wire pose, identity for an unset orientation."""
    p = pose.position
    o = pose.orientation
    quat = np.array((float(o.w), float(o.x), float(o.y), float(o.z)))
    if not quat.any():
        quat = np.array((1.0, 0.0, 0.0, 0.0))
    return np.array((float(p.x), float(p.y), float(p.z))), quat


def _place(env_id: int, handle: int, pose: Pose) -> None:
    position, quat = _root(pose)
    context.get_scene_store().set_mocap_pose(env_id, handle, (position[0], position[1], position[2] + _PED_CENTER_Z), tuple(quat))


def _play_clip(env_id: int, handle: int, pose: Pose, name: str) -> None:
    """Pose a dressed pedestrian's bones from its walk or idle clip."""
    rig = _rigs.get((env_id, handle))
    if rig is None:
        return
    store = context.get_scene_store()
    position, quat = _root(pose)
    gait = _gaits.setdefault(name, _Gait())
    _advance(gait, rig, (position[0], position[1]), store.time)
    clip = rig.clips.get(gait.clip) or next(iter(rig.clips.values()))
    positions, quaternions = clip.pose(gait.cursor)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    feet = position + (0.0, 0.0, rig.z_offset)
    store.set_bone_poses(env_id, handle, feet + positions @ rotation.reshape(3, 3).T, _quat_mul(quat, quaternions))


def _wire(pedestrian: Pedestrian) -> Wire:
    """Joint rotations, root offset and driven angles of a pedestrian's body pose."""
    body = pedestrian.body
    offset = body.root_offset
    return Wire(
        rotations={name: quaternion_matrix(tuple(q)) for name, q in zip(body.joints, np.frombuffer(body.rotations, dtype=np.float32).reshape(-1, 4).tolist(), strict=False)},
        offset=np.array((offset.x, offset.y, offset.z)),
        angles=dict(zip(pedestrian.joint_state.name, pedestrian.joint_state.position, strict=False)),
    )


def frame_pedestrians(frame: PedestrianFrame) -> list[Pedestrian]:
    """The rows of a roster frame as pedestrians carrying what the pose updates read, joints with a NaN rotation dropped."""
    count = len(frame.name)
    position = np.frombuffer(frame.position, dtype=np.float64).reshape(count, 3).tolist()
    orientation = np.frombuffer(frame.orientation, dtype=np.float64).reshape(count, 4).tolist()
    joints = list(frame.joints)
    rotations = np.frombuffer(frame.body_rotations, dtype=np.float32).reshape(count, len(joints), 4)
    root_offset = np.frombuffer(frame.body_root_offset, dtype=np.float32).reshape(count, 3).tolist()
    posed = np.asarray(~np.isnan(rotations).any(axis=2))
    driven = frame.driven_offset
    model_uri, driven_name = list(frame.model_uri), list(frame.driven_name)
    pedestrians = []
    for i, name in enumerate(frame.name):
        keep = posed[i]
        body = BodyPose()
        if keep.any():
            body = BodyPose(
                joints=[joint for joint, kept in zip(joints, keep, strict=True) if kept],
                rotations=array.array('f', rotations[i][keep].tobytes()),
                root_offset=Vector3(x=root_offset[i][0], y=root_offset[i][1], z=root_offset[i][2]),
            )
        pedestrians.append(
            Pedestrian(
                name=name,
                model_uri=model_uri[i],
                pose=Pose(position=Point(x=position[i][0], y=position[i][1], z=position[i][2]), orientation=Quaternion(x=orientation[i][0], y=orientation[i][1], z=orientation[i][2], w=orientation[i][3])),
                body=body,
                joint_state=JointState(name=driven_name[driven[i] : driven[i + 1]], position=list(frame.driven_position[driven[i] : driven[i + 1]])),
            )
        )
    return pedestrians


def _drive_joints(pedestrians: Sequence[Pedestrian]) -> None:
    """Pose dressed pedestrians' bones from the body pose on the wire, all rigs of one skeleton layout in one pass."""
    store = context.get_scene_store()
    batches: dict[tuple, list[tuple[tuple[int, int], Rig, np.ndarray, Wire]]] = {}
    for pedestrian in pedestrians:
        entry = _registry[pedestrian.name]
        rig = _rigs[entry]
        position, quat = _root(pedestrian.pose)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        root = np.eye(4)
        root[:3, :3] = rotation.reshape(3, 3)
        root[:3, 3] = position + (0.0, 0.0, 0.0 if len(rig.sole_bones) else rig.z_offset)
        batches.setdefault(rig.layout, []).append((entry, rig, root, _wire(pedestrian)))
    for batch in batches.values():
        positions, quaternions = joint_poses([rig for _, rig, _, _ in batch], np.stack([root for _, _, root, _ in batch]), [wire for _, _, _, wire in batch])
        for (entry, _, _, _), bone_positions, bone_quaternions in zip(batch, positions, quaternions, strict=True):
            store.set_bone_poses(entry[0], entry[1], bone_positions, bone_quaternions)


def place_pedestrian(name: str, pose: Pose, teleport: bool = False) -> bool:
    """Move a spawned pedestrian to pose, heading included, a teleport restarting its clip, False when name is unknown."""
    entry = _registry.get(name)
    if entry is None:
        return False
    if teleport:
        _gaits.pop(name, None)
    _place(entry[0], entry[1], pose)
    _play_clip(entry[0], entry[1], pose, name)
    return True


def update_pedestrians(pedestrians: Sequence[Pedestrian]) -> None:
    """Move spawned pedestrians to their poses and pose their bones from the wire's body pose (from a clip without one), first dressing each in the actor its model_uri names (read once per name)."""
    _dress_named(pedestrians)
    _pose(pedestrians)


def _dress_named(pedestrians: Sequence[Pedestrian], kept: Mapping[tuple[int, int], str] | None = None, unbuilt: Iterable[int] = ()) -> None:
    """Dress pedestrians in the actors they name for the first time and kept bodies in theirs, one build for all of an env, which the envs in unbuilt get either way."""
    store = context.get_scene_store()
    wanted = dict(kept or {})
    for pedestrian in pedestrians:
        entry = _registry.get(pedestrian.name)
        uri = pedestrian.model_uri
        if entry is None or not uri or _requested.get(pedestrian.name) == uri:
            continue
        _requested[pedestrian.name] = wanted[entry] = uri
    changed: dict[int, list[int]] = {env_id: [] for env_id in unbuilt}
    for entry, uri in wanted.items():
        if _kept.get(entry, uri) != uri:
            del _kept[entry]
        rig = _actor(uri)
        worn = uri if rig is not None else ''
        if _dressed.get(entry, '') != worn:
            _dress(entry[0], entry[1], rig)
            _dressed[entry] = worn
            changed.setdefault(entry[0], []).append(entry[1])
    for env_id, handles in changed.items():
        try:
            store.recompile(env_id)
        except RejectedBodies as exc:
            hooks.get_node().get_logger().warning(f'pedestrian skins rejected, env {env_id} keeps capsules: {exc}')
            for handle in handles:
                _dress(env_id, handle, None)
                _dressed[(env_id, handle)] = ''
                _kept.pop((env_id, handle), None)
            store.recompile(env_id)


def _pose(pedestrians: Sequence[Pedestrian]) -> None:
    jointed = []
    for pedestrian in pedestrians:
        entry = _registry.get(pedestrian.name)
        if entry is None:
            continue
        _place(entry[0], entry[1], pedestrian.pose)
        if entry in _rigs and _rigs[entry].joints is not None and pedestrian.body.joints:
            jointed.append(pedestrian)
        else:
            _play_clip(entry[0], entry[1], pedestrian.pose, pedestrian.name)
    if jointed:
        _drive_joints(jointed)


def release_pedestrians(prefix: str) -> None:
    """Park and recycle every pedestrian whose name starts with prefix, skins stay on for the next wearer."""
    store = context.get_scene_store()
    for name in [n for n in _registry if n.startswith(prefix)]:
        env_id, handle = _registry.pop(name)
        _requested.pop(name, None)
        _gaits.pop(name, None)
        store.free_mocap(env_id, handle)
        _env_free_handles.setdefault(env_id, []).append(handle)


def reset_env(env_id: int) -> None:
    """Forget every pedestrian and pool handle of env_id after its bodies were deleted."""
    for name in [n for n, (e, _h) in _registry.items() if e == env_id]:
        del _registry[name]
        _requested.pop(name, None)
        _gaits.pop(name, None)
    for key in [key for key in _kept if key[0] == env_id]:
        del _kept[key]
    for key in [key for key in _dressed if key[0] == env_id]:
        del _dressed[key]
        _rigs.pop(key, None)
    _env_pool_allocated.discard(env_id)
    _env_free_handles.pop(env_id, None)


def _parse_env_id(name: str) -> int | None:
    m = _ENV_PREFIX_RE.match(name)
    if m is None:
        return None
    return int(m.group(1))


def _free_handles(env_id: int) -> list[int]:
    """The free mocap handles of env_id, the first call adds the pool to the spec."""
    free = _env_free_handles.setdefault(env_id, [])
    if env_id not in _env_pool_allocated:
        _env_pool_allocated.add(env_id)
        free.extend(context.get_scene_store().alloc_mocap(env_id, _POOL_SIZE, build=False))
    return free


def _take_handle(env_id: int, uri: str) -> int | None:
    """Take a free mocap handle of env_id, one that wears uri before one without a skin, bodies kept for another actor last."""
    free = _free_handles(env_id)
    if not free:
        return None

    def fit(handle: int) -> tuple[bool, bool, bool]:
        worn = _dressed.get((env_id, handle), '')
        return not uri or worn == uri, (env_id, handle) not in _kept, not uri or not worn

    handle = max(reversed(free), key=fit)
    free.remove(handle)
    if _kept.get((env_id, handle), uri) != uri:
        del _kept[(env_id, handle)]
    return handle


def _keep(env_id: int, uri: str, count: int) -> dict[tuple[int, int], str]:
    """Keep free bodies for uri until count are, in use or not, and return the new ones, fewer when the pool runs out."""
    count -= sum(env == env_id and kept == uri for (env, _), kept in _kept.items())
    free = [(env_id, handle) for handle in _free_handles(env_id) if (env_id, handle) not in _kept]
    free.sort(key=lambda entry: (_dressed.get(entry, '') != uri, bool(_dressed.get(entry))))
    new = dict.fromkeys(free[: max(count, 0)], uri)
    _kept.update(new)
    return new


def _dress(env_id: int, handle: int, rig: Rig | None) -> None:
    """Swap the skins on a pooled body: the capsule stays for rays, cameras see it only without skins."""
    store = context.get_scene_store()
    cache = store.asset_cache(env_id)
    bones = store.set_bones(env_id, handle, len(rig.bones) if rig is not None else 0)

    def edit(spec: mujoco.MjSpec, body: mujoco.MjsBody) -> None:
        for geom in body.geoms:
            if geom.name.endswith(MOCAP_CAPSULE_SUFFIX):
                geom.group = _LIDAR_ONLY_GROUP if rig is not None else 0
        if rig is not None:
            for index, part in enumerate(rig.parts):
                cache.add(None, add_skin(spec, cache, f'{body.name}_skin{index}', rig, part, bones))

    store.edit_mocap(env_id, handle, edit)
    if rig is None:
        _rigs.pop((env_id, handle), None)
    else:
        _rigs[(env_id, handle)] = rig


def _actor(model_uri: str) -> Rig | None:
    """Rig of an actor SDF, None when it cannot be read."""
    try:
        rig = actor_rig(model_uri)
    except Exception as exc:  # noqa: BLE001 - an unreadable actor still gets its capsule
        hooks.get_node().get_logger().warning(f'pedestrian skin {model_uri!r} not loaded: {exc!r}')
        return None
    return rig


def _spawn_pedestrians_cb(
    request: SpawnPedestrians.Request,
    response: SpawnPedestrians.Response,
) -> SpawnPedestrians.Response:
    store = context.get_scene_store()
    results: list[int] = []
    pooled = set(_env_pool_allocated)
    for sp in request.pedestrians:
        name: str = sp.pedestrian.name
        env_id = _parse_env_id(name)
        if env_id is None:
            results.append(SpawnPedestrians.Response.FAILED_PARSE)
            continue
        store.ensure_env(env_id)
        handle = _take_handle(env_id, sp.pedestrian.model_uri)
        if handle is None:
            results.append(SpawnPedestrians.Response.FAILED_CREATE)
            continue
        _registry[name] = (env_id, handle)
        results.append(SpawnPedestrians.Response.SUCCESS)
    pedestrians = [sp.pedestrian for sp in request.pedestrians]
    parked = Counter((_parse_env_id(sp.pedestrian.name), sp.pedestrian.model_uri) for sp in request.parked)
    kept: dict[tuple[int, int], str] = {}
    for (env_id, uri), count in parked.items():
        if env_id is not None and uri:
            store.ensure_env(env_id)
            kept |= _keep(env_id, uri, count)
    _dress_named(pedestrians, kept, _env_pool_allocated - pooled)
    _pose(pedestrians)
    response.results = results
    return response


spawn_pedestrians_service = Service(
    srv_type=SpawnPedestrians,
    srv_name='mujoco/SpawnPedestrians',
    callback=_spawn_pedestrians_cb,
)

__all__ = ['frame_pedestrians', 'place_pedestrian', 'release_pedestrians', 'reset_env', 'spawn_pedestrians_service', 'update_pedestrians']
