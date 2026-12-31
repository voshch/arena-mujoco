"""Per-env MuJoCo scene engine."""

from __future__ import annotations

import ctypes
import itertools
import logging
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import mujoco
import numpy as np

from arena_mujoco.lights import DEFAULT_AMBIENT, DEFAULT_DIFFUSE, DEFAULT_SPECULAR, DEFAULT_SUN, SLOTS

_ID_BAD = re.compile(r'[^0-9A-Za-z_]+')
_RESOLUTION = re.compile(r'(\d+)\s*x\s*(\d+)', re.IGNORECASE)

DEFAULT_CAPTURE_SIZE = (1920, 1080)

_MOCAP_PARK = (0.0, 0.0, -1000.0)
_MOCAP_CAPSULE_SIZE = (0.25, 0.6)
MOCAP_CAPSULE_SUFFIX = '_capsule'

MOVING_BODY_KG = 1000.0
GROUND_Z = -3.0

_logger = logging.getLogger(__name__)

_RENDER_EXTENT_M = 20.0
_RENDER_ZNEAR_M = 0.01
_BOX_FACE_QUADS = 64

_STEP_WORKERS = min(16, os.cpu_count() or 1)

_mesh_counter = itertools.count(1)


def sanitize_id(s: str) -> str:
    """Map a raw frame id to a MuJoCo-safe element id (slashes and dashes folded to underscores)."""
    cleaned = _ID_BAD.sub('_', s).strip('_')
    return cleaned or 'x'


def env_prefix(env_id: int) -> str:
    """Return the MJCF id prefix that scopes a body to env_id."""
    return f'env{env_id}_'


class RejectedBodies(ValueError):
    """The bodies and assets added since the last compile made the spec uncompilable and were dropped."""


@dataclass(frozen=True)
class MeshAsset:
    """A mesh from a file, or the convex hull around vertices, at scale."""

    scale: tuple[float, float, float]
    file: str = ''
    vertices: np.ndarray | None = None

    def add_to(self, spec: mujoco.MjSpec, name: str) -> None:
        mesh = spec.add_mesh(name=name, scale=list(self.scale))
        if self.vertices is None:
            mesh.file = self.file
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        else:
            mesh.uservert = self.vertices
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX


class AssetCache:
    """Names of the reusable assets of one env, plus those added since the last compile. Meshes live here and enter only the spec that is compiled, deleting one from a spec takes time in proportion to the whole spec."""

    def __init__(self) -> None:
        self.meshes: dict[str, MeshAsset] = {}
        self._names: dict[tuple, str] = {}
        self._pending: list[tuple[tuple | None, str, mujoco.MjsElement | None]] = []

    def get(self, key: tuple) -> str | None:
        return self._names.get(key)

    def add(self, key: tuple | None, element: mujoco.MjsElement) -> str:
        """Record a freshly added spec element, under key when later callers may reuse it."""
        if key is not None:
            self._names[key] = element.name
        self._pending.append((key, element.name, element))
        return element.name

    def add_mesh(self, key: tuple, mesh: MeshAsset) -> str:
        """Record mesh under key and return its name."""
        name = f'mesh_{next(_mesh_counter)}'
        self.meshes[name] = mesh
        self._names[key] = name
        self._pending.append((key, name, None))
        return name

    @property
    def uncommitted(self) -> bool:
        return bool(self._pending)

    def commit(self) -> None:
        self._pending.clear()

    def forget(self, names: set[str]) -> None:
        """Drop the meshes and the keys of assets no longer used."""
        for name in names & self.meshes.keys():
            del self.meshes[name]
        self._names = {key: name for key, name in self._names.items() if name not in names}
        self._pending = [entry for entry in self._pending if entry[1] not in names]

    def rollback(self, spec: mujoco.MjSpec) -> None:
        """Delete every element added since the last commit."""
        for key, name, element in reversed(self._pending):
            if element is None:
                del self.meshes[name]
            else:
                spec.delete(element)
            if key is not None:
                del self._names[key]
        self._pending.clear()


@dataclass(frozen=True)
class LoopRates:
    """Physics step, ROS tick and camera frame periods in seconds."""

    physics: float = 0.002
    ros: float = 0.02
    render: float = 0.02

    @property
    def steps_per_tick(self) -> int:
        """Physics steps in one ROS tick."""
        return round(self.ros / self.physics)

    @property
    def ticks_per_render(self) -> int:
        """ROS ticks between camera frames."""
        return round(self.render / self.ros)

    def validate(self) -> None:
        """Raise ValueError unless every period is positive, ros a whole multiple of physics and render of ros."""
        if min(self.physics, self.ros, self.render) <= 0:
            raise ValueError(f'dt.physics {self.physics}, dt.ros {self.ros} and dt.render {self.render} must all be positive')
        if not _whole_ratio(self.ros, self.physics):
            raise ValueError(f'dt.ros {self.ros} is not a whole multiple of dt.physics {self.physics}')
        if not _whole_ratio(self.render, self.ros):
            raise ValueError(f'dt.render {self.render} is not a whole multiple of dt.ros {self.ros}')


def _whole_ratio(value: float, base: float) -> bool:
    ratio = value / base
    return round(ratio) >= 1 and abs(ratio - round(ratio)) <= 1e-9 * round(ratio)


@dataclass
class _Carry:
    """One body held by a hand body: its pose in the hand frame and the collision bits it gave up."""

    hand: str
    rel_pos: np.ndarray
    rel_quat: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    body_id: int = -1
    hand_id: int = -1
    qadr: int = -1
    dofadr: int = -1
    geoms: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    collide: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))


@dataclass
class _Names:
    """Names of bodies, joints and actuators."""

    bodies: set[str] = field(default_factory=set)
    joints: set[str] = field(default_factory=set)
    actuators: set[str] = field(default_factory=set)

    @classmethod
    def of(cls, spec: mujoco.MjSpec) -> _Names:
        return cls({body.name for body in spec.bodies}, {joint.name for joint in spec.joints}, {actuator.name for actuator in spec.actuators})

    def add_missing(self, before: _Names, after: _Names) -> None:
        self.bodies |= before.bodies - after.bodies
        self.joints |= before.joints - after.joints
        self.actuators |= before.actuators - after.actuators


class _EnvScene:
    """Self-contained MuJoCo state for one env, isolated so a recompile never touches a sibling."""

    def __init__(self, env_id: int, capture_size: tuple[int, int], timestep: float) -> None:
        self.env_id = env_id
        self.spec: mujoco.MjSpec = _new_world_spec(capture_size, timestep)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.names: set[str] = set()
        self.dirty: bool = True
        self.orphans: bool = False
        self.deleted: bool = False
        self.gone: list[mujoco.MjsBody] = []
        self.hidden: set[str] = set()
        self.left = _Names()
        self.removed_at: float = -math.inf
        self.added_at: float = -math.inf
        self.build_s: float = 0.0
        self.asset_cache = AssetCache()
        self.pending: list[tuple[str, mujoco.MjsBody]] = []
        self.mocap_names: dict[int, str] = {}
        self.bones: dict[int, list[str]] = {}
        self.bone_ids: dict[int, np.ndarray] = {}
        self.settle_ids: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.mocap_free: list[int] = []
        self._mocap_next: int = 0
        self.model_edits: int = 0
        self.velocities: dict[str, tuple[float, float, float]] = {}
        self.dynamic: dict[str, str] = {}
        self.drive: tuple[np.ndarray, np.ndarray] = (np.zeros(0, dtype=int), np.zeros(0))
        self.carried: dict[str, _Carry] = {}


def _new_world_spec(capture_size: tuple[int, int], timestep: float) -> mujoco.MjSpec:
    """Build a fresh spec with a ground plane, the default lighting and the spare lights world lights are written into."""
    spec = mujoco.MjSpec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = timestep
    spec.nuser_body = 1
    spec.stat.extent = _RENDER_EXTENT_M
    spec.visual.map.znear = _RENDER_ZNEAR_M / _RENDER_EXTENT_M
    spec.visual.quality.numquads = _BOX_FACE_QUADS
    spec.visual.global_.offwidth, spec.visual.global_.offheight = capture_size
    spec.visual.headlight.ambient = list(DEFAULT_AMBIENT)
    spec.visual.headlight.diffuse = list(DEFAULT_DIFFUSE)
    spec.visual.headlight.specular = list(DEFAULT_SPECULAR)
    spec.worldbody.add_geom(
        name='ground',
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        pos=[0.0, 0.0, GROUND_Z],
    )
    spec.worldbody.add_light(
        name='sun',
        pos=list(DEFAULT_SUN.position),
        dir=list(DEFAULT_SUN.direction),
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=list(DEFAULT_SUN.diffuse),
        specular=list(DEFAULT_SUN.specular),
        castshadow=False,
    )
    for slot in range(1, SLOTS):
        spec.worldbody.add_light(name=f'light_{slot}', active=False, castshadow=False)
    return spec


IN_WALL = [1.0]

_LIBC = ctypes.CDLL('libc.so.6')

_REMOVAL_SETTLE_S = 0.5
_ADDITION_SETTLE_S = 0.25
_QUICK_BUILD_S = 0.1
_LONGEST_QUIET_S = 0.25
_QUIET_PER_BUILD_S = 0.1


def _release_deleted(scene: _EnvScene) -> None:
    """Free what deleted elements still hold: MjSpec.delete keeps an element's data until its spec is freed, so a scene
    that swaps pedestrians' skins grows by every skin it ever wore. A copy carries only the live elements."""
    scene.spec = scene.spec.copy()
    scene.deleted = False


def _delete_gone(scene: _EnvScene) -> None:
    """Delete every removed body, with all that references it, in the time one MjSpec.delete takes, and note the names that left."""
    if not scene.gone:
        return
    before = _Names.of(scene.spec)
    frame = scene.spec.worldbody.add_frame()
    for body in scene.gone:
        body.set_frame(frame)
    scene.spec.delete(frame)
    scene.left.add_missing(before, _Names.of(scene.spec))
    scene.gone.clear()
    scene.deleted = True


def _delete_unregistered(scene: _EnvScene) -> None:
    """Delete the bodies in the world a failed builder left, the ones without a name of the scene or with one an earlier body holds."""
    names = set(scene.names)
    for body in list(scene.spec.worldbody.bodies):
        if body.name in names:
            names.remove(body.name)
            continue
        scene.spec.delete(body)
        scene.deleted = True


def _hide(model: mujoco.MjModel, names: set[str]) -> None:
    """Take the named bodies and all below them out of sight and reach of cameras, rays and contacts in the compiled model."""
    below = np.zeros(model.nbody, dtype=bool)
    below[[body_id for name in names if (body_id := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0]] = True
    for body_id in range(1, model.nbody):
        below[body_id] |= below[model.body_parentid[body_id]]
    geoms = np.flatnonzero(below[model.geom_bodyid])
    model.geom_matid[geoms] = -1
    model.geom_rgba[geoms, 3] = 0.0
    model.geom_contype[geoms] = 0
    model.geom_conaffinity[geoms] = 0


def _drop_unused_assets(scene: _EnvScene) -> None:
    """Delete meshes and materials no geom uses any more, then the textures no material uses."""
    spec = scene.spec
    used_meshes = {geom.meshname for geom in spec.geoms}
    used_materials = {element.material for element in (*spec.geoms, *spec.sites, *spec.skins)}
    gone = scene.asset_cache.meshes.keys() - used_meshes
    for element in [*spec.meshes, *spec.materials]:
        used = used_meshes if isinstance(element, mujoco.MjsMesh) else used_materials
        if element.name not in used:
            gone.add(element.name)
            spec.delete(element)
    used_textures = {name for material in spec.materials for name in material.textures if name}
    for texture in list(spec.textures):
        if texture.name not in used_textures:
            gone.add(texture.name)
            spec.delete(texture)
    scene.asset_cache.forget(gone)


def _drop_orphans(scene: _EnvScene) -> None:
    """Delete what the bodies removed since the last call may have left unused, their asset names are free again."""
    if not scene.orphans:
        return
    _drop_unused_assets(scene)
    scene.orphans = False
    scene.deleted = True


def _compile(scene: _EnvScene) -> mujoco.MjModel:
    """The model of the scene's spec with its meshes."""
    spec = scene.spec.copy()
    for name, mesh in scene.asset_cache.meshes.items():
        mesh.add_to(spec, name)
    return spec.compile()


def _resolve_drive(scene: _EnvScene) -> None:
    """Map the moving bodies to the free-joint dofs their velocity is written into before each step."""
    model = scene.model
    dofs: list[int] = []
    qvel: list[float] = []
    if model is not None:
        for name, velocity in scene.velocities.items():
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0 or model.body_jntnum[body_id] != 1:
                continue
            adr = int(model.jnt_dofadr[model.body_jntadr[body_id]])
            dofs.extend(range(adr, adr + 6))
            qvel.extend((*velocity, 0.0, 0.0, 0.0))
    scene.drive = (np.array(dofs, dtype=int), np.array(qvel))


def _set_collision(model: mujoco.MjModel, carry: _Carry, bits: np.ndarray) -> None:
    model.geom_contype[carry.geoms] = bits[:, 0]
    model.geom_conaffinity[carry.geoms] = bits[:, 1]
    model.body_contype[carry.body_id] = np.bitwise_or.reduce(bits[:, 0], initial=0)
    model.body_conaffinity[carry.body_id] = np.bitwise_or.reduce(bits[:, 1], initial=0)


def _resolve_carry(scene: _EnvScene) -> None:
    """Rebind every carried body to the live model, dropping the ones whose body or hand left it, and switch their collision off."""
    model = scene.model
    assert model is not None
    for name, carry in list(scene.carried.items()):
        carry.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        carry.hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, carry.hand)
        if carry.body_id < 0 or carry.hand_id < 0 or carry.hand in scene.left.bodies:
            del scene.carried[name]
            continue
        jnt_adr = int(model.body_jntadr[carry.body_id])
        free = model.body_jntnum[carry.body_id] == 1 and model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE
        carry.qadr = int(model.jnt_qposadr[jnt_adr]) if free else -1
        carry.dofadr = int(model.jnt_dofadr[jnt_adr]) if free else -1
        carry.geoms = np.flatnonzero(model.geom_bodyid == carry.body_id)
        carry.collide = np.stack((model.geom_contype[carry.geoms], model.geom_conaffinity[carry.geoms]), axis=1)
        _set_collision(model, carry, np.zeros_like(carry.collide))


def _mirror_carry(scene: _EnvScene) -> None:
    """Write the pose of every carried static body into the spec, so a recompile keeps it."""
    for name, carry in scene.carried.items():
        if carry.qadr >= 0:
            continue
        body = scene.spec.body(name)
        if body is not None:
            body.pos = carry.pos.tolist()
            body.quat = carry.quat.tolist()


def _release(scene: _EnvScene, names: list[str]) -> None:
    """Give the named carried bodies their collision back and stop carrying them, leaving each where it is."""
    _mirror_carry(scene)
    for name in names:
        carry = scene.carried.pop(name)
        if scene.model is not None and carry.body_id >= 0:
            _set_collision(scene.model, carry, carry.collide)


def _apply_carry(scene: _EnvScene) -> None:
    """Put every carried body at its pose in the frame of its hand."""
    model = scene.model
    data = scene.data
    assert model is not None and data is not None
    for carry in scene.carried.values():
        hand_pos = data.xpos[carry.hand_id]
        hand_quat = data.xquat[carry.hand_id]
        offset = np.zeros(3)
        mujoco.mju_rotVecQuat(offset, carry.rel_pos, hand_quat)
        carry.pos = hand_pos + offset
        mujoco.mju_mulQuat(carry.quat, hand_quat, carry.rel_quat)
        if carry.qadr >= 0:
            data.qpos[carry.qadr : carry.qadr + 3] = carry.pos
            data.qpos[carry.qadr + 3 : carry.qadr + 7] = carry.quat
            data.qvel[carry.dofadr : carry.dofadr + 6] = 0.0
        else:
            model.body_pos[carry.body_id] = carry.pos
            model.body_quat[carry.body_id] = carry.quat


_JOINT_DOFS = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3, int(mujoco.mjtJoint.mjJNT_SLIDE): 1, int(mujoco.mjtJoint.mjJNT_HINGE): 1}


def _subtree(model: mujoco.MjModel, root: int) -> np.ndarray:
    """Mask of body root and every body below it."""
    below = np.zeros(model.nbody, dtype=bool)
    below[root] = True
    for body_id in range(root + 1, model.nbody):
        below[body_id] = below[model.body_parentid[body_id]]
    return below


def _settle_ids(model: mujoco.MjModel, root: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dofs of the joints of body root and below, and the qpos address and actuator of each one-dof joint there an affine actuator drives."""
    below = _subtree(model, root)
    dofs = [dof for joint_id in np.flatnonzero(below[model.jnt_bodyid]) for dof in range(int(model.jnt_dofadr[joint_id]), int(model.jnt_dofadr[joint_id]) + _JOINT_DOFS[int(model.jnt_type[joint_id])])]
    qpos: list[int] = []
    actuators: list[int] = []
    affine = (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
    for actuator_id in np.flatnonzero(affine):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if below[model.jnt_bodyid[joint_id]] and _JOINT_DOFS[int(model.jnt_type[joint_id])] == 1:
            qpos.append(int(model.jnt_qposadr[joint_id]))
            actuators.append(int(actuator_id))
    return np.array(dofs, dtype=int), np.array(qpos, dtype=int), np.array(actuators, dtype=int)


def _settle_subtree(model: mujoco.MjModel, data: mujoco.MjData, ids: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Stop every joint of the subtree `ids` came from, each joint a position servo drives at its target."""
    dofs, qpos, actuators = ids
    data.qvel[dofs] = 0.0
    servo = model.actuator_biasprm[actuators, 1] != 0.0
    data.qpos[qpos[servo]] = data.ctrl[actuators[servo]]


def _subtree_geoms(model: mujoco.MjModel, root: int) -> np.ndarray:
    """Ids of the geoms of body root and every body below it."""
    return np.flatnonzero(_subtree(model, root)[model.geom_bodyid])


def _gap(model: mujoco.MjModel, data: mujoco.MjData, first: np.ndarray, second: np.ndarray, limit: float) -> float:
    """Smallest distance between any geom of first and any of second, limit when none is closer."""
    gap = limit
    for a in first:
        for b in second:
            gap = min(gap, mujoco.mj_geomDistance(model, data, int(a), int(b), gap, None))
    return gap


def _step_scene(scene: _EnvScene, n: int) -> None:
    data = scene.data
    assert data is not None
    dofs, qvel = scene.drive
    moved = any(carry.qadr < 0 for carry in scene.carried.values())
    for _ in range(n):
        if dofs.size:
            data.qvel[dofs] = qvel
        if scene.carried:
            _apply_carry(scene)
        mujoco.mj_step(scene.model, data)
    if moved:
        scene.model_edits += 1


class SceneStore:
    """Per-env MuJoCo scene registry owning one MjModel/MjData per env."""

    def __init__(self, capture_size: tuple[int, int] = DEFAULT_CAPTURE_SIZE, rates: LoopRates | None = None, title: str = '') -> None:
        self.capture_size = capture_size
        self.title = title
        self.rates = rates or LoopRates()
        self._envs: dict[int, _EnvScene] = {}
        self._time_base = 0.0
        self._built_at = -math.inf
        self._ticks = 0
        self._pool = ThreadPoolExecutor(max_workers=_STEP_WORKERS, thread_name_prefix='mj_step')

    def set_rates(self, rates: LoopRates) -> None:
        """Apply rates to every env, existing models included, raising ValueError for an inconsistent set."""
        rates.validate()
        self._time_base, self._ticks = self.time, 0
        self.rates = rates
        for scene in self._envs.values():
            scene.spec.option.timestep = rates.physics
            if scene.model is not None:
                scene.model.opt.timestep = rates.physics

    @property
    def time(self) -> float:
        """Shared sim clock in seconds, whole physics steps past the last rebase."""
        return self._time_base + self._ticks * self.rates.physics

    @time.setter
    def time(self, value: float) -> None:
        self._time_base, self._ticks = value, 0

    def ensure_env(self, env_id: int) -> None:
        """Create and compile an empty scene for env_id if it does not exist yet."""
        if env_id in self._envs:
            return
        scene = _EnvScene(env_id, self.capture_size, self.rates.physics)
        if self.title:
            scene.spec.modelname = self.title
        self._envs[env_id] = scene
        self.recompile(env_id)
        assert scene.data is not None
        scene.data.time = self.time

    def clear(self, env_id: int) -> bool:
        """Give env_id an empty scene at once, however much the old one held. Returns True when it held a body."""
        held = bool(self._require(env_id).names)
        del self._envs[env_id]
        _LIBC.malloc_trim(0)
        self.ensure_env(env_id)
        return held

    def add_body(
        self,
        env_id: int,
        body_builder: Callable[[mujoco.MjSpec], mujoco.MjsBody],
        velocity: tuple[float, float, float] | None = None,
        comb: bool = False,
        dynamic_name: str | None = None,
    ) -> str:
        """Append a body via body_builder(spec)->body, register its name, mark dirty, with velocity a heavy gravity-free body driven at that world-frame velocity, moving and comb bodies never colliding with each other, with dynamic_name a free body that gravity and contacts move, reported under that name."""
        scene = self._require(env_id)
        _delete_gone(scene)
        _drop_orphans(scene)
        scene.removed_at = -math.inf
        scene.added_at = time.monotonic()
        try:
            body = body_builder(scene.spec)
        except Exception:
            _delete_unregistered(scene)
            raise
        name = self._assign_name(scene, body)
        scene.names.add(name)
        if velocity is not None or comb:
            for geom in body.geoms:
                if geom.contype or geom.conaffinity:
                    geom.contype, geom.conaffinity = 1, 0
        if velocity is not None:
            body.add_freejoint().name = f'{name}_free'
            body.gravcomp = 1.0
            geoms = list(body.geoms)
            for geom in geoms:
                geom.mass = MOVING_BODY_KG / len(geoms)
            scene.velocities[name] = velocity
        if dynamic_name is not None:
            body.add_freejoint().name = f'{name}_free'
            scene.dynamic[name] = dynamic_name
        scene.pending.append((name, body))
        scene.dirty = True
        return name

    def remove(self, env_id: int, name: str) -> bool:
        """Delete the named body from env_id's spec and mark dirty. Returns True on success."""
        scene = self._require(env_id)
        key = sanitize_id(name)
        if key not in scene.names:
            return False
        if not self._detach_body(scene, key):
            return False
        self._note_removed(scene, {key})
        return True

    def remove_by_prefix(self, env_id: int, prefix: str) -> int:
        """Delete every registered body whose stored id starts with sanitize_id(prefix)."""
        scene = self._require(env_id)
        key_prefix = sanitize_id(prefix) if prefix else ''
        removed = {name for name in scene.names if name.startswith(key_prefix) and self._detach_body(scene, name)}
        if removed:
            self._note_removed(scene, removed)
        return len(removed)

    @staticmethod
    def _note_removed(scene: _EnvScene, names: set[str]) -> None:
        scene.names -= names
        scene.pending = [(name, body) for name, body in scene.pending if name not in names]
        if scene.model is not None:
            _hide(scene.model, names)
            scene.hidden |= names
            scene.model_edits += 1
        scene.removed_at = time.monotonic()
        scene.dirty = True
        scene.orphans = True

    def quiet_s(self, env_id: int) -> float:
        """How long robots sent to env_id have to pause before a build for them starts, a tenth of the last build, nothing after a quick one."""
        build_s = self._require(env_id).build_s
        return min(_LONGEST_QUIET_S, _QUIET_PER_BUILD_S * build_s) if build_s > _QUICK_BUILD_S else 0.0

    def pending_names(self, env_id: int) -> set[str]:
        """Names of the bodies added since the last compile."""
        return {name for name, _ in self._require(env_id).pending}

    def build(self, env_id: int) -> None:
        """Recompile env_id if its spec changed since its last compile."""
        if self._require(env_id).dirty:
            self.recompile(env_id)

    def compile_dirty(self, *, idle: bool = False) -> None:
        """Recompile every env whose spec changed since its last compile, when idle only once its removals have settled or the additions after them have paused."""
        for env_id, scene in self._envs.items():
            now = time.monotonic()
            settle_s = _ADDITION_SETTLE_S if scene.build_s > _QUICK_BUILD_S else 0.0
            if not idle or (now - scene.removed_at >= _REMOVAL_SETTLE_S and now - max(scene.added_at, self._built_at) >= settle_s):
                self._compile_if_dirty(env_id)

    def compile_movable(self) -> None:
        """Recompile every changed env in which something has a joint, a step leaves all others as they are."""
        for env_id, scene in self._envs.items():
            if scene.dirty and (scene.model is None or scene.model.nv or scene.spec.joints):
                self._compile_if_dirty(env_id)

    def _compile_if_dirty(self, env_id: int) -> None:
        if not self._envs[env_id].dirty:
            return
        try:
            self.recompile(env_id)
        except RejectedBodies as exc:
            _logger.warning(f'env {env_id}: additions dropped, they did not compile: {exc}')

    def recompile(self, env_id: int) -> None:
        """Rebuild model and data for env_id, carrying joint state by name. Raises RejectedBodies after dropping additions that do not compile."""
        scene = self._require(env_id)
        start = time.monotonic()
        old_model = scene.model
        old_data = scene.data

        _delete_gone(scene)
        _drop_orphans(scene)
        rejected: ValueError | None = None
        _mirror_carry(scene)
        try:
            new_model = _compile(scene)
        except ValueError as exc:
            if not scene.pending and not scene.asset_cache.uncommitted:
                raise
            rejected = ValueError(f'{", ".join(name for name, _ in scene.pending)}: {exc}')
            self._drop_pending(scene)
            new_model = _compile(scene)
        scene.pending.clear()
        scene.asset_cache.commit()
        if scene.deleted:
            _release_deleted(scene)
        new_data = mujoco.MjData(new_model)

        if old_model is not None and old_data is not None:
            _carry_state(old_model, old_data, new_model, new_data, scene.left)
            mujoco.mj_forward(new_model, new_data)

        scene.model = new_model
        scene.data = new_data
        scene.dirty = False
        scene.hidden.clear()
        scene.bone_ids.clear()
        scene.settle_ids.clear()
        _resolve_drive(scene)
        _resolve_carry(scene)
        scene.left = _Names()
        del old_model, old_data
        _LIBC.malloc_trim(0)
        self._built_at = time.monotonic()
        scene.build_s = self._built_at - start
        if rejected is not None:
            raise RejectedBodies(str(rejected)) from rejected

    def discard_pending(self, env_id: int) -> None:
        """Drop the bodies and assets added since the last compile, then recompile."""
        scene = self._require(env_id)
        self._drop_pending(scene)
        self.recompile(env_id)

    @staticmethod
    def _drop_pending(scene: _EnvScene) -> None:
        scene.deleted = scene.deleted or bool(scene.pending) or scene.asset_cache.uncommitted
        for name, body in scene.pending:
            scene.spec.delete(body)
            scene.names.discard(name)
            scene.velocities.pop(name, None)
            scene.dynamic.pop(name, None)
            scene.carried.pop(name, None)
        scene.pending.clear()
        scene.asset_cache.rollback(scene.spec)

    def find(self, env_id: int, name: str) -> bool:
        """Return True if a body named name is registered in env_id."""
        scene = self._envs.get(env_id)
        if scene is None:
            return False
        return sanitize_id(name) in scene.names

    def set_body_pose(
        self,
        env_id: int,
        name: str,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float],
    ) -> bool:
        """Teleport a body to pos + quat(wxyz), returns False if unknown."""
        if not self.place_body(env_id, name, pos, quat):
            return False
        scene = self._require(env_id)
        mujoco.mj_forward(scene.model, scene.data)
        return True

    def place_body(
        self,
        env_id: int,
        name: str,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float],
    ) -> bool:
        """Set the pose of a body in its parent without updating the kinematics, returns False if unknown."""
        scene = self._envs.get(env_id)
        if scene is None:
            return False
        self._compile_if_dirty(env_id)
        model = scene.model
        data = scene.data
        if model is None or data is None:
            return False
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sanitize_id(name))
        if body_id < 0:
            return False
        jnt_adr = int(model.body_jntadr[body_id])
        jnt_num = int(model.body_jntnum[body_id])
        if jnt_num == 1 and model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE:
            qadr = int(model.jnt_qposadr[jnt_adr])
            data.qpos[qadr : qadr + 3] = pos
            data.qpos[qadr + 3 : qadr + 7] = quat
            ids = scene.settle_ids.get(body_id)
            if ids is None:
                ids = scene.settle_ids[body_id] = _settle_ids(model, body_id)
            _settle_subtree(model, data, ids)
            self._release_hold(scene, sanitize_id(name))
        else:
            model.body_pos[body_id] = pos
            model.body_quat[body_id] = quat
            scene.model_edits += 1
            body = scene.spec.body(sanitize_id(name))
            body.pos = list(pos)
            body.quat = list(quat)
        return True

    def hold_body(self, env_id: int, body: mujoco.MjsBody) -> None:
        """Weld a free body added since the last compile to the world at its spawn pose until its first teleport."""
        scene = self._require(env_id)
        weld = scene.spec.add_equality()
        weld.name = f'{body.name}_hold'
        weld.type = mujoco.mjtEq.mjEQ_WELD
        weld.objtype = mujoco.mjtObj.mjOBJ_BODY
        weld.name1 = 'world'
        weld.name2 = body.name
        weld.data[0:3] = [0.0, 0.0, 0.0]

    def _release_hold(self, scene: _EnvScene, name: str) -> None:
        weld = scene.spec.equality(f'{name}_hold')
        if weld is None or scene.model is None or scene.data is None:
            return
        weld.active = False
        eq_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_EQUALITY, weld.name)
        if eq_id >= 0:
            scene.model.eq_active0[eq_id] = False
            scene.data.eq_active[eq_id] = False

    def set_body_velocity(self, env_id: int, name: str, velocity: tuple[float, float, float]) -> bool:
        """Drive a body added with a velocity at a new world-frame velocity, False for any other body."""
        scene = self._envs.get(env_id)
        key = sanitize_id(name)
        if scene is None or key not in scene.velocities:
            return False
        scene.velocities[key] = velocity
        _resolve_drive(scene)
        return True

    def get_body_pose(
        self,
        env_id: int,
        name: str,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
        """Return the body's current world (pos, quat wxyz) from data.xpos/xquat, None if unknown."""
        scene = self._envs.get(env_id)
        if scene is None:
            return None
        self._compile_if_dirty(env_id)
        model = scene.model
        data = scene.data
        if model is None or data is None:
            return None
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sanitize_id(name))
        if body_id < 0:
            return None
        px, py, pz = (float(v) for v in data.xpos[body_id])
        qw, qx, qy, qz = (float(v) for v in data.xquat[body_id])
        return (px, py, pz), (qw, qx, qy, qz)

    def attach(self, env_id: int, hand: str, candidates: Sequence[str], reach: float) -> str | None:
        """Carry the nearest registered body among candidates within reach of hand's subtree along with hand until detached, returns its candidate name or None."""
        scene = self._envs.get(env_id)
        if scene is None:
            return None
        self._compile_if_dirty(env_id)
        model = scene.model
        data = scene.data
        if model is None or data is None:
            return None
        hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand)
        if hand_id < 0:
            return None
        mujoco.mj_kinematics(model, data)
        hand_geoms = _subtree_geoms(model, hand_id)
        best: tuple[float, str, str] | None = None
        for candidate in candidates:
            key = sanitize_id(candidate)
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, key)
            if body_id < 0 or key not in scene.names or key in scene.carried:
                continue
            gap = _gap(model, data, hand_geoms, np.flatnonzero(model.geom_bodyid == body_id), reach)
            if gap < reach and (best is None or gap < best[0]):
                best = (gap, candidate, key)
        if best is None:
            return None
        _, candidate, key = best
        hand_quat = data.xquat[hand_id]
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, key)
        inverse = np.zeros(4)
        mujoco.mju_negQuat(inverse, hand_quat)
        rel_pos = np.zeros(3)
        mujoco.mju_rotVecQuat(rel_pos, data.xpos[body_id] - data.xpos[hand_id], inverse)
        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, inverse, data.xquat[body_id])
        scene.carried[key] = _Carry(hand, rel_pos, rel_quat, data.xpos[body_id].copy(), data.xquat[body_id].copy())
        _resolve_carry(scene)
        return candidate

    def gaps(self, env_id: int, hand: str, candidates: Sequence[str], limit: float) -> dict[str, float]:
        """Distance from hand's subtree to each registered candidate body, capped at limit."""
        scene = self._envs.get(env_id)
        model = None if scene is None else scene.model
        data = None if scene is None else scene.data
        if scene is None or model is None or data is None:
            return {}
        hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand)
        if hand_id < 0:
            return {}
        mujoco.mj_kinematics(model, data)
        hand_geoms = _subtree_geoms(model, hand_id)
        found: dict[str, float] = {}
        for candidate in candidates:
            key = sanitize_id(candidate)
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, key)
            if body_id >= 0 and key not in scene.hidden:
                found[candidate] = _gap(model, data, hand_geoms, np.flatnonzero(model.geom_bodyid == body_id), limit)
        return found

    def detach(self, env_id: int, hand: str) -> list[str]:
        """Stop carrying what the body hand holds, leaving each body where it is, returns the released body ids."""
        return self._detach_where(env_id, lambda name: name == hand)

    def detach_under(self, env_id: int, hand_prefix: str) -> list[str]:
        """Stop carrying what every hand whose body id starts with hand_prefix holds, returns the released body ids."""
        return self._detach_where(env_id, lambda name: name.startswith(hand_prefix))

    def _detach_where(self, env_id: int, is_hand: Callable[[str], bool]) -> list[str]:
        scene = self._envs.get(env_id)
        if scene is None:
            return []
        names = [name for name, carry in scene.carried.items() if is_hand(carry.hand)]
        _release(scene, names)
        return names

    def dynamic_bodies(self, env_id: int) -> dict[str, str]:
        """Body id to the name it was spawned under of every dynamic body of env_id."""
        scene = self._envs.get(env_id)
        return {} if scene is None else dict(scene.dynamic)

    def env_ids(self) -> list[int]:
        """Ids of the envs that have a scene."""
        return list(self._envs)

    def get_clock_time(self, env_id: int) -> float:
        """Store clock, shared by every env, stamps /clock and sensors."""
        del env_id
        return self.time

    def get_model(self, env_id: int) -> mujoco.MjModel | None:
        """Return the live MjModel for env_id, None if not compiled yet."""
        scene = self._envs.get(env_id)
        if scene is None:
            return None
        return scene.model

    def get_spec(self, env_id: int) -> mujoco.MjSpec | None:
        """Return the spec env_id compiles from, None if absent."""
        scene = self._envs.get(env_id)
        if scene is None:
            return None
        return scene.spec

    def get_data(self, env_id: int) -> mujoco.MjData | None:
        """Return the live MjData for env_id, None if not compiled yet."""
        scene = self._envs.get(env_id)
        if scene is None:
            return None
        return scene.data

    def model_edits(self, env_id: int) -> int:
        """Count of in-place edits to env_id's compiled model, 0 if absent."""
        scene = self._envs.get(env_id)
        return 0 if scene is None else scene.model_edits

    def note_model_edit(self, env_id: int) -> None:
        """Count an in-place edit made to env_id's compiled model from outside the store."""
        scene = self._envs.get(env_id)
        if scene is not None:
            scene.model_edits += 1

    def asset_cache(self, env_id: int) -> AssetCache:
        """Return the per-env asset dedup cache for env_id, raises KeyError if absent."""
        return self._envs[env_id].asset_cache

    def step(self, n: int = 1) -> None:
        """Advance every env n physics steps, envs in parallel (mj_step releases the GIL)."""
        self._ticks += n
        scenes = [scene for scene in self._envs.values() if scene.model is not None and scene.data is not None]
        if len(scenes) == 1:
            _step_scene(scenes[0], n)
        elif scenes:
            list(self._pool.map(_step_scene, scenes, itertools.repeat(n)))

    def alloc_mocap(self, env_id: int, count: int, *, build: bool = True) -> list[int]:
        """Pre-create count mocap bodies (capsule geom) parked offscreen, returns their handles. Without build they wait for the next compile."""
        scene = self._require(env_id)
        handles: list[int] = []
        for _ in range(count):
            handle = scene._mocap_next
            scene._mocap_next += 1
            name = f'{env_prefix(env_id)}mocap_{handle}'
            mocap = scene.spec.worldbody.add_body(name=name, mocap=True, pos=list(_MOCAP_PARK))
            mocap.add_geom(
                name=f'{name}{MOCAP_CAPSULE_SUFFIX}',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[_MOCAP_CAPSULE_SIZE[0], _MOCAP_CAPSULE_SIZE[1], 0.0],
                contype=0,
                conaffinity=0,
            )
            scene.mocap_names[handle] = name
            scene.names.add(name)
            handles.append(handle)
        scene.dirty = True
        if build:
            self.recompile(env_id)
        return handles

    def edit_mocap(self, env_id: int, handle: int, edit: Callable[[mujoco.MjSpec, mujoco.MjsBody], None]) -> None:
        """Run edit(spec, body) on a mocap body and mark the env for recompile."""
        scene = self._require(env_id)
        edit(scene.spec, scene.spec.body(scene.mocap_names[handle]))
        scene.dirty = True

    def edit_body(self, env_id: int, name: str, edit: Callable[[mujoco.MjSpec, mujoco.MjsBody], None]) -> bool:
        """Run edit(spec, body) on a registered body and mark the env for recompile, False if unknown."""
        scene = self._envs.get(env_id)
        key = sanitize_id(name)
        if scene is None or key not in scene.names:
            return False
        self._compile_if_dirty(env_id)
        body = scene.spec.body(key)
        if body is None:
            return False
        edit(scene.spec, body)
        scene.dirty = True
        scene.orphans = True
        return True

    def set_bones(self, env_id: int, handle: int, count: int) -> list[str]:
        """Give a pooled body count geomless mocap bodies of its own, in place of earlier ones and the skins bound to them, returns their names."""
        scene = self._require(env_id)
        self._drop_bones(scene, handle)
        _delete_gone(scene)
        root = scene.mocap_names[handle]
        names = [f'{root}_bone{index}' for index in range(count)]
        for name in names:
            scene.asset_cache.add(None, scene.spec.worldbody.add_body(name=name, mocap=True, pos=list(_MOCAP_PARK)))
        if names:
            scene.bones[handle] = names
        scene.dirty = True
        return names

    def set_bone_poses(self, env_id: int, handle: int, pos: np.ndarray, quat: np.ndarray) -> None:
        """Set the runtime poses (bones, 3) and (bones, 4) of a pooled body's bones, nothing before they are compiled."""
        scene = self._require(env_id)
        model = scene.model
        data = scene.data
        ids = scene.bone_ids.get(handle)
        if ids is None:
            names = scene.bones.get(handle)
            if not names or model is None:
                return
            bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in names]
            if min(bodies) < 0:
                return
            ids = scene.bone_ids[handle] = model.body_mocapid[bodies]
        if data is None:
            return
        data.mocap_pos[ids] = pos
        data.mocap_quat[ids] = quat

    def set_mocap_pose(
        self,
        env_id: int,
        handle: int,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float],
    ) -> None:
        """Set the runtime pose of a mocap body (no physics integration, no recompile)."""
        scene = self._require(env_id)
        model = scene.model
        data = scene.data
        if model is None or data is None:
            raise RuntimeError(f'env {env_id} not compiled')
        index = self._mocap_index(scene, model, handle)
        data.mocap_pos[index] = pos
        data.mocap_quat[index] = quat

    def free_mocap(self, env_id: int, handle: int) -> None:
        """Park a mocap body offscreen and recycle its handle (stays allocated, no recompile)."""
        scene = self._require(env_id)
        if handle not in scene.mocap_names:
            return
        model = scene.model
        data = scene.data
        if model is not None and data is not None:
            index = self._mocap_index(scene, model, handle)
            data.mocap_pos[index] = _MOCAP_PARK
            data.mocap_quat[index] = (1.0, 0.0, 0.0, 0.0)
            self.set_bone_poses(env_id, handle, np.array(_MOCAP_PARK), np.array((1.0, 0.0, 0.0, 0.0)))
        scene.mocap_free.append(handle)

    def _require(self, env_id: int) -> _EnvScene:
        scene = self._envs.get(env_id)
        if scene is None:
            raise KeyError(f'env {env_id} not initialized, call ensure_env first')
        return scene

    def _assign_name(self, scene: _EnvScene, body: mujoco.MjsBody) -> str:
        candidate = sanitize_id(body.name) if body.name else 'body'
        if candidate not in scene.names:
            body.name = candidate
            return candidate
        suffix = 0
        while f'{candidate}_{suffix}' in scene.names:
            suffix += 1
        unique = f'{candidate}_{suffix}'
        body.name = unique
        return unique

    def _detach_body(self, scene: _EnvScene, name: str) -> bool:
        body = scene.spec.body(name)
        if body is None:
            return False
        for handle in [h for h, n in scene.mocap_names.items() if n == name]:
            self._drop_bones(scene, handle)
            del scene.mocap_names[handle]
        scene.gone.append(body)
        scene.velocities.pop(name, None)
        scene.dynamic.pop(name, None)
        scene.carried.pop(name, None)
        return True

    @staticmethod
    def _drop_bones(scene: _EnvScene, handle: int) -> None:
        names = scene.bones.pop(handle, [])
        scene.bone_ids.pop(handle, None)
        scene.orphans = scene.orphans or bool(names)
        scene.gone.extend(body for name in names if (body := scene.spec.body(name)) is not None)

    def _mocap_index(self, scene: _EnvScene, model: mujoco.MjModel, handle: int) -> int:
        name = scene.mocap_names[handle]
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sanitize_id(name))
        return int(model.body_mocapid[body_id])


def _carry_state(
    old_model: mujoco.MjModel,
    old_data: mujoco.MjData,
    new_model: mujoco.MjModel,
    new_data: mujoco.MjData,
    left: _Names,
) -> None:
    """Copy qpos/qvel by joint name and ctrl by actuator name for joints and actuators that survive the recompile, none for a name in left, which a new element may carry again."""
    for joint_id in range(new_model.njnt):
        name = mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is None or name in left.joints:
            continue
        old_id = mujoco.mj_name2id(old_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if old_id < 0:
            continue
        _copy_joint(old_model, old_data, old_id, new_model, new_data, joint_id)
    for actuator_id in range(new_model.nu):
        name = mujoco.mj_id2name(new_model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
        if name is None or name in left.actuators:
            continue
        old_id = mujoco.mj_name2id(old_model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if old_id >= 0:
            new_data.ctrl[actuator_id] = old_data.ctrl[old_id]
    new_data.time = old_data.time


def _copy_joint(
    old_model: mujoco.MjModel,
    old_data: mujoco.MjData,
    old_id: int,
    new_model: mujoco.MjModel,
    new_data: mujoco.MjData,
    new_id: int,
) -> None:
    if old_model.jnt_type[old_id] != new_model.jnt_type[new_id]:
        return
    old_q = int(old_model.jnt_qposadr[old_id])
    new_q = int(new_model.jnt_qposadr[new_id])
    old_v = int(old_model.jnt_dofadr[old_id])
    new_v = int(new_model.jnt_dofadr[new_id])
    nq = _joint_nq(int(new_model.jnt_type[new_id]))
    nv = _joint_nv(int(new_model.jnt_type[new_id]))
    new_data.qpos[new_q : new_q + nq] = old_data.qpos[old_q : old_q + nq]
    new_data.qvel[new_v : new_v + nv] = old_data.qvel[old_v : old_v + nv]


def _joint_nq(jnt_type: int) -> int:
    if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
        return 7
    if jnt_type == mujoco.mjtJoint.mjJNT_BALL:
        return 4
    return 1


def _joint_nv(jnt_type: int) -> int:
    if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
        return 6
    if jnt_type == mujoco.mjtJoint.mjJNT_BALL:
        return 3
    return 1


def parse_capture_size(value: str) -> tuple[int, int]:
    """Parse WxH into positive (width, height), empty meaning DEFAULT_CAPTURE_SIZE."""
    if not value.strip():
        return DEFAULT_CAPTURE_SIZE
    match = _RESOLUTION.fullmatch(value.strip())
    if match is None or 0 in (int(match[1]), int(match[2])):
        raise ValueError(f'viewport.resolution: expected WxH, got {value!r}')
    return int(match[1]), int(match[2])


__all__ = [
    'AssetCache',
    'LoopRates',
    'MeshAsset',
    'RejectedBodies',
    'SceneStore',
    'DEFAULT_CAPTURE_SIZE',
    'env_prefix',
    'parse_capture_size',
    'sanitize_id',
]
