"""Real SpawnUrdf handler: load a URDF, attach it into the env spec, register its mapping."""

from __future__ import annotations

import copy
import logging
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import mujoco
from arena_mujoco_msgs.srv import SpawnUrdf
from arena_robots.Sensor import SensorSpec

from arena_mujoco import hooks
from arena_mujoco.context import get_scene_store
from arena_mujoco.drives import JointDrive, joint_drives
from arena_mujoco.gather import get_gather
from arena_mujoco.mesh_mat import COLLISION_GROUP, MeshPart, mesh_parts, part_material
from arena_mujoco.rollers import add_rollers, apply_friction, declared_friction, roller_wheels
from arena_mujoco.scene import AssetCache, RejectedBodies, sanitize_id

from .utils import Service

if TYPE_CHECKING:
    from geometry_msgs.msg import Pose

_DROP_TAGS = ('ros2_control', 'transmission', 'gazebo')

_parts_by_file: dict[str, tuple[MeshPart, ...]] = {}

_logger = logging.getLogger(__name__)

_RGBA_UNSET = (0.5, 0.5, 0.5, 1.0)

_JOINT_ARMATURE = 0.2
_MIN_JOINT_ACCELERATION = 50.0


_CAMERA_KINDS = frozenset({'camera', 'depth', 'depth_camera', 'rgbd_camera'})


@dataclass(frozen=True)
class ScanAxis:
    """Ray fan of a lidar along one axis, both end angles included."""

    samples: int
    min_angle: float
    max_angle: float


@dataclass(frozen=True)
class UrdfSensor:
    """One <gazebo reference><sensor> element of the robot URDF."""

    kind: str
    link: str
    pose: tuple[float, float, float, float, float, float]
    update_rate: float | None
    horizontal_fov: float | None
    width: int | None
    height: int | None
    near: float | None
    far: float | None
    horizontal: ScanAxis | None = None
    vertical: ScanAxis | None = None

    @property
    def is_camera(self) -> bool:
        return self.kind in _CAMERA_KINDS


def _number(element: ET.Element, path: str) -> float | None:
    text = element.findtext(path)
    return float(text) if text and text.strip() else None


def _whole(element: ET.Element, path: str) -> int | None:
    value = _number(element, path)
    return None if value is None else int(value)


def _scan_axis(element: ET.Element, axis: str) -> ScanAxis | None:
    samples = _whole(element, f'.//scan/{axis}/samples')
    low = _number(element, f'.//scan/{axis}/min_angle')
    high = _number(element, f'.//scan/{axis}/max_angle')
    if samples is None or low is None or high is None:
        return None
    return ScanAxis(samples=samples, min_angle=low, max_angle=high)


def _first_number(element: ET.Element, *paths: str) -> float | None:
    for path in paths:
        value = _number(element, path)
        if value is not None:
            return value
    return None


def urdf_sensors(root: ET.Element) -> dict[str, UrdfSensor]:
    """Sensor declarations of a URDF by <sensor> name, one referenced to a joint sits on that joint's child link."""
    child_links = {joint.attrib.get('name'): child.attrib.get('link') for joint in root.findall('joint') if (child := joint.find('child')) is not None}
    sensors: dict[str, UrdfSensor] = {}
    for gazebo in root.iter('gazebo'):
        reference = gazebo.attrib.get('reference')
        link = child_links.get(reference) or reference
        if not link:
            continue
        for element in gazebo.iter('sensor'):
            name = element.attrib.get('name')
            if not name:
                continue
            x, y, z, roll, pitch, yaw = (float(v) for v in element.findtext('pose', '0 0 0 0 0 0').split())
            sensors[name] = UrdfSensor(
                kind=element.attrib.get('type', ''),
                link=link.replace('-', '_'),
                pose=(x, y, z, roll, pitch, yaw),
                update_rate=_number(element, 'update_rate'),
                horizontal_fov=_number(element, './/horizontal_fov'),
                width=_whole(element, './/image/width'),
                height=_whole(element, './/image/height'),
                near=_first_number(element, './/clip/near', './/range/min'),
                far=_first_number(element, './/clip/far', './/range/max'),
                horizontal=_scan_axis(element, 'horizontal'),
                vertical=_scan_axis(element, 'vertical'),
            )
    return sensors


@dataclass(frozen=True)
class RobotEntry:
    """Spawn record mapping a robot's ROS names to its MJCF and TF ids."""

    robot_model: str
    tf_prefix: str
    base_frame: str
    prim_name: str
    localization: bool
    joint_names: tuple[str, ...]
    joint_states_topic: str
    cmd_vel_topic: str
    odom_topic: str
    command_interfaces: dict[str, tuple[str, ...]]
    urdf_sensors: dict[str, UrdfSensor]
    sensors: tuple[SensorSpec, ...]
    tf_topic: str = '/tf'
    initial_positions: dict[str, float] = field(default_factory=dict)
    mimics: dict[str, tuple[str, float, float]] = field(default_factory=dict)
    drives: dict[str, JointDrive] = field(default_factory=dict)


_robots: dict[tuple[int, str], RobotEntry] = {}


def get_robot(env_id: int, name: str) -> RobotEntry | None:
    """Return the spawn record for (env_id, name), or None if no robot was spawned under it."""
    return _robots.get((env_id, name))


def robot_body(name: str) -> str | None:
    """Root body id of the robot spawned under name in any env, None without one."""
    return next((entry.prim_name for (_, robot), entry in _robots.items() if robot == name), None)


def frame_body(env_id: int, frame: str) -> str | None:
    """Body id of the robot link a TF frame id names, None when no robot of env_id owns the frame."""
    for (robot_env, _), entry in _robots.items():
        if robot_env == env_id and entry.tf_prefix and frame.startswith(entry.tf_prefix):
            prefix = entry.prim_name[: len(entry.prim_name) - len(entry.base_frame)]
            return f'{prefix}{frame[len(entry.tf_prefix) :].replace("-", "_")}'
    return None


def forget_robots(env_id: int, prefix: str) -> None:
    """Fire the despawn hooks for every robot of env_id whose root body id starts with prefix."""
    key = sanitize_id(prefix) if prefix else ''
    for robot_key, entry in list(_robots.items()):
        if robot_key[0] == env_id and entry.prim_name.startswith(key):
            hooks.fire_despawn(env_id, entry)
            del _robots[robot_key]


def _apply_mesh_parts(robot_spec: mujoco.MjSpec) -> None:
    """Give every mesh geom its file's material and add a sibling geom per further material of that file, meshes of massless geoms with shell inertia."""
    cache = AssetCache()
    for mesh in list(robot_spec.meshes):
        parts = _parts_by_file.get(mesh.file)
        if parts is None:
            continue
        geoms = [geom for geom in robot_spec.geoms if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.meshname == mesh.name]
        massless = all(geom.density == 0.0 for geom in geoms)
        if massless:
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        names = [mesh.name]
        for index, part in enumerate(parts[1:], start=1):
            extra = robot_spec.add_mesh()
            extra.name = f'{mesh.name}_part{index}'
            extra.file = part.file
            extra.scale = list(mesh.scale)
            if massless:
                extra.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            names.append(extra.name)
        for geom in geoms:
            for name, part in zip(names, parts, strict=True):
                target = geom
                if name != mesh.name:
                    target = geom.parent.add_geom()
                    target.type = mujoco.mjtGeom.mjGEOM_MESH
                    target.meshname = name
                    target.pos = list(geom.pos)
                    target.quat = list(geom.quat)
                    target.contype = geom.contype
                    target.conaffinity = geom.conaffinity
                    target.group = geom.group
                    target.density = geom.density
                material = part_material(robot_spec, cache, part)
                if material is not None:
                    target.material = material
                    target.rgba = list(_RGBA_UNSET)
                elif target is not geom:
                    target.rgba = list(geom.rgba)


def _initial_positions(urdf_path: str) -> dict[str, float]:
    """Radians per joint from each ros2_control position state interface's initial_value."""
    positions: dict[str, float] = {}
    for rc in ET.parse(urdf_path).getroot().iter('ros2_control'):
        for joint in rc.iter('joint'):
            name = joint.get('name')
            for state in joint.findall('state_interface'):
                param = state.find('param[@name="initial_value"]')
                if name and state.get('name') == 'position' and param is not None and param.text:
                    positions[name.replace('-', '_')] = float(param.text)
    return positions


def _mimics(urdf_path: str) -> dict[str, tuple[str, float, float]]:
    """Follower joint to (leader joint, multiplier, offset) from each URDF mimic element."""
    mimics: dict[str, tuple[str, float, float]] = {}
    for joint in ET.parse(urdf_path).getroot().findall('joint'):
        mimic = joint.find('mimic')
        name = joint.get('name')
        if mimic is None or not name or not mimic.get('joint'):
            continue
        mimics[name.replace('-', '_')] = (
            mimic.attrib['joint'].replace('-', '_'),
            float(mimic.get('multiplier', '1')),
            float(mimic.get('offset', '0')),
        )
    return mimics


def _mujoco_compat(urdf_path: str) -> tuple[str, dict[str, tuple[str, ...]], dict[str, UrdfSensor]]:
    """Rewrite urdf_path into a MuJoCo-friendly URDF, return (temp path, command interfaces, sensors)."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    sensors = urdf_sensors(root)

    command_interfaces: dict[str, tuple[str, ...]] = {}
    for rc in root.iter('ros2_control'):
        for joint_el in rc.findall('joint'):
            jname = joint_el.attrib.get('name')
            if not jname:
                continue
            ifaces = tuple(ci.attrib['name'] for ci in joint_el.findall('command_interface') if ci.attrib.get('name'))
            command_interfaces[jname.replace('-', '_')] = ifaces

    position_joints = {name for name, ifaces in command_interfaces.items() if 'position' in ifaces}
    for joint in root.findall('joint'):
        dynamics = joint.find('dynamics')
        if dynamics is not None and joint.get('name', '').replace('-', '_') in position_joints:
            dynamics.attrib.pop('damping', None)

    for tag in _DROP_TAGS:
        for el in root.findall(tag):
            root.remove(el)

    link_map: dict[str, str] = {}
    joint_map: dict[str, str] = {}
    for el in root.iter():
        if el.tag == 'link':
            name = el.attrib.get('name')
            if name and '-' in name:
                link_map[name] = name.replace('-', '_')
        elif el.tag == 'joint':
            name = el.attrib.get('name')
            if name and '-' in name:
                joint_map[name] = name.replace('-', '_')

    for el in root.iter():
        if el.tag in ('link', 'joint') and '-' in el.attrib.get('name', ''):
            el.attrib['name'] = el.attrib['name'].replace('-', '_')
        elif el.tag in ('parent', 'child'):
            link = el.attrib.get('link')
            if link in link_map:
                el.attrib['link'] = link_map[link]
        elif el.tag == 'mimic':
            joint = el.attrib.get('joint')
            if joint in joint_map:
                el.attrib['joint'] = joint_map[joint]

    for link in root.findall('link'):
        shown = link.find('visual') is not None
        for shape in [*link.findall('visual'), *link.findall('collision')]:
            mesh = shape.find('geometry/mesh')
            filename = '' if mesh is None else mesh.attrib.get('filename', '').removeprefix('file://')
            if mesh is None or not filename:
                continue
            try:
                parts = mesh_parts(filename)
            except Exception as exc:  # noqa: BLE001 - an unreadable mesh drops that shape, as Gazebo does
                _logger.warning(f'{link.attrib.get("name")} {shape.tag} dropped, mesh {filename!r} unreadable: {exc!r}')
                link.remove(shape)
                continue
            if not parts:
                link.remove(shape)
                continue
            _parts_by_file[parts[0].file] = parts
            mesh.attrib['filename'] = parts[0].file
        if shown and link.find('visual') is None:
            for collision in link.findall('collision'):
                stand_in = copy.deepcopy(collision)
                stand_in.tag = 'visual'
                link.append(stand_in)

    for joint_el in root.findall('joint'):
        for tag in ('parent', 'child'):
            for extra in joint_el.findall(tag)[1:]:
                joint_el.remove(extra)

    compiler = ET.SubElement(ET.SubElement(root, 'mujoco'), 'compiler')
    compiler.set('discardvisual', 'false')
    compiler.set('balanceinertia', 'true')
    compiler.set('fusestatic', 'false')
    compiler.set('strippath', 'false')

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='_mjcompat.urdf', mode='w')
    tree.write(tmp.name, encoding='unicode', xml_declaration=True)
    tmp.close()
    return tmp.name, command_interfaces, sensors


def _hide_collision_shapes(robot_spec: mujoco.MjSpec) -> None:
    """Put the colliding geoms into the group no camera and no lidar sees."""
    for geom in robot_spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.group = COLLISION_GROUP


def _exclude_self_contacts(robot_spec: mujoco.MjSpec) -> None:
    """Exclude contacts between every two colliding bodies of the robot."""
    colliding = [body.name for body in robot_spec.bodies if any(geom.contype or geom.conaffinity for geom in body.geoms)]
    excluded = {frozenset((exclude.bodyname1, exclude.bodyname2)) for exclude in robot_spec.excludes}
    for index, first in enumerate(colliding):
        for second in colliding[index + 1 :]:
            if frozenset((first, second)) not in excluded:
                robot_spec.add_exclude(bodyname1=first, bodyname2=second)


def _armature_floor(joint: mujoco.MjsJoint) -> float:
    """Armature every joint gets, capped so a force-limited motor still accelerates the joint at _MIN_JOINT_ACCELERATION."""
    low, high = joint.actfrcrange
    if high <= low:
        return _JOINT_ARMATURE
    return min(_JOINT_ARMATURE, max(abs(low), abs(high)) / _MIN_JOINT_ACCELERATION)


def _apply_drive_train(joint: mujoco.MjsJoint, drive: JointDrive | None) -> bool:
    """Give joint its drive's authored armature and friction loss, else at least the armature floor, True when a position-driven joint fell back to the floor."""
    if drive is not None and drive.armature is not None:
        joint.armature = drive.armature
    else:
        joint.armature = max(joint.armature, _armature_floor(joint))
    if drive is not None and drive.frictionloss is not None:
        joint.frictionloss = drive.frictionloss
    return drive is not None and drive.armature is None


def _pose_to_mujoco(
    pose: Pose,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Map a geometry_msgs/Pose (orientation xyzw) to MuJoCo (pos, quat wxyz)."""
    p = pose.position
    o = pose.orientation
    return (p.x, p.y, p.z), (o.w, o.x, o.y, o.z)


def _attach_robot(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    robot_spec: mujoco.MjSpec,
    prefix: str,
    base_frame: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    localization: bool,
) -> mujoco.MjsBody:
    """Attach robot_spec under spec's worldbody with prefix, return the attached root body."""
    known = {asset.name for asset in (*spec.textures, *spec.materials, *spec.meshes)}
    frame = spec.worldbody.add_frame(pos=list(pos), quat=list(quat)) if localization else spec.worldbody.add_frame()
    spec.attach(robot_spec, prefix=prefix, frame=frame)
    for asset in (*spec.textures, *spec.materials, *spec.meshes):
        if asset.name not in known:
            cache.add(None, asset)

    base = spec.body(f'{prefix}{base_frame}')
    if base is None:
        raise RuntimeError(f"attached robot base '{prefix}{base_frame}' not found after attach")

    if localization:
        base.add_freejoint().name = f'{prefix}{base_frame}_free'
    else:
        base.pos = list(pos)
        base.quat = list(quat)

    return base


class _UnspawnableRobot(RuntimeError):
    """The robot is in the spec but what its joints and sensors need cannot be added."""


def _add_robot(request: SpawnUrdf.Request) -> tuple[RobotEntry, list[str]]:
    """Attach the robot with its drives and sensors to the env's spec, returns its entry and joint names."""
    store = get_scene_store()
    env_id = int(request.env_id)

    compat_path, command_interfaces, sensors = _mujoco_compat(request.urdf_path)
    robot_spec = mujoco.MjSpec.from_file(compat_path)
    _apply_mesh_parts(robot_spec)

    drives = joint_drives(request.urdf_path)
    floored = [joint.name for joint in robot_spec.joints if _apply_drive_train(joint, drives.get(joint.name))]
    if floored:
        hooks.get_node().get_logger().warning(f'robot {request.name!r}: {len(floored)} position-driven joints have no authored armature and use the floor of at most {_JOINT_ARMATURE} kg m2: {", ".join(floored)}')

    joint_names = tuple(joint.name for joint in robot_spec.joints if joint.name)
    urdf_root = ET.parse(request.urdf_path).getroot()
    apply_friction(robot_spec, declared_friction(urdf_root))
    _hide_collision_shapes(robot_spec)
    add_rollers(robot_spec, roller_wheels(urdf_root))
    _exclude_self_contacts(robot_spec)

    prefix = f'{sanitize_id(request.name)}_'
    pos, quat = _pose_to_mujoco(request.pose)

    captured: dict[str, mujoco.MjSpec | mujoco.MjsBody] = {}
    prim_name = store.add_body(
        env_id,
        lambda spec: _attach(
            captured,
            spec,
            store.asset_cache(env_id),
            robot_spec,
            prefix,
            request.base_frame.replace('-', '_'),
            pos,
            quat,
            request.localization,
        ),
    )

    entry = RobotEntry(
        robot_model=request.robot_model,
        tf_prefix=request.tf_prefix,
        base_frame=request.base_frame,
        prim_name=prim_name,
        localization=request.localization,
        joint_names=joint_names,
        joint_states_topic=request.joint_states_topic,
        cmd_vel_topic=request.cmd_vel_topic,
        odom_topic=request.odom_topic,
        tf_topic=request.tf_topic or '/tf',
        command_interfaces=command_interfaces,
        urdf_sensors=sensors,
        sensors=tuple(SensorSpec(name=item.name, type=item.type, topic=item.topic, frame=item.frame, sensor=item.sensor or None) for item in request.sensors),
        initial_positions=_initial_positions(request.urdf_path),
        mimics=_mimics(request.urdf_path),
        drives=drives,
    )

    if request.localization:
        store.hold_body(env_id, cast(mujoco.MjsBody, captured['root']))
    try:
        hooks.fire_pre_compile(env_id, captured['spec'], captured['root'], entry, list(joint_names))
    except ValueError as exc:
        raise _UnspawnableRobot(str(exc)) from exc
    return entry, list(joint_names)


def _enter_robot(request: SpawnUrdf.Request, entry: RobotEntry, joint_names: list[str]) -> None:
    """Register the robot of the built model and set up its topics."""
    env_id = int(request.env_id)
    _robots[(env_id, request.name)] = entry
    hooks.fire_post_spawn(env_id, request.name, entry, joint_names)


def _spawn_urdf_cb(
    request: SpawnUrdf.Request,
    response: SpawnUrdf.Response,
) -> SpawnUrdf.Response:
    store = get_scene_store()
    env_id = int(request.env_id)
    store.ensure_env(env_id)
    try:
        entry, joint_names = _add_robot(request)
    except _UnspawnableRobot as exc:
        store.discard_pending(env_id)
        hooks.get_node().get_logger().error(f'robot {request.name!r} not spawned: {exc}')
        return response
    try:
        store.recompile(env_id)
    except RejectedBodies as exc:
        hooks.get_node().get_logger().error(f'robot {request.name!r} not spawned: {exc}')
        return response

    _enter_robot(request, entry, joint_names)
    response.path = entry.prim_name
    return response


async def _share_urdf(request: SpawnUrdf.Request, response: SpawnUrdf.Response) -> SpawnUrdf.Response:
    env_id = int(request.env_id)
    get_scene_store().ensure_env(env_id)
    gather = get_gather()
    robot: list[tuple[RobotEntry, list[str]]] = []
    if gather is None or await gather.add(env_id, lambda: robot.append(_add_robot(request)) or True, lambda: _enter_robot(request, *robot[0])) is None:
        return _spawn_urdf_cb(request, response)
    response.path = robot[0][0].prim_name
    return response


def _attach(
    captured: dict[str, mujoco.MjSpec | mujoco.MjsBody],
    spec: mujoco.MjSpec,
    cache: AssetCache,
    robot_spec: mujoco.MjSpec,
    prefix: str,
    base_frame: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    localization: bool,
) -> mujoco.MjsBody:
    """Attach and capture spec plus root body so the caller can hand them to pre-compile hooks."""
    attached = _attach_robot(spec, cache, robot_spec, prefix, base_frame, pos, quat, localization)
    captured['spec'] = spec
    captured['root'] = attached
    return attached


spawn_urdf_service = Service(
    srv_type=SpawnUrdf,
    srv_name='mujoco/SpawnUrdf',
    callback=_spawn_urdf_cb,
    shared=_share_urdf,
)

__all__ = ['frame_body', 'get_robot', 'robot_body', 'spawn_urdf_service']
