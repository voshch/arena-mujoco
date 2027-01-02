"""ros2_control bridge: per-joint position+velocity actuators wired to JointState topics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import sensor_msgs.msg

from arena_mujoco import hooks
from arena_mujoco.context import get_scene_store
from arena_mujoco.drives import JointDrive
from arena_mujoco.scene import sanitize_id
from arena_mujoco.stamp import make_stamp

if TYPE_CHECKING:
    import rclpy.publisher
    import rclpy.subscription

    from arena_mujoco.services.SpawnUrdf import RobotEntry

_POSITION_KP = 1.0e3
_POSITION_KV = 1.0e2
_VELOCITY_KV = 1.0e2


class _Robot:
    """Live wiring for one spawned robot: actuator maps, command staging, ROS endpoints."""

    def __init__(
        self,
        env_id: int,
        joint_names: tuple[str, ...],
        actuators: dict[str, tuple[str, str, str]],
        prim_name: str,
    ) -> None:
        self.env_id = env_id
        self.prim_name = prim_name
        self.joint_names = joint_names
        self.actuators = actuators
        self.mjcf_joints: dict[str, str] = {}
        self._pos_ids: dict[str, int] = {}
        self._vel_ids: dict[str, int] = {}
        self._eff_ids: dict[str, int] = {}
        self._joint_ids: dict[str, int] = {}
        self._model: mujoco.MjModel | None = None
        self._staged: dict[int, float] = {}
        self.pub: rclpy.publisher.Publisher | None = None
        self.mimics: tuple[str, ...] = ()
        self.mimic_pub: rclpy.publisher.Publisher | None = None
        self.initial_positions: dict[str, float] = {}
        self.sub_vel: rclpy.subscription.Subscription | None = None
        self.sub_pos: rclpy.subscription.Subscription | None = None
        self.sub_eff: rclpy.subscription.Subscription | None = None
        self.released = False
        self._released_model: mujoco.MjModel | None = None

    def stage_velocity(self, msg: sensor_msgs.msg.JointState) -> None:
        """Map each commanded velocity onto its velocity actuator's ctrl."""
        for name, value in zip(msg.name, msg.velocity, strict=False):
            entry = self.actuators.get(name)
            if entry is None or not math.isfinite(value):
                continue
            actuator_id = self._vel_ids.get(entry[1])
            if actuator_id is not None:
                self._staged[actuator_id] = float(value)

    def stage_position(self, msg: sensor_msgs.msg.JointState) -> None:
        """Map each commanded position onto its position actuator's ctrl."""
        for name, value in zip(msg.name, msg.position, strict=False):
            entry = self.actuators.get(name)
            if entry is None or not math.isfinite(value):
                continue
            actuator_id = self._pos_ids.get(entry[0])
            if actuator_id is not None:
                self._staged[actuator_id] = float(value)

    def stage_effort(self, msg: sensor_msgs.msg.JointState) -> None:
        """Map each commanded effort onto its motor actuator's ctrl, releasing the spawn hold on the first finite one."""
        self.released = self.released or any(math.isfinite(value) for value in msg.effort)
        for name, value in zip(msg.name, msg.effort, strict=False):
            entry = self.actuators.get(name)
            if entry is None or not math.isfinite(value):
                continue
            actuator_id = self._eff_ids.get(entry[2])
            if actuator_id is not None:
                self._staged[actuator_id] = float(value)

    def resolve(self, model: mujoco.MjModel) -> None:
        """Resolve actuator and joint names to ids against the live model, rebinding on recompile."""
        self._pos_ids.clear()
        self._vel_ids.clear()
        self._eff_ids.clear()
        self._joint_ids.clear()
        self._staged.clear()
        for pos_name, vel_name, eff_name in self.actuators.values():
            pos_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, pos_name)
            vel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, vel_name)
            if pos_id >= 0:
                self._pos_ids[pos_name] = pos_id
            eff_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, eff_name)
            if vel_id >= 0:
                self._vel_ids[vel_name] = vel_id
            if eff_id >= 0:
                self._eff_ids[eff_name] = eff_id
        for joint, mjcf in self.mjcf_joints.items():
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mjcf)
            if jnt_id >= 0:
                self._joint_ids[joint] = jnt_id
        self._model = model

    def _release_holds(self, model: mujoco.MjModel) -> None:
        """Zero the gains of the position actuators holding effort-commanded joints at their spawn pose."""
        for pos_name, _, eff_name in self.actuators.values():
            actuator_id = self._pos_ids.get(pos_name)
            if eff_name and actuator_id is not None:
                model.actuator_gainprm[actuator_id, 0] = 0.0
                model.actuator_biasprm[actuator_id, 1:3] = 0.0
        self._released_model = model

    def command_initial_positions(self) -> None:
        """Put every position servo of a joint with an initial position at it."""
        store = get_scene_store()
        model = store.get_model(self.env_id)
        data = store.get_data(self.env_id)
        if model is None or data is None:
            return
        if self._model is not model:
            self.resolve(model)
        for joint, position in self.initial_positions.items():
            actuator_id = self._pos_ids.get(self.actuators.get(joint, ('', '', ''))[0])
            if actuator_id is not None:
                self._staged[actuator_id] = position
                data.ctrl[actuator_id] = position

    def apply(self) -> tuple[mujoco.MjModel, mujoco.MjData] | None:
        """Write the staged commands onto the env's data, returned with its model, None without one."""
        store = get_scene_store()
        model = store.get_model(self.env_id)
        data = store.get_data(self.env_id)
        if model is None or data is None:
            return None
        if self._model is not model:
            self.resolve(model)
        if self.released and self._released_model is not model:
            self._release_holds(model)
        for actuator_id, value in self._staged.items():
            data.ctrl[actuator_id] = value
        return model, data

    def apply_and_publish(self, sim_time: float) -> None:
        """Write the staged commands, then publish the joint states."""
        live = self.apply()
        if live is None or self.pub is None:
            return
        model, data = live
        self.pub.publish(self._joint_state_msg(model, data, sim_time, self.joint_names))
        if self.mimic_pub is not None:
            self.mimic_pub.publish(self._joint_state_msg(model, data, sim_time, self.mimics))

    def _joint_state_msg(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sim_time: float,
        joint_names: tuple[str, ...],
    ) -> sensor_msgs.msg.JointState:
        msg = sensor_msgs.msg.JointState()
        msg.header.stamp = make_stamp(sim_time)
        names: list[str] = []
        positions: list[float] = []
        velocities: list[float] = []
        efforts: list[float] = []
        for joint in joint_names:
            jnt_id = self._joint_ids.get(joint)
            if jnt_id is None:
                continue
            qadr = int(model.jnt_qposadr[jnt_id])
            vadr = int(model.jnt_dofadr[jnt_id])
            names.append(joint)
            positions.append(float(data.qpos[qadr]))
            velocities.append(float(data.qvel[vadr]))
            efforts.append(float(data.qfrc_actuator[vadr]))
        msg.name = names
        msg.position = positions
        msg.velocity = velocities
        msg.effort = efforts
        return msg


_robots: dict[tuple[int, str], _Robot] = {}

_pending: dict[str, dict[str, tuple[str, str, str]]] = {}
_pending_mjcf: dict[str, dict[str, str]] = {}


def _joints_under(root: mujoco.MjsBody) -> list[mujoco.MjsJoint]:
    """Return every actuatable joint in the subtree rooted at root."""
    joints: list[mujoco.MjsJoint] = []
    stack = [root]
    while stack:
        body = stack.pop()
        joints.extend(j for j in body.joints if j.type != mujoco.mjtJoint.mjJNT_FREE)
        stack.extend(body.bodies)
    return joints


def _actuator_names(joint_mjcf: str) -> tuple[str, str, str]:
    """Name the position, velocity and effort actuators off the compiled MJCF joint name."""
    return f'{joint_mjcf}_pos', f'{joint_mjcf}_vel', f'{joint_mjcf}_eff'


def _prm(*vals: float) -> list[float]:
    """Pad leading gain/bias coefficients to MuJoCo's fixed length-10 actuator prm vector."""
    return [*vals, *([0.0] * (10 - len(vals)))]


def _limit_force(act: mujoco.MjsActuator, joint: mujoco.MjsJoint) -> None:
    """Clamp the actuator to its joint's force range."""
    low, high = joint.actfrcrange
    if high > low:
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [low, high]


def _add_position_actuator(spec: mujoco.MjSpec, joint: mujoco.MjsJoint, name: str, drive: JointDrive | None) -> None:
    """Add a position-servo actuator (kp position feedback, kv damping) targeting joint, with the URDF params when given."""
    kp, kv = (drive.kp, drive.kd) if drive is not None else (_POSITION_KP, _POSITION_KV)
    act = spec.add_actuator()
    act.name = name
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = joint.name
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.gainprm = _prm(kp)
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.biasprm = _prm(0.0, -kp, -kv)
    _limit_force(act, joint)


def _add_velocity_actuator(spec: mujoco.MjSpec, joint: mujoco.MjsJoint, name: str) -> None:
    """Add a velocity-servo actuator (kv velocity feedback) targeting joint."""
    act = spec.add_actuator()
    act.name = name
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = joint.name
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.gainprm = _prm(_VELOCITY_KV)
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.biasprm = _prm(0.0, 0.0, -_VELOCITY_KV)
    _limit_force(act, joint)


def _add_effort_actuator(spec: mujoco.MjSpec, joint: mujoco.MjsJoint, name: str, effort: float) -> None:
    """Add a motor actuator applying the commanded effort raw, clamped to +-effort."""
    act = spec.add_actuator()
    act.name = name
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = joint.name
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.gainprm = _prm(1.0)
    act.biastype = mujoco.mjtBias.mjBIAS_NONE
    act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.forcerange = [-effort, effort]


def _add_mimic(spec: mujoco.MjSpec, follower: str, leader: str, multiplier: float, offset: float) -> None:
    """Constrain follower = offset + multiplier * leader with a joint equality."""
    eq = spec.add_equality()
    eq.name = f'{follower}_mimic'
    eq.type = mujoco.mjtEq.mjEQ_JOINT
    eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
    eq.name1 = follower
    eq.name2 = leader
    eq.data[:2] = [offset, multiplier]


def _turns_freely(joint: mujoco.MjsJoint) -> bool:
    """Whether joint is a hinge without position limits."""
    low, high = joint.range
    return joint.type == mujoco.mjtJoint.mjJNT_HINGE and low >= high


def _pre_compile(
    env_id: int,
    spec: mujoco.MjSpec,
    robot_root_body: mujoco.MjsBody,
    robot_entry: RobotEntry,
    joint_names: list[str],
) -> None:
    """Add actuators per actuated joint and mimic equalities, record the actuator map."""
    joints = {j.name: j for j in _joints_under(robot_root_body) if j.name}
    attached = sorted(joints)
    actuator_map: dict[str, tuple[str, str, str]] = {}
    mjcf_map: dict[str, str] = {}
    for urdf_joint in joint_names:
        joint_mjcf = _match_joint(attached, urdf_joint)
        if joint_mjcf is None:
            continue
        if urdf_joint in robot_entry.mimics:
            mjcf_map[urdf_joint] = joint_mjcf
            continue
        ifaces = robot_entry.command_interfaces.get(urdf_joint) or ()
        drive = robot_entry.drives.get(urdf_joint)
        if not ifaces and drive is None and _turns_freely(joints[joint_mjcf]):
            mjcf_map[urdf_joint] = joint_mjcf
            continue
        add_eff = drive is not None and drive.kind == 'effort'
        add_pos = 'position' in ifaces or add_eff
        add_vel = ('velocity' in ifaces or not add_pos) and not add_eff
        pos_name, vel_name, eff_name = _actuator_names(joint_mjcf)
        if add_pos:
            _add_position_actuator(spec, joints[joint_mjcf], pos_name, drive)
        if add_vel:
            _add_velocity_actuator(spec, joints[joint_mjcf], vel_name)
        if drive is not None and add_eff:
            _add_effort_actuator(spec, joints[joint_mjcf], eff_name, drive.effort)
        actuator_map[urdf_joint] = (pos_name if add_pos else '', vel_name if add_vel else '', eff_name if add_eff else '')
        mjcf_map[urdf_joint] = joint_mjcf
    for follower, (leader, multiplier, offset) in robot_entry.mimics.items():
        follower_mjcf = mjcf_map.get(follower)
        leader_mjcf = _match_joint(attached, leader)
        if follower_mjcf is not None and leader_mjcf is not None:
            _add_mimic(spec, follower_mjcf, leader_mjcf, multiplier, offset)
    _pending[robot_entry.prim_name] = actuator_map
    _pending_mjcf[robot_entry.prim_name] = mjcf_map


def _match_joint(attached: list[str], urdf_joint: str) -> str | None:
    """Find the compiled MJCF joint for urdf_joint among attached names."""
    suffix = sanitize_id(urdf_joint)
    delimited = f'_{suffix}'
    candidates = [c for c in attached if c == suffix or c.endswith(delimited)]
    return min(candidates, key=len) if candidates else None


def _apply_initial_positions(env_id: int, robot: _Robot, positions: dict[str, float]) -> None:
    """Start each joint at its initial position, with its position servo holding it there."""
    store = get_scene_store()
    model = store.get_model(env_id)
    data = store.get_data(env_id)
    if model is None or data is None:
        return
    for urdf_joint, position in positions.items():
        joint_mjcf = robot.mjcf_joints.get(urdf_joint)
        if joint_mjcf is None:
            continue
        data.qpos[model.joint(joint_mjcf).qposadr[0]] = position
        pos_name = robot.actuators.get(urdf_joint, ('', '', ''))[0]
        if pos_name:
            data.ctrl[model.actuator(pos_name).id] = position
    mujoco.mj_forward(model, data)


def _post_spawn(
    env_id: int,
    name: str,
    robot_entry: RobotEntry,
    joint_names: list[str],
) -> None:
    """Create the command subscribers and the joint_states publisher for this robot."""
    actuator_map = _pending.pop(robot_entry.prim_name, {})
    robot = _Robot(env_id, tuple(joint_names), actuator_map, robot_entry.prim_name)
    robot.mjcf_joints = _pending_mjcf.pop(robot_entry.prim_name, {})
    robot.initial_positions = robot_entry.initial_positions
    _apply_initial_positions(env_id, robot, robot_entry.initial_positions)
    ns = _namespace(robot_entry)
    node = hooks.get_node()

    robot.pub = node.create_publisher(sensor_msgs.msg.JointState, f'{ns}/mujoco/joint_states', 10)
    robot.mimics = tuple(follower for follower in robot_entry.mimics if follower in robot.mjcf_joints)
    if robot.mimics:
        robot.mimic_pub = node.create_publisher(sensor_msgs.msg.JointState, robot_entry.joint_states_topic, 10)
    robot.sub_vel = node.create_subscription(
        sensor_msgs.msg.JointState,
        f'{ns}/mujoco/joint_commands_velocity',
        robot.stage_velocity,
        10,
    )
    robot.sub_pos = node.create_subscription(
        sensor_msgs.msg.JointState,
        f'{ns}/mujoco/joint_commands_position',
        robot.stage_position,
        10,
    )
    robot.sub_eff = node.create_subscription(
        sensor_msgs.msg.JointState,
        f'{ns}/mujoco/joint_commands_effort',
        robot.stage_effort,
        10,
    )
    _robots[(env_id, name)] = robot


def command_initial_positions(env_id: int, prim_name: str) -> None:
    """Put the position servos of the robot rooted at prim_name at their initial positions, nothing for any other body."""
    key = sanitize_id(prim_name)
    for robot in _robots.values():
        if robot.env_id == env_id and robot.prim_name == key:
            robot.command_initial_positions()


def _despawn(env_id: int, robot_entry: RobotEntry) -> None:
    node = hooks.get_node()
    for key, robot in list(_robots.items()):
        if robot.env_id != env_id or robot.prim_name != robot_entry.prim_name:
            continue
        if robot.pub is not None:
            node.destroy_publisher(robot.pub)
        if robot.mimic_pub is not None:
            node.destroy_publisher(robot.mimic_pub)
        if robot.sub_vel is not None:
            node.destroy_subscription(robot.sub_vel)
        if robot.sub_pos is not None:
            node.destroy_subscription(robot.sub_pos)
        if robot.sub_eff is not None:
            node.destroy_subscription(robot.sub_eff)
        del _robots[key]


def _pre_step() -> None:
    """Apply the commands that have arrived since the last step."""
    for robot in _robots.values():
        robot.apply()


def _pump() -> None:
    """Apply staged commands and publish joint states for every active robot."""
    store = get_scene_store()
    for robot in _robots.values():
        robot.apply_and_publish(store.get_clock_time(robot.env_id))


def _namespace(robot_entry: RobotEntry) -> str:
    """Derive the bridge ROS namespace from the adapter-supplied joint_states_topic."""
    return robot_entry.joint_states_topic.removesuffix('/joint_states')


hooks.register_pre_compile(_pre_compile)
hooks.register_post_spawn(_post_spawn)
hooks.register_despawn(_despawn)
hooks.register_pre_step(_pre_step)
hooks.register_pump(_pump)


def get_robot(env_id: int, name: str) -> _Robot | None:
    """Return the live control wiring for (env_id, name), or None if not spawned."""
    return _robots.get((env_id, name))


def find_robot(env_id: int, prim_name: str) -> _Robot | None:
    """Return the live control wiring of the robot of env_id whose root body id is prim_name, or None."""
    return next((robot for robot in _robots.values() if robot.env_id == env_id and robot.prim_name == prim_name), None)


__all__ = ['find_robot', 'get_robot']
