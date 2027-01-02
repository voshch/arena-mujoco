import socket
import struct
import threading
import time

import pytest

REQUEST = struct.Struct('<I')
REPLY = struct.Struct('<?d')


@pytest.fixture
def ros():
    import rclpy

    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def controller(ros):
    from arena_mujoco import context
    from arena_mujoco.run_mujoco import MujocoController
    from arena_mujoco.scene import SceneStore

    class RecordingStore(SceneStore):
        def __init__(self) -> None:
            super().__init__()
            self.threads: list[threading.Thread] = []

        def step(self, n: int = 1) -> None:
            self.threads.append(threading.current_thread())
            super().step(n)

    store = RecordingStore()
    context.set_scene_store(store)
    node = MujocoController(store, headless=True)
    try:
        yield node, store
    finally:
        node.destroy_node()


def test_socket_steps_run_on_the_thread_spinning_the_server(controller):
    import rclpy.executors
    from arena_rclpy_mixins.step_socket import socket_path

    node, store = controller
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, name='spinner', daemon=True)
    spinner.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(10.0)
            client.connect(socket_path())
            client.send(REQUEST.pack(25))
            ok, sim_time = REPLY.unpack(client.recv(REPLY.size))
    finally:
        executor.shutdown()
        spinner.join(10.0)
    assert ok and sim_time >= 0.05 - 1e-9
    assert store.threads and set(store.threads) == {spinner}


def test_a_step_window_publishes_the_clock_at_every_ros_period(controller):
    import rclpy
    import rclpy.executors
    import rosgraph_msgs.msg
    import std_srvs.srv
    from arena_mujoco_msgs.srv import SetLoopRates
    from arena_rclpy_mixins.step_socket import socket_path

    node, _ = controller
    listener = rclpy.create_node('clock_listener')
    stamps: list[float] = []
    listener.create_subscription(rosgraph_msgs.msg.Clock, '/clock', lambda msg: stamps.append(msg.clock.sec + msg.clock.nanosec * 1e-9), 100)
    rates = listener.create_client(SetLoopRates, 'mujoco/SetLoopRates')
    pause = listener.create_client(std_srvs.srv.Trigger, 'mujoco/PauseSimulation')
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(listener)
    spinner = threading.Thread(target=executor.spin, name='spinner', daemon=True)
    spinner.start()
    try:
        assert rates.wait_for_service(timeout_sec=10.0)
        assert rates.call(SetLoopRates.Request(physics=0.002, ros=0.01, render=0.01), timeout_sec=10.0).success
        deadline = time.monotonic() + 10.0
        while node.count_subscribers('/clock') < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pause.wait_for_service(timeout_sec=10.0)
        assert pause.call(std_srvs.srv.Trigger.Request(), timeout_sec=10.0).success
        seen = -1
        while seen != len(stamps):
            seen = len(stamps)
            time.sleep(0.5)
        start = stamps[-1]
        stamps.clear()
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(10.0)
            client.connect(socket_path())
            client.send(REQUEST.pack(40))
            ok, _ = REPLY.unpack(client.recv(REPLY.size))
        time.sleep(1.0)
    finally:
        executor.shutdown()
        spinner.join(10.0)
        listener.destroy_node()
    assert ok
    assert stamps == pytest.approx([start + 0.01 * k for k in range(1, 9)])


@pytest.mark.parametrize('paused', [True, False])
def test_a_step_builds_a_world_at_rest_only_in_an_unpaused_sim(controller, paused: bool) -> None:
    from std_srvs.srv import Trigger

    node, store = controller
    store.ensure_env(7)
    model = store.get_model(7)
    (node._cb_pause if paused else node._cb_unpause)(Trigger.Request(), Trigger.Response())
    store.add_body(7, lambda spec: spec.worldbody.add_body(name='leaf'))
    before = store.time
    assert node._step_n(10) > before
    assert (store.get_model(7) is model) is paused


def test_a_robot_that_joins_a_paused_env_between_two_steps_is_in_the_second(controller) -> None:
    import mujoco
    from std_srvs.srv import Trigger

    def robot(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name='robot', pos=[0.0, 0.0, 5.0])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        body.add_freejoint()
        return body

    node, store = controller
    store.ensure_env(7)
    model = store.get_model(7)
    node._cb_pause(Trigger.Request(), Trigger.Response())
    store.add_body(7, lambda spec: spec.worldbody.add_body(name='leaf'))
    node._step_n(10)
    assert store.get_model(7) is model
    store.add_body(7, robot)
    node._step_n(10)
    assert store.get_model(7).nbody == model.nbody + 2
    assert store.get_data(7).body('robot').xpos[2] < 5.0


def test_a_command_received_in_a_held_sim_acts_in_the_next_step(controller) -> None:
    import mujoco
    import sensor_msgs.msg
    from arena_mujoco import control
    from std_srvs.srv import Trigger

    def arm(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name='arm', pos=[0.0, 0.0, 5.0])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        body.add_joint(name='arm_hinge', axis=[0.0, 0.0, 1.0])
        servo = spec.add_actuator(name='servo', trntype=mujoco.mjtTrn.mjTRN_JOINT, target='arm_hinge')
        servo.set_to_position(kp=100.0)
        return body

    node, store = controller
    store.ensure_env(7)
    store.add_body(7, arm)
    store.recompile(7)
    robot = control._Robot(7, ('hinge',), {'hinge': ('servo', '', '')}, 'arm')
    robot.mjcf_joints = {'hinge': 'arm_hinge'}
    control._robots[(7, 'arm')] = robot
    try:
        node._cb_pause(Trigger.Request(), Trigger.Response())
        node._step_n(10)
        robot.stage_position(sensor_msgs.msg.JointState(name=['hinge'], position=[0.5]))
        node._step_n(10)
        assert store.get_data(7).joint('arm_hinge').qpos[0] > 0.0
    finally:
        del control._robots[(7, 'arm')]
