"""Requests that arrive together while the sim is paused, sent through the server node's own services."""

from pathlib import Path

import pytest

_CART = """<robot name="cart">
<link name="base"><inertial><mass value="5"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial><collision><geometry><box size="1 1 0.2"/></geometry></collision></link>
<link name="wheel"><inertial><mass value="1"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial><collision><geometry><cylinder radius="0.2" length="0.1"/></geometry></collision></link>
<joint name="axle" type="continuous"><parent link="base"/><child link="wheel"/><axis xyz="0 1 0"/></joint>
<ros2_control name="cart" type="system"><joint name="axle"><command_interface name="velocity"/><state_interface name="position"/></joint></ros2_control>
</robot>"""


@pytest.fixture
def server():
    import rclpy
    import rclpy.executors
    from arena_mujoco_msgs.srv import DeletePrims, SpawnPrims, SpawnUrdf, Step
    from std_srvs.srv import Trigger

    from arena_mujoco import context, hooks
    from arena_mujoco.run_mujoco import MujocoController
    from arena_mujoco.scene import SceneStore
    from arena_mujoco.services.SpawnUrdf import forget_robots

    class CountingStore(SceneStore):
        def __init__(self) -> None:
            super().__init__()
            self.builds: list[int] = []

        def recompile(self, env_id: int) -> None:
            self.builds.append(env_id)
            super().recompile(env_id)

    class Server:
        types = {'DeletePrims': DeletePrims, 'SpawnPrims': SpawnPrims, 'SpawnUrdf': SpawnUrdf, 'Step': Step, 'PauseSimulation': Trigger, 'UnpauseSimulation': Trigger}

        def __init__(self) -> None:
            self.store = CountingStore()
            context.set_scene_store(self.store)
            self.node = MujocoController(self.store, headless=True, viewport=False)
            hooks.set_node(self.node)
            self.caller = rclpy.create_node('caller')
            self.executor = rclpy.executors.SingleThreadedExecutor()
            self.executor.add_node(self.caller)
            self.clients = {name: self.caller.create_client(srv, f'mujoco/{name}') for name, srv in self.types.items()}
            for client in self.clients.values():
                assert client.wait_for_service(timeout_sec=20.0)
            self.executor.add_node(self.node)
            for env_id in (0, 1):
                self.store.ensure_env(env_id)

        def send(self, service: str, /, **fields: object):
            return self.clients[service].call_async(self.types[service].Request(**fields))

        def replies(self, *futures) -> list:
            for future in futures:
                self.executor.spin_until_future_complete(future, timeout_sec=20.0)
                assert future.done()
            return [future.result() for future in futures]

        def pause(self) -> None:
            self.replies(self.send('PauseSimulation'))
            self.store.builds.clear()

    rclpy.init()
    server = Server()
    try:
        yield server
    finally:
        for env_id in (0, 1):
            forget_robots(env_id, '')
        server.executor.shutdown()
        server.node.destroy_node()
        server.caller.destroy_node()
        rclpy.shutdown()


def _cart(tmp_path: Path, name: str, env_id: int = 0, *, broken: bool = False) -> dict:
    """A robot with one wheel, a broken one with a wheel that weighs nothing."""
    urdf = tmp_path / f'cart_{broken}.urdf'
    urdf.write_text(_CART.replace('<mass value="1"/><inertia ixx="0.1" iyy="0.1" izz="0.1"', '<mass value="0"/><inertia ixx="0" iyy="0" izz="0"') if broken else _CART)
    return {'env_id': env_id, 'name': f'env_{env_id}/{name}', 'robot_model': 'cart', 'urdf_path': str(urdf), 'base_frame': 'base', 'tf_prefix': f'env_{env_id}/{name}/', 'joint_states_topic': f'/{name}/joint_states'}


def _box(name: str):
    from arena_mujoco_msgs.msg import Prim, Scale

    prim = Prim(name=name, scale=Scale(x=1.0, y=1.0, z=1.0), is_static=True)
    prim.pose.position.x = 5.0
    prim.pose.orientation.w = 1.0
    return prim


def _roots(server, env_id: int = 0) -> list[str]:
    return sorted(body.name for body in server.store.get_spec(env_id).worldbody.bodies if 'cart' in body.name)


def test_robots_sent_together_share_one_build_and_each_gets_its_topics(server, tmp_path: Path) -> None:
    server.pause()
    server.node._gather.quiet_s = 1.0
    robots = [server.send('SpawnUrdf', **_cart(tmp_path, f'cart_{index}')) for index in range(3)]
    assert sorted(reply.path for reply in server.replies(*robots)) == _roots(server)
    assert len(_roots(server)) == 3
    assert server.store.builds == [0]
    topics = [name for name, _ in server.node.get_topic_names_and_types()]
    assert all(any(topic.startswith(f'/cart_{index}/') for topic in topics) for index in range(3))


def test_a_robot_the_world_cannot_be_built_with_is_refused_alone(server, tmp_path: Path) -> None:
    server.pause()
    server.node._gather.quiet_s = 1.0
    good, broken, late = (server.send('SpawnUrdf', **_cart(tmp_path, name, broken=name == 'broken')) for name in ('good', 'broken', 'late'))
    other = server.send('SpawnUrdf', **_cart(tmp_path, 'good', env_id=1))
    assert [bool(reply.path) for reply in server.replies(good, broken, late, other)] == [True, False, True, True]
    assert server.store.builds.count(1) == 1
    names = [body.name for body in server.store.get_spec(0).bodies]
    assert not [name for name in names if 'broken' in name]
    assert not [actuator.name for actuator in server.store.get_spec(0).actuators if 'broken' in actuator.name]


def test_an_unpaused_sim_builds_for_every_robot(server, tmp_path: Path) -> None:
    server.store.builds.clear()
    robots = [server.send('SpawnUrdf', **_cart(tmp_path, f'cart_{index}')) for index in range(3)]
    assert all(reply.path for reply in server.replies(*robots))
    assert server.store.builds == [0, 0, 0]


@pytest.mark.parametrize(('name', 'fields'), [('Step', {'n': 5}), ('UnpauseSimulation', {}), ('SpawnPrims', {'env_id': 0, 'prims': 1}), ('DeletePrims', {'env_id': 0, 'names': ['env_0/other']})])
def test_a_waiting_robot_is_built_and_answered_before_what_comes_next(server, tmp_path: Path, name: str, fields: dict) -> None:
    server.pause()
    if name == 'SpawnPrims':
        fields = {**fields, 'prims': [_box('env_0/box')]}
    server.node._gather.quiet_s = 60.0
    robot = server.send('SpawnUrdf', **_cart(tmp_path, 'cart'))
    while not server.node._gather.waiting:
        server.executor.spin_once(timeout_sec=1.0)
    assert server.store.builds == []
    after, reply = server.replies(server.send(name, **fields), robot)
    assert after is not None and [reply.path] == _roots(server)
    assert server.store.builds[0] == 0


def test_robots_sent_one_after_the_other_wait_a_few_milliseconds_each(server, tmp_path: Path) -> None:
    server.pause()
    for index in range(3):
        (reply,) = server.replies(server.send('SpawnUrdf', **_cart(tmp_path, f'cart_{index}')))
        assert reply.path
    assert server.store.builds == [0, 0, 0]


def test_a_box_sent_before_a_broken_robot_is_named_when_it_is_lost(server, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    server.pause()
    server.store._envs[0].build_s = 2.5
    box = server.send('SpawnPrims', env_id=0, prims=[_box('env_0/box')])
    assert list(server.replies(box)[0].ret) == [True]
    (reply,) = server.replies(server.send('SpawnUrdf', **_cart(tmp_path, 'broken', broken=True)))
    assert not reply.path
    assert 'env_0_box lost' in capfd.readouterr().err


@pytest.mark.parametrize('paused', [True, False])
def test_a_robot_whose_sensors_cannot_be_set_up_is_refused_whole(server, tmp_path: Path, capfd: pytest.CaptureFixture[str], paused: bool) -> None:
    from arena_mujoco_msgs.msg import Sensor

    from arena_mujoco.sensors import install_sensor_hooks

    install_sensor_hooks()
    if paused:
        server.pause()
    sensors = [Sensor(name=name, type='laserscan', topic=f'/cart/scan_{index}', frame='base') for index, name in enumerate(('scan', 'scan', 'scan_1'))]
    (refused,) = server.replies(server.send('SpawnUrdf', **{**_cart(tmp_path, 'cart'), 'robot_model': 'jackal'}, sensors=sensors))
    assert not refused.path
    assert "'env_0/cart' not spawned" in capfd.readouterr().err
    spec = server.store.get_spec(0)
    assert not [element.name for element in (*spec.bodies, *spec.sites, *spec.joints, *spec.actuators) if 'cart' in element.name]
    (kept,) = server.replies(server.send('SpawnUrdf', **{**_cart(tmp_path, 'cart'), 'robot_model': 'jackal'}, sensors=sensors[:1]))
    assert [kept.path] == _roots(server)


def test_a_robot_shows_its_visuals_and_none_of_its_collision_shapes(server, tmp_path: Path) -> None:
    import mujoco
    import numpy as np

    from arena_mujoco.mesh_mat import COLLISION_GROUP

    urdf = tmp_path / 'mecanum.urdf'
    urdf.write_text(
        _CART.replace('<robot name="cart">', '<robot name="cart" xmlns:gz="http://gazebosim.org/schema">')
        .replace('<cylinder radius="0.2" length="0.1"/></geometry></collision>', '<sphere radius="0.2"/></geometry></collision>')
        .replace('<collision><geometry><box size="1 1 0.2"/>', '<visual><geometry><box size="0.6 0.6 0.2"/></geometry></visual><collision><geometry><box size="1 1 0.2"/>')
        .replace('<ros2_control', '<gazebo reference="wheel"><collision><surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2><fdir1 gz:expressed_in="base">0.7 0.7 0</fdir1></ode></friction></surface></collision></gazebo><ros2_control')
    )
    (reply,) = server.replies(server.send('SpawnUrdf', **{**_cart(tmp_path, 'cart'), 'urdf_path': str(urdf)}))
    assert reply.path
    model, data = server.store.get_model(0), server.store.get_data(0)
    colliding = (model.geom_contype | model.geom_conaffinity) != 0
    robot = model.body_rootid[model.geom_bodyid] == model.body_rootid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, reply.path)]
    rollers = [geom for geom in np.flatnonzero(robot) if '_roller_' in model.body(int(model.geom_bodyid[geom])).name]
    assert len(rollers) == 24
    assert set(model.geom_group[robot & colliding]) == {COLLISION_GROUP}
    assert np.count_nonzero(robot & (model.geom_group != COLLISION_GROUP)) == 1
    hit = np.zeros(1, dtype=np.int32)
    seen = np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8)
    start = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, reply.path)] + np.array([2.0, 0.0, 0.0])
    assert mujoco.mj_ray(model, data, start, np.array([-1.0, 0.0, 0.0]), seen, 1, -1, hit) == pytest.approx(1.7, abs=1e-3)
