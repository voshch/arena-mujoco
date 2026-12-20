import math

import mujoco
import pytest
import rclpy
from arena_mujoco_msgs.srv import SetMapOffset
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Vector3

from arena_mujoco import hooks, odom
from arena_mujoco.services.SetMapOffset import _set_map_offset_cb
from arena_mujoco.services.SpawnUrdf import RobotEntry

_JACKAL = 'env_0_Robots_jackal_base_link'


def _entry(env_id: int) -> odom._RobotOdom:
    return odom._RobotOdom(
        env_id=env_id,
        prim_name=_JACKAL,
        tf_prefix=f'env_{env_id}/jackal/',
        base_frame='base_link',
        odom_frame_id=f'env_{env_id}/jackal/odom',
        localization=True,
        odom_pub=None,
    )


@pytest.fixture
def robots():
    entries = (_entry(0), _entry(1))
    odom._entries.extend(entries)
    yield entries
    for entry in entries:
        odom._entries.remove(entry)


def _translation(entry: odom._RobotOdom) -> tuple[float, float, float]:
    translation = odom._map_transform(entry, Time(sec=2)).transform.translation
    return translation.x, translation.y, translation.z


def test_map_transform_is_the_identity_until_an_offset_is_set(robots):
    transform = odom._map_transform(robots[0], Time(sec=2))
    assert (transform.header.frame_id, transform.child_frame_id, transform.header.stamp.sec) == ('map', 'env_0/jackal/odom', 2)
    assert _translation(robots[0]) == (0.0, 0.0, 0.0)
    assert transform.transform.rotation.w == 1.0


def test_set_map_offset_translates_the_map_transform_of_that_robot_only(robots):
    jackal, twin = robots
    request = SetMapOffset.Request(env_id=0, name=_JACKAL, translation=Vector3(x=7.8, y=-1.5, z=-3.0))
    assert _set_map_offset_cb(request, SetMapOffset.Response()).ok
    assert _translation(jackal) == pytest.approx((7.8, -1.5, -3.0))
    assert _translation(twin) == (0.0, 0.0, 0.0)
    assert odom._map_transform(jackal, Time()).transform.rotation.w == 1.0


def test_set_map_offset_of_an_unknown_robot_answers_false(robots):
    assert not _set_map_offset_cb(SetMapOffset.Request(env_id=0, name='ghost', translation=Vector3(x=1.0)), SetMapOffset.Response()).ok
    assert not _set_map_offset_cb(SetMapOffset.Request(env_id=2, name=_JACKAL, translation=Vector3(x=1.0)), SetMapOffset.Response()).ok
    assert all(_translation(entry) == (0.0, 0.0, 0.0) for entry in robots)


def test_a_robot_frame_takes_its_robots_map_offset_and_other_frames_stay_zero(robots):
    assert odom.set_map_offset(1, _JACKAL, (7.8, 0.0, -3.0))
    assert odom.frame_map_offset(1, 'env_1/jackal/lidar') == (7.8, 0.0, -3.0)
    assert odom.frame_map_offset(1, '/env_1/jackal/lidar') == (7.8, 0.0, -3.0)
    assert odom.frame_map_offset(0, 'env_0/jackal/lidar') == (0.0, 0.0, 0.0)
    assert odom.frame_map_offset(0, 'env_1/jackal/lidar') == (0.0, 0.0, 0.0)
    assert odom.frame_map_offset(1, 'env_1/map') == (0.0, 0.0, 0.0)


def _spawn(env_id: int, name: str) -> RobotEntry:
    entry = RobotEntry(
        robot_model='jackal',
        tf_prefix=f'env_{env_id}/{name}/',
        base_frame='base_link',
        prim_name=f'env_{env_id}_Robots_{name}_base_link',
        localization=False,
        joint_names=(),
        joint_states_topic='',
        cmd_vel_topic='',
        odom_topic='',
        command_interfaces={},
        urdf_sensors={},
        sensors=(),
        tf_topic=f'/arena/env_{env_id}/tf',
    )
    odom._post_spawn(env_id, name, entry, [])
    return entry


def test_the_tf_publisher_of_an_env_goes_with_its_last_robot():
    context = rclpy.Context()
    rclpy.init(context=context)
    node = rclpy.create_node('odom_tf_publishers', context=context)
    hooks.set_node(node)
    try:
        first, second, other = _spawn(1, 'jackal'), _spawn(1, 'twin'), _spawn(2, 'jackal')
        assert (node.count_publishers('/arena/env_1/tf'), node.count_publishers('/arena/env_2/tf')) == (1, 1)
        odom._despawn(2, other)
        assert (node.count_publishers('/arena/env_1/tf'), node.count_publishers('/arena/env_2/tf')) == (1, 0)
        odom._despawn(1, first)
        assert node.count_publishers('/arena/env_1/tf') == 1
        odom._despawn(1, second)
        assert node.count_publishers('/arena/env_1/tf') == 0
        assert odom._tf_pubs == {}
    finally:
        node.destroy_node()
        rclpy.shutdown(context=context)


def test_the_twist_of_a_turned_body_is_in_its_own_frame():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='base', quat=[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    body.add_freejoint()
    body.add_geom(size=[0.1, 0.1, 0.1])
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qvel[:] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.5]
    mujoco.mj_forward(model, data)
    linear, angular = odom._freejoint_twist(model, data, model.body('base').id)
    assert linear == pytest.approx((1.0, 0.0, 0.0))
    assert angular == pytest.approx((0.0, 0.0, 0.5))
