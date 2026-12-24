"""Console entries of the MuJoCo backend's ROS programs."""

from arena_rclpy_mixins.entry import run


def run_mujoco() -> object:
    return run("arena_mujoco.run_mujoco")
