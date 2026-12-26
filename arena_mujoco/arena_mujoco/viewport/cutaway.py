"""Walls the viewport camera sees through, hidden in the pictures it draws and never for the sensors or the physics."""

from __future__ import annotations

import re

import attrs
import mujoco
import numpy as np
from viewport_cutaway import hidden_walls

from .controller import Pose, q_rotate

_WALL = re.compile(r'(.*Walls_.*wall_\d+)_')
_PARKED_Z = -1000.0


@attrs.frozen
class Extent:
    """Half width and height of the picture, tangents for a perspective lens and meters for an orthographic one."""

    width: float
    height: float
    orthographic: bool = False


@attrs.frozen(eq=False)
class _Walls:
    """Wall geoms of one compiled model, each with its wall, and the box ones. A body with `IN_WALL` user data is a wall of its own."""

    geoms: np.ndarray
    owners: np.ndarray
    boxes: np.ndarray
    halves: np.ndarray
    walls: np.ndarray

    @classmethod
    def of(cls, model: mujoco.MjModel) -> _Walls:
        wall_of = np.full(model.nbody, -1)
        numbers: dict[str, int] = {}
        marked = model.body_user[:, 0] > 0.0 if model.nuser_body else np.zeros(model.nbody, dtype=bool)
        for body in range(model.nbody):
            name = model.body(body).name
            if match := _WALL.match(name):
                wall_of[body] = numbers.setdefault(match[1], len(numbers))
            elif marked[body]:
                wall_of[body] = numbers.setdefault(name, len(numbers))
        owners = wall_of[model.geom_bodyid]
        geoms = np.flatnonzero(owners >= 0)
        boxes = geoms[model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_BOX]
        return cls(geoms, owners[geoms], boxes, model.geom_size[boxes].copy(), owners[boxes])


class Cutaway:
    """The walls hidden from a camera, recomputed when the camera, the depth, the model or a door moved."""

    def __init__(self) -> None:
        self.depth = 0
        self._model: mujoco.MjModel | None = None
        self._walls: _Walls | None = None
        self._view: tuple[Pose, Extent, int] | None = None
        self._centers = np.zeros((0, 3))
        self._hidden = np.zeros(0, dtype=int)

    def hidden(self, model: mujoco.MjModel, data: mujoco.MjData, pose: Pose, extent: Extent) -> np.ndarray:
        """Ids of the geoms of model the camera at pose sees through."""
        if self.depth == 0:
            return np.zeros(0, dtype=int)
        if self._walls is None or self._model is not model:
            self._model, self._walls, self._view = model, _Walls.of(model), None
        walls = self._walls
        view = (pose, extent, self.depth)
        centers = data.geom_xpos[walls.boxes]
        if view != self._view or not np.array_equal(centers, self._centers):
            picked = hidden_walls(
                eye=pose.position,
                forward=q_rotate(pose.orientation, (1.0, 0.0, 0.0)),
                left=q_rotate(pose.orientation, (0.0, 1.0, 0.0)),
                up=q_rotate(pose.orientation, (0.0, 0.0, 1.0)),
                half_width=extent.width,
                half_height=extent.height,
                orthographic=extent.orthographic,
                centers=centers,
                rotations=data.geom_xmat[walls.boxes],
                halves=walls.halves,
                walls=walls.walls,
                depth=self.depth,
            )
            self._hidden = walls.geoms[np.isin(walls.owners, picked)]
            self._view, self._centers = view, centers
        return self._hidden


def park_in_scene(scene: mujoco.MjvScene, geoms: np.ndarray) -> None:
    """Move the drawn copies of geoms out of sight in an updated scene."""
    if not len(geoms):
        return
    parked = set(geoms.tolist())
    for index in range(scene.ngeom):
        geom = scene.geoms[index]
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in parked:
            geom.pos[2] = _PARKED_Z


def park(shown: mujoco.MjData, geoms: np.ndarray) -> None:
    """Move geoms out of sight in the data only the viewer draws."""
    shown.geom_xpos[geoms, 2] = _PARKED_Z
