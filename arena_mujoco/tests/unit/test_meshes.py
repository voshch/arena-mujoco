import itertools
import logging
from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from arena_assets import hulls
from arena_mujoco_msgs.msg import Material, Prim, Scale
from arena_mujoco_msgs.srv import EditPrims
from geometry_msgs.msg import Point, Pose, Vector3
from PIL import Image

from arena_mujoco.mesh_mat import COLLISION_GROUP, add_box_body, add_hull_geoms, add_mesh_body, collision_pieces, ensure_material, mesh_parts, scale_body, srgb
from arena_mujoco.scene import RejectedBodies, SceneStore
from arena_mujoco.sensors.laser import cast_rays
from arena_mujoco.services.SpawnUrdf import _attach_robot

_RED = (1.0, 0.0, 0.0, 1.0)
_GREEN = (0.0, 1.0, 0.0, 1.0)


def _colored_box(extents: tuple[float, float, float], center: tuple[float, float, float], rgba: tuple) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center)
    box.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[int(c * 255) for c in rgba]))
    return box


def _two_material_glb(tmp_path: Path) -> str:
    scene = trimesh.Scene(
        [
            _colored_box((1.0, 1.0, 0.1), (0.0, 0.0, 0.5), _RED),
            _colored_box((0.1, 0.1, 0.5), (0.4, 0.4, 0.2), _GREEN),
            _colored_box((0.1, 0.1, 0.5), (-0.4, -0.4, 0.2), _GREEN),
        ]
    )
    path = tmp_path / 'table.glb'
    scene.export(str(path))
    return str(path)


def _textured_glb(tmp_path: Path) -> str:
    plate = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    image = Image.new('RGB', (2048, 1024), (10, 200, 30))
    plate.visual = trimesh.visual.TextureVisuals(
        uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=image),
    )
    path = tmp_path / 'plate.glb'
    plate.export(str(path))
    return str(path)


def _collada_triangle(path: Path, meter: str) -> str:
    path.write_text(
        f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="unit" meter="{meter}"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries><geometry id="g"><mesh>
    <source id="p"><float_array id="pa" count="9">0 0 0 90 0 0 0 25 25</float_array>
      <technique_common><accessor source="#pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="s"><node id="n"><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>
'''
    )
    return str(path)


@pytest.mark.parametrize(('meter', 'extents'), [('0.001', [0.09, 0.025, 0.025]), ('1', [90.0, 25.0, 25.0])])
def test_a_collada_mesh_is_converted_at_the_size_its_unit_declares(tmp_path: Path, meter: str, extents: list[float]):
    parts = mesh_parts(_collada_triangle(tmp_path / f'camera_{meter}.dae', meter))
    points = np.array([[float(x) for x in line.split()[1:4]] for part in parts for line in Path(part.file).read_text().splitlines() if line.startswith('v ')])
    assert np.ptp(points, axis=0) == pytest.approx(extents)


def test_converted_mesh_has_one_part_per_material(tmp_path: Path):
    parts = mesh_parts(_two_material_glb(tmp_path))
    assert sorted(part.rgba for part in parts) == [pytest.approx(_GREEN, abs=0.01), pytest.approx(_RED, abs=0.01)]
    assert all(part.texture is None and part.file.endswith('.obj') for part in parts)
    faces = {tuple(round(c) for c in part.rgba): Path(part.file).read_text().count('\nf ') for part in parts}
    assert faces == {(1, 0, 0, 1): 12, (0, 1, 0, 1): 24}


def test_srgb_encodes_a_linear_channel():
    assert [srgb(linear) for linear in (0.0, 0.002, 0.214, 1.0)] == pytest.approx([0.0, 0.0258, 0.5, 1.0], abs=1e-3)


@pytest.mark.parametrize('suffix', ['.glb', '.dae'])
def test_a_plain_color_is_drawn_srgb_encoded(tmp_path: Path, suffix: str):
    path = tmp_path / f'box{suffix}'
    _colored_box((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (0.2, 0.4, 0.6, 1.0)).export(str(path))
    (part,) = mesh_parts(str(path))
    assert part.rgba == pytest.approx((srgb(0.2), srgb(0.4), srgb(0.6), 1.0), abs=0.01)


def test_textured_part_keeps_uv_and_a_size_limited_texture(tmp_path: Path):
    (part,) = mesh_parts(_textured_glb(tmp_path))
    assert Path(part.file).read_text().count('vt ') == 4
    with Image.open(part.texture) as image:
        assert image.size == (1024, 512)
        assert image.getpixel((5, 5)) == (10, 200, 30)


def _floor(spec: mujoco.MjSpec) -> mujoco.MjsBody:
    body = spec.worldbody.add_body(name='floor')
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
    return body


def _ball(name: str, pos: tuple[float, float, float]):
    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name=name, pos=list(pos))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0.0, 0.0])
        body.add_freejoint().name = f'{name}_free'
        return body

    return build


_BOARD_TOPS = (0.04, 0.44, 0.84)


def _shelf_boards(back: bool) -> list[trimesh.Trimesh]:
    """Two side panels, three boards and an optional back sheet, each a closed box."""
    boxes = [trimesh.creation.box(bounds=[[x, 0.0, 0.0], [x + 0.02, 0.3, 1.2]]) for x in (0.0, 0.78)]
    boxes += [trimesh.creation.box(bounds=[[0.02, 0.0, top - 0.02], [0.78, 0.3, top]]) for top in _BOARD_TOPS]
    return [*boxes, trimesh.creation.box(bounds=[[0.02, 0.28, 0.0], [0.78, 0.3, 1.2]])] if back else boxes


def _joined_shelf() -> trimesh.Trimesh:
    """The shelf without a back as one closed part: the faces two boxes of a common grid share are left out."""
    xs, zs = (0.0, 0.02, 0.78, 0.8), (0.0, 0.02, 0.04, 0.42, 0.44, 0.82, 0.84, 1.2)
    solid = {(i, k) for i in range(3) for k in range(7) if i != 1 or k in (1, 3, 5)}
    quads = []
    for i, k in solid:
        (x0, x1), (z0, z1) = xs[i : i + 2], zs[k : k + 2]
        quads += [[(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)], [(x0, 0.3, z0), (x0, 0.3, z1), (x1, 0.3, z1), (x1, 0.3, z0)]]
        quads += [[(x0, 0, z0), (x0, 0, z1), (x0, 0.3, z1), (x0, 0.3, z0)]] if (i - 1, k) not in solid else []
        quads += [[(x1, 0, z0), (x1, 0.3, z0), (x1, 0.3, z1), (x1, 0, z1)]] if (i + 1, k) not in solid else []
        quads += [[(x0, 0, z0), (x0, 0.3, z0), (x1, 0.3, z0), (x1, 0, z0)]] if (i, k - 1) not in solid else []
        quads += [[(x0, 0, z1), (x1, 0, z1), (x1, 0.3, z1), (x0, 0.3, z1)]] if (i, k + 1) not in solid else []
    faces = [(4 * n, 4 * n + a, 4 * n + a + 1) for n in range(len(quads)) for a in (1, 2)]
    shelf = trimesh.Trimesh([corner for quad in quads for corner in quad], faces)
    assert shelf.is_watertight
    assert shelf.body_count == 1
    return shelf


def _crate(name: str, top: float):
    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name=name, pos=[0.4, 0.15, top + 0.041])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.07, 0.04])
        body.add_freejoint().name = f'{name}_free'
        return body

    return build


@pytest.fixture(autouse=True)
def _data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('ARENA_DATA_DIR', str(tmp_path / 'data'))


def _cut(path: Path | str) -> tuple[np.ndarray, ...]:
    hulls.store(Path(path), hulls.Shape.EXACT)
    return collision_pieces(str(path))


@pytest.mark.parametrize('joined', [False, True])
def test_loose_crates_rest_on_every_board(store: SceneStore, tmp_path: Path, joined: bool):
    path = tmp_path / 'shelf.glb'
    trimesh.Scene([_joined_shelf()] if joined else _shelf_boards(back=False)).export(str(path))
    _cut(path)
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'shelf', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), str(path)))
    for index, top in enumerate(_BOARD_TOPS):
        store.add_body(0, _crate(f'crate_{index}', top))
    store.recompile(0)
    store.step(2000)
    for index, top in enumerate(_BOARD_TOPS):
        assert store.get_body_pose(0, f'crate_{index}')[0] == pytest.approx((0.4, 0.15, top + 0.04), abs=0.005)


def test_part_with_a_missing_side_is_solid_and_one_with_a_missing_top_is_hollow(store: SceneStore, tmp_path: Path):
    box = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    cache = store.asset_cache(0)
    for name, gone, x in (('cupboard', (1.0, 0.0, 0.0), 0.0), ('bin', (0.0, 0.0, 1.0), 2.0)):
        path = tmp_path / f'{name}.glb'
        trimesh.Trimesh(box.vertices, box.faces[box.face_normals @ gone < 0.5]).export(str(path))
        pieces = _cut(path)
        store.add_body(0, lambda spec, name=name, x=x, path=path: add_mesh_body(spec, cache, name, (x, 0.0, 0.25), (1.0, 0.0, 0.0, 0.0), str(path)))
        store.add_body(0, _ball(f'{name}_ball', (x, 0.0, 0.7)))
        if name == 'cupboard':
            assert len(pieces) == 1
    store.add_body(0, _floor)
    store.recompile(0)
    store.step(1000)
    assert store.get_body_pose(0, 'cupboard_ball')[0][2] == pytest.approx(0.55, abs=0.01)
    assert store.get_body_pose(0, 'bin_ball')[0][2] < 0.15


def test_flat_part_gets_a_thickness_and_a_needle_is_left_out(store: SceneStore, tmp_path: Path):
    sheet = trimesh.Trimesh([[0, 0, 0.5], [1, 0, 0.5], [1, 1, 0.5], [0, 1, 0.5]], [[0, 1, 2], [0, 2, 3]], process=False)
    needle = trimesh.Trimesh([[0, 2, 0], [0.5, 2, 0.5], [1, 2.00001, 1]], [[0, 1, 2]], process=False)
    path = tmp_path / 'sheet.glb'
    trimesh.Scene([sheet, needle]).export(str(path))
    (piece,) = _cut(path)
    low, high = piece.min(axis=0), piece.max(axis=0)
    assert (low[2], high[2]) == pytest.approx((0.496, 0.5), abs=1e-4)
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'sheet', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), str(path)))
    store.recompile(0)


def test_mesh_body_shows_its_materials_and_collides_as_convex_pieces(store: SceneStore, tmp_path: Path):
    path = _two_material_glb(tmp_path)
    pieces = _cut(path)
    assert len(pieces) >= 3
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'table', (2.0, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0), path))
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'table_2', (5.0, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0), path))
    store.add_body(0, _ball('on_top', (2.0, 0.0, 0.8)))
    store.add_body(0, _ball('below', (2.0, 0.0, 0.05)))
    store.add_body(0, _floor)
    store.recompile(0)
    model = store.get_model(0)
    meshes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    visuals = meshes[model.geom_group[meshes] == 0]
    colliders = meshes[model.geom_group[meshes] == COLLISION_GROUP]
    assert (len(visuals), len(colliders)) == (4, 2 * len(pieces))
    assert model.nmesh == 2 + len(pieces)
    assert not model.geom_contype[visuals].any()
    assert not model.geom_conaffinity[visuals].any()
    assert model.geom_contype[colliders].all()
    colors = {tuple(model.mat_rgba[model.geom_matid[g]].round(2).tolist()) for g in visuals}
    assert colors == {_RED, _GREEN}

    store.step(500)
    assert store.get_body_pose(0, 'on_top')[0] == pytest.approx((2.0, 0.0, 0.65), abs=0.01)
    assert store.get_body_pose(0, 'below')[0] == pytest.approx((2.0, 0.0, 0.05), abs=0.01)


def test_a_mesh_nobody_cut_collides_as_its_hull(tmp_path: Path):
    path = _two_material_glb(tmp_path)
    (piece,) = collision_pieces(path)
    assert np.ptp(piece, axis=0) == pytest.approx((1.0, 1.0, 0.6), abs=1e-3)


def test_a_body_collides_as_its_collider_and_not_as_its_meshes(store: SceneStore, tmp_path: Path):
    path, collider = _two_material_glb(tmp_path), tmp_path / 'table.collider.obj'
    trimesh.creation.box(bounds=[[-0.5, -0.5, 0.0], [0.5, 0.5, 2.0]]).export(str(collider))
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'table', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), path, visuals=[('more', path)], colliders=[str(collider)]))
    store.add_body(0, _ball('on_top', (0.0, 0.0, 2.3)))
    store.recompile(0)
    model = store.get_model(0)
    assert np.count_nonzero(model.geom_group == COLLISION_GROUP) == 1
    store.step(500)
    assert store.get_body_pose(0, 'on_top')[0][2] == pytest.approx(2.05, abs=0.01)


@pytest.mark.parametrize('scale', [(-1.0, 1.0, 1.0), (4.0, 0.5, 1.0)])
def test_pieces_follow_a_mirrored_and_a_stretched_body(store: SceneStore, tmp_path: Path, scale: tuple[float, float, float]):
    path = tmp_path / 'step.glb'
    trimesh.Scene([trimesh.creation.box(bounds=[[0.0, 0.0, 0.0], [1.0, 1.0, 0.2]]), trimesh.creation.box(bounds=[[0.0, 0.0, 0.2], [0.3, 1.0, 1.0]])]).export(str(path))
    _cut(path)
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'step', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), str(path), scale))
    store.add_body(0, _ball('high', (0.15 * scale[0], 0.5 * scale[1], 1.3)))
    store.add_body(0, _ball('low', (0.65 * scale[0], 0.5 * scale[1], 0.5)))
    store.recompile(0)
    store.step(500)
    assert store.get_body_pose(0, 'high')[0][2] == pytest.approx(1.05, abs=0.01)
    assert store.get_body_pose(0, 'low')[0][2] == pytest.approx(0.25, abs=0.01)


def test_rays_pass_through_colliders(store: SceneStore, tmp_path: Path):
    crate = tmp_path / 'crate.obj'
    trimesh.creation.box(extents=(1.0, 1.0, 1.0)).export(str(crate))
    cache = store.asset_cache(0)

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        body = spec.worldbody.add_body(name='crate', pos=[2.0, 0.0, 0.5])
        add_hull_geoms(spec, cache, body, collision_pieces(str(crate)))
        spec.worldbody.add_body(name='eye', pos=[0.0, 0.0, 0.5]).add_site(name='lidar')
        return body

    store.add_body(0, build)
    store.add_body(0, _ball('probe', (2.0, 0.0, 1.2)))
    store.recompile(0)
    model, data = store.get_model(0), store.get_data(0)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'lidar')
    assert np.isposinf(cast_rays(model, data, site, np.array([[1.0, 0.0, 0.0]]), np.array([], dtype=int), 0.01, 10.0)[0])
    store.step(500)
    assert store.get_body_pose(0, 'probe')[0][2] == pytest.approx(1.05, abs=0.01)


def test_prim_scale_edit_resizes_boxes_and_meshes(store: SceneStore, tmp_path: Path):
    path = _two_material_glb(tmp_path)
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_box_body(spec, 'crate', (0.0, 0.0, 0.5), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'table', (2.0, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0), path))
    store.recompile(0)
    before = store.get_model(0)

    def resize(scale: tuple[float, float, float]):
        return lambda _, body: scale_body(cache, body, scale)

    assert store.edit_body(0, 'crate', resize((2.0, 1.0, 0.5)))
    assert store.edit_body(0, 'table', resize((2.0, 2.0, 2.0)))
    assert not store.edit_body(0, 'missing', resize((2.0, 2.0, 2.0)))
    store.compile_dirty()
    after = store.get_model(0)
    crate = after.body_geomadr[mujoco.mj_name2id(after, mujoco.mjtObj.mjOBJ_BODY, 'crate')]
    assert after.geom_size[crate] == pytest.approx((1.0, 0.5, 0.25))
    assert after.nmesh == before.nmesh
    assert np.ptp(after.mesh_vert, axis=0) == pytest.approx(2.0 * np.ptp(before.mesh_vert, axis=0), rel=1e-3)


def test_native_mesh_without_material_file_declares_no_color(tmp_path: Path):
    path = tmp_path / 'tetra.obj'
    path.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n')
    (part,) = mesh_parts(str(path))
    assert part.file == str(path)
    assert part.rgba is None
    assert part.texture is None


def test_degenerate_box_gets_a_positive_thickness(store: SceneStore):
    store.add_body(0, lambda spec: add_box_body(spec, 'poster', (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.5)))
    store.recompile(0)
    model = store.get_model(0)
    geom = model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'poster')]
    assert model.geom_size[geom] == pytest.approx((0.5, 0.0005, 0.25))


@pytest.mark.parametrize('radius', [1.0, 1000.0])
def test_stl_beyond_the_native_face_limit_is_thinned_out_to_it(tmp_path: Path, radius: float):
    sphere = trimesh.creation.icosphere(subdivisions=7, radius=radius)
    assert len(sphere.faces) > 200_000
    path = tmp_path / 'dense.stl'
    sphere.export(str(path))
    (part,) = mesh_parts(str(path))
    assert part.file.endswith('.obj')
    assert part.rgba is None
    assert 190_000 < Path(part.file).read_text().count('\nf ') <= 200_000
    thinned = trimesh.load_mesh(part.file)
    assert np.linalg.norm(thinned.vertices, axis=1) == pytest.approx(radius, rel=1e-3)


def test_a_ray_reaches_the_bottom_of_a_dent_in_a_dense_mesh(tmp_path: Path):
    bowl = trimesh.creation.icosphere(subdivisions=7)
    bowl.vertices[bowl.vertices[:, 2] > 0.0, 2] *= -0.5
    path = tmp_path / 'bowl.stl'
    bowl.export(str(path))
    (part,) = mesh_parts(str(path))
    spec = mujoco.MjSpec()
    spec.add_mesh(name='bowl', file=part.file)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='bowl', contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hit = np.zeros(1, dtype=np.int32)
    distance = mujoco.mj_ray(model, data, np.array([0.01, 0.02, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, hit)
    assert distance == pytest.approx(2.5, abs=0.01)


def test_a_mesh_with_a_piece_mujoco_refuses_collides_as_its_hull(store: SceneStore, tmp_path: Path):
    mesh = tmp_path / 'pair.stl'
    trimesh.creation.box((1.0, 1.0, 1.0)).export(str(mesh))
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
    flat = corners * (1.0, 1.0, 1e-9)
    kept = hulls.shipped(mesh)
    hulls.write(kept, hulls.key(mesh), hulls.Hulls((corners, flat), 'cut'))
    (hull,) = collision_pieces(str(kept))
    assert np.ptp(hull, axis=0) == pytest.approx((1.0, 1.0, 1.0))


def test_robot_with_an_unreadable_mesh_is_rolled_back_whole(store: SceneStore, tmp_path: Path):
    robot = mujoco.MjSpec()
    mesh = robot.add_mesh()
    mesh.name = 'chassis'
    mesh.file = str(tmp_path / 'missing.stl')
    robot.add_material(name='paint')
    base = robot.worldbody.add_body(name='base')
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='chassis', material='paint')

    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: _attach_robot(spec, cache, robot, 'r_', 'base', (0.0, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0), True))
    with pytest.raises(RejectedBodies):
        store.recompile(0)

    model = store.get_model(0)
    assert (model.nbody, model.nmesh, model.nmat, model.njnt) == (1, 0, 0, 0)
    store.add_body(0, lambda spec: add_box_body(spec, 'crate', (1.0, 0.0, 0.5), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    store.recompile(0)
    assert store.find(0, 'crate')


def _material(store: SceneStore, tmp_path: Path, mdl: str) -> tuple[mujoco.MjModel, int]:
    path = tmp_path / 'Sample.mdl'
    path.write_text(mdl)
    cache = store.asset_cache(0)
    message = Material(name='Sample', path=str(path))

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        return add_box_body(spec, 'wall', (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), (2.0, 0.1, 2.0), ensure_material(spec, cache, message))

    store.add_body(0, build)
    store.recompile(0)
    model = store.get_model(0)
    return model, int(model.geom_matid[model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'wall')]])


def test_material_uses_the_diffuse_texture_slot(store: SceneStore, tmp_path: Path):
    Image.new('RGB', (8, 8), (200, 30, 30)).save(tmp_path / 'base.png')
    model, material = _material(store, tmp_path, 'diffuse_color_constant: color(0.2f, 0.2f, 0.2f),\n    diffuse_texture: texture_2d("./base.png", ::tex::gamma_srgb),\n')
    texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert texture >= 0
    assert tuple(model.tex_data[model.tex_adr[texture] : model.tex_adr[texture] + 3]) == (200, 30, 30)


def test_a_small_jpeg_shows_on_a_material(store: SceneStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ARENA_DATA_DIR', str(tmp_path / 'data'))
    Image.new('RGB', (8, 8), (200, 30, 30)).save(tmp_path / 'base.jpg')
    model, material = _material(store, tmp_path, 'diffuse_texture: texture_2d("./base.jpg", ::tex::gamma_srgb),\n')
    texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert model.tex_data[model.tex_adr[texture] : model.tex_adr[texture] + 3].tolist() == pytest.approx((200, 30, 30), abs=3)


def test_material_without_a_slot_finds_its_diffuse_image_by_name(store: SceneStore, tmp_path: Path):
    Image.new('RGB', (8, 8), (90, 60, 30)).save(tmp_path / 'cork_diff.png')
    Image.new('RGB', (8, 8), (0, 255, 0)).save(tmp_path / 'cork_multi_r_ao_b_diff.png')
    model, material = _material(store, tmp_path, 'x = texture_2d("./cork_multi_r_ao_b_diff.png");\ny = texture_2d("./cork_diff.png");\n')
    texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert tuple(model.tex_data[model.tex_adr[texture] : model.tex_adr[texture] + 3]) == (90, 60, 30)


def test_material_without_images_takes_its_declared_diffuse_color(store: SceneStore, tmp_path: Path):
    model, material = _material(store, tmp_path, 'export material Sample(\n    color diffuse_tint = color(0.838f, 0.802f, 0.775f) [[\n')
    assert model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB] == -1
    assert model.mat_rgba[material] == pytest.approx((0.838, 0.802, 0.775, 1.0))


def test_a_material_whose_picture_is_missing_is_named_and_still_compiles(store: SceneStore, tmp_path: Path):
    messages: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger('arena_mujoco.mesh_mat')
    logger.addHandler(handler)
    try:
        model, material = _material(store, tmp_path, 'x = texture_2d("./jersey_diff.jpg");\n')
    finally:
        logger.removeHandler(handler)
    assert model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB] == -1
    assert model.ntex == 0
    assert ["'Sample'" in message and 'jersey_diff.jpg' in message for message in messages] == [True]


def test_the_annotation_of_a_material_comes_before_its_mdl(store: SceneStore, tmp_path: Path):
    Image.new('RGB', (8, 8), (90, 60, 30)).save(tmp_path / 'stated.png')
    Image.new('RGB', (8, 8), (0, 255, 0)).save(tmp_path / 'cork_diff.png')
    (tmp_path / 'annotation.yaml').write_text('texture: stated.png\ncolor: "#808080"\ntexture_size: [0.5, 0.25]\n')
    model, material = _material(store, tmp_path, 'diffuse_texture: texture_2d("./cork_diff.png");\n')
    texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert tuple(model.tex_data[model.tex_adr[texture] : model.tex_adr[texture] + 3]) == (90, 60, 30)
    assert model.mat_rgba[material] == pytest.approx((128 / 255, 128 / 255, 128 / 255, 1.0))
    assert model.mat_texrepeat[material] == pytest.approx((4.0, 8.0))


def test_a_stated_color_replaces_the_guessed_one(store: SceneStore, tmp_path: Path):
    (tmp_path / 'annotation.yaml').write_text('color: "#B0ADAA"\n')
    model, material = _material(store, tmp_path, 'color diffuse_tint = color(0.838f, 0.802f, 0.775f)\n')
    assert model.mat_rgba[material] == pytest.approx((176 / 255, 173 / 255, 170 / 255, 1.0))


def test_a_surface_that_names_no_material_is_plain_gray(store: SceneStore):
    cache = store.asset_cache(0)
    store.add_body(0, lambda spec: add_box_body(spec, 'wall', (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), (2.0, 0.1, 2.0), ensure_material(spec, cache, Material())))
    store.recompile(0)
    model = store.get_model(0)
    wall = model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'wall')]
    assert model.mat_rgba[model.geom_matid[wall]] == pytest.approx((0.6, 0.6, 0.6, 1.0))


def test_box_prim_wears_its_material_and_a_bare_one_stays_plain(store: SceneStore, tmp_path: Path):
    from arena_mujoco import context
    from arena_mujoco.services.SpawnPrims import _add_prim

    Image.new('RGB', (8, 8), (200, 30, 30)).save(tmp_path / 'base.png')
    (tmp_path / 'Door.mdl').write_text('diffuse_texture: texture_2d("./base.png", ::tex::gamma_srgb),\n')
    context.set_scene_store(store)
    assert _add_prim(0, Prim(name='door', scale=Scale(x=1.0, y=0.1, z=2.0), material=Material(name='Door', path=str(tmp_path / 'Door.mdl'))))
    assert _add_prim(0, Prim(name='crate', scale=Scale(x=1.0, y=1.0, z=1.0)))
    store.recompile(0)
    model = store.get_model(0)
    door, crate = (model.geom_matid[model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]] for name in ('door', 'crate'))
    texture = model.mat_texid[door, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert tuple(model.tex_data[model.tex_adr[texture] : model.tex_adr[texture] + 3]) == (200, 30, 30)
    assert crate == -1


def test_a_flat_material_part_of_a_link_visual_still_compiles(tmp_path: Path):
    from arena_mujoco.services.SpawnUrdf import _apply_mesh_parts, _mujoco_compat

    decal = trimesh.Trimesh(vertices=[[-0.2, -0.2, 0.06], [0.2, -0.2, 0.06], [0.2, 0.2, 0.06], [-0.2, 0.2, 0.06]], faces=[[0, 1, 2], [0, 2, 3]])
    decal.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[0, 255, 0, 255]))
    body = tmp_path / 'body.glb'
    trimesh.Scene([_colored_box((1.0, 1.0, 0.1), (0.0, 0.0, 0.0), _RED), decal]).export(str(body))
    urdf = tmp_path / 'r.urdf'
    urdf.write_text(f'<robot name="r"><link name="base"><inertial><mass value="140"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><mesh filename="file://{body}"/></geometry></visual><collision><geometry><box size="1 1 0.1"/></geometry></collision></link></robot>')
    compat, _, _ = _mujoco_compat(str(urdf))
    robot = mujoco.MjSpec.from_file(compat)
    _apply_mesh_parts(robot)
    model = robot.compile()
    assert model.nmesh == 2


def test_edit_prims_sets_the_velocity_of_non_static_prims_only(store: SceneStore):
    from arena_mujoco import context
    from arena_mujoco.services.EditPrims import _edit_prims_cb
    from arena_mujoco.services.SpawnPrims import _add_prim

    context.set_scene_store(store)
    assert _add_prim(0, Prim(name='tread', pose=Pose(position=Point(z=1.0)), scale=Scale(x=1.0, y=1.0, z=0.1), velocity=Vector3(x=0.5), is_static=False))
    assert _add_prim(0, Prim(name='stopped', pose=Pose(position=Point(x=-5.0, z=1.0)), scale=Scale(x=1.0, y=1.0, z=0.1), is_static=False))
    assert _add_prim(0, Prim(name='crate', pose=Pose(position=Point(x=5.0, z=1.0)), scale=Scale(x=1.0, y=1.0, z=1.0), velocity=Vector3(x=0.5)))
    store.recompile(0)
    model = store.get_model(0)
    tread, stopped, crate = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ('tread', 'stopped', 'crate'))
    assert (model.body_jntnum[tread], model.body_jntnum[stopped], model.body_jntnum[crate]) == (1, 1, 0)

    request = EditPrims.Request(env_id=0, prims=[Prim(name='tread', velocity=Vector3(y=-1.0)), Prim(name='stopped', velocity=Vector3(y=1.0)), Prim(name='crate', velocity=Vector3(x=1.0)), Prim(name='ghost')], velocity=True)
    assert list(_edit_prims_cb(request, EditPrims.Response()).ret) == [True, True, False, False]
    store.step(500)
    mujoco.mj_forward(model, store.get_data(0))
    assert store.get_body_pose(0, 'tread')[0] == pytest.approx((0.0, -1.0, 1.0), abs=1e-3)
    assert store.get_body_pose(0, 'stopped')[0] == pytest.approx((-5.0, 1.0, 1.0), abs=1e-3)
    assert store.get_body_pose(0, 'crate')[0] == pytest.approx((5.0, 0.0, 1.0))


def test_link_visual_with_a_missing_mesh_is_replaced_by_the_collision_shape(tmp_path: Path):
    from arena_mujoco.services.SpawnUrdf import _mujoco_compat

    urdf = tmp_path / 'r.urdf'
    urdf.write_text(
        f'<robot name="r"><link name="base"><inertial><mass value="1"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><mesh filename="file://{tmp_path}/missing.dae"/></geometry></visual><collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision></link></robot>'
    )
    compat, _, _ = _mujoco_compat(str(urdf))
    model = mujoco.MjSpec.from_file(compat).compile()
    assert model.nmesh == 0
    assert model.geom_type.tolist() == [mujoco.mjtGeom.mjGEOM_BOX] * 2
    assert sorted(zip(model.geom_group.tolist(), model.geom_contype.tolist(), strict=True)) == [(0, 1), (1, 0)]
    assert model.body_mass[1] == pytest.approx(1.0)


def test_deleting_bodies_compiles_once_and_frees_their_assets(store: SceneStore, tmp_path: Path):
    path = _two_material_glb(tmp_path)
    cache = store.asset_cache(0)
    for index in range(3):
        store.add_body(0, lambda spec, index=index: add_mesh_body(spec, cache, f'env_0/Obstacles/t{index}', (float(index), 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), path))
    store.add_body(0, lambda spec: add_box_body(spec, 'env_0/Walls/w', (0.0, 3.0, 1.0), (1.0, 0.0, 0.0, 0.0), (4.0, 0.1, 2.0)))
    store.recompile(0)
    before = store.get_model(0)
    assert (before.nmesh, before.nmat) == (2 + len(collision_pieces(path)), 2)

    for index in range(3):
        assert store.remove(0, f'env_0/Obstacles/t{index}')
    assert store.get_model(0) is before
    store.compile_dirty()
    after = store.get_model(0)
    assert after is not before
    assert (after.nbody, after.nmesh, after.nmat) == (2, 0, 0)
    store.compile_dirty()
    assert store.get_model(0) is after

    store.add_body(0, lambda spec: add_mesh_body(spec, cache, 'env_0/Obstacles/again', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), path))
    store.recompile(0)
    assert store.get_model(0).nmesh == before.nmesh


def test_a_dynamic_prim_falls_onto_a_static_one_and_its_pose_goes_out_while_it_moves_and_every_second_at_rest(store: SceneStore):
    import rclpy
    import rclpy.executors
    from tf2_msgs.msg import TFMessage

    from arena_mujoco import context, hooks, object_poses
    from arena_mujoco.services.SpawnPrims import _add_prim

    ros = rclpy.Context()
    rclpy.init(context=ros)
    node = rclpy.create_node('dynamic_prims', context=ros)
    executor = rclpy.executors.SingleThreadedExecutor(context=ros)
    executor.add_node(node)
    hooks.set_node(node)
    received: list[TFMessage] = []
    subscription = node.create_subscription(TFMessage, object_poses.TOPIC, received.append, 10)

    def pump() -> list[tuple[str, float]]:
        received.clear()
        object_poses._pump()
        for _ in range(20):
            executor.spin_once(timeout_sec=0.05)
        return [(t.child_frame_id, round(t.transform.translation.z, 2)) for message in received for t in message.transforms]

    try:
        context.set_scene_store(store)
        assert _add_prim(0, Prim(name='env_0/Obstacles/table', pose=Pose(position=Point(z=0.25)), scale=Scale(x=1.0, y=1.0, z=0.5)))
        assert _add_prim(0, Prim(name='env_0/Obstacles/cube', pose=Pose(position=Point(z=1.0)), scale=Scale(x=0.1, y=0.1, z=0.1), dynamic=True, mass=0.5))
        assert not _add_prim(0, Prim(name='env_0/Obstacles/weightless', pose=Pose(position=Point(x=3.0, z=1.0)), scale=Scale(x=0.1, y=0.1, z=0.1), dynamic=True))
        store.recompile(0)
        model = store.get_model(0)
        cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'env_0_Obstacles_cube')
        assert (model.body_mass[cube], model.body_gravcomp[cube]) == pytest.approx((0.5, 0.0))
        assert store.dynamic_bodies(0) == {'env_0_Obstacles_cube': 'env_0/Obstacles/cube'}
        mujoco.mj_forward(model, store.get_data(0))
        object_poses._pump()
        for _ in range(100):
            if subscription.get_publisher_count():
                break
            executor.spin_once(timeout_sec=0.05)
        for _ in range(20):
            executor.spin_once(timeout_sec=0.05)
        assert pump() == []
        store.step(50)
        assert [name for name, _ in pump()] == ['env_0/Obstacles/cube']
        store.step(1000)
        assert store.get_body_pose(0, 'env_0/Obstacles/cube')[0] == pytest.approx((0.0, 0.0, 0.55), abs=5e-3)
        pump()
        store.step(100)
        assert pump() == []
        store.step(500)
        assert pump() == [('env_0/Obstacles/cube', 0.55)]
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown(context=ros)
