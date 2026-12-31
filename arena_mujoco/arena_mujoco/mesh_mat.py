"""Pure MuJoCo body/geom/material builder helpers."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from arena_simulation_setup.utils.material import Look
from PIL import Image

from arena_assets import hulls
from arena_assets.utils.mesh_io import collada_meter, load_in_meters
from arena_mujoco.lights import glow_material
from arena_mujoco.scene import AssetCache, MeshAsset

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import trimesh
    import trimesh.visual
    from arena_mujoco_msgs.msg import Material as MaterialMsg


_NATIVE_MESH_EXTS = ('.obj', '.stl', '.msh')
_MAX_MESH_FACES = 200_000
_STL_HEADER_BYTES = 84
_STL_FACE_BYTES = 50
COLLISION_GROUP = 3
GLOW_VISUAL_PREFIX = 'glow_'
_MAX_TEXTURE_PX = 1024
_PLAIN_RGBA = (0.6, 0.6, 0.6, 1.0)
_MIN_BOX_M = 1e-3

_STALE_S = 30 * 86400.0
_IMAGES = ('.png', '.jpg', '.jpeg', '.tga', '.bmp', '.tif', '.tiff')

_MDL_TEXTURE = re.compile(r'texture_2d\("([^"]+)"')
_MDL_DIFFUSE_COLOR = re.compile(r'diffuse\w*\s*[:=]\s*color\(([^)]*)\)')
_DIFFUSE_SUFFIXES = ('diff', 'diffuse', 'albedo', 'basecolor')

_logger = logging.getLogger(__name__)

_mat_counter = itertools.count(1)
_tex_counter = itertools.count(1)


@dataclass(frozen=True)
class MeshPart:
    """One single-material piece of a mesh file, in a format MuJoCo loads."""

    file: str
    rgba: tuple[float, float, float, float] | None
    texture: str | None


_parts_cache: dict[str, tuple[MeshPart, ...]] = {}


def mesh_parts(path: str) -> tuple[MeshPart, ...]:
    """Split a mesh file into per-material MuJoCo meshes, converting through an on-disk cache."""
    cached = _parts_cache.get(path)
    if cached is not None:
        return cached
    if _loads_natively(path):
        albedo = obj_albedo(path)
        parts: tuple[MeshPart, ...] = (
            MeshPart(
                file=path,
                rgba=albedo if isinstance(albedo, tuple) else None,
                texture=str(albedo) if isinstance(albedo, Path) else None,
            ),
        )
    else:
        parts = _converted_parts(Path(path))
    _parts_cache[path] = parts
    return parts


def _loads_natively(path: str) -> bool:
    """True for a mesh MuJoCo reads itself, its STL decoder stops at _MAX_MESH_FACES faces."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.stl':
        return os.path.getsize(path) <= _STL_HEADER_BYTES + _STL_FACE_BYTES * _MAX_MESH_FACES
    return ext in _NATIVE_MESH_EXTS


@dataclass
class PartGroup:
    """Triangles of one material, uv per vertex when image is set."""

    vertices: np.ndarray
    faces: np.ndarray
    rgba: tuple[float, float, float, float] | None
    image: Image.Image | None = None
    uv: np.ndarray | None = None


def cache_home() -> Path:
    """Where converted meshes, textures and rigs are kept."""
    return hulls.cache_dir('mujoco')


def _entry(sources: Sequence[Path], variant: str) -> Path:
    images = sorted(path for folder in {source.parent for source in sources} for path in folder.iterdir() if path.suffix.lower() in _IMAGES)
    digest = hashlib.md5(f'{hulls.content_digest([*sources, *images])}|{variant}'.encode(), usedforsecurity=False).hexdigest()[:16]
    return cache_home() / digest


def is_cached(sources: Sequence[Path], variant: str, manifest: str) -> bool:
    """True when `cache_entry` finds what it needs."""
    return (_entry(sources, variant) / manifest).is_file()


def cache_entry(sources: Sequence[Path], variant: str, manifest: str, write: Callable[[Path, str], None]) -> Path:
    """Cache directory for the content of sources and the images beside them, filled once by write(stage, stem) and renamed into place."""
    out_dir = _entry(sources, variant)
    if not (out_dir / manifest).is_file():
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f'{out_dir.name}_', dir=out_dir.parent))
        stage.chmod(0o755)
        write(stage, f'{sources[0].stem}_{out_dir.name[:8]}')
        try:
            stage.rename(out_dir)
        except OSError:
            shutil.rmtree(stage, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            os.utime(out_dir)
    return out_dir


def clean() -> None:
    """Delete converted meshes, textures and rigs nobody read for 30 days."""
    for path in cache_home().iterdir():
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < time.time() - _STALE_S:
                shutil.rmtree(path) if path.is_dir() else path.unlink()


def _parts_variant(sources: Sequence[Path], texture_px: int) -> str:
    """Cache variant of converted parts: the face limit, the texture size, the color encoding, and the collada unit of a source not in meters."""
    units = [str(meter) for source in sources if (meter := collada_meter(source)) != 1.0]
    return '|'.join([str(_MAX_MESH_FACES), str(texture_px), 'srgb', *units])


def cached_parts(sources: Sequence[Path], build: Callable[[], list[PartGroup]], texture_px: int = _MAX_TEXTURE_PX) -> tuple[MeshPart, ...]:
    """Parts of build() written once per content of sources under the mesh cache, read back from disk afterwards."""
    out_dir = cache_entry(sources, _parts_variant(sources, texture_px), 'parts.json', lambda stage, stem: _write_parts(stage, stem, build(), texture_px))
    return tuple(
        MeshPart(
            file=str(out_dir / entry['file']),
            rgba=None if entry['rgba'] is None else tuple(entry['rgba']),
            texture=None if entry['texture'] is None else str(out_dir / entry['texture']),
        )
        for entry in json.loads((out_dir / 'parts.json').read_text())
    )


def _write_parts(out_dir: Path, stem: str, groups: list[PartGroup], texture_px: int) -> None:
    """Write one <stem>_<n>.obj per group into out_dir, plus textures and the parts.json manifest."""
    entries = []
    for index, group in enumerate(groups):
        faces = group.faces + 1
        texture = None
        with open(out_dir / f'{stem}_{index}.obj', 'w') as fh:
            np.savetxt(fh, group.vertices, fmt='v %.6f %.6f %.6f')
            if group.image is not None and group.uv is not None:
                np.savetxt(fh, group.uv, fmt='vt %.6f %.6f')
                np.savetxt(fh, np.repeat(faces, 2, axis=1), fmt='f %d/%d %d/%d %d/%d')
                texture = f'{stem}_{index}.png'
                image = group.image.convert('RGB')
                image.thumbnail((texture_px, texture_px))
                image.save(out_dir / texture)
            else:
                np.savetxt(fh, faces, fmt='f %d %d %d')
        entries.append({'file': f'{stem}_{index}.obj', 'rgba': group.rgba if group.rgba is None else list(group.rgba), 'texture': texture})
    (out_dir / 'parts.json').write_text(json.dumps(entries))


def needs_conversion(path: Path) -> bool:
    """True when `mesh_parts` still has to convert path."""
    return not _loads_natively(str(path)) and not is_cached([path], _parts_variant([path], _MAX_TEXTURE_PX), 'parts.json')


def _converted_parts(source: Path) -> tuple[MeshPart, ...]:
    return cached_parts([source], lambda: _trimesh_groups(source))


def srgb(linear: float) -> float:
    """A linear color channel in [0, 1] as MuJoCo shows it, sRGB encoded."""
    return 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def _albedo(visual: trimesh.visual.ColorVisuals | trimesh.visual.TextureVisuals) -> tuple[tuple[float, float, float, float] | None, Image.Image | None]:
    """Diffuse color (None when the file sets none) and, with texture coordinates present, the diffuse image."""
    import trimesh.visual.material

    if not isinstance(visual, trimesh.visual.TextureVisuals):
        if not visual.defined:
            return None, None
        red, green, blue, alpha = (float(c) / 255.0 for c in visual.main_color)
        return (red, green, blue, alpha), None
    material = visual.material
    if isinstance(material, trimesh.visual.material.PBRMaterial):
        material = material.to_simple()
    red, green, blue, alpha = (float(c) / 255.0 for c in material.diffuse)
    return (srgb(red), srgb(green), srgb(blue), alpha), material.image if visual.uv is not None else None


def _thinned(mesh: trimesh.Trimesh, share: float) -> trimesh.Trimesh:
    """mesh with share of its faces, those that change its surface least taken out first."""
    import fast_simplification
    import trimesh

    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    size = float(np.ptp(welded.vertices, axis=0).max())
    vertices, faces = fast_simplification.simplify(np.asarray(welded.vertices / size, np.float64), np.asarray(welded.faces, np.int32), target_count=max(4, int(share * len(mesh.faces))), agg=1.0)[:2]
    return trimesh.Trimesh(np.asarray(vertices, np.float64) * size, faces, process=False)


def _trimesh_groups(source: Path) -> list[PartGroup]:
    """Geometry of source merged per material, plain sub-meshes thinned out when the file exceeds _MAX_MESH_FACES."""
    import trimesh
    import trimesh.visual

    loaded = load_in_meters(source)
    meshes = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) else [loaded]
    meshes = [mesh for mesh in meshes if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces)]
    share = _MAX_MESH_FACES / max(1, sum(len(mesh.faces) for mesh in meshes))

    merged: dict[object, dict] = {}
    for mesh in meshes:
        assert mesh.visual is not None
        rgba, image = _albedo(mesh.visual)
        uv = None
        if image is not None and isinstance(mesh.visual, trimesh.visual.TextureVisuals):
            uv = np.asarray(mesh.visual.uv)
        elif share < 1.0:
            mesh = _thinned(mesh, share)
        key = ('texture', id(image)) if image is not None else ('rgba', rgba if rgba is None else tuple(round(c, 3) for c in rgba))
        entry = merged.setdefault(key, {'rgba': rgba, 'image': image, 'vertices': [], 'faces': [], 'uv': [], 'count': 0})
        entry['faces'].append(np.asarray(mesh.faces) + entry['count'])
        entry['vertices'].append(np.asarray(mesh.vertices))
        entry['count'] += len(mesh.vertices)
        if uv is not None:
            entry['uv'].append(uv)
    return [
        PartGroup(
            vertices=np.concatenate(entry['vertices']),
            faces=np.concatenate(entry['faces']),
            rgba=entry['rgba'],
            image=entry['image'],
            uv=np.concatenate(entry['uv']) if entry['uv'] else None,
        )
        for entry in merged.values()
    ]


def _compile_alone(pieces: Sequence[np.ndarray]) -> bool:
    """True when MuJoCo accepts pieces as meshes."""
    spec = mujoco.MjSpec()
    for index, points in enumerate(pieces):
        mesh = spec.add_mesh(name=f'piece_{index}')
        mesh.uservert = np.asarray(points, dtype=np.float64).ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name)
    try:
        spec.compile()
    except ValueError:
        return False
    return True


def _accepted(pieces: tuple[np.ndarray, ...], path: str) -> tuple[np.ndarray, ...]:
    """pieces, or their common hull when MuJoCo refuses one, so that it costs neither the spawn nor leaves a gap."""
    if _compile_alone(pieces):
        return pieces
    _logger.warning(f'{path} collides as one hull: MuJoCo refuses a piece of it')
    return (np.concatenate(pieces),)


def refused(path: str) -> bool:
    """True when the pieces in the file at path collide as one hull because MuJoCo refuses one of them."""
    found = hulls.read(Path(path))
    return found is not None and not _compile_alone(found.pieces)


@functools.lru_cache(maxsize=1024)
def _pieces_of(path: str, digest: str) -> tuple[np.ndarray, ...]:
    found = hulls.read(Path(path), digest or None)
    if found is None:
        raise ValueError(f'{path} holds no collision pieces of version {hulls.VERSION}')
    return _accepted(found.pieces, path)


def collision_pieces(path: str) -> tuple[np.ndarray, ...]:
    """Corner points of the convex pieces in a pieces file, or kept for a mesh file, whose single hull stands in until it is cut."""
    source = Path(path)
    if path.endswith(hulls.SUFFIX) or source.parent == hulls.cache_dir():
        return _pieces_of(path, '')
    for shape in hulls.Shape:
        if (kept := hulls.find(source, shape)) is not None:
            return _pieces_of(str(kept), hulls.key(source, shape))
    _logger.warning(f'{path} collides as its hull: nothing cut it before the spawn')
    return _accepted(hulls.shaped(source, hulls.Shape.HULL).pieces, path)


def part_material(spec: mujoco.MjSpec, cache: AssetCache, part: MeshPart) -> str | None:
    """Material for a mesh part: its texture, else its flat color, None when the file declares neither."""
    if part.texture is not None:
        return ensure_texture_material(spec, cache, part.texture, tile=None)
    if part.rgba is not None:
        return ensure_rgba_material(spec, cache, part.rgba)
    return None


def _rgba_for(key: str) -> list[float]:
    """Map a material id to a stable muted rgba so distinct materials read apart."""
    h = 0
    for c in key:
        h = (h * 131 + ord(c)) & 0xFFFFFF
    return [
        0.45 + ((h >> 16) & 0xFF) / 255.0 * 0.4,
        0.45 + ((h >> 8) & 0xFF) / 255.0 * 0.4,
        0.45 + (h & 0xFF) / 255.0 * 0.4,
        1.0,
    ]


def _texture_file(image_path: str) -> str:
    """image_path itself, or a cached PNG copy of it within the texture size limit, the one format MuJoCo reads."""
    with Image.open(image_path) as img:
        if img.format == 'PNG' and max(img.size) <= _MAX_TEXTURE_PX:
            return image_path
        out = cache_home() / f'texture_{hulls.content_digest([Path(image_path)])[:16]}.png'
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            small = img.convert('RGB')
            small.thumbnail((_MAX_TEXTURE_PX, _MAX_TEXTURE_PX))
            stage = out.with_suffix(f'.{os.getpid()}.png')
            small.save(stage)
            stage.replace(out)
        return str(out)


def ensure_texture_material(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    image_path: str,
    *,
    tile: tuple[float, float] | None,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> str:
    """Register a 2d file texture and a bound material, repeated every `tile` meters and multiplied by `color`, returning the material name."""
    cache_key = ('tex_mat', image_path, tile, color)
    known = cache.get(cache_key)
    if known is not None:
        return known

    file = _texture_file(image_path)
    tex = spec.add_texture(name=f'tex_{next(_tex_counter)}', type=mujoco.mjtTexture.mjTEXTURE_2D)
    tex.file = file
    cache.add(None, tex)

    mat = spec.add_material(name=f'mat_{next(_mat_counter)}')
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    mat.rgba = [*color, 1.0]
    if tile is not None:
        mat.texuniform = True
        mat.texrepeat = (2.0 / tile[0], 2.0 / tile[1])
    return cache.add(cache_key, mat)


def ensure_rgba_material(spec: mujoco.MjSpec, cache: AssetCache, rgba: tuple[float, float, float, float]) -> str:
    """Register a flat-color material for rgba, returning its name. Deduplicates by ('rgba', rgba)."""
    cache_key = ('rgba', tuple(rgba))
    known = cache.get(cache_key)
    if known is not None:
        return known
    mat = spec.add_material(name=f'mat_{next(_mat_counter)}')
    mat.rgba = list(rgba)
    return cache.add(cache_key, mat)


def _guessed_look(mdl_path: Path) -> Look | None:
    """The picture or color the names in an .mdl suggest, for a material whose annotation states no look."""
    source = mdl_path.read_text()
    for relative in _MDL_TEXTURE.findall(source):
        stem = Path(relative).stem.lower()
        if stem.endswith(_DIFFUSE_SUFFIXES) and 'multi' not in stem:
            return Look(texture=mdl_path.parent / relative)
    color = _MDL_DIFFUSE_COLOR.search(source)
    if color is None:
        return None
    red, green, blue = (float(channel.strip().rstrip('f')) for channel in color.group(1).split(','))
    return Look(color=(red, green, blue))


def ensure_material(spec: mujoco.MjSpec, cache: AssetCache, mat_msg: MaterialMsg) -> str:
    """Realize a Material msg and return its name, a name-derived flat color when its file yields no albedo, plain gray when it names none."""
    hash_key = mat_msg.name or mat_msg.path
    if not hash_key:
        return ensure_rgba_material(spec, cache, _PLAIN_RGBA)
    flat_cache_key = ('flat', hash_key)
    known = cache.get(flat_cache_key)
    if known is not None:
        return known

    try:
        look = (Look.of(Path(mat_msg.path)) or _guessed_look(Path(mat_msg.path))) if mat_msg.path else None
        if look is not None and look.texture is not None:
            return ensure_texture_material(spec, cache, str(look.texture), tile=look.texture_size, color=look.color or (1.0, 1.0, 1.0))
        if look is not None and look.color is not None:
            return ensure_rgba_material(spec, cache, (*look.color, 1.0))
        _logger.warning(f'material {mat_msg.name!r} ({mat_msg.path or "no file"}) declares no diffuse texture or color, drawn in a name-derived color')
    except (OSError, ValueError) as exc:
        _logger.warning(f'material {mat_msg.name!r} ({mat_msg.path}) drawn in a name-derived color: {exc}')

    mat = spec.add_material(name=f'mat_{next(_mat_counter)}')
    mat.rgba = _rgba_for(hash_key)
    return cache.add(flat_cache_key, mat)


def obj_albedo(obj_path: str) -> Path | tuple[float, float, float, float] | None:
    """Parse the .mtl sidecar for an OBJ file and return its diffuse albedo."""
    try:
        obj = Path(obj_path)
        if not obj.is_file():
            return None
        mtl_name: str | None = None
        with obj.open() as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith('mtllib '):
                    mtl_name = stripped[len('mtllib ') :].strip()
                    break
        if not mtl_name:
            return None
        mtl_path = obj.parent / mtl_name
        if not mtl_path.is_file():
            return None

        map_kd_path: Path | None = None
        kd_rgba: tuple[float, float, float, float] | None = None
        with mtl_path.open() as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.lower().startswith('map_kd') and map_kd_path is None:
                    tokens = stripped.split()
                    if len(tokens) >= 2:
                        candidate = mtl_path.parent / tokens[-1]
                        if candidate.is_file():
                            map_kd_path = candidate
                elif stripped.lower().startswith('kd ') and kd_rgba is None:
                    parts = stripped.split()
                    if len(parts) == 4:
                        kd_rgba = (float(parts[1]), float(parts[2]), float(parts[3]), 1.0)
        if map_kd_path is not None:
            return map_kd_path
        return kd_rgba
    except Exception:
        return None


def add_box_body(
    spec: mujoco.MjSpec,
    name: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    size: tuple[float, float, float],
    material_name: str | None = None,
    geom_quat: tuple[float, float, float, float] | None = None,
) -> mujoco.MjsBody:
    """Add a static body with a single box geom to spec."""
    body = spec.worldbody.add_body()
    body.name = name
    body.pos = list(pos)
    body.quat = list(quat)

    geom = body.add_geom()
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [max(side, _MIN_BOX_M) / 2.0 for side in size]
    if geom_quat is not None:
        geom.quat = list(geom_quat)
    if material_name is not None:
        geom.material = material_name

    return body


def piece_bounds(pieces: Sequence[np.ndarray], scale: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Corners of the box around the convex pieces at scale, ValueError when there are none."""
    if not pieces:
        raise ValueError('no collision geometry')
    scaled = np.concatenate(pieces) * np.asarray(scale)
    return scaled.min(axis=0), scaled.max(axis=0)


def set_box_inertial(body: mujoco.MjsBody, low: np.ndarray, high: np.ndarray, mass: float) -> None:
    """Give body mass kg spread as a solid box between the corners low and high, whatever its geoms weigh."""
    side = np.maximum(high - low, _MIN_BOX_M)
    body.explicitinertial = True
    body.mass = mass
    body.ipos = ((low + high) / 2.0).tolist()
    body.inertia = (mass / 12.0 * (side[[1, 2, 0]] ** 2 + side[[2, 0, 1]] ** 2)).tolist()


def add_plane_body(
    spec: mujoco.MjSpec,
    name: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    half_size: tuple[float, float, float],
    material_name: str | None = None,
    group: int = 0,
) -> mujoco.MjsBody:
    """Add a static body with a single visual-only plane geom to spec."""
    body = spec.worldbody.add_body()
    body.name = name
    body.pos = list(pos)
    body.quat = list(quat)

    geom = body.add_geom()
    geom.type = mujoco.mjtGeom.mjGEOM_PLANE
    geom.size = [half_size[0], half_size[1], half_size[2]]
    geom.contype = 0
    geom.conaffinity = 0
    geom.group = group
    if material_name is not None:
        geom.material = material_name

    return body


def _mesh_asset(cache: AssetCache, file: str, scale: tuple[float, float, float]) -> str:
    """Name of the mesh asset for file at scale."""
    mesh_cache_key = ('mesh', file, tuple(scale))
    mesh_name = cache.get(mesh_cache_key)
    if mesh_name is None:
        mesh_name = cache.add_mesh(mesh_cache_key, MeshAsset(scale, file=file))
    return mesh_name


def _piece_asset(cache: AssetCache, points: np.ndarray, scale: tuple[float, float, float]) -> str:
    """Name of the mesh asset for the convex piece around points at scale."""
    flat = np.asarray(points, dtype=np.float64).ravel()
    piece_key = ('piece', flat.tobytes(), tuple(scale))
    mesh_name = cache.get(piece_key)
    if mesh_name is None:
        mesh_name = cache.add_mesh(piece_key, MeshAsset(scale, vertices=flat))
    return mesh_name


def add_part_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    parts: Sequence[MeshPart],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    group: int = 0,
) -> list[mujoco.MjsGeom]:
    """Add one visual, non-colliding mesh geom per part to body."""
    geoms = []
    for part in parts:
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = _mesh_asset(cache, part.file, scale)
        geom.pos = list(pos)
        geom.group = group
        material = part_material(spec, cache, part)
        if material is not None:
            geom.material = material
        geom.contype = 0
        geom.conaffinity = 0
        geoms.append(geom)
    return geoms


def add_glow_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    prefix: str,
    parts: Sequence[MeshPart],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Add one visual mesh geom per part to body, each in a material of its own named prefix/<index> for its light to set the emission of."""
    for index, part in enumerate(parts):
        material = spec.add_material(name=f'{prefix}/{index}')
        material.rgba = list(part.rgba if part.rgba is not None else (1.0, 1.0, 1.0, 1.0))
        if part.texture is not None:
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = spec.material(ensure_texture_material(spec, cache, part.texture, tile=None)).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = _mesh_asset(cache, part.file, scale)
        geom.material = cache.add(None, material)
        geom.contype = 0
        geom.conaffinity = 0


def add_hull_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    pieces: Sequence[np.ndarray],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[mujoco.MjsGeom]:
    """Add one colliding geom per convex piece to body, in the group cameras and rays skip."""
    geoms = []
    for points in pieces:
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = _piece_asset(cache, points, scale)
        geom.group = COLLISION_GROUP
        geoms.append(geom)
    return geoms


def scale_body(cache: AssetCache, body: mujoco.MjsBody, scale: tuple[float, float, float]) -> None:
    """Resize a compiled prim body: a box takes scale as its side lengths, a mesh geom its file at that scale."""
    for geom in body.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            geom.size = [max(side, _MIN_BOX_M) / 2.0 for side in scale]
        elif geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = cache.meshes[geom.meshname]
            geom.meshname = _mesh_asset(cache, mesh.file, scale) if mesh.vertices is None else _piece_asset(cache, mesh.vertices, scale)


def add_mesh_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    mesh_path: str,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    colliders: Sequence[str] = (),
) -> None:
    """Give body the visual, ray-visible geoms of mesh_path plus the convex pieces of colliders, by default its own."""
    add_part_geoms(spec, cache, body, mesh_parts(mesh_path), scale)
    for collider in colliders or [mesh_path]:
        add_hull_geoms(spec, cache, body, collision_pieces(collider), scale)


def add_mesh_body(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    name: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    mesh_path: str,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    visuals: Sequence[tuple[str, str]] = (),
    colliders: Sequence[str] = (),
) -> mujoco.MjsBody:
    """Add a static body that looks like mesh_path and its further (visual name, mesh file) visuals and collides as the pieces of colliders, by default theirs, a glow_<material> visual in materials its light glows."""
    body = spec.worldbody.add_body()
    body.name = name
    body.pos = list(pos)
    body.quat = list(quat)
    add_mesh_geoms(spec, cache, body, mesh_path, scale, colliders)
    add_visual_geoms(spec, cache, body, name, visuals, scale, solid=not colliders)
    return body


def add_visual_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    owner: str,
    visuals: Sequence[tuple[str, str]],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    solid: bool = True,
) -> None:
    """Give body the geoms and, when solid, the colliders of further (visual name, mesh file) visuals, a glow_<material> visual glowing in owner's light."""
    for visual, path in visuals:
        if visual.startswith(GLOW_VISUAL_PREFIX):
            add_glow_geoms(spec, cache, body, glow_material(owner, visual.removeprefix(GLOW_VISUAL_PREFIX)), mesh_parts(path), scale)
        else:
            add_part_geoms(spec, cache, body, mesh_parts(path), scale)
        if solid:
            add_hull_geoms(spec, cache, body, collision_pieces(path), scale)


__all__ = [
    'COLLISION_GROUP',
    'GLOW_VISUAL_PREFIX',
    'MeshPart',
    'PartGroup',
    'add_box_body',
    'add_glow_geoms',
    'add_hull_geoms',
    'add_mesh_body',
    'add_mesh_geoms',
    'add_part_geoms',
    'add_visual_geoms',
    'add_plane_body',
    'cache_entry',
    'cache_home',
    'cached_parts',
    'collision_pieces',
    'ensure_material',
    'ensure_rgba_material',
    'ensure_texture_material',
    'is_cached',
    'mesh_parts',
    'needs_conversion',
    'obj_albedo',
    'part_material',
    'piece_bounds',
    'scale_body',
    'srgb',
]
