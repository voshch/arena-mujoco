"""Pure MuJoCo body/geom/material builder helpers."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from arena_simulation_setup.utils.material import MdlUtil
from PIL import Image

from arena_mujoco.lights import glow_material

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    import trimesh
    import trimesh.visual
    from arena_mujoco_msgs.msg import Material as MaterialMsg
    from scipy.spatial import ConvexHull

    from arena_mujoco.scene import AssetCache

TILE_M = 1.0

_NATIVE_MESH_EXTS = ('.obj', '.stl', '.msh')
_MAX_MESH_FACES = 200_000
_STL_HEADER_BYTES = 84
_STL_FACE_BYTES = 50
_HULL_POINTS = 20_000
_HULL_VERSION = 3
_HULL_CONCAVITY = 0.02
_HULL_TOLERANCE = 0.002
_WELD = 0.05
_OPEN_CONCAVITY = 0.05
_OPEN_SEARCH = {'mcts_iterations': 60, 'mcts_nodes': 10, 'mcts_max_depth': 2}
_TOP_COVER = 0.9
_TINY = 10.0
_MAX_HULLS = 128
_MIN_SHARE = 8
_MERGE_NEIGHBORS = 12
_FACE_CHUNK = 4096
_MAX_HULL_VERTICES = 32
_HULL_WORKERS = min(8, os.cpu_count() or 1)
_HULL_WORKER_KB = 3_000_000
COLLISION_GROUP = 3
GLOW_VISUAL_PREFIX = 'glow_'
_MAX_TEXTURE_PX = 1024
_MIN_BOX_M = 1e-3

_CACHE_DIR = Path(tempfile.gettempdir()) / 'arena_mjmesh'

_MDL_TEXTURE = re.compile(r'texture_2d\("([^"]+)"')
_MDL_DIFFUSE_COLOR = re.compile(r'diffuse\w*\s*[:=]\s*color\(([^)]*)\)')
_DIFFUSE_SUFFIXES = ('diff', 'diffuse', 'albedo', 'basecolor')

_logger = logging.getLogger(__name__)

_mat_counter = itertools.count(1)
_tex_counter = itertools.count(1)
_mesh_counter = itertools.count(1)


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


def cache_entry(sources: Sequence[Path], variant: str, manifest: str, write: Callable[[Path, str], None]) -> Path:
    """Cache directory for the content of sources, filled once by write(stage, stem) and renamed into place."""
    stats = [(source, source.stat()) for source in sources]
    key = '|'.join(f'{source}:{stat.st_mtime_ns}:{stat.st_size}' for source, stat in stats)
    digest = hashlib.md5(f'{key}|{variant}'.encode(), usedforsecurity=False).hexdigest()[:16]
    out_dir = _CACHE_DIR / digest
    if not (out_dir / manifest).is_file():
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f'{digest}_', dir=_CACHE_DIR))
        write(stage, f'{sources[0].stem}_{digest[:8]}')
        try:
            stage.rename(out_dir)
        except OSError:
            shutil.rmtree(stage, ignore_errors=True)
    return out_dir


def cached_parts(sources: Sequence[Path], build: Callable[[], list[PartGroup]], texture_px: int = _MAX_TEXTURE_PX) -> tuple[MeshPart, ...]:
    """Parts of build() written once per content of sources under the mesh cache, read back from disk afterwards."""
    out_dir = cache_entry(sources, str(texture_px), 'parts.json', lambda stage, stem: _write_parts(stage, stem, build(), texture_px))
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


def _converted_parts(source: Path) -> tuple[MeshPart, ...]:
    return cached_parts([source], lambda: _trimesh_groups(source))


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
    return (red, green, blue, alpha), material.image if visual.uv is not None else None


def _trimesh_groups(source: Path) -> list[PartGroup]:
    """Geometry of source merged per material, each sub-mesh a convex hull when the file exceeds the face budget."""
    import trimesh
    import trimesh.visual

    loaded = trimesh.load(str(source))
    meshes = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) else [loaded]
    meshes = [mesh for mesh in meshes if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces)]
    oversized = sum(len(mesh.faces) for mesh in meshes) > _MAX_MESH_FACES

    merged: dict[object, dict] = {}
    for mesh in meshes:
        assert mesh.visual is not None
        rgba, image = _albedo(mesh.visual)
        uv = None
        if oversized:
            step = max(1, len(mesh.vertices) // _HULL_POINTS)
            mesh = trimesh.convex.convex_hull(mesh.vertices[::step])
            image = None
        elif image is not None and isinstance(mesh.visual, trimesh.visual.TextureVisuals):
            uv = np.asarray(mesh.visual.uv)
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


_hulls_cache: dict[str, tuple[str, ...]] = {}


@functools.cache
def _coacd() -> ModuleType:
    """The coacd module, its log level set once before any decomposition runs."""
    import coacd

    coacd.set_log_level('error')
    return coacd


def _welded(mesh: trimesh.Trimesh, gap: float) -> trimesh.Trimesh:
    """The bare triangles of mesh with vertices up to gap apart made one."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    pairs = KDTree(mesh.vertices).query_pairs(gap, output_type='ndarray')
    count = len(mesh.vertices)
    _, cluster = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(count, count)), directed=False)
    _, first = np.unique(cluster, return_index=True)
    welded = trimesh.Trimesh(mesh.vertices[first], cluster[mesh.faces], process=False)
    welded.update_faces(welded.nondegenerate_faces())
    welded.update_faces(welded.unique_faces())
    return welded


def _holes(part: trimesh.Trimesh, tolerance: float) -> list[tuple[list[int], np.ndarray]]:
    """Flat boundary loops of part as vertex indices, each with the normal of the face it lacks."""
    import trimesh

    edges = part.edges[trimesh.grouping.group_rows(part.edges_sorted, require_count=1)]
    following: dict[int, list[int]] = {}
    for start, end in edges.tolist():
        following.setdefault(end, []).append(start)
    holes = []
    while following:
        loop = [next(iter(following))]
        while loop[-1] in following:
            onward = following[loop[-1]]
            loop.append(onward.pop())
            if not onward:
                del following[loop[-2]]
            if loop[-1] == loop[0]:
                break
        if loop[-1] != loop[0] or len(loop) < 4:
            continue
        rim = part.vertices[loop[:-1]]
        center = rim.mean(axis=0)
        normal = np.cross(rim - center, np.roll(rim, -1, axis=0) - center).sum(axis=0)
        length = np.linalg.norm(normal)
        if length > 0.0 and np.abs((rim - center) @ normal).max() <= tolerance * length:
            holes.append((loop[:-1], normal / length))
    return holes


def _closed(part: trimesh.Trimesh, tolerance: float) -> trimesh.Trimesh:
    """part with its flat holes filled, except the open top of a container: one with depth below it and a bottom."""
    import shapely
    import trimesh

    if part.is_watertight:
        return part
    holes = _holes(part, tolerance)
    bottomless = any(normal[2] < -0.5 for _, normal in holes)
    faces = [np.asarray(part.faces)]
    for loop, normal in holes:
        rim = part.vertices[loop]
        if normal[2] > 0.5 and not bottomless and rim[:, 2].min() - part.bounds[0][2] > _TINY * tolerance:
            continue
        center = rim.mean(axis=0)
        across = np.linalg.svd(normal[None])[2][1]
        flat = np.column_stack([(rim - center) @ across, (rim - center) @ np.cross(normal, across)])
        outline = shapely.Polygon(flat)
        if not outline.is_valid:
            continue
        for triangle in shapely.orient_polygons(shapely.get_parts(shapely.constrained_delaunay_triangles(outline))):
            corners = shapely.get_coordinates(triangle)[:3]
            faces.append(np.array([[loop[int(np.linalg.norm(flat - corner, axis=1).argmin())] for corner in corners]]))
    return trimesh.Trimesh(np.asarray(part.vertices), np.concatenate(faces), process=False)


def _facing(part: trimesh.Trimesh) -> np.ndarray:
    """Sum of the face normals of part, weighted by area."""
    return (part.face_normals * part.area_faces[:, None]).sum(axis=0)


def _solid(points: np.ndarray, normal: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """points as one piece, flat ones given a thickness of tolerance against normal, none when they are a mere line."""
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=len(points) < 3)
    _, width, thickness = np.ptp(points @ axes.T, axis=0)
    if width <= _WELD * tolerance:
        return []
    if thickness >= tolerance / 2:
        return [points]
    return [np.concatenate([points, points - tolerance * axes[2] * (1.0 if axes[2] @ normal >= 0.0 else -1.0)])]


def _convex(part: trimesh.Trimesh, hull: ConvexHull, tolerance: float) -> bool:
    """True when every face of part lies on its hull, faces may be missing anywhere but on top."""
    faces = np.flatnonzero(part.area_faces > tolerance**2)
    offsets = (part.face_normals * part.triangles_center).sum(axis=1)
    outline = hull.points[hull.vertices].T
    for chunk in np.array_split(faces, len(faces) // _FACE_CHUNK + 1):
        if ((part.face_normals[chunk] @ outline).max(axis=1) - offsets[chunk]).max(initial=0.0) > tolerance:
            return False
    if part.is_watertight or part.extents[:2].min() < _TINY * tolerance:
        return True
    corners = hull.points[hull.simplices]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2.0
    top = (np.maximum(hull.equations[:, 2], 0.0) * areas).sum()
    return (np.maximum(part.face_normals[:, 2], 0.0) * part.area_faces).sum() > _TOP_COVER * top


def _decomposed(part: trimesh.Trimesh, tolerance: float, limit: int) -> list[np.ndarray]:
    """Corner points of at most limit convex pieces that follow the surface of one concave part."""
    if limit < 2:
        return [np.asarray(part.vertices)]
    coacd = _coacd()
    concavity, search = (_HULL_CONCAVITY, {}) if part.is_watertight else (_OPEN_CONCAVITY, _OPEN_SEARCH)
    pieces = coacd.run_coacd(
        coacd.Mesh(np.asarray(part.vertices, dtype=np.float64), np.asarray(part.faces, dtype=np.int32)),
        threshold=float(np.clip(4.0 * tolerance / part.extents.max(), concavity, 1.0)),
        max_convex_hull=limit,
        **search,
    )
    return [np.asarray(vertices) for vertices, _ in pieces]


def _pieces(parts: Sequence[trimesh.Trimesh], tolerance: float) -> list[np.ndarray]:
    """Corner points of the convex pieces of parts: a convex or tiny part as it is, the concave ones, the widest first, up to half of what is left of _MAX_HULLS each."""
    from scipy.spatial import ConvexHull

    pieces, concave = [], []
    for part in (_closed(part, tolerance) for part in parts):
        if part.is_watertight and part.volume < 0.0:
            part.invert()
        solid = _solid(np.asarray(part.vertices), _facing(part), tolerance)
        if not solid or len(solid[0]) > len(part.vertices) or part.extents.max() < _TINY * tolerance or _convex(part, ConvexHull(solid[0]), tolerance):
            pieces += solid
        else:
            concave.append(part)
    room = max(_MAX_HULLS - len(pieces), _MAX_HULLS // 2)
    concave.sort(key=lambda part: -part.extents[0] * part.extents[1])
    for part in concave:
        cut = _decomposed(part, tolerance, min(room, max(room // 2, _MIN_SHARE)))
        pieces += [solid for points in cut for solid in _solid(points, _facing(part), tolerance)]
        room = max(room - len(cut), 0)
    return pieces


def _merged_pieces(pieces: list[np.ndarray], limit: int) -> list[np.ndarray]:
    """pieces joined pair by pair, the pair whose common hull adds the least volume first, until limit are left."""
    from scipy.spatial import ConvexHull

    hulls = {index: ConvexHull(points) for index, points in enumerate(pieces)}
    boxes = {index: (points.min(axis=0), points.max(axis=0)) for index, points in enumerate(pieces)}
    costs: dict[tuple[int, int], float] = {}

    def weigh(index: int, others: Sequence[int]) -> None:
        low, high = boxes[index]
        gaps = [np.linalg.norm(np.maximum(0.0, np.maximum(low - boxes[other][1], boxes[other][0] - high))) for other in others]
        for nearest in np.argsort(gaps, kind='stable')[:_MERGE_NEIGHBORS]:
            other = others[nearest]
            joint = ConvexHull(np.concatenate([hulls[index].points, hulls[other].points]))
            costs[min(index, other), max(index, other)] = joint.volume - hulls[index].volume - hulls[other].volume

    for index in hulls:
        weigh(index, [other for other in hulls if other != index])
    for index in range(len(pieces), 2 * len(pieces) - limit):
        first, second = min(costs, key=lambda pair: (costs[pair], pair))
        points = np.concatenate([hulls.pop(first).points, hulls.pop(second).points])
        del boxes[first], boxes[second]
        for pair in [pair for pair in costs if first in pair or second in pair]:
            del costs[pair]
        points = points[ConvexHull(points).vertices]
        boxes[index] = (points.min(axis=0), points.max(axis=0))
        others = list(hulls)
        hulls[index] = ConvexHull(points)
        weigh(index, others)
    return [hull.points for hull in hulls.values()]


def _write_hulls(out_dir: Path, stem: str, source: Path) -> None:
    """Write the convex pieces of source as <stem>_hull<n>.obj into out_dir, plus the hulls.json manifest."""
    import trimesh

    loaded = trimesh.load(str(source))
    meshes = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) else [loaded]
    meshes = [mesh for mesh in meshes if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces)]
    if not meshes:
        raise ValueError(f'{source} holds no triangle mesh')
    corners = np.concatenate([mesh.bounds for mesh in meshes])
    tolerance = _HULL_TOLERANCE * float(np.ptp(corners, axis=0).max())
    pieces = _pieces([part for mesh in meshes for part in _welded(mesh, _WELD * tolerance).split(only_watertight=False, repair=False)], tolerance)
    if len(pieces) > _MAX_HULLS:
        pieces = _merged_pieces(pieces, _MAX_HULLS)
    files = []
    for index, points in enumerate(pieces):
        hull = trimesh.convex.convex_hull(points)
        files.append(f'{stem}_hull{index}.obj')
        with open(out_dir / files[-1], 'w') as fh:
            np.savetxt(fh, hull.vertices, fmt='v %.6f %.6f %.6f')
            np.savetxt(fh, np.asarray(hull.faces) + 1, fmt='f %d %d %d')
    (out_dir / 'hulls.json').write_text(json.dumps(files))


def collision_hulls(path: str) -> tuple[str, ...]:
    """Convex pieces of a mesh file as OBJ files, decomposed once per file content into the mesh cache."""
    cached = _hulls_cache.get(path)
    if cached is None:
        source = Path(path)
        out_dir = cache_entry([source], f'hulls:{_HULL_VERSION}:{_HULL_CONCAVITY}:{_HULL_TOLERANCE}:{_OPEN_CONCAVITY}:{_MAX_HULLS}', 'hulls.json', lambda stage, stem: _write_hulls(stage, stem, source))
        cached = _hulls_cache[path] = tuple(str(out_dir / file) for file in json.loads((out_dir / 'hulls.json').read_text()))
    return cached


def _hull_workers() -> int:
    """Files cut at the same time: one per _HULL_WORKER_KB of available memory, at least one and _HULL_WORKERS at most."""
    meminfo = dict(line.split(':') for line in Path('/proc/meminfo').read_text().splitlines())
    return max(1, min(_HULL_WORKERS, int(meminfo['MemAvailable'].split()[0]) // _HULL_WORKER_KB))


def prepare_hulls(paths: Sequence[str]) -> None:
    """Decompose the mesh files not in the cache yet, several at a time, a file that fails gets no hulls, and hand the memory freed after each back to the system."""

    def decompose(path: str) -> None:
        try:
            collision_hulls(path)
        except Exception as exc:  # noqa: BLE001 - an undecomposable mesh still gets its visual
            _logger.warning(f'{path} collides with nothing, its convex decomposition failed: {exc!r}')
            _hulls_cache[path] = ()
        ctypes.CDLL(None).malloc_trim(0)

    missing = [path for path in dict.fromkeys(paths) if path not in _hulls_cache]
    if missing:
        _coacd()
        with ThreadPoolExecutor(max_workers=_hull_workers(), thread_name_prefix='mj_hull') as pool:
            list(pool.map(decompose, missing))


def part_material(spec: mujoco.MjSpec, cache: AssetCache, part: MeshPart) -> str | None:
    """Material for a mesh part: its texture, else its flat color, None when the file declares neither."""
    if part.texture is not None:
        return ensure_texture_material(spec, cache, part.texture, tiled=False)
    if part.rgba is not None:
        return ensure_rgba_material(spec, cache, part.rgba)
    return None


def _rgba_for(key: str) -> list[float]:
    """Map a material id to a stable muted rgba so distinct materials read apart."""
    key = (key or '').strip()
    if not key:
        return [0.6, 0.6, 0.6, 1.0]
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
    """image_path itself, or a cached copy scaled down to the texture size limit."""
    with Image.open(image_path) as img:
        if max(img.size) <= _MAX_TEXTURE_PX:
            return image_path
        stat = os.stat(image_path)
        digest = hashlib.md5(f'{image_path}:{stat.st_mtime_ns}:{stat.st_size}'.encode(), usedforsecurity=False).hexdigest()[:16]
        out = _CACHE_DIR / f'texture_{digest}.png'
        if not out.is_file():
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
    tiled: bool,
) -> str:
    """Register a 2d file texture and a bound material, returning the material name."""
    cache_key = ('tex_mat', image_path, tiled)
    known = cache.get(cache_key)
    if known is not None:
        return known

    tex = spec.add_texture(name=f'tex_{next(_tex_counter)}', type=mujoco.mjtTexture.mjTEXTURE_2D)
    tex.file = _texture_file(image_path)
    cache.add(None, tex)

    mat = spec.add_material(name=f'mat_{next(_mat_counter)}')
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    if tiled:
        mat.texuniform = True
        mat.texrepeat = (2.0 / TILE_M, 2.0 / TILE_M)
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


def _mdl_albedo(mdl_path: Path) -> Path | tuple[float, float, float, float] | None:
    """Diffuse image of an .mdl material, else the diffuse color it declares, None when it names neither."""
    texture = MdlUtil(mdl_path).texture('diffuse_texture')
    if texture is not None:
        return texture
    source = mdl_path.read_text()
    for relative in _MDL_TEXTURE.findall(source):
        stem = Path(relative).stem.lower()
        if stem.endswith(_DIFFUSE_SUFFIXES) and 'multi' not in stem:
            return mdl_path.parent / relative
    color = _MDL_DIFFUSE_COLOR.search(source)
    if color is None:
        return None
    red, green, blue = (float(channel.strip().rstrip('f')) for channel in color.group(1).split(','))
    return (red, green, blue, 1.0)


def ensure_material(spec: mujoco.MjSpec, cache: AssetCache, mat_msg: MaterialMsg) -> str:
    """Realize a Material msg and return its name, a name-derived flat color when its file yields no albedo."""
    hash_key = mat_msg.name or mat_msg.path
    flat_cache_key = ('flat', hash_key)
    known = cache.get(flat_cache_key)
    if known is not None:
        return known

    try:
        albedo = _mdl_albedo(Path(mat_msg.path)) if mat_msg.path else None
        if isinstance(albedo, Path):
            return ensure_texture_material(spec, cache, str(albedo), tiled=True)
        if albedo is not None:
            return ensure_rgba_material(spec, cache, albedo)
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


def hull_bounds(hulls: Sequence[str], scale: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Corners of the box around the convex pieces in hulls at scale, ValueError when there are none."""
    points = [[float(value) for value in line.split()[1:4]] for file in hulls for line in Path(file).read_text().splitlines() if line.startswith('v ')]
    if not points:
        raise ValueError('no collision geometry')
    scaled = np.asarray(points) * np.asarray(scale)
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


def _mesh_asset(spec: mujoco.MjSpec, cache: AssetCache, kind: str, file: str, scale: tuple[float, float, float]) -> str:
    """Name of the mesh asset for file at scale, kind 'hull' capping its convex hull for collision."""
    mesh_cache_key = (kind, file, tuple(scale))
    mesh_name = cache.get(mesh_cache_key)
    if mesh_name is None:
        mesh = spec.add_mesh()
        mesh.name = f'mesh_{next(_mesh_counter)}'
        mesh.file = file
        mesh.scale = list(scale)
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        if kind == 'hull':
            mesh.maxhullvert = _MAX_HULL_VERTICES
        mesh_name = cache.add(mesh_cache_key, mesh)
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
        geom.meshname = _mesh_asset(spec, cache, 'mesh', part.file, scale)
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
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = spec.material(ensure_texture_material(spec, cache, part.texture, tiled=False)).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = _mesh_asset(spec, cache, 'mesh', part.file, scale)
        geom.material = cache.add(None, material)
        geom.contype = 0
        geom.conaffinity = 0


def add_hull_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    hulls: Sequence[str],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[mujoco.MjsGeom]:
    """Add one colliding convex mesh geom per hull file to body, in the group cameras and rays skip."""
    geoms = []
    for file in hulls:
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = _mesh_asset(spec, cache, 'hull', file, scale)
        geom.group = COLLISION_GROUP
        geoms.append(geom)
    return geoms


def scale_body(spec: mujoco.MjSpec, cache: AssetCache, body: mujoco.MjsBody, scale: tuple[float, float, float]) -> None:
    """Resize a compiled prim body: a box takes scale as its side lengths, a mesh geom its file at that scale."""
    for geom in body.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            geom.size = [max(side, _MIN_BOX_M) / 2.0 for side in scale]
        elif geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            kind = 'hull' if geom.group == COLLISION_GROUP else 'mesh'
            geom.meshname = _mesh_asset(spec, cache, kind, spec.mesh(geom.meshname).file, scale)


def add_mesh_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    mesh_path: str,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Give body the visual, ray-visible geoms of mesh_path plus its convex pieces as colliders."""
    add_part_geoms(spec, cache, body, mesh_parts(mesh_path), scale)
    prepare_hulls([mesh_path])
    add_hull_geoms(spec, cache, body, collision_hulls(mesh_path), scale)


def add_mesh_body(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    name: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    mesh_path: str,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    visuals: Sequence[tuple[str, str]] = (),
) -> mujoco.MjsBody:
    """Add a static body that looks like mesh_path and its further (visual name, mesh file) visuals and collides as their convex decomposition, a glow_<material> visual in materials its light glows."""
    body = spec.worldbody.add_body()
    body.name = name
    body.pos = list(pos)
    body.quat = list(quat)
    add_mesh_geoms(spec, cache, body, mesh_path, scale)
    add_visual_geoms(spec, cache, body, name, visuals, scale)
    return body


def add_visual_geoms(
    spec: mujoco.MjSpec,
    cache: AssetCache,
    body: mujoco.MjsBody,
    owner: str,
    visuals: Sequence[tuple[str, str]],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Give body the geoms and colliders of further (visual name, mesh file) visuals, a glow_<material> visual glowing in owner's light."""
    for visual, path in visuals:
        if visual.startswith(GLOW_VISUAL_PREFIX):
            add_glow_geoms(spec, cache, body, glow_material(owner, visual.removeprefix(GLOW_VISUAL_PREFIX)), mesh_parts(path), scale)
        else:
            add_part_geoms(spec, cache, body, mesh_parts(path), scale)
        prepare_hulls([path])
        add_hull_geoms(spec, cache, body, collision_hulls(path), scale)


__all__ = [
    'COLLISION_GROUP',
    'GLOW_VISUAL_PREFIX',
    'TILE_M',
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
    'cached_parts',
    'collision_hulls',
    'ensure_material',
    'ensure_rgba_material',
    'ensure_texture_material',
    'mesh_parts',
    'obj_albedo',
    'part_material',
    'prepare_hulls',
    'scale_body',
]
