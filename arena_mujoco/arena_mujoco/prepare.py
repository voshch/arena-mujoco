"""Convert meshes and pedestrian rigs ahead of their spawn in processes of their own, `python -m arena_mujoco.prepare` is one."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from arena_assets.utils.workers import feed, serve, worker_count
from arena_mujoco.humans import actor_rig, needs_rig
from arena_mujoco.mesh_mat import cache_home, clean, mesh_parts, needs_conversion

_logger = logging.getLogger(__name__)

_KINDS: dict[str, tuple[Callable[[str], bool], Callable[[str], object]]] = {
    'mesh': (lambda path: needs_conversion(Path(path)), mesh_parts),
    'rig': (needs_rig, actor_rig),
}


def _wanted(kind: str, path: Path) -> bool:
    try:
        return _KINDS[kind][0](str(path))
    except Exception as exc:  # noqa: BLE001 - the spawn names an unreadable file itself
        _logger.debug(f'{path} not converted ahead: {exc!r}')
        return False


def prepare(meshes: Sequence[Path] = (), actors: Sequence[Path] = (), report: Callable[[str], object] = _logger.info, stopped: Callable[[], bool] = lambda: False) -> None:
    """Convert the mesh files and actor SDFs the cache lacks until stopped holds, what fails is left to its spawn."""
    named = [('mesh', path) for path in dict.fromkeys(meshes)] + [('rig', path) for path in dict.fromkeys(actors)]
    jobs = [(f'{kind}\t{path}', path.name) for kind, path in named if _wanted(kind, path)]
    if not jobs or stopped():
        return
    begin = time.monotonic()
    report(f'converting {len(jobs)} mesh(es) and rig(s) on {worker_count(len(jobs))} process(es), kept in {cache_home()} for the next time')
    if not feed('arena_mujoco.prepare', jobs, report, lambda _, reason: f'left to its spawn: {reason}', stopped):
        return
    clean()
    report(f'converted {len(jobs)} in {time.monotonic() - begin:.0f} s')


def _convert(job: str) -> None:
    kind, path = job.split('\t', 1)
    _KINDS[kind][1](path)


if __name__ == '__main__':
    serve(_convert)
