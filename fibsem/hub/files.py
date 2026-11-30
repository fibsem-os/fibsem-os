"""What an agent on this hub PC has in its own work folder, to look at.

The Agent page's Files tab lists the files of one session's ``work/`` folder
and opens one. Reading only: nothing here writes, moves or deletes. A path
is taken only when it is a plain file inside that folder: one that leaves it
(``..``, an absolute path, a link) is refused, and so is the CLI's own
``.claude`` folder.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from fibsem.ai.agent.manager import WORK, find_folder
from fibsem.gateway.gateway import GatewayRefused

__all__ = ["FILES_MAX", "HIDDEN", "listing", "resolve", "work_folder"]

# Folders that are the CLI's and Python's own, not the agent's work.
HIDDEN = (".claude", ".cache", "__pycache__")
FILES_MAX = 2000
_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")


def work_folder(root: Path, session_id: str) -> Optional[Path]:
    """The work folder of session *session_id* under *root*; None when the
    session has none. An id that is not one is refused."""
    if not _SESSION_ID.fullmatch(session_id or ""):
        raise GatewayRefused(404, "no_session", "No such session on this hub PC.")
    folder = find_folder(session_id, root)
    if folder is None:
        raise GatewayRefused(404, "no_session", "No such session on this hub PC.")
    work = folder / WORK
    return work if work.is_dir() and not work.is_symlink() else None


def listing(work: Optional[Path], limit: int = FILES_MAX) -> Dict[str, Any]:
    """``{files, more}``: the files under *work*, each ``{path, size,
    modified}`` with its path from *work*, in path order; links and the
    hidden folders are left out. ``more`` when there are over *limit*."""
    files: List[Dict[str, Any]] = []
    more = False
    if work is not None:
        for here, folders, names in os.walk(work, followlinks=False):
            folders[:] = sorted(
                name
                for name in folders
                if name not in HIDDEN and not (Path(here) / name).is_symlink()
            )
            for name in sorted(names):
                path = Path(here) / name
                if path.is_symlink() or not path.is_file():
                    continue
                if len(files) >= limit:
                    more = True
                    break
                stat = path.stat()
                files.append(
                    {
                        "path": path.relative_to(work).as_posix(),
                        "size": stat.st_size,
                        "modified": stat.st_mtime,
                    }
                )
            if more:
                break
    files.sort(key=lambda row: row["path"])
    return {"files": files, "more": more}


def resolve(work: Optional[Path], asked: str) -> Path:
    """The file *asked* (a path from *work*) names, or a refusal: it must be
    a plain file inside *work*, reached through no link and no hidden
    folder."""
    missing = GatewayRefused(404, "no_file", "No such file in the agent's folder.")
    outside = GatewayRefused(
        403, "outside_folder", "Only files in the agent's own folder are shown."
    )
    if work is None or not asked:
        raise missing
    wanted = Path(asked)
    if wanted.is_absolute() or ".." in wanted.parts or "\\" in asked:
        raise outside
    if any(part in HIDDEN for part in wanted.parts):
        raise outside
    path = work
    for part in wanted.parts:
        path = path / part
        if path.is_symlink():
            raise outside
    if not path.resolve().is_relative_to(work.resolve()):
        raise outside
    if not path.is_file():
        raise missing
    return path
