"""Copies of the shipped configuration and protocol files in ``~/.fibsem``.

What loads is the copy, so an edit survives an upgrade. A copy left as shipped
follows the shipped file when a release changes it; an edited copy is kept and
the log says a newer default exists. A file of the same name that was not
copied here (one the operator made) is never touched. Which copies were made,
and from what, is kept in ``.shipped-copies`` beside them.
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
import shutil
from typing import Dict, Optional

import yaml

logger = logging.getLogger(__name__)

# Not a .yaml file: the folders it sits in are listed by their .yaml files.
MANIFEST = ".shipped-copies"


def _digest(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _load_manifest(target: str) -> Dict[str, Dict[str, str]]:
    path = os.path.join(target, MANIFEST)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        logger.warning(f"Could not read {path}; copies there are left as they are.")
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def copy_shipped(source: str, target: str, pattern: str = "*.yaml") -> Dict[str, str]:
    """Copy each file in *source* matching *pattern* into *target*, or bring a
    copy left unedited up to the shipped file. Returns the copies by file name.
    A file that cannot be copied is logged and left out."""
    os.makedirs(target, exist_ok=True)
    manifest = _load_manifest(target)
    copies: Dict[str, str] = {}
    changed = False
    for shipped in sorted(glob.glob(os.path.join(source, pattern))):
        name = os.path.basename(shipped)
        copy = os.path.join(target, name)
        try:
            shipped_digest = _digest(shipped)
            entry = manifest.get(name)
            if not os.path.exists(copy):
                shutil.copyfile(shipped, copy)
                manifest[name] = {"copied": shipped_digest, "seen": shipped_digest}
                changed = True
            elif entry is None:
                continue  # the operator's own file of that name
            elif entry.get("seen") != shipped_digest:
                if _digest(copy) == entry.get("copied"):
                    shutil.copyfile(shipped, copy)
                    manifest[name] = {
                        "copied": shipped_digest,
                        "seen": shipped_digest,
                    }
                    logger.info(f"Updated {copy} to the newer shipped {name}.")
                else:
                    entry["seen"] = shipped_digest
                    logger.info(
                        f"A newer {name} ships with this release; {copy} has been "
                        f"edited, so it is kept. The shipped file is {shipped}."
                    )
                changed = True
        except OSError as e:
            logger.warning(f"Could not copy {shipped} to {copy}: {e}")
            continue
        copies[name] = copy
    if changed:
        try:
            with open(os.path.join(target, MANIFEST), "w") as f:
                yaml.safe_dump(manifest, f)
        except OSError as e:
            logger.warning(f"Could not record the copies in {target}: {e}")
    return copies


def home_copy(path: Optional[str], source: str, target: str) -> Optional[str]:
    """*path*'s copy in *target* when *path* is a file in *source* and its
    copy exists, else *path* unchanged."""
    if not path:
        return path
    if os.path.normcase(os.path.dirname(os.path.abspath(path))) != os.path.normcase(
        os.path.abspath(source)
    ):
        return path
    copy = os.path.join(target, os.path.basename(path))
    return copy if os.path.isfile(copy) else path
