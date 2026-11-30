"""The operator token, kept on disk: one per install, the same at every launch.

The web page is bookmarked with it, so it outlives the App Server, unlike the
agent's token. ``~/.fibsem/operator-token.json``, written ``0600`` (on Windows
the profile folder's ACLs are the real protection, as for the discovery file).
"New operator token" in Tools → App Server replaces it, which revokes the old.

``person`` is kept for per-person logins later; nothing reads it yet.
"""

import json
import logging
import os
import secrets
from pathlib import Path
from typing import Optional

from fibsem.server.discovery import DISCOVERY_DIR
from fibsem.util.files import read_whole, write_atomic

logger = logging.getLogger(__name__)

OPERATOR_TOKEN_FILE = DISCOVERY_DIR / "operator-token.json"
# A Device Server's token (`fibsem.server.device_auth`), here so a client on
# this computer reads it without the [server] extra.
DEVICE_TOKEN_FILE = DISCOVERY_DIR / "device-server-token.json"


def read_operator_token(path: Optional[Path] = None) -> Optional[str]:
    """The install's operator token, or None when none has been made (or the
    file is unreadable). Never makes one: for a client on this machine."""
    path = Path(path) if path is not None else OPERATOR_TOKEN_FILE
    try:
        token = json.loads(read_whole(path)).get("token")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, AttributeError):
        logger.warning("Operator token file %s unreadable", path)
        return None
    return token if isinstance(token, str) and token else None


def load_operator_token(path: Optional[Path] = None) -> str:
    """The install's operator token, made and saved the first time. Two
    processes making it at once both get the one that was saved."""
    token = read_operator_token(path)
    if token is not None:
        return token
    token = secrets.token_urlsafe(32)
    if _save(path, token, replace=False):
        return token
    return read_operator_token(path) or new_operator_token(path)


def new_operator_token(path: Optional[Path] = None) -> str:
    """Make, save and return a new operator token; the old one stops working
    once the App Server takes this one."""
    token = secrets.token_urlsafe(32)
    _save(path, token, replace=True)
    return token


def _save(path: Optional[Path], token: str, replace: bool) -> bool:
    """Write *token* whole, so no reader sees half a file; without *replace*,
    only where there is no file yet. Whether it was written."""
    path = Path(path) if path is not None else OPERATOR_TOKEN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"token": token, "person": None}, indent=2)
    if replace:
        write_atomic(path, text, mode=0o600)
        return True
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}")
    with open(tmp, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o600)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError:  # a file system without hard links
            if path.exists():
                return False
            os.replace(tmp, path)
        return True
    finally:
        if tmp.exists():
            tmp.unlink()


def read_device_token(path: Optional[Path] = None) -> Optional[str]:
    """This computer's Device Server token, or None when none has been made."""
    return read_operator_token(path if path is not None else DEVICE_TOKEN_FILE)
