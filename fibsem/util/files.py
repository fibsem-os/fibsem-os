"""Writing a file whole, or not at all, and reading one without holding it."""

import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

# Windows can't replace a file another process, or another thread, has open.
# Readers let go quickly (`read_whole`), but a virus scanner or an indexer may
# hold a file for seconds, so the swap is tried again, waiting a little longer
# each time, for up to ten seconds.
REPLACE_FOR_S = 10.0
REPLACE_WAIT_S = 0.05
REPLACE_WAIT_MAX_S = 1.0
# A swap that waited longer than this is logged, with how long it waited.
REPLACE_SLOW_S = 1.0
# Opening a file at the moment it is swapped is refused on Windows too, so a
# read is tried again for up to a second.
READ_FOR_S = 1.0


def write_atomic(
    path: Union[str, Path],
    text: str,
    encoding: str = "utf-8",
    mode: Optional[int] = None,
    newline: Optional[str] = None,
) -> None:
    """Write *text* to *path* so a reader, or a crash part way, never leaves
    half a file: it is written beside *path*, flushed to disk and swapped in.
    A failure raises and leaves the file that was there.

    A plain ``open``, not ``mkstemp``: that makes the file 0600 and the swap
    keeps the mode, which on a PC shared between operator accounts would lock
    the next operator out. *mode* sets one where it matters, such as 0o600
    for a file holding a token. *newline* is ``open``'s: ``"\n"`` keeps
    Unix line ends on Windows too.
    """
    path = Path(path)
    partial = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.partial"
    )
    try:
        with open(partial, "w", encoding=encoding, newline=newline) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if mode is not None:
            os.chmod(partial, mode)
        replace_file(partial, path)
    except BaseException:
        try:
            os.remove(partial)
        except OSError:
            pass
        raise


def replace_file(partial: Union[str, Path], path: Union[str, Path]) -> None:
    """Move *partial*, written whole beside *path*, into its place: for a file
    written some other way than `write_atomic` (bytes streamed in, an image a
    library saved). On Windows the swap is tried again while another process
    holds *path* open; a failure raises and leaves *partial* for the caller.
    """
    started = time.monotonic()
    wait = REPLACE_WAIT_S
    tries = 0
    while True:
        tries += 1
        try:
            os.replace(partial, path)
        except PermissionError:
            waited = time.monotonic() - started
            if waited + wait > REPLACE_FOR_S:
                logger.error(
                    "%s stayed in use for %.1f s (%d tries); not saved",
                    path,
                    waited,
                    tries,
                )
                raise
            time.sleep(wait)
            wait = min(wait * 2, REPLACE_WAIT_MAX_S)
            continue
        waited = time.monotonic() - started
        if waited > REPLACE_SLOW_S:
            logger.warning(
                "%s was in use for %.1f s before it could be saved (%d tries)",
                path,
                waited,
                tries,
            )
        return


def read_whole(path: Union[str, Path], encoding: str = "utf-8") -> str:
    """The text of *path*, read whole and the file closed before it is parsed.

    Parsing from the open file holds it for as long as the parse takes, which
    for a large YAML file is seconds, and on Windows `write_atomic` can't
    replace a file that is open. Opening it as it is swapped in is refused
    on Windows, so that is tried again for up to `READ_FOR_S`.
    """
    started = time.monotonic()
    wait = REPLACE_WAIT_S
    while True:
        try:
            with open(path, encoding=encoding) as f:
                return f.read()
        except PermissionError:
            if time.monotonic() - started + wait > READ_FOR_S:
                raise
            time.sleep(wait)
            wait = min(wait * 2, REPLACE_WAIT_MAX_S)
