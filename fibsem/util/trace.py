"""``TRACE``, a log level below DEBUG, for what a program reads back many times
a second: the stage position, a beam's or detector's settings, the whole
microscope state. At DEBUG they filled most of an experiment's log and said
the same thing each time; the events file already keeps where the stage went.
Turn them on with ``logging.getLogger("fibsem").setLevel(TRACE)`` and a handler
at TRACE.
"""

import logging

TRACE = 5
logging.addLevelName(TRACE, "TRACE")

__all__ = ["TRACE"]
