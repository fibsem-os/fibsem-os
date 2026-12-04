"""Devices, self-describing parameters, commands and shared resources.

A device declares which parameters it can have on its class (type and unit). A backend
binds the ones its hardware has to two small functions, read and write, and supplies
their metadata (limits, choices, settable) once, at bind time. Everything a backend
repeats today (checking, logging, caching, change events) happens here, once.

Two paths reach the hardware:

- the new API, ``param.set_value(v)``: type and choice checks raise, numeric values clip to
  their limits with a warning (or are refused, for a parameter declared
  ``out_of_range="refuse"``), and then the write path runs;
- the microscope's named methods, ``param.write_through(v)``: no new
  validation, so each backend keeps its current behaviour, and then the same write path.

The write path claims the parameter's resource, selects the imaging channel when the
backend says the parameter needs it, makes the write, caches the value, emits
``changed`` and refreshes the metadata of parameters that depend on it.
"""

from __future__ import annotations

import functools
import inspect
import logging
import math
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

from psygnal import Signal

from fibsem.devices.heard import heard_call
from fibsem.devices.runs import Runs
from fibsem.structures.params import (
    DisplayHint,
    Limits,
    Parameter,
    ParameterMetadata,
    RangeLimit,
    band_maxes_to_wire,
    display_to_dict,
)
from fibsem.structures.settings import FibsemAxesPosition
from fibsem.util.plain import plain as to_python

logger = logging.getLogger(__name__)

IMAGING_CHANNEL = "imaging_channel"
_SHARED = "shared"
_UNSET = object()
_C = TypeVar("_C", bound="_Controllable")


class ParameterUnavailable(AttributeError):
    """The device declares the parameter, but this backend did not bind it."""


class ParameterReadOnly(Exception):
    """The parameter is bound but cannot be set."""


class ParameterOutOfRange(ValueError):
    """A value outside the limits of a parameter that refuses rather than clips
    (``out_of_range="refuse"``). Nothing was written."""


class CommandUnavailable(Exception):
    """The device has the command, but it is not available now. The message says why."""


class SafetyHalted(Exception):
    """The instrument is in a Safety Halt (`SafetyHalt`): until the operator clears
    it, only reads and safety commands run. The message gives the halt's reason."""


class DeviceFault(RuntimeError):
    """The hardware, or the controller in front of it, refused or failed.

    A driver raises it, or a subclass of it for its own SDK's errors, when the
    instrument said no: not for a bad argument (``ValueError``) or a missing
    parameter. The device server answers it as 502, and a remote copy raises it
    again, so a refusal from the hardware is told apart from a fault in fibsem.
    ``device`` names the device, when the driver knows it.
    """

    def __init__(self, message: str = "", device: Optional[str] = None):
        super().__init__(message)
        self.device = device


class RoleUnfilled(AttributeError):
    """The device declares the role, but no device fills it."""


@dataclass(frozen=True, eq=False, repr=False)
class DeviceParameter(Parameter):
    """A parameter a device class may have. Declared on the class, bound per instance.

    It is a ``fibsem.structures.params.Parameter`` (type, unit, limits, choices, doc,
    display), so a form or a description reads it as it reads a dataclass field; this
    class adds what binds it to the hardware.

    ``limits`` and ``choices`` given here are static defaults; a backend's metadata
    replaces them. ``depends_on`` names parameters whose change alters this one's
    metadata (the ion current choices depend on the plasma gas).

    A backend implements a parameter in its device subclass with plain methods named
    after it, and the device binds them at ``connect()``::

        class VendorBeam(Beam):
            def read_current(self):
                return self._beam.beam_current.value

            def write_current(self, value):
                self._beam.beam_current.value = value

            def metadata_current(self):  # optional: limits, choices, settable
                return ParameterMetadata(limits=...)

    ``available_<name>`` (optional) says whether this instance has it at all. Without
    ``read_<name>`` the parameter stays absent; without ``write_<name>`` it is
    read-only. A method named for a parameter the device doesn't declare is an error
    when the class is defined, so a typo can't silently hide a parameter. So is a
    subclass redeclaring a parameter with another type or unit: what differs between
    backends goes in metadata, and the parameter keeps one meaning everywhere.

    ``nearest`` declares that a number between the choices means the choice nearest
    it, as a filter wheel's bands do: 488 nm asks for the band at 485. Such a value is
    snapped, with a warning when it moved, rather than refused; and after every write
    the parameter is read back, so its cache and its ``changed`` signal carry what the
    hardware applied rather than what was asked for. ``nearest="driver"`` leaves
    the snapping to the driver, as an instrument that sets the nearest allowed value
    itself does (AutoScript's beam current): ``set_value`` passes a value between the
    choices through unchanged, reads back what was applied and warns when it moved;
    ``write_through`` writes it as given and reads nothing back.

    ``display`` says how to show it (a ``fibsem.structures.params.Display``, or one per field for
    a composite value). Like the type and unit it means the same on every backend: a
    subclass that redeclares the parameter keeps it, and can't give another.

    ``operator_only`` says why an agent may never set it, at any level: the App Server
    refuses the write and the value stays readable (`operator_only_reason`). A
    subclass that redeclares the parameter keeps it.

    ``out_of_range`` says what ``set_value`` does with a number outside the limits:
    ``"clip"`` (the default) sets the nearest limit, with a warning; ``"refuse"``
    raises `ParameterOutOfRange` and writes nothing, for a parameter where a quietly
    different value would mislead (an instrument that refuses it itself).
    """

    depends_on: Sequence[str] = ()
    nearest: Union[bool, str] = False
    operator_only: str = ""
    out_of_range: str = "clip"

    def __post_init__(self) -> None:
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        if self.out_of_range not in ("clip", "refuse"):
            raise ValueError(
                f"out_of_range is 'clip' or 'refuse', not {self.out_of_range!r}"
            )

    # One declaration is one parameter: compared and hashed by identity, as the
    # class attribute it is.
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __set_name__(self, owner: type, name: str) -> None:
        object.__setattr__(self, "name", name)

    def __get__(self, device: Optional[_Controllable], owner: type) -> Any:
        if device is None:
            return self
        try:
            return device._bound[self.name]
        except KeyError:
            raise ParameterUnavailable(
                f"{type(device).__name__} '{device.name}' has no '{self.name}' on this backend"
            ) from None

    def __set__(self, device: _Controllable, value: Any) -> None:
        # Assigning would only hide the parameter on this object and write nothing.
        raise AttributeError(
            f"'{self.name}' is a parameter: write it with "
            f"{type(device).__name__}.{self.name}.set_value(...)"
        )

    def __repr__(self) -> str:
        unit = f", unit={self.unit!r}" if self.unit else ""
        return f"DeviceParameter({self.type.__name__}{unit})"


class Role:
    """A place on a device that another device fills, typed by what it must be.

    Declared on the class next to the parameters; a builder fills it per instance with
    `Device.fill_roles`, and the device reaches the filler through the attribute::

        class FM(Device):
            camera = Role(Camera)

        group.fill_roles(camera=camera)
        group.camera.acquire()

    The device talks to a role only through its interface, so it doesn't care which
    driver's device fills it. A required role left unfilled is an error at
    ``connect()``; reading any unfilled role raises `RoleUnfilled`.
    """

    def __init__(self, interface: type, required: bool = True, doc: str = ""):
        self.interface = interface
        self.required = required
        self.doc = doc
        self.name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, device: Optional[_Controllable], owner: type) -> Any:
        if device is None:
            return self
        try:
            return device._roles[self.name]
        except KeyError:
            raise RoleUnfilled(
                f"{type(device).__name__} '{device.name}' has no device in its "
                f"'{self.name}' role"
            ) from None

    def __repr__(self) -> str:
        optional = "" if self.required else ", required=False"
        return f"Role({self.interface.__name__}{optional})"


MetadataSource = Union[ParameterMetadata, Callable[[], ParameterMetadata], None]


class BoundParameter:
    """One parameter on one device, bound to a backend's read and write."""

    changed = Signal(object)
    """The new value, after every change: a set, a ``write_through``, a live
    read that found a different value, or a change the backend reports."""

    metadata_changed = Signal(object)
    """The new ParameterMetadata, after a parameter this one depends on changed."""

    def __init__(
        self,
        device: _Controllable,
        spec: DeviceParameter,
        read: Callable[[], Any],
        write: Optional[Callable[[Any], None]],
        metadata: MetadataSource,
        needs_channel: bool,
    ):
        self.device = device
        self.spec = spec
        self._read = read
        self._write = write
        self._metadata_source = metadata
        self.needs_channel = needs_channel
        self._cached: Any = _UNSET
        # the value ``changed`` last carried: a read is compared with this, not with
        # the read before it, so drift below POSITION_TOLERANCE per read still signals
        self._signalled: Any = _UNSET
        self.previous: Any = None
        """The value before the last change, for a ``changed`` handler to compare with."""
        self.metadata = ParameterMetadata()
        self.refresh_metadata(emit=False)

    # -- description --------------------------------------------------------------

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def type(self) -> type:
        return self.spec.type

    @property
    def unit(self) -> Optional[str]:
        return self.spec.unit

    @property
    def display(self) -> Optional[DisplayHint]:
        return self.spec.display

    @property
    def limits(self) -> Optional[Limits]:
        return self.metadata.limits

    @property
    def choices(self) -> Optional[Sequence[Any]]:
        return self.metadata.choices

    @property
    def settable(self) -> bool:
        """Whether it can be set now: its metadata says so, and the instrument is
        not in a Safety Halt."""
        return self.metadata.settable and self.device.safety_halt.blocking() is None

    @property
    def reason(self) -> str:
        """Why it can't be set now, when it can at other times: the Safety Halt's
        reason, else the metadata's. Empty otherwise."""
        halt = self.device.safety_halt.blocking()
        if halt is not None and self.metadata.settable:
            return f"Safety Halt: {halt}"
        return "" if self.metadata.settable else self.metadata.reason

    def effective_metadata(self) -> ParameterMetadata:
        """The metadata as a client sees it now, the Safety Halt included."""
        return replace(self.metadata, settable=self.settable, reason=self.reason)

    @property
    def writable(self) -> bool:
        """Whether the backend has a write at all: what ``write_through`` needs."""
        return self._write is not None

    def refresh_metadata(self, emit: bool = True) -> ParameterMetadata:
        """Read the metadata again from the backend. Called at bind and on dependencies."""
        source = self._metadata_source
        metadata = source() if callable(source) else (source or ParameterMetadata())
        limits = metadata.limits if metadata.limits is not None else self.spec.limits
        choices = (
            metadata.choices if metadata.choices is not None else self.spec.choices
        )
        settable = metadata.settable and self._write is not None
        self.metadata = replace(
            metadata, limits=limits, choices=choices, settable=settable
        )
        if emit:
            self.emit_metadata()
        return self.metadata

    def emit_metadata(self) -> None:
        """Tell listeners the metadata as it is now (`effective_metadata`)."""
        metadata = self.effective_metadata()
        self.metadata_changed.emit(metadata)
        self.device.metadata_changed.emit(self.name, metadata)

    # -- reads --------------------------------------------------------------------

    @property
    def cached(self) -> Any:
        """The last known value, with no instrument call. For displays and UIs.

        Only the very first access, before anything was read or written, reads live.
        """
        if self._cached is _UNSET:
            return self.get_value()
        return self._cached

    @property
    def last_known(self) -> Any:
        """The last value read or written, or None before there is one. Never calls
        the instrument, not even the first time (unlike `cached`)."""
        return None if self._cached is _UNSET else self._cached

    def get_value(self) -> Any:
        """A live read from the instrument, for guards and anything that needs it now.

        It updates the cache.
        """
        with self.device._claim(self):
            # once the claim is held: waiting for it says nothing of the hardware
            with heard_call(self.device, f"read {self.name}"):
                value = self._read()
        self._remember(value)
        return value

    # -- writes -------------------------------------------------------------------

    def set_value(self, value: Any) -> Any:
        """The new API: validate, then write. Returns the value actually written.

        Wrong type or a value outside the choices raises. A number outside the limits
        is clipped to them, with a warning, or refused (``out_of_range="refuse"``).
        During a Safety Halt it raises `SafetyHalted`.
        """
        self.device.safety_halt.check(f"{self.device.name}.{self.name}")
        if not self.settable:
            why = f": {self.reason}" if self.reason else ""
            raise ParameterReadOnly(f"{self.device.name}.{self.name} is read-only{why}")
        value = self.validate(value)
        written = self._write_path(value, read_back=bool(self.spec.nearest))
        if (
            self.spec.nearest == "driver"
            and isinstance(written, (int, float))
            and not math.isclose(written, value, rel_tol=1e-6)
        ):
            logger.warning(
                f"{self.device.name}.{self.name}: {value} is not one of the choices, "
                f"set to the nearest, {written}"
            )
        return written

    @property
    def value(self) -> Any:
        """Shorthand for scripts: reading is ``get_value()``, assigning is ``set_value()``.

        Both are live instrument calls. Assignment checks, clips and signals exactly as
        ``set_value`` does, but cannot return the clipped value; call ``set_value`` when
        the value actually written matters.
        """
        return self.get_value()

    @value.setter
    def value(self, value: Any) -> None:
        self.set_value(value)

    def write_through(self, value: Any) -> None:
        """The write path with no checks. A numpy value is written as the plain
        Python it holds, which is a conversion, not a check.

        A ``nearest`` parameter is still snapped to its nearest choice first. That is
        what the value means rather than a check, and it never refuses: a driver that
        snaps by itself gets the same choice, and a remote write sends the server a
        value its own checks accept.
        """
        if self._write is None:
            raise ParameterReadOnly(f"{self.device.name}.{self.name} is read-only")
        value = to_python(value)
        if self._snaps(value):
            value = self._snap(value)
        self._write_path(value, read_back=self.spec.nearest is True)

    def report(self, value: Any) -> None:
        """A change the backend observed itself (vendor UI, another client, a push)."""
        self._remember(value)

    def validate(self, value: Any) -> Any:
        value = _coerce(self.type, to_python(value), f"{self.device.name}.{self.name}")
        if self._snaps(value):
            value = self._snap(value)
        elif self.choices is not None:
            try:
                value = _match_choice(
                    value, self.choices, f"{self.device.name}.{self.name}"
                )
            except ValueError:
                if not self._driver_snaps(value):
                    raise
        if isinstance(self.limits, RangeLimit) and isinstance(value, (int, float)):
            clipped = self.limits.clamp(value)
            if clipped != value and self.spec.out_of_range == "refuse":
                raise ParameterOutOfRange(
                    f"{self.device.name}.{self.name}: {value} is outside {self.limits}"
                )
            if clipped != value:
                logger.warning(
                    f"{self.device.name}.{self.name}: {value} is outside {self.limits}, "
                    f"set to {clipped}"
                )
                value = self.type(clipped)
        return value

    def _driver_snaps(self, value: Any) -> bool:
        """Whether the driver sets `value` to its nearest choice itself."""
        return (
            self.spec.nearest == "driver"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        )

    def _snaps(self, value: Any) -> bool:
        """Whether `value` is snapped to a choice: a number, for a ``nearest`` parameter."""
        return (
            self.spec.nearest is True
            and bool(_numeric_choices(self.choices))
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        )

    def _snap(self, value: Any) -> Any:
        """The choice nearest `value`, warning when that is not `value` itself."""
        choices = _numeric_choices(self.choices)
        choice = min(choices, key=lambda c: abs(c - value))
        if not math.isclose(choice, value, rel_tol=1e-6):
            logger.warning(
                f"{self.device.name}.{self.name}: {value} is not one of {choices}, "
                f"set to the nearest, {choice}"
            )
        return self.type(choice)

    def _write_path(self, value: Any, read_back: bool = False) -> Any:
        """Write, cache and signal; returns the value now held. Refused during a
        Safety Halt, unless a safety command is writing it."""
        self.device.safety_halt.check(f"{self.device.name}.{self.name}")
        with self.device._claim_write(self):
            with heard_call(self.device, f"set {self.name}"):
                self._write(value)
                if read_back:
                    # what the hardware applied, which a driver may have adjusted
                    value = self._read()
        logger.debug(
            {
                "msg": "set",
                "device": self.device.name,
                "param": self.name,
                "value": value,
            }
        )
        previous, self._cached = self._cached, value
        self.previous = None if previous is _UNSET else previous
        self._signalled = value
        self._emit(value)
        self.device._dependency_changed(self.name)
        return value

    def _remember(self, value: Any) -> None:
        previous, self._cached = self._cached, value
        if previous is _UNSET:
            self._signalled = value
            return
        if _same(self._signalled, value):
            return
        self.previous = previous
        self._signalled = value
        self._emit(value)
        # changed outside this device (the vendor UI): what depends on it is read
        # again, as after a write
        self.device._dependency_changed(self.name)

    def _emit(self, value: Any) -> None:
        self.changed.emit(value)
        self.device.changed.emit(self.name, value)

    def __repr__(self) -> str:
        cached = "?" if self._cached is _UNSET else repr(self._cached)
        return f"<{self.device.name}.{self.name} = {cached} {self.metadata}>"


@dataclass(frozen=True)
class CommandInfo:
    name: str
    signature: str
    available: bool
    doc: str
    long: bool = False
    reason: str = ""
    """Why it is not available now, when it says; empty when it is."""
    safety: bool = False
    """A safety action (`command`'s ``safety``): it runs during a Safety Halt."""
    label: str = ""
    """A safety action's button, as it reads ("Close valves"): pinned on the
    Agent page. Empty for one with no button of its own."""


# Set while a safety command runs, so its own writes and calls pass a Safety Halt.
_IN_SAFETY_COMMAND: ContextVar[bool] = ContextVar("in_safety_command", default=False)


def _availability(available: Any, owner: Any) -> Tuple[bool, str]:
    """A command's ``available`` answer as (available, reason). It may answer True,
    False, or a string: the reason it is not available now."""
    if available is None:
        return True, ""
    answer = available(owner)
    if isinstance(answer, str):
        return (False, answer) if answer else (False, "")
    return bool(answer), ""


def command(
    fn: Optional[Callable] = None,
    *,
    available: Optional[Callable[[Any], Union[bool, str]]] = None,
    long: bool = False,
    line: Optional[Callable[..., Dict[str, Any]]] = None,
    operator_only: str = "",
    safety: bool = False,
    label: str = "",
) -> Any:
    """Mark a device method as a command. It stays a plain method.

    The mark records only what a UI, the agent API or a remote proxy needs to list it:
    its name, its arguments and whether it is available on this device right now.
    ``available`` answers that: True, False, or a string saying why not ("no GIS
    fitted", "locked after alignment"). The App Server refuses a call to a command
    that is not available, with that reason.
    ``long`` marks a command that runs for minutes (a mill, a spot burn): each
    call is one run on its device or service, ``self.runs``, whoever made it
    (`fibsem.devices.runs`), and the App Server answers a call to it at once
    with the run's id and lets it run on. ``line`` says a call to it in an
    agent's request, as the operator approves it (`fibsem.util.wording.Line`).
    ``operator_only`` says why an agent may never run it, at any level
    (`operator_only_reason`); a subclass overriding the method keeps it.
    ``safety`` marks a safety action (stop, blank the beam, close a valve, and the
    command that clears a Safety Halt): it still runs during a Safety Halt, and so do
    the writes and commands it makes. Every other command is refused then, by
    whoever calls it. A subclass overriding the method keeps the mark. It takes
    no control of the microscope, so it also runs while a mill or a move holds it,
    and the agent may run it only at Drive. ``label`` gives a safety action a
    button pinned on the Agent page, as it reads ("Close valves").

    A numpy value among its arguments reaches the method as the plain Python it
    holds (`fibsem.util.plain`), so no driver is handed numpy.
    """

    def mark(method: Callable) -> Callable:
        method = _halt_guarded(_plain_arguments(method), long=long)
        if long:
            method = _tracked(method)
            method.__device_long__ = True  # type: ignore[attr-defined]
        method.__device_command__ = available  # type: ignore[attr-defined]
        if line is not None:
            method.__command_line__ = line  # type: ignore[attr-defined]
        if operator_only:
            method.__operator_only__ = operator_only  # type: ignore[attr-defined]
        if safety:
            method.__device_safety__ = True  # type: ignore[attr-defined]
        if label:
            method.__device_label__ = label  # type: ignore[attr-defined]
        return method

    return mark(fn) if fn is not None else mark


def is_safety_command(controllable: Any, name: str) -> bool:
    """Whether *name* is a safety command (`command`'s ``safety``) on *controllable*,
    on its own class or any it inherits from, so an override keeps the mark."""
    return any(
        getattr(vars(klass).get(name), "__device_safety__", False)
        for klass in type(controllable).__mro__
    )


def _halt_guarded(method: Callable, long: bool = False) -> Callable:
    """*method*, refused during a Safety Halt unless it is a safety command; a safety
    command runs with the halt lifted for what it does. Each call is noted as the
    device's last heard from (`fibsem.devices.heard`); *long* marks a command that
    may run for minutes."""

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        with heard_call(self, method.__name__, long=long):
            return method(self, *args, **kwargs)

    @functools.wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        halt = getattr(getattr(self, "resources", None), "safety_halt", None)
        if halt is None or _IN_SAFETY_COMMAND.get():
            return run(self, *args, **kwargs)
        if is_safety_command(self, method.__name__):
            token = _IN_SAFETY_COMMAND.set(True)
            try:
                return run(self, *args, **kwargs)
            finally:
                _IN_SAFETY_COMMAND.reset(token)
        halt.check(f"{getattr(self, 'name', type(self).__name__)}.{method.__name__}")
        return run(self, *args, **kwargs)

    return guarded


@contextmanager
def safety_action() -> Iterator[None]:
    """Run what is inside as a safety action: its writes and commands pass a Safety
    Halt, as those of a safety command do. For the code that stops running work
    when a halt is set, never for ordinary work."""
    token = _IN_SAFETY_COMMAND.set(True)
    try:
        yield
    finally:
        _IN_SAFETY_COMMAND.reset(token)


def share_safety_halt(part: Any, halt: "SafetyHalt") -> None:
    """Give *part* (a device or a service) *halt* as its Safety Halt, so a halt set
    there refuses its writes and commands. It keeps its own locks."""
    if part.resources.safety_halt is not halt:
        part.resources.safety_halt = halt
    # Parts that share one registry each follow the halt themselves.
    if getattr(part, "_followed_halt", None) is not halt:
        part._followed_halt = halt
        halt.changed.connect(part._safety_halt_changed)


def _plain_arguments(method: Callable) -> Callable:
    """*method*, its arguments converted with `fibsem.util.plain.plain` first."""

    @functools.wraps(method)
    def converted(self: Any, *args: Any, **kwargs: Any) -> Any:
        return method(self, *to_python(args), **to_python(kwargs))

    return converted


def _tracked(method: Callable) -> Callable:
    """*method*, each call of it a run on ``self.runs``."""

    @functools.wraps(method)
    def tracked(self: Any, *args: Any, **kwargs: Any) -> Any:
        runs = getattr(self, "runs", None)
        if not isinstance(runs, Runs):  # an object never initialised as one
            return method(self, *args, **kwargs)
        with runs.tracking(method.__name__) as run:
            result = method(self, *args, **kwargs)
            if run is not None:
                run.result = result
            return result

    return tracked


def query(
    fn: Optional[Callable] = None, *, available: Optional[Callable[[Any], bool]] = None
) -> Any:
    """Mark a method as a query: it takes arguments and answers, and moves nothing.

    A command acts on the hardware, so the App Server runs it at Drive, in control of
    the microscope. A query only reads (where would this move land, which orientation
    is this position), so it is served at Watch, taking no control. It stays a plain
    method, listed like a command.
    """

    def mark(method: Callable) -> Callable:
        method.__device_query__ = available  # type: ignore[attr-defined]
        return method

    return mark(fn) if fn is not None else mark


def operator_only_reason(controllable: Any, kind: str, name: str) -> Optional[str]:
    """Why an agent may never use *name* on *controllable* (a device or a
    service), at any level, or None when it may: a parameter's write when *kind*
    is "write", a command when "command". The mark is the class's
    (``operator_only``), the parameter's or the command's (``operator_only=``), on the
    device's own class or any it inherits from, so a backend can't drop one by
    overriding."""
    for klass in type(controllable).__mro__:
        whole = vars(klass).get("operator_only")
        if whole:
            return whole
    if kind == "write":
        spec = type(controllable).declared_parameters().get(name)
        return (spec.operator_only or None) if spec is not None else None
    if kind == "command":
        for klass in type(controllable).__mro__:
            reason = getattr(vars(klass).get(name), "__operator_only__", None)
            if reason:
                return reason
    return None


class ResourceBusy(RuntimeError):
    """A resource is held by someone else (`Resources.hold`): a refusal, not a fault.
    Say what to stop to free it."""

    def __init__(self, resource: str, holder: str, message: Optional[str] = None):
        super().__init__(message or f"{resource} is in use by {holder}")
        self.resource = resource
        self.holder = holder


class SafetyHalt:
    """The instrument's Safety Halt: a latched stop for the whole instrument.

    While it is set, every device and service of the instrument refuses commands and
    parameter writes with `SafetyHalted`, whoever calls them, and lists them as not
    available with the reason. Reads still work, and so do safety commands
    (`command`'s ``safety``), which include the command that clears it.

    It is not the Stop of a mill or a workflow, which ends the current action and
    lets work carry on: a Safety Halt stays until a person clears it. The service
    that sets it clears it, through its own operator-only ``clear_command``, which
    a page shows next to the reason. An interlock is the instrument's own hardware;
    this is the software's.
    """

    changed = Signal(object)
    """The reason after a change: a string while halted, None once cleared."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._reason: Optional[str] = None
        self._clear_command = ""

    @property
    def reason(self) -> Optional[str]:
        """Why the instrument is halted, or None when it is not."""
        return self._reason

    @property
    def clear_command(self) -> str:
        """The command that clears it, as ``device.command``; empty when not halted."""
        return self._clear_command

    def set(self, reason: str, clear_command: str = "") -> None:
        """Halt the instrument for *reason*. *clear_command* names the safety command
        that clears it, for a page to offer. Setting it again updates the reason."""
        if not reason:
            raise ValueError("a Safety Halt needs a reason")
        with self._guard:
            changed = (reason, clear_command) != (self._reason, self._clear_command)
            self._reason, self._clear_command = reason, clear_command
        if changed:
            logger.warning(
                {"msg": "safety halt", "reason": reason, "clear": clear_command}
            )
            self.changed.emit(reason)

    def clear(self) -> None:
        """Lift the halt. Only the service that set it calls this, from its clear
        command, after its own check."""
        with self._guard:
            was, self._reason, self._clear_command = self._reason, None, ""
        if was is not None:
            logger.info({"msg": "safety halt cleared", "reason": was})
            self.changed.emit(None)

    def blocking(self) -> Optional[str]:
        """The reason, while it refuses what is asked here: halted, and no safety
        command running. None otherwise."""
        return None if _IN_SAFETY_COMMAND.get() else self._reason

    def check(self, what: str) -> None:
        """Raise `SafetyHalted` for *what* while halted, unless a safety command is
        running."""
        reason = self.blocking()
        if reason is None:
            return
        clear = f"; {self._clear_command} clears it" if self._clear_command else ""
        raise SafetyHalted(f"{what} refused: Safety Halt ({reason}){clear}")


class Resources:
    """Named shared resources, each a re-entrant lock.

    Names not listed in ``groups`` share one lock, which is today's behaviour and
    always safe. A backend separates only what its hardware really allows in parallel.
    A device on another computer gets its own ``Resources`` and shares no lock; it is
    given the instrument's Safety Halt.

    ``locks`` gives a group a lock that already exists, so devices and older code that
    takes that lock directly exclude each other. The microscope's own registry
    (`FibsemMicroscope.resources`) gives ``imaging_channel`` its ``_threading_lock``.

    The instrument's `SafetyHalt` is here too, as ``safety_halt``: every device and
    service of a microscope shares its resources, and so its halt.
    """

    def __init__(
        self,
        groups: Optional[Mapping[str, str]] = None,
        locks: Optional[Mapping[str, threading.RLock]] = None,
    ):
        self.safety_halt = SafetyHalt()
        self._groups = dict(groups or {})
        self._locks: Dict[str, threading.RLock] = dict(locks or {})
        self._guard = threading.Lock()
        self._holders: Dict[str, str] = {}

    def lock(self, name: str) -> threading.RLock:
        group = self._groups.get(name, _SHARED)
        with self._guard:
            if group not in self._locks:
                self._locks[group] = threading.RLock()
            return self._locks[group]

    @contextmanager
    def claim(self, name: str) -> Iterator[None]:
        with self.lock(name):
            yield

    # Holding is for longer than one claim: a live view holds its scanner for the
    # whole session, and a claim from anyone else is refused at once rather than
    # waiting for the session to end. The holder's own claims go on as before.

    def hold(self, name: str, holder: str) -> None:
        """Hold *name* for *holder* until `release`. Holding it again as the same
        holder is a no-op.

        Raises:
            ResourceBusy: another holder has it.
        """
        with self._guard:
            current = self._holders.get(name)
            if current is not None and current != holder:
                raise ResourceBusy(name, current)
            self._holders[name] = holder

    def release(self, name: str, holder: str) -> None:
        """Let go of *name*, if *holder* holds it."""
        with self._guard:
            if self._holders.get(name) == holder:
                del self._holders[name]

    def holder(self, name: str) -> Optional[str]:
        """Who holds *name*, or None."""
        with self._guard:
            return self._holders.get(name)


def resources_of(owner: Any) -> Resources:
    """The registry ``owner`` (usually the microscope) keeps, or a new one if it has none."""
    resources = getattr(owner, "resources", None)
    return resources if isinstance(resources, Resources) else Resources()


class Session:
    """The experiment a device or service runs in: who is running it, which run it is,
    and the record of what happened.

    Devices and services report here, never to their microscope: `record` puts an
    event on ``record_signal`` (the App Server writes it to the run's events.jsonl),
    and `stamp` writes the user and experiment onto each image, then hands it to
    ``instrument`` for the instrument's own part (its identity and geometry).

    The microscope builds one (`FibsemMicroscope.session`) and every device and service
    it builds reports through it, as they claim its `Resources`. A device with no
    microscope (standalone, in a test, or a device server's own) gets an empty one,
    which has no listeners and stamps nothing.
    """

    #: (kind, payload): a fact for the experiment's record -- an image acquired, a
    #: stage move, a task step. Progress for a UI belongs on typed signals, not here.
    record_signal = Signal(str, object)

    def __init__(
        self,
        instrument: Optional[Callable[[Any], None]] = None,
        user: Any = None,
        experiment: Any = None,
    ):
        self._instrument = instrument
        #: Who is running the experiment (`FibsemUser`); set by `utils.setup_session`.
        self.user = user
        #: Which run this is (`FibsemExperimentRef`); set by `utils.setup_session`.
        self.experiment = experiment
        self._open = threading.local()

    def record(self, kind: str, payload: Dict[str, Any]) -> None:
        """Put one event on the record. Never raises: psygnal hands a listener's
        exception back to whoever emitted, and a failure to record must cost the
        record, never the work."""
        try:
            self.record_signal.emit(kind, payload)
        except Exception:  # noqa: BLE001 - recording must not matter
            logger.debug(f"could not record a {kind} event", exc_info=True)

    def stamp(self, image: Any) -> None:
        """Stamp who and which run onto an image, then the instrument's part."""
        if self.user is not None:
            image.metadata.user = self.user
        if self.experiment is not None:
            # Copied, not referenced. It carries the item and task as well as the
            # experiment, and those change as the run progresses -- sharing
            # one object would rewrite the item on every image already acquired.
            image.metadata.experiment = deepcopy(self.experiment)
        if self._instrument is not None:
            self._instrument(image)

    @contextmanager
    def recording(self, kind: str, **payload: Any) -> Iterator[Dict[str, Any]]:
        """Record what the block does as one ``kind`` event when it ends, with its
        ``duration`` and ``error``, and re-raise anything it raised.

        Yields the payload, for the block to add what it found (where a move ended).
        Inside another recording of the same kind on the same thread it records
        nothing: the outer one records the whole, so a stable move is one
        ``stage_moved``, not one for each stage move it makes.
        """
        open_kinds = self._open.__dict__.setdefault("kinds", set())
        if kind in open_kinds:
            yield payload
            return
        open_kinds.add(kind)
        began = time.monotonic()
        error: Optional[BaseException] = None
        try:
            yield payload
        except BaseException as e:
            error = e
            raise
        finally:
            open_kinds.discard(kind)
            payload["duration"] = time.monotonic() - began
            payload["error"] = (
                None if error is None else f"{type(error).__name__}: {error}"
            )
            self.record(kind, payload)


def session_of(owner: Any) -> Session:
    """The session ``owner`` (usually the microscope) reports to, or an empty one."""
    session = getattr(owner, "session", None)
    return session if isinstance(session, Session) else Session()


def plain(value: Any) -> Any:
    """A value as the record holds it: an enum by name, a position or point as a dict."""
    if isinstance(value, Enum):
        return value.name
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value


class _Controllable:
    """What a device and a service share: a name, a parent, parameters, commands,
    roles, change events, and the parent's resources and session.

    Private: code names `Device` (a piece of hardware) or
    `fibsem.services.Service` (a capability that uses devices over time, such as
    milling), never this.
    """

    changed = Signal(str, object)
    """(parameter name, value) for any parameter on the device."""

    metadata_changed = Signal(str, object)
    """(parameter name, ParameterMetadata) when a parameter's metadata was refreshed."""

    remote_signals: Tuple[str, ...] = ()
    """The other signals a remote client hears, by name (``WS /events``). None that
    carries an image or a frame."""

    client_side: Tuple[str, ...] = ()
    """Methods a remote client runs on its own copy, not on the server: ones that
    touch no hardware (an estimate, an image sent to this app's views)."""

    remote_properties: Mapping[str, str] = MappingProxyType({})
    """Properties a remote client reads with a query, by name: the query's name."""

    stop_on_lost_contact: Union[bool, float] = False
    """On a Device Server, whether its running work is stopped when the App Server
    that uses it has not been heard from: False carries on, True stops after the
    server's time (``server.contact_timeout_s``), a number of seconds stops after
    that long when it is the shorter. Stopping calls its ``stop`` or ``cancel``."""

    operator_only: str = ""
    """Why an agent may never set any parameter or run any command of this kind
    of device, at any level (venting is the operator's), or empty. Its values
    stay readable. A subclass can't take it back (`operator_only_reason`)."""

    def __init__(
        self,
        name: str,
        parent: Any = None,
        resources: Optional[Resources] = None,
        session: Optional[Session] = None,
    ):
        self.name = name
        self.parent = parent
        # Without one given, a device claims its parent microscope's resources, and
        # reports to its session.
        self.resources = resources if resources is not None else resources_of(parent)
        self.session = session if session is not None else session_of(parent)
        # A Safety Halt changes what can be set: tell listeners, as a metadata change.
        self._followed_halt = self.resources.safety_halt
        self._followed_halt.changed.connect(self._safety_halt_changed)
        # The latest run of a long command on it, whoever started it.
        self.runs = Runs(self)
        self._bound: Dict[str, BoundParameter] = {}
        self._roles: Dict[str, Device] = {}
        self._select_channel: Optional[Callable[[], None]] = None

    # -- binding, done by a backend ------------------------------------------------

    @classmethod
    def declared_parameters(cls) -> Dict[str, DeviceParameter]:
        found: Dict[str, DeviceParameter] = {}
        for klass in reversed(cls.__mro__):
            for name, attr in vars(klass).items():
                if isinstance(attr, DeviceParameter):
                    found[name] = attr
        return found

    @classmethod
    def declared_roles(cls) -> Dict[str, Role]:
        found: Dict[str, Role] = {}
        for klass in reversed(cls.__mro__):
            for name, attr in vars(klass).items():
                if isinstance(attr, Role):
                    found[name] = attr
        return found

    def fill_roles(self: _C, **devices: Device) -> _C:
        """Put a device in each named role. A builder calls this before ``connect()``.

        A name the class doesn't declare, or a device that isn't the role's interface,
        is an error. Returns the device.
        """
        declared = self.declared_roles()
        for name, device in devices.items():
            role = declared.get(name)
            if role is None:
                raise TypeError(f"{type(self).__name__} has no '{name}' role")
            if not isinstance(device, role.interface):
                raise TypeError(
                    f"{type(self).__name__}.{name} takes a {role.interface.__name__}, "
                    f"not {type(device).__name__} '{device.name}'"
                )
        self._roles.update(devices)
        return self

    def check_roles(self) -> None:
        """Raise `RoleUnfilled` if a required role has no device. ``connect()`` calls it."""
        missing = [
            name
            for name, role in self.declared_roles().items()
            if role.required and name not in self._roles
        ]
        if missing:
            raise RoleUnfilled(
                f"{type(self).__name__} '{self.name}' has no device in its required "
                f"roles {missing}"
            )

    def bind(
        self,
        name: str,
        read: Callable[[], Any],
        write: Optional[Callable[[Any], None]] = None,
        metadata: MetadataSource = None,
        needs_channel: bool = False,
    ) -> BoundParameter:
        """Give a declared parameter to this device. Without ``write`` it is read-only."""
        spec = self.declared_parameters().get(name)
        if spec is None:
            raise AttributeError(
                f"{type(self).__name__} declares no parameter '{name}'"
            )
        param = BoundParameter(self, spec, read, write, metadata, needs_channel)
        self._bound[name] = param
        return param

    IMPLEMENTATION_PREFIXES = ("read_", "write_", "metadata_", "available_")

    needs_channel: FrozenSet[str] = frozenset()
    """Parameters whose read and write claim the imaging channel on this backend."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A parameter means the same thing on every backend: a subclass may redeclare
        # one (new static limits, choices, doc) but not change its type or unit.
        inherited = {
            name: param
            for base in cls.__bases__
            if issubclass(base, _Controllable)
            for name, param in base.declared_parameters().items()
        }
        for name, attr in vars(cls).items():
            if isinstance(attr, Parameter) and not isinstance(attr, DeviceParameter):
                raise TypeError(
                    f"{cls.__name__}.{name} is a plain Parameter; a device declares a "
                    f"DeviceParameter, which binds it to the hardware"
                )
            base_param = inherited.get(name)
            if not isinstance(attr, DeviceParameter) or base_param is None:
                continue
            if (attr.type, attr.unit) != (base_param.type, base_param.unit):
                raise TypeError(
                    f"{cls.__name__}.{name} is {attr.type.__name__} in {attr.unit!r}, "
                    f"but is declared {base_param.type.__name__} in "
                    f"{base_param.unit!r}; a backend can't change a parameter's type "
                    f"or unit"
                )
            if base_param.operator_only and not attr.operator_only:
                object.__setattr__(attr, "operator_only", base_param.operator_only)
            if attr.display is None:
                object.__setattr__(attr, "display", base_param.display)
            elif attr.display != base_param.display:
                raise TypeError(
                    f"{cls.__name__}.{name} declares another display than "
                    f"{base_param.display!r}; a backend can't change how a parameter "
                    f"is shown"
                )
        declared = cls.declared_parameters()
        for attr, value in vars(cls).items():
            if not callable(value):
                continue
            for prefix in cls.IMPLEMENTATION_PREFIXES:
                if attr.startswith(prefix) and attr[len(prefix) :] not in declared:
                    raise TypeError(
                        f"{cls.__name__}.{attr} implements '{attr[len(prefix) :]}', "
                        f"which {cls.__name__} does not declare"
                    )
        unknown = set(cls.needs_channel) - set(declared)
        if unknown:
            raise TypeError(f"{cls.__name__}.needs_channel names {sorted(unknown)}")

    def connect(self: _C) -> _C:
        """Bind every parameter this class implements, reading its metadata once.

        A backend calls this after constructing its device. A parameter with no
        ``read_<name>``, or whose ``available_<name>()`` is False, stays absent. A
        required role with no device is an error. Returns the device.
        """
        self.check_roles()
        for name in self.declared_parameters():
            self.bind_implemented(name)
        return self

    def bind_implemented(self, name: str) -> Optional[BoundParameter]:
        """Bind *name* from this class's ``read_<name>`` (and ``write_``/
        ``metadata_``), unless it has none or its ``available_<name>()`` is False.
        Returns the bound parameter, or None. `connect` does this for each declared
        parameter; a backend calls it for one that becomes available afterwards."""
        read = getattr(self, f"read_{name}", None)
        if read is None:
            return None
        available = getattr(self, f"available_{name}", None)
        if available is not None and not available():
            return None
        return self.bind(
            name,
            read=read,
            write=getattr(self, f"write_{name}", None),
            metadata=getattr(self, f"metadata_{name}", None),
            needs_channel=name in self.needs_channel,
        )

    def bind_channel(self, select: Callable[[], Optional[Callable[[], None]]]) -> None:
        """How to make this device the active imaging channel, for needs_channel params.

        ``select`` may return a callable that puts the previous channel back. It runs
        when the read, write or command is done, still under ``imaging_channel``.
        """
        self._select_channel = select

    # -- description ----------------------------------------------------------------

    @property
    def parameters(self) -> Dict[str, BoundParameter]:
        """The parameters this backend bound. A declared one missing here is absent."""
        return dict(self._bound)

    @property
    def roles(self) -> Dict[str, Device]:
        """The devices in this device's roles, by role name. A declared one missing
        here is unfilled."""
        return dict(self._roles)

    @property
    def commands(self) -> Dict[str, CommandInfo]:
        return self._marked("__device_command__")

    @property
    def queries(self) -> Dict[str, CommandInfo]:
        """The methods marked `query`: reads that take arguments and move nothing."""
        return self._marked("__device_query__")

    def _marked(self, mark: str) -> Dict[str, CommandInfo]:
        found = {}
        for name, attr in inspect.getmembers(type(self), inspect.isfunction):
            if not hasattr(attr, mark):
                continue
            available, reason = _availability(getattr(attr, mark), self)
            safety = is_safety_command(self, name)
            halt = self.safety_halt.reason
            if mark == "__device_command__" and halt is not None and not safety:
                available, reason = False, f"Safety Halt: {halt}"
            signature = inspect.signature(attr)
            arguments = list(signature.parameters.values())[1:]  # without self
            found[name] = CommandInfo(
                name=name,
                signature=str(signature.replace(parameters=arguments)),
                available=available,
                doc=inspect.getdoc(attr) or "",
                long=bool(getattr(attr, "__device_long__", False)),
                reason=reason,
                safety=safety,
                label=getattr(attr, "__device_label__", ""),
            )
        return found

    def describe(self) -> Dict[str, Dict[str, Any]]:
        """Plain data for every bound parameter: enough for a UI or a remote proxy."""
        return {name: _describe(p) for name, p in self._bound.items()}

    # -- internals -----------------------------------------------------------------

    @contextmanager
    def claim_channel(self) -> Iterator[None]:
        """Hold the imaging channel with this device selected on it.

        What a ``needs_channel`` parameter does around its read or write, for a command
        whose vendor call needs the channel: claim, select, act, restore, release.
        """
        with self.resources.claim(IMAGING_CHANNEL):
            restore = self.select_channel()
            try:
                yield
            finally:
                if restore is not None:
                    restore()

    @contextmanager
    def _claim(self, param: BoundParameter) -> Iterator[None]:
        if not param.needs_channel:
            yield
            return
        with self.claim_channel():
            yield

    def _claim_write(self, param: BoundParameter) -> ContextManager[None]:
        """The claim a write runs in: a read's, unless a backend needs more."""
        return self._claim(param)

    def select_channel(self) -> Optional[Callable[[], None]]:
        """Make this device the active imaging channel. Backends that share one override it.

        Returns how to put the previous channel back, or None when there is nothing to
        restore.
        """
        if self._select_channel is not None:
            return self._select_channel()
        return None

    @property
    def safety_halt(self) -> SafetyHalt:
        """The instrument's Safety Halt, shared with every device of it."""
        return self.resources.safety_halt

    def _safety_halt_changed(self, _reason: Optional[str]) -> None:
        for param in list(self._bound.values()):
            param.emit_metadata()

    def _dependency_changed(self, name: str) -> None:
        for param in self._bound.values():
            if name in param.spec.depends_on:
                param.refresh_metadata()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} '{self.name}': {sorted(self._bound)}>"


class Device(_Controllable):
    """One piece of hardware: named, with parameters and commands, and a parent."""

    driver: Optional[str] = None
    """The registry name of the driver that built it (``Demo``, ``remote``, a
    plugin's), set when it is built from its configuration entry
    (``fibsem.devices.entries.build_device_entries``). ``None`` for a device built
    by hand."""

    entry_type: Optional[str] = None
    """The ``type`` of the configuration entry it was built from (``beam``,
    ``scan_generator``, a plugin's own), set with `driver`. A device server sends
    both, so a remote copy can be made with the driver's own remote class
    (``DriverEntry.remote_devices``). ``None`` for a device built by hand."""

    def facts(self) -> Dict[str, Any]:
        """What the device says about itself that is neither a parameter nor a
        command, as JSON-ready data: what a remote copy of it needs to answer the
        same questions (the stage's frame, the needle's named positions). The device
        server sends it with the device's description. Nothing by default.
        """
        return {}

    def hardware_check(self, report: Any, level: Any) -> None:
        """This device's steps in the hardware check (``fibsem.tools.hardware_check``),
        recorded on *report* for *level*. By default the ``READ`` step: every
        parameter read and checked against its own limits and choices. A driver adds
        steps for the higher levels by overriding this and calling it first; each
        step goes in ``report.step(...)``, so a failure is recorded and the run goes
        on. A step must put back every setting it changes, and none may move
        anything."""
        from fibsem.tools.hardware_check import check_readings

        check_readings(self, report)

    def disconnect(self) -> None:
        """Close what this device alone holds open: its own controller connection.
        The microscope calls it when it disconnects, in reverse build order.
        Nothing by default.

        A connection several devices share (one controller per address) is not one
        device's to close: its builder registers that with
        `BuildContext.on_disconnect` instead.
        """


class Axis:
    """One axis of a device's position parameter: a view, with no read of its own.

    The parameter's value has the axis as an attribute (``position.t``) and its limits
    are per axis (``position.limits["t"]``). The parameter is looked up on the device
    at each use, so an axis outlives a reconnect that binds the parameter again.
    """

    changed = Signal(float)
    """The axis's new value, when a position read found it moved."""

    def __init__(
        self, device: Device, name: str, unit: str = "", parameter: str = "position"
    ):
        self.device = device
        self.name = name
        self.unit = unit
        self.parameter = parameter

    @property
    def _position(self) -> BoundParameter:
        return getattr(self.device, self.parameter)

    @property
    def limits(self) -> RangeLimit:
        """In SI units, from the position metadata cached at connect."""
        return self._position.limits[self.name]

    @property
    def value(self) -> float:
        """A live read: reads the whole position and returns this axis."""
        return getattr(self._position.get_value(), self.name)

    @property
    def cached(self) -> float:
        """The last known value, with no instrument call."""
        return getattr(self._position.cached, self.name)

    def _position_changed(self, position: Any) -> None:
        value = getattr(position, self.name, None)
        previous = getattr(self._position.previous, self.name, None)
        if value is not None and value != previous:
            self.changed.emit(value)

    def __repr__(self) -> str:
        return f"<Axis {self.name} [{self.unit}] {self.limits}>"


class Axes:
    """A device's axes by name: ``stage.axes.t``, ``stage.axes["t"]``, ``"r" in``."""

    def __init__(self, axes: Dict[str, Axis]):
        self._axes = axes

    def __getattr__(self, name: str) -> Axis:
        try:
            return self.__dict__["_axes"][name]
        except KeyError:
            raise AttributeError(f"there is no '{name}' axis") from None

    def __getitem__(self, name: str) -> Axis:
        return self._axes[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._axes)

    def __contains__(self, name: object) -> bool:
        return name in self._axes

    def __len__(self) -> int:
        return len(self._axes)

    def __repr__(self) -> str:
        return f"<Axes {list(self._axes)}>"


AXIS_UNITS: Dict[str, str] = {"x": "m", "y": "m", "z": "m", "r": "rad", "t": "rad"}
"""Every axis a stage or manipulator position can carry, and its unit."""

UNLIMITED = RangeLimit(min=-math.inf, max=math.inf)
"""The limits a driver gives an axis it has but cannot bound."""


class AxisLimitError(ValueError):
    """A move whose target is outside an axis's limits. Nothing moved."""


def build_axes(device: Device, parameter: str = "position") -> Axes:
    """An axis for each one the driver gives *parameter* limits for.

    Which axes a device has is the driver's to say, by the keys of its per-axis
    limits (``UNLIMITED`` for an axis it has but cannot bound).
    """
    position = getattr(device, parameter)
    limits = position.limits or {}
    axes = {
        name: Axis(device, name, unit, parameter)
        for name, unit in AXIS_UNITS.items()
        if name in limits
    }
    for axis in axes.values():
        position.changed.connect(axis._position_changed)
    return Axes(axes)


def axes_outside_limits(axes: Axes, position: Any) -> List[str]:
    """Each axis of *position* outside its limits, as ``"t=1.2 not in [0, 1]"``.

    Axes that are None on *position*, or that the device does not have, are skipped.
    """
    outside = []
    for name in axes:
        limit = axes[name].limits
        low, high = limit.min, limit.max
        value = getattr(position, name, None)
        if value is not None and not low <= value <= high:
            outside.append(f"{name}={value:g} not in [{low:g}, {high:g}]")
    return outside


def _describe(p: BoundParameter) -> Dict[str, Any]:
    described = {
        "type": p.type.__name__,
        "unit": p.unit,
        "limits": _limits_to_dict(p.limits),
        "choices": list(p.choices) if p.choices is not None else None,
        "settable": p.settable,
    }
    # Why it can't be set now, when it can at other times.
    if p.reason:
        described["reason"] = p.reason
    # How to show it, when the class says: a client with no copy of the class (an
    # agent) shows it the same way.
    display = display_to_dict(p.display)
    if display is not None:
        described["display"] = display
    # Only a fraction of a hardware maximum has these, so only it carries them.
    if p.metadata.native_max is not None:
        described["native_max"] = p.metadata.native_max
        described["native_unit"] = p.metadata.native_unit
    if p.metadata.native_max_by_band is not None:
        described["native_max_by_band"] = band_maxes_to_wire(
            p.metadata.native_max_by_band
        )
    return described


def _limits_to_dict(limits: Optional[Limits]) -> Any:
    if isinstance(limits, RangeLimit):
        return limits.to_dict()
    if isinstance(limits, Mapping):
        return {name: limit.to_dict() for name, limit in limits.items()}
    return None


def _coerce(type_: type, value: Any, label: str) -> Any:
    if isinstance(value, bool) and type_ is not bool:
        raise TypeError(f"{label} takes {type_.__name__}, not bool")
    if type_ is float and isinstance(value, (int, float)):
        return float(value)
    if type_ is int and isinstance(value, int):
        return value
    # a resolution read from YAML or JSON arrives as a list
    if type_ is tuple and isinstance(value, list):
        return tuple(value)
    if isinstance(value, type_):
        return value
    raise TypeError(f"{label} takes {type_.__name__}, not {type(value).__name__}")


def _match_choice(value: Any, choices: Sequence[Any], label: str) -> Any:
    for choice in choices:
        if isinstance(value, float) and isinstance(choice, (int, float)):
            if math.isclose(value, choice, rel_tol=1e-6):
                return type(value)(choice)
        elif value == choice:
            return choice
    raise ValueError(f"{label}: {value!r} is not one of {list(choices)}")


def _numeric_choices(choices: Optional[Sequence[Any]]) -> list:
    return [
        c
        for c in (choices or ())
        if isinstance(c, (int, float)) and not isinstance(c, bool)
    ]


# A stage or manipulator readback jitters below this; a move this small is not a move.
POSITION_TOLERANCE = 1e-6


def _same(a: Any, b: Any) -> bool:
    try:
        if a == b:
            return True
    except Exception:
        return a is b
    if isinstance(a, FibsemAxesPosition) and type(a) is type(b):
        return _same_position(a, b)
    return False


def _same_position(a: FibsemAxesPosition, b: FibsemAxesPosition) -> bool:
    """Whether two positions are within POSITION_TOLERANCE on every axis, angles
    wrapped. An axis None on both sides is the same; None on one side is not."""
    if getattr(a, "coordinate_system", None) != getattr(b, "coordinate_system", None):
        return False
    for axis, difference in a.axis_differences(b).items():
        if difference is None:
            if (getattr(a, axis) is None) != (getattr(b, axis) is None):
                return False
        elif difference >= POSITION_TOLERANCE:
            return False
    return True
