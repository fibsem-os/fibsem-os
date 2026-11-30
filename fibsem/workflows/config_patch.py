"""Apply dotted-path patches to typed config objects.

The write half of the config documents: a patch is ``{"a.b.c": value, ...}``
against the live dataclass tree a read served. Deliberately a *patch*, never a
document replace — a replace round-trips a possibly-stale read and silently
reverts concurrent edits, while a patch names its intent, validates per field,
and reads legibly in the event stream.

Rules, all enforced here so every caller (per-item now, protocol-level next)
refuses identically:

- Every path segment must already exist: dataclass field, dict key, or list
  index. A patch edits values; it never creates structure.
- The leaf must be a value, not a section — patching ``milling`` wholesale is
  refused; patch the fields inside it. A field declared as a list of
  dataclasses (a task's ``channel_settings``) is a value: it is set whole, each
  entry as its saved dict, read through the codec.
- The new value must match the old one's type (bool for bool, number for
  number, string for string, an enum member's name for an enum). A ``None``
  field takes the type its annotation declares (``Optional[X]`` is an ``X``,
  read through the codec, so a rectangle is given as its saved dict); one with
  no such annotation is refused, as its type cannot be inferred.
- A path follows the saved shape. Where a value saves its fields under a key of
  its own (a milling stage's strategy config, under ``config``), that key
  names the value itself.
- Where the enclosing dataclass declares ``limits`` for the field (in SI,
  the limits the GUI's forms clamp by), the value must be within them —
  otherwise the server stores a number the form then displays differently.
- A field whose ``Parameter`` says ``not_used`` (nothing reads it yet) is
  refused with why, rather than stored to do nothing; so is anything inside one.
- All-or-nothing: every entry is resolved and validated before anything is
  set, so a failing entry leaves the config untouched.

Qt-free; the GUI-thread caller owns marshalling.
"""

import logging
import types
import typing
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from psygnal import EmitLoopError

from fibsem.structures.params import field_specs

logger = logging.getLogger(__name__)

__all__ = ["PatchError", "apply_patch", "check_patch"]


class PatchError(ValueError):
    """One patch entry could not be applied; ``path`` names the entry."""

    def __init__(self, path: str, message: str):
        self.path = path
        super().__init__(message)


def apply_patch(
    root: Any,
    patch: Dict[str, Any],
    none_types: Optional[Dict[str, type]] = None,
) -> List[Tuple[str, Any, Any]]:
    """Validate every entry against the live object, then apply them all.

    Returns ``[(path, old, new), ...]`` in patch order. Raises
    :class:`PatchError` before anything is set if any entry is invalid.

    ``none_types`` declares the type of fields that may legitimately hold
    ``None`` (e.g. an unset milling angle): a ``None`` leaf is otherwise
    refused, because its type cannot be inferred from the value it holds.
    """
    resolved = [
        _resolve(root, path, value, (none_types or {}).get(path))
        for path, value in patch.items()
    ]
    changes: List[Tuple[str, Any, Any]] = []
    for setter, path, old, new in resolved:
        setter(new)
        changes.append((path, old, new))
    return changes


def check_patch(
    root: Any,
    patch: Dict[str, Any],
    none_types: Optional[Dict[str, type]] = None,
) -> None:
    """Validate every entry as :func:`apply_patch` would, setting nothing:
    raises the same :class:`PatchError`."""
    for path, value in patch.items():
        _resolve(root, path, value, (none_types or {}).get(path))


def _resolve(root: Any, path: str, value: Any, none_type: Optional[type] = None):
    parts = path.split(".")
    if not all(parts):
        raise PatchError(path, f"malformed path {path!r}")
    obj = root
    for part in parts[:-1]:
        obj = _child(obj, part, path)
    leaf = parts[-1]
    old = _child(obj, leaf, path)
    listed = _listed_type(obj, leaf) if isinstance(old, list) else None
    if listed is None and (isinstance(old, (dict, list)) or is_dataclass(old)):
        raise PatchError(
            path,
            f"{path!r} names a section, not a value; patch the fields inside it.",
        )
    if old is None and none_type is None:
        none_type = _annotated_type(obj, leaf)
    if listed is not None:
        new = _decode(listed, value, path)  # a list of values, set whole
    elif old is None and none_type in (bool, int, float, str):
        old_for_coerce = none_type()  # a stand-in of the declared type
        new = _coerce(old_for_coerce, value, path)
    elif old is None and none_type is not None:
        new = _decode(none_type, value, path)
    elif type(old) is int and _declared_type(obj, leaf) is float:
        new = _coerce(float(old), value, path)  # a float field holding a whole number
    else:
        new = _coerce(old, value, path)
    _check_bounds(obj, leaf, new, path)

    def setter(coerced: Any, obj=obj, leaf=leaf) -> None:
        if isinstance(obj, dict):
            obj[leaf] = coerced
        elif isinstance(obj, list):
            obj[int(leaf)] = coerced
        else:
            try:
                setattr(obj, leaf, coerced)
            except EmitLoopError:
                # The value is set; a listener (a view) failed on the change.
                # That is the view's fault, not a reason to fail the edit.
                logger.exception("a listener failed on the change to %r", path)

    return setter, path, old, new


def _declared_type(obj: Any, leaf: str) -> Any:
    """The annotation of *obj*'s field *leaf*; None when *obj* is no dataclass."""
    if not is_dataclass(obj):
        return None
    try:
        return typing.get_type_hints(type(obj)).get(leaf)
    except Exception:  # an annotation naming a type-checking-only import
        return None


def _listed_type(obj: Any, leaf: str) -> Optional[Any]:
    """``List[X]`` when *obj*'s field *leaf* declares a list of dataclasses: a
    list of values (a task's channels) rather than a section. None otherwise."""
    hint = _declared_type(obj, leaf)
    if typing.get_origin(hint) is not list:
        return None
    (item,) = typing.get_args(hint) or (None,)
    return hint if is_dataclass(item) else None


def _annotated_type(obj: Any, leaf: str) -> Optional[type]:
    """The type *obj*'s field *leaf* holds when set: ``X`` for ``Optional[X]``.
    None when *obj* is no dataclass or the annotation says nothing narrower."""
    hint = _declared_type(obj, leaf)
    if typing.get_origin(hint) not in (Union, types.UnionType):
        return None
    args = [a for a in typing.get_args(hint) if a is not type(None)]
    return args[0] if len(args) == 1 else None


def _decode(type_: type, value: Any, path: str) -> Any:
    """*value* as a *type_*, read as a saved file would be."""
    from fibsem.codec import decode

    try:
        return decode(type_, value)
    except (TypeError, ValueError) as e:
        listed = typing.get_args(type_) if typing.get_origin(type_) is list else ()
        what = (
            f"list of {listed[0].__name__}"
            if listed
            else getattr(type_, "__name__", type_)
        )
        raise PatchError(path, f"{value!r} is not a {what}: {e}") from e


def _child(obj: Any, part: str, path: str) -> Any:
    if isinstance(obj, dict):
        if part not in obj:
            raise PatchError(
                path,
                f"{part!r} not found under {path!r}; "
                f"known keys: {sorted(map(str, obj.keys()))}",
            )
        return obj[part]
    if isinstance(obj, list):
        if not part.lstrip("-").isdigit():
            raise PatchError(path, f"{part!r} is not a list index in {path!r}")
        index = int(part)
        if not (0 <= index < len(obj)):
            raise PatchError(
                path, f"index {index} out of range (0..{len(obj) - 1}) in {path!r}"
            )
        return obj[index]
    if is_dataclass(obj):
        names = {f.name for f in dataclass_fields(obj)}
        if part not in names and part == getattr(type(obj), "SAVED_UNDER", None):
            return obj  # the key the value's fields are saved under
        if part not in names:
            raise PatchError(
                path,
                f"{part!r} is not a field of {type(obj).__name__} in {path!r}; "
                f"fields: {sorted(names)}",
            )
        not_used = field_specs(type(obj))[part].not_used
        if not_used:
            raise PatchError(path, f"{part!r} is not used: {not_used}")
        return getattr(obj, part)
    raise PatchError(
        path, f"cannot descend into {type(obj).__name__} at {part!r} in {path!r}"
    )


def _coerce(old: Any, value: Any, path: str) -> Any:
    if isinstance(old, Enum):
        members = type(old).__members__
        if isinstance(value, str) and value in members:
            return members[value]
        try:
            return type(old)(value)
        except (KeyError, ValueError) as exc:
            raise PatchError(
                path,
                f"{value!r} is not a {type(old).__name__}; one of: {sorted(members)}",
            ) from exc
    if isinstance(old, bool):
        if not isinstance(value, bool):
            raise PatchError(path, f"{path!r} is a boolean; got {value!r}")
        return value
    if isinstance(old, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PatchError(path, f"{path!r} is a number; got {value!r}")
        return float(value)
    if isinstance(old, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise PatchError(path, f"{path!r} is an integer; got {value!r}")
        return value
    if isinstance(old, str):
        if not isinstance(value, str):
            raise PatchError(path, f"{path!r} is a string; got {value!r}")
        return value
    if old is None:
        raise PatchError(
            path, f"{path!r} is unset; its type cannot be inferred from None."
        )
    raise PatchError(
        path, f"{path!r} holds a {type(old).__name__}, which patches cannot edit."
    )


def _check_bounds(obj: Any, leaf: str, value: Any, path: str) -> None:
    if not is_dataclass(obj) or not isinstance(value, (int, float)):
        return
    if leaf not in {f.name for f in dataclass_fields(obj)}:
        return
    spec = field_specs(type(obj))[leaf]
    limits = spec.limits
    if limits is None:
        return
    # SI, as the value is stored and as the field declares its limits
    unit = f" {spec.unit}" if spec.unit else ""
    if value < limits.min:
        raise PatchError(
            path,
            f"{value!r}{unit} is below the minimum {limits.min!r}{unit} for {path!r}.",
        )
    if value > limits.max:
        raise PatchError(
            path,
            f"{value!r}{unit} is above the maximum {limits.max!r}{unit} for {path!r}.",
        )
