# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
import inspect
import logging
import numbers
from typing import Any
from collections.abc import Sequence, Set

import numpy

from .._exceptions import ConfigurationError, ConfigurationKeyError
from .._text import enumeration, plural
from .._utils.parse import find_variables


class Configuration:
    CACHE_ATTRS = None
    # CACHE_ATTRS entries are omitted from _cache_form_() when they equal the value given here. This allows adding a new field without invalidating caches built before it existed; i.e., an entry records what the absence of the key meant when those caches were built.
    # Upstream defaults: when a wrapped function (e.g., in MNE) announces a default change, make the parameter explicit before that change is released: add it to the signature with the old value, and add the old value to CACHE_DEFAULTS. Adopting the new default later then only changes the Configuration signature.
    CACHE_DEFAULTS = {}
    name = None

    def _cache_form_(self) -> dict[str, Any]:
        """Return the serialized semantic definition of this configuration.

        This method is the base ``Configuration`` contract for turning a
        configuration object into plain Python data. In the experiment graph,
        the returned mapping is used as the stable definition for:

        - cache fingerprints and manifests via
          :meth:`eelbrain._experiment.derivative_cache.DerivativeRegistry.canonicalize`
        - explicit derivative ``definitions`` payloads, i.e. serialized
          configuration definitions for epoch, test, parcellation, raw-pipe,
          and inverse-solution fingerprints

        New subclasses should usually implement this by declaring
        :attr:`CACHE_ATTRS`, a tuple of attribute names that fully describes the
        configuration's semantic definition. The base implementation then
        returns ``{name: getattr(self, name) for name in self.CACHE_ATTRS}``.

        Include in :attr:`CACHE_ATTRS` only deterministic definition fields that
        should affect cache identity. Do not include runtime or
        graph-dependent fields that are cached later, such as bound names or
        other dependent parameters populated by configuration-family-specific
        resolution hooks.

        Returns
        -------
        dict
            Plain Python mapping describing the configuration's semantic
            definition.
        """
        if self.CACHE_ATTRS is None:
            raise NotImplementedError(f"{self.__class__.__name__}.CACHE_ATTRS")
        keys = set(self.CACHE_ATTRS).union(self.CACHE_DEFAULTS)
        out = {key: getattr(self, key) for key in keys}
        out['type'] = self.__class__.__name__
        for key, value in self.CACHE_DEFAULTS.items():
            if out[key] == value:
                del out[key]
        return out

    def _store_name(self, name: str) -> None:
        """Store the bound name for diagnostics and runtime convenience."""
        self.name = name

    def _repr_args(self):
        args = []
        for name, param in inspect.signature(self.__class__).parameters.items():
            value = getattr(self, name, param.default)  # a parameter that is consumed by __init__ is not stored
            if param.default is param.empty:
                args.append(repr(value))
            else:
                try:
                    if value == param.default:
                        continue
                except (TypeError, ValueError, AttributeError):  # e.g., mne.channels.DigMontage and array-valued attributes raise on comparison
                    pass
                args.append(f'{name}={value!r}')
        return args

    def __repr__(self):
        return f"{self.__class__.__name__}({', '.join(self._repr_args())})"


class ConfigurationDict(dict):
    """Mapping of names to configurations with informative missing-key errors.

    Parameters
    ----------
    kind
        Singular description of the configuration kind, used in the error
        message when a key is missing (e.g. ``'predictor'``).
    ...
        Items, as for :class:`dict`.
    """

    def __init__(self, kind: str, *args, **kwargs):
        self._kind = kind
        super().__init__(*args, **kwargs)

    def __missing__(self, key):
        raise ConfigurationKeyError(key, self._kind, self)

    def __reduce__(self):  # keep pickle / copy.deepcopy working with the custom __init__
        return (self.__class__, (self._kind, dict(self)))


# Names become components of cache/derivative file paths and of dependency-node
# identifiers (e.g. 'raw@{name}'). Forbid the characters that would corrupt that
# structure: whitespace, the '@' and ':' node-name separators, and path separators.
_FORBIDDEN_NAME_CHARS = frozenset(' \t@:/\\')


def name_ok(key: str, allow_empty: bool) -> bool:
    if not isinstance(key, str):
        return False
    elif not key:
        return allow_empty
    elif key in ('.', '..'):  # unsafe as path components
        return False
    return not _FORBIDDEN_NAME_CHARS.intersection(key)


def check_names(keys, attribute, allow_empty: bool):
    invalid = [key for key in keys if not name_ok(key, allow_empty)]
    if invalid:
        raise ConfigurationError(f"Invalid {plural('name', len(invalid))} for {attribute}: {enumeration(invalid)}. Names can not contain whitespace or any of the characters '@', ':', '/' and '\\'.")


def compound(items):
    out = ''
    for item in items:
        if item == '*':
            if not out.endswith('*'):
                out += '*'
        elif item:
            if out and not out.endswith('*'):
                out += '_'
            out += item
    return out


def dict_change(
        old: dict[str, Any],
        new: dict[str, Any],
):
    "Readable representation of dict change"
    lines = []
    keys = set(new)
    keys.update(old)
    for key in sorted(keys):
        if key not in new:
            lines.append(f"{key}: {old[key]!r} -> key removed")
        elif key not in old:
            lines.append(f"{key}: new key -> {new[key]!r}")
        elif new[key] != old[key]:
            lines.append(f"{key}: {old[key]!r} -> {new[key]!r}")
    return lines


def log_dict_change(
        log: logging.Logger,
        kind: str,
        name: str,
        old: dict[str, Any] | None,
        new: dict[str, Any] | None,
):
    if new is None:
        log.warning("  %s %s removed", kind, name)
    elif old is None:
        log.info("  %s %s added", kind, name)
    else:
        log.warning("  %s %s changed:", kind, name)
        for line in dict_change(old, new):
            log.warning("    %s", line)


def log_list_change(log, kind, name, old, new):
    log.warning("  %s %s changed:", kind, name)
    removed = tuple(v for v in old if v not in new)
    if removed:
        log.warning("    Members removed: %s", ', '.join(map(str, removed)))
    added = tuple(v for v in new if v not in old)
    if added:
        log.warning("    Members added: %s", ', '.join(map(str, added)))


def find_epoch_vars(params):
    "Find variables used in a primary epoch definition"
    out = set()
    if params.get('sel'):
        out.update(find_variables(params['sel']))
    if 'trigger_shift' in params and isinstance(params['trigger_shift'], str):
        out.add(params['trigger_shift'])
    if 'post_baseline_trigger_shift' in params:
        out.add(params['post_baseline_trigger_shift'])
    return out


def find_epochs_vars(epochs):
    "Find variables used in all epochs"
    todo = list(epochs)
    out = {}
    while todo:
        for e in tuple(todo):
            p = epochs[e]
            if 'sel_epoch' in p:
                if p['sel_epoch'] in out:
                    out[e] = find_epoch_vars(p)
                    out[e].update(out[p['sel_epoch']])
                    todo.remove(e)
            elif 'sub_epochs' in p:
                if all(se in out for se in p['sub_epochs']):
                    out[e] = find_epoch_vars(p)
                    for se in p['sub_epochs']:
                        out[e].update(out[se])
                    todo.remove(e)
            elif 'collect' in p:
                if all(se in out for se in p['collect']):
                    out[e] = find_epoch_vars(p)
                    for se in p['collect']:
                        out[e].update(out[se])
                    todo.remove(e)
            else:
                out[e] = find_epoch_vars(p)
                todo.remove(e)
    return out


def find_dependent_epochs(epoch, epochs):
    "Find all epochs whose definition depends on epoch"
    todo = set(epochs).difference(epoch)
    out = [epoch]
    while todo:
        last_len = len(todo)
        for e in tuple(todo):
            p = epochs[e]
            if 'sel_epoch' in p:
                if p['sel_epoch'] in out:
                    out.append(e)
                    todo.remove(e)
            elif 'sub_epochs' in p:
                if any(se in out for se in p['sub_epochs']):
                    out.append(e)
                    todo.remove(e)
            elif 'collect' in p:
                if any(se in out for se in p['collect']):
                    out.append(e)
                    todo.remove(e)
            else:
                todo.remove(e)
        if len(todo) == last_len:
            break
    return out[1:]


def typed_arg(
        arg: Any,
        type_: type,
        secondary_type: type | None = None,
        allow_none: bool = False,
) -> Any:
    """Coerce a configuration argument to its target type.

    Parameters
    ----------
    arg
        The argument value to coerce.
    type_
        Target type; ``arg`` is coerced with ``type_(arg)``.
    secondary_type
        Alternative type that is passed through without coercion (e.g. ``str``
        for arguments that accept a value or an expression).
    allow_none
        Pass through ``None`` (for optional arguments); by default, ``None``
        raises a :exc:`TypeError`.
    """
    if secondary_type is not None and isinstance(arg, secondary_type):
        return arg
    elif arg is None:
        if allow_none:
            return None
        raise TypeError(f"Expected {type_.__name__}, got None")
    else:
        return type_(arg)


def sequence_arg(
        name: str,
        arg: Any,
        item_type: type = str,
        allow_none: bool = True,
        sequence_type: type = tuple,
):
    """Normalize a configuration argument that can be one item or several items.

    Parameters
    ----------
    name
        Name of the argument (for the error message).
    arg
        The argument value: a single item, or a sequence or set of items.
    item_type
        Required type of the items. With ``float``, any real number other than
        :class:`bool` is accepted (also in a :class:`numpy.ndarray`) and
        converted to :class:`float`, so that equivalent values share one cache form.
    allow_none
        Pass through ``None`` (for optional arguments).
    sequence_type
        Type of the returned collection.
    """
    if arg is None and allow_none:
        return None
    is_float = item_type is float
    if is_float:
        valid_type = numbers.Real
        if isinstance(arg, numpy.ndarray):
            arg = arg.tolist()
    else:
        valid_type = item_type
    if isinstance(arg, valid_type):
        items = [arg]
    else:
        items = arg
    if not isinstance(items, (Sequence, Set)) or not all(isinstance(item, valid_type) and not (is_float and isinstance(item, bool)) for item in items):
        raise TypeError(f"{name}={arg!r}: expected sequence or set of {item_type.__name__}")
    if isinstance(items, Set):
        items = sorted(items)  # a stable order
    if is_float:
        items = [float(item) for item in items]
    return sequence_type(items)
