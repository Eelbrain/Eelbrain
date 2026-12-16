"""Derivative-oriented cache primitives for :mod:`eelbrain._experiment`.

The goal of this module is providing a general interface for building
branching data analysis pipelines that allow caching intermediate results at
each processing step.

The cache is organized around a graph of registered dependency nodes.

- :class:`Input` declares one source node in the dependency graph.
- :class:`Derivative` declares one computed node in the dependency graph.
- :class:`Request` binds one node to specific analysis parameters given in a
  global pipeline state and local options.
- :class:`DerivativeRegistry` resolves dependencies and validates cached
  artifacts via sidecar manifests.

Within that framework:

- A derivative is *keyed* by the subset of pipeline state that selects which
  artifact it represents (such as subject, preprocessing applied, ...) and
  relevant analysis options that affect building of the artifact.
- A derivative is *built* by computing that artifact from the current pipeline
  state and options.
- A derivative is *serialized* by saving the in-memory result to disk and
  loading it back later.
- A derivative is *fingerprinted* by recording the normalized settings and
  inputs that determine whether a cached artifact is still valid.

Manifests store the derivative fingerprint plus dependency fingerprints, so a
cache hit is valid when the artifact, its normalized key, and its dependency
graph still match the current pipeline configuration (see
:class:`ArtifactManifest` for the structure).

Dependency edges are validated for key-field coverage (see
:meth:`DerivativeRegistry._check_edge_key_coverage`): when a dependency's output
is sensitive to a state field, the depending node must either key on that field
too, or pin it on the edge (the way aggregation over a field is expressed).
Otherwise the parent would silently share one cache slot across different values
of that field.

Artifacts inside ``cache-dir`` keep sidecar manifests and can be rebuilt
automatically when they go stale. Artifacts stored elsewhere are treated as
user-managed outputs: their manifests are mirrored under the owning
derivative's node directory in the cache (e.g. an ICA at
``derivatives/mne/sub-01/...`` → ``cache-dir/<node-name>/sub-01/...``) and they
are not overwritten without an explicit opt-in from the caller.

Garbage collection
------------------

Stale artifacts left behind by changed definitions or removed nodes are found
and removed by :mod:`.garbage_collection`; the entry points are
:meth:`DerivativeRegistry.scan_cache` and
:meth:`~eelbrain._experiment.derivative_cache.garbage_collection.GCReport.collect`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from functools import cached_property
import hashlib
import json
import logging
from pathlib import Path
import pickle
import re
import time
import tomllib
import traceback
from typing import Any, Generic, TYPE_CHECKING, TypeVar
from uuid import uuid4
import warnings

import mne
import numpy as np

from ..._data_obj import Factor, Interaction, NDVar, Var
from ..._utils import user_activity
from ..logging import CacheInvalidation, diff_invalidation, find_difference
from ..pathing import CACHE_DIR, DERIV_DIR, LOG_DIR
from .dependency_tree import DependencyTree, DependencyTreeNode

if TYPE_CHECKING:
    from .garbage_collection import GCReport
    from .job import Job, JobProvenance

T = TypeVar('T')
MANIFEST_SUFFIX = '.manifest.json'
MANIFEST_SCHEMA_VERSION = 2
DEFAULT_CACHE_LABEL = 'artifact'
MAX_CACHE_LABEL_LEN = 96
# Characters that are illegal in path components on Windows (plus control chars).
# They are replaced with '-' rather than deleted so that semantically meaningful
# operators in labels (e.g. the '>' in a test named 'a>v') leave operands separated
# in the readable slug instead of being silently merged ('a>v' -> 'a-v', not 'av').
CACHE_PATH_UNSAFE = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')
CACHE_PATH_UNSAFE_REPLACEMENT = '-'
# Hash prefix length for artifact path components (hex chars, i.e. 64 bits).
# Collisions at the path level are handled gracefully by the disambiguation sidecar
CACHE_KEY_HASH_LEN = 16
CACHE_DISAMBIGUATION_SUFFIX = '.disambiguation.json'
ALLOW_PROTECTED_OVERWRITE = 'allow_protected_overwrite'

# Sentinel for undeclared key_fields
UNSET: Any = object()


def _toml_string(value: str) -> str:
    """Write a TOML basic string; JSON string escaping is compatible here."""
    return json.dumps(value, ensure_ascii=False)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` via a temporary file so an interrupted write cannot leave a partial file."""
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(text)
    tmp_path.replace(path)


# Warning log entries: ``item``, ``category`` and ``message`` are required; ``state`` (JSON of the key-field state), ``location`` (``file:line`` the warning was attributed to) and ``stack`` (one line per frame) are optional
_WARNING_LOG_STRINGS = ('item', 'category', 'message', 'state', 'location')


def _read_warning_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError:
        return []
    entries = data.get('warning', [])
    warnings_ = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        warning = {key: entry[key] for key in _WARNING_LOG_STRINGS if isinstance(entry.get(key), str)}
        if not all(key in warning for key in ('item', 'category', 'message')):
            continue
        stack = entry.get('stack')
        if isinstance(stack, list) and all(isinstance(line, str) for line in stack):
            warning['stack'] = stack
        warnings_.append(warning)
    return warnings_


def _write_warning_log(path: Path, header: str, warnings_: list[dict[str, Any]]) -> None:
    lines = [
        'version = 1',
        f'header = {_toml_string(header.rstrip())}',
        '',
    ]
    for warning in warnings_:
        lines.append('[[warning]]')
        lines.extend(f'{key} = {_toml_string(warning[key])}' for key in _WARNING_LOG_STRINGS if key in warning)
        if 'stack' in warning:
            lines.append('stack = [')
            lines.extend(f'    {_toml_string(line)},' for line in warning['stack'])
            lines.append(']')
        lines.append('')
    path.write_text('\n'.join(lines))


class CachePolicy(str, Enum):
    """Whether artifacts for a derivative persist to the cache.

    REQUIRED
        The artifact is always written to and read from disk.
    EXTERNAL
        The artifact lives outside ``cache-dir`` and is not owned by the cache:
        the pipeline may write it, but so may the user or an external tool
        (e.g. an ICA file that may carry manual component selections). The
        cache only mirrors a provenance manifest for it and never replaces the
        artifact automatically.
    NEVER
        Caching is permanently disabled: the derivative has no artifact path
        or manifest and is rebuilt on every request. Set by
        :class:`UncachedDerivative` subclasses, or at registration time for
        derivatives configured as uncached (e.g. ``Pipeline.cache_inv``).
    """

    REQUIRED = 'required'
    EXTERNAL = 'external'
    NEVER = 'never'


@dataclass
class ArtifactManifest:
    """Sidecar metadata used to validate one cached artifact.

    The two parts that determine validity are:

    ``fingerprint``
        The fingerprint of the node itself (:meth:`DependencyNode.fingerprint`),
        i.e., its own parameters.
    ``dependencies``
        One *dependency entry* for each dependency edge, keyed by the edge
        label (:attr:`Dependency.label`).

    A dependency entry is what the node recorded about one dependency when the
    artifact was built (see :meth:`Request.describe_dependency`):

    ``name``
        The name of the node the edge points to.
    ``fingerprint``
        The full fingerprint of the dependency
        (:meth:`DependencyNode.dependency_fingerprint`).
    ``quick_fingerprint``
        Its cheap fingerprint, when the node has one
        (:meth:`DependencyNode.dependency_fingerprint_quick`); while it is
        unchanged, the full fingerprint and the sub-dependencies are not
        recomputed.
    ``dependencies``
        The dependency entries of the dependency itself, recursively.
    ``view``
        The view of the dependency that is used, if any.
    ``key``, ``manifest``
        For a cached dependency, its cache key and the path of its own
        manifest.

    A stored manifest is migrated to the current schema when it is read, with
    hooks that differ in what they receive:
    :meth:`DependencyNode.normalize_stored_fingerprint` (a fingerprint of the
    node, in its own manifest or in an entry of a dependent),
    :meth:`DependencyNode.normalize_stored_dependencies` (all the entries of
    the node), and :meth:`DependencyNode.normalize_stored_dependency_entry`
    (one entry about the node, in the manifest of any dependent).
    """

    schema_version: int
    derivative: str
    derivative_version: int
    key: dict[str, Any]
    fingerprint: dict[str, Any]
    dependencies: dict[str, Any]
    cache_policy: str
    software: dict[str, str]
    artifact_metadata: dict[str, Any] = field(default_factory=dict)
    # Canonical (state, options) that reproduce this request through
    # DerivativeRegistry.resolve(), enabling offline revalidation (garbage
    # collection). None (as opposed to {}) means the manifest predates these
    # fields and cannot be revalidated offline. Not compared by
    # compare_manifests, so adding them does not invalidate existing caches.
    resolve_state: dict[str, str] | None = None
    resolve_options: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactManifest:
        # Unknown keys from newer schema versions are silently dropped so that
        # manifests written by a newer Eelbrain can still be read by an older
        # one. Structural validity (schema_version) is checked at the call site.
        allowed = {field_.name for field_ in fields(cls)}
        filtered = {key: value for key, value in data.items() if key in allowed}
        return cls(**filtered)


class ProtectedArtifactError(RuntimeError):
    """Refuse to replace a stale user-managed artifact automatically."""

    def __init__(
            self,
            derivative: str,
            path: Path,
            message: str | None = None,
            instructions: str | None = None,
            reason: str | None = None,
    ):
        self.derivative = derivative
        self.path = str(path)
        self.message = message
        self.instructions = instructions
        self.reason = reason
        text = message or (
            f"Existing artifact for derivative {derivative!r} at {self.path!r} does not match "
            "the current settings and was not replaced automatically."
        )
        if instructions:
            text += f" {instructions}"
        super().__init__(text)


class UnverifiableArtifactError(RuntimeError):
    """An artifact's validity can not be determined without building something.

    Raised by node hooks (such as :meth:`DependencyNode.dependency_fingerprint_override`)
    during read-only validation when the answer would require building a
    dependency; :meth:`DerivativeRegistry.scan_cache` then keeps the artifact
    as unverifiable.
    """


class JobInputsChangedError(RuntimeError):
    """Refuse to compute a job whose inputs moved while its data was being loaded.

    A job carries data read during :meth:`DependencyNode.make_job`, so inputs
    that change during that load would leave the job holding data the manifest
    does not describe. Nothing is protected here and nothing expensive has been
    computed yet -- the job is simply not worth computing, and re-requesting it
    reads the current data.
    """

    def __init__(
            self,
            node: str,
            field: str | None = None,
            old: Any = None,
            new: Any = None,
    ):
        self.node = node
        self.field = field
        detail = f" ({field}: {old!r} -> {new!r})" if field is not None else ""
        super().__init__(f"Inputs for {node!r} changed while its data was being loaded{detail}. The job would compute an artifact from data that is already out of date, so it was not created; request it again to compute from the current data.")


def _cache_key_json(key: dict[str, Any]) -> str:
    return json.dumps(key, sort_keys=True, separators=(',', ':'), default=str)


def _full_cache_key_digest(key: dict[str, Any]) -> str:
    return hashlib.sha1(_cache_key_json(key).encode()).hexdigest()


@dataclass(frozen=True)
class OptionSpec:
    """Declared specification for one node option.

    Use as a value in :attr:`DependencyNode.key_options` /
    :attr:`DependencyNode.view_options` in place of a plain default to
    normalize and validate the option value when a request is resolved. This
    happens before the cache key is computed, so equivalent spellings share
    one cached artifact and invalid values fail before build. An
    :class:`OptionSpec` only sees its own option; a constraint spanning several
    options belongs in :meth:`DependencyNode.validate_options`.

    The declared ``default`` itself is exempt from normalization and
    validation (checked by identity), so a ``None`` placeholder default does
    not need to satisfy ``type`` or ``literal``.

    Parameters
    ----------
    default
        Value used when the caller does not set the option.
    type
        Required type (or types) for the value. Booleans only match an
        explicit ``bool`` declaration, never ``int``, so an option declared as
        ``bool`` rejects ``1`` even though ``1 == True``.
    literal
        Exact allowed values. Matching is type-strict, so ``True`` in
        ``literal`` does not admit ``1``.
    normalize
        Called as ``normalize(value)`` before validation; the return
        value replaces the option value for the whole request (key,
        fingerprint, and build all see the normalized value). Runs for every
        non-default value, including values that already have ``type``, so it
        can canonicalize typed values. Must be idempotent, since child
        requests are normalized again when they are resolved.
    """

    default: Any
    type: type | tuple[type, ...] | None = None
    literal: tuple[Any, ...] | None = None
    normalize: Callable[[Any], Any] | None = None

    def validated(self, ctx: Request, name: str, value: Any) -> Any:
        """Normalize and validate one option value for ``ctx``."""
        if value is None and self.default is None:
            return value
        elif self.normalize:
            value = self.normalize(value)
            if self.type:
                assert isinstance(value, self.type)
            return value
        elif self.type and isinstance(value, self.type):
            return value
        elif self.type:
            if not isinstance(self.type, tuple):
                return self.type(value)
            # bool subclasses int; require an explicit bool declaration so that 1 does not pass as True
            valid = bool in self.type if isinstance(value, bool) else isinstance(value, self.type)
            if not valid:
                expected = ' | '.join(t.__name__ for t in self.type)
                raise TypeError(f"{ctx.node.name!r} option {name}={value!r}: expected {expected}, got {type(value).__name__}")
        elif self.literal is not None:
            if not any(value is allowed or (type(value) is type(allowed) and value == allowed) for allowed in self.literal):
                raise ValueError(f"{ctx.node.name!r} option {name}={value!r}: must be one of {self.literal}")
        return value


def _option_default(spec: Any) -> Any:
    """Default value of one ``key_options`` / ``view_options`` entry (plain default or :class:`OptionSpec`)."""
    return spec.default if isinstance(spec, OptionSpec) else spec


def _cache_entity_dir(key: dict[str, Any]) -> Path:
    """Directory grouping cache artifacts by BIDS subject/session entities.

    Per-subject derivatives are grouped under ``sub-<subject>/ses-<session>``
    (session omitted when absent), giving a browsable, BIDS-like layout and
    natural directory fan-out per subject. Group-level derivatives, which do not
    key on a subject, are grouped under ``group``.

    Parameters
    ----------
    key
        Canonical derivative key (see :meth:`Request.key`); subject and session
        are read from it so that grouping honors the node's actual identity
        fields rather than incidental pipeline state.
    """
    subject = key.get('subject')
    if subject in (None, ''):
        return Path('group')
    parts = [f'sub-{subject}']
    session = key.get('session')
    if session not in (None, ''):
        parts.append(f'ses-{session}')
    return Path(*(CACHE_PATH_UNSAFE.sub(CACHE_PATH_UNSAFE_REPLACEMENT, part) for part in parts))


def _cache_disambiguation_path(path: Path) -> Path:
    return Path(f"{path}{CACHE_DISAMBIGUATION_SUFFIX}")


def _disambiguated_cache_artifact_path(path: Path, suffix: str) -> Path:
    if path.suffix:
        return path.with_name(f"{path.stem}{suffix}{path.suffix}")
    return path.with_name(f"{path.name}{suffix}")


@dataclass(frozen=True)
class Dependency:
    """One edge in the derivative graph.

    Parameters
    ----------
    name
        Registered node name for the dependency. This can refer to either a
        registered :class:`Derivative` or a registered :class:`Input`.
    label
        Optional manifest label for this dependency edge. In most cases this
        can be omitted, and the dependency name is used as the manifest key.
        Set ``label`` when the same dependency name can appear more than once
        in one dependency set with different state or options, so each edge
        has a stable distinct name in the dependency manifest.
    state
        Optional state updates for this dependency. The mapping is merged on
        top of the parent state before resolving the dependency. This is also
        how a dependency's key field is satisfied when the parent does not key
        on it — pinning it here (the way aggregation over a field is expressed)
        covers it for the edge-coverage check.
    options
        Optional child request options passed to the target node when the
        dependency is resolved. Keys must be declared by the target node and
        can refer to either standard options from
        ``target.key_options`` or view-only options from
        ``target.view_options``. The registry splits the mapping into
        artifact-affecting ``Request.options`` and post-load
        ``Request.view_options`` for the child request.
    view
        Optional data view to load from the dependency. When this dependency
        is requested through ``ctx.load(...)`` inside the dependent node, the
        named view is loaded instead of the dependency's normal return value.
        The view name is also forwarded to
        :meth:`DependencyNode.dependency_fingerprint` so the manifest describes
        the same data view.

    Notes
    -----
    :class:`Dependency` is a declarative description of one graph edge. It
    does not resolve anything by itself; the registry evaluates it when the
    parent node is fingerprinted or loaded.
    """

    name: str
    label: str | None = None
    state: dict[str, str] | None = None
    options: dict[str, Any] | None = None
    view: str | None = None


class DependencyNode(Generic[T]):
    """Base class for all registered dependency-graph nodes.

    Subclasses participate in the cache graph by providing three pieces of
    information:

    - a stable ``name`` used for registry lookup and dependency edges
    - a dependency list describing which other nodes this node needs
    - a fingerprint describing whether the current request still matches the
      artifact represented by this node

    Most users should subclass :class:`Input` or :class:`Derivative` rather
    than subclassing :class:`DependencyNode` directly.
    The following attributes are relevant for both subclasses:

    Attributes
    ----------
    name
        Stable registry name for this node. Must be unique across all
        registered nodes and must not change once artifacts have been cached
        under that name.
    key_fields
        State fields whose values determine this node's output. Reading any
        state field outside ``key_fields`` / ``fixed_state`` while determining
        or shaping the node's value raises :class:`RuntimeError` (see
        :meth:`Request._state_check_context` for the methods this covers). Use
        :meth:`override_key_fields` when a node's key depends on the state
        dynamically; a node that does need not also declare a static
        ``key_fields``. An explicit empty tuple opts out (the
        node manages its own identity via a :meth:`Derivative.key` override).
        ``key_fields`` also feeds the edge-coverage check (see
        :meth:`DerivativeRegistry._check_edge_key_coverage`): every field a
        dependency keys on must be pinned on the edge or covered by the parent's
        key fields.
    key_options
        Options that affect how this node's artifact is built, and that enter
        the cache key. Keys declare the option names; values are their
        defaults, or :class:`OptionSpec` declarations that additionally
        normalize and validate the value when a request is resolved. Options
        are node-local: they apply to this node only and do not propagate to
        dependencies unless the node explicitly forwards them via
        :meth:`Request.options_for`. Which options actually enter the key
        can be narrowed per request via :meth:`override_key_options`.
    view_options
        Options that only shape the returned value after the artifact has
        been built or loaded. They do not affect cache identity. Like
        :attr:`key_options`, values are plain defaults or :class:`OptionSpec`
        declarations.
    fixed_state
        State entries that this node always forces to specific values,
        regardless of caller-provided state. Applied by the registry on top
        of any incoming state when this node is resolved, so conflicting
        caller state is overridden. Use this when the node name encodes a
        specific state value — e.g. a raw-processing node that always
        implies ``state['raw'] == raw_name`` — so that :class:`Dependency`
        declarations targeting this node need not redundantly repeat a
        ``state`` override. The counterpart to :attr:`key_fields`: where
        ``key_fields`` declares polymorphism over state keys, ``fixed_state``
        pins them.
    removed_key_fields
        State fields that were removed from this node's key because its
        artifact never depended on them. A cache migration, like
        :meth:`normalize_stored_fingerprint`: the artifacts that depend on this
        node recorded its key with those fields, and stay valid as long as the
        node does not now pin a removed field to a different value. A field
        that is only removed from the key of some requests (see
        :meth:`override_key_fields`) is ignored for the requests that still key
        on it. Any other difference in the key invalidates the dependents.
    cache_policy
        Whether this node has a tracked artifact and manifest. The default
        (:attr:`CachePolicy.NEVER`) means it has neither, so
        :meth:`Request.key`, :attr:`Request.artifact_path` and
        :attr:`Request.manifest_path` raise :class:`TypeError`.
        :class:`Derivative` sets :attr:`CachePolicy.REQUIRED`; an :class:`Input`
        whose artifact is user-owned but provenance-tracked sets
        :attr:`CachePolicy.EXTERNAL`.
    cache_log_level
        Log level for the standard cache hit/build messages, which are the
        pipeline's progress report for anything expensive. Set to ``None`` to
        suppress them. Only nodes with a tracked artifact emit them.
    dependency_fingerprint_from_artifact
        Declare that :meth:`dependency_fingerprint` describes the built
        artifact (e.g. through :attr:`Request.artifact_metadata`) rather than
        the configuration, or that dependents describe this node by its
        artifact through :meth:`dependency_fingerprint_override`, so that
        rebuilding this node does not necessarily change how it appears to its
        dependents. A read-only cache scan cannot rebuild the artifact to find
        out, so it keeps the dependents of a stale instance of such a node as
        unverifiable instead of collecting them as stale (see
        :meth:`DerivativeRegistry.scan_cache`).
    """

    name: str
    key_fields: tuple[str, ...] = UNSET
    key_options: dict[str, Any] = {}
    view_options: dict[str, Any] = {}
    fixed_state: dict[str, str] = {}
    removed_key_fields: tuple[str, ...] = ()
    cache_policy: CachePolicy = CachePolicy.NEVER
    # Log level for standard cache hit/build messages. Set to None to silence.
    cache_log_level: int | None = logging.DEBUG
    dependency_fingerprint_from_artifact: bool = False

    def log_cache_hit(self, ctx: Request, path: Path) -> None:
        """Emit the standard cache-hit message for this node."""
        self._log_cache_event(ctx, path, "Load cached", 'cached')

    def log_cache_build(self, ctx: Request, path: Path) -> None:
        """Emit the standard cache-build message for this node (no prior artifact)."""
        self._log_cache_event(ctx, path, "Build", 'build')

    def log_cache_recompute(self, ctx: Request, path: Path, reason: CacheInvalidation) -> None:
        """Emit the cache-recompute message, reporting why the cached artifact was invalid."""
        self._log_cache_event(ctx, path, "Recompute", 'recompute', reason=reason)

    def log_job(self, ctx: Request, path: Path) -> None:
        """Emit the message for generating a job that will compute this node's artifact.

        Distinct from :meth:`log_cache_build`: the job's data has been read, but
        whether it is ever computed, and where, is up to whoever holds it.
        """
        self._log_cache_event(ctx, path, "Generate job for", 'job')

    def _log_cache_event(
            self,
            ctx: Request,
            path: Path,
            action: str,
            event: str,
            *,
            reason: CacheInvalidation | None = None,
    ) -> None:
        if self.cache_log_level is None:
            return
        detail = f" ({reason.message()})" if reason is not None else ""
        cache_event = {'event': event, 'derivative': self.name}
        if reason is not None:
            cache_event.update(reason.as_dict())
        ctx.registry.log.log(
            self.cache_log_level, "%s %s%s: %s", action, self.name, detail, ctx.registry.describe_artifact_path(path),
            extra={'cache_event': cache_event},
        )

    @classmethod
    def declared_options(cls) -> set[str]:
        """Return all option names declared by this node."""
        return {*cls.key_options, *cls.view_options}

    def validate_options(self, ctx: Request) -> None:
        """Normalize and reject invalid combinations of option values.

        Called once per request, after :class:`OptionSpec` normalization
        and determining ``ctx.state``. Let an invalid combination fail before
        any expensive work. Combinations that are canonical only in
        combination may be normalized by updating ``ctx.options`` in place, so
        equivalent spellings share one canonical key.

        Override this for constraints or canonicalization spanning several
        options, or options and state (handle individual options in
        :class:`OptionSpec`).
        """

    def override_key_fields(self, ctx: Request) -> tuple[str, ...] | None:
        """Dynamically choose the state fields in the cache key for this request.

        Override this when a node's identity fields depend on the request — for
        example a source/sensor node that only keys on ``src`` when it is
        in source space. Return the field names, or ``None`` to use the static
        :attr:`key_fields`.

        This is the one method that sees the complete state: it is evaluated
        when the request is created, and the result is stored as
        :attr:`Request.key_fields`; from then on, ``ctx.state`` is restricted
        to those fields. The result may not depend on anything that
        :meth:`validate_options` changes (this is verified for each request).
        """
        return None

    def override_key_options(self, ctx: Request) -> tuple[str, ...] | None:
        """Dynamically choose the options that enter the cache key for this request.

        Override this to drop options that are inert in the current mode.
        Return the option names (a subset of :attr:`key_options`), or ``None``
        to use all of :attr:`key_options`.
        """
        return None

    def dependencies(self, ctx: Request) -> tuple[Dependency, ...]:
        """Describe other registered nodes that this node depends on.

        Override this when the node needs other inputs or derivatives.
        Return one :class:`Dependency` per edge in the dependency graph.

        Implementations should:

        - return only direct dependencies needed by this node
        - prefer :attr:`fixed_state` on the target node over ``state``
          overrides on :class:`Dependency` for corrections that always apply
        - use ``state`` / ``options`` overrides on :class:`Dependency` for
          context-specific variations that the target node cannot anticipate
        - keep the result deterministic for a given ``ctx``, since dependency
          manifests are part of cache validation

        The default implementation returns no dependencies.
        """
        return ()

    def fingerprint(self, ctx: Request) -> dict[str, Any]:
        """Information that uniquely identifies an artifact as valid.

        The fingerprint should contain all non-dependency request information
        that makes this node's result stale, usually request ``state`` /
        ``options`` plus any configuration definitions or external file
        metadata that the node treats as part of its own validity.  All
        fingerprint values are passed through
        :meth:`~DerivativeRegistry.canonicalize` before storage, so
        :class:`~eelbrain._experiment.configuration.Configuration` objects,
        Eelbrain data types (:class:`~eelbrain.Var`, :class:`~eelbrain.Factor`,
        …), and other types handled by :meth:`~DerivativeRegistry.canonicalize`
        can be included directly without pre-serialization.  It should not
        duplicate dependency manifests; those are tracked separately through
        :meth:`dependencies`.

        For :class:`Derivative` subclasses, this is distinct from
        :meth:`Derivative.key`: the key chooses the cache slot/path for the
        artifact, while the fingerprint records the richer validity
        information that must match for that slot to be considered current.

        Subclasses whose validity is fully determined by their key and
        dependency timestamps need not override this method.
        """
        return {}

    def normalize_stored_fingerprint(self, fingerprint: dict[str, Any]) -> None:
        """Update a stored fingerprint of this node to the current schema, in place.

        Called by :meth:`DerivativeRegistry.read_manifest` on every fingerprint
        of this node read back from disk — both in the node's own manifest and
        in the copies embedded in dependents' manifests. Override to migrate
        stored fingerprints after a change to :meth:`fingerprint` /
        :meth:`dependency_fingerprint` (e.g., drop a removed key) without
        invalidating existing caches. The default does nothing. See
        :class:`ArtifactManifest` for where fingerprints are stored.

        Parameters
        ----------
        fingerprint
            A stored (canonicalized) fingerprint of this node; modify in place.
        """

    def normalize_stored_dependencies(self, dependencies: dict[str, Any]) -> None:
        """Update the stored dependency manifest of this node to the current schema, in place.

        Called by :meth:`DerivativeRegistry.read_manifest` on every dependency
        manifest of this node read back from disk — in the node's own manifest
        and in the copies embedded in dependents' manifests. Override to
        migrate stored dependency entries after a change to
        :meth:`dependencies` (e.g., drop an edge that turned out not to affect
        the artifact) without invalidating existing caches. The default does
        nothing. See :class:`ArtifactManifest` for the structure of the entries.

        When the full fingerprint of a dependency changed its form, removing
        the stored ``fingerprint`` from an entry that has a
        ``quick_fingerprint`` keeps the entry valid for as long as the quick
        fingerprint matches; the next validity check then stores the current
        full fingerprint.

        Parameters
        ----------
        dependencies
            The stored dependency manifest of this node, keyed by edge label; modify in place.
        """

    def dependency_fingerprint(self, ctx: Request, view: str | None = None) -> dict[str, Any]:
        """Describe how this node should appear when used as a dependency.

        Override this only when the dependency-facing fingerprint should be
        smaller or different from the full artifact fingerprint. ``view`` can
        be used to describe data returned through :meth:`load_view`. The
        default implementation ignores ``view`` and reuses :meth:`fingerprint`.

        One use case is managed intermediate inputs, such as ICA files, where a
        change in excluded components invalidates dependent nodes, but does not
        signal an invalid ICA file artifact.
        """
        return self.fingerprint(ctx)

    def dependency_fingerprint_override(
            self,
            ctx: Request,
            dep: Dependency,
            dep_ctx: Request,
    ) -> dict[str, Any] | None:
        """Return a complete local fingerprint for one dependency edge.

        ``ctx`` is the request for this node, whose artifact is being validated.
        Loading through ``ctx.load(...)`` is restricted to declared
        dependencies. ``dep`` is the declared edge from :meth:`dependencies`.
        ``dep_ctx`` is the resolved request for the dependency node.

        Override when this node depends on only part of a dependency. Return
        ``None`` to use the dependency node's own manifest entry.
        """
        return None

    def dependency_fingerprint_quick(self, ctx: Request, view: str | None = None) -> dict[str, Any] | None:
        """Cheap proxy for :meth:`dependency_fingerprint`, used as first-pass cache validity check.

        If this equals the stored quick fingerprint, the full
        :meth:`dependency_fingerprint` comparison is skipped and the dependency
        is considered unchanged. Return ``None`` to always fall back to the full
        comparison.

        Required invariant (one-directional): if this returns equal dicts,
        :meth:`dependency_fingerprint` must also be equal. The converse need
        not hold — a quick-fingerprint change may be spurious, in which case
        the full fingerprint will still match and the cache remains valid.
        """
        return None

    def path(self, ctx: Request) -> Path:
        """Path to the artifact.

        Should be built from ``ctx.root`` or ``ctx.registry.cache_dir``, so
        that it shares the root's spelling (see
        :meth:`DerivativeRegistry.is_cache_artifact`).
        """
        raise NotImplementedError

    def load_view(
            self,
            ctx: Request,
            view: str,
    ):
        """Load one named dependency/user-facing view for this node.

        Override this to expose data views that bypass the :meth:`load` method.
        Views can be loaded through ``request.load(view=...)``.

        Use views sparingly, to keep the dependency graph explicit. A view is
        appropriate for an alternate materialization of the same request, such
        for cheap metadata lookup. Prefer introducing a separate :class:`Input`,
        :class:`Derivative`, or :class:`UncachedDerivative` when the value has
        its own dependencies, or is used as a build input by other derivatives.

        Implementations acquire node data through ``ctx.load(...)`` just like
        :meth:`build`. Note that the declared-dependency restriction on
        ``ctx.load(...)`` is only enforced when the view is requested during
        the requesting node's own build; when the view is loaded through a
        dependency edge or directly, implementations are themselves
        responsible for reading only data that
        :meth:`dependency_fingerprint` covers for that view.
        """
        raise ValueError(f"{self.name!r} does not define load view {view!r}")

    def key(self, ctx: Request) -> dict[str, Any]:
        """The key used to generate a unique path for this artifact.

        This is the framework assembler and should not need overriding.
        The key is used to resolve the artifact path and should stay focused
        on cache address/identity. It is narrower than :meth:`fingerprint`,
        which records the fuller set of non-dependency request
        state/options/definitions that make an existing artifact stale.
        """
        key = dict(ctx.key_state)
        option_names = self.override_key_options(ctx)
        options = ctx.options if option_names is None else {name: ctx.options[name] for name in option_names}
        if options:
            key['options'] = options
        return key

    def is_valid(self, ctx: Request) -> bool:
        """Return whether a valid artifact for this request already exists.

        Subclasses with a tracked artifact must override this; a node without
        one has nothing to validate, so this raises like :meth:`Request.key`
        and :attr:`Request.artifact_path` do.
        """
        ctx._require_artifact('validity check')
        raise NotImplementedError(f"{self.name!r} declares {self.cache_policy} but does not implement is_valid()")

    def make_job(self, ctx: Request) -> Job:
        """Load this request's inputs and assemble a picklable :class:`Job` (the computation deferred).

        Override this on nodes whose computation should be separable from data
        loading, so a single artifact can be computed on a machine that does not
        have the raw data. Implementations load through ``ctx.load(...)`` inside
        ``ctx._build_deps_context()``, exactly as :meth:`Derivative.build` does,
        and the corresponding ``build`` is ``self.make_job(ctx)()``.
        """
        raise NotImplementedError

    def save_result(
            self,
            ctx: Request,
            result: T,
            provenance: JobProvenance,
    ) -> T:
        """Persist an externally computed ``result`` and return the reloaded artifact.

        Parameters
        ----------
        ctx
            Resolved request for the artifact.
        result
            The value computed by the job.
        provenance
            What the job's inputs looked like when it read them; the artifact
            is filed under these (see :class:`JobProvenance`).
        """
        raise NotImplementedError


class Input(DependencyNode[T]):
    """Base class for non-cacheable external inputs.

    Inputs represent artifacts that are not built by the cache system itself,
    such as raw source files, manually curated metadata, or external logs.
    They still participate in dependency manifests through
    :meth:`DependencyNode.fingerprint`.

    An input whose artifact the pipeline does generate, but does not own
    outright (e.g. an ICA file that may carry manual component selections),
    declares :attr:`CachePolicy.EXTERNAL`. The cache then mirrors a provenance
    manifest for it, so the input has a key, an artifact path and a manifest
    path like a derivative, and can implement :meth:`DependencyNode.make_job` /
    :meth:`DependencyNode.save_result`; but it is never rebuilt automatically.
    """

    def load(self, ctx: Request):
        """Materialize the input for the current request.

        Subclasses must override this method.

        Implementations should load and return the input value described by
        ``ctx``. They should not write manifests or perform cache management;
        the registry handles that around derivatives only.
        """
        raise NotImplementedError

    def exists(self, ctx: Request) -> bool:
        """Return whether the input artifact for this request exists."""
        return self.path(ctx).exists()


class VersionedInput(Input[T]):
    """Input tracked through one canonical reference copy and a version identity.

    For inputs whose data is too large to embed in every dependent manifest
    (e.g. predictor time series): the node keeps a single canonical copy of the
    tracked data under ``cache-dir/<node-name>/``, together with a version
    identity ``{'uid': <uuid4 hex>, 'serial': <int>}``. Dependent manifests
    only store the small version identity (subclasses include
    :meth:`reference_version` in :meth:`~DependencyNode.fingerprint`), so the
    data exists once regardless of how many artifacts depend on it.

    Change detection is exact: when the cheap source fingerprint
    (typically a file stat) drifts, the current data is compared against the
    reference copy. Identical data refreshes the stored source fingerprint
    without changing the version, so dependents stay valid; changed data
    becomes the new reference with an incremented ``serial``, so dependents
    rebuild. ``uid`` is minted once when the reference is created, which makes
    the identity reset-safe: deleting and recreating a reference always
    changes it (a bare counter could climb back to a previously stored value
    with different data).
    """

    def _reference_stem(self, ctx: Request) -> str:
        """Stable identifier for the tracked data; sanitized for use as a file name."""
        raise NotImplementedError

    def _source_fingerprint(self, ctx: Request) -> dict[str, Any]:
        """Cheap fingerprint of the source (e.g. :func:`file_fingerprint`); the data is only compared when it drifts."""
        return file_fingerprint(ctx.root, self.path(ctx))

    def _current_data(self, ctx: Request) -> Any:
        """Load the tracked data from the source."""
        return self.load(ctx)

    def _data_equal(self, ctx: Request, stored: Any, current: Any) -> bool:
        """Exact comparison between the reference copy and the current data."""
        raise NotImplementedError

    def _reference_path(self, ctx: Request) -> Path:
        stem = CACHE_PATH_UNSAFE.sub(CACHE_PATH_UNSAFE_REPLACEMENT, self._reference_stem(ctx))
        return ctx.registry.cache_dir / self.name / f'{stem}.json'

    def reference_version(self, ctx: Request) -> dict[str, Any]:
        """Version identity of the tracked data, updating the reference when the source changed.

        May write to the reference (a data pickle plus a JSON pointing to it)
        even during a mere validity check; this parallels the in-place
        dependency-entry refresh the registry performs on parent manifests.
        Concurrent writers racing on the same change write identical content
        (the atomic replace picks one); concurrent creation can mint two
        ``uid`` values, costing at most one spurious rebuild, never a stale
        accept.
        """
        path = self._reference_path(ctx)
        # canonicalize so equality survives the JSON round-trip (tuples, key order)
        source = ctx.registry.canonicalize(self._source_fingerprint(ctx))
        reference = self._read_reference(path)
        if reference is not None and reference['source'] == source:
            return reference['version']
        data = self._current_data(ctx)
        if reference is not None:
            stored = self._read_reference_data(path, reference)
            if stored is None:  # data file lost → cannot compare, treat as new reference
                reference = None
            elif self._data_equal(ctx, stored, data):
                # only the source stat drifted → refresh it so later checks take the fast path
                if not ctx.registry._readonly:
                    reference['source'] = source
                    _atomic_write_text(path, json.dumps(reference, sort_keys=True, indent=2))
                return reference['version']
        if reference is None:
            version = {'uid': uuid4().hex, 'serial': 0}
        else:
            version = {'uid': reference['version']['uid'], 'serial': reference['version']['serial'] + 1}
        if ctx.registry._readonly:
            # Read-only validation (garbage-collection scan): report the
            # version that a write would produce — it mismatches any stored
            # dependent version, so dependents classify as stale — without
            # persisting anything.
            return version
        data_file = f'{path.stem}.{version["serial"]}.pickle'
        path.parent.mkdir(parents=True, exist_ok=True)
        # write the data first, then atomically replace the JSON (the source of
        # truth), so an interrupted write leaves the old reference intact
        data_path = path.parent / data_file
        tmp_path = data_path.with_name(f'{data_path.name}.tmp')
        tmp_path.write_bytes(pickle.dumps(data, pickle.HIGHEST_PROTOCOL))
        tmp_path.replace(data_path)
        _atomic_write_text(path, json.dumps({'source': source, 'version': version, 'data_file': data_file}, sort_keys=True, indent=2))
        return version

    @staticmethod
    def _read_reference(path: Path) -> dict[str, Any] | None:
        "Read the reference JSON; an unreadable or malformed reference counts as missing."
        if not path.exists():
            return None
        try:
            reference = json.loads(path.read_text())
            if isinstance(reference, dict) and {'source', 'version', 'data_file'} <= reference.keys():
                return reference
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _read_reference_data(path: Path, reference: dict[str, Any]) -> Any | None:
        try:
            return pickle.loads((path.parent / reference['data_file']).read_bytes())
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError):
            return None


class Derivative(DependencyNode[T]):
    """Base class for one cache-managed derived artifact.

    A derivative is a named artifact family that can be keyed, built, loaded,
    saved, and validated. Subclasses normally override:

    - :meth:`path` to choose the artifact location
    - :meth:`fingerprint` to describe configuration definitions that can
      change without the key changing (e.g. epoch parameters, pipe settings).
    - :meth:`build` to compute the artifact
    - :meth:`load` / :meth:`save` to serialize the artifact

    The standard subclass contract is:

    - declare ``key_options`` and ``view_options`` (inherited
      from :class:`DependencyNode`) for options affecting artifact identity
      or post-load shaping respectively
    - implement :meth:`build` to construct the artifact representation from
      state plus options
    - implement :meth:`load` / :meth:`save` for that artifact representation
    - optionally implement :meth:`apply_view_options` to transform the loaded
      artifact into the final return value


    Attributes
    ----------
    cache_policy
        Whether artifacts of this derivative persist to the cache.
    cache_suffix
        File suffix for the default :meth:`path` implementation. Leave
        ``None`` when overriding :meth:`path` directly.
    version
        Derivative-local schema version recorded in manifests. Increment
        when the serialization format changes incompatibly.
    protected
        Whether an existing artifact that lacks a valid manifest is protected
        from being replaced automatically: loading raises
        :exc:`ProtectedArtifactError` instead of rebuilding, unless the request
        carries ``ALLOW_PROTECTED_OVERWRITE``. Opt in for derivatives whose
        artifact may hold work the pipeline cannot reproduce (e.g. manual
        selections). The default rebuilds, which is appropriate for artifacts
        that are fully determined by their inputs, including a pre-existing
        file of unknown provenance such as a source space file copied along
        with a template brain.
    """

    # Whether artifacts of this derivative persist to the cache.
    cache_policy: CachePolicy = CachePolicy.REQUIRED
    # File suffix for the default :meth:`path` implementation.
    cache_suffix: str | None = None
    # Derivative-local version recorded in manifests for compatibility checks.
    version: int = 1
    # Whether an existing artifact without a valid manifest is protected from automatic replacement.
    protected: bool = False

    def cache_label(self, ctx: Request) -> str | None:
        """Return an optional readable label for the default cache path.

        Override this for cache-managed derivatives that benefit from a more
        readable stem than the default label derived from simple scalar key
        fields. The label is only for readability; the hash derived from
        :meth:`key` remains authoritative.
        """
        parts = []
        for name, value in ctx.key_state.items():
            if value in (None, ''):
                continue
            if isinstance(value, (str, int, float, bool)):
                parts.append(f"{name}-{value}")
        if not parts:
            return None
        return '_'.join(parts)

    def path(self, ctx: Request) -> Path:
        """Return the concrete artifact path for this request.

        Subclasses may either override this method explicitly or declare
        :attr:`cache_suffix` to use the default cache path scheme based on the
        derivative name and :meth:`key`.

        The returned path identifies where the artifact itself lives. For
        artifacts inside ``cache-dir``, the registry writes the manifest next
        to the artifact. For public/export artifacts outside ``cache-dir``,
        the registry mirrors the manifest under the derivative's node directory in ``cache-dir``.

        Implementations should derive the path from semantic state/options
        only. They should not perform dependency traversal, create directories,
        or perform cache logic.
        """
        if self.cache_suffix is None:
            raise NotImplementedError
        key = ctx.key()
        key_hash = _full_cache_key_digest(key)[:CACHE_KEY_HASH_LEN]
        label = self.cache_label(ctx) or DEFAULT_CACHE_LABEL
        label_clean = CACHE_PATH_UNSAFE.sub(CACHE_PATH_UNSAFE_REPLACEMENT, label.casefold())
        label_slug = label_clean[:MAX_CACHE_LABEL_LEN].strip('-_')
        return ctx.registry.cache_dir / self.name / _cache_entity_dir(key) / f"{label_slug}_key-{key_hash}{self.cache_suffix}"

    def is_valid(self, ctx: Request) -> bool:
        """Return whether this request already has a valid cached artifact."""
        if self.cache_policy is CachePolicy.NEVER:
            return False
        manifest = ctx._manifest()
        if manifest is None or not ctx.artifact_path.exists():
            return False
        return ctx.registry._validation_reason(ctx, manifest) is None

    def save_result(
            self,
            ctx: Request,
            result: T,
            provenance: JobProvenance,
    ) -> T:
        return ctx.save_artifact(result, provenance)

    def build(self, ctx: Request) -> T:
        """Compute the artifact value for this request.

        Subclasses must override this method.

        Implementations should do the actual work of the derivative, typically
        by loading dependencies through ``ctx.load(...)`` and transforming
        them into the artifact representation saved by :meth:`save`.
        View-only shaping belongs in :meth:`apply_view_options`.
        """
        raise NotImplementedError

    def load(self, ctx: Request, path: Path) -> T:
        """Load the saved artifact representation from ``path``.

        Subclasses must override this method.

        Implementations should read ``path`` and return the in-memory value
        produced by :meth:`build`, before any view-only shaping. They should
        not perform staleness checks; the registry calls this only after
        handling cache validation.
        """
        raise NotImplementedError

    def save(
            self,
            ctx: Request,
            path: Path,
            value: T,
    ) -> None:
        """Serialize ``value`` to ``path``.

        Subclasses must override this method.

        Implementations should write the artifact in a form that
        :meth:`load` can reconstruct. They should only write the artifact
        itself; the registry manages manifest files separately.
        """
        raise NotImplementedError

    def artifact_metadata(
            self,
            ctx: Request,
            value: T,
    ) -> dict[str, Any]:
        """Return serializer metadata for this artifact.

        Override this when :meth:`load`, a named view, or :meth:`fingerprint`
        need small pieces of metadata about the serialized artifact beyond the
        fingerprint. Can read it through :attr:`Request.artifact_metadata`.
        """
        return {}

    def apply_view_options(
            self,
            ctx: Request,
            value: T,
    ) -> T:
        """Apply view-only options to a built or loaded artifact value.

        Override this only when some options should affect the returned value
        without changing cache identity. The default implementation returns
        ``value`` unchanged. Any data loaded through ``ctx.load(...)`` must be
        declared in :meth:`dependencies`, just as for :meth:`build`.

        Does not apply in :meth:`load_view`.
        """
        return value


class UncachedDerivative(Derivative[T]):
    """Base class for derived values that should never persist to the cache.

    :attr:`cache_policy` is :attr:`CachePolicy.NEVER`, so no artifact path or
    manifest is created and ``build`` is called on every request. There is no
    cache key, so :meth:`key` and :meth:`path` are not used; subclasses still
    declare the state they depend on through :attr:`~DependencyNode.key_fields`
    purely for read enforcement, so reading an undeclared state field raises
    :class:`RuntimeError` exactly as for a cached derivative.
    """

    cache_policy = CachePolicy.NEVER
    cache_log_level = None

    def key(self, ctx: Request) -> dict[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} is uncached; key() must not be called")

    def path(self, ctx: Request) -> Path:
        raise NotImplementedError(f"{type(self).__name__} is uncached; path() must not be called")


class ExternalArtifactDerivative(Derivative[T]):
    """Base class for derivatives whose artifact is materialized on disk by :meth:`build`.

    Some derivatives wrap external tools (e.g. FreeSurfer) that write their
    output directly into the conventional subjects-dir folder structure, and
    have no independent in-memory form the cache could serialize and reload on
    its own. For these nodes :meth:`build` is the writer: it runs the tools
    (and/or writes the value) and returns the in-memory value, while
    :meth:`load` re-reads the value from the real on-disk artifact. Unlike a
    plain :class:`Derivative`, :meth:`save` does not write the real artifact.

    Validity is tracked the normal way (manifest plus artifact existence), so
    :meth:`path` must point at something whose existence means "materialized".
    That anchor is either:

    - the real artifact file itself, when it is a single pipeline-generated
      file (e.g. a source space ``.fif``); or
    - a small stamp inside ``cache-dir``, when the real output is multiple
      files, or when a user-provided variant must stay a fingerprinted input
      rather than this node's writable artifact (e.g. parcellation ``*.annot``
      files, where anchoring on the user files would make them this node's
      artifact, to be rebuilt whenever they go stale).

    When the anchor is the real file, a pre-existing file of unknown provenance
    (e.g. copied along with a template brain, or produced by an external tool)
    is rebuilt like any stale artifact, unless the derivative opts into
    :attr:`~Derivative.protected`.

    The :meth:`save` provided here materializes that stamp when, and only when,
    the anchor lives in ``cache-dir``; when :meth:`path` is the real external
    file, :meth:`build` already wrote it and there is nothing to do (writing
    would clobber the real artifact). Subclasses implement :meth:`build` and
    :meth:`load`.
    """

    def save(self, ctx: Request, path: Path, value: T) -> None:
        # build() materialized the real artifact via external tools. When path()
        # anchors on a cache-dir stamp, create it; when path() is the real
        # external file, it already exists and there is nothing to write.
        if ctx.registry.is_cache_artifact(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{self.name}\n")


class _RestrictedStateView(Mapping):
    """State view that enforces access only to declared key fields.

    Used during the methods that determine or shape a node's value (see
    :meth:`Request._state_check_context`) to ensure every state field that
    affects it is declared in :attr:`~DependencyNode.key_fields` or
    :attr:`~DependencyNode.fixed_state`.

    This is a :class:`~collections.abc.Mapping`, not a :class:`dict`, so that
    bulk access goes through checked reads. The view consists of the declared
    fields only: iteration — and hence ``keys()``, ``**ctx.state``, etc. —
    yields only the declared fields, so ``**ctx.state`` means "the state this
    node may depend on", never the complete pipeline state. Accordingly:

    - ``ctx.state[key]`` is for a field the node always depends on, and raises
      for a field that is not declared.
    - ``key in ctx.state`` is whether a field is declared (and set).
    - ``ctx.state.get(key, default)`` is for a field that is only declared for
      some requests (see :meth:`~DependencyNode.override_key_fields`), and
      returns ``default`` for a field that is not declared.
    """

    def __init__(self, state: dict[str, str], allowed: frozenset[str]):
        self._state = state
        self._allowed = allowed

    def _check_allowed(self, key: str) -> None:
        if key not in self._allowed:
            raise RuntimeError(
                f"State field {key!r} is not declared in this node's key_fields (or fixed_state). If it affects this node's output, add it to key_fields."
            )

    def __getitem__(self, key: str) -> Any:
        self._check_allowed(key)
        return self._state[key]

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            return self._state[key]
        return default

    def __contains__(self, key: object) -> bool:
        return key in self._allowed and key in self._state

    def __len__(self) -> int:
        return sum(1 for key in self._state if key in self._allowed)

    def __iter__(self):
        return (key for key in self._state if key in self._allowed)


def _dep_entry_matches(stored: dict[str, Any], current: dict[str, Any]) -> bool:
    """Compare one describe_dependency entry with quick-fingerprint shortcut.

    ``key`` participates because fingerprints often describe configuration
    only: a dependency that resolves to a different artifact (different cache
    key) must invalidate the parent even when its fingerprint is unchanged.
    Only a cached node has a key, and the fingerprint and sub-dependencies
    describe an uncached node completely, so the key is compared only when
    both entries have one: caching a node, or turning its cache off, does not
    invalidate the artifacts depending on it.
    """
    for key in ('name', 'view'):
        if stored.get(key) != current.get(key):
            return False
    if 'key' in stored and 'key' in current and stored['key'] != current['key']:
        return False
    stored_quick = stored.get('quick_fingerprint')
    current_quick = current.get('quick_fingerprint')
    if stored_quick is not None and current_quick is not None and stored_quick == current_quick:
        return True
    if stored.get('fingerprint') != current.get('fingerprint'):
        return False
    return dependencies_match(stored.get('dependencies', {}), current.get('dependencies', {}))


def dependencies_match(stored: dict[str, Any], current: dict[str, Any]) -> bool:
    """Compare dependency manifests, using quick fingerprints as a first-pass shortcut."""
    if stored.keys() != current.keys():
        return False
    return all(_dep_entry_matches(stored[k], current[k]) for k in stored)


def _comparable_dependencies(
        entries: dict[str, Any],
        other: dict[str, Any],
) -> dict[str, Any]:
    """``entries`` without the fields that :func:`_dep_entry_matches` ignores when comparing them with ``other``"""
    out = {}
    for label, entry in entries.items():
        other_entry = other.get(label)
        if isinstance(entry, dict) and isinstance(other_entry, dict):
            ignored = {'manifest'} if 'key' in other_entry else {'manifest', 'key'}
            entry = {k: v for k, v in entry.items() if k not in ignored}
            if isinstance(entry.get('dependencies'), dict):
                entry['dependencies'] = _comparable_dependencies(entry['dependencies'], other_entry.get('dependencies', {}))
        out[label] = entry
    return out


def dependency_difference(
        stored: dict[str, Any],
        current: dict[str, Any],
) -> tuple[tuple[str, ...], Any, Any] | None:
    """Locate the first difference between two dependency manifests that :func:`dependencies_match` would report.

    Like :func:`~eelbrain._experiment.logging.find_difference`, but ignoring
    quick fingerprints, manifest paths, and the cache key of a dependency that
    is only cached on one side.

    Parameters
    ----------
    stored
        Dependency manifest recorded when the artifact was built.
    current
        Dependency manifest for the current request.

    Returns
    -------
    difference
        ``(path, old_value, new_value)`` for the first differing field, or
        ``None`` if the manifests match.
    """
    return find_difference(_comparable_dependencies(stored, current), _comparable_dependencies(current, stored), strip_quick=True)


def compare_manifests(stored: ArtifactManifest | None, current: ArtifactManifest) -> CacheInvalidation | None:
    """Return why ``stored`` is invalid relative to ``current``, or ``None`` if it matches.

    Composes the diff engine in :mod:`.logging` with manifest-level knowledge
    (the six validity checks and the quick-fingerprint dependency shortcut).
    """
    if stored is None:
        return CacheInvalidation('missing_manifest')
    if stored.schema_version != current.schema_version:
        return CacheInvalidation('schema', ('schema_version',), stored.schema_version, current.schema_version)
    if stored.derivative != current.derivative:
        return CacheInvalidation('derivative', ('derivative',), stored.derivative, current.derivative)
    if stored.derivative_version != current.derivative_version:
        return CacheInvalidation('version', ('derivative_version',), stored.derivative_version, current.derivative_version)
    if stored.key != current.key:
        return diff_invalidation('key', stored.key, current.key)
    if stored.fingerprint != current.fingerprint:
        return diff_invalidation('fingerprint', stored.fingerprint, current.fingerprint)
    if not dependencies_match(stored.dependencies, current.dependencies):
        diff = dependency_difference(stored.dependencies, current.dependencies)
        if diff is None:
            return CacheInvalidation('dependencies')
        return CacheInvalidation('dependencies', *diff)
    return None


class LoadProfile:
    """Time spent per node during one top-level :meth:`Request.load`.

    A load walks the dependency graph, so its total says nothing about where the
    time went: a slow raw file, a slow rebuild and a slow cache walk all look the
    same. This attributes the time to the node that spent it, by subtracting each
    nested load from the load that made it, so the times sum to the total.

    Switched on per experiment with :attr:`DerivativeRegistry.profile_loads`
    (``eelbrain --debug``); off, no measurement is taken at all.
    """

    def __init__(self):
        self.self_time: dict[str, float] = {}  # node name -> seconds spent in it
        self.calls: dict[str, int] = {}  # node name -> number of loads
        self.total = 0.  # seconds of the load that finished last, i.e. the outermost one
        self._nested = 0.  # seconds the current load has spent in nested loads

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """Time one load of node ``name``, excluding the loads nested inside it."""
        outer_nested = self._nested
        self._nested = 0.
        t_start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t_start
            self.self_time[name] = self.self_time.get(name, 0.) + elapsed - self._nested
            self.calls[name] = self.calls.get(name, 0) + 1
            self._nested = outer_nested + elapsed
            self.total = elapsed

    def summary(self, limit: int = 4) -> str:
        """The nodes that took the longest, most expensive first.

        Parameters
        ----------
        limit
            Number of nodes to list.
        """
        ranked = sorted(self.self_time, key=self.self_time.get, reverse=True)
        return ', '.join(f"{name} {self.self_time[name]:.3f} s ({self.calls[name]}x)" for name in ranked[:limit])


class Request(Generic[T]):
    """One bound request for data from the dependency graph.

    Parameters
    ----------
    node
        The registered dependency-graph node for this request. This can be an
        :class:`Input` or a :class:`Derivative`.
    registry
        The registry that resolved this request and that should be used for
        dependency resolution, manifest handling, and canonicalization.
    state
        Fully resolved pipeline state for this request. State defines the
        semantic graph context for the request and propagates automatically to
        nested dependency loads unless a dependency overrides it.
    options
        Options declared by ``node`` that affect how the artifact is built.
        These options are node-local: they affect the target node, and only
        reach deeper dependencies when that node explicitly forwards them.
    view_options
        Options declared by ``node`` that only shape the returned value after
        the underlying artifact or input has been loaded.
    controls
        Explicit request controls that are not node options, such as
        permission to overwrite protected artifacts.

    Notes
    -----
    Artifact members such as :meth:`key`, :attr:`artifact_path`,
    :attr:`manifest_path` and :meth:`is_valid` are available on the same
    object. They raise :class:`TypeError` when the node has no tracked
    artifact, i.e. for an uncached derivative and for any input other than an
    :attr:`CachePolicy.EXTERNAL` one. :meth:`ensure` is derivative-only.
    """

    def __init__(
            self,
            node: DependencyNode[T],
            registry: DerivativeRegistry,
            state: dict[str, str],
            options: dict[str, Any],
            view_options: dict[str, Any],
            controls: frozenset[str] | set[str] | tuple[str, ...] = (),
            provided_key_options: frozenset[str] | set[str] | tuple[str, ...] = (),
    ):
        self.node = node
        self.registry = registry
        self.root = registry.root
        self.datatype = registry.datatype
        for state_field, value in state.items():  # state values are strings by contract: they are stored in manifests and compared to them without canonicalization
            if not isinstance(value, str):
                raise TypeError(f"State for {node.name!r}: {state_field}={value!r}; state values have to be strings")
        self._state = state  # full state
        self.state = state  # restricted state view under ._state_check_context()
        self.options = options
        self.view_options = view_options
        self.controls = frozenset(controls)
        # Key-tier options the caller explicitly set (for the inert-option warning).
        self._provided_key_options = frozenset(provided_key_options)
        # Normalize and validate OptionSpec-declared option values before the cache
        # key is computed below, so keys are canonical (equivalent spellings share
        # one artifact) and invalid values fail before build.
        for declared, values in ((node.key_options, self.options), (node.view_options, self.view_options)):
            for option, spec in declared.items():
                if isinstance(spec, OptionSpec):
                    values[option] = spec.validated(self, option, values[option])
        self._key: dict[str, Any] | None = None
        self._base_artifact_path: Path | None = None
        self._artifact_path: Path | None = None
        self._manifest_path: Path | None = None
        self._artifact_metadata: dict[str, Any] | None = None
        # Populated while derivative methods are constrained to declared dependencies.
        self._build_deps: dict[str, Dependency] | None = None
        self._build_deps_depth = 0
        # Restricted view for enforcement; None when there is nothing to enforce.
        # The readable set is this request's identity fields — from
        # override_key_fields() when defined, else the static key_fields — so a
        # node that keys dynamically need not also declare a redundant static
        # key_fields. Every node must declare one or the other (an Input with
        # no identity fields declares key_fields=()); a node whose identity
        # fields and fixed_state are both empty is not read-restricted.
        self.key_fields = self._evaluate_key_fields()  # state fields that identify the request; evaluated once, while the state is unrestricted
        allowed = frozenset(self.key_fields) | frozenset(node.fixed_state)
        self._restricted_state = _RestrictedStateView(state, allowed) if allowed else None
        with self._state_check_context():
            node.validate_options(self)
        # The key fields determine what validate_options() can read, and validate_options() can canonicalize the options that the key fields are based on. The two are consistent if the canonical options lead to the same key fields.
        if (key_fields := self._evaluate_key_fields()) != self.key_fields:
            raise RuntimeError(f"{node.name!r}: validate_options() changed the key fields from {self.key_fields} to {key_fields}; override_key_fields() may not depend on options that validate_options() changes")
        if isinstance(node, Derivative) and node.cache_policy != CachePolicy.NEVER:
            # Resolve up front so that an invalid key fails, and inert options warn, when the request is resolved
            self._resolve_artifact()
            self._warn_inert_key_options()

    def _evaluate_key_fields(self) -> tuple[str, ...]:
        fields = self.node.override_key_fields(self)
        if fields is None:
            assert self.node.key_fields is not UNSET
            fields = self.node.key_fields
        return fields

    @cached_property
    def key_state(self) -> dict[str, str]:
        """The state fields that identify this request (:attr:`key_fields`)."""
        return {field: self._state[field] for field in self.key_fields}

    def _warn_inert_key_options(self) -> None:
        """Warn if the caller set a key option that is inert for this request.

        Only fires when the node narrows its key options via
        :meth:`~DependencyNode.override_key_options` and drops an option the
        caller explicitly set — i.e. the option has no effect in the current
        mode, so the caller likely expected an effect it will not get.
        """
        if not self._provided_key_options:
            return
        effective = self.node.override_key_options(self)
        if effective is None:
            return
        inert = self._provided_key_options.difference(effective)
        if inert:
            joined = ', '.join(repr(option) for option in sorted(inert))
            warnings.warn(f"{self.node.name!r}: option(s) {joined} were set but have no effect for this request (inert in the current mode); the result does not depend on them.", stacklevel=2)

    def has_control(self, control: str) -> bool:
        """Return whether this request includes one explicit execution control."""
        return control in self.controls

    def with_controls(self, *controls: str) -> Request[T]:
        """Copy of this request with additional execution controls.

        Used to authorize an operation that the plain request refuses, such as
        recomputing a protected artifact, without going through mutable
        pipeline state. The request is copied rather than re-resolved, so
        which options the caller actually provided carries over unchanged;
        option values are re-validated by the constructor, which is idempotent
        for already-canonical values.

        Parameters
        ----------
        controls
            Request controls to add to those this request carries.
        """
        return Request(
            node=self.node,
            registry=self.registry,
            state=self._state,
            options=dict(self.options),
            view_options=dict(self.view_options),
            controls=self.controls.union(controls),
            provided_key_options=self._provided_key_options,
        )

    @contextmanager
    def _state_check_context(self):
        """Restrict ``ctx.state`` to declared key_fields during calls that shape a node's value.

        When active, any access to a state field not listed in
        :attr:`~Derivative.key_fields` or :attr:`~DependencyNode.fixed_state`
        raises :class:`RuntimeError`.  Safe to nest: the restriction is
        activated by the outermost call and deactivated only on its exit.
        A no-op for nodes that declare no identity fields (an
        :class:`UncachedDerivative` or :class:`Input` with ``key_fields=()``).
        """
        if self._restricted_state is None:
            yield
            return
        already_active = self.state is self._restricted_state
        if not already_active:
            self.state = self._restricted_state
        try:
            yield
        finally:
            if not already_active:
                self.state = self._state

    def exists(self) -> bool:
        """Return whether the input artifact for this request exists."""
        if isinstance(self.node, Input):
            return self.node.exists(self)
        else:
            raise TypeError(f"{self.node=} does not support exists()")

    def options_for(self, name: str, *keys: str, **overrides) -> dict[str, Any]:
        """Build a valid option mapping for a dependency node.

        ``keys`` names options from the current request that should be
        forwarded to the child request. ``overrides`` sets child options
        directly. Omitted options are not inherited.
        """
        node = self.registry._get_node(name)
        allowed = node.declared_options()
        forwarded = {}
        undeclared = sorted({*keys, *overrides}.difference(allowed))
        if undeclared:
            joined = ', '.join(repr(key) for key in undeclared)
            raise TypeError(f"{name!r} does not declare option(s): {joined}")
        for key in keys:
            if key in self.options:
                forwarded[key] = self.options[key]
            elif key in self.view_options:
                forwarded[key] = self.view_options[key]
            else:
                raise KeyError(f"Current request for {self.node.name!r} has no option {key!r} to forward to {name!r}")
        forwarded.update(overrides)
        return forwarded

    def dependency_fingerprints(self, stored: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return the current dependency manifest fragment for this request.

        ``stored`` is the dependency fragment from the previous manifest, if
        any. When given, each entry reuses its stored fingerprint where the
        cheap quick fingerprint still matches (see :meth:`describe_dependency`),
        so cache-validity checks skip the expensive recomputation.
        """
        out = {}
        with self._build_deps_context(), self._state_check_context():
            for dep, dep_ctx in self._dependency_handles():
                label = dep.label or dep.name
                fingerprint = self.node.dependency_fingerprint_override(self, dep, dep_ctx)
                stored_entry = stored.get(label) if stored else None
                out[label] = dep_ctx.describe_dependency(dep.view, fingerprint, stored_entry)
        return out

    def current_fingerprint(self) -> dict[str, Any]:
        """Return the canonical current fingerprint for this node request."""
        with self._state_check_context():
            return self.registry.canonicalize(self.node.fingerprint(self))

    def _resolve_context(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Canonical ``(state, options)`` that reproduce this request through :meth:`DerivativeRegistry.resolve`.

        Stored in the manifest (``resolve_state`` / ``resolve_options``) so a
        request can be reconstructed offline for cache garbage collection. The
        state subset covers the effective key fields, which suffices to
        re-resolve the dependency subtree (see
        :meth:`DerivativeRegistry._check_edge_key_coverage`). ``fixed_state``
        is not stored; :meth:`DerivativeRegistry.resolve` re-applies it.
        """
        return self.key_state, self.registry.canonicalize(self.options)

    def current_dependency_fingerprint(self, view: str | None = None) -> dict[str, Any]:
        """Return the canonical dependency-facing fingerprint for this request."""
        with self._state_check_context():
            return self.registry.canonicalize(self.node.dependency_fingerprint(self, view))

    def current_dependency_fingerprint_quick(self, view: str | None = None) -> dict[str, Any] | None:
        """Return the canonical quick proxy fingerprint, or ``None`` if not supported."""
        result = self.node.dependency_fingerprint_quick(self, view)
        if result is None:
            return None
        return self.registry.canonicalize(result)

    def describe_dependency(
            self,
            view: str | None = None,
            fingerprint_override: dict[str, Any] | None = None,
            stored: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Describe this request for inclusion in another node's manifest.

        ``stored`` is the matching entry from the previous manifest, if any.
        When it is given and the cheap ``quick_fingerprint`` still matches, the
        stored full fingerprint and sub-dependencies are reused instead of being
        recomputed, so a validity check does not pay for the expensive walk.
        A stored entry without a full fingerprint (see
        :meth:`DependencyNode.normalize_stored_dependencies`) is always
        recomputed.

        Within one top-level load, a description is reused when the same
        request is described again relative to an equal ``stored`` entry: a
        node is typically reached through several paths, and from several
        artifacts that are validated.
        """
        # An override is computed by the dependent and makes the description trivial, so there is nothing to reuse
        cache = None if fingerprint_override is not None else self.registry._description_cache.get()
        if cache is not None:
            cached = cache.setdefault((self._tree_identity(), view), [])
            for cached_stored, description in cached:
                if cached_stored == stored:
                    return description
        out: dict[str, Any] = {'name': self.node.name}
        if fingerprint_override is None:
            quick = self.current_dependency_fingerprint_quick(view)
            if quick is not None:
                out['quick_fingerprint'] = quick
            if stored is not None and quick is not None and stored.get('quick_fingerprint') == quick and 'fingerprint' in stored:
                out['fingerprint'] = stored.get('fingerprint')
                out['dependencies'] = stored.get('dependencies', {})
            else:
                out['fingerprint'] = self.current_dependency_fingerprint(view)
                out['dependencies'] = self.dependency_fingerprints(stored and stored.get('dependencies'))
        else:
            out['fingerprint'] = self.registry.canonicalize(fingerprint_override)

        if view is not None:
            out['view'] = view
        if isinstance(self.node, Derivative) and self.node.cache_policy != CachePolicy.NEVER:
            out['key'] = self.key()
            if stored is not None and isinstance(stored.get('key'), dict):
                self._migrate_stored_key(stored['key'])
            out['manifest'] = self.manifest_path.relative_to(self.registry.cache_dir).as_posix()
        if cache is not None:
            cached.append((stored, out))  # no longer part of the cache if an artifact was written in the meantime, because parts of this description may predate it
        return out

    def _migrate_stored_key(self, stored_key: dict[str, Any]) -> None:
        """Remove the node's :attr:`~DependencyNode.removed_key_fields` from a stored key of this request, in place.

        A field stays in the key if this request still keys on it, or if the
        node now pins it to a different value, so that the stored key keeps
        differing from the current one.
        """
        key = self.key()
        for name in self.node.removed_key_fields:
            if name in stored_key and name not in key and (name not in self.node.fixed_state or self.registry.canonicalize(self.node.fixed_state[name]) == stored_key[name]):
                del stored_key[name]

    def _require_derivative(self) -> Derivative[T]:
        if isinstance(self.node, Derivative):
            return self.node
        raise TypeError(f"Request for input {self.node.name!r} has no derivative artifact state")

    def _require_artifact(self, attribute: str) -> None:
        if self.node.cache_policy is CachePolicy.NEVER:
            kind = 'uncached derivative' if isinstance(self.node, Derivative) else 'untracked input'
            raise TypeError(f"Request for {kind} {self.node.name!r} has no {attribute}")

    def _resolve_artifact(self) -> None:
        """Compute the artifact path (at request time for a cached derivative, on demand for an EXTERNAL input)."""
        self._require_artifact('artifact path')
        base_artifact_path = self.node.path(self)
        if isinstance(self.node, Derivative):
            # Several keys can share one cache path (see DerivativeRegistry.resolve_cache_artifact_path); an EXTERNAL input's artifact is not managed by the cache and is simply its own path
            artifact_path = self.registry.resolve_cache_artifact_path(base_artifact_path, self.key())
        else:
            artifact_path = base_artifact_path
        self._base_artifact_path = base_artifact_path
        self._artifact_path = artifact_path

    @property
    def base_artifact_path(self) -> Path:
        """Base artifact path before any cache-path disambiguation."""
        if self._base_artifact_path is None:
            self._resolve_artifact()
        return self._base_artifact_path

    @property
    def artifact_path(self) -> Path:
        """Resolved artifact path for this request."""
        if self._artifact_path is None:
            self._resolve_artifact()
        return self._artifact_path

    @property
    def manifest_path(self) -> Path:
        """Resolved manifest path for this request."""
        if self._manifest_path is None:
            self._manifest_path = self.registry.manifest_path(self.artifact_path, self.node.name)
        return self._manifest_path

    def key(self) -> dict[str, Any]:
        """Return the normalized cache key for this request."""
        if self._key is None:
            self._require_artifact('cache key')
            # Canonicalize here so key() implementations need not: a key that
            # only became canonical through the manifest JSON round-trip would
            # never equal its stored form and silently recompute on every run.
            self._key = self.registry.canonicalize(self.node.key(self))
        return self._key

    @property
    def artifact_metadata(self) -> dict[str, Any]:
        """Serializer metadata for the current derivative artifact, if any."""
        if self._artifact_metadata is not None:
            return self._artifact_metadata
        if not isinstance(self.node, Derivative):
            return {}
        manifest = self._manifest()
        if manifest is None:
            return {}
        return manifest.artifact_metadata

    @property
    def declared_dependencies(self) -> dict[str, Dependency]:
        """Declared dependencies for the current build, keyed by label.

        Only available during :meth:`Derivative.build`; raises
        :class:`RuntimeError` if called outside a build context.
        """
        if self._build_deps is None:
            raise RuntimeError("declared_dependencies is only available during build()")
        return self._build_deps

    def _manifest(self) -> ArtifactManifest | None:
        return self.registry.read_manifest(self.manifest_path)

    def _current_manifest(
            self,
            fingerprint: dict[str, Any],
            dependencies: dict[str, Any],
            software: dict[str, Any] | None = None,
    ) -> ArtifactManifest:
        """Manifest describing this request's artifact, given its fingerprint and dependency entries.

        ``software`` defaults to the versions running now; a validity check
        passes the stored manifest's entry instead, so a refreshed manifest
        keeps recording the software that built the artifact.
        """
        resolve_state, resolve_options = self._resolve_context()
        if software is None:
            software = {'eelbrain_cache_schema': str(MANIFEST_SCHEMA_VERSION), 'mne': mne.__version__}
        return ArtifactManifest(
            schema_version=MANIFEST_SCHEMA_VERSION,
            derivative=self.node.name,
            derivative_version=self.node.version,
            key=self.key(),
            fingerprint=fingerprint,
            dependencies=dependencies,
            cache_policy=self.node.cache_policy.value,
            software=software,
            artifact_metadata=self._artifact_metadata or {},
            resolve_state=resolve_state,
            resolve_options=resolve_options,
        )

    def _check_valid(
            self,
            manifest: ArtifactManifest,
    ) -> CacheInvalidation | None:
        """Return why ``manifest`` is stale for this request, or ``None`` if valid."""
        self._require_derivative()
        # The stored software and artifact metadata are kept: they describe the artifact as built, which this check does not change
        self._artifact_metadata = manifest.artifact_metadata
        current = self._current_manifest(self.current_fingerprint(), self.dependency_fingerprints(stored=manifest.dependencies), manifest.software)
        reason = compare_manifests(manifest, current)
        if reason is None and not self.registry._readonly and (current.dependencies != manifest.dependencies or manifest.resolve_state is None):
            # A quick fingerprint drifted while the full fingerprint still
            # matched (e.g. a touched file). Persist the refreshed dependency
            # entries so future checks take the quick path again.
            self.registry.write_manifest(self.manifest_path, current)
        return reason

    def is_valid(self) -> bool:
        """Return whether this request already has a valid artifact."""
        return self.node.is_valid(self)

    def _dependency_map(self) -> dict[str, Dependency]:
        """Declared dependencies keyed by label, rejecting duplicate labels."""
        out: dict[str, Dependency] = {}
        for dep in self.node.dependencies(self):
            label = dep.label or dep.name
            if label in out:
                raise RuntimeError(f"Duplicate dependency label {label!r} for node {self.node.name!r}")
            out[label] = dep
        return out

    @contextmanager
    def _build_deps_context(self):
        if self._build_deps is None:
            self._build_deps = self._dependency_map()
        self._build_deps_depth += 1
        try:
            yield
        finally:
            self._build_deps_depth -= 1
            if self._build_deps_depth == 0:
                self._build_deps = None

    def _resolve_dependency(self, dep: Dependency) -> Request[Any]:
        """Resolve one declared edge relative to this request's state, checking key-field coverage."""
        child = self.registry.resolve(dep.name, state={**self._state, **(dep.state or {})}, options=dep.options)
        self.registry._check_edge_key_coverage(self, dep, child)
        return child

    def _dependency_handles(self) -> list[tuple[Dependency, Request[Any]]]:
        """Resolve every declared edge to ``(dependency, child request)`` pairs."""
        with self._build_deps_context():
            return [(dep, self._resolve_dependency(dep)) for dep in self._build_deps.values()]

    def _tree_identity(self) -> str:
        """Stable id for the artifact/value this request resolves to.

        Derived from the node's effective key (key fields and key options,
        both context-sensitive), not the full request state or view options,
        so requests that differ only in key-irrelevant state or in view options
        share one identity.
        """
        if self.node.cache_policy is CachePolicy.NEVER:
            content = {
                'state': self.key_state,
                'options': self.registry.canonicalize(self.options),
            }
        else:
            content = {'key': self.key()}
        return json.dumps({'name': self.node.name, **content}, sort_keys=True, separators=(',', ':'))

    def dependency_tree(self, view: str | None = None) -> DependencyTree:
        """Dependency tree of this request for display.

        Since dependency edges are context-sensitive, the tree describes this
        resolved request; enumerating the edges may load upstream artifacts
        that a node needs for that (e.g. events for TRF predictors).

        Parameters
        ----------
        view
            Named view that would be loaded from this request (shown on the root; it does not affect the tree).

        Returns
        -------
        tree
            Tree whose ``repr`` is an ASCII rendering; in Jupyter notebooks it
            displays as a graphviz flow chart when the optional ``graphviz``
            package is installed (see :class:`~eelbrain._experiment.derivative_cache.dependency_tree.DependencyTree`).
        """
        seen = set()

        def make_node(handle: Request[Any], dep: Dependency | None) -> DependencyTreeNode:
            node = handle.node
            if isinstance(node, Derivative):
                kind = 'uncached' if node.cache_policy is CachePolicy.NEVER else 'derivative'
            else:
                kind = 'input'
            if dep is None:
                node_options = self.registry.canonicalize({**handle.options, **handle.view_options})
            else:
                node_options = self.registry.canonicalize(dep.options) if dep.options else {}
            identity = handle._tree_identity()
            tree_node = DependencyTreeNode(
                name=node.name,
                kind=kind,
                label=dep.label if dep and dep.label and dep.label != dep.name else None,
                key=handle.key() if kind == 'derivative' else None,
                state=self.registry.canonicalize(dep.state) if dep and dep.state else {},
                options=node_options,
                view=dep.view if dep else view,
                identity=identity,
                seen=identity in seen,
            )
            if tree_node.seen:
                return tree_node
            seen.add(identity)
            for child_dep, child_handle in handle._dependency_handles():
                tree_node.children.append(make_node(child_handle, child_dep))
            return tree_node

        return DependencyTree(make_node(self, None))

    def load_artifact(self) -> T:
        """Load or build the underlying derivative artifact without view shaping."""
        derivative = self._require_derivative()
        use_cache = derivative.cache_policy is not CachePolicy.NEVER
        if use_cache:
            manifest = self._manifest()
            artifact_exists = self.artifact_path.exists()
            if manifest is None:
                reason = None if not artifact_exists else CacheInvalidation('missing_manifest')
            elif not artifact_exists:
                reason = CacheInvalidation('missing_artifact')
            else:
                reason = self.registry._validation_reason(self, manifest)
            if manifest is not None and artifact_exists and reason is None:
                self._artifact_metadata = manifest.artifact_metadata
                derivative.log_cache_hit(self, self.artifact_path)
                with self._state_check_context():
                    return derivative.load(self, self.artifact_path)
            if artifact_exists and derivative.protected and not self.has_control(ALLOW_PROTECTED_OVERWRITE):
                raise ProtectedArtifactError(derivative.name, self.artifact_path)
            if reason is None:
                derivative.log_cache_build(self, self.artifact_path)
            else:
                derivative.log_cache_recompute(self, self.artifact_path, reason)

        with self._build_deps_context(), self.registry._node_warning_context(self), self._state_check_context():
            artifact = derivative.build(self)
        if not use_cache:
            self._artifact_metadata = self.registry.canonicalize(derivative.artifact_metadata(self, artifact))
            return artifact
        return self.save_artifact(artifact)

    def save_artifact(self, artifact: T, provenance: JobProvenance | None = None) -> T:
        """Persist a built artifact and write its manifest; return the reloaded artifact.

        Shared by :meth:`load_artifact` and by off-host execution (an externally
        computed result re-united with its cache entry, e.g. via
        :meth:`~eelbrain._experiment.derivative_cache.job.JobSpec.save_result`).

        Parameters
        ----------
        artifact
            The value to persist.
        provenance
            What the inputs looked like when a job read them, for a result
            computed off-host; the artifact is filed under these rather than
            under the current inputs, which may have moved on. Omitted for an
            artifact built in place, which records the inputs the build just
            read.
        """
        derivative = self._require_derivative()
        self._artifact_metadata = self.registry.canonicalize(derivative.artifact_metadata(self, artifact))
        if provenance is not None:
            # A job result reaches here without passing through load_artifact's
            # protected check, so repeat it: a protected artifact is never
            # overwritten without explicit authorization. Only on this path -- an
            # in-place build was already checked before building, and for an
            # ExternalArtifactDerivative the file existing here means build() just
            # wrote it.
            if self.artifact_path.exists() and derivative.protected and not self.has_control(ALLOW_PROTECTED_OVERWRITE):
                raise ProtectedArtifactError(derivative.name, self.artifact_path)
            dependencies = provenance.dependencies
            fingerprint = provenance.fingerprint
        else:
            dependencies = self.dependency_fingerprints()
            fingerprint = self.current_fingerprint()
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        derivative.save(self, self.artifact_path, artifact)
        manifest = self._current_manifest(fingerprint, dependencies)
        self.registry.write_manifest(self.manifest_path, manifest)
        if provenance is None:
            # Only an in-place build is guaranteed to be up-to-date; a job result may already be stale
            self.registry._record_valid(self)
        with self._state_check_context():
            return derivative.load(self, self.artifact_path)

    def load(
            self,
            name: str | None = None,
            state: dict[str, str] | None = None,
            options: dict[str, Any] | None = None,
            *,
            view: str | None = None,
            controls: frozenset[str] | set[str] | tuple[str, ...] = (),
    ):
        """Load this request, or a named dependency relative to this request's state.

        Parameters
        ----------
        name
            Registered node name to load as a dependency. When omitted or
            ``None``, the current request itself is materialized.
        state
            State overrides merged on top of the current request's state
            before resolving the dependency. Only valid when ``name`` is
            given.
        options
            Option overrides for the target node. Only valid when ``name`` is
            given; use :meth:`options_for` to forward options from the current
            request.
        view
            Named view to load instead of the node's default return value.
            Resolved through :meth:`DependencyNode.load_view` on the target
            node.
        controls
            Explicit execution controls forwarded to the nested load. Controls
            are never inherited implicitly; pass them only when the nested load
            genuinely requires them.

        Returns
        -------
        value
            The loaded artifact after view-option shaping, or the result of
            :meth:`DependencyNode.load_view` when ``view`` is given.

        Notes
        -----
        When loading the current request (``name`` is ``None``), only
        ``view`` is accepted; passing ``state``, ``options``, or ``controls``
        raises :class:`TypeError`.
        """
        # A dependency load is profiled by the dependency's own load()
        profile = self.registry._profile_load(self) if name is None else nullcontext()
        with self.registry._load_context(), profile:
            return self._load(name, state, options, view=view, controls=controls)

    def _resolve_target(
            self,
            name: str,
            state: dict[str, str] | None,
            options: dict[str, Any] | None,
            controls: frozenset[str] | set[str] | tuple[str, ...],
            view: str | None,
            caller: str,  # Method name for error messages ('load' or 'ensure').
    ) -> tuple[Request, str | None]:
        """Resolve a named dependency to its request and the view to apply to it.

        Inside :meth:`Derivative.build` the target must be a declared
        dependency and its view, state, and options come from that
        :class:`Dependency` rather than from the call site; outside a build the
        caller supplies them.
        """
        if self._build_deps is not None:
            if name not in self._build_deps:
                declared = sorted(self._build_deps)
                raise RuntimeError(f"{self.node.name!r} called ctx.{caller}({name!r}) which is not a declared dependency. Declared: {declared}")
            if view is not None or state is not None or options is not None or controls:
                raise TypeError(f"{self.node.name!r} passed overrides to ctx.{caller}({name!r}); declare view, state, and options on the Dependency instead, and do not override controls here")
            dep = self._build_deps[name]
            return self._resolve_dependency(dep), dep.view
        child = self.registry.resolve(
            name,
            state={**self._state, **(state or {})},
            options=options,
            controls=controls,
        )
        return child, view

    def _load(
            self,
            name: str | None = None,
            state: dict[str, str] | None = None,
            options: dict[str, Any] | None = None,
            *,
            view: str | None = None,
            controls: frozenset[str] | set[str] | tuple[str, ...] = (),
    ):
        if isinstance(name, str):
            child, child_view = self._resolve_target(name, state, options, controls, view, 'load')
            return child.load(view=child_view)

        if state is not None or options is not None or controls:
            raise TypeError("Request.load() without a dependency name only accepts a view override")
        if view is not None:
            with self.registry._node_warning_context(self), self._state_check_context():
                return self.node.load_view(self, view)
        if isinstance(self.node, Input):
            with self.registry._node_warning_context(self), self._state_check_context():
                return self.node.load(self)

        derivative = self._require_derivative()
        with self._build_deps_context():
            artifact = self.load_artifact()
            with self._state_check_context():
                return derivative.apply_view_options(self, artifact)

    def ensure(
            self,
            name: str | None = None,
            state: dict[str, str] | None = None,
            options: dict[str, Any] | None = None,
            *,
            controls: frozenset[str] | set[str] | tuple[str, ...] = (),
    ) -> None:
        """Make sure this request's artifact exists, without loading its value.

        Use this instead of discarding the result of :meth:`load` when only the
        artifact on disk is needed, for example when handing its path to an
        external tool. A valid artifact is left untouched, so unlike
        :meth:`load` this does not pay :meth:`Derivative.load` on a cache hit.

        Parameters
        ----------
        name
            Registered node name to ensure as a dependency. When omitted or
            ``None``, the current request itself is materialized.
        state
            State overrides merged on top of the current request's state
            before resolving the dependency. Only valid when ``name`` is
            given.
        options
            Option overrides for the target node. Only valid when ``name`` is
            given.
        controls
            Explicit execution controls forwarded to the nested request. Only
            valid when ``name`` is given.

        Notes
        -----
        This is a derivative-only operation; it raises :class:`TypeError` when
        the target is an :class:`Input`, which has no artifact to materialize.
        Views are irrelevant here and are ignored: they shape a loaded value,
        not the artifact this builds.

        During a read-only scan (cache garbage collection) nothing is built:
        a stale artifact is left as it is.
        """
        with self.registry._load_context():
            self._ensure(name, state, options, controls=controls)

    def _ensure(
            self,
            name: str | None = None,
            state: dict[str, str] | None = None,
            options: dict[str, Any] | None = None,
            *,
            controls: frozenset[str] | set[str] | tuple[str, ...] = (),
    ) -> None:
        if isinstance(name, str):
            child, _ = self._resolve_target(name, state, options, controls, None, 'ensure')
            child._ensure()
            return

        if state is not None or options is not None or controls:
            raise TypeError("Request.ensure() without a dependency name takes no overrides")
        if self.registry._readonly or self.is_valid():
            return
        with self._build_deps_context():
            self.load_artifact()


class DerivativeRegistry:
    """Registry and resolver for dependency nodes bound to one experiment root."""

    def __init__(self, root: str | Path, log: logging.Logger, datatype: str = 'meg'):
        self.root = Path(root)
        self.log = log
        self.datatype = datatype
        self.deriv_dir = self.root / DERIV_DIR
        self.cache_dir = self.root / CACHE_DIR
        self._nodes: dict[str, DependencyNode[Any]] = {}
        # When True, cache validation must not write anything (no manifest
        # refresh, no disambiguation sidecars, no VersionedInput references).
        # Set by _readonly_context() during a garbage-collection scan.
        self._readonly = False
        # Reuse cache-validity results within one top-level Request.load().
        # Artifacts themselves are not shared because callers can mutate them.
        self._validation_cache: ContextVar[dict[tuple[str, str], CacheInvalidation | None] | None] = ContextVar(f'{type(self).__name__}-{id(self)}-validation-cache', default=None)
        # Reuse dependency descriptions within one top-level Request.load(),
        # as (stored entry, description) pairs for each (request, view); see
        # Request.describe_dependency. Descriptions can derive from artifacts,
        # so the cache is cleared whenever a manifest is written.
        self._description_cache: ContextVar[dict[tuple[str, str | None], list[tuple[dict[str, Any] | None, dict[str, Any]]]] | None] = ContextVar(f'{type(self).__name__}-{id(self)}-description-cache', default=None)
        # Log where each top-level load spends its time (see LoadProfile); off by
        # default, because the measurement is only worth taking when it is read.
        self.profile_loads = False
        self._load_profile: ContextVar[LoadProfile | None] = ContextVar(f'{type(self).__name__}-{id(self)}-load-profile', default=None)

    @contextmanager
    def _load_context(self):
        """Share cache-validity results and dependency descriptions across one nested request load."""
        if self._validation_cache.get() is not None:
            yield
            return
        token = self._validation_cache.set({})
        description_token = self._description_cache.set({})
        with user_activity:
            try:
                yield
            finally:
                self._validation_cache.reset(token)
                self._description_cache.reset(description_token)

    @contextmanager
    def _profile_load(self, ctx: Request) -> Iterator[None]:
        """Time one load of ``ctx``, and log where the outermost one spent its time.

        A no-op unless :attr:`profile_loads` is set; see :class:`LoadProfile`.
        """
        if not self.profile_loads:
            yield
            return
        profile = self._load_profile.get()
        outermost = profile is None
        if outermost:
            profile = LoadProfile()
            token = self._load_profile.set(profile)
        try:
            with profile.measure(ctx.node.name):
                yield
        finally:
            if outermost:
                self._load_profile.reset(token)
                self.log.debug(f"Load {ctx.node.name} in {profile.total:.3f} s: {profile.summary()}")

    @staticmethod
    def _validation_key(ctx: Request) -> tuple[str, str]:
        return ctx.node.name, _full_cache_key_digest(ctx.key())

    def _validation_reason(self, ctx: Request, manifest: ArtifactManifest) -> CacheInvalidation | None:
        """Validate once per artifact during a nested request load."""
        cache = self._validation_cache.get()
        if cache is None:
            return ctx._check_valid(manifest)
        key = self._validation_key(ctx)
        if key not in cache:
            cache[key] = ctx._check_valid(manifest)
        return cache[key]

    def _record_valid(self, ctx: Request) -> None:
        """Record a manifest written during the current load as valid."""
        if (cache := self._validation_cache.get()) is not None:
            cache[self._validation_key(ctx)] = None

    @contextmanager
    def _readonly_context(self):
        """Suppress all incidental cache writes during validation (used by :meth:`scan_cache`)."""
        already = self._readonly
        self._readonly = True
        try:
            yield
        finally:
            self._readonly = already

    def register(self, node: DependencyNode[Any]) -> None:
        if node.name in self._nodes:
            raise RuntimeError(f"Dependency node {node.name!r} already registered")
        if not isinstance(node, (Derivative, Input)):
            raise TypeError(f"Unsupported node type: {type(node)!r}")
        self._nodes[node.name] = node

    def _get_node(self, name: str) -> DependencyNode[Any]:
        try:
            return self._nodes[name]
        except KeyError:
            raise RuntimeError(f"Unknown dependency {name!r}") from None

    def resolve(
            self,
            name: str,
            state: dict[str, str] | None = None,
            options: dict[str, Any] | None = None,
            controls: frozenset[str] | set[str] | tuple[str, ...] = (),
    ) -> Request[Any]:
        node = self._get_node(name)
        node_options = {} if options is None else dict(options)
        undeclared = set(node_options).difference(node.declared_options())
        if undeclared:
            keys = ', '.join(repr(key) for key in sorted(undeclared))
            raise TypeError(f"{node.name!r} got undeclared option(s): {keys}")
        options = {name: _option_default(spec) for name, spec in node.key_options.items()}
        view_options = {name: _option_default(spec) for name, spec in node.view_options.items()}
        for key, value in node_options.items():
            if key in options:
                options[key] = value
            else:
                view_options[key] = value
        return Request(
            node=node,
            registry=self,
            state={**(state or {}), **node.fixed_state},
            options=options,
            view_options=view_options,
            controls=controls,
            provided_key_options=frozenset(node_options).intersection(node.key_options),
        )

    @contextmanager
    def _node_warning_context(self, ctx: Request):
        """Capture warnings during one input load or derivative build, writing new ones once to an experiment log file."""
        node = ctx.node
        if isinstance(node, Input):
            path = node.path(ctx)
            if path.is_relative_to(self.root):
                path = path.relative_to(self.root)
            item = str(path)
        else:
            item = node.name
        warning_list: list[tuple[Warning, str, list[str]]] = []
        recorded: set[tuple[str, str]] = set()

        def showwarning(message, category, filename, lineno, file=None, line=None):
            # Only the first occurrence of a warning is kept (see below); a warning issued in a loop must not extract its stack every time
            if (category.__name__, str(message)) in recorded:
                return
            recorded.add((category.__name__, str(message)))
            # Record the full stack: libraries such as MNE attribute the warning to the first frame outside their own namespace, which hides the path within the library
            stack = [f'{frame.filename}:{frame.lineno} in {frame.name}' for frame in traceback.extract_stack()[:-1] if frame.filename != warnings.__file__]
            warning_list.append((message, f'{filename}:{lineno}', stack))

        with warnings.catch_warnings():
            warnings.simplefilter('always')
            warnings.filterwarnings('ignore', r'unclosed file ', ResourceWarning)
            warnings.showwarning = showwarning
            yield
        if not warning_list:
            return
        state = json.dumps({key: ctx.state[key] for key in ctx.key_fields if key in ctx.state}, default=str)
        details_path = Path(self.root) / LOG_DIR / f'{node.name}-warnings.toml'
        details_path.parent.mkdir(parents=True, exist_ok=True)
        entries = _read_warning_log(details_path)
        seen = {(entry['item'], entry['category'], entry['message'], entry.get('state', '')) for entry in entries}
        new_entries = []
        for message, location, stack in warning_list:
            category = message.__class__.__name__
            text = str(message)
            key = (item, category, text, state)
            if key in seen:
                continue
            seen.add(key)
            entry = {'item': item, 'category': category, 'message': text, 'state': state, 'location': location, 'stack': stack}
            entries.append(entry)
            new_entries.append(entry)
        if not new_entries:
            return
        _write_warning_log(details_path, f"Warnings emitted during {node.name}.\n", entries)
        count = len(new_entries)
        noun = 'warning was' if count == 1 else 'warnings were'
        self.log.warning("%s new %s issued during %s (%s; first: %s at %s). Full details were written to %s. Previously recorded %s warnings will be suppressed in the terminal for this experiment.", count, noun, node.name, state, new_entries[0]['message'], new_entries[0]['location'], details_path, node.name)

    def describe_artifact_path(self, path: str | Path) -> str:
        artifact_path = Path(path)
        if self.is_cache_artifact(artifact_path):
            return str(artifact_path.relative_to(self.cache_dir))
        try:
            return str(artifact_path.relative_to(self.root))
        except ValueError:
            return str(artifact_path)

    def _read_cache_disambiguation(self, path: Path) -> dict[str, str]:
        sidecar_path = _cache_disambiguation_path(path)
        if not sidecar_path.exists():
            return {}
        try:
            data = json.loads(sidecar_path.read_text())
        except (OSError, ValueError) as error:
            self.log.debug("Treating unreadable disambiguation sidecar %s as empty (%s)", sidecar_path, error)
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(key): value for key, value in data.items() if isinstance(value, str)}

    def _write_cache_disambiguation(self, path: Path, data: dict[str, str]) -> None:
        sidecar_path = _cache_disambiguation_path(path)
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(sidecar_path, json.dumps(data, sort_keys=True, indent=2))

    def resolve_cache_artifact_path(
            self,
            artifact_path: Path,
            key: dict[str, Any],  # Canonical derivative key (see Request.key()).
    ) -> Path:
        if not self.is_cache_artifact(artifact_path):
            return artifact_path

        digest = _full_cache_key_digest(key)
        mapping = self._read_cache_disambiguation(artifact_path)
        suffix = mapping.get(digest)
        if suffix is not None:
            return _disambiguated_cache_artifact_path(artifact_path, suffix)

        if not artifact_path.exists():
            return artifact_path

        manifest = self.read_manifest(self.manifest_path(artifact_path))
        if manifest is None or manifest.key == key:
            return artifact_path

        used_suffixes = set(mapping.values())
        index = 1
        while True:
            suffix = f"_alt-{index}"
            if suffix not in used_suffixes:
                break
            index += 1

        if not self._readonly:
            mapping[digest] = suffix
            self._write_cache_disambiguation(artifact_path, mapping)
        return _disambiguated_cache_artifact_path(artifact_path, suffix)

    def _check_edge_key_coverage(self, ctx: Request, dep: Dependency, dep_ctx: Request) -> None:
        """Validate that a dependency's key fields are determined by this edge.

        Every state field in the child's effective key must be pinned on the
        edge (``dep.state`` or the child's :attr:`~DependencyNode.fixed_state`)
        or covered by the parent's own identity (its effective key fields,
        :attr:`~DependencyNode.fixed_state`, or — for a cached parent — its
        cache key). A gap means the parent's cache slot does not distinguish
        values of a field the child's output depends on, so the parent artifact
        would silently share one slot across those values (see the module
        docstring on silent cache-slot sharing).

        Parameters
        ----------
        ctx
            Request for the parent node whose dependencies are being resolved.
        dep
            The dependency edge being validated.
        dep_ctx
            Resolved child request for ``dep``.
        """
        child = dep_ctx.node
        # collect child key fields
        fields = set(dep_ctx.key_fields)
        # collect parent key fields
        pinned = set(dep.state or ()) | set(child.fixed_state)
        parent = ctx.node
        parent_fields = ctx.key_fields
        coverage = set(parent_fields) | set(parent.fixed_state)
        missing = fields.difference(pinned | coverage)
        if missing:
            raise RuntimeError(f"{parent.name!r} depends on {child.name!r}, whose output depends on state field(s) {missing}, but {parent.name!r} neither keys or pins these on this edge. Fix by adding {missing} to {parent.name!r}.key_fields, or pin it via Dependency({child.name!r}, state=...).")

    def is_cache_artifact(self, path: Path) -> bool:
        return path.is_relative_to(self.cache_dir)

    def manifest_path(self, artifact_path: Path, node_name: str | None = None) -> Path:
        if self.is_cache_artifact(artifact_path):
            return Path(f"{artifact_path}{MANIFEST_SUFFIX}")

        # External (user-managed) artifact: mirror the manifest under the owning derivative's node directory in the cache
        assert node_name is not None, "node_name is required for external artifacts"
        relative = artifact_path.relative_to(self.deriv_dir)
        relative = relative.relative_to(relative.parts[0])
        return self.cache_dir / node_name / relative.parent / f"{relative.name}{MANIFEST_SUFFIX}"

    def read_manifest(self, path: str | Path) -> ArtifactManifest | None:
        """Read a manifest, returning ``None`` when it is missing or unreadable.

        An unreadable manifest (corrupt JSON, e.g. from an interrupted write,
        or an incompatible structure from an old schema) means the artifact
        cannot be validated, which is equivalent to a missing manifest: the
        artifact will be rebuilt.
        """
        manifest_path = Path(path)
        if not manifest_path.exists():
            return None
        try:
            data = json.loads(manifest_path.read_text())
            manifest = ArtifactManifest.from_dict(data)
        except (OSError, ValueError, TypeError, AttributeError) as error:
            self.log.debug("Treating unreadable manifest %s as missing (%s)", manifest_path, error)
            return None
        # Normalize stored fingerprints
        node = self._nodes.get(manifest.derivative)
        if node is not None and isinstance(manifest.fingerprint, dict):
            node.normalize_stored_fingerprint(manifest.fingerprint)
        if isinstance(manifest.dependencies, dict):
            if node is not None:
                node.normalize_stored_dependencies(manifest.dependencies)
            self._normalize_dependency_fingerprints(manifest.dependencies)
        return manifest

    def _normalize_dependency_fingerprints(self, dependencies: dict[str, Any]) -> None:
        for entry in dependencies.values():
            if not isinstance(entry, dict):
                continue
            entry.pop('kind', None)  # recorded before 0.43 and ignored since; dropped so that a mismatch report names the actual difference
            node = self._nodes.get(entry.get('name'))
            fingerprint = entry.get('fingerprint')
            if node is not None and isinstance(fingerprint, dict):
                node.normalize_stored_fingerprint(fingerprint)
            sub = entry.get('dependencies')
            if isinstance(sub, dict):
                if node is not None:
                    node.normalize_stored_dependencies(sub)
                self._normalize_dependency_fingerprints(sub)

    def write_manifest(self, path: str | Path, manifest: ArtifactManifest) -> None:
        manifest_path = Path(path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(manifest_path, json.dumps(manifest.to_dict(), sort_keys=True, separators=(',', ':')))
        if (cache := self._description_cache.get()) is not None:
            cache.clear()

    def scan_cache(self, revalidate: bool = True) -> GCReport:
        """Classify every file in the cache directory without modifying anything.

        Parameters
        ----------
        revalidate
            Reconstruct each cached request from its manifest and re-validate
            it against the current pipeline configuration (detects artifacts
            whose key is unchanged but whose configuration definitions
            changed). Set to ``False`` for a faster, structural-only scan.

        See Also
        --------
        GCReport.collect : delete the files a scan flags
        """
        from .garbage_collection import scan_cache
        return scan_cache(self, revalidate)

    @staticmethod
    def canonicalize(value: Any) -> Any:
        """Recursively convert ``value`` to a JSON-serializable, stable form.

        The output is suitable for fingerprints, keys, and manifests: dicts are
        sorted by key, sets are sorted, numpy scalars are unwrapped, and
        :class:`~pathlib.Path` objects become strings. Unrecognized types fall back to
        ``repr()``.

        Domain-specific types handled here (:class:`~eelbrain.Var`,
        :class:`~eelbrain.NDVar`, :class:`~eelbrain.Factor`,
        :class:`~eelbrain.Interaction`) are an
        intentional coupling between the cache
        kernel and the Eelbrain data model; they allow fingerprints and keys to
        contain arbitrary data objects without callers having to pre-serialize
        them.

        Other rich objects (such as :class:`~eelbrain._experiment.configuration.Configuration`) participate by defining ``_cache_form_()``,
        returning a simple (canonicalizable) representation of the object's
        identity. For objects used as key-tier option values, the owning node
        should declare the option with an :class:`OptionSpec` whose
        ``normalize`` accepts both the object and this form, so that a request
        reconstructed from a stored manifest (offline revalidation) re-parses
        the value into the rich object.
        """
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        cache_form = getattr(value, '_cache_form_', None)
        if cache_form is not None:
            return DerivativeRegistry.canonicalize(cache_form())
        if isinstance(value, Var):
            return DerivativeRegistry.canonicalize(value.x.tolist())
        if isinstance(value, NDVar):
            return {'name': value.name, 'dims': [repr(dim) for dim in value.dims], 'x': DerivativeRegistry.canonicalize(value.x)}
        if isinstance(value, (Factor, Interaction)):
            return DerivativeRegistry.canonicalize(list(value))
        if isinstance(value, np.ndarray):
            return DerivativeRegistry.canonicalize(value.tolist())
        if isinstance(value, dict):
            return {str(k): DerivativeRegistry.canonicalize(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
        if isinstance(value, (list, tuple)):
            return [DerivativeRegistry.canonicalize(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (set, frozenset)):
            return sorted(DerivativeRegistry.canonicalize(v) for v in value)
        if hasattr(value, 'item'):
            try:
                return value.item()
            except Exception:
                return repr(value)
        return repr(value)


def file_fingerprint(
        root: str | Path,
        path: str | Path,
        digest: bool = False,
        metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fingerprint one input path using a project-relative location when possible.

    Parameters
    ----------
    root
        Project root directory; ``path`` is stored relative to it when possible, so that fingerprints remain valid when the project is moved.
    path
        The file (or directory) to fingerprint.
    digest
        Include a SHA-1 digest of the file's content (by default, only size and modification time are used).
    metadata
        Additional information to store in the fingerprint.
    """
    root = Path(root)
    path = Path(path)
    try:
        relative = str(path.relative_to(root))
    except ValueError:
        relative = str(path)
    out = {'path': relative, 'exists': path.exists(), 'size': None, 'mtime': None, 'digest': None, 'metadata': metadata or {}}
    if out['exists']:
        stat = path.stat()
        out['size'] = stat.st_size
        out['mtime'] = stat.st_mtime
        if digest and path.is_file():
            out['digest'] = hashlib.sha1(path.read_bytes()).hexdigest()
    return out
