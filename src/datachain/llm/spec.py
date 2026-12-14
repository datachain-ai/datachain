import logging
import re
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args, get_origin

from pydantic import BaseModel, ValidationError

from datachain import json
from datachain.lib.data_model import unwrap_optional
from datachain.lib.udf import BindContext, BoundSpec
from datachain.lib.utils import DataChainParamsError
from datachain.llm import engine
from datachain.llm.content import (
    DEFAULT_FRAMES,
    DEFAULT_MAX_EDGE,
    MEDIA_VALUES,
    Media,
    build_messages,
    build_multi_messages,
    to_text,
    validate_sampling,
)
from datachain.llm.engine import LLMConfigError
from datachain.llm.types import Usage, _UsageCollector, get_usage_collector

if TYPE_CHECKING:
    from datachain.lib.settings import Settings
    from datachain.lib.signal_schema import SignalSchema

logger = logging.getLogger("datachain")

OnError = Literal["raise", "null"]
ON_ERROR_VALUES = get_args(OnError)
ColInput = str | Sequence[str] | Mapping[str, str]

_FATAL_HTTP_STATUSES = frozenset({400, 401, 402, 403, 404, 422})
_FATAL_ERROR_NAMES = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "BadRequestError",
        "InvalidRequestError",
        "UnprocessableEntityError",
        "BudgetExceededError",
        "UnsupportedParamsError",
        "UnsupportedEndpointError",
        "EndpointNotSupportedByModelError",
        "LiteLLMUnknownProvider",
        "MalformedRequestFieldError",
        "MissingMessageRoleError",
        "PaymentRequiredError",
        "ModelNotMappedError",
        "RejectedRequestError",
    }
)
_ROW_BAD_REQUEST_NAMES = frozenset(
    {
        "ContextWindowExceededError",
        "ContentPolicyViolationError",
        "ImageFetchError",
    }
)


def _is_fatal_input_error(exc: Exception) -> bool:
    return isinstance(exc, (ImportError, LLMConfigError, DataChainParamsError))


def _is_fatal_model_error(exc: Exception) -> bool:
    if isinstance(exc, (ImportError, LLMConfigError, DataChainParamsError)):
        return True
    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if "RateLimitError" in mro_names or (mro_names & _ROW_BAD_REQUEST_NAMES):
        return False
    if isinstance(exc, (TypeError, ValueError)) and not isinstance(
        exc, (*json.JSONDecodeError, ValidationError)
    ):
        return True
    resp = getattr(exc, "response", None)
    return bool(
        (mro_names & _FATAL_ERROR_NAMES)
        or getattr(exc, "status_code", None) in _FATAL_HTTP_STATUSES
        or (
            resp is not None
            and getattr(resp, "status_code", None) in _FATAL_HTTP_STATUSES
        )
    )


def _warn_include_usage(include_usage: bool, *, stacklevel: int = 3) -> None:
    if include_usage:
        warnings.warn(
            "include_usage=True is deprecated and will be removed in a future "
            "release; pass usage=dc.llm.usage() in the same .map() instead.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )


def _normalize_multi_col(col: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(col, Mapping):
        if not col:
            raise ValueError("col mapping must not be empty")
        items = tuple(col.items())
        if not all(
            isinstance(k, str) and k and isinstance(v, str) and v for k, v in items
        ):
            raise ValueError(
                "col mapping must map non-empty string labels to column names"
            )
        return items
    if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
        if not col:
            raise ValueError("col sequence must not be empty")
        cols = tuple(col)
        if not all(isinstance(c, str) and c for c in cols):
            raise ValueError("col sequence must contain non-empty column names")
        return tuple((c, c) for c in cols)
    raise ValueError(
        "col must be a column name, sequence of column names, or "
        f"{{label: column}} mapping, got {col!r}"
    )


def _make_multi_runner(
    n_inputs: int,
    has_context: bool,
    _id: tuple,
    invoke: Callable[[tuple[Any, ...], Any], Any],
) -> Callable:
    expected = n_inputs + int(has_context)

    def run(*values, _id=_id):
        if len(values) != expected:
            raise TypeError(
                f"expected {expected} positional arguments, got {len(values)}"
            )
        return invoke(values[:n_inputs], values[n_inputs] if has_context else None)

    run.__defaults__ = (_id,)  # hash_callable reads positional defaults only
    return run


def _element_type(schema: Any) -> tuple[Any, bool]:
    """Return ``(type, is_list)`` splitting ``list[X]`` into element type ``X``."""
    if get_origin(schema) is list:
        args = get_args(schema)
        return (args[0] if args else str), True
    return schema, False


# A value with no custom repr shows its memory address (``<Cls object at 0x...>``),
# which changes each run and would make the cache key unstable.
_DEFAULT_REPR = re.compile(r" object at 0x[0-9a-fA-F]+>")


def _canonical(value: Any) -> Any:
    """Order-independent form of a value, so the cache key is stable across
    processes (``repr`` of a ``set`` or unsorted ``dict`` is not)."""
    if isinstance(value, dict):
        items = ((k, _canonical(v)) for k, v in value.items())
        return tuple(sorted(items, key=lambda kv: repr(kv[0])))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_canonical(v) for v in value), key=repr))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(v) for v in value)
    if _DEFAULT_REPR.search(repr(value)):
        warnings.warn(
            f"llm param {type(value).__name__!r} has no stable repr; it breaks "
            "caching (full recompute every run).",
            stacklevel=2,
        )
    return value


def _snapshot(value: Any) -> Any:
    """Recursively copy plain config containers, leaving opaque objects intact."""
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot(v) for v in value)
    if isinstance(value, set):
        return {_snapshot(v) for v in value}
    return value


def _is_secret_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    k = key.lower()
    hints = ("key", "secret", "password", "authorization", "credential")
    # `_token` as a suffix so `max_tokens` is not treated as a secret;
    # `_per_token` (e.g. LiteLLM's `input_cost_per_token`) is pricing, not a secret.
    return (
        any(s in k for s in hints)
        or k == "token"
        or (k.endswith("_token") and not k.endswith("_per_token"))
    )


def _without_secrets(value: Any) -> Any:
    """Recursively drop credential-like keys so secrets never enter the cache key."""
    if isinstance(value, dict):
        return {
            k: _without_secrets(v) for k, v in value.items() if not _is_secret_key(k)
        }
    if isinstance(value, (list, tuple)):
        return [_without_secrets(v) for v in value]
    return value


_MAX_ERROR_LEN = 240
_MAX_SANITIZE_INPUT_LEN = 4096
_URL_USERINFO_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])([A-Za-z][A-Za-z0-9+.-]{0,15}://)[^/\s?#]+@"
)
_URL_QUERY_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])([A-Za-z][A-Za-z0-9+.-]{0,15}://[^\s?#]+)\?[^\s\"']+"
)
_QUOTED_VALUE = (
    r"(?:\"(?:[^\"\\]|\\.)*(?:\"|$)"
    r"|'(?:[^'\\]|\\.)*(?:'|$)"
    r"|\\?\"(?:[^\"\\]|\\(?!\"))*(?:\\?\"|$)"
    r"|\\?'(?:[^'\\]|\\(?!'))*(?:\\?'|$))"
)
_QUOTED_OR_BARE = r"(?:" + _QUOTED_VALUE + r"|[^\s,;\"']+)"
_AUTH_SECRET_RE = re.compile(
    r"(?i)(?:"
    r"\\?[\"']?\bauthorization\b\\?[\"']?\s*[:=]\s*"
    r"(?:" + _QUOTED_VALUE + r"|(?:[A-Za-z0-9._-]+\s+)?[^\s,;\"'\\]+)"
    r"|\bbearer\s+(?!of\b|auth(?:entication|orization)?\b|token\b)[^\s,;\"']{4,}"
    r"|\\?[\"']?\b(?:[A-Za-z0-9]+[_-]+){0,4}(?:api[_-]?key|secret|password)(?:[_-]+[A-Za-z0-9]+){0,4}\b"
    r"\\?[\"']?\s*[=:]\s*"
    + _QUOTED_OR_BARE
    + r"|\\?[\"']?\b(?:[A-Za-z0-9]+[_-]+){0,4}token\b"
    r"\\?[\"']?\s*[=:]\s*(?!\d+(?:[\s,;)\]}]|$))"
    + _QUOTED_OR_BARE
    + r"|\b(?:sk-[A-Za-z0-9_-]{8,}|sk_live_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{20,}"
    r"|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{12,}|xox[abpr]-[A-Za-z0-9-]{10,}"
    r"|hf_[A-Za-z0-9]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[\w-]+\.[\w-]+\.[\w-]+)\b"
    r")"
)


def _sanitize_error(exc: Exception) -> str:
    msg = str(exc)[:_MAX_SANITIZE_INPUT_LEN]
    msg = _URL_USERINFO_RE.sub(r"\1", msg)
    msg = _URL_QUERY_RE.sub(r"\1?[redacted]", msg)
    msg = _AUTH_SECRET_RE.sub("[redacted]", msg)
    full = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    return full[: _MAX_ERROR_LEN - 3] + "..." if len(full) > _MAX_ERROR_LEN else full


def _validate_call_args(
    *,
    col: ColInput | None,
    context_col: str | None,
    retries: int,
    fallback: str | list[str] | None,
    frames: int,
    max_edge: int,
    params: dict[str, Any],
    reserved: frozenset[str] = engine.RESERVED_PARAMS,
    owner: str = "datachain.llm",
) -> None:
    if context_col is not None:
        if not isinstance(context_col, str) or not context_col:
            raise ValueError("context must be a non-empty column name")
        cols = (
            [col]
            if isinstance(col, str)
            else list(col.values())
            if isinstance(col, Mapping)
            else list(col or ())
        )
        if context_col in cols:
            raise ValueError("col and context must be different columns")
    if not isinstance(retries, int) or isinstance(retries, bool):
        raise ValueError(  # noqa: TRY004 - a config value error, not a type guard
            f"retries must be an int, got {retries!r}"
        )
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    validate_sampling(frames, max_edge)
    if fallback is not None and not (
        isinstance(fallback, str)
        or (isinstance(fallback, list) and all(isinstance(m, str) for m in fallback))
    ):
        raise ValueError(
            "fallback must be a model string or a list of model strings, "
            f"got {fallback!r}"
        )
    bad = reserved & set(params)
    if bad:
        raise ValueError(
            f"these are managed by {owner} and cannot be passed as params: "
            f"{sorted(bad)}"
        )


def _resolve_model(llm: str | None, settings: "Settings", *, op: str) -> str:
    model = llm or settings.llm
    if not model or (isinstance(model, str) and not model.strip()):
        raise LLMConfigError(
            f"no model configured for {op}; set one with "
            '.settings(llm="provider/model") or a per-call llm="provider/model".'
        )
    return model


def _merged_public_params(params: dict[str, Any], llm_params: Any) -> Any:
    merged = {**llm_params, **params} if isinstance(llm_params, dict) else params
    return _canonical(_without_secrets(merged))


def _snapshot_llm_params(llm_params: Any) -> Any:
    return _snapshot(llm_params) if isinstance(llm_params, dict) else llm_params


def _snapshot_fallback(fallback: str | list[str] | None) -> str | list[str] | None:
    return list(fallback) if isinstance(fallback, list) else fallback


def _bind_single_runner(
    has_context: bool,
    _id: Any,
    invoke: Callable[[Any, Any], Any],
    *,
    return_type: Any,
    name: str,
) -> Callable:
    if has_context:

        def run_with_context(value, context, _id=_id):
            return invoke(value, context)

        fn: Callable = run_with_context
    else:

        def run(value, _id=_id):
            return invoke(value, None)

        fn = run

    fn.__annotations__["return"] = return_type
    fn.__name__ = fn.__qualname__ = name
    return fn


def _lazy_params(
    llm_params: Any, extra: dict[str, Any]
) -> Callable[[], dict[str, Any]]:
    resolved: list[dict[str, Any]] = []

    def params() -> dict[str, Any]:
        # Resolve credentials once per worker, then overlay per-call params.
        if not resolved:
            base = llm_params() if callable(llm_params) else llm_params
            if base is not None and not isinstance(base, dict):
                raise TypeError(
                    f"llm_params must resolve to a dict, got {type(base).__name__}"
                )
            resolved.append({**(base or {}), **extra})
        return resolved[0]

    return params


@dataclass
class LLMSpec(BoundSpec):
    """A configured `datachain.llm` operation, used inside `.map()`, `.flat_map()`,
    or `.gen()`.

    Returned by `complete`, `classify`, `score`, and `embed`; not constructed
    directly. The chain binds it to the active settings when the verb runs.
    """

    produces_usage: ClassVar[bool] = True

    kind: Literal["complete", "classify", "score", "embed"]
    col: ColInput
    prompt: str | None = None
    schema: Any = None
    into: list[str] | None = None
    context_col: str | None = None
    type: Media | None = None
    llm: str | None = None
    retries: int = 1
    fallback: str | list[str] | None = None
    include_usage: bool = False
    frames: int = DEFAULT_FRAMES
    max_edge: int = DEFAULT_MAX_EDGE
    on_error: OnError = "raise"
    params: dict[str, Any] = field(default_factory=dict)
    _multi_cols: tuple[tuple[str, str], ...] | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def _validate_col(self) -> None:
        if isinstance(self.col, str):
            return
        if self.kind == "embed":
            raise ValueError("llm.embed() expects a single column name")
        self._multi_cols = _normalize_multi_col(self.col)
        self.col = dict(self._multi_cols)
        input_cols = [c for _, c in self._multi_cols]
        if len(set(input_cols)) != len(input_cols):
            raise ValueError("col must not contain duplicate column names")
        if self.type is not None:
            raise ValueError(
                "type= can only be used with a single column name; "
                "multi-column inputs rely on typed columns"
            )

    def __post_init__(self) -> None:
        self._validate_col()
        if self.schema is not None:
            elem = _element_type(self.schema)[0]
            if not (isinstance(elem, type) and issubclass(elem, BaseModel)):
                raise TypeError(
                    "llm schema must be a pydantic model or list[model], "
                    f"got {self.schema!r}"
                )
        if self.into is not None:
            if not self.into or not all(isinstance(c, str) for c in self.into):
                raise ValueError(
                    "llm.classify(into=...) must be a non-empty list of strings"
                )
            if len(set(self.into)) != len(self.into):
                raise ValueError("llm.classify(into=...) categories must be distinct")
        if self.type is not None and self.type not in MEDIA_VALUES:
            raise ValueError(
                f"type must be 'text', 'image', or 'document', got {self.type!r}"
            )
        if self.on_error not in ON_ERROR_VALUES:
            raise ValueError(
                f"on_error must be 'raise' or 'null', got {self.on_error!r}"
            )
        _validate_call_args(
            col=self.col,
            context_col=self.context_col,
            retries=self.retries,
            fallback=self.fallback,
            frames=self.frames,
            max_edge=self.max_edge,
            params=self.params,
        )

    def _can_fan_out(self) -> bool:
        """`complete(schema=list[...])` can produce many items from one input."""
        return self.kind == "complete" and _element_type(self.schema)[1]

    def output_type(self) -> Any:
        """The value the call yields for one input (``list[Item]`` for a list
        schema). The verb decides shape: ``.map()`` stores it, ``.gen()`` fans it
        out into the element type."""
        if self.kind == "embed":
            return list[float]
        if self.kind == "score":
            return float
        if self.kind == "classify":
            return str
        return self.schema if self.schema is not None else str

    def return_annotation(self, to_many: bool = False) -> Any:
        """Annotation seen by the verb. ``.gen()`` (``to_many``) fans a list schema
        into ``Iterator[Item]``; ``.map()`` keeps the whole value (``list[Item]`` or
        a scalar), optional since a ``None`` input yields ``None``.
        ``include_usage`` pairs each value with a ``Usage``."""
        if to_many and self._can_fan_out():
            elem = _element_type(self.schema)[0]
            item = tuple[elem, Usage] if self.include_usage else elem  # type: ignore[valid-type]
            return Iterator[item]  # type: ignore[valid-type]
        out = self.output_type() | None
        return tuple[out, Usage] if self.include_usage else out  # type: ignore[valid-type]

    def identity(self, model: str, llm_params: Any = None) -> tuple:
        """Cache key baked into the UDF hash; changes iff an output-affecting
        input (model, prompt, schema, params, llm_params, ...) changes.

        The schema is keyed by its JSON schema (fields, types, constraints, name);
        a pure validator/serializer-logic edit with unchanged fields will not
        invalidate the cache. A callable ``llm_params`` is resolved per worker at
        runtime (e.g. credentials) and is not part of the key; put output-affecting
        params in the dict form of ``llm_params`` or in per-call kwargs so they are
        captured here. Well-known credential keys are stripped so secrets never
        enter the key. ``retries`` and ``fallback`` are excluded under
        ``on_error="raise"`` (reliability policy, not part of the request) so
        changing them resumes from the checkpoint instead of re-running
        primary-answered rows; under ``on_error="null"`` they enter the key so
        adding a fallback or raising retries replays previously failed ``None``
        rows. ``frames``, ``max_edge``, and ``on_error`` enter the key only when
        changed from their defaults, so keys of existing specs stay stable while
        separating ``on_error="null"`` checkpoints from ``on_error="raise"``.
        """
        schema_repr: Any = None
        if self.schema is not None:
            elem, is_list = _element_type(self.schema)
            if hasattr(elem, "model_json_schema"):
                schema_repr = (_canonical(elem.model_json_schema()), is_list)
            else:
                schema_repr = str(self.schema)
        col_key: Any = self._multi_cols if self._multi_cols is not None else self.col
        key: tuple = (
            self.kind,
            model,
            self.prompt,
            schema_repr,
            tuple(self.into) if self.into else None,
            col_key,
            self.context_col,
            self.type,
            self.include_usage,
            _merged_public_params(self.params, llm_params),
        )
        if (self.frames, self.max_edge) != (DEFAULT_FRAMES, DEFAULT_MAX_EDGE):
            key += (("frames", self.frames), ("max_edge", self.max_edge))
        if self.on_error != "raise":
            fallback_key = (
                tuple(self.fallback)
                if isinstance(self.fallback, list)
                else self.fallback
            )
            key += (
                ("on_error", self.on_error),
                ("retries", self.retries),
                ("fallback", fallback_key),
            )
            if self.include_usage:
                key += (("err_usage", True),)
        return key

    def _resolve_model(self, settings: "Settings") -> str:
        return _resolve_model(self.llm, settings, op=f"llm.{self.kind}()")

    def _build_prompt(self) -> str | None:
        if self.kind == "classify":
            cats = ", ".join(self.into or [])
            base = f"Classify the input into exactly one of: {cats}."
            return f"{base}\n\n{self.prompt}" if self.prompt else base
        if self.kind == "score":
            base = self.prompt or "Score the input."
            return f"{base}\nReturn a single numeric score."
        return self.prompt

    def _run(
        self,
        model: str,
        get_params: Callable[[], dict[str, Any]],
        value: Any,
        context: Any,
        to_many: bool,
        collector: _UsageCollector | None = None,
        signal: str | None = None,
    ) -> Any:
        if collector is not None and signal is not None:
            collector.reset(signal)
        empty = (
            all(v is None for v in value)
            if self._multi_cols is not None
            else value is None
        )
        if empty:  # no input, no model call: propagate None (empty in .gen())
            return self._empty(to_many)
        resolved_params = get_params()
        try:
            payload = self._prepare_input(value, context)
        except Exception as exc:
            if self.on_error != "null" or _is_fatal_input_error(exc):
                raise
            return self._handle_row_error(exc, to_many)
        try:
            result, usage = self._invoke_model(model, resolved_params, payload)
        except Exception as exc:
            if self.on_error != "null" or _is_fatal_model_error(exc):
                raise
            raw_usage = getattr(exc, "usage", None)
            err_usage = raw_usage if isinstance(raw_usage, Usage) else None
            if collector is not None and signal is not None:
                collector.record(signal, err_usage)
            return self._handle_row_error(exc, to_many, err_usage)
        if collector is not None and signal is not None:
            collector.record(signal, usage)
        if to_many:  # .gen(): fan the list out, one row per item
            if not self.include_usage:
                return result
            # per-call tokens on the first row, zero on the rest, so a sum counts once
            rest = Usage(
                model=usage.model,
                cost_usd=0.0 if usage.cost_usd is not None else None,
            )
            return [(item, usage if i == 0 else rest) for i, item in enumerate(result)]
        return (result, usage) if self.include_usage else result

    def _handle_row_error(
        self, exc: Exception, to_many: bool, usage: Usage | None = None
    ) -> Any:
        logger.warning(
            "llm.%s failed for a row, storing None (on_error='null'): %s",
            self.kind,
            _sanitize_error(exc),
        )
        return self._empty(to_many, usage)

    def _empty(self, to_many: bool, usage: Usage | None = None) -> Any:
        if to_many:
            return []
        return (
            (None, usage if usage is not None else Usage())
            if self.include_usage
            else None
        )

    def _prepare_input(self, value: Any, context: Any) -> Any:
        """Encode row input(s) before making a provider call."""
        if self.kind == "embed":
            return to_text(value)
        if self._multi_cols is not None:
            items = [
                (label, v)
                for (label, _), v in zip(self._multi_cols, value, strict=True)
            ]
            return build_multi_messages(
                self._build_prompt(),
                items,
                context,
                frames=self.frames,
                max_edge=self.max_edge,
            )
        return build_messages(
            self._build_prompt(),
            value,
            self.type,
            context,
            frames=self.frames,
            max_edge=self.max_edge,
        )

    def _invoke_model(
        self, model: str, params: dict[str, Any], payload: Any
    ) -> tuple[Any, Usage]:
        """Run the provider call, returning ``(value, usage)``; ``value`` is the
        whole list for a list schema."""
        if self.kind == "embed":
            return engine.embed(model, payload, self.retries, self.fallback, params)
        if self.kind == "classify":
            return engine.classify(
                model,
                payload,
                tuple(self.into or []),
                self.retries,
                self.fallback,
                params,
            )
        if self.kind == "score":
            return engine.score(model, payload, self.retries, self.fallback, params)
        if self.schema is None:
            return engine.complete_text(
                model, payload, self.retries, self.fallback, params
            )
        elem, is_list = _element_type(self.schema)
        if is_list:
            return engine.complete_structured_list(
                model, payload, elem, self.retries, self.fallback, params
            )
        return engine.complete_structured(
            model, payload, self.schema, self.retries, self.fallback, params
        )

    def _validate_target(self, target: Any) -> None:
        """`.map()` always works (a list schema yields a list-valued column).
        `.flat_map()` / `.gen()` need a fan-out-able op (`complete(schema=list[...])`);
        `.agg()` and `.batch_map()` are not supported."""
        if target is None:
            return
        out_batched = getattr(target, "is_output_batched", False)
        in_batched = getattr(target, "is_input_batched", False)
        if in_batched and not out_batched:
            raise LLMConfigError(
                f"llm.{self.kind}() processes one row at a time; use .map(), "
                "not .batch_map(). Configure concurrency with .settings(parallel=N)"
            )
        if not out_batched:
            return  # .map(): 1:1
        if self._can_fan_out():
            if in_batched:  # aggregator
                raise LLMConfigError(
                    f"llm.{self.kind}() cannot aggregate; use .flat_map() / .gen() "
                    "(one row per item) or .map() (one list-valued column)"
                )
        elif out_batched:
            raise LLMConfigError(
                f"llm.{self.kind}() yields one value per row; use .map()"
            )

    def _stamp(self, fn: Any, to_many: bool) -> Callable:
        fn.__annotations__["return"] = self.return_annotation(to_many)
        fn.__name__ = fn.__qualname__ = f"llm_{self.kind}"
        return fn

    def bind(self, ctx: BindContext) -> Callable:
        self._validate_target(ctx.target)
        # Snapshot mutable config so edits after .map(spec) cannot diverge from `_id`.
        spec = replace(
            self,
            col=self.col if self._multi_cols is None else dict(self._multi_cols),
            into=list(self.into) if self.into is not None else None,
            fallback=_snapshot_fallback(self.fallback),
            params=_snapshot(self.params),
        )
        # .gen() fans a list schema into rows; .map() keeps the whole value.
        to_many = getattr(ctx.target, "is_output_batched", False)
        model = spec._resolve_model(ctx.settings)
        llm_params = _snapshot_llm_params(ctx.settings.llm_params)
        params = _lazy_params(llm_params, spec.params)

        # `_id` default arg bakes the cache key into the UDF hash (via __defaults__).
        _id = spec.identity(model, llm_params)
        collector = get_usage_collector(ctx)
        signal = ctx.output_name if collector is not None else None
        if spec._multi_cols is not None:

            def invoke(values: tuple[Any, ...], context: Any) -> Any:
                return spec._run(
                    model, params, values, context, to_many, collector, signal
                )

            runner = _make_multi_runner(
                len(spec._multi_cols), spec.context_col is not None, _id, invoke
            )
            return spec._stamp(runner, to_many)

        if spec.context_col:
            if collector is None:

                def run_with_context(value, context, _id=_id):
                    return spec._run(model, params, value, context, to_many)

                return spec._stamp(run_with_context, to_many)

            def run_with_context_usage(value, context, _id=_id):
                return spec._run(
                    model, params, value, context, to_many, collector, signal
                )

            return spec._stamp(run_with_context_usage, to_many)

        if collector is None:

            def run(value, _id=_id):
                return spec._run(model, params, value, None, to_many)

            return spec._stamp(run, to_many)

        def run_usage(value, _id=_id):
            return spec._run(model, params, value, None, to_many, collector, signal)

        return spec._stamp(run_usage, to_many)

    def input_columns(self) -> list[str]:
        if self._multi_cols is not None:
            cols = [c for _, c in self._multi_cols]
        else:
            assert isinstance(self.col, str)
            cols = [self.col]
        return [*cols, self.context_col] if self.context_col else cols

    @property
    def output_count(self) -> int:
        return 2 if self.include_usage else 1

    def validate_output(
        self, output_schema: "SignalSchema", *, is_generator: bool
    ) -> None:
        if is_generator or self.on_error != "null" or not output_schema.values:
            return
        first_name, first_type = next(iter(output_schema.values.items()))
        if not unwrap_optional(first_type)[1]:
            type_name = getattr(first_type, "__name__", repr(first_type))
            raise DataChainParamsError(
                f"on_error='null' requires a nullable output type for "
                f"{first_name!r} (e.g. {type_name} | None) or list "
                f"output=['{first_name}', ...]"
            )


@dataclass(frozen=True)
class UsageSpec(BoundSpec):
    """Companion spec returned by `dc.llm.usage()` for `.map()` / `.fill_map()`."""

    consumes_usage: ClassVar[bool] = True

    signal: str | None = None

    def __post_init__(self) -> None:
        if self.signal is not None and (
            not isinstance(self.signal, str) or not self.signal
        ):
            raise ValueError(
                f"signal must be a non-empty column name or None, got {self.signal!r}"
            )

    def _resolve_sources(self, ctx: BindContext) -> tuple[str, ...]:
        if ctx.target is not None and (
            getattr(ctx.target, "is_output_batched", False)
            or getattr(ctx.target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                "llm.usage() is only supported inside .map() or .fill_map()"
            )
        siblings = ctx.siblings
        if not siblings:
            raise DataChainParamsError(
                "llm.usage() must be used alongside at least one LLM or "
                "evals.judge() entry in the same .map() or .fill_map(), e.g. "
                "chain.map(summary=llm.complete(...), usage=llm.usage())"
            )
        if self.signal is not None:
            if self.signal == ctx.output_name:
                raise DataChainParamsError(
                    f"llm.usage({self.signal!r}) cannot reference its own output column"
                )
            if self.signal not in siblings:
                available = sorted(k for k in siblings if k != ctx.output_name)
                raise DataChainParamsError(
                    f"llm.usage({self.signal!r}) references unknown signal "
                    f"{self.signal!r}; available in this .map() / .fill_map(): "
                    f"{available}"
                )
            if not getattr(siblings[self.signal], "produces_usage", False):
                raise DataChainParamsError(
                    f"llm.usage({self.signal!r}) target {self.signal!r} is not an "
                    "LLM or evals.judge() spec"
                )
            return (self.signal,)
        producers = tuple(
            k for k, v in siblings.items() if getattr(v, "produces_usage", False)
        )
        if not producers:
            raise DataChainParamsError(
                "llm.usage() requires at least one LLM or evals.judge() entry "
                "in the same .map() or .fill_map()"
            )
        return producers

    def input_columns(self) -> list[str]:
        return []

    @property
    def output_count(self) -> int:
        return 1

    def bind_columns(self, ctx: BindContext) -> list[str]:
        return list(self._resolve_sources(ctx))

    def bind(self, ctx: BindContext) -> Callable:
        sources = self._resolve_sources(ctx)
        collector = get_usage_collector(ctx)
        if collector is None:
            raise DataChainParamsError(
                "llm.usage() is only supported inside .map() or .fill_map()"
            )

        def _read_usage(*_ignored: Any) -> Usage:
            return collector.read(sources)

        _read_usage.__name__ = _read_usage.__qualname__ = "llm_usage"
        return _read_usage
