import codecs
import functools
import hashlib
import inspect
import io
import json
import math
import re
import sys
import tempfile
import types
import wave
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import AliasChoices, AliasPath, BaseModel, ValidationError
from pydantic.fields import FieldInfo

from datachain.checks.security import _MAX_CHECK_DETAILS
from datachain.checks.spec import CheckSpec
from datachain.checks.types import Check
from datachain.hash_utils import hash_callable
from datachain.lib.file import AudioFile, File, ImageFile, VideoFile

_SCHEMA_FP_VERSION = 4
_MEDIA_FP_VERSION = 3
_HEADER_SNIFF_BYTES = 4096
_STREAM_CHUNK_BYTES = 64 * 1024
_SPOOL_MAX_BYTES = 16 * 1024 * 1024

_IMAGE_EXTS = frozenset(
    {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
)
_UNSUPPORTED_IMAGE_EXTS = frozenset({".svg"})
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
_AUDIO_EXTS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"})
_AV_PREFERRED_AUDIO_EXTS = frozenset({".m4a", ".mp4", ".mov", ".mkv", ".webm"})
_TEXT_EXTS = frozenset({".json", ".jsonl", ".txt", ".csv", ".md", ".log"})

_EXT_EXPECTED_FORMAT: dict[str, tuple[str, frozenset[str]]] = {
    ".jpg": ("jpeg", frozenset({"jpeg"})),
    ".jpeg": ("jpeg", frozenset({"jpeg"})),
    ".png": ("png", frozenset({"png"})),
    ".gif": ("gif", frozenset({"gif"})),
    ".webp": ("webp", frozenset({"webp"})),
    ".bmp": ("bmp", frozenset({"bmp"})),
    ".tif": ("tiff", frozenset({"tiff"})),
    ".tiff": ("tiff", frozenset({"tiff"})),
    ".pdf": ("pdf", frozenset({"pdf"})),
    ".mp4": ("mp4", frozenset({"mp4"})),
    ".mov": ("mov", frozenset({"mp4"})),
    ".m4a": ("m4a", frozenset({"mp4"})),
    ".mkv": ("mkv", frozenset({"mkv", "webm"})),
    ".webm": ("webm", frozenset({"mkv", "webm"})),
    ".avi": ("avi", frozenset({"avi"})),
    ".wav": ("wav", frozenset({"wav"})),
    ".flac": ("flac", frozenset({"flac", "id3"})),
    ".ogg": ("ogg", frozenset({"ogg"})),
    ".mp3": ("mp3", frozenset({"mp3", "id3"})),
}

_SAFE_PYDANTIC_MSG_TYPES: frozenset[str] = frozenset(
    {
        "missing",
        "extra_forbidden",
        "int_parsing",
        "int_type",
        "float_parsing",
        "float_type",
        "bool_parsing",
        "bool_type",
        "string_type",
        "bytes_type",
        "list_type",
        "dict_type",
        "set_type",
        "tuple_type",
        "model_type",
        "none_required",
        "greater_than",
        "greater_than_equal",
        "less_than",
        "less_than_equal",
        "multiple_of",
        "string_too_short",
        "string_too_long",
        "string_pattern_mismatch",
        "too_short",
        "too_long",
        "finite_number",
        "date_parsing",
        "datetime_parsing",
        "uuid_parsing",
        "url_parsing",
    }
)

_SAFE_ERROR_OVERRIDES: dict[str, str] = {
    "json_invalid": "Invalid JSON",
    "union_tag_invalid": "Invalid union tag",
    "value_error": "Invalid value",
    "assertion_error": "Assertion failed",
    "literal_error": "Invalid literal value",
    "enum": "Invalid enum value",
}

_SCHEMA_CONFIG_FLAGS = (
    "strict",
    "extra",
    "str_strip_whitespace",
    "str_to_lower",
    "str_to_upper",
    "str_min_length",
    "str_max_length",
    "coerce_numbers_to_str",
    "populate_by_name",
    "validate_by_name",
    "validate_by_alias",
    "allow_inf_nan",
    "validate_default",
    "from_attributes",
    "arbitrary_types_allowed",
)

_OBJ_ADDR_RE = re.compile(r"<[^>]*\bat 0x[0-9a-fA-F]+>")
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")


def _unwrap_types(tp: Any) -> list[Any]:
    if tp is None or tp is type(None):
        return []
    origin = get_origin(tp)
    if origin is Annotated:
        args = get_args(tp)
        return _unwrap_types(args[0]) if args else []
    if origin in (Union, types.UnionType):
        out: list[Any] = []
        for arg in get_args(tp):
            out.extend(_unwrap_types(arg))
        return out
    return [tp]


def _field_matches_name(fname: str, finfo: Any, part: str) -> bool:
    if part in (fname, finfo.alias):
        return True
    valias = finfo.validation_alias
    if isinstance(valias, str):
        return part == valias
    if isinstance(valias, AliasPath):
        return part in valias.path
    if isinstance(valias, AliasChoices):
        for choice in valias.choices:
            if isinstance(choice, str) and choice == part:
                return True
            if isinstance(choice, AliasPath) and part in choice.path:
                return True
    return False


def _model_literal_tags(cls: type[BaseModel]) -> set[str]:
    tags: set[str] = set()
    for finfo in cls.model_fields.values():
        for tp in _unwrap_types(finfo.annotation):
            if get_origin(tp) is Literal:
                for val in get_args(tp):
                    if isinstance(val, str):
                        tags.add(val)
    return tags


def _step_sequence_types(candidates: list[Any]) -> list[Any]:
    nxt: list[Any] = []
    for cand in candidates:
        origin = get_origin(cand)
        if origin in (list, tuple, set, frozenset, Sequence):
            for arg in get_args(cand):
                if arg is not Ellipsis:
                    nxt.extend(_unwrap_types(arg))
    return nxt


def _step_mapping_value_types(candidates: list[Any]) -> list[Any]:
    nxt: list[Any] = []
    for cand in candidates:
        origin = get_origin(cand)
        if origin in (dict, Mapping):
            args = get_args(cand)
            if len(args) >= 2:
                nxt.extend(_unwrap_types(args[1]))
    return nxt


def _sanitize_loc(
    loc: tuple[int | str, ...], model: type[BaseModel], err_type: str
) -> str:
    parts: list[str] = []
    candidates: list[Any] = [model]
    last_idx = len(loc) - 1
    for idx, part in enumerate(loc):
        if isinstance(part, int):
            parts.append(str(part))
            candidates = _step_sequence_types(candidates)
            continue
        if err_type == "extra_forbidden" and idx == last_idx:
            parts.append("<key>")
            candidates = []
            continue
        matched_fields: list[Any] = []
        for cand in candidates:
            if inspect.isclass(cand) and issubclass(cand, BaseModel):
                for fname, finfo in cand.model_fields.items():
                    if _field_matches_name(fname, finfo, part):
                        matched_fields.extend(_unwrap_types(finfo.annotation))
        if matched_fields:
            parts.append(part)
            candidates = matched_fields
            continue
        matched_branches: list[Any] = []
        if len(candidates) > 1:
            for cand in candidates:
                if (
                    inspect.isclass(cand)
                    and issubclass(cand, BaseModel)
                    and (cand.__name__ == part or part in _model_literal_tags(cand))
                ):
                    matched_branches.append(cand)
        if matched_branches:
            parts.append(part)
            candidates = matched_branches
            continue
        if part == "[key]":
            parts.append("[key]")
            continue
        parts.append("<key>")
        candidates = _step_mapping_value_types(candidates)
    return ".".join(parts)


def _safe_pydantic_message(err_type: str, msg: str) -> str:
    if (override := _SAFE_ERROR_OVERRIDES.get(err_type)) is not None:
        return override
    if err_type in _SAFE_PYDANTIC_MSG_TYPES:
        return msg
    return "Validation failed"


def _format_validation_error(exc: ValidationError, model: type[BaseModel]) -> Check:
    raw_rules: list[str] = []
    details: list[str] = []
    errors = exc.errors(include_input=False, include_url=False)
    for err in errors:
        err_type = err["type"]
        raw_rules.append("invalid_json" if err_type == "json_invalid" else err_type)
        if len(details) < _MAX_CHECK_DETAILS:
            loc = _sanitize_loc(err["loc"], model, err_type)
            msg = _safe_pydantic_message(err_type, err["msg"])
            details.append(f"{loc}: {msg}" if loc else msg)
    if len(errors) > _MAX_CHECK_DETAILS:
        details.append(f"... (+{len(errors) - _MAX_CHECK_DETAILS} more)")
    return Check(
        status="fail",
        rules=list(dict.fromkeys(raw_rules)),
        details=details,
    )


def _validate_json_bytes(raw: bytes, model: type[BaseModel]) -> Check:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return Check(status="fail", rules=["invalid_json"], details=["Invalid JSON"])
    try:
        model.model_validate_json(text)
    except ValidationError as exc:
        return _format_validation_error(exc, model)
    return Check(status="pass")


def _validate_schema(value: Any, *, model: type[BaseModel]) -> Check:
    if value is None:
        return Check(status="error", error="missing_input: No value to validate")
    if isinstance(value, File):
        try:
            with value.open("rb") as stream:
                raw: bytes = stream.read()
        except Exception as exc:  # noqa: BLE001
            return Check(status="error", error=f"read_error: {type(exc).__name__}")
        return _validate_json_bytes(raw, model)
    if isinstance(value, (bytes, bytearray)):
        return _validate_json_bytes(bytes(value), model)
    try:
        if isinstance(value, str):
            model.model_validate_json(value.removeprefix("\ufeff"))
        elif isinstance(value, BaseModel):
            model.model_validate(value.model_dump(by_alias=True))
        else:
            model.model_validate(value)
    except ValidationError as exc:
        return _format_validation_error(exc, model)
    return Check(status="pass")


def _stable_repr(val: Any) -> str:
    try:
        text = repr(val)
    except Exception:  # noqa: BLE001
        return f"<opaque:{type(val).__qualname__}>"
    return _HEX_ADDR_RE.sub("<addr>", _OBJ_ADDR_RE.sub("<obj>", text))


def _json_safe_config_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float) and math.isfinite(val):
        return val
    return _stable_repr(val)


def _hash_fingerprint(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _opaque(val: Any) -> tuple[str, str]:
    return ("opaque", getattr(type(val), "__qualname__", type(val).__name__))


def _safe_scalar(val: Any, *, allow_dict: bool = True) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return (type(val).__name__, val)
    if isinstance(val, bytes):
        return ("bytes", val.hex())
    if isinstance(val, float):
        return ("float", val if math.isfinite(val) else repr(val))
    if inspect.isclass(val):
        return (
            "type",
            getattr(val, "__module__", ""),
            getattr(val, "__qualname__", val.__name__),
        )
    if allow_dict and isinstance(val, dict):
        return ("dict", _safe_dict(val, allow_nested=False))
    return _opaque(val)


def _safe_dict(d: Any, *, allow_nested: bool = True) -> Any:
    if isinstance(d, dict) and len(d) <= 32 and all(isinstance(k, str) for k in d):
        return tuple(
            (k, _safe_scalar(v, allow_dict=allow_nested)) for k, v in d.items()
        )
    return _opaque(d)


def _instance_vars(obj: Any) -> Any:
    try:
        return _safe_dict(vars(obj))
    except TypeError:
        return _opaque(obj)


def _fingerprint_function(func: Any) -> str:
    parts: list[Any] = [hash_callable(func)]
    if (code := getattr(func, "__code__", None)) is not None:
        parts.append((tuple(_safe_scalar(c) for c in code.co_consts), code.co_names))
    if defaults := getattr(func, "__defaults__", None):
        parts.append(("defaults", tuple(_safe_scalar(d) for d in defaults)))
    if kwdefaults := getattr(func, "__kwdefaults__", None):
        parts.append(("kwdefaults", _safe_dict(kwdefaults)))
    if closure := getattr(func, "__closure__", None):
        freevars = code.co_freevars if code is not None else ()
        cells = []
        for idx, cell in enumerate(closure):
            name = freevars[idx] if idx < len(freevars) else f"cell_{idx}"
            try:
                cval = _safe_scalar(cell.cell_contents)
            except ValueError:
                cval = "<empty>"
            cells.append((name, cval))
        parts.append(("closure", tuple(cells)))
    return _hash_fingerprint(parts)


def _fingerprint_callable(func: Any, _depth: int = 0) -> str:
    if _depth >= 8:
        return "opaque:depth"
    while isinstance(func, (classmethod, staticmethod)):
        func = func.__func__
    if isinstance(func, functools.partial):
        return _hash_fingerprint(
            (
                "partial",
                _fingerprint_callable(func.func, _depth + 1),
                tuple(_safe_scalar(a) for a in func.args),
                _safe_dict(func.keywords) if func.keywords else (),
            )
        )
    if inspect.ismethod(func):
        self_obj = func.__self__
        self_fp: Any = (
            ("cls", self_obj.__module__, self_obj.__qualname__)
            if inspect.isclass(self_obj)
            else ("self", _instance_vars(self_obj))
        )
        return _hash_fingerprint(
            ("method", _fingerprint_callable(func.__func__, _depth + 1), self_fp)
        )
    if inspect.isfunction(func):
        return _fingerprint_function(func)
    if inspect.isclass(func) or isinstance(
        func,
        (
            types.BuiltinFunctionType,
            types.BuiltinMethodType,
            types.MethodDescriptorType,
            types.WrapperDescriptorType,
        ),
    ):
        mod = getattr(func, "__module__", "") or ""
        qual = getattr(func, "__qualname__", None) or getattr(func, "__name__", "")
        return f"builtin:{mod}.{qual}"
    call_attr = inspect.getattr_static(type(func), "__call__", None)
    mod = getattr(type(func), "__module__", "")
    qual = getattr(type(func), "__qualname__", type(func).__name__)
    is_py_call = (
        isinstance(call_attr, (classmethod, staticmethod))
        or inspect.isfunction(call_attr)
        or inspect.ismethod(call_attr)
    )
    return (
        _hash_fingerprint(
            (
                "instance",
                mod,
                qual,
                _fingerprint_callable(call_attr, _depth + 1),
                _instance_vars(func),
            )
        )
        if is_py_call
        else f"opaque:{mod}.{qual}"
    )


def _fingerprint_field_default(finfo: FieldInfo) -> tuple[str, str | None]:
    if finfo.default_factory is not None:
        return ("factory", _fingerprint_callable(finfo.default_factory))
    if not finfo.is_required():
        return ("default", _stable_repr(finfo.default))
    return ("required", None)


def _fingerprint_metadata(meta: Any) -> Any:
    if isinstance(meta, FieldInfo):
        return (
            "FieldInfo",
            meta.alias,
            _stable_repr(meta.validation_alias),
            _fingerprint_field_default(meta),
            tuple(_fingerprint_metadata(m) for m in meta.metadata),
        )
    if callable(meta):
        return (type(meta).__qualname__, _fingerprint_callable(meta))
    func = getattr(meta, "func", None)
    if callable(func):
        return (
            type(meta).__qualname__,
            _fingerprint_callable(func),
            _stable_repr(meta),
        )
    return _stable_repr(meta)


def _fingerprint_model_validators(cls: type[BaseModel]) -> tuple[tuple[Any, ...], ...]:
    decorators = getattr(cls, "__pydantic_decorators__", None)
    validator_fps: list[tuple[Any, ...]] = []
    if decorators is not None:
        for kind in (
            "field_validators",
            "model_validators",
            "validators",
            "root_validators",
        ):
            mapping = getattr(decorators, kind, None) or {}
            for vname, dec in sorted(mapping.items()):
                info = getattr(dec, "info", None)
                fields = tuple(getattr(info, "fields", ()))
                mode = getattr(info, "mode", None)
                validator_fps.append(
                    (kind, vname, fields, mode, _fingerprint_callable(dec.func))
                )
    return tuple(validator_fps)


def _schema_fingerprint(model: type[BaseModel]) -> tuple[Any, ...]:
    try:
        schema_repr: Any = json.dumps(model.model_json_schema(), sort_keys=True)
    except Exception:  # noqa: BLE001
        schema_repr = tuple(
            (
                fname,
                _stable_repr(finfo.annotation),
                finfo.alias,
                _stable_repr(finfo.validation_alias),
                finfo.is_required(),
                tuple(_fingerprint_metadata(m) for m in finfo.metadata),
            )
            for fname, finfo in sorted(model.model_fields.items())
        )

    seen: set[type[BaseModel]] = set()
    model_fps: list[tuple[Any, ...]] = []

    def _walk_type(tp: Any, inline_meta: list[Any]) -> None:
        if tp is None or tp is type(None) or tp is Ellipsis:
            return
        if inspect.isclass(tp) and issubclass(tp, BaseModel):
            _walk_model(tp)
            return
        origin = get_origin(tp)
        if origin is Annotated:
            args = get_args(tp)
            if args:
                _walk_type(args[0], inline_meta)
                for meta in args[1:]:
                    inline_meta.append(_fingerprint_metadata(meta))
            return
        if origin is not None:
            if inspect.isclass(origin) and issubclass(origin, BaseModel):
                _walk_model(origin)
            for arg in get_args(tp):
                _walk_type(arg, inline_meta)

    def _walk_model(cls: type[BaseModel]) -> None:
        if cls in seen:
            return
        seen.add(cls)
        cfg = cls.model_config
        config_flags = {
            flag: _json_safe_config_value(cfg.get(flag))
            for flag in _SCHEMA_CONFIG_FLAGS
        }
        validator_fps = _fingerprint_model_validators(cls)
        field_fps: list[tuple[Any, ...]] = []
        for fname, finfo in sorted(cls.model_fields.items()):
            inline_meta: list[Any] = []
            _walk_type(finfo.annotation, inline_meta)
            field_fps.append(
                (
                    fname,
                    _stable_repr(finfo.annotation),
                    finfo.alias,
                    _stable_repr(finfo.validation_alias),
                    _fingerprint_field_default(finfo),
                    tuple(_fingerprint_metadata(m) for m in finfo.metadata),
                    tuple(inline_meta),
                )
            )
        model_fps.append(
            (cls.__qualname__, config_flags, validator_fps, tuple(field_fps))
        )

    _walk_model(model)
    return (
        model.__qualname__,
        schema_repr,
        tuple(model_fps),
        _SCHEMA_FP_VERSION,
    )


def schema(col: str, model: type[BaseModel]) -> CheckSpec:
    """Validate a column against a Pydantic `BaseModel` locally without an LLM.

    Accepts JSON strings, UTF-8 bytes, `File`s, dicts, or `BaseModel` values
    inside `.map()`. Validation failure `details` include field paths and
    safe error messages without ever echoing raw input values.

    Args:
        col: Column to validate (JSON string/bytes, `File`, dict, or model).
        model: Pydantic `BaseModel` subclass defining the expected schema.

    Returns:
        A `Check` column with `status` (`"pass"`, `"fail"`, or `"error"`),
        `rules`, `details`, and `error`.

    Example:
        ```py
        checked = chain.map(valid=checks.schema("response", MyOutput))
        clean = checked.filter(C("valid.status") == "pass")
        ```
    """
    if not (inspect.isclass(model) and issubclass(model, BaseModel)):
        raise TypeError("model must be a Pydantic BaseModel subclass")
    salt = _schema_fingerprint(model)

    def _run_schema(value: Any) -> Check:
        return _validate_schema(value, model=model)

    return CheckSpec(
        name="checks.schema",
        col=col,
        fn=_run_schema,
        config=(),
        salt=salt,
    )


class _TrackedStream:
    """Binary stream wrapper that records storage I/O failures separately."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.io_error: str | None = None

    def _record(self, exc: Exception) -> None:
        if self.io_error is None:
            self.io_error = f"read_error: {type(exc).__name__}"

    def read(self, size: int | None = -1) -> bytes:
        try:
            return self._raw.read(-1 if size is None else size)
        except Exception as exc:
            self._record(exc)
            raise

    def readline(self, size: int | None = -1) -> bytes:
        try:
            return self._raw.readline(-1 if size is None else size)
        except Exception as exc:
            self._record(exc)
            raise

    def seek(self, offset: int, whence: int = 0) -> int:
        try:
            return self._raw.seek(offset, whence)
        except Exception as exc:
            self._record(exc)
            raise

    def tell(self) -> int:
        try:
            return self._raw.tell()
        except Exception as exc:
            self._record(exc)
            raise

    def seekable(self) -> bool:
        try:
            return bool(self._raw.seekable())
        except Exception:  # noqa: BLE001
            return False

    def readable(self) -> bool:
        return True

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")


class _PrefixStream:
    """Replay already-read header bytes before reading from a non-seekable stream."""

    def __init__(self, prefix: bytes, tail: _TrackedStream) -> None:
        self._prefix = prefix
        self._pos = 0
        self._tail = tail

    def read(self, size: int | None = -1) -> bytes:
        rem = len(self._prefix) - self._pos
        if size is None or size < 0:
            head = self._prefix[self._pos :]
            self._pos = len(self._prefix)
            return head + self._tail.read(-1)
        if rem >= size:
            out = self._prefix[self._pos : self._pos + size]
            self._pos += size
            return out
        head = self._prefix[self._pos :]
        self._pos = len(self._prefix)
        return head + self._tail.read(size - rem)

    def seekable(self) -> bool:
        return False


@contextmanager
def _ensure_seekable_stream(stream: Any) -> Iterator[Any]:
    if getattr(stream, "seekable", lambda: False)():
        yield stream
        return
    with tempfile.SpooledTemporaryFile(max_size=_SPOOL_MAX_BYTES) as spooled:
        while chunk := stream.read(_STREAM_CHUNK_BYTES):
            spooled.write(chunk)
        spooled.seek(0)
        yield spooled


def _format_media_error(exc: Exception) -> str:
    if type(exc).__name__ == "UnidentifiedImageError":
        return "cannot identify image file"
    msg = str(exc) or type(exc).__name__
    msg = _OBJ_ADDR_RE.sub("<stream>", msg)
    return _HEX_ADDR_RE.sub("<addr>", msg)


def _detect_riff_magic(head: bytes) -> str | None:
    if len(head) < 12 or head[:4] != b"RIFF":
        return None
    sub = head[8:12]
    if sub == b"WEBP":
        return "webp"
    if sub == b"AVI ":
        return "avi"
    if sub == b"WAVE":
        return "wav"
    return None


_PREFIX_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"II*\x00", "tiff"),
    (b"MM\x00*", "tiff"),
    (b"%PDF-", "pdf"),
    (b"fLaC", "flac"),
    (b"OggS", "ogg"),
    (b"\xff\xfb", "mp3"),
    (b"\xff\xf3", "mp3"),
    (b"\xff\xf2", "mp3"),
    (b"\xff\xe3", "mp3"),
)


def _skip_id3v2(head: bytes) -> int | None:
    """Return byte offset after ID3v2 header(s), or None if not ID3v2."""
    pos = 0
    found = False
    while pos + 10 <= len(head) and head[pos : pos + 3] == b"ID3":
        size_bytes = head[pos + 6 : pos + 10]
        if any(b >= 0x80 for b in size_bytes):
            break
        tag_size = (
            (size_bytes[0] << 21)
            | (size_bytes[1] << 14)
            | (size_bytes[2] << 7)
            | size_bytes[3]
        )
        footer = 10 if (head[pos + 5] & 0x10) else 0
        pos += 10 + tag_size + footer
        found = True
    return pos if found else None


def _detect_magic_bytes(head: bytes) -> str | None:
    for prefix, fmt in _PREFIX_MAGIC:
        if head.startswith(prefix):
            return fmt
    detected = _detect_riff_magic(head)
    if detected is not None:
        return detected
    if len(head) >= 14 and head[:2] == b"BM" and head[6:10] == b"\x00\x00\x00\x00":
        detected = "bmp"
    elif len(head) >= 12 and head[4:8] == b"ftyp":
        detected = "mp4"
    elif head.startswith(b"\x1a\x45\xdf\xa3"):
        detected = "webm" if b"webm" in head[:64].lower() else "mkv"
    elif (
        head.lstrip(b"\xef\xbb\xbf \t\r\n")[:15]
        .lower()
        .startswith((b"<!doctype html", b"<html"))
    ):
        detected = "html"
    return detected


def _detect_magic(head: bytes) -> str | None:
    if not head:
        return None
    if head.startswith(b"ID3"):
        after_id3 = _skip_id3v2(head)
        if after_id3 is not None and after_id3 < len(head):
            underlying = _detect_magic_bytes(head[after_id3:])
            if underlying is not None:
                return underlying
        return "id3"
    return _detect_magic_bytes(head)


def _read_exact_up_to(tracked: _TrackedStream, limit: int) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        piece = tracked.read(remaining)
        if not piece:
            return b"".join(chunks), True
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks), False


def _read_header_and_size(
    tracked: _TrackedStream, *, min_size: int, is_seekable: bool
) -> tuple[bytes, bytes, int, bool]:
    """Read sniff header and verify at least `min_size` bytes are present."""
    head, eof = _read_exact_up_to(tracked, _HEADER_SNIFF_BYTES)
    total = len(head)
    prefix_parts = [head]
    if not eof and total < min_size:
        while total < min_size:
            want = min(_STREAM_CHUNK_BYTES, min_size - total)
            piece = tracked.read(want)
            if not piece:
                eof = True
                break
            total += len(piece)
            if not is_seekable:
                prefix_parts.append(piece)
    elif not eof and len(head) == _HEADER_SNIFF_BYTES:
        peek = tracked.read(1)
        if not peek:
            eof = True
        else:
            total += 1
            if not is_seekable:
                prefix_parts.append(peek)
    prefix = head if is_seekable else b"".join(prefix_parts)
    return head, prefix, total, eof


def _probe_image(
    stream: Any,
    tracked: _TrackedStream,
    *,
    ext: str,
    mode: Literal["header", "decode"],
) -> Check:
    if ext in _UNSUPPORTED_IMAGE_EXTS:
        return Check(status="error", error=f"unsupported_format: {ext}")
    try:
        from PIL import Image
    except ImportError:
        return Check(status="error", error="missing_dependency: Pillow")
    failure: str | None = None
    try:
        with _ensure_seekable_stream(stream) as seekable, Image.open(seekable) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                failure = "invalid image dimensions"
            elif mode == "decode":
                n_frames = getattr(img, "n_frames", 1)
                for frame_idx in range(n_frames):
                    if frame_idx > 0:
                        img.seek(frame_idx)
                    img.load()
    except Image.DecompressionBombError:
        return Check(
            status="error",
            error="decompression_bomb: Image exceeds pixel limit",
        )
    except Exception as exc:  # noqa: BLE001
        failure = _format_media_error(exc)
    if tracked.io_error is not None:
        return Check(status="error", error=tracked.io_error)
    if failure is not None:
        return Check(status="fail", rules=["corrupt_image"], details=[failure])
    return Check(status="pass")


def _probe_video(
    stream: Any, tracked: _TrackedStream, *, mode: Literal["header", "decode"]
) -> Check:
    try:
        import av
    except ImportError:
        return Check(status="error", error="missing_dependency: av")
    failure: str | None = None
    try:
        with (
            _ensure_seekable_stream(stream) as seekable,
            av.open(seekable) as container,
        ):
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                failure = "no video stream"
            else:
                vs = vstreams[0]
                width = getattr(vs.codec_context, "width", 0) or getattr(vs, "width", 0)
                height = getattr(vs.codec_context, "height", 0) or getattr(
                    vs, "height", 0
                )
                if width <= 0 or height <= 0:
                    failure = "invalid video dimensions"
                elif mode == "decode":
                    frame_count = 0
                    for _ in container.decode(video=0):
                        frame_count += 1
                    if frame_count <= 0:
                        failure = "no decodable video frames"
    except Exception as exc:  # noqa: BLE001
        failure = _format_media_error(exc)
    if tracked.io_error is not None:
        return Check(status="error", error=tracked.io_error)
    if failure is not None:
        return Check(status="fail", rules=["corrupt_video"], details=[failure])
    return Check(status="pass")


def _probe_wav(
    stream: Any, tracked: _TrackedStream, *, mode: Literal["header", "decode"]
) -> tuple[Check, bool]:
    """Probe WAV with stdlib wave; returns `(Check, is_wave_format_error)`."""
    failure: str | None = None
    is_wave_err = False
    try:
        with wave.open(stream, "rb") as wf:
            nchannels = wf.getnchannels()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            sampwidth = wf.getsampwidth()
            if nchannels <= 0 or framerate <= 0 or nframes <= 0 or sampwidth <= 0:
                failure = "invalid WAV header"
            elif mode == "decode":
                expected_bytes = nframes * nchannels * sampwidth
                read_bytes = 0
                while frames := wf.readframes(65536):
                    read_bytes += len(frames)
                if read_bytes < expected_bytes:
                    failure = (
                        f"truncated WAV data: {read_bytes} < {expected_bytes} bytes"
                    )
    except wave.Error as exc:
        failure = _format_media_error(exc)
        is_wave_err = True
    except Exception as exc:  # noqa: BLE001
        failure = _format_media_error(exc)
    if tracked.io_error is not None:
        return Check(status="error", error=tracked.io_error), False
    if failure is not None:
        return Check(status="fail", rules=["corrupt_audio"], details=[failure]), (
            is_wave_err
        )
    return Check(status="pass"), False


def _probe_audio_av_open(
    av: Any,
    seekable: Any,
    tracked: _TrackedStream,
    *,
    mode: Literal["header", "decode"],
) -> Check:
    failure: str | None = None
    try:
        with av.open(seekable) as container:
            astreams = [s for s in container.streams if s.type == "audio"]
            if not astreams:
                failure = "no audio stream"
            else:
                as_ = astreams[0]
                rate = getattr(as_.codec_context, "sample_rate", 0) or getattr(
                    as_, "rate", 0
                )
                channels = getattr(as_.codec_context, "channels", 0) or getattr(
                    as_, "channels", 0
                )
                if rate <= 0 or channels <= 0:
                    failure = "invalid audio stream metadata"
                elif mode == "decode":
                    total = 0
                    for frame in container.decode(audio=0):
                        total += getattr(frame, "samples", 1)
                    if total <= 0:
                        failure = "no decodable audio frames"
    except Exception as exc:  # noqa: BLE001
        failure = _format_media_error(exc)
    if tracked.io_error is not None:
        return Check(status="error", error=tracked.io_error)
    if failure is not None:
        return Check(status="fail", rules=["corrupt_audio"], details=[failure])
    return Check(status="pass")


def _probe_audio_soundfile(
    sf: Any,
    seekable: Any,
    tracked: _TrackedStream,
    *,
    mode: Literal["header", "decode"],
) -> Check:
    failure: str | None = None
    try:
        with sf.SoundFile(seekable) as audio:
            if audio.channels <= 0 or audio.samplerate <= 0 or audio.frames <= 0:
                failure = "invalid audio metadata"
            elif mode == "decode":
                total = 0
                for block in audio.blocks(blocksize=65536):
                    total += len(block)
                if total <= 0:
                    failure = "no decodable audio frames"
    except Exception as exc:  # noqa: BLE001
        failure = _format_media_error(exc)
    if tracked.io_error is not None:
        return Check(status="error", error=tracked.io_error)
    if failure is not None:
        return Check(status="fail", rules=["corrupt_audio"], details=[failure])
    return Check(status="pass")


def _try_import_soundfile() -> Any | None:
    try:
        import soundfile as sf
    except (ImportError, OSError):
        return None
    return sf


def _try_import_av() -> Any | None:
    try:
        import av
    except ImportError:
        return None
    return av


def _probe_audio_with_decoders(
    seekable: Any,
    tracked: _TrackedStream,
    *,
    sf: Any | None,
    av: Any | None,
    mode: Literal["header", "decode"],
) -> Check:
    if sf is not None:
        res = _probe_audio_soundfile(sf, seekable, tracked, mode=mode)
        if res.status != "fail" or tracked.io_error is not None or av is None:
            return res
        try:
            seekable.seek(0)
        except Exception:  # noqa: BLE001
            return Check(
                status="error", error=tracked.io_error or "read_error: OSError"
            )
        av_res = _probe_audio_av_open(av, seekable, tracked, mode=mode)
        return av_res if av_res.status != "fail" else res
    return _probe_audio_av_open(av, seekable, tracked, mode=mode)


def _probe_wav_with_fallback(
    stream: Any, tracked: _TrackedStream, *, mode: Literal["header", "decode"]
) -> Check:
    with _ensure_seekable_stream(stream) as seekable:
        wav_res, is_wave_err = _probe_wav(seekable, tracked, mode=mode)
        if not is_wave_err or tracked.io_error is not None:
            return wav_res
        sf = _try_import_soundfile()
        av = _try_import_av()
        if sf is None and av is None:
            return wav_res
        try:
            seekable.seek(0)
        except Exception:  # noqa: BLE001
            return Check(
                status="error", error=tracked.io_error or "read_error: OSError"
            )
        return _probe_audio_with_decoders(seekable, tracked, sf=sf, av=av, mode=mode)


def _probe_audio(
    stream: Any,
    tracked: _TrackedStream,
    *,
    ext: str,
    detected: str | None,
    mode: Literal["header", "decode"],
) -> Check:
    if ext == ".wav" or detected == "wav":
        return _probe_wav_with_fallback(stream, tracked, mode=mode)
    if ext in _AV_PREFERRED_AUDIO_EXTS or detected in ("mp4", "mkv", "webm"):
        av = _try_import_av()
        if av is None:
            return Check(status="error", error="missing_dependency: av")
        with _ensure_seekable_stream(stream) as seekable:
            return _probe_audio_av_open(av, seekable, tracked, mode=mode)
    sf = _try_import_soundfile()
    av = _try_import_av()
    if sf is None and av is None:
        return Check(status="error", error="missing_dependency: soundfile")
    with _ensure_seekable_stream(stream) as seekable:
        return _probe_audio_with_decoders(seekable, tracked, sf=sf, av=av, mode=mode)


def _reject_json_constant(token: str) -> Any:
    raise json.JSONDecodeError(f"Invalid JSON constant: {token}", token, 0)


def _ignore_json_int(_raw: str) -> int:
    return 0


def _parse_json_strict(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            parse_int=_ignore_json_int,
        )
    except RecursionError as exc:
        raise json.JSONDecodeError(
            "Maximum JSON nesting depth exceeded", "", 0
        ) from exc


def _probe_jsonl(stream: Any, tracked: _TrackedStream) -> Check:
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    buf = ""
    lineno = 0
    while True:
        chunk = stream.read(_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        try:
            buf += decoder.decode(chunk, final=False)
        except UnicodeDecodeError as exc:
            return Check(status="fail", rules=["invalid_utf8"], details=[str(exc)])
        lines = buf.split("\n")
        buf = lines.pop()
        for line in lines:
            lineno += 1
            if not line.strip():
                continue
            try:
                _parse_json_strict(line)
            except json.JSONDecodeError as exc:
                return Check(
                    status="fail",
                    rules=["invalid_json"],
                    details=[f"line {lineno}: {exc.msg}"],
                )
    try:
        buf += decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        return Check(status="fail", rules=["invalid_utf8"], details=[str(exc)])
    if buf.strip():
        lineno += 1
        try:
            _parse_json_strict(buf)
        except json.JSONDecodeError as exc:
            return Check(
                status="fail",
                rules=["invalid_json"],
                details=[f"line {lineno}: {exc.msg}"],
            )
    if tracked.io_error is not None:
        return Check(status="error", error=tracked.io_error)
    return Check(status="pass")


def _probe_text(
    stream: Any,
    tracked: _TrackedStream,
    *,
    head: bytes,
    eof: bool,
    ext: str,
    mode: Literal["header", "decode"],
) -> Check:
    if mode == "header":
        try:
            codecs.getincrementaldecoder("utf-8-sig")("strict").decode(head, final=eof)
        except UnicodeDecodeError as exc:
            return Check(status="fail", rules=["invalid_utf8"], details=[str(exc)])
        return Check(status="pass")
    if ext == ".jsonl":
        return _probe_jsonl(stream, tracked)
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    text_parts: list[str] | None = [] if ext == ".json" else None
    try:
        while chunk := stream.read(_STREAM_CHUNK_BYTES):
            decoded = decoder.decode(chunk, final=False)
            if text_parts is not None:
                text_parts.append(decoded)
        tail = decoder.decode(b"", final=True)
        if text_parts is not None:
            text_parts.append(tail)
            _parse_json_strict("".join(text_parts))
    except UnicodeDecodeError as exc:
        return Check(status="fail", rules=["invalid_utf8"], details=[str(exc)])
    except json.JSONDecodeError as exc:
        return Check(status="fail", rules=["invalid_json"], details=[exc.msg])
    return (
        Check(status="error", error=tracked.io_error)
        if tracked.io_error is not None
        else Check(status="pass")
    )


def _media_kind(file: File, ext: str) -> str | None:
    for cls, kind in ((ImageFile, "image"), (VideoFile, "video"), (AudioFile, "audio")):
        if isinstance(file, cls):
            return kind
    for exts, kind in (
        (_IMAGE_EXTS, "image"),
        (_VIDEO_EXTS, "video"),
        (_AUDIO_EXTS, "audio"),
        (_TEXT_EXTS, "text"),
    ):
        if ext in exts:
            return kind
    return None


def _dispatch_media_probe(
    file: File,
    stream: Any,
    tracked: _TrackedStream,
    *,
    head: bytes,
    eof: bool,
    ext: str,
    detected: str | None,
    mode: Literal["header", "decode"],
) -> Check:
    kind = _media_kind(file, ext)
    if kind == "image":
        return _probe_image(stream, tracked, ext=ext, mode=mode)
    if kind == "video":
        return _probe_video(stream, tracked, mode=mode)
    if kind == "audio":
        return _probe_audio(stream, tracked, ext=ext, detected=detected, mode=mode)
    if kind == "text":
        return _probe_text(stream, tracked, head=head, eof=eof, ext=ext, mode=mode)
    return Check(status="error", error=f"unsupported_format: {ext or 'unknown'}")


def _evaluate_open_media(
    file: File,
    tracked: _TrackedStream,
    *,
    mode: Literal["header", "decode"],
    min_size: int,
) -> Check:
    is_seekable = tracked.seekable()
    try:
        head, prefix, total, eof = _read_header_and_size(
            tracked, min_size=min_size, is_seekable=is_seekable
        )
    except Exception:  # noqa: BLE001
        return Check(status="error", error=tracked.io_error or "read_error: OSError")

    if total < min_size:
        return Check(
            status="fail",
            rules=["empty_file"],
            details=[f"size {total} < {min_size}"],
        )

    ext = PurePosixPath(file.path).suffix.lower()
    detected = _detect_magic(head)
    if (expected_info := _EXT_EXPECTED_FORMAT.get(ext)) is not None:
        expected, compatible = expected_info
        if detected is not None and detected not in compatible:
            return Check(
                status="fail",
                rules=["extension_mismatch"],
                details=[f"expected {expected}, got {detected}"],
            )

    if is_seekable:
        try:
            tracked.seek(0)
        except Exception:  # noqa: BLE001
            return Check(
                status="error", error=tracked.io_error or "read_error: OSError"
            )
        stream: Any = tracked
    else:
        stream = _PrefixStream(prefix, tracked)

    try:
        return _dispatch_media_probe(
            file,
            stream,
            tracked,
            head=head,
            eof=eof,
            ext=ext,
            detected=detected,
            mode=mode,
        )
    except Exception:
        if tracked.io_error is not None:
            return Check(status="error", error=tracked.io_error)
        raise


def _merge_close_error(result: Check, close_err: str) -> Check:
    if result.status == "pass":
        return Check(status="error", error=close_err)
    if result.status == "fail":
        return Check(
            status="fail",
            rules=result.rules,
            details=result.details,
            error=close_err,
        )
    return result


def _check_media(
    value: Any, *, mode: Literal["header", "decode"], min_size: int
) -> Check:
    if value is None:
        return Check(status="error", error="missing_input: No file to check")
    if not isinstance(value, File):
        return Check(status="error", error="invalid_input: Expected File")

    try:
        cm = value.open("rb")
        raw = cm.__enter__()
    except Exception as exc:  # noqa: BLE001
        return Check(status="error", error=f"read_error: {type(exc).__name__}")

    closed = False
    try:
        result = _evaluate_open_media(
            value, _TrackedStream(raw), mode=mode, min_size=min_size
        )
        closed = True
        try:
            cm.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001
            return _merge_close_error(result, f"read_error: {type(exc).__name__}")
        return result
    except BaseException:
        closed = True
        try:
            cm.__exit__(*sys.exc_info())
        except Exception:  # noqa: BLE001, S110
            pass
        raise
    finally:
        if not closed:
            try:
                cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001, S110
                pass


def media(
    col: str = "file",
    *,
    mode: Literal["header", "decode"] = "header",
    min_size: int = 1,
) -> CheckSpec:
    """Validate media and file integrity locally without an LLM.

    Checks non-empty size, magic-byte vs file-extension agreement, and format
    headers or full decoding for images, videos, audio, UTF-8 text, JSON, and
    JSONL files inside `.map()`. Unrecognized extensions return
    `Check(status="error", error="unsupported_format: ...")`, and storage I/O
    failures are isolated as `Check(status="error", error="read_error: ...")`
    rather than corrupt media.

    Args:
        col: `File` column to inspect (defaults to `"file"`).
        mode: `"header"` validates size, magic bytes, and format headers;
            `"decode"` additionally decodes full pixels, frames, audio samples,
            UTF-8 bytes, or JSON/JSONL content.
        min_size: Minimum required file size in bytes (default `1`).

    Returns:
        A `Check` column with `status` (`"pass"`, `"fail"`, or `"error"`),
        `rules`, `details`, and `error`.

    Example:
        ```py
        checked = (
            dc.read_storage("s3://bucket/images/")
            .settings(prefetch=0)
            .map(ok=checks.media("file", mode="decode"))
        )
        ```
    """
    if mode not in ("header", "decode"):
        raise ValueError(f"mode must be 'header' or 'decode', got {mode!r}")
    if isinstance(min_size, bool) or not isinstance(min_size, int):
        raise TypeError(f"min_size must be an int, got {type(min_size).__name__}")
    if min_size < 0:
        raise ValueError(f"min_size must be >= 0, got {min_size}")
    return CheckSpec(
        name="checks.media",
        col=col,
        fn=_check_media,
        config=(("min_size", min_size), ("mode", mode)),
        salt=_MEDIA_FP_VERSION,
    )
