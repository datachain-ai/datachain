"""Dialect-neutral native file-scan orchestrator (Parquet, CSV, JSONL).

Shared by DuckDB (CLI) and ClickHouse (Studio). Materializes eligible
``Generator.native_scan_spec()`` steps directly via bounded
``warehouse.insert_native_files(...)`` batches or single-pass native ``COPY``.
"""

import contextvars
import csv
import errno
import itertools
import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast
from urllib.parse import unquote

import sqlalchemy as sa
from fsspec.implementations.local import LocalFileSystem
from sqlalchemy.sql.selectable import Select

from datachain.data_storage.codec import to_json_text
from datachain.error import NativeScanDeclined
from datachain.lib.arrow_native import (
    FileScanColumn,
    FileScanPlan,
    NativeScanSpec,
    hive_type_spec,
)
from datachain.lib.file import File, FileChangedError
from datachain.lib.parquet_urls import redact_url_secrets, resolve_http_access
from datachain.lib.settings import NATIVE_SCAN_MODES, NativeScanMode, SettingsError
from datachain.lib.signal_schema_compat import resolve_file_origin
from datachain.query.pushdown import (
    _names_sys,
    build_request,
    kept_signals,
    narrow_step,
)
from datachain.sql import types as dc_types
from datachain.utils import TIME_ZERO, safe_closing

if TYPE_CHECKING:
    from datachain.query.dataset import (
        DatasetQuery,
        QueryGenerator,
        RowGenerator,
        Step,
        StepResult,
    )

_T = TypeVar("_T")
_R = TypeVar("_R")

logger = logging.getLogger("datachain")


@dataclass(frozen=True)
class _FormatRules:
    detect_text_compression: bool = False
    check_csv_headers: bool = False
    supports_file_row_number: bool = False
    file_row_number_conflict: bool = False
    validate_dropped_cols: bool = False
    validate_unprojected_cols: bool = False
    reraise_null_errors: bool = False
    reraise_out_of_range: bool = False
    redact_scan_error: bool = False
    single_pass_arbitrary_sql: bool = False


_FORMAT_RULES: dict[str, _FormatRules] = {
    "parquet": _FormatRules(
        supports_file_row_number=True,
        file_row_number_conflict=True,
        reraise_null_errors=True,
        reraise_out_of_range=True,
        single_pass_arbitrary_sql=True,
    ),
    "csv": _FormatRules(
        detect_text_compression=True,
        check_csv_headers=True,
        supports_file_row_number=True,
        validate_unprojected_cols=True,
        redact_scan_error=True,
    ),
    "jsonl": _FormatRules(
        detect_text_compression=True,
        validate_dropped_cols=True,
        redact_scan_error=True,
    ),
}
_DEFAULT_FORMAT_RULES = _FormatRules()


def _format_rules(fmt: str) -> _FormatRules:
    return _FORMAT_RULES.get(fmt, _DEFAULT_FORMAT_RULES)


NATIVE_SCAN_ENV_VAR = "DATACHAIN_NATIVE_SCAN"
DEFAULT_BATCH_MAX_FILES = 1000
DEFAULT_MANIFEST_PAGE_SIZE = 1000
DEFAULT_BATCH_MAX_DATA_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB per batch
_HIVE_INT_RE = re.compile(r"-?[0-9]+")
_HIVE_NULL_MARKERS = frozenset({"__HIVE_DEFAULT_PARTITION__"})
_DUCKDB_GLOB_CHARS = frozenset("*?[]")
_REQUIRED_MANIFEST_FILE_COLS: tuple[str, ...] = (
    "file__source",
    "file__path",
    "file__size",
    "file__version",
    "file__etag",
)
_NATIVE_SOURCE_META: dict[str, dc_types.SQLType] = {
    "file__source": dc_types.String(),
    "file__path": dc_types.String(),
    "file__size": dc_types.Int64(),
    "file__version": dc_types.String(),
    "file__etag": dc_types.String(),
    "file__is_latest": dc_types.Boolean(),
    "file__last_modified": dc_types.DateTime(),
    "file__location": dc_types.JSON(),
    "file__md5": dc_types.String(),
    "file__is_deleted": dc_types.Boolean(),
    "kwargs": dc_types.JSON(),
}


_TEXT_COMPRESSION_EXTS: dict[str, str] = {
    ".gz": "gzip",
    ".gzip": "gzip",
    ".zst": "zstd",
    ".zstd": "zstd",
}
_UNSUPPORTED_TEXT_COMPRESSION_SUFFIXES = (
    ".bz2",
    ".lz4",
    ".xz",
    ".br",
    ".brotli",
    ".snappy",
    ".zip",
)


def _detect_text_compression(path: str) -> str | None:
    """Return DuckDB compression codec for ``path``, or ``None`` if unsupported."""
    low = path.lower()
    for ext, codec in _TEXT_COMPRESSION_EXTS.items():
        if low.endswith(ext):
            return codec
    if low.endswith(_UNSUPPORTED_TEXT_COMPRESSION_SUFFIXES):
        return None
    return "uncompressed"


_CSV_HEADER_MAX_BYTES = 65536


def _parse_csv_header_line(
    raw: bytes,
    *,
    delim: str,
    quote: str,
) -> tuple[str, ...]:
    nl = raw.find(b"\n")
    cr = raw.find(b"\r")
    if nl == -1 and cr == -1:
        raise NativeScanDeclined(
            ("CSV header missing newline or too long requires Python",)
        )
    end = nl if cr == -1 else (cr if nl == -1 else min(nl, cr))
    if end == cr and raw[cr : cr + 2] != b"\r\n":
        raise NativeScanDeclined(("CSV CR-only line ending requires Python",))
    try:
        line = raw[:end].decode("utf-8")
    except UnicodeDecodeError:
        raise NativeScanDeclined(
            ("non-UTF-8 CSV header requires Python reader",)
        ) from None
    if not quote:
        return tuple(line.split(delim))
    if line.count(quote) % 2 != 0:
        raise NativeScanDeclined(
            ("multiline or unclosed quoted CSV header requires Python",)
        )
    try:
        parsed = next(
            csv.reader(
                [line],
                delimiter=delim,
                quotechar=quote,
                doublequote=True,
                strict=True,
            ),
            [],
        )
    except csv.Error:
        raise NativeScanDeclined(
            ("malformed CSV header requires Python reader",)
        ) from None
    return tuple(parsed)


def _read_csv_prefix(pf: "FileScanFile", read_len: int) -> bytes:
    try:
        if pf.compression == "uncompressed":
            if not pf.is_remote:
                with open(pf.uri, "rb") as f:
                    return f.read(read_len)
            assert pf.file is not None and pf.file._catalog is not None
            client = pf.file._catalog.get_client(pf.file.source)
            end = min(pf.file.size, read_len) if pf.file.size > 0 else read_len
            return client.fs.cat_file(
                client._path_with_version(pf.file.get_fs_path(), pf.file.version),
                start=0,
                end=end,
                **client._version_kwargs(pf.file.version),
            )
        import pyarrow as pa

        if not pf.is_remote:
            with (
                pa.OSFile(pf.uri, "rb") as raw,
                pa.CompressedInputStream(raw, pf.compression) as cis,
            ):
                return cis.read(read_len)
        assert pf.file is not None and pf.file._catalog is not None
        client = pf.file._catalog.get_client(pf.file.source)
        with (
            client.open_object(
                pf.file, use_cache=False, block_size=max(65536, read_len)
            ) as raw,
            pa.PythonFile(raw, mode="r") as pyf,
            pa.CompressedInputStream(pyf, pf.compression) as cis,
        ):
            return cis.read(read_len)
    except FileChangedError:
        raise
    except Exception:  # noqa: BLE001
        kind = "remote" if pf.is_remote else "local"
        raise NativeScanDeclined((f"unable to inspect {kind} CSV header",)) from None


def _check_csv_file_header(
    pf: "FileScanFile",
    *,
    expected_header: tuple[str, ...] | None = None,
    delim: str = ",",
    quote: str = '"',
) -> None:
    """Decline native CSV on empty files, leading blank lines, or (when
    unverified) mismatched header columns."""
    read_len = _CSV_HEADER_MAX_BYTES if expected_header is not None else 4
    head = _read_csv_prefix(pf, read_len)
    body = head.removeprefix(b"\xef\xbb\xbf")
    if not body:
        raise NativeScanDeclined(("empty CSV file requires Python reader",))
    if body[:1] in (b"\r", b"\n"):
        raise NativeScanDeclined(
            ("leading blank line before CSV header requires Python",)
        )
    if expected_header is not None:
        parsed = _parse_csv_header_line(body, delim=delim, quote=quote)
        if parsed != expected_header:
            raise NativeScanDeclined(
                ("CSV header mismatch across files requires Python reader",)
            )


def _check_csv_bom_only(pf: "FileScanFile") -> None:
    if _read_csv_prefix(pf, 4) in (b"", b"\xef\xbb\xbf"):
        raise NativeScanDeclined(("empty CSV file requires Python reader",))


def _run_parallel(items: Sequence[Any], fn: Callable[[Any], Any]) -> None:
    if len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(16, len(items))) as pool:
            list(pool.map(fn, items))
    else:
        for item in items:
            fn(item)


def _check_csv_headers(files: Sequence["FileScanFile"], plan: FileScanPlan) -> None:
    csv_opts = dict(plan.format_options)
    has_header = bool(csv_opts.get("header", False))
    if not has_header and plan.all_schemas_verified:
        return
    if any(pf.file is not None and pf.file.size == 0 for pf in files):
        raise NativeScanDeclined(("empty CSV file requires Python reader",))
    if has_header:
        expected = (
            tuple(csv_opts["csv_columns"])
            if not plan.all_schemas_verified and "csv_columns" in csv_opts
            else None
        )
        check: Any = partial(
            _check_csv_file_header,
            expected_header=expected,
            delim=str(csv_opts.get("delim", ",")),
            quote=str(csv_opts.get("quote", '"')),
        )
        probe_files: Sequence[FileScanFile] = files
    else:
        check = _check_csv_bom_only
        probe_files = [
            pf
            for pf in files
            if pf.compression != "uncompressed"
            or (pf.file is not None and pf.file.size == 3)
        ]
    _run_parallel([pf for pf in probe_files if pf.is_remote], check)
    for pf in probe_files:
        if not pf.is_remote:
            check(pf)


_SUPPRESS_REMOTE_SCAN_WARNING: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_dc_suppress_remote_scan_warning", default=False
)


@contextmanager
def _suppress_remote_scan_warning() -> Iterator[None]:
    token = _SUPPRESS_REMOTE_SCAN_WARNING.set(True)
    try:
        yield
    finally:
        _SUPPRESS_REMOTE_SCAN_WARNING.reset(token)


def _log_native_scan_decline(
    exc: NativeScanDeclined,
    *,
    fmt: str | None,
    info_prefix: str = "Native file scan declined",
) -> None:
    reason = "; ".join(exc.reasons)
    if exc.runtime_failure:
        logger.warning(
            "Fast %s scan failed (%s); retrying with slower fallback reader.",
            fmt or "file",
            reason,
        )
    else:
        logger.info("%s: %s", info_prefix, reason)


class _SinglePassFallbackError(Exception):
    """Internal signal to fall back from single-pass COPY to native tmp_table."""


def resolve_native_scan_mode(
    ext_settings: Mapping[str, Any] | None = None,
) -> NativeScanMode:
    """Resolve ``native_scan`` mode (chain setting overrides env var)."""
    val = (ext_settings or {}).get("native_scan")
    if val is None:
        raw = os.environ.get(NATIVE_SCAN_ENV_VAR)
        val = raw.strip().lower() if raw else "auto"
    if not isinstance(val, str) or val not in NATIVE_SCAN_MODES:
        raise SettingsError(
            f"{NATIVE_SCAN_ENV_VAR} must be one of {sorted(NATIVE_SCAN_MODES)}, "
            f"got {val!r}"
        )
    return val  # type: ignore[return-value]


@dataclass(frozen=True)
class FileScanFile:
    """One resolved file ready for warehouse ingestion."""

    uri: str = field(repr=False)
    hive_values: Mapping[str, Any] = field(default_factory=dict)
    file: File | None = field(default=None, repr=False)
    is_remote: bool = False
    compression: str = "uncompressed"


@dataclass(frozen=True)
class FileScanBatch:
    """One bounded batch of files sharing identical HTTP headers and codec."""

    files: tuple[FileScanFile, ...]
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    origin: str = ""
    is_remote: bool = False
    compression: str = "uncompressed"


def parse_hive_value(raw: str, sql_t: dc_types.SQLType) -> tuple[bool, Any]:  # noqa: PLR0911
    """Parse a URL-decoded Hive segment value into the target Python value."""
    try:
        val = unquote(raw, errors="strict")
    except UnicodeDecodeError:
        return False, None
    if val in _HIVE_NULL_MARKERS:
        return True, None
    spec = hive_type_spec(sql_t)
    if spec is None:
        return False, None
    _, py_t = spec
    if py_t is bool:
        low = val.lower()
        if low in ("true", "1"):
            return True, True
        if low in ("false", "0"):
            return True, False
        return False, None
    if py_t is int and not _HIVE_INT_RE.fullmatch(val):
        return False, None
    try:
        parsed = py_t(val)
    except ValueError:
        return False, None
    if py_t is int:
        bits = 31 if isinstance(sql_t, dc_types.Int32) else 63
        if not (-(1 << bits) <= parsed < (1 << bits)):
            return False, None
    return True, parsed


def parse_hive_values(
    full_path: str,
    hive_cols: Sequence[FileScanColumn],
    *,
    physical_names: frozenset[str] = frozenset(),
    check_collisions: bool = False,
) -> dict[str, Any] | None:
    """Extract Hive partition values keyed by output name from ``full_path``."""
    if not hive_cols and not (check_collisions and physical_names):
        return {}
    wanted = {h.physical_name: h for h in hive_cols}
    found: dict[str, Any] = {}
    for seg in full_path.split("/")[:-1]:
        if "=" not in seg:
            continue
        raw_k, v = seg.split("=", 1)
        try:
            k = unquote(raw_k, errors="strict")
        except UnicodeDecodeError:
            return None
        if k in physical_names:
            return None
        if (hc := wanted.get(k)) is not None and hc.name not in found:
            ok, parsed = parse_hive_value(v, hc.sql_type)
            if not ok or (parsed is None and hc.not_null):
                return None
            found[hc.name] = parsed
    return found if len(found) == len(wanted) else None


def _prune_hive_files(
    files: Sequence[FileScanFile],
    hive_cols: Sequence[FileScanColumn],
    terms: Sequence[Any],
    *,
    table: Any,
) -> list[FileScanFile]:
    """Filter ``files`` using Arrow expressions over Hive partition values."""
    if not files or not hive_cols or not terms:
        return list(files)

    import pyarrow as pa

    from datachain.lib.arrow_filter import to_arrow_filter

    hive_fields: dict[str, tuple[str, type]] = {}
    arrays: dict[str, Any] = {}
    for hc in hive_cols:
        if (spec := hive_type_spec(hc.sql_type)) is None:
            continue
        pa_t, kind = spec
        hive_fields[hc.name] = (hc.name, kind)
        arrays[hc.name] = pa.array([f.hive_values[hc.name] for f in files], type=pa_t)

    if not hive_fields:
        return list(files)

    pushed = to_arrow_filter(tuple(terms), hive_fields, table=table)
    if pushed is None:
        return list(files)
    expr, _, _ = pushed
    tbl = pa.table(arrays).append_column(
        "__dc_idx", pa.array(range(len(files)), type=pa.int64())
    )
    kept = set(tbl.filter(expr).column("__dc_idx").to_pylist())
    return [f for i, f in enumerate(files) if i in kept]


def _resolve_local_path(file: File) -> str | None:
    """Return verified local/cached path for ``file``, ``None`` if remote, or
    raise ``NativeScanDeclined`` on a hard decline."""
    client = file._catalog.get_client(file.source) if file._catalog else None
    if client is None:
        raise NativeScanDeclined(("missing storage client",))
    if isinstance(client.fs, LocalFileSystem):
        client.check_unchanged(file)
        path: str | None = file.get_fs_path()
    else:
        cached = file.get_local_path()
        if not (cached and os.path.exists(cached)) and file._caching_enabled:
            file.ensure_cached()
            cached = file.get_local_path()
        path = cached if cached and os.path.exists(cached) else None
    if path is not None and any(ch in path for ch in _DUCKDB_GLOB_CHARS):
        raise NativeScanDeclined(
            (f"local path contains glob metacharacters: {redact_url_secrets(path)!r}",)
        )
    return path


def _preflight_manifest(
    wh: Any,
    src: Any,
    *,
    schemas_checked: bool,
) -> None:
    """Run O(1)-RAM SQL pre-flight checks before inserting any Parquet batch."""
    base = sa.select(sa.literal(1)).select_from(src)
    if not schemas_checked and wh.query_count(base.limit(2)) > 1:
        raise NativeScanDeclined(
            ("multi-file explicit output requires verified uniform schemas",)
        )
    bad_preds: list[Any] = []
    if "file__is_latest" in src.c:
        bad_preds.append(src.c["file__is_latest"] == False)  # noqa: E712
    if "file__is_deleted" in src.c:
        bad_preds.append(src.c["file__is_deleted"] == True)  # noqa: E712
    if "file__location" in src.c:
        loc = src.c["file__location"]
        bad_preds.append(sa.and_(loc.is_not(None), loc != "", loc != "null"))
    if bad_preds and wh.query_count(base.where(sa.or_(*bad_preds)).limit(1)) > 0:
        raise NativeScanDeclined(
            ("manifest contains non-latest, deleted, or archive files",)
        )
    dup_q = (
        base.group_by(src.c["file__source"], src.c["file__path"])
        .having(sa.func.count() > 1)
        .limit(1)
    )
    if wh.query_count(dup_q) > 0:
        raise NativeScanDeclined(("duplicate file URI in input manifest",))


def _iter_manifest_files(
    input_sel: Select,
    plan: FileScanPlan,
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    allow_local: bool,
    caching: bool = False,
    hive_terms: Sequence[Any] = (),
    meta_cols: Sequence[tuple[str, str]] = (),
    source_kwargs_json: str = "{}",
    read_md5: bool = True,
    read_is_deleted: bool = True,
    single_batch_only: bool = False,
) -> Iterator[FileScanFile]:
    """Snapshot manifest into a temp table, run O(1)-RAM SQL pre-flight checks,
    and stream surviving ``FileScanFile``s in bounded pages."""
    eff_page = max(1, DEFAULT_MANIFEST_PAGE_SIZE)
    cols = {c.name for c in input_sel.selected_columns}
    required = _REQUIRED_MANIFEST_FILE_COLS
    if not set(required) <= cols:
        raise NativeScanDeclined(("input query does not expose File columns",))

    has_md5 = read_md5 and "file__md5" in cols
    has_lm = "file__last_modified" in cols
    opt_cols = (
        "file__is_latest",
        "file__location",
        *(("file__is_deleted",) if read_is_deleted else ()),
        *(("file__md5",) if has_md5 else ()),
        "file__last_modified",
    )
    snap_cols = [*required, *(c for c in opt_cols if c in cols)]
    wh = query.catalog.warehouse
    raw_sub = input_sel.subquery("__dc_pq_in")
    snap_name = wh.temp_table_name()
    temp_tables.append(snap_name)
    snap_q = sa.select(*(raw_sub.c[n] for n in snap_cols)).select_from(raw_sub)
    snap_sa_cols = [sa.Column(c.name, c.type) for c in snap_q.selected_columns]
    src = wh.create_table_from_query(
        snap_name,
        snap_q,
        create_fn=lambda n: wh.create_dataset_rows_table(n, columns=snap_sa_cols),
    )
    _preflight_manifest(wh, src, schemas_checked=plan.schemas_checked)
    if single_batch_only and not (plan.hive and hive_terms):
        sz = sa.case((src.c["file__size"] > 0, src.c["file__size"]), else_=0)
        cnt, total_bytes = next(
            wh.dataset_rows_select(
                sa.select(sa.func.count(), sa.func.sum(sz)).select_from(src)
            ),
            (0, 0),
        )
        if cnt > max(1, DEFAULT_BATCH_MAX_FILES) or (
            cnt > 1 and (total_bytes or 0) > DEFAULT_BATCH_MAX_DATA_BYTES
        ):
            raise _SinglePassFallbackError

    stream_cols = [
        *required,
        *(("file__md5",) if has_md5 else ()),
        *(("file__last_modified",) if has_lm else ()),
        "sys__id",
    ]
    manifest_q = sa.select(*(src.c[n] for n in stream_cols)).select_from(src)
    with safe_closing(
        wh.dataset_select_paginated(manifest_q, page_size=eff_page)
    ) as it:
        while page_rows := list(itertools.islice(it, eff_page)):
            page_files: list[FileScanFile] = []
            for raw_row in page_rows:
                source, path, size, version, etag = raw_row[:5]
                idx = 5
                md5 = raw_row[idx] if has_md5 else ""
                if has_md5:
                    idx += 1
                last_modified = raw_row[idx] if has_lm else TIME_ZERO
                compression = "uncompressed"
                rules = _format_rules(plan.format)
                if rules.detect_text_compression:
                    detected = _detect_text_compression(path)
                    if (
                        detected is None
                        or detected not in wh.supported_native_compressions
                    ):
                        safe_p = redact_url_secrets(path)
                        msg = (
                            f"compressed {plan.format.upper()} {safe_p!r} "
                            "requires Python"
                        )
                        raise NativeScanDeclined((msg,))
                    compression = detected
                uri = f"{source}/{path}"
                f = File(
                    source=source,
                    path=path,
                    size=size or 0,
                    version=version or "",
                    etag=etag or "",
                    md5=md5 or "",
                    last_modified=last_modified or TIME_ZERO,
                )
                f._set_stream(query.catalog, caching_enabled=caching)
                hive_vals = parse_hive_values(
                    uri,
                    plan.hive,
                    physical_names=plan.physical_names,
                    check_collisions=plan.hive_enabled,
                )
                if hive_vals is None:
                    safe_path = redact_url_secrets(path)
                    raise NativeScanDeclined(
                        (f"missing or conflicting Hive values for {safe_path!r}",)
                    )
                page_files.append(
                    FileScanFile(
                        uri=uri,
                        hive_values=hive_vals,
                        file=f,
                        is_remote=True,
                        compression=compression,
                    )
                )

            page_files = _prune_hive_files(
                page_files, plan.hive, hive_terms, table=query.table
            )
            if allow_local and caching:
                to_cache = [
                    pf.file
                    for pf in page_files
                    if pf.file is not None
                    and pf.file._catalog is not None
                    and not isinstance(
                        pf.file._catalog.get_client(pf.file.source).fs,
                        LocalFileSystem,
                    )
                    and not ((lp := pf.file.get_local_path()) and os.path.exists(lp))
                ]
                _run_parallel(to_cache, lambda f: f.ensure_cached())
            if allow_local:
                page_files = [
                    replace(pf, uri=lu, is_remote=False)
                    if pf.file is not None and (lu := _resolve_local_path(pf.file))
                    else pf
                    for pf in page_files
                ]
            if _format_rules(plan.format).check_csv_headers:
                _check_csv_headers(page_files, plan)
            for pf in page_files:
                assert pf.file is not None
                if meta_cols:
                    meta_vals = {
                        out_name: (
                            source_kwargs_json
                            if attr == "kwargs"
                            else getattr(pf.file, attr)
                        )
                        for out_name, attr in meta_cols
                    }
                    pf = replace(pf, hive_values={**pf.hive_values, **meta_vals})
                yield pf


def _narrow_plan(
    plan: FileScanPlan,
    effective: set[str],
    req_columns: frozenset[str] | set[str] | None,
    *,
    supports_file_row_number: bool = False,
) -> tuple[FileScanPlan, tuple[tuple[str, str], ...]]:
    """Narrow ``plan`` to ``effective`` columns; append projected
    ``source.file.*`` / ``source.kwargs`` into ``plan.hive`` and map
    ``source.index`` to ``plan.source_index_col`` when supported."""
    rules = _format_rules(plan.format)
    meta_cols: list[FileScanColumn] = []
    meta_attrs: list[tuple[str, str]] = []
    source_index_col: str | None = None
    if plan.source_col_name:
        src = plan.source_col_name
        src_prefix = f"{src}__"
        if any(k == src or k.startswith(src_prefix) for k in effective):
            live_pool = effective if req_columns is None else req_columns
            live_src = [
                c for c in sorted(live_pool) if c == src or c.startswith(src_prefix)
            ]
            handled = 0
            for c in live_src:
                suffix = c.removeprefix(src_prefix)
                if suffix in _NATIVE_SOURCE_META:
                    meta_cols.append(FileScanColumn(c, c, _NATIVE_SOURCE_META[suffix]))
                    meta_attrs.append((c, suffix.removeprefix("file__")))
                    handled += 1
                elif suffix == "index":
                    if not supports_file_row_number:
                        msg = (
                            "source.index requires Python reader on this "
                            "warehouse; pass source=False or .select(...) "
                            f"for native {plan.format} scan"
                        )
                        raise NativeScanDeclined((msg,))
                    if rules.file_row_number_conflict and "file_row_number" in {
                        n.lower() for n in plan.physical_names
                    }:
                        msg = (
                            "physical column 'file_row_number' conflicts "
                            "with native source.index"
                        )
                        raise NativeScanDeclined((msg,))
                    source_index_col = c
                    handled += 1
            if not live_src or handled != len(live_src):
                msg = (
                    "source=True requires Python reader; pass source=False or "
                    f".select(...) for native {plan.format} scan"
                )
                raise NativeScanDeclined((msg,))
    kept_cols = tuple(c for c in plan.columns if c.name in effective)
    validate_only = (
        (*plan.validate_only, *(c for c in plan.columns if c.name not in effective))
        if rules.validate_dropped_cols
        else plan.validate_only
    )
    narrowed = replace(
        plan,
        columns=kept_cols,
        validate_only=validate_only,
        hive=(*(h for h in plan.hive if h.name in effective), *meta_cols),
        source_col_name=None,
        source_index_col=source_index_col,
    )
    if (
        supports_file_row_number
        and rules.file_row_number_conflict
        and narrowed.hive
        and "file_row_number" in {n.lower() for n in narrowed.physical_names}
    ):
        msg = (
            "physical column 'file_row_number' conflicts with native Hive/metadata scan"
        )
        raise NativeScanDeclined((msg,))
    return narrowed, tuple(meta_attrs)


def _verify_unpinned_files(files: Sequence[FileScanFile]) -> None:
    """Post-INSERT verification for unpinned remote and local files to close TOCTOU."""
    checks: list[tuple[Any, File]] = []
    for pf in files:
        if pf.file is None:
            continue
        client = (
            pf.file._catalog.get_client(pf.file.source) if pf.file._catalog else None
        )
        if client is None:
            continue
        if pf.is_remote:
            if not client._is_pinned(pf.file):
                checks.append((client, pf.file))
        elif isinstance(client.fs, LocalFileSystem):
            checks.append((client, pf.file))
    _run_parallel(checks, lambda cf: cf[0].check_unchanged(cf[1]))


def _iter_batches(
    files: Iterator[FileScanFile],
    *,
    warehouse: Any,
    ramp_batch_size: bool = False,
) -> Iterator[FileScanBatch]:
    """Yield ``FileScanBatch`` lazily from a streaming manifest, signing remote
    URLs per batch and enforcing count, byte, origin, and header boundaries."""
    max_files = max(1, DEFAULT_BATCH_MAX_FILES)
    batch_limit = 1 if ramp_batch_size else max_files
    max_bytes = DEFAULT_BATCH_MAX_DATA_BYTES
    cur_files: dict[str, FileScanFile] = {}
    cur_key: tuple[tuple[tuple[str, str], ...], str, bool, str] = (
        (),
        "",
        False,
        "uncompressed",
    )
    cur_bytes = 0
    remote_ok: bool | None = None
    url_cache: dict[str, Any] = {}
    allow_http = bool(warehouse.supports_generic_http_native_scan)

    for pf in files:
        fsize = max(0, pf.file.size) if pf.file is not None else 0
        if cur_files and (
            len(cur_files) >= batch_limit
            or (cur_bytes > 0 and cur_bytes + fsize > max_bytes)
        ):
            yield FileScanBatch(tuple(cur_files.values()), *cur_key)
            if ramp_batch_size:
                batch_limit = min(max_files, batch_limit * 4)
            cur_files, cur_bytes = {}, 0

        if pf.is_remote:
            if remote_ok is None:
                remote_ok = bool(warehouse.supports_remote_native_scan())
            if not remote_ok:
                hint = getattr(warehouse, "remote_native_scan_hint", "")
                raise NativeScanDeclined(
                    (f"warehouse remote HTTPS reader is unavailable{hint}",)
                )
            assert pf.file is not None
            access, err = resolve_http_access(
                pf.file, allow_generic_http=allow_http, cache=url_cache
            )
            if err is not None or access is None:
                raise NativeScanDeclined((err or "failed to resolve HTTPS access",))
            key: tuple[tuple[tuple[str, str], ...], str, bool, str] = (
                access.headers,
                access.origin,
                True,
                pf.compression,
            )
            resolved = replace(pf, uri=access.url)
        else:
            key = ((), "", False, pf.compression)
            resolved = pf

        if cur_files and (key != cur_key or resolved.uri in cur_files):
            yield FileScanBatch(tuple(cur_files.values()), *cur_key)
            if ramp_batch_size:
                batch_limit = min(max_files, batch_limit * 4)
            cur_files, cur_bytes = {}, 0

        cur_key = key
        cur_files[resolved.uri] = resolved
        cur_bytes += fsize

    if cur_files:
        yield FileScanBatch(tuple(cur_files.values()), *cur_key)


_TARGET_WRITE_ERRNOS = frozenset(
    {errno.ENOSPC, errno.EROFS, errno.EACCES, errno.EDQUOT}
)
_TARGET_WRITE_MSGS = ("No space left on device", "Read-only file system")


def _is_target_write_error(exc: Exception, msg: str, target_path: str | None) -> bool:
    if target_path and (target_path in msg or os.path.realpath(target_path) in msg):
        return True
    if isinstance(exc, OSError) and exc.errno in _TARGET_WRITE_ERRNOS:
        return True
    return any(tok in msg for tok in _TARGET_WRITE_MSGS)


def _run_verified_scan_batch(
    plan: FileScanPlan,
    batch: FileScanBatch,
    fn: Callable[[], _R],
    *,
    target_path: str | None = None,
) -> _R:
    """Execute one native scan batch, classify scan errors identically for
    eager INSERT and single-pass COPY, and run post-scan TOCTOU verification."""
    try:
        out = fn()
    except (NativeScanDeclined, StopIteration):
        raise
    except Exception as exc:
        msg = str(exc)
        rules = _format_rules(plan.format)
        if _is_target_write_error(exc, msg, target_path):
            raise
        if rules.reraise_out_of_range and type(exc).__name__ == "OutOfRangeException":
            raise
        try:
            _verify_unpinned_files(batch.files)
        except FileChangedError:
            raise
        except Exception as v_exc:  # noqa: BLE001
            logger.debug(
                "Ignoring verification error after native scan failure: %s",
                redact_url_secrets(str(v_exc)),
            )
        if not isinstance(exc, FileChangedError) and (
            not rules.reraise_null_errors
            or ("NULL value in non-nullable" not in msg and "NULL sys.rand" not in msg)
        ):
            kind = "remote" if batch.is_remote else "local"
            reason = (
                f"{kind} native {plan.format} scan failed: {type(exc).__name__}"
                if rules.redact_scan_error
                else f"{kind} native scan failed: {redact_url_secrets(msg)}"
            )
            raise NativeScanDeclined((reason,), runtime_failure=True) from None
        raise
    try:
        _verify_unpinned_files(batch.files)
    except FileChangedError:
        raise
    except (TimeoutError, OSError) as exc:
        msg = f"post-insert verification failed: {redact_url_secrets(str(exc))}"
        raise NativeScanDeclined((msg,), runtime_failure=True) from None
    return out


def _row_limit_for_batches(later_steps: Sequence["Step"]) -> int | None:
    """Return the maximum number of scan rows needed by ``later_steps`` when a
    leading row-preserving prefix ends in ``LIMIT`` (with optional ``OFFSET``),
    or ``None`` when all batches must be materialized."""
    import datachain.query.dataset as ds

    offset = 0
    limit: int | None = None
    for step in later_steps:
        if isinstance(step, ds.RegenerateSystemColumns):
            continue
        if isinstance(step, ds.SQLOffset):
            if step.offset < 0 or limit is not None:
                return None
            offset += step.offset
        elif isinstance(step, ds.SQLLimit):
            if step.n < 0:
                return None
            if limit is not None:
                break
            if step.n == 0:
                return 0
            limit = step.n
        elif limit is not None:
            break
        elif isinstance(step, ds.SQLSelectExcept) or (
            isinstance(step, ds.SQLSelect)
            and all(_is_plain_col_expr(a) for a in step.args)
        ):
            continue
        else:
            return None
    return (offset + limit) if limit is not None else None


def _materialize_batches(
    warehouse: Any,
    plan: FileScanPlan,
    files: Iterator[FileScanFile],
    *,
    temp_tables: list[str],
    max_rows: int | None = None,
) -> sa.Table:
    """Stream manifest pages and sign remote URLs lazily right before each
    ``insert_native_files`` batch."""
    out_cols: list[sa.Column[Any]] = [
        sa.Column(c.name, c.sql_type) for c in (*plan.columns, *plan.hive)
    ]
    if plan.source_index_col:
        out_cols.append(sa.Column(plan.source_index_col, dc_types.Int64()))
    table = warehouse.create_dataset_rows_table(
        warehouse.temp_table_name(), columns=out_cols
    )
    temp_tables.append(table.name)
    next_id = 1
    try:
        with safe_closing(files):
            if max_rows is None or max_rows > 0:
                for batch in _iter_batches(
                    files,
                    warehouse=warehouse,
                    ramp_batch_size=max_rows is not None,
                ):
                    next_id += _run_verified_scan_batch(
                        plan,
                        batch,
                        partial(
                            warehouse.insert_native_files,
                            table,
                            plan,
                            batch,
                            first_id=next_id,
                        ),
                    )
                    if max_rows is not None and next_id - 1 >= max_rows:
                        break
    except BaseException:
        warehouse.drop_table(table)
        raise
    return table


def _prepare_native_scan(
    spec: NativeScanSpec,
    step: "RowGenerator",
    result: "StepResult",
    later_steps: Sequence["Step"],
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    sys_observable: bool = False,
    single_batch_only: bool = False,
) -> tuple[FileScanPlan, Iterator[FileScanFile]]:
    """Validate native scan eligibility, narrow plan, and open manifest stream."""
    warehouse = query.catalog.warehouse
    plan = spec.plan
    if not warehouse.supports_native_scan:
        wh_name = type(warehouse).__name__
        raise NativeScanDeclined((f"warehouse {wh_name} does not support native",))
    if plan is None:
        raise NativeScanDeclined(spec.decline_reasons or ("not eligible",))
    if plan.format not in warehouse.supported_native_formats:
        wh_name = type(warehouse).__name__
        raise NativeScanDeclined(
            (f"warehouse {wh_name} does not support native {plan.format!r} scan",)
        )
    if spec.has_pushed_filter and (
        sys_observable or any(_names_sys(s.used_columns()) for s in later_steps)
    ):
        raise NativeScanDeclined(
            ("pushed filter with observable sys.id requires Python reader",)
        )

    rules = _format_rules(plan.format)
    outputs = dict(step.udf.output)
    req = build_request(
        later_steps, outputs, table=query.table, uses_sys=sys_observable
    )
    requested = req.columns if req is not None else None
    effective = set(kept_signals(outputs, requested))
    if not spec.projectable and rules.validate_unprojected_cols:
        effective |= {c.name for c in plan.columns}
    narrowed, meta_cols = _narrow_plan(
        plan,
        effective,
        requested,
        supports_file_row_number=(
            warehouse.supports_native_file_row_number and rules.supports_file_row_number
        ),
    )
    if spec.delta_key_presence or any(
        out_c != f"{plan.source_col_name}__{in_c}" for in_c, out_c in spec.delta_key
    ):
        raise NativeScanDeclined(
            ("unverified delta_key mapping requires Python reader",)
        )
    source_kwargs_json = (
        to_json_text(spec.source_kwargs or {})
        if any(attr == "kwargs" for _, attr in meta_cols)
        else "{}"
    )
    params = getattr(step.udf.inner, "params", None)
    file_type = params.values.get("file") if params is not None else None
    file_origin = resolve_file_origin(file_type)
    read_md5 = file_origin is None or file_origin._inherits_added_field("md5")
    read_is_deleted = file_origin is None or file_origin._inherits_added_field(
        "is_deleted"
    )
    if not read_md5 and any(attr == "md5" for _, attr in meta_cols):
        raise NativeScanDeclined(("custom File subclass overrides md5",))
    if not read_is_deleted and any(attr == "is_deleted" for _, attr in meta_cols):
        raise NativeScanDeclined(("custom File subclass overrides is_deleted",))
    file_stream = _iter_manifest_files(
        result.query_generator.select(),
        plan,
        query=query,
        temp_tables=temp_tables,
        allow_local=warehouse.supports_local_native_scan,
        caching=step.cache,
        hive_terms=req.terms if req is not None else (),
        meta_cols=meta_cols,
        source_kwargs_json=source_kwargs_json,
        read_md5=read_md5,
        read_is_deleted=read_is_deleted,
        single_batch_only=single_batch_only,
    )
    return narrowed, file_stream


def execute_native_file_scan(
    spec: NativeScanSpec,
    step: "RowGenerator",
    result: "StepResult",
    later_steps: Sequence["Step"],
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    sys_observable: bool = False,
) -> "StepResult | None":
    """Shared orchestrator for warehouse-native file scans (Parquet, CSV, JSONL)."""
    from datachain.query.dataset import step_result

    mode = resolve_native_scan_mode(query.ext_settings)
    if mode == "off":
        return None

    warehouse = query.catalog.warehouse
    try:
        narrowed, file_stream = _prepare_native_scan(
            spec,
            step,
            result,
            later_steps,
            query=query,
            temp_tables=temp_tables,
            sys_observable=sys_observable,
        )
        with _suppress_remote_scan_warning() if mode == "require" else nullcontext():
            table = _materialize_batches(
                warehouse,
                narrowed,
                file_stream,
                temp_tables=temp_tables,
                max_rows=_row_limit_for_batches(later_steps),
            )
    except NativeScanDeclined as exc:
        if mode == "require":
            raise
        _log_native_scan_decline(exc, fmt=spec.format)
        return None

    def q_scan(*columns: Any) -> Select:
        return sa.select(*(columns or table.c)).select_from(table)

    return step_result(q_scan, table.c, dependencies=result.dependencies)


def try_native_file_scan_apply(
    udf: Any,
    step: Any,
    result: Any,
    later_steps: Any,
    *,
    query: Any,
    temp_tables: list[str],
    sys_observable: bool = False,
) -> Any:
    if resolve_native_scan_mode(query.ext_settings) == "off":
        return None
    spec_fn = getattr(udf, "native_scan_spec", None)
    if spec_fn is None or (spec := spec_fn()) is None:
        return None
    return execute_native_file_scan(
        spec,
        step,
        result,
        later_steps,
        query=query,
        temp_tables=temp_tables,
        sys_observable=sys_observable,
    )


def _single_pass_guarded_steps(ds: Any) -> tuple[type, ...]:
    return (ds.SQLFilter, ds.SQLLimit, ds.SQLOffset, ds.SQLGroupBy, ds.SQLDistinct)


def _is_prefix_safe(steps: Sequence["Step"]) -> bool:
    import datachain.query.dataset as ds

    allowed = (
        ds.SQLFilter,
        ds.SQLSelect,
        ds.SQLSelectExcept,
        ds.SQLOrderBy,
        ds.SQLLimit,
        ds.SQLOffset,
        ds.SQLMutate,
        ds.RegenerateSystemColumns,
    )
    for s in steps:
        if isinstance(s, ds.SQLUnion):
            if not s.from_storage or any(
                (q.starting_step is not None and q.starting_step.is_external)
                or not _is_prefix_safe(q.steps)
                for q in s.queries
            ):
                return False
        elif not isinstance(s, allowed):
            return False
    return True


def _is_plain_col_expr(arg: Any, *, allow_order_mods: bool = False) -> bool:
    if isinstance(arg, str) or (
        isinstance(arg, sa.sql.elements.ColumnClause) and not arg.is_literal
    ):
        return True
    return (
        allow_order_mods
        and isinstance(arg, sa.sql.elements.UnaryExpression)
        and _is_plain_col_expr(arg.element, allow_order_mods=True)
    )


def _locate_single_pass_gen(steps: Sequence["Step"]) -> int | None:
    import datachain.query.dataset as ds

    gen_indices = [i for i, s in enumerate(steps) if isinstance(s, ds.RowGenerator)]
    if len(gen_indices) != 1:
        return None
    idx = gen_indices[0]
    gen_step = steps[idx]
    assert isinstance(gen_step, ds.RowGenerator)
    spec_fn = getattr(gen_step.udf.inner, "native_scan_spec", None)
    spec = spec_fn() if gen_step.partition_by is None and spec_fn is not None else None
    if spec is None or not _is_prefix_safe(steps[:idx]):
        return None
    suffix = steps[idx + 1 :]
    if spec.plan is None and not (spec.format == "parquet" and spec.projectable):
        return None
    if _format_rules(spec.format).single_pass_arbitrary_sql:
        allowed_steps = (
            ds.SQLSelect,
            ds.SQLSelectExcept,
            ds.SQLMutate,
            ds.SQLOrderBy,
            *_single_pass_guarded_steps(ds),
        )
        last_idx = len(suffix) - 1
        ok = all(
            isinstance(s, allowed_steps)
            or (isinstance(s, ds.SQLCount) and i == last_idx)
            for i, s in enumerate(suffix)
        )
    else:
        ok = all(
            isinstance(s, ds.SQLSelectExcept)
            or (
                isinstance(s, ds.SQLSelect)
                and all(_is_plain_col_expr(a) for a in s.args)
            )
            or (
                isinstance(s, ds.SQLOrderBy)
                and all(_is_plain_col_expr(a, allow_order_mods=True) for a in s.args)
            )
            for s in suffix
        )
    return idx if ok else None


def _apply_step_chain(
    warehouse: Any,
    res: "StepResult",
    steps: Sequence["Step"],
    temp_tables: list[str],
) -> tuple["StepResult", set[Any]]:
    from datachain.query.dataset import QueryState

    deps = set(res.dependencies)
    state = QueryState(warehouse)
    for step in steps:
        res = step.apply(res.query_generator, temp_tables, state)
        deps.update(res.dependencies)
        if step.resets_query_state_after_apply:
            state.reset()
    return res, deps


def _apply_fused_suffix(
    warehouse: Any,
    narrowed: FileScanPlan,
    batch: FileScanBatch | None,
    later_steps: Sequence["Step"],
    temp_tables: list[str],
    *,
    validate_stored_rand: bool = False,
    skip_null_guards: bool = False,
    row_offsets: Sequence[int] | None = None,
) -> "StepResult":
    from datachain.query.dataset import step_result

    scan_sub = warehouse.build_native_scan_select(
        narrowed,
        batch,
        validate_stored_rand=validate_stored_rand,
        skip_null_guards=skip_null_guards,
        row_offsets=row_offsets,
    ).subquery("__dc_pq_scan")
    init = step_result(
        lambda *cols: sa.select(*(cols or scan_sub.c)).select_from(scan_sub),
        scan_sub.c,
    )
    return _apply_step_chain(warehouse, init, later_steps, temp_tables)[0]


def _referenced_scan_columns(
    later_steps: Sequence["Step"],
    final_names: set[str],
    initial_names: set[str] | None = None,
) -> set[str]:
    """Backward liveness over ``later_steps``: return scan column names actually
    referenced to produce ``final_names`` (not merely overwritten by name)."""
    import datachain.query.dataset as ds

    live = set(final_names)
    for step in reversed(later_steps):
        if isinstance(step, ds.SQLCount):
            live = set()
        elif isinstance(step, (ds.SQLGroupBy, ds.SQLDistinct)):
            used = step.used_columns()
            base = (
                set(initial_names)
                if used is None and initial_names is not None
                else set(used or ())
            )
            live = base if isinstance(step, ds.SQLGroupBy) else live | base
        elif isinstance(step, (ds.SQLFilter, ds.SQLOrderBy)):
            live |= step.used_columns() or set()
        elif isinstance(step, ds.SQLMutate):
            prev_live = live
            live = prev_live - {c.name for c in step.args}
            for arg in step.args:
                if arg.name in prev_live and (used := ds._expr_columns([arg])):
                    live |= used
        elif isinstance(step, ds.SQLSelect) and step.args:
            prev_live, live = live, set()
            for sel_arg in step.parse_cols(step.args):
                sel_any: Any = sel_arg
                out_name = (
                    sel_any
                    if isinstance(sel_any, str)
                    else getattr(sel_any, "name", None)
                )
                if out_name is None or out_name in prev_live:
                    live |= (
                        {sel_any}
                        if isinstance(sel_any, str)
                        else (ds._expr_columns([sel_any]) or set())
                    )
    return live


def _build_fused_query(
    warehouse: Any,
    narrowed: FileScanPlan,
    batch: FileScanBatch | None,
    later_steps: Sequence["Step"],
    temp_tables: list[str],
    *,
    projectable: bool,
    skip_null_guards: bool = False,
    row_offsets: Sequence[int] | None = None,
) -> tuple["StepResult", FileScanPlan]:
    rules = _format_rules(narrowed.format)
    must_validate_all = rules.validate_dropped_cols or (
        rules.validate_unprojected_cols and not projectable
    )
    initial_names = {
        "sys__id",
        "sys__rand",
        *(c.name for c in (*narrowed.columns, *narrowed.hive)),
        *((narrowed.source_index_col,) if narrowed.source_index_col else ()),
    }
    fused_res = _apply_fused_suffix(
        warehouse,
        narrowed,
        batch,
        later_steps,
        temp_tables,
        skip_null_guards=skip_null_guards,
        row_offsets=row_offsets,
    )
    final_names = {c.name for c in fused_res.query_generator.columns}
    live_scan_cols = _referenced_scan_columns(later_steps, final_names, initial_names)
    already_val = {c.name for c in narrowed.validate_only}
    dropped = tuple(
        c
        for c in narrowed.columns
        if c.name not in live_scan_cols
        and c.name not in already_val
        and (must_validate_all or (c.not_null and not skip_null_guards))
    )
    validate_sr = (
        narrowed.stored_rand
        and not skip_null_guards
        and "sys__rand" not in live_scan_cols
    )
    if dropped:
        narrowed = replace(narrowed, validate_only=(*narrowed.validate_only, *dropped))
    if dropped or validate_sr:
        fused_res = _apply_fused_suffix(
            warehouse,
            narrowed,
            batch,
            later_steps,
            temp_tables,
            validate_stored_rand=validate_sr,
            skip_null_guards=skip_null_guards,
            row_offsets=row_offsets,
        )
    return fused_res, narrowed


def _take_single_pass_batch(
    file_stream: Iterator[FileScanFile],
    *,
    warehouse: Any,
    has_row_limit: bool,
) -> FileScanBatch | None:
    """Return the sole batch for single-pass COPY, or raise
    ``_SinglePassFallbackError`` if the manifest requires multiple batches or
    is a multi-file leading ``LIMIT``/``OFFSET`` query."""
    if has_row_limit:
        first = next(file_stream, None)
        if first is None:
            return None
        if next(file_stream, None) is not None:
            raise _SinglePassFallbackError
        file_stream = iter((first,))
    batches = _iter_batches(file_stream, warehouse=warehouse)
    b1 = next(batches, None)
    if b1 is not None and next(batches, None) is not None:
        raise _SinglePassFallbackError
    return b1


def _try_single_pass_native_copy(
    dq: "DatasetQuery",
    execute_fn: Callable[
        ["QueryGenerator", Callable[[Callable[[], _R], str | None], _R]],
        _T,
    ],
    *,
    uses_sys: bool = False,
) -> tuple[Literal["done", "fallback_native", "fallback_python"], _T | None]:
    """Attempt single-pass native ``COPY`` fusion without an intermediate temp
    table for eligible DuckDB ``save()`` and ``to_parquet``/``to_csv``/``to_jsonl``
    chains."""
    import datachain.query.dataset as ds

    mode = resolve_native_scan_mode(dq.ext_settings)
    warehouse = dq.catalog.warehouse
    gen_idx = (
        _locate_single_pass_gen(dq.steps)
        if mode != "off"
        and warehouse.can_single_pass_copy()
        and not dq._is_chunked()
        and (dq.starting_step is None or not dq.starting_step.is_external)
        else None
    )
    if gen_idx is None:
        return "fallback_native", None

    dq.resolve_all_listings(narrow=not uses_sys)
    if dq.starting_step is not None and dq.starting_step.is_external:
        return "fallback_native", None

    local_temp_tables: list[str] = []
    spec: NativeScanSpec | None = None
    try:
        init = (
            dq.starting_step.apply()
            if dq.starting_step is not None
            else ds.step_result(sa.select, ())
        )
        prefix_res, deps = _apply_step_chain(
            warehouse, init, dq.steps[:gen_idx], local_temp_tables
        )
        later_steps = dq.steps[gen_idx + 1 :]
        gen_step = narrow_step(dq.steps[gen_idx], later_steps, table=dq.table)
        assert isinstance(gen_step, ds.RowGenerator)
        gen_step.udf.inner.validate_read()
        spec_fn = getattr(gen_step.udf.inner, "native_scan_spec", None)
        spec = spec_fn() if spec_fn is not None else None
        if spec is None or (spec.plan is None and mode != "require"):
            return "fallback_native", None

        narrowed, file_stream = _prepare_native_scan(
            spec,
            gen_step,
            prefix_res,
            later_steps,
            query=dq,
            temp_tables=local_temp_tables,
            sys_observable=uses_sys,
            single_batch_only=True,
        )

        # Parquet plans with runtime error() guards (stored_rand or not_null)
        # must not fuse SQLFilter/SQLLimit/SQLOffset unless footer stats prove
        # every guarded column is null-free across all row groups.
        has_guarded_parquet_filter = (
            _format_rules(narrowed.format).single_pass_arbitrary_sql
            and (
                narrowed.stored_rand
                or any(c.not_null for c in (*narrowed.columns, *narrowed.validate_only))
            )
            and any(
                isinstance(s, (*_single_pass_guarded_steps(ds), ds.SQLCount))
                for s in later_steps
            )
        )
        with (
            safe_closing(file_stream),
            _suppress_remote_scan_warning() if mode == "require" else nullcontext(),
        ):
            b1 = _take_single_pass_batch(
                file_stream,
                warehouse=warehouse,
                has_row_limit=_row_limit_for_batches(later_steps) is not None,
            )

        need_row_offsets = (
            b1 is not None
            and narrowed.format == "parquet"
            and len(b1.files) > 1
            and (bool(narrowed.hive) or bool(narrowed.source_index_col))
        )
        row_offsets: list[int] | None = None
        if b1 is not None and (has_guarded_parquet_filter or need_row_offsets):
            null_free, row_offsets = warehouse.inspect_parquet_batch_footers(
                b1,
                narrowed,
                check_null_free=has_guarded_parquet_filter,
                compute_row_offsets=need_row_offsets,
            )
            if has_guarded_parquet_filter and not null_free:
                raise _SinglePassFallbackError
        fused_res, narrowed = _build_fused_query(
            warehouse,
            narrowed,
            b1,
            later_steps,
            local_temp_tables,
            projectable=spec.projectable,
            skip_null_guards=has_guarded_parquet_filter,
            row_offsets=row_offsets,
        )

        def _run_copy(fn: Callable[[], _R], target_path: str | None = None) -> _R:
            if b1 is None:
                return fn()

            def _exec() -> _R:
                with warehouse.native_scan_context(b1, plan=narrowed):
                    return fn()

            return _run_verified_scan_batch(
                narrowed, b1, _exec, target_path=target_path
            )

        prev_deps = dq.dependencies
        dq.dependencies = deps
        try:
            return "done", execute_fn(fused_res.query_generator, _run_copy)
        except BaseException:
            dq.dependencies = prev_deps
            raise
    except _SinglePassFallbackError:
        return "fallback_native", None
    except NativeScanDeclined as exc:
        if mode == "require":
            raise
        _log_native_scan_decline(
            exc,
            fmt=spec.format if spec is not None else None,
            info_prefix="Single-pass native copy declined",
        )
        return "fallback_python", None
    finally:
        for tbl_name in reversed(local_temp_tables):
            with suppress(Exception):
                warehouse.drop_table(tbl_name, if_exists=True)


def run_with_single_pass(
    dq: "DatasetQuery",
    execute_fn: Callable[
        ["QueryGenerator", Callable[[Callable[[], _R], str | None], _R] | None],
        _T,
    ],
    *,
    enabled: bool = True,
    save: bool = False,
    uses_sys: bool = False,
) -> _T:
    """Run ``execute_fn`` via single-pass native COPY when eligible, falling
    back cleanly to standard native materialization or Python scan."""
    sp_status: str = "fallback_native"
    if enabled and dq.catalog.warehouse.can_single_pass_copy(save=save):
        sp_status, value = _try_single_pass_native_copy(
            dq, execute_fn, uses_sys=uses_sys
        )
        if sp_status == "done":
            return cast("_T", value)
    if sp_status == "fallback_python":
        fallback_dq = dq.clone(new_table=False)
        fallback_dq.ext_settings = {**dq.ext_settings, "native_scan": "off"}
        qg = fallback_dq.apply_steps(uses_sys=uses_sys, temp_tables=dq.temp_table_names)
        dq.dependencies = fallback_dq.dependencies
    else:
        qg = dq.apply_steps(uses_sys=uses_sys)
    return execute_fn(qg, None)
