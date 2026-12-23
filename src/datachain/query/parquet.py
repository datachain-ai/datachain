"""Dialect-neutral native Parquet batch ingestion orchestrator.

Shared by DuckDB (CLI) and ClickHouse (Studio). Materializes eligible
``ArrowGenerator`` steps directly into a DataChain output table via bounded
``warehouse.insert_parquet(...)`` batches.
"""

import itertools
import logging
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import pyarrow as pa
import sqlalchemy as sa
from fsspec.implementations.local import LocalFileSystem
from sqlalchemy.sql.selectable import Select

from datachain.error import DataChainError
from datachain.lib.arrow_filter import to_arrow_filter
from datachain.lib.arrow_native import ParquetColumn, ParquetPlan, hive_type_spec
from datachain.lib.file import File, FileChangedError
from datachain.lib.settings import NATIVE_SCAN_MODES, NativeScanMode, SettingsError
from datachain.query.parquet_urls import redact_url_secrets, resolve_http_access
from datachain.query.pushdown import _names_sys, build_request, kept_signals
from datachain.sql import types as dc_types
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.query.dataset import DatasetQuery, Step, StepResult

logger = logging.getLogger("datachain")

NATIVE_SCAN_ENV_VAR = "DATACHAIN_NATIVE_SCAN"
DEFAULT_BATCH_MAX_FILES = 1000
DEFAULT_MANIFEST_PAGE_SIZE = 1000
DEFAULT_BATCH_MAX_DATA_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB per batch
_HIVE_INT_RE = re.compile(r"-?[0-9]+")
_HIVE_NULL_MARKERS = frozenset({"__HIVE_DEFAULT_PARTITION__"})
_DUCKDB_GLOB_CHARS = frozenset("*?[]")
_NATIVE_SOURCE_META: dict[str, dc_types.SQLType] = {
    "file__source": dc_types.String(),
    "file__path": dc_types.String(),
    "file__size": dc_types.Int64(),
    "file__version": dc_types.String(),
    "file__etag": dc_types.String(),
}


class NativeScanDeclined(DataChainError):  # noqa: N818
    """Raised when ``native_scan='require'`` and a Parquet scan cannot run natively."""

    def __init__(self, reasons: Sequence[str]) -> None:
        self.reasons = tuple(reasons) or ("not eligible for native Parquet scan",)
        super().__init__(
            "Native Parquet scan required but declined: " + "; ".join(self.reasons)
        )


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
class ParquetFile:
    """One resolved Parquet file ready for warehouse ingestion."""

    uri: str = field(repr=False)
    hive_values: Mapping[str, Any] = field(default_factory=dict)
    file: File | None = field(default=None, repr=False)
    is_remote: bool = False


@dataclass(frozen=True)
class ParquetBatch:
    """One bounded batch of Parquet files sharing identical HTTP headers."""

    files: tuple[ParquetFile, ...]
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    origin: str = ""
    is_remote: bool = False


def parse_hive_value(raw: str, sql_t: dc_types.SQLType) -> tuple[bool, Any]:  # noqa: PLR0911
    """Parse a URL-decoded Hive segment value into the target Python value."""
    val = unquote(raw)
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
    hive_cols: Sequence[ParquetColumn],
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
        k = unquote(raw_k)
        if k in physical_names:
            return None
        if (hc := wanted.get(k)) is not None and hc.name not in found:
            ok, parsed = parse_hive_value(v, hc.sql_type)
            if not ok or (parsed is None and hc.not_null):
                return None
            found[hc.name] = parsed
    return found if len(found) == len(wanted) else None


def _prune_hive_files(
    files: Sequence[ParquetFile],
    hive_cols: Sequence[ParquetColumn],
    terms: Sequence[Any],
    *,
    table: Any,
) -> list[ParquetFile]:
    """Filter ``files`` using Arrow expressions over Hive partition values."""
    if not files or not hive_cols or not terms:
        return list(files)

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
        if file._caching_enabled:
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
    plan: ParquetPlan,
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    allow_local: bool,
    hive_terms: Sequence[Any] = (),
) -> Iterator[ParquetFile]:
    """Snapshot manifest into a temp table, run O(1)-RAM SQL pre-flight checks,
    and stream surviving ``ParquetFile``s in bounded pages."""
    eff_page = max(1, DEFAULT_MANIFEST_PAGE_SIZE)
    cols = {c.name for c in input_sel.selected_columns}
    required = tuple(_NATIVE_SOURCE_META)
    if not set(required) <= cols:
        raise NativeScanDeclined(("input query does not expose File columns",))

    opt_cols = ("file__is_latest", "file__location", "file__is_deleted", "file__md5")
    has_md5 = "file__md5" in cols
    snap_cols = [*required, *(c for c in opt_cols if c in cols)]
    wh = query.catalog.warehouse
    raw_sub = input_sel.subquery("__dc_pq_in")
    snap_name = wh.temp_table_name()
    temp_tables.append(snap_name)
    src = wh.create_pre_udf_table(
        sa.select(*(raw_sub.c[n] for n in snap_cols)).select_from(raw_sub),
        snap_name,
    )
    _preflight_manifest(wh, src, schemas_checked=plan.schemas_checked)

    stream_cols = [*required, *(("file__md5",) if has_md5 else ()), "sys__id"]
    manifest_q = sa.select(*(src.c[n] for n in stream_cols)).select_from(src)
    caching = bool(query.ext_settings.get("cache", False))
    with safe_closing(
        wh.dataset_select_paginated(manifest_q, page_size=eff_page)
    ) as it:
        while page_rows := list(itertools.islice(it, eff_page)):
            page_files: list[ParquetFile] = []
            for raw_row in page_rows:
                source, path, size, version, etag = raw_row[:5]
                md5 = raw_row[5] if has_md5 else ""
                uri = f"{source}/{path}"
                f = File(
                    source=source,
                    path=path,
                    size=size or 0,
                    version=version or "",
                    etag=etag or "",
                    md5=md5 or "",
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
                    ParquetFile(
                        uri=uri,
                        hive_values=hive_vals,
                        file=f,
                        is_remote=True,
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
                if to_cache:
                    with ThreadPoolExecutor(
                        max_workers=min(16, len(to_cache))
                    ) as pool:
                        list(pool.map(lambda f: f.ensure_cached(), to_cache))
            for pf in page_files:
                assert pf.file is not None
                if allow_local and (local_uri := _resolve_local_path(pf.file)):
                    pf = replace(pf, uri=local_uri, is_remote=False)
                if plan.source_col_name:
                    meta_vals = {
                        f"{plan.source_col_name}__{col}": getattr(
                            pf.file, col.removeprefix("file__")
                        )
                        for col in _NATIVE_SOURCE_META
                    }
                    pf = replace(pf, hive_values={**pf.hive_values, **meta_vals})
                yield pf


def _narrow_plan(
    plan: ParquetPlan,
    effective: set[str],
    req_columns: frozenset[str] | set[str] | None,
) -> ParquetPlan:
    """Narrow ``plan`` to ``effective`` columns; append projected
    ``source.file.{source,path,size,version,etag}`` into ``plan.hive``."""
    meta_cols: list[ParquetColumn] = []
    if plan.source_col_name:
        src = plan.source_col_name
        src_prefix = f"{src}__"
        if any(k == src or k.startswith(src_prefix) for k in effective):
            live_src = [
                c
                for c in sorted(req_columns or ())
                if c == src or c.startswith(src_prefix)
            ]
            meta_cols = [
                ParquetColumn(c, c, _NATIVE_SOURCE_META[suffix])
                for c in live_src
                if (suffix := c.removeprefix(src_prefix)) in _NATIVE_SOURCE_META
            ]
            if not live_src or len(meta_cols) != len(live_src):
                msg = (
                    "source=True requires Python reader; pass source=False or "
                    ".select(...) for native Parquet scan"
                )
                raise NativeScanDeclined((msg,))
    return replace(
        plan,
        columns=tuple(c for c in plan.columns if c.name in effective),
        hive=(*(h for h in plan.hive if h.name in effective), *meta_cols),
        source_col_name=None,
    )


def _verify_unpinned_files(files: Sequence[ParquetFile]) -> None:
    """Post-INSERT verification for unpinned remote files to close TOCTOU."""
    checks: list[tuple[Any, File]] = []
    for pf in files:
        if not pf.is_remote or pf.file is None:
            continue
        client = (
            pf.file._catalog.get_client(pf.file.source) if pf.file._catalog else None
        )
        if client is not None and not client._is_pinned(pf.file):
            checks.append((client, pf.file))
    if checks:
        with ThreadPoolExecutor(max_workers=min(16, len(checks))) as pool:
            list(pool.map(lambda cf: cf[0].check_unchanged(cf[1]), checks))


def _iter_batches(
    files: Iterator[ParquetFile], *, warehouse: Any
) -> Iterator[ParquetBatch]:
    """Yield ``ParquetBatch`` lazily from a streaming manifest, signing remote
    URLs per batch and enforcing count, byte, origin, and header boundaries."""
    max_files = max(1, DEFAULT_BATCH_MAX_FILES)
    max_bytes = DEFAULT_BATCH_MAX_DATA_BYTES
    local_key: tuple[tuple[tuple[str, str], ...], str, bool] = ((), "", False)
    cur_files: dict[str, ParquetFile] = {}
    cur_key = local_key
    cur_bytes = 0
    remote_ok: bool | None = None
    url_cache: dict[str, Any] = {}
    allow_http = bool(getattr(warehouse, "supports_generic_http_parquet", False))

    for pf in files:
        fsize = max(0, pf.file.size) if pf.file is not None else 0
        if cur_files and (
            len(cur_files) >= max_files
            or (cur_bytes > 0 and cur_bytes + fsize > max_bytes)
        ):
            yield ParquetBatch(tuple(cur_files.values()), *cur_key)
            cur_files, cur_bytes = {}, 0

        if pf.is_remote:
            if remote_ok is None:
                remote_ok = bool(warehouse.supports_remote_parquet())
            if not remote_ok:
                raise NativeScanDeclined(
                    ("warehouse remote HTTPS Parquet reader is unavailable",)
                )
            assert pf.file is not None
            access, err = resolve_http_access(
                pf.file, allow_generic_http=allow_http, cache=url_cache
            )
            if err is not None or access is None:
                raise NativeScanDeclined((err or "failed to resolve HTTPS access",))
            key: tuple[tuple[tuple[str, str], ...], str, bool] = (
                access.headers,
                access.origin,
                True,
            )
            resolved = replace(pf, uri=access.url)
        else:
            key = local_key
            resolved = pf

        if cur_files and (key != cur_key or resolved.uri in cur_files):
            yield ParquetBatch(tuple(cur_files.values()), *cur_key)
            cur_files, cur_bytes = {}, 0

        cur_key = key
        cur_files[resolved.uri] = resolved
        cur_bytes += fsize

    if cur_files:
        yield ParquetBatch(tuple(cur_files.values()), *cur_key)


def _materialize_batches(
    warehouse: Any,
    plan: ParquetPlan,
    files: Iterator[ParquetFile],
    *,
    temp_tables: list[str],
) -> sa.Table:
    """Stream manifest pages and sign remote URLs lazily right before each
    ``insert_parquet`` batch."""
    out_cols: list[sa.Column[Any]] = [
        sa.Column(c.name, c.sql_type) for c in (*plan.columns, *plan.hive)
    ]
    table = warehouse.create_udf_table(out_cols)
    temp_tables.append(table.name)
    next_id = 1
    try:
        with safe_closing(files):
            for batch in _iter_batches(files, warehouse=warehouse):
                try:
                    next_id += warehouse.insert_parquet(
                        table, plan, batch, first_id=next_id
                    )
                except Exception as exc:
                    _verify_unpinned_files(batch.files)
                    msg = str(exc)
                    if (
                        not isinstance(exc, FileChangedError)
                        and "NULL value in non-nullable" not in msg
                        and "NULL sys.rand" not in msg
                    ):
                        kind = "remote" if batch.is_remote else "local"
                        raise NativeScanDeclined(
                            (f"{kind} native scan failed: {redact_url_secrets(msg)}",)
                        ) from None
                    raise
                else:
                    _verify_unpinned_files(batch.files)
    except BaseException:
        warehouse.drop_table(table)
        raise
    return table


def try_native_parquet(
    step: "Step",
    result: "StepResult",
    later_steps: Sequence["Step"],
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    sys_observable: bool = False,
) -> "StepResult | None":
    """Attempt to materialize an ``ArrowGenerator`` step via warehouse-native
    ``insert_parquet`` batches into a DataChain output table."""
    from datachain.lib.arrow import ArrowGenerator
    from datachain.query.dataset import RowGenerator, step_result

    if not isinstance(step, RowGenerator) or not isinstance(
        gen := step.udf.inner, ArrowGenerator
    ):
        return None

    mode = resolve_native_scan_mode(query.ext_settings)
    if mode == "off":
        return None

    warehouse = query.catalog.warehouse
    try:
        if not warehouse.supports_native_parquet:
            wh_name = type(warehouse).__name__
            raise NativeScanDeclined((f"warehouse {wh_name} does not support native",))
        plan: ParquetPlan | None = gen.native_plan
        if plan is None:
            raise NativeScanDeclined(gen.native_decline_reasons or ("not eligible",))
        if gen.filter is not None and (
            sys_observable or any(_names_sys(s.used_columns()) for s in later_steps)
        ):
            raise NativeScanDeclined(
                ("pushed filter with observable sys.id requires Python reader",)
            )

        outputs = dict(step.udf.output)
        req = build_request(later_steps, outputs, table=query.table)
        requested = req.columns if req is not None else None
        effective = set(kept_signals(outputs, requested))
        narrowed = _narrow_plan(plan, effective, requested)
        if gen.delta_key_presence or any(
            out_c != f"{plan.source_col_name}__{in_c}"
            for in_c, out_c in (gen.delta_key or ())
        ):
            raise NativeScanDeclined(
                ("unverified delta_key mapping requires Python reader",)
            )
        file_stream = _iter_manifest_files(
            result.query_generator.select(),
            plan,
            query=query,
            temp_tables=temp_tables,
            allow_local=warehouse.supports_local_parquet,
            hive_terms=req.terms if req is not None else (),
        )
        table = _materialize_batches(
            warehouse, narrowed, file_stream, temp_tables=temp_tables
        )
    except NativeScanDeclined as exc:
        if mode == "require":
            raise
        logger.info("Native Parquet scan declined: %s", "; ".join(exc.reasons))
        return None

    def q_scan(*columns: Any) -> Select:
        return sa.select(*(columns or table.c)).select_from(table)

    return step_result(q_scan, table.c, dependencies=result.dependencies)
