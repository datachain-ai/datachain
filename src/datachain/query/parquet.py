"""Dialect-neutral native file-scan batch ingestion orchestrator.

Shared by DuckDB (CLI) and ClickHouse (Studio). Materializes eligible
``ArrowGenerator`` steps directly into a DataChain output table via bounded
``warehouse.insert_native_files(...)`` batches.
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
from datachain.lib.arrow_native import FileScanColumn, FileScanPlan, hive_type_spec
from datachain.lib.file import File
from datachain.lib.parquet_urls import resolve_http_access
from datachain.lib.settings import NATIVE_SCAN_MODES, NativeScanMode, SettingsError
from datachain.query.pushdown import _names_sys, build_request, kept_signals
from datachain.sql import types as dc_types
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.lib.arrow import ArrowGenerator
    from datachain.query.dataset import DatasetQuery, RowGenerator, Step, StepResult

logger = logging.getLogger("datachain")

NATIVE_SCAN_ENV_VAR = "DATACHAIN_NATIVE_SCAN"
DEFAULT_BATCH_MAX_FILES = 1000
DEFAULT_BATCH_MAX_DATA_BYTES = 50 * 1024 * 1024 * 1024  # 50 GiB per batch
DEFAULT_MANIFEST_PAGE_SIZE = 10_000
_HIVE_NULL_MARKERS = frozenset({"__HIVE_DEFAULT_PARTITION__"})
_HIVE_INT_RE = re.compile(r"[+-]?[0-9]+")
_DUCKDB_GLOB_CHARS = frozenset("*?[]")


class NativeScanDeclined(DataChainError):  # noqa: N818
    """Raised when ``native_scan='require'`` and a scan cannot run natively."""

    def __init__(self, reasons: Sequence[str]) -> None:
        self.reasons = tuple(reasons) or ("not eligible for native file scan",)
        super().__init__(
            "Native file scan required but declined: " + "; ".join(self.reasons)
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
class FileScanFile:
    """One resolved file ready for warehouse ingestion."""

    uri: str = field(repr=False)
    hive_values: Mapping[str, Any] = field(default_factory=dict)
    file: File | None = field(default=None, repr=False)
    is_remote: bool = False


@dataclass(frozen=True)
class FileScanBatch:
    """One bounded batch of files sharing identical HTTP headers."""

    files: tuple[FileScanFile, ...]
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    origin: str = ""
    is_remote: bool = False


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
            if not ok:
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
        local = file.get_fs_path()
        if any(ch in local for ch in _DUCKDB_GLOB_CHARS):
            raise NativeScanDeclined(
                (f"local path contains glob metacharacters: {local!r}",)
            )
        return local
    cached = file.get_local_path()
    if cached and os.path.exists(cached):
        if any(ch in cached for ch in _DUCKDB_GLOB_CHARS):
            raise NativeScanDeclined(
                (f"cached path contains glob metacharacters: {cached!r}",)
            )
        return cached
    return None


def _preflight_manifest(
    wh: Any,
    src: Any,
    *,
    cols: set[str],
    schemas_checked: bool,
) -> None:
    """Run O(1)-RAM SQL pre-flight checks before inserting any file batch."""
    checks: list[tuple[Select, int, str]] = []
    if not schemas_checked:
        checks.append(
            (
                sa.select(sa.literal(1)).select_from(src).limit(2),
                1,
                "multi-file explicit output requires verified uniform schemas",
            )
        )
    bad_preds: list[Any] = []
    if "file__is_latest" in cols:
        bad_preds.append(src.c["file__is_latest"] == False)  # noqa: E712
    if "file__is_deleted" in cols:
        bad_preds.append(src.c["file__is_deleted"] == True)  # noqa: E712
    if "file__location" in cols:
        loc = src.c["file__location"]
        bad_preds.append(sa.and_(loc.is_not(None), loc != "", loc != "null"))
    if bad_preds:
        checks.append(
            (
                sa.select(sa.literal(1))
                .select_from(src)
                .where(sa.or_(*bad_preds))
                .limit(1),
                0,
                "manifest contains non-latest, deleted, or archive files",
            )
        )
    checks.append(
        (
            sa.select(sa.literal(1))
            .select_from(src)
            .group_by(src.c["file__source"], src.c["file__path"])
            .having(sa.func.count() > 1)
            .limit(1),
            0,
            "duplicate file URI in input manifest",
        )
    )
    for q, max_ok, msg in checks:
        if wh.query_count(q) > max_ok:
            raise NativeScanDeclined((msg,))


def _iter_manifest_files(
    input_sel: Select,
    plan: FileScanPlan,
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    allow_local: bool,
    caching: bool = False,
    hive_terms: Sequence[Any] = (),
) -> Iterator[FileScanFile]:
    """Snapshot manifest into a temp table, run O(1)-RAM SQL pre-flight checks,
    and stream surviving ``FileScanFile``s in bounded pages."""
    eff_page = max(1, DEFAULT_MANIFEST_PAGE_SIZE)
    cols = {c.name for c in input_sel.selected_columns}
    required = (
        "file__source",
        "file__path",
        "file__size",
        "file__version",
        "file__etag",
    )
    if not set(required) <= cols:
        raise NativeScanDeclined(("input query does not expose File columns",))

    opt_cols = ("file__is_latest", "file__location", "file__is_deleted")
    snap_cols = [*required, *(c for c in opt_cols if c in cols)]
    wh = query.catalog.warehouse
    raw_sub = input_sel.subquery("__dc_pq_in")
    snap_name = wh.temp_table_name()
    temp_tables.append(snap_name)
    src = wh.create_pre_udf_table(
        sa.select(*(raw_sub.c[n] for n in snap_cols)).select_from(raw_sub),
        snap_name,
    )
    _preflight_manifest(wh, src, cols=cols, schemas_checked=plan.schemas_checked)

    manifest_q = sa.select(*(src.c[n] for n in (*required, "sys__id"))).select_from(src)
    with safe_closing(
        wh.dataset_select_paginated(manifest_q, page_size=eff_page)
    ) as it:
        while page_rows := list(itertools.islice(it, eff_page)):
            page_files: list[FileScanFile] = []
            for source, path, size, version, etag, _sys_id in page_rows:
                f = File(
                    source=source,
                    path=path,
                    size=size or 0,
                    version=version or "",
                    etag=etag or "",
                    is_latest=True,
                )
                f._set_stream(query.catalog, caching_enabled=caching)
                hive_vals = parse_hive_values(
                    f"{source}/{path}",
                    plan.hive,
                    physical_names=plan.physical_names,
                    check_collisions=plan.hive_enabled,
                )
                if hive_vals is None:
                    raise NativeScanDeclined(
                        (f"missing or conflicting Hive values for {path!r}",)
                    )
                page_files.append(
                    FileScanFile(
                        uri=f"{source}/{path}",
                        hive_values=hive_vals,
                        file=f,
                        is_remote=True,
                    )
                )

            page_files = _prune_hive_files(
                page_files, plan.hive, hive_terms, table=query.table
            )
            for pf in page_files:
                assert pf.file is not None
                if allow_local and (local_uri := _resolve_local_path(pf.file)):
                    pf = replace(pf, uri=local_uri, is_remote=False)
                yield pf


def _narrow_plan(plan: FileScanPlan, effective: set[str]) -> FileScanPlan:
    """Narrow ``plan`` to ``effective`` columns; reject if ``source`` is still live."""
    if plan.source_col_name:
        src_prefix = f"{plan.source_col_name}__"
        if any(
            k == plan.source_col_name or k.startswith(src_prefix) for k in effective
        ):
            raise NativeScanDeclined(
                (
                    "source=True requires Python reader; pass source=False or "
                    ".select(...) for native file scan",
                )
            )
    return replace(
        plan,
        columns=tuple(c for c in plan.columns if c.name in effective),
        hive=tuple(h for h in plan.hive if h.name in effective),
        source_col_name=None,
    )


def _verify_unpinned_files(files: Sequence[FileScanFile]) -> None:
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
    files: Iterator[FileScanFile], *, warehouse: Any
) -> Iterator[FileScanBatch]:
    """Yield ``FileScanBatch`` lazily from a streaming manifest, signing remote
    URLs per batch and enforcing count, byte, origin, and header boundaries."""
    max_files = max(1, DEFAULT_BATCH_MAX_FILES)
    max_bytes = DEFAULT_BATCH_MAX_DATA_BYTES
    cur_files: list[FileScanFile] = []
    cur_key: tuple[tuple[tuple[str, str], ...], str, bool] | None = None
    cur_bytes = 0
    remote_ok: bool | None = None
    url_cache: dict[str, Any] = {}

    for pf in files:
        fsize = max(0, pf.file.size) if pf.file is not None else 0
        if cur_files and (
            len(cur_files) >= max_files
            or (cur_bytes > 0 and cur_bytes + fsize > max_bytes)
        ):
            assert cur_key is not None
            yield FileScanBatch(tuple(cur_files), *cur_key)
            cur_files, cur_key, cur_bytes = [], None, 0

        if pf.is_remote:
            if remote_ok is None:
                remote_ok = bool(warehouse.supports_remote_native_scan())
            if not remote_ok:
                raise NativeScanDeclined(
                    ("warehouse remote HTTPS file reader is unavailable",)
                )
            assert pf.file is not None
            access, err = resolve_http_access(
                pf.file,
                allow_generic_http=warehouse.supports_generic_http_native_scan,
                cache=url_cache,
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
            key = ((), "", False)
            resolved = pf

        if cur_files and key != cur_key:
            assert cur_key is not None
            yield FileScanBatch(tuple(cur_files), *cur_key)
            cur_files, cur_bytes = [], 0

        cur_key = key
        cur_files.append(resolved)
        cur_bytes += fsize

    if cur_files and cur_key is not None:
        yield FileScanBatch(tuple(cur_files), *cur_key)


def _materialize_batches(
    warehouse: Any,
    plan: FileScanPlan,
    files: Iterator[FileScanFile],
    *,
    temp_tables: list[str],
) -> sa.Table:
    """Stream manifest pages and sign remote URLs lazily right before each
    ``insert_native_files`` batch."""
    out_cols: list[sa.Column[Any]] = [
        sa.Column(c.name, c.sql_type) for c in (*plan.columns, *plan.hive)
    ]
    table = warehouse.create_udf_table(out_cols)
    temp_tables.append(table.name)
    next_id = 1
    try:
        for batch in _iter_batches(files, warehouse=warehouse):
            try:
                next_id += warehouse.insert_native_files(
                    table, plan, batch, first_id=next_id
                )
            except Exception:
                _verify_unpinned_files(batch.files)
                raise
            _verify_unpinned_files(batch.files)
    except Exception:
        warehouse.drop_table(table)
        if table.name in temp_tables:
            temp_tables.remove(table.name)
        raise
    return table


def execute_native_file_scan(
    plan: FileScanPlan | None,
    decline_reasons: Sequence[str],
    step: "RowGenerator",
    result: "StepResult",
    later_steps: Sequence["Step"],
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    sys_observable: bool = False,
    has_pushed_filter: bool = False,
) -> "StepResult | None":
    """Materialize an eligible file-scan step via warehouse-native
    ``insert_native_files`` batches into a DataChain output table."""
    from datachain.query.dataset import step_result

    mode = resolve_native_scan_mode(query.ext_settings)
    if mode == "off":
        return None

    try:
        warehouse = query.catalog.warehouse
        if not warehouse.supports_native_scan:
            wh_name = type(warehouse).__name__
            raise NativeScanDeclined(
                (f"warehouse {wh_name} does not support native file scan",)
            )
        if plan is None:
            raise NativeScanDeclined(decline_reasons or ("not eligible",))
        if plan.format not in warehouse.supported_native_formats:
            wh_name = type(warehouse).__name__
            raise NativeScanDeclined(
                (f"warehouse {wh_name} does not support native {plan.format!r} scan",)
            )
        if query.delta_spec is not None or query.delta_sources():
            raise NativeScanDeclined(("delta reads are not supported natively yet",))
        if has_pushed_filter and (
            sys_observable or any(_names_sys(s.used_columns()) for s in later_steps)
        ):
            raise NativeScanDeclined(
                ("pushed filter with observable sys.id requires Python reader",)
            )

        live_outputs = set(step.udf.output.keys())
        req = build_request(later_steps, live_outputs, table=query.table)
        effective = (
            live_outputs
            if req is None or req.columns is None
            else (live_outputs & set(kept_signals(dict(step.udf.output), req.columns)))
        )
        narrowed = _narrow_plan(plan, effective)

        file_stream = _iter_manifest_files(
            result.query_generator.select(),
            plan,
            query=query,
            temp_tables=temp_tables,
            allow_local=warehouse.supports_local_native_scan,
            caching=step.cache,
            hive_terms=req.terms if req is not None else (),
        )
        table = _materialize_batches(
            warehouse, narrowed, file_stream, temp_tables=temp_tables
        )
    except NativeScanDeclined as exc:
        if mode == "require":
            raise
        logger.info("Native file scan declined: %s", "; ".join(exc.reasons))
        return None

    def q_scan(*columns: Any) -> Select:
        return (
            sa.select(*columns).select_from(table)
            if columns
            else sa.select(*table.c).select_from(table)
        )

    return step_result(q_scan, list(table.c), dependencies=result.dependencies)


def try_native_file_scan(
    gen: "ArrowGenerator",
    step: "RowGenerator",
    result: "StepResult",
    later_steps: Sequence["Step"],
    *,
    query: "DatasetQuery",
    temp_tables: list[str],
    sys_observable: bool = False,
) -> "StepResult | None":
    """Attempt to materialize an ``ArrowGenerator`` step via warehouse-native
    ``insert_native_files`` batches into a DataChain output table."""
    if gen.kwargs.get("format") != "parquet":
        return None
    return execute_native_file_scan(
        gen.native_plan,
        gen.native_decline_reasons,
        step,
        result,
        later_steps,
        query=query,
        temp_tables=temp_tables,
        sys_observable=sys_observable,
        has_pushed_filter=gen.filter is not None,
    )
