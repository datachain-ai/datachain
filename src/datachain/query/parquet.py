"""Dialect-neutral native file-scan batch ingestion orchestrator.

Shared by DuckDB (CLI) and ClickHouse (Studio). Materializes eligible
``ArrowGenerator`` steps directly into a DataChain output table via bounded
``warehouse.insert_native_files(...)`` batches.
"""

import logging
import os
from collections.abc import Mapping, Sequence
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
_HIVE_NULL_MARKERS = frozenset({"__HIVE_DEFAULT_PARTITION__"})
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
    try:
        return True, py_t(val)
    except ValueError:
        return False, None


def parse_hive_values(
    full_path: str,
    hive_cols: Sequence[FileScanColumn],
    *,
    physical_names: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """Extract Hive partition values keyed by output name from ``full_path``."""
    if not hive_cols:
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


def _resolve_local_path(file: File) -> tuple[str | None, str | None]:
    """Return ``(local_path, None)`` for local/cached files, ``(None, None)``
    if the file must be read remotely over HTTPS, or ``(None, error)`` on a
    hard decline (e.g. glob metacharacters in local path)."""
    client = file._catalog.get_client(file.source) if file._catalog else None
    if client is None:
        return None, "missing storage client"
    if isinstance(client.fs, LocalFileSystem):
        client.check_unchanged(file)
        local = file.get_fs_path()
        if any(ch in local for ch in _DUCKDB_GLOB_CHARS):
            return None, f"local path contains glob metacharacters: {local!r}"
        return local, None
    cached = file.get_local_path()
    if cached and os.path.exists(cached):
        if any(ch in cached for ch in _DUCKDB_GLOB_CHARS):
            return None, f"cached path contains glob metacharacters: {cached!r}"
        return cached, None
    return None, None


def _extract_manifest_files(
    input_sel: Select,
    plan: FileScanPlan,
    *,
    query: "DatasetQuery",
    allow_local: bool,
) -> list[FileScanFile]:
    """Read file rows from ``input_sel`` (preserving order) and resolve local paths
    or defer remote files for on-the-fly HTTPS signing per batch."""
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
    select_names = [*required, *(c for c in opt_cols if c in cols)]
    sub = input_sel.subquery("__dc_pq_in")
    manifest_q = sa.select(*(sub.c[n] for n in select_names)).select_from(sub)
    with safe_closing(query.catalog.warehouse.dataset_rows_select(manifest_q)) as it:
        rows = list(it)
    if not rows:
        return []
    if not plan.schemas_checked and len(rows) > 1:
        raise NativeScanDeclined(
            ("multi-file explicit output requires verified uniform schemas",)
        )

    seen_keys: set[str] = set()
    out: list[FileScanFile] = []
    for raw_row in rows:
        row = dict(zip(select_names, raw_row, strict=True))
        if (is_latest := row.get("file__is_latest")) is not None and not is_latest:
            raise NativeScanDeclined(("non-latest file in input manifest",))
        if row.get("file__is_deleted"):
            raise NativeScanDeclined(("deleted file in input manifest",))
        if row.get("file__location") not in (None, "", "null"):
            raise NativeScanDeclined(
                ("archive/vfile location is not supported natively",)
            )

        source, path = row["file__source"], row["file__path"]
        f = File(
            source=source,
            path=path,
            size=row["file__size"] or 0,
            version=row["file__version"] or "",
            etag=row["file__etag"] or "",
            is_latest=True,
        )
        f._set_stream(
            query.catalog, caching_enabled=bool(query.ext_settings.get("cache", False))
        )
        hive_vals = parse_hive_values(
            f"{source}/{path}", plan.hive, physical_names=plan.physical_names
        )
        if hive_vals is None:
            raise NativeScanDeclined(
                (f"missing or conflicting Hive values for {path!r}",)
            )
        local_uri: str | None = None
        if allow_local:
            local_uri, err = _resolve_local_path(f)
            if err is not None:
                raise NativeScanDeclined((err,))

        key = local_uri if local_uri is not None else f"{source}/{path}"
        if key in seen_keys:
            raise NativeScanDeclined(("duplicate file URI in input manifest",))
        seen_keys.add(key)
        out.append(
            FileScanFile(
                uri=key,
                hive_values=hive_vals,
                file=f,
                is_remote=local_uri is None,
            )
        )
    return out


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
    for pf in files:
        if not pf.is_remote or pf.file is None:
            continue
        client = (
            pf.file._catalog.get_client(pf.file.source) if pf.file._catalog else None
        )
        if client is not None and not client._is_pinned(pf.file):
            client.check_unchanged(pf.file)


def _iter_batches(
    files: Sequence[FileScanFile],
    *,
    max_files: int,
    max_bytes: int,
    allow_generic_http: bool,
):
    """Yield ``FileScanBatch`` lazily, signing remote URLs per batch and
    enforcing count, byte, origin, and header boundaries."""
    cur_files: list[FileScanFile] = []
    cur_key: tuple[bool, str, tuple[tuple[str, str], ...]] | None = None
    cur_bytes = 0
    url_cache: dict[str, Any] = {}

    for pf in files:
        fsize = max(0, pf.file.size) if pf.file is not None else 0
        if cur_files and (
            len(cur_files) >= max_files
            or (cur_bytes > 0 and cur_bytes + fsize > max_bytes)
        ):
            assert cur_key is not None
            yield FileScanBatch(tuple(cur_files), cur_key[2], cur_key[1], cur_key[0])
            cur_files, cur_key, cur_bytes = [], None, 0

        if pf.is_remote:
            assert pf.file is not None
            access, err = resolve_http_access(
                pf.file, allow_generic_http=allow_generic_http, cache=url_cache
            )
            if err is not None or access is None:
                raise NativeScanDeclined((err or "failed to resolve HTTPS access",))
            key = (True, access.origin, access.headers)
            resolved = replace(pf, uri=access.url)
        else:
            key = (False, "", ())
            resolved = pf

        if cur_files and key != cur_key:
            assert cur_key is not None
            yield FileScanBatch(tuple(cur_files), cur_key[2], cur_key[1], cur_key[0])
            cur_files, cur_bytes = [], 0

        cur_key = key
        cur_files.append(resolved)
        cur_bytes += fsize

    if cur_files and cur_key is not None:
        yield FileScanBatch(tuple(cur_files), cur_key[2], cur_key[1], cur_key[0])


def _materialize_batches(
    warehouse: Any,
    plan: FileScanPlan,
    files: Sequence[FileScanFile],
    *,
    temp_tables: list[str],
    batch_max_files: int = DEFAULT_BATCH_MAX_FILES,
    batch_max_bytes: int = DEFAULT_BATCH_MAX_DATA_BYTES,
) -> sa.Table:
    """Sign remote URLs lazily right before each ``insert_native_files`` batch,
    bounded by both ``batch_max_files`` and ``batch_max_bytes`` (50 GiB)."""
    out_cols: list[sa.Column[Any]] = [
        sa.Column(c.name, c.sql_type) for c in (*plan.columns, *plan.hive)
    ]
    table = warehouse.create_udf_table(out_cols)
    temp_tables.append(table.name)
    next_id = 1
    try:
        for batch in _iter_batches(
            files,
            max_files=max(1, batch_max_files),
            max_bytes=batch_max_bytes,
            allow_generic_http=warehouse.supports_generic_http_native_scan,
        ):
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
    batch_max_files: int | None = None,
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

        input_sel = result.query_generator.select()
        files = _extract_manifest_files(
            input_sel,
            plan,
            query=query,
            allow_local=warehouse.supports_local_native_scan,
        )

        if req is not None and req.terms and plan.hive:
            files = _prune_hive_files(files, plan.hive, req.terms, table=query.table)

        if (
            any(f.is_remote for f in files)
            and not warehouse.supports_remote_native_scan()
        ):
            raise NativeScanDeclined(
                ("warehouse remote HTTPS file reader is unavailable",)
            )

        max_files = (
            DEFAULT_BATCH_MAX_FILES if batch_max_files is None else batch_max_files
        )
        table = _materialize_batches(
            warehouse,
            narrowed,
            files,
            temp_tables=temp_tables,
            batch_max_files=max_files,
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
