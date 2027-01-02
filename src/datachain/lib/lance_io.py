"""Lance tables and files: storage options, opening and readers."""

import errno
import io
import itertools
import os
import posixpath
import shutil
import struct
from collections.abc import Iterable, Iterator, Sequence
from contextlib import suppress
from datetime import UTC
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.compute as pc
from fsspec.implementations.local import LocalFileSystem

from datachain import json
from datachain.cache import Cache, get_temp_cache
from datachain.lib.arrow_format import (
    DATACHAIN_TABLE_VERSION_KEY,
    DEFAULT_BATCH_SIZE,
    align_arrow,
    check_format_version,
    decode_struct_schema,
    flatten_structs,
    format_version,
    is_written_by_datachain,
)
from datachain.lib.file import File
from datachain.lib.utils import unique_name
from datachain.progress import tqdm
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.client import Client


_LANCE_TABLE_DIRS = frozenset(
    ("data", "_versions", "_transactions", "_deletions", "_indices", "_refs")
)


def _is_lance_table_file(file: File, client: "Client") -> bool:
    fs_path = file.get_fs_path().replace("\\", "/").rstrip("/")
    parts, stop = fs_path.split("/"), (2 if "://" in fs_path else 0)
    for i in range(len(parts) - 2, stop, -1):
        if parts[i] in _LANCE_TABLE_DIRS:
            p = f"{'/'.join(parts[:i])}/"
            if (
                isinstance(client.fs, LocalFileSystem)
                and client.fs.isdir(f"{p}_versions")
                and (parts[i] == "data" or client.fs.isdir(f"{p}data"))
            ):
                return True
    return False


def has_lance_versions(target: File, client: "Client") -> bool:
    path = f"{target.get_fs_path().rstrip('/')}/_versions"
    client.fs.invalidate_cache(path)
    with suppress(Exception):
        return bool(client.fs.isdir(path))
    return False


def lance_table_version(
    path: str, storage_options: dict[str, str] | None
) -> int | None:
    """The table's latest version, or None if there is no table."""
    try:
        return require_lance().dataset(path, storage_options=storage_options).version
    except ValueError as exc:
        if "was not found" in str(exc):
            return None
        raise


def holds_non_lance(client: "Client", path: str) -> bool:
    """A file, or a directory with entries other than a Lance table's own."""
    return client.fs.isfile(path) or any(
        posixpath.basename(p.rstrip("/")) not in _LANCE_TABLE_DIRS
        for p in client.fs.ls(path, detail=False)
    )


def require_lance():
    try:
        import lance
        import lance.commit  # noqa: F401
        import lance.file  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"Missing dependency for Lance files: {exc}\n"
            "To install run:\n\n  pip install 'datachain[lance]'\n"
        ) from exc
    return lance


def lance_file_reader():
    return require_lance().file.LanceFileReader


_LANCE_SECRETS = (
    "access_key_id",
    "secret_access_key",
    "session_token",
    "service_account",
    "service_account_key",
    "account_key",
    "sas_key",
    "sas_token",
    "client_secret",
    "bearer_token",
    "service_account_path",
    "application_credentials",
    "web_identity_token_file",
    "profile",
)
_LANCE_PREFIX = {"s3": "aws_", "gs": "google_", "az": "azure_storage_"}
_LANCE_ALIASES = {
    "s3": {
        "username": "aws_access_key_id",
        "password": "aws_secret_access_key",
        "key": "aws_access_key_id",
        "secret": "aws_secret_access_key",
        "token": "aws_session_token",
        "endpoint_url": "aws_endpoint",
        "region": "aws_region",
        "region_name": "aws_region",
    },
    "gs": {"endpoint_url": "google_base_url"},
    "az": {
        "account_name": "azure_storage_account_name",
        "account_key": "azure_storage_account_key",
        "sas_token": "azure_storage_sas_key",
        "account_url": "azure_storage_endpoint",
        "endpoint_url": "azure_storage_endpoint",
        "client_id": "azure_storage_client_id",
        "client_secret": "azure_storage_client_secret",
        "tenant_id": "azure_storage_tenant_id",
    },
}
# gcsfs token values that name a login method rather than a key file
_GCSFS_TOKEN_MODES = frozenset(("anon", "google_default", "cloud", "cache", "browser"))
_AZURE_CONFLICTING_FIELDS = frozenset(
    {
        "account_name",
        "account_key",
        "account_url",
        "endpoint_url",
        "sas_token",
        "client_id",
        "client_secret",
        "tenant_id",
        "credential",
    }
)
_LANCE_S3_CRED_ALIASES = {
    "access_key_id": "aws_access_key_id",
    "aws_access_key_id": "aws_access_key_id",
    "secret_access_key": "aws_secret_access_key",
    "aws_secret_access_key": "aws_secret_access_key",
    "session_token": "aws_session_token",
    "token": "aws_session_token",
    "aws_token": "aws_session_token",
    "aws_session_token": "aws_session_token",
}


def _parse_azure_connection_string(conn: str) -> dict[str, str]:
    parts: dict[str, str] = {}
    for segment in conn.strip().rstrip(";").split(";"):
        if "=" not in segment:
            continue
        key, val = segment.split("=", 1)
        if key := key.strip().lower():
            parts[key] = val.strip()
    return parts


def _apply_azure_connection_string(
    src: dict[str, Any], parts: dict[str, str], explicit_config: dict[str, Any] | None
) -> None:
    from datachain.client.fsspec import _parse_bool_option

    for field in list(src):
        if field in _AZURE_CONFLICTING_FIELDS or field.startswith("azure_storage_"):
            src.pop(field, None)

    blob_ep = parts.get("blobendpoint")
    ep_query = ""
    if blob_ep:
        ep_base, _, ep_query = blob_ep.partition("?")
        src["account_url"] = ep_base

    use_dev = (
        _parse_bool_option(
            parts.get("usedevelopmentstorage"), name="UseDevelopmentStorage"
        )
        is True
    )
    if use_dev:
        src["azure_storage_use_emulator"] = "true"
    if account := parts.get("accountname"):
        src["account_name"] = account
    if key := parts.get("accountkey"):
        src["account_key"] = key
    if sas := parts.get("sharedaccesssignature") or ep_query:
        src["sas_token"] = sas
    if not blob_ep and (suffix := parts.get("endpointsuffix")) and account:
        protocol = parts.get("defaultendpointsprotocol") or "https"
        src["account_url"] = f"{protocol}://{account}.blob.{suffix}"

    has_auth = bool(
        parts.get("accountkey")
        or parts.get("sharedaccesssignature")
        or ep_query
        or use_dev
    )
    if has_auth and "anon" not in (explicit_config or {}):
        src.pop("anon", None)


def _resolve_lance_source_config(
    scheme: str, config: dict[str, Any] | None
) -> tuple[dict[str, Any], dict[str, str]]:
    src, opts = dict(config or {}), {}
    if scheme == "s3":
        from datachain.client.s3 import ClientS3

        src = ClientS3._apply_config(src)
        src |= (src.get("config_kwargs") or {}) | (src.get("client_kwargs") or {})
    elif scheme == "gs":
        from datachain.client.gcs import GCSClient

        src = GCSClient._apply_config(src)
        if isinstance(tok := src.get("token"), dict):
            opts["google_service_account_key"] = json.dumps(tok)
        elif isinstance(tok, str) and tok not in _GCSFS_TOKEN_MODES:
            opts["google_service_account"] = tok
    elif scheme == "az":
        from datachain.client.azure import AzureClient

        src = AzureClient._apply_config(src)
        if conn := src.get("connection_string") or os.environ.get(
            "AZURE_STORAGE_CONNECTION_STRING"
        ):
            parts = _parse_azure_connection_string(conn)
            _apply_azure_connection_string(src, parts, config)
            if parts.get("defaultendpointsprotocol") == "http" and not src.get(
                "account_url"
            ):
                opts["allow_http"] = "true"
    return src, opts


def _merge_lance_overrides(
    scheme: str,
    prefix: str,
    opts: dict[str, str],
    storage_options: dict[str, Any],
) -> dict[str, str]:
    if any(
        k.lower().endswith(_LANCE_SECRETS) and v not in (None, "")
        for k, v in storage_options.items()
    ):
        # requests signed with credentials of their own, even on a public bucket
        opts.pop(f"{prefix.removesuffix('storage_')}skip_signature", None)
    if scheme == "s3":
        supplied_canon = {
            canon
            for k, v in storage_options.items()
            if v not in (None, "")
            and (canon := _LANCE_S3_CRED_ALIASES.get(k.lower())) is not None
        }
        if {"aws_access_key_id", "aws_secret_access_key"} <= supplied_canon:
            opts = {
                k: v for k, v in opts.items() if k.lower() not in _LANCE_S3_CRED_ALIASES
            }
        elif supplied_canon:
            opts = {
                k: v
                for k, v in opts.items()
                if _LANCE_S3_CRED_ALIASES.get(k.lower()) not in supplied_canon
            }
    given = {k.lower() for k, v in storage_options.items() if v is not None}
    opts = {k: v for k, v in opts.items() if k.lower() not in given}
    opts |= {k: str(v) for k, v in storage_options.items() if v is not None}
    return opts


def lance_storage_options(
    uri: str,
    config: dict[str, Any] | None,
    storage_options: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    from datachain.client.fsspec import _parse_bool_option

    scheme = urlsplit(uri).scheme.lower()
    scheme = "gs" if scheme == "gcs" else scheme
    if scheme in ("http", "https", "hf"):
        raise ValueError(
            f"Lance tables are not supported for '{scheme}://' URIs; "
            "use table=False to write a single .lance file"
        )
    if scheme not in _LANCE_ALIASES:
        return (
            {k: str(v) for k, v in storage_options.items() if v is not None}
            if storage_options
            else None
        )
    src, opts = _resolve_lance_source_config(scheme, config)
    prefix, aliases = _LANCE_PREFIX[scheme], _LANCE_ALIASES[scheme]
    opts |= {
        k: str(v) for k, v in src.items() if k.startswith(prefix) and v is not None
    }
    opts |= {d: str(src[k]) for k, d in aliases.items() if src.get(k) is not None}
    if sas := opts.get("azure_storage_sas_key"):
        opts["azure_storage_sas_key"] = sas.lstrip("?")
    if (
        _parse_bool_option(src.get("anon"), name="anon") is True
        or src.get("token") == "anon"
    ):
        opts[f"{prefix.removesuffix('storage_')}skip_signature"] = "true"
    if storage_options:
        opts = _merge_lance_overrides(scheme, prefix, opts, storage_options)
    lower = {k.lower(): v for k, v in opts.items()}
    ep = (
        lower.get("aws_endpoint")
        or lower.get("google_base_url")
        or lower.get("azure_storage_endpoint")
        or ""
    )
    if ep.startswith("http://") and "allow_http" not in lower:
        opts["allow_http"] = "true"
    if (
        scheme == "az"
        and (src.get("credential") or os.environ.get("AZ_OIDC_CREDENTIAL"))
        and not {"azure_storage_account_key", "azure_storage_sas_key"} & lower.keys()
    ):
        raise ValueError("Azure OIDC credentials are not supported for Lance tables")
    return opts or None


def lance_commit_time(ds: Any) -> str:
    """The checked-out version's commit time in UTC (Lance gives local time)."""
    return ds.get_version()["timestamp"].astimezone(UTC).isoformat()


def open_lance_dataset(file: File, table: dict[str, Any]) -> Any:
    if (catalog := file._catalog) is None:
        raise ValueError("Cannot open Lance table without a catalog")
    lance, src = require_lance(), table.get("source") or file.source
    cfg = catalog.client_config_for(src)
    so = table.get("storage_options") or catalog.lance_storage_options.get(
        (src, table["path"])
    )
    opts = lance_storage_options(src, cfg, so)
    fs_path = File(source=src, path=table["path"]).get_fs_path()
    ver = table.get("version")
    try:
        ds = lance.dataset(fs_path, version=ver, storage_options=opts)
    except ValueError as exc:
        if isinstance(ver, str) and f"tag {ver} does not exist" in str(exc):
            raise ValueError(
                f"Lance tag {ver!r} not found; pass an int for a version number"
            ) from exc
        if table.get("timestamp") is not None and "was not found" in str(exc):
            raise FileNotFoundError(errno.ENOENT, str(exc), fs_path) from exc
        raise
    ts = lance_commit_time(ds)
    if (expected_ts := table.get("timestamp")) is not None and ts != expected_ts:
        raise FileNotFoundError(
            f"Lance table '{fs_path}' version {ds.version} changed on the source"
        )
    check_format_version(fs_path, format_version(ds.schema))
    if ds.base_paths():
        raise ValueError(f"Lance shallow-cloned table '{fs_path}' is not supported")
    for col in ds.schema.names:
        if not col or "`" in col:
            raise ValueError(f"Lance table column {col!r} is not supported")
    return ds


_LANCE_TAIL_BYTES = 64 * 1024
_SUPPORTS_SPARSE_METADATA_COPY = os.name != "nt"


def _lance_metadata_copy(file: File, client: "Client", tmp: list[Cache]) -> str | None:
    """A sparse copy holding only what a Lance v2 reader needs for the schema: the
    schema buffer and everything from the column metadata to the end."""
    if not _SUPPORTS_SPARSE_METADATA_COPY:
        return None
    try:
        with client.open_object(
            file, use_cache=False, cb=file._download_cb, block_size=0
        ) as f:
            size = f.seek(0, io.SEEK_END)
            lo, tail = size, b""

            def extend(start: int) -> None:
                nonlocal lo, tail
                if start < lo:
                    f.seek(start)
                    head = f.read(lo - start)  # a sized read stays a range read on HF
                    if len(head) != lo - start:
                        raise ValueError("short read")
                    lo, tail = start, head + tail

            extend(max(0, size - _LANCE_TAIL_BYTES))
            if size < 40 or tail[-4:] != b"LANC":
                return None
            # Footer: column metadata start, _, global buffer table, buffer count.
            meta, _, table, n = struct.unpack_from("<QQQI", tail, len(tail) - 40)
            if not (n and meta < size and table <= size - 16):
                return None
            extend(table)  # wide files hold more metadata than the tail
            pos, length = struct.unpack_from("<QQ", tail, table - lo)
            if pos + length > size:
                return None
            extend(min(meta, pos))
    except (ValueError, struct.error):  # no range reads or not a Lance v2 file
        return None
    tmp.append(get_temp_cache(client.cache.tmp_dir, prefix="lance-"))
    path = os.path.join(tmp[-1].cache_dir, "metadata.lance")
    with open(path, "wb") as out:
        out.truncate(size)
        out.seek(lo)
        out.write(tail)
    return path


def _latest_etag_matches(client: "Client", file: File) -> bool:
    try:
        client.check_unchanged(file.model_copy(update={"version": ""}))
        return True
    except FileNotFoundError:
        if (
            file.version
            and file.version != "null"
            and client.PINNED_VERSION_IS_IMMUTABLE
        ):
            return False
        raise


def _lance_source(  # noqa: PLR0911
    file: File,
    tmp: list[Cache],
    metadata_only: bool,
    storage_options: dict[str, Any] | None = None,
    *,
    use_cache: bool = True,
) -> tuple[str, dict[str, str] | None]:
    assert file._catalog is not None
    client = file._catalog.get_client(file.source)
    if file.location:
        tmp.append(get_temp_cache(client.cache.tmp_dir, prefix="lance-"))
        dst = os.path.join(tmp[-1].cache_dir, "data.lance")
        with file.open("rb") as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out, length=1024 * 1024)
        return dst, None
    if _is_lance_table_file(file, client):
        raise ValueError(
            f"'{file.path}' is inside a Lance table directory; "
            "pass the table path to read_lance (one path per table)"
        )
    if use_cache and (path := file.get_local_path()):
        return path, None
    if isinstance(client.fs, LocalFileSystem):
        client.check_unchanged(file)
        return file.get_fs_path(), None
    if not file._caching_enabled:
        scheme = urlsplit(file.source).scheme.lower()
        scheme = "gs" if scheme == "gcs" else scheme
        # Lance reads ranges of the latest object, so only a file whose pinned
        # etag is still the latest one; an overwrite after this check isn't seen.
        if (
            scheme in _LANCE_ALIASES
            and file.etag
            and _latest_etag_matches(client, file)
        ):
            cfg = file._catalog.client_config_for(file.source)
            # Credentials Lance can't take (Azure OIDC) fall back to a download.
            with suppress(ValueError):
                return file.get_fs_path(), (
                    lance_storage_options(file.source, cfg, storage_options) or {}
                )
    if metadata_only and (path := _lance_metadata_copy(file, client, tmp)):
        return path, None
    if not file._caching_enabled:
        tmp.append(get_temp_cache(client.cache.tmp_dir, prefix="lance-"))
        orig_cache = client.cache
        try:
            client.cache = tmp[-1]
            client.download(file, callback=file._download_cb)
        finally:
            client.cache = orig_cache
        return tmp[-1].get_path(file), None  # type: ignore[return-value]
    file.ensure_cached()
    return file.get_local_path(), None  # type: ignore[return-value]


_LANCE_JSON_META = {b"datachain:json": b"true"}


def nest_lance(
    fields: Iterable[pa.Field], arrays: Sequence[pa.Array] = ()
) -> tuple[list[pa.Field], list[pa.Array]]:
    groups: dict[str, list[tuple[list[str], pa.Field, pa.Array | None]]] = {}
    for f, a in itertools.zip_longest(fields, arrays):
        if isinstance(a, pa.ChunkedArray):
            a = a.combine_chunks()
        head, *tail = f.name.split(".")
        groups.setdefault(head, []).append((tail, f, a))
    out_fields: list[pa.Field] = []
    out_arrays: list[pa.Array] = []
    for name, items in groups.items():
        if not items[0][0]:
            _, f, a = items[0]
            out_fields.append(
                pa.field(name, pa.string(), metadata=_LANCE_JSON_META)
                if isinstance(f.type, pa.JsonType)
                else f.with_name(name)
            )
            if a is not None:
                out_arrays.append(getattr(a, "storage", a))
        else:
            c_fields, c_arrays = nest_lance(
                [f.with_name(".".join(t)) for t, f, _ in items],
                [a for _, _, a in items if a is not None],
            )
            out_fields.append(pa.field(name, pa.struct(c_fields)))
            if c_arrays:
                out_arrays.append(pa.StructArray.from_arrays(c_arrays, fields=c_fields))
    return out_fields, out_arrays


def _is_lance_blob(f: pa.Field) -> bool:
    return (f.metadata or {}).get(b"lance-encoding:blob") == b"true" or getattr(
        f.type, "extension_name", ""
    ).startswith("lance.blob")


def _holds_lance_blob(fields: Iterable[pa.Field]) -> bool:
    return any(
        _is_lance_blob(f)
        or _holds_lance_blob(f.type.field(i) for i in range(f.type.num_fields))
        for f in fields
    )


def _align_lance(
    raw: pa.RecordBatch | pa.Table | None,
    schema: pa.Schema,
    columns: Sequence[str],
    dc: bool,
    rows: int = 0,
) -> Any:
    is_batch = isinstance(raw, pa.RecordBatch)
    if raw is not None and dc and any(pa.types.is_struct(f.type) for f in raw.schema):
        raw = flatten_structs(pa.Table.from_batches([raw]) if is_batch else raw)
    return align_arrow(raw, schema, columns, as_batch=is_batch, rows=rows)


class LanceTableDataset:
    """Adapter reading a Lance table (or one fragment of it) via `lance.dataset`."""

    def __init__(
        self,
        ds: Any,
        schema: pa.Schema | None = None,
        *,
        datachain_read: bool = False,
        fragment: int | None = None,
    ):
        self._ds = ds
        self._frag = ds.get_fragment(int(fragment)) if fragment is not None else None
        self.raw_schema = ds.schema
        self._physical_schema = decode_struct_schema(
            ds.schema, datachain_read, validate_metadata=True
        )
        self._dc = datachain_read or is_written_by_datachain(self._physical_schema)
        self.schema = schema if schema is not None else self._physical_schema

    def at_written_version(self) -> bool:
        """Whether the table is at the version DataChain committed."""
        meta = self._ds.schema.metadata or {}
        return meta.get(DATACHAIN_TABLE_VERSION_KEY) == str(self._ds.version).encode()

    def scan_batches(
        self,
        filter_expr: pc.Expression | None = None,
        **kw: Any,
    ) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
        if self._frag is None:
            return
        columns = list(self.schema.names if (c := kw.get("columns")) is None else c)
        step = kw.get("batch_size") or DEFAULT_BATCH_SIZE
        present = set(self._physical_schema.names)
        raw_cols = [c for c in columns if c in present]
        scan = partial(
            self._frag.scanner,
            columns=raw_cols,
            batch_size=step,
            with_row_id=True,
            limit=kw.get("limit"),
            blob_handling="all_binary",
        )
        batches: Iterable[pa.RecordBatch] | None = None
        if filter_expr is not None:
            with suppress(pa.ArrowException, ValueError):
                it = iter(scan(filter=filter_expr).to_batches())
                first = next(it, None)
                batches = () if first is None else itertools.chain((first,), it)
        if batches is None:
            batches = scan().to_batches()
        with (
            tqdm(desc="Parsed by pyarrow", unit="rows", leave=False) as pbar,
            safe_closing(batches),
        ):
            for b in batches:
                pbar.update(b.num_rows)
                yield (
                    b.column("_rowid").cast(pa.int64()),
                    _align_lance(b, self.schema, columns, self._dc),
                )

    def take(self, indices: Sequence[int]) -> pa.Table:
        try:
            raw = None if min(indices) < 0 else self._take_rows(list(indices))
        except OSError as exc:
            raise IndexError(str(exc)) from exc
        if raw is None or raw.num_rows != len(indices):
            raise IndexError("Row index out of range")
        return _align_lance(raw, self.schema, self.schema.names, self._dc)

    def _take_rows(self, ids: list[int]) -> pa.Table:
        if not _holds_lance_blob(self.raw_schema):
            return self._ds._take_rows(ids)
        # _take_rows reads a blob's position, not its bytes
        found = self._ds.scanner(
            filter=f"_rowid IN ({','.join(map(str, set(ids)))})",
            with_row_id=True,
            blob_handling="all_binary",
        ).to_table()
        pos = {r: i for i, r in enumerate(found.column("_rowid").to_pylist())}
        rows = [pos[i] for i in ids if i in pos]
        return found.take(rows).drop_columns(["_rowid"])


class LanceDataset:
    """Adapter reading a single Lance v2 data file via `LanceFileReader`."""

    def __init__(
        self,
        file: File,
        schema: pa.Schema | None = None,
        *,
        datachain_read: bool = False,
        use_cache: bool = True,
        metadata_only: bool = False,
        storage_options: dict[str, Any] | None = None,
    ):
        self._tmp: list[Cache] = []
        self._base_reader: Any = None
        self._readers: dict[tuple[str, ...], Any] = {}
        try:
            reader_cls = lance_file_reader()
            self._path, self._storage_options = _lance_source(
                file, self._tmp, metadata_only, storage_options, use_cache=use_cache
            )
            if (
                file.size == 0
                if self._storage_options is not None
                else not os.path.getsize(self._path)
            ):
                raise ValueError(f"Lance file '{file.path}' is 0 bytes")
            try:
                self._base_reader = reader_cls(
                    self._path, storage_options=self._storage_options
                )
            except OSError as exc:
                raise ValueError(
                    f"'{file.path}' is not a Lance v2 file: {exc}"
                ) from exc
            meta = self._base_reader.metadata()
            check_format_version(file.path, format_version(meta.schema))
            self.num_rows: int = meta.num_rows
            self.raw_schema = meta.schema
            self._physical_schema = decode_struct_schema(
                meta.schema, datachain_read, validate_metadata=True
            )
            self._dc = datachain_read or is_written_by_datachain(self._physical_schema)
            self.schema = schema if schema is not None else self._physical_schema
        except BaseException:
            self.close()
            raise

    def _read_batches(
        self, columns: Sequence[str], step: int, limit: int | None = None
    ) -> Iterator[pa.RecordBatch]:
        nrows = self.num_rows if limit is None else min(limit, self.num_rows)
        if not nrows:
            return
        cols = [c for c in columns if c in self._physical_schema.names]
        if not cols:
            for start in range(0, nrows, step):
                n = min(step, nrows - start)
                empty = pa.RecordBatch.from_arrays([pa.nulls(n)], names=["_"])
                yield _align_lance(empty.select([]), self.schema, columns, self._dc)
            return
        reader = self._reader(cols)
        batches = (
            reader.read_all(batch_size=step)
            if limit is None
            else reader.read_range(0, nrows, batch_size=step)
        )
        for b in batches.to_batches():
            yield _align_lance(b, self.schema, columns, self._dc)

    def _reader(self, cols: list[str]) -> Any:
        """A reader of the physical columns `cols`."""
        if "" in cols or cols == self._physical_schema.names:
            return self._base_reader
        # one reader a column set: each one opens the file and parses its footer
        if (reader := self._readers.get(key := tuple(cols))) is None:
            escaped = [
                ".".join(
                    f"`{p.replace('`', '``')}`"
                    for p in (c.split(".") if self._dc else (c,))
                )
                for c in cols
            ]
            reader = self._readers[key] = lance_file_reader()(
                self._path, storage_options=self._storage_options, columns=escaped
            )
        return reader

    def _take_columns(self, columns: list[str], rows: list[int]) -> pa.Table:
        cols = [c for c in columns if c in self._physical_schema.names]
        raw = (
            self._reader(cols).take_rows(rows, batch_size=len(rows)).to_table()
            if cols
            else None
        )
        return _align_lance(raw, self.schema, columns, self._dc, len(rows))

    def to_batches(self, **kw: Any) -> Iterator[pa.RecordBatch]:
        columns = list(self.schema.names if (c := kw.get("columns")) is None else c)
        step = kw.get("batch_size") or DEFAULT_BATCH_SIZE
        return self._read_batches(columns, step, kw.get("limit"))

    def filtered_batches(
        self,
        filter_expr: pc.Expression,
        filter_columns: Sequence[str],
        columns: Sequence[str],
        batch_size: int,
    ) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
        """Read the filter columns first, then the rest of the rows they keep."""
        keys = [c for c in filter_columns if c in self.schema.names]
        rest = [c for c in columns if c not in keys]
        index = unique_name("index", [*columns, *keys])
        start = 0
        with tqdm(desc="Parsed by pyarrow", unit="rows", leave=False) as pbar:
            for b in self._read_batches(keys, batch_size):
                n = b.num_rows
                hits = b.append_column(index, pa.arange(start, start + n)).filter(
                    filter_expr
                )
                start += n
                pbar.update(n)
                if not hits.num_rows:
                    continue
                data = self._take_columns(rest, hits.column(index).to_pylist())
                table = pa.Table.from_arrays(
                    [
                        *(hits[c] if c in keys else data[c] for c in columns),
                        hits[index],
                    ],
                    names=[*columns, index],
                )
                for batch in table.to_batches(batch_size):
                    yield batch.column(index), batch.select(columns)

    def take(self, indices: Sequence[int]) -> pa.Table:
        if any(i < 0 or i >= self.num_rows for i in indices):
            raise IndexError(f"Row index out of range ({self.num_rows} rows)")
        rows = sorted(set(indices))
        raw = (
            self._base_reader.take_rows(rows, batch_size=len(rows)).to_table()
            if rows
            else None
        )
        table = _align_lance(raw, self.schema, self.schema.names, self._dc, len(rows))
        pos = {r: i for i, r in enumerate(rows)}
        return table.take([pos[i] for i in indices])

    def close(self) -> None:
        self._base_reader = None
        self._readers.clear()
        for tmp_cache in self._tmp:
            tmp_cache.destroy()
        self._tmp.clear()
