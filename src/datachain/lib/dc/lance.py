import inspect
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from datachain import json
from datachain.lib.data_model import DataType
from datachain.lib.dc.storage_pattern import storage_sources
from datachain.lib.dc.utils import DatasetPrepareError
from datachain.lib.file import File
from datachain.lib.storage_config import client_configs, session_for
from datachain.query import Session

if TYPE_CHECKING:
    from .datachain import DataChain

_TABLE_KWARGS = frozenset(("in_memory", "anon", "versions", "client_config"))


def _open_lance_table(
    uri: str,
    target: File,
    version: int | str | None,
    session: Session,
    opts: dict[str, Any] | None,
) -> tuple[File, Any, Any] | None:
    from datachain.lib.arrow_format import decode_struct_schema
    from datachain.lib.lance_io import has_lance_versions, open_lance_dataset

    scheme = urlsplit(target.source).scheme.lower()
    has_ver = False
    try:
        client = session.catalog.get_client(target.source)
        if scheme in ("http", "https", "hf"):
            # an HTTP server can't list a table; the Hub shows its versions
            has_ver = scheme == "hf" and has_lance_versions(target, client)
            if version is None and not has_ver:
                return None
            raise ValueError(f"Lance tables are not supported for '{scheme}://' URIs")
        # options may hold the only working credentials; a local path is probed
        remote = scheme not in ("", "file")
        has_ver = bool(
            target.path and ((opts and remote) or has_lance_versions(target, client))
        )
        if not has_ver:
            if version is None:
                return None
            raise ValueError(f"'{uri}' is not a Lance table")
        tbl: dict[str, Any] = {
            "source": target.source,
            "path": target.path,
            "version": version,
        }
        if opts:
            tbl["storage_options"] = opts
        ds = open_lance_dataset(target, tbl)
        return target, ds, decode_struct_schema(ds.schema, validate_metadata=True)
    except (OSError, ValueError, OverflowError) as exc:
        if version is None and not has_ver:
            return None
        raise DatasetPrepareError(uri, exc) from exc


def _bucket_config(
    configs: dict[str, Any],
    route: str,
    src: str,
    session: Any,
    anon: Any,
    client_config: Any,
    versions: Any,
) -> Any:
    """The source's client config, probing each bucket once."""
    if (cfg := configs.get(src)) is None:
        base = (
            session.catalog.client_config_for(src)
            if client_config is None
            else client_config
        )
        configs[src] = cfg = client_configs([route], session, anon, base, versions)[1]
    return cfg


def read_lance(
    path: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    output: dict[str, DataType] | None = None,
    column: str = "",
    model_name: str = "",
    source: bool = True,
    session: Session | None = None,
    settings: dict | None = None,
    columns: Sequence[str] | None = None,
    version: int | str | None = None,
    storage_options: dict[str, Any] | None = None,
    **kwargs: Any,
) -> "DataChain":
    """Generate chain from Lance tables or standalone Lance v2 data files.

    Reads only the columns and rows the chain needs.

    Parameters:
        path: Local path or storage URI (`s3://`, `gs://`, `az://`, or
            `http(s)://`/`hf://` for standalone files), or list of paths. A glob
            reads every file it matches as a standalone `.lance` file (use
            `*.lance`); pass one path per Lance table.
        output: Dictionary mapping result column names to Python types.
        column: Created column name.
        model_name: Generated model name.
        source: Whether to include info about the source row (`ArrowRow`). For
            Lance tables, `source.index` is Lance's row id and `source.file` is
            the fragment data file under `data/`.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        columns: Input columns (or DataChain signal paths) to read, in order.
        version: Optional Lance table version number (`int`) or tag name (`str`).
        storage_options: Lance storage options for tables (Lance key names),
            merged over translated `client_config`.
        kwargs: Parameters passed to `read_storage` (`client_config` uses fsspec
            key names).
    """
    from datachain.lib.arrow import null_free_columns, tabular_generator
    from datachain.lib.lance_io import LanceTableDataset, lance_commit_time

    from .records import read_records
    from .storage import read_storage

    uris = [os.fspath(u) for u in (path if isinstance(path, (list, tuple)) else [path])]
    if not uris:
        raise ValueError("No URIs provided")
    inspect.signature(read_storage).bind(uris, **kwargs)
    if isinstance(version, bool):
        raise TypeError("version must be an int or tag name, not bool")
    if version is not None and len(uris) > 1:
        raise DatasetPrepareError(uris[0], "Cannot specify version for multiple paths")

    client_config, anon = kwargs.get("client_config"), kwargs.get("anon")
    versions, in_memory = kwargs.get("versions", True), kwargs.get("in_memory", False)
    base_session = Session.get(session, in_memory=in_memory)
    base_cfg = (
        base_session.catalog.client_config if client_config is None else client_config
    )
    tbl_session = session_for(base_session, base_cfg, in_memory)
    tbl_session.catalog.source_client_configs = dict(
        base_session.catalog.source_client_configs
    )
    tables: list[tuple[File, Any, Any]] = []
    configs: dict[str, Any] = {}
    for u in uris:
        routes = storage_sources([u], kwargs.get("recursive", True))
        is_glob = len(routes) > 1 or bool(routes[0][1])
        if is_glob and version is not None:
            raise DatasetPrepareError(u, f"Cannot specify version for glob '{u}'")
        if is_glob:
            continue
        route = routes[0][0].rstrip("/" + os.sep)
        target = File.at(route, session=tbl_session)
        src = target.source
        cfg = _bucket_config(
            configs, route, src, base_session, anon, client_config, versions
        )
        tbl_session.catalog.source_client_configs[src] = cfg
        if opened := _open_lance_table(
            u, target, version, tbl_session, storage_options
        ):
            tables.append(opened)
            if storage_options:
                key = (src, target.path)
                tbl_session.catalog.lance_storage_options[key] = storage_options

    if not tables:
        if storage_options:
            raise TypeError("storage_options apply to Lance tables only")
        return read_storage(
            path, session=session, settings=settings, **kwargs
        ).parse_tabular(
            output,
            column,
            model_name,
            source,
            columns=columns,
            format="lance",
        )
    if len(tables) != len(uris):
        raise DatasetPrepareError(
            uris[0],
            "Cannot mix Lance tables and file paths in read_lance; "
            "read each and union() them",
        )
    if bad := set(kwargs) - _TABLE_KWARGS:
        raise TypeError(f"Argument {min(bad)!r} is not supported for Lance tables")

    table_records: list[dict[str, Any]] = []
    table_schemas: list[tuple[str, Any]] = []
    for t, ds, schema in tables:
        ts = lance_commit_time(ds)
        frags = [
            (f.fragment_id, next(iter(f.data_files()), None))
            for f in ds.get_fragments()
        ] or [(None, None)]
        for fid, df in frags:
            f_path = f"{t.path}/data/{df.path}".lstrip("/") if df else t.path
            sz = (df.file_size_bytes or 0) if df else 0
            row_file = File(source=t.source, path=f_path, size=sz)
            tbl = {
                "source": t.source,
                "path": t.path,
                "version": ds.version,
                "timestamp": ts,
                "fragment": fid,
            }
            table_records.append({"file": row_file, "lance_fragment": json.dumps(tbl)})
        table_schemas.append((f"{t.source}/{t.path}", schema))
    ordered = [s for _, s in sorted(table_schemas, key=lambda x: x[0])]
    # Kept on the generator, never in rows: options can hold secrets.
    gen_opts: dict[str, Any] = (
        {"storage_options": storage_options} if storage_options else {}
    )
    gen, out = tabular_generator(
        None,
        output,
        column,
        model_name,
        source,
        columns,
        schemas=ordered,
        name=uris[0],
        schemas_null_free=set.intersection(
            *(null_free_columns(LanceTableDataset(ds)) for _, ds, _ in tables)
        ),
        **gen_opts,
    )
    tbl_chain = read_records(
        table_records,
        schema={"file": File, "lance_fragment": str},
        session=tbl_session,
        settings=settings,
        in_memory=in_memory,
    )
    return tbl_chain.gen(gen, params=["file", "lance_fragment"], output=out)  # type: ignore[arg-type]
