import inspect
import os
import posixpath
import stat
from collections import Counter
from contextlib import closing
from typing import TYPE_CHECKING, Any, Literal

import sqlalchemy
from fsspec.utils import stringify_path

from datachain import json
from datachain.lib.data_model import union_arms
from datachain.lib.file import File, FileError, VFileRegistry
from datachain.lib.file_export import (
    EXPORT_FILES_MAX_THREADS,
    FileExporter,
    _is_case_insensitive_dir,
    _realpath_local,
    _record_relpath_key,
    _relpath_key,
    validate_relpaths,
)
from datachain.lib.file_export import ExportPlacement as FileExportPlacement
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.tree_file import TreeFile
from datachain.progress import tqdm
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.sql.functions import path as pathfunc
from datachain.sql.functions import string as stringfunc
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain


def to_storage(
    chain: "DataChain",
    output: str | os.PathLike[str],
    signal: str = "file",
    placement: FileExportPlacement | None = None,
    link_type: Literal["copy", "symlink"] = "copy",
    num_threads: int | None = EXPORT_FILES_MAX_THREADS,
    anon: bool | None = None,
    client_config: dict | None = None,
) -> None:
    """Export files from `chain` to local or cloud storage."""
    persisted = chain.persist()
    count = persisted.count()

    _preflight_to_storage(persisted, signal, output, placement)

    if anon is not None:
        client_config = (client_config or {}) | {"anon": anon}

    progress_bar = tqdm(
        desc=f"Exporting files to {output}: ",
        unit=" files",
        unit_scale=True,
        unit_divisor=10,
        total=count,
        leave=False,
    )
    file_exporter = FileExporter(
        output,
        placement,
        chain._settings.cache if chain._settings else False,
        link_type,
        max_threads=num_threads or 1,
        client_config=client_config,
    )
    with closing(persisted.to_iter(signal)) as rows_iter:
        file_exporter.run(
            (rows[0] for rows in rows_iter),
            progress_bar,
        )


def _resolve_file_db_col(schema: SignalSchema, signal: str, field: str) -> str | None:
    try:
        return schema.to_db_col(f"{signal}.{field}")
    except SignalResolvingError:
        return None


def _preflight_to_storage(
    chain: "DataChain",
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement | None,
) -> None:
    schema = chain.signals_schema
    arms, _ = union_arms(schema.get_column_type(signal, with_subtree=True))
    may_contain_tree_file = any(
        inspect.isclass(arm) and issubclass(arm, TreeFile) for arm in arms
    )
    if placement == "relpath" and not may_contain_tree_file:
        raise ValueError("placement='relpath' requires TreeFile")

    if may_contain_tree_file or placement == "etag":
        _preflight_rows(chain, signal, output, placement)
        return

    effective_placement: FileExportPlacement = (
        placement if placement is not None else "fullpath"
    )

    source_col = _resolve_file_db_col(schema, signal, "source")
    path_col = _resolve_file_db_col(schema, signal, "path")
    deleted_col = _resolve_file_db_col(schema, signal, "is_deleted")
    has_inherited_deleted = bool(
        deleted_col
        and any(
            info.field == "is_deleted"
            and DEFAULT_DELIMITER.join(info.path) == deleted_col
            for info in schema.added_file_columns()
        )
    )
    check_filename_collision = effective_placement == "filename"
    check_collision = effective_placement in ("filepath", "fullpath")
    if check_filename_collision or has_inherited_deleted or check_collision:
        warehouse = chain._query.catalog.warehouse
        try:
            subq = chain._query.apply_steps().select().subquery()

            if check_filename_collision:
                filename_path_col = path_col or schema.to_db_col(f"{signal}.path")
                _check_filename_collisions(
                    warehouse, subq, subq.c[filename_path_col], output
                )

            if has_inherited_deleted and deleted_col and deleted_col in subq.c:
                src_expr = (
                    subq.c[source_col]
                    if source_col and source_col in subq.c
                    else sqlalchemy.literal("")
                )
                pth_expr = (
                    subq.c[path_col]
                    if path_col and path_col in subq.c
                    else sqlalchemy.literal("")
                )
                stmt = (
                    sqlalchemy.select(src_expr, pth_expr)
                    .where(subq.c[deleted_col] == sqlalchemy.true())
                    .limit(1)
                )
                with safe_closing(warehouse.execute(stmt)) as rows:
                    if (deleted_row := next(iter(rows), None)) is not None:
                        raise FileError(
                            "object was deleted",
                            deleted_row[0] or "",
                            deleted_row[1] or "",
                        )

            if check_collision:
                _check_to_storage_collisions(
                    warehouse,
                    subq,
                    schema,
                    signal,
                    output,
                    effective_placement,
                    source_col,
                    path_col,
                )
        finally:
            chain._query.cleanup()


def _resolve_local_output(
    output: str | os.PathLike[str],
) -> tuple[str, bool, str | None, bool]:
    from datachain.client.fsspec import Client
    from datachain.client.local import FileClient

    output_str = stringify_path(output)
    if Client.get_implementation(output_str) is not FileClient:
        return output_str, False, None, False
    output_abs = os.path.abspath(FileClient.FS_CLASS._strip_protocol(output_str))
    return (
        output_str,
        True,
        output_abs,
        _is_case_insensitive_dir(_realpath_local(output_abs)),
    )


def _check_filename_collisions(
    warehouse: Any, subq: Any, pth: Any, output: str | os.PathLike[str]
) -> None:
    _, is_local, _, case_insensitive = _resolve_local_output(output)
    name_expr = pathfunc.name(pth)
    group_expr = sqlalchemy.func.lower(name_expr) if case_insensitive else name_expr
    dup_stmt = (
        sqlalchemy.select(sqlalchemy.literal(1))
        .select_from(subq)
        .where(pth.isnot(None))
        .group_by(group_expr)
        .having(sqlalchemy.func.count() > 1)
        .limit(1)
    )
    with safe_closing(warehouse.execute(dup_stmt)) as rows:
        if next(iter(rows), None) is not None:
            raise ValueError("Files with the same name found")

    if not is_local:
        return

    # SQL LOWER() is ASCII-only and does not normalize Unicode (NFC/NFD);
    # only check Python canonical keys when non-ASCII basenames exist.
    non_ascii_stmt = (
        sqlalchemy.select(sqlalchemy.literal(1))
        .select_from(subq)
        .where(
            pth.isnot(None),
            stringfunc.regexp_replace(name_expr, "[ -~]+", "") != "",
        )
        .limit(1)
    )
    with safe_closing(warehouse.execute(non_ascii_stmt)) as rows:
        if next(iter(rows), None) is None:
            return

    names_stmt = sqlalchemy.select(name_expr).select_from(subq).where(pth.isnot(None))
    seen: set[str] = set()
    with safe_closing(warehouse.execute(names_stmt)) as rows:
        for (name,) in rows:
            key = _relpath_key(str(name), case_insensitive=case_insensitive)
            if key in seen:
                raise ValueError("Files with the same name found")
            seen.add(key)


def _canonical_cloud_uri(uri: str) -> str:
    from datachain.client.fsspec import Client
    from datachain.fs.utils import path_to_fsspec_uri

    norm = path_to_fsspec_uri(uri)
    cls = Client.get_implementation(norm)
    storage, rel = cls.split_url(norm)
    base = str(cls.storage_uri(storage))
    return f"{base}{rel}" if base.endswith("/") else f"{base}/{rel}"


def _local_key(path: str, *, case_insensitive: bool) -> str:
    norm = path.replace("\\", "/") if os.name == "nt" else path
    return _relpath_key(norm, case_insensitive=case_insensitive)


def _collect_local_source_keys(raw_src: str, *, case_insensitive: bool) -> list[str]:
    keys: list[str] = []
    seen_links: set[tuple[int, int]] = set()

    def _add(path: str) -> None:
        key = _local_key(path, case_insensitive=case_insensitive)
        if key not in keys:
            keys.append(key)

    def _walk_symlinks(path: str, depth: int = 0) -> None:
        if depth > 40:
            return
        abs_p = os.path.abspath(path)
        drive, tail = os.path.splitdrive(abs_p)
        parts = [part for part in tail.split(os.sep) if part]
        cur = f"{drive}{os.sep}" if tail.startswith(os.sep) else drive
        for idx, part in enumerate(parts):
            nxt = os.path.join(cur, part)
            if os.path.islink(nxt):
                parent_real = _realpath_local(cur) if cur else ""
                _add(os.path.join(parent_real, part) if parent_real else nxt)
                try:
                    st = os.lstat(nxt)
                except OSError:
                    return
                inode = (st.st_dev, st.st_ino)
                if inode in seen_links:
                    return
                seen_links.add(inode)
                target = os.readlink(nxt)
                resolved_link = (
                    target if os.path.isabs(target) else os.path.join(cur, target)
                )
                rest = parts[idx + 1 :]
                next_path = (
                    os.path.join(resolved_link, *rest) if rest else resolved_link
                )
                _walk_symlinks(next_path, depth + 1)
                return
            cur = nxt
        parent_real = _realpath_local(os.path.dirname(abs_p))
        _add(os.path.join(parent_real, os.path.basename(abs_p)))

    _walk_symlinks(raw_src)
    _add(_realpath_local(raw_src))
    try:
        target_st = os.stat(raw_src)
    except OSError:
        target_st = None
    if target_st is not None and stat.S_ISREG(target_st.st_mode):
        ino_key = f"\0ino:{target_st.st_dev}:{target_st.st_ino}"
        if ino_key not in keys:
            keys.append(ino_key)
    return keys


def _preflight_write_keys(
    file: File,
    suffix: str,
    *,
    output_str: str,
    output_abs: str | None,
    case_insensitive: bool,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    from datachain.client.fsspec import Client

    backing = (
        VFileRegistry.parent(file, file.location)  # type: ignore[arg-type]
        if file.location
        else file
    )

    if output_abs is None:
        dst_uri = _canonical_cloud_uri(posixpath.join(output_str, suffix))
        if backing.source and not backing.source.startswith("file://"):
            # Only S3 version IDs are guaranteed to survive an overwrite;
            # GCS sets generations even on unversioned buckets, and virtual
            # files must never overwrite their own backing archive.
            client_cls = Client.get_implementation(backing.source)
            if (
                not file.location
                and client_cls.protocol == "s3"
                and client_cls.is_pinned(backing)
            ):
                return dst_uri, (dst_uri,), ()
            return dst_uri, (dst_uri,), (_canonical_cloud_uri(backing.get_fs_path()),)
        return dst_uri, (dst_uri,), ()

    canonical = suffix.replace("\\", "/") if os.name == "nt" else suffix
    dst_os = os.path.join(
        output_abs,
        canonical.replace("/", os.sep) if os.name == "nt" else canonical,
    )
    parent_real = _realpath_local(os.path.dirname(dst_os))
    dst_real = os.path.join(parent_real, canonical.rsplit("/", 1)[-1])
    dst_key = _local_key(dst_real, case_insensitive=case_insensitive)
    dst_keys: list[str] = [dst_key]
    if not isinstance(file, TreeFile):
        # Plain File writes existing non-symlink regular files in place,
        # which would mutate any hard-linked unread source sharing that inode.
        try:
            dst_st = os.lstat(dst_os)
        except OSError:
            dst_st = None
        if dst_st is not None and stat.S_ISREG(dst_st.st_mode):
            dst_keys.append(f"\0ino:{dst_st.st_dev}:{dst_st.st_ino}")
    src_keys: list[str] = []
    if not backing.source or backing.source.startswith("file://"):
        raw_src = (
            backing.get_fs_path() if backing.source else os.path.abspath(backing.path)
        )
        src_keys = _collect_local_source_keys(
            raw_src, case_insensitive=case_insensitive
        )
    return dst_key, tuple(dst_keys), tuple(src_keys)


def _check_preflight_dest_collision(
    dest_key: str,
    suffix: str,
    row_placement: FileExportPlacement,
    mode_digest: tuple[int | None, str | None],
    is_local_src: bool,
    dest_records: dict[
        str, tuple[str, FileExportPlacement, tuple[int | None, str | None], bool]
    ],
) -> bool:
    """Record destination key; return True if this is the first row at *dest_key*."""
    if dest_key not in dest_records:
        dest_records[dest_key] = (suffix, row_placement, mode_digest, is_local_src)
        return True
    prev_suffix, prev_placement, prev_md, prev_is_local = dest_records[dest_key]
    if row_placement == "etag" and prev_placement == "etag" and prev_suffix == suffix:
        if mode_digest == prev_md and (
            mode_digest[1] is not None or not (is_local_src or prev_is_local)
        ):
            return False
        raise ValueError(
            f"Multiple files map to the same destination path: '{prev_suffix}'"
        )
    if row_placement == "filename":
        raise ValueError("Files with the same name found")
    if row_placement == "relpath" or prev_placement == "relpath":
        raise ValueError(f"relpath collision: {prev_suffix!r} vs {suffix!r}")
    raise ValueError(
        f"Multiple files map to the same destination path: '{prev_suffix}'"
    )


def _preflight_rows(
    chain: "DataChain",
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement | None,
) -> None:
    from datachain.client.local import FileClient

    output_str, is_local, output_abs, case_insensitive = _resolve_local_output(output)

    seen_exact: dict[tuple[Any, ...], frozenset[str]] = {}
    relpath_suffixes: list[str] = []
    dest_records: dict[
        str, tuple[str, FileExportPlacement, tuple[int | None, str | None], bool]
    ] = {}
    local_seen: dict[str, str] = {}
    local_dirs: set[str] = set()
    source_counts: Counter[str] = Counter()
    writes: list[tuple[tuple[str, ...], frozenset[str], bool, str]] = []

    with closing(chain.to_iter(signal)) as preflight_iter:
        for (file,) in preflight_iter:
            if not isinstance(file, File):
                continue
            file._raise_if_deleted()
            row_placement = file._resolve_placement(placement)
            if row_placement == "etag" and not file.etag:
                raise ValueError("placement='etag' requires non-empty file etag")
            suffix = file._get_destination_suffix(row_placement)
            if is_local and row_placement != "relpath":
                if "//" in suffix:
                    continue
                FileClient.validate_file_path(suffix)

            location_key = (
                json.dumps(file.location, sort_keys=True)
                if file.location is not None
                else None
            )
            mode_digest = (
                (file.mode, file.digest) if isinstance(file, TreeFile) else (None, None)
            )
            identity = (
                file.source,
                file.path,
                file.version,
                file.etag,
                file.md5 if file._has_inherited_md5() else "",
                location_key,
                mode_digest,
            )
            exact_key = (row_placement, suffix, identity)
            if (prev_src_keys := seen_exact.get(exact_key)) is not None:
                source_counts.update(prev_src_keys)
                continue

            dst_key, dst_keys, src_keys = _preflight_write_keys(
                file,
                suffix,
                output_str=output_str,
                output_abs=output_abs,
                case_insensitive=case_insensitive,
            )
            unique_src_keys = frozenset(src_keys)
            seen_exact[exact_key] = unique_src_keys
            if row_placement == "relpath":
                relpath_suffixes.append(suffix)
            is_local_src = not file.source or file.source.lower().startswith("file://")
            is_new_dest = _check_preflight_dest_collision(
                dst_key,
                suffix,
                row_placement,
                mode_digest,
                is_local_src,
                dest_records,
            )
            if is_local and is_new_dest:
                _record_relpath_key(dst_key, suffix, local_seen, local_dirs)
            source_counts.update(unique_src_keys)
            writes.append((dst_keys, unique_src_keys, bool(file.location), suffix))

    if relpath_suffixes:
        validate_relpaths(relpath_suffixes, output=output)

    for dst_keys, own_src_keys, is_virtual, suffix in writes:
        for dk in dst_keys:
            count = source_counts[dk]
            if not count:
                continue
            if is_virtual or dk not in own_src_keys or (not is_local and count > 1):
                raise ValueError(
                    f"in-place export would overwrite unread source: {suffix!r}"
                )


def _check_to_storage_collisions(
    warehouse: Any,
    subq: Any,
    schema: SignalSchema,
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement,
    source_col: str | None,
    path_col: str | None,
) -> None:
    version_col = _resolve_file_db_col(schema, signal, "version")
    etag_col = _resolve_file_db_col(schema, signal, "etag")
    cols = (source_col, path_col, version_col, etag_col)
    if not all(cols) or not set(cols) <= set(subq.c.keys()):
        return

    from datachain.client.fsspec import Client
    from datachain.client.local import FileClient

    assert source_col and path_col and version_col and etag_col
    is_local = Client.get_implementation(output) is FileClient
    src = sqlalchemy.func.coalesce(subq.c[source_col], "")
    pth = subq.c[path_col]
    ver = sqlalchemy.func.coalesce(subq.c[version_col], "")
    etg = sqlalchemy.func.coalesce(subq.c[etag_col], "")

    where = [pth.isnot(None), pth != ""]
    if is_local:
        where.append(~pth.contains("//"))

    diff_obj = (
        (sqlalchemy.func.min(src) != sqlalchemy.func.max(src))
        | (sqlalchemy.func.min(ver) != sqlalchemy.func.max(ver))
        | (sqlalchemy.func.min(etg) != sqlalchemy.func.max(etg))
    )
    if placement == "fullpath":
        clean_pth = stringfunc.regexp_replace(pth, "^/+", "")
        netloc = sqlalchemy.case(
            (
                sqlalchemy.and_(
                    src.contains("://"),
                    ~sqlalchemy.func.lower(src).like("file://%"),
                ),
                stringfunc.regexp_replace(
                    stringfunc.regexp_replace(src, "^[^:]+://", ""),
                    "/.*$",
                    "",
                ),
            ),
            else_="",
        )
        dest_suffix = sqlalchemy.case(
            (netloc != "", sqlalchemy.func.concat(netloc, "/", clean_pth)),
            else_=clean_pth,
        )
        sub = (
            sqlalchemy.select(
                dest_suffix.label("dest_suffix"),
                src.label("src"),
                ver.label("ver"),
                etg.label("etg"),
            )
            .where(*where)
            .subquery()
        )
        sub_diff_obj = (
            (sqlalchemy.func.min(sub.c.src) != sqlalchemy.func.max(sub.c.src))
            | (sqlalchemy.func.min(sub.c.ver) != sqlalchemy.func.max(sub.c.ver))
            | (sqlalchemy.func.min(sub.c.etg) != sqlalchemy.func.max(sub.c.etg))
        )
        collision_stmt = (
            sqlalchemy.select(sub.c.dest_suffix)
            .group_by(sub.c.dest_suffix)
            .having(sub_diff_obj)
            .limit(1)
        )
        if (row := next(iter(warehouse.execute(collision_stmt)), None)) is not None:
            raise ValueError(
                f"Multiple files map to the same destination path: '{row[0]}'"
            )
    else:
        collision_stmt = (
            sqlalchemy.select(pth).where(*where).group_by(pth).having(diff_obj).limit(1)
        )
        if (row := next(iter(warehouse.execute(collision_stmt)), None)) is not None:
            dest = str(row[0]).lstrip("/")
            raise ValueError(
                f"Multiple files map to the same destination path: '{dest}'"
            )
