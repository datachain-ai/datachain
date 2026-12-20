import os
import posixpath
import stat
from collections import Counter
from contextlib import closing
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from datachain import json
from datachain.lib.file import File, FileError, VFileRegistry
from datachain.lib.file_export import (
    EXPORT_FILES_MAX_THREADS,
    FileExporter,
    _canonical_cloud_uri,
    _is_case_insensitive_dir,
    _realpath_local,
    _record_relpath_key,
    _relpath_key,
    _resolve_local_output,
    validate_relpaths,
)
from datachain.lib.file_export import ExportPlacement as FileExportPlacement
from datachain.lib.schema.graph import SchemaGraph, SchemaNode, resolve_node
from datachain.lib.tree_file import TreeFile
from datachain.lib.utils import DataChainParamsError
from datachain.progress import tqdm
from datachain.query.file_export import (
    active_arms_predicate,
    preflight_file_export_sql,
)
from datachain.query.schema import Column

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain


def _file_arms(node: SchemaNode) -> list[SchemaNode]:
    candidates = node.data_children if node.is_multiarm_union else (node,)
    return [
        c
        for c in candidates
        if c.model_cls is not None and issubclass(c.model_cls, File)
    ]


def _resolve_file_export_arms(
    graph: SchemaGraph, signal: str, placement: FileExportPlacement | None = None
) -> tuple[SchemaNode, list[SchemaNode], bool]:
    node = resolve_node(graph, signal)
    if arms := _file_arms(node):
        has_tree = any(
            arm.model_cls is not None and issubclass(arm.model_cls, TreeFile)
            for arm in arms
        )
        if placement == "relpath" and not has_tree:
            raise ValueError("placement='relpath' requires TreeFile")
        return node, arms, has_tree

    def _suggest(cur: SchemaNode) -> list[str]:
        return (
            [cur.dotted]
            if _file_arms(cur)
            else [p for c in cur.data_children for p in _suggest(c)]
        )

    suggestions = _suggest(node)
    hint = f"; did you mean {', '.join(suggestions)}?" if suggestions else ""
    raise DataChainParamsError(f"Signal '{signal}' is not a file{hint}")


def to_storage(
    chain: "DataChain",
    output: str | os.PathLike[str],
    signal: str | Column = "file",
    placement: FileExportPlacement | None = None,
    link_type: Literal["copy", "symlink"] = "copy",
    num_threads: int | None = EXPORT_FILES_MAX_THREADS,
    anon: bool | None = None,
    client_config: dict | None = None,
) -> None:
    """Export files from `chain` to local or cloud storage."""
    sig_name = chain._signal_names((signal,), "to_storage()")[0]
    sig_node, file_arms, _ = _resolve_file_export_arms(
        chain.signals_schema.graph, sig_name, placement
    )

    select_root = chain.signals_schema.graph.multiarm_root_for(sig_node) or sig_node
    export_chain = (
        chain._evolve(query=chain._query.filter(pred))
        if (pred := active_arms_predicate(sig_node, file_arms)) is not None
        else chain
    )
    if set(export_chain.signals_schema.values) - {select_root.dotted, "sys"}:
        export_chain = export_chain.select(select_root.dotted)
    persisted = export_chain.persist()
    count = persisted.count()
    if count == 0:
        return

    _preflight_to_storage(persisted, sig_node.dotted, output, placement)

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
    with closing(persisted.to_iter(sig_node.dotted)) as rows_iter:
        file_exporter.run(
            (cast("File", rows[0]) for rows in rows_iter),
            progress_bar,
        )


def _preflight_to_storage(
    chain: "DataChain",
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement | None,
) -> None:
    _, file_arms, may_contain_tree_file = _resolve_file_export_arms(
        chain.signals_schema.graph, signal, placement
    )

    if may_contain_tree_file or placement == "etag":
        _preflight_rows(chain, signal, output, placement)
        return

    effective_placement: FileExportPlacement = (
        placement if placement is not None else "fullpath"
    )
    _, output_abs, _, case_insensitive = _resolve_local_output(
        output, is_case_insensitive_dir=_is_case_insensitive_dir
    )
    deleted_row = preflight_file_export_sql(
        chain._query,
        file_arms,
        effective_placement,
        is_local=output_abs is not None,
        case_insensitive=case_insensitive,
        relpath_key=lambda name: _relpath_key(name, case_insensitive=case_insensitive),
    )
    if deleted_row is not None:
        raise FileError("object was deleted", deleted_row[0], deleted_row[1])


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


def _md5_compatible(a: str, b: str) -> bool:
    return not a or not b or a == b


class _DestRecord(NamedTuple):
    suffix: str
    placement: FileExportPlacement
    mode_digest: tuple[int | None, str | None]
    etag: str
    md5: str
    is_local_src: bool


def _check_preflight_dest_collision(
    dest_key: str,
    rec: _DestRecord,
    dest_records: dict[str, _DestRecord],
) -> bool:
    """Record destination key; return True if this is the first row at *dest_key*."""
    if (prev := dest_records.get(dest_key)) is None:
        dest_records[dest_key] = rec
        return True
    if (
        rec.placement == "etag"
        and prev.placement == "etag"
        and prev.suffix == rec.suffix
        and rec.etag == prev.etag
        and _md5_compatible(rec.md5, prev.md5)
    ):
        if rec.mode_digest == prev.mode_digest and (
            rec.mode_digest[1] is not None
            or not (rec.is_local_src or prev.is_local_src)
        ):
            if not prev.md5 and rec.md5:
                dest_records[dest_key] = prev._replace(md5=rec.md5)
            return False
        raise ValueError(
            f"Multiple files map to the same destination path: '{prev.suffix}'"
        )
    if rec.placement == "filename":
        raise ValueError("Files with the same name found")
    if rec.placement == "relpath" or prev.placement == "relpath":
        raise ValueError(f"relpath collision: {prev.suffix!r} vs {rec.suffix!r}")
    raise ValueError(
        f"Multiple files map to the same destination path: '{prev.suffix}'"
    )


def _preflight_rows(
    chain: "DataChain",
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement | None,
) -> None:
    from datachain.client.local import FileClient

    output_str, output_abs, _, case_insensitive = _resolve_local_output(
        output, is_case_insensitive_dir=_is_case_insensitive_dir
    )
    is_local = output_abs is not None

    seen_exact: dict[tuple[Any, ...], tuple[str, frozenset[str]]] = {}
    relpath_suffixes: list[str] = []
    dest_records: dict[str, _DestRecord] = {}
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
            inherited_md5 = file.md5 if file._has_inherited_md5() else ""
            identity = (
                file.source,
                file.path,
                file.version,
                file.etag,
                location_key,
                mode_digest,
            )
            exact_key = (row_placement, suffix, identity)
            if (
                prev_entry := seen_exact.get(exact_key)
            ) is not None and _md5_compatible(prev_entry[0], inherited_md5):
                seen_exact[exact_key] = (
                    prev_entry[0] or inherited_md5,
                    prev_entry[1],
                )
                source_counts.update(prev_entry[1])
                continue

            dst_key, dst_keys, src_keys = _preflight_write_keys(
                file,
                suffix,
                output_str=output_str,
                output_abs=output_abs,
                case_insensitive=case_insensitive,
            )
            unique_src_keys = frozenset(src_keys)
            seen_exact[exact_key] = (inherited_md5, unique_src_keys)
            if row_placement == "relpath":
                relpath_suffixes.append(suffix)
            is_local_src = not file.source or file.source.lower().startswith("file://")
            is_new_dest = _check_preflight_dest_collision(
                dst_key,
                _DestRecord(
                    suffix,
                    row_placement,
                    mode_digest,
                    file.etag,
                    inherited_md5,
                    is_local_src,
                ),
                dest_records,
            )
            if is_local and is_new_dest:
                _record_relpath_key(dst_key, suffix, local_seen, local_dirs)
            source_counts.update(unique_src_keys)
            writes.append((dst_keys, unique_src_keys, bool(file.location), suffix))

    if relpath_suffixes:
        validate_relpaths(
            relpath_suffixes, output=output, case_insensitive=case_insensitive
        )

    for dst_keys, own_src_keys, is_virtual, suffix in writes:
        for dk in dst_keys:
            count = source_counts[dk]
            if not count:
                continue
            if is_virtual or dk not in own_src_keys or (not is_local and count > 1):
                raise ValueError(
                    f"in-place export would overwrite unread source: {suffix!r}"
                )
