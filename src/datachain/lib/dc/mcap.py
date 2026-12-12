import hashlib
import json
import os
import string
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from functools import partial
from itertools import count
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from datachain.client import Client
from datachain.error import DatasetNotFoundError
from datachain.evals.types import Issue, Outcome, OutcomeStatus
from datachain.lib.dc.storage_pattern import storage_sources
from datachain.lib.file import File, FileError
from datachain.lib.udf import Generator
from datachain.query import Session

if TYPE_CHECKING:
    from datachain.lib.mcap import McapEpisodeMeta, McapMetadata, McapSummary

    from .datachain import DataChain

_EPISODE_RECORD_NAMES: frozenset[str] = frozenset(
    {"eval_episode_v1", "eval.episode", "episode"}
)
_SIDECAR_SCHEMA = "eval_sidecar_v1"
_SUPPORTED_TIME_BASIS = "log_time"
_ALLOWED_META_FIELDS: frozenset[str] = frozenset(
    {"path", "name", "stem", "parent", "dir"}
)
_PATH_ANCHORED_FIELDS: frozenset[str] = frozenset({"path", "parent", "dir"})
_DELTA_KEYS: frozenset[str] = frozenset(
    {"delta_on", "delta_result_on", "delta_compare", "delta_retry", "delta_unsafe"}
)
_MAX_INT64 = (1 << 63) - 1

Int64NonNeg = Annotated[int, Field(ge=0, le=_MAX_INT64)]


class _IssueError(Exception):
    def __init__(self, kind: str, detail: str, file: File) -> None:
        self.issue = Issue(kind=kind, detail=detail, file=file)
        super().__init__(detail)


class _EpisodeIn(BaseModel):
    episode_seq: Int64NonNeg | None = Field(
        default=None, validation_alias=AliasChoices("episode_seq", "seq")
    )
    start_log_time_ns: Int64NonNeg
    end_log_time_ns: Int64NonNeg
    topic_counts: dict[str, Int64NonNeg] | None = None
    task: str | None = None
    policy_checkpoint: str | None = None
    success: bool | None = None
    reward: float | None = Field(default=None, allow_inf_nan=False)
    n_steps: Int64NonNeg | None = None
    safety_events: list[str] = Field(default_factory=list)
    status: OutcomeStatus | None = None
    cause: str | None = None
    detail: str | None = None

    @field_validator("task", "policy_checkpoint", "cause", "detail", mode="before")
    @classmethod
    def _coerce_opt_str(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v)
        return s if s != "" else None

    @model_validator(mode="after")
    def _check_span(self) -> "_EpisodeIn":
        if self.end_log_time_ns <= self.start_log_time_ns:
            raise ValueError(
                f"end_log_time_ns ({self.end_log_time_ns}) must be > "
                f"start_log_time_ns ({self.start_log_time_ns})"
            )
        return self

    def to_meta(self, seq: int) -> "McapEpisodeMeta":
        from datachain.lib.mcap import McapEpisodeMeta

        return McapEpisodeMeta(
            episode_seq=seq,
            start_log_time_ns=self.start_log_time_ns,
            end_log_time_ns=self.end_log_time_ns,
            topic_counts=self.topic_counts,
            task=self.task,
            policy_checkpoint=self.policy_checkpoint,
            success=self.success,
            reward=self.reward,
            n_steps=self.n_steps,
            safety_events=self.safety_events,
        )


def _file_uri(file: File) -> str:
    source, path = file.source, file.path.lstrip("/")
    if source == "file:///":
        return f"file:///{path}"
    return f"{source.rstrip('/')}/{path}" if path else source.rstrip("/")


def _default_source_name(file: File) -> str:
    source = file.source.rstrip("/")
    if source and source != "file:":
        tail = PurePosixPath(source).name
        if tail and ":" not in tail:
            return tail
    p = PurePosixPath(file.path)
    return p.parent.name if str(p.parent) not in ("", ".") else (p.stem or p.name)


def _root_name_entries(roots: Sequence[str]) -> list[tuple[str, str]]:
    """Build `(canonical_prefix, campaign_name)` pairs using storage URL rules."""
    entries: list[tuple[str, str]] = []
    for base, _ in storage_sources(roots, recursive=True):
        src, rel = Client.parse_url(base)
        rel_clean = rel.strip("/")
        full = f"{src.rstrip('/')}/{rel_clean}" if rel_clean else src.rstrip("/")
        p = PurePosixPath(full.split("://", 1)[-1].rstrip("/"))
        if p.name.endswith(".mcap") and str(p.parent) not in ("", ".", "/"):
            full = full.rsplit("/", 1)[0]
            name = p.parent.name
        else:
            name = p.name
        if name:
            entries.append((full.rstrip("/"), name))
    entries.sort(key=lambda item: len(item[0]), reverse=True)
    return entries


def _resolve_source_name(file: File, root_entries: Sequence[tuple[str, str]]) -> str:
    uri = _file_uri(file)
    for prefix, name in root_entries:
        if uri == prefix or uri.startswith(prefix + "/"):
            return name
    return _default_source_name(file)


def _validate_meta_pattern(pattern: str) -> bool:
    """Validate `meta=` pattern upfront; returns True if anchored to path/dir."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("meta pattern must be a non-empty string")
    if "://" in pattern:
        raise ValueError(
            f"meta pattern must be a relative path pattern, not a URI: {pattern!r}"
        )
    try:
        fields = [
            f for _, f, _, _ in string.Formatter().parse(pattern) if f is not None
        ]
    except ValueError as exc:
        raise ValueError(f"invalid meta pattern {pattern!r}: {exc}") from exc
    if bad := [f for f in fields if f not in _ALLOWED_META_FIELDS]:
        raise ValueError(
            f"invalid meta pattern {pattern!r}: unsupported field(s) {bad} "
            f"(allowed: {sorted(_ALLOWED_META_FIELDS)})"
        )
    return any(f in _PATH_ANCHORED_FIELDS for f in fields)


def _resolve_sidecar_path(mcap_path: str, pattern: str, *, anchored: bool) -> str:
    p = PurePosixPath(mcap_path)
    parent = "" if str(p.parent) == "." else str(p.parent)
    out = pattern.format(
        path=mcap_path, name=p.name, stem=p.stem, parent=parent, dir=parent
    )
    if not anchored and parent:
        out = f"{parent}/{out.lstrip('/')}"
    return out.lstrip("/")


def _validate_duration(duration: float | None) -> int | None:
    if duration is None:
        return None
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise TypeError("duration must be a positive number")
    scaled = duration * 1e9
    if not 0 < scaled <= _MAX_INT64:
        raise ValueError("duration must be positive and within int64 nanosecond range")
    step = round(scaled)
    if step <= 0 or step > _MAX_INT64:
        raise ValueError("duration must be positive")
    return step


def _check_basis(inner: Any, outer: str | None, file: File) -> None:
    basis = inner or outer or _SUPPORTED_TIME_BASIS
    if (outer and inner and outer != inner) or basis != _SUPPORTED_TIME_BASIS:
        raise _IssueError(
            "unsupported_time_basis",
            f"v1 requires time_basis={_SUPPORTED_TIME_BASIS!r}, "
            f"got outer={outer!r}, inner={inner!r}",
            file,
        )


def _parse_episode(raw: Mapping[str, Any], *, strict: bool) -> _EpisodeIn:
    if strict:
        return _EpisodeIn.model_validate(raw, strict=True)
    data: dict[str, Any] = {
        k: v for k, v in raw.items() if not (isinstance(v, str) and v.strip() == "")
    }
    if isinstance(tc := data.get("topic_counts"), str):
        data["topic_counts"] = json.loads(tc)
    if isinstance(se := data.get("safety_events"), str):
        s = se.strip()
        data["safety_events"] = (
            json.loads(s)
            if s.startswith("[")
            else [part.strip() for part in s.split(",") if part.strip()]
        )
    return _EpisodeIn.model_validate(data, strict=False)


def _assign_episode_seqs(
    episodes: Sequence[_EpisodeIn], file: File
) -> tuple[list[tuple[_EpisodeIn, int, str]], list[Issue]]:
    used = {ep.episode_seq for ep in episodes if ep.episode_seq is not None}
    auto = (i for i in count() if i not in used)
    seen: Counter[int] = Counter()
    out: list[tuple[_EpisodeIn, int, str]] = []
    issues: list[Issue] = []
    for ep in episodes:
        if ep.episode_seq is None:
            out.append((ep, next(auto), ""))
            continue
        seq = ep.episode_seq
        if (dup := seen[seq]) > 0:
            issues.append(
                Issue(
                    kind="duplicate_episode_seq",
                    detail=f"duplicate episode_seq {seq}",
                    file=file,
                )
            )
        seen[seq] += 1
        out.append((ep, seq, f":dup:{dup}" if dup else ""))
    return out, issues


def _parse_sidecar_payload(
    payload: Any,
    file: File,
    *,
    issue_kind: str,
    outer_basis: str | None = None,
) -> tuple[list[_EpisodeIn], list[Issue]]:
    if not isinstance(payload, dict):
        raise _IssueError(
            issue_kind, f"expected JSON object, got {type(payload).__name__}", file
        )
    schema = payload.get("schema", payload.get("format_version"))
    if schema is not None and schema != _SIDECAR_SCHEMA:
        raise _IssueError(issue_kind, f"unsupported sidecar schema {schema!r}", file)
    _check_basis(payload.get("time_basis"), outer_basis, file)

    raw_episodes = payload.get("episodes")
    if raw_episodes is None and (
        "start_log_time_ns" in payload and "end_log_time_ns" in payload
    ):
        raw_episodes = [payload]
    if not isinstance(raw_episodes, list):
        detail = (
            "sidecar payload missing 'episodes' list"
            if raw_episodes is None
            else "'episodes' must be a list"
        )
        raise _IssueError(issue_kind, detail, file)

    episodes: list[_EpisodeIn] = []
    issues: list[Issue] = []
    for idx, item in enumerate(raw_episodes):
        try:
            if not isinstance(item, Mapping):
                raise _IssueError(issue_kind, f"episode[{idx}] must be an object", file)
            _check_basis(item.get("time_basis"), None, file)
            episodes.append(_parse_episode(item, strict=True))
        except _IssueError as exc:
            issues.append(exc.issue)
        except (ValueError, OverflowError) as exc:
            issues.append(
                Issue(kind=issue_kind, detail=f"episode[{idx}]: {exc}", file=file)
            )
    return episodes, issues


def _extract_native_episodes(
    records: Sequence["McapMetadata"], file: File
) -> tuple[list[_EpisodeIn], list[Issue]]:
    episodes: list[_EpisodeIn] = []
    issues: list[Issue] = []

    for rec in records:
        try:
            if rec.name == _SIDECAR_SCHEMA:
                outer = rec.metadata.get("time_basis", "").strip() or None
                _check_basis(None, outer, file)
                if "payload" in rec.metadata:
                    payload: Any = json.loads(rec.metadata["payload"])
                elif "episodes" in rec.metadata:
                    payload = {"episodes": json.loads(rec.metadata["episodes"])}
                else:
                    raise _IssueError(
                        "invalid_metadata",
                        f"native {rec.name!r} record missing 'payload' or 'episodes'",
                        file,
                    )
                eps, sub = _parse_sidecar_payload(
                    payload, file, issue_kind="invalid_metadata", outer_basis=outer
                )
                episodes.extend(eps)
                issues.extend(sub)
                continue

            if rec.name not in _EPISODE_RECORD_NAMES:
                continue
            md = rec.metadata
            if (
                rec.name == "episode"
                and "start_log_time_ns" not in md
                and "end_log_time_ns" not in md
            ):
                continue
            _check_basis(md.get("time_basis"), None, file)
            episodes.append(_parse_episode(md, strict=False))
        except _IssueError as exc:
            issues.append(exc.issue)
        except (ValueError, OverflowError) as exc:
            issues.append(
                Issue(
                    kind="invalid_metadata",
                    detail=f"native metadata {rec.name!r}: {exc}",
                    file=file,
                )
            )
    return episodes, issues


def _read_sidecar_episodes(
    file: File, sidecar: File | None, pattern: str, *, anchored: bool
) -> tuple[list[_EpisodeIn], list[Issue]]:
    if sidecar is None or not sidecar.path:
        missing = File(
            source=file.source,
            path=_resolve_sidecar_path(file.path, pattern, anchored=anchored),
        )
        return [], [
            Issue(
                kind="missing_sidecar",
                detail=f"sidecar {missing.path!r} not found",
                file=missing,
            )
        ]
    try:
        try:
            raw = sidecar.read_bytes()
        except FileNotFoundError as exc:
            raise _IssueError(
                "missing_sidecar",
                f"sidecar {sidecar.path!r} not found: {exc}",
                sidecar,
            ) from exc
        except (FileError, OSError) as exc:
            raise _IssueError(
                "sidecar_read_error",
                f"failed to read sidecar {sidecar.path!r}: {exc}",
                sidecar,
            ) from exc
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, OverflowError) as exc:
            raise _IssueError(
                "invalid_sidecar",
                f"failed to parse sidecar JSON {sidecar.path!r}: {exc}",
                sidecar,
            ) from exc
        return _parse_sidecar_payload(payload, sidecar, issue_kind="invalid_sidecar")
    except _IssueError as exc:
        return [], [exc.issue]


def _safety_cause(safety_events: Sequence[str]) -> tuple[str, str]:
    first = safety_events[0]
    cause = first if first.startswith("safety.") else f"safety.{first}"
    return cause, ", ".join(safety_events)


def _derive_episode_outcome(ep: _EpisodeIn) -> Outcome:
    if ep.status is not None:
        if ep.status == "failure" and ep.cause is None and ep.safety_events:
            cause, detail = _safety_cause(ep.safety_events)
            return Outcome(status="failure", cause=cause, detail=ep.detail or detail)
        return Outcome(status=ep.status, cause=ep.cause, detail=ep.detail)
    if ep.success is not None:
        if ep.success:
            return Outcome(status="success")
        if ep.safety_events:
            cause, detail = _safety_cause(ep.safety_events)
            return Outcome(status="failure", cause=cause, detail=detail)
        return Outcome(status="failure", cause="task.failed")
    return Outcome(status="incomplete")


def _has_selected_topics(
    ep: _EpisodeIn | None,
    summary: "McapSummary | None",
    topic_list: list[str] | None,
) -> bool:
    if topic_list is not None and not topic_list:
        return False
    if summary is not None and summary.messages == 0:
        return False
    if ep is not None and topic_list is not None and ep.topic_counts is not None:
        return sum(ep.topic_counts.get(t, 0) for t in topic_list) > 0
    return True


def _emit_rows(
    mcap: Any,
    episodes: Sequence[_EpisodeIn],
    summary: "McapSummary | None",
    base_issues: list[Issue],
    file: File,
    *,
    uid_prefix: str,
    src_name: str,
    topic_list: list[str] | None,
    step: int | None,
    allow_full_scan: bool,
) -> Iterator[tuple[Any, ...]]:
    from datachain.lib.mcap import McapSlice

    make_slice = partial(
        McapSlice,
        mcap=mcap,
        topics=topic_list,
        allow_full_scan=allow_full_scan,
    )

    if episodes:
        assigned, seq_issues = _assign_episode_seqs(episodes, file)
        shared = [*base_issues, *seq_issues]
        for ep, seq, dup in assigned:
            ep_meta = ep.to_meta(seq)
            outcome = _derive_episode_outcome(ep)
            ep_uid = f"{uid_prefix}:ep:{seq}{dup}"
            lo, hi = ep.start_log_time_ns, ep.end_log_time_ns
            if step is None:
                yield (
                    ep_uid,
                    src_name,
                    ep.task,
                    make_slice(start=lo, end=hi),
                    summary,
                    ep_meta,
                    outcome,
                    list(shared),
                )
            elif _has_selected_topics(ep, summary, topic_list):
                for w_start in range(lo, hi, step):
                    w_end = min(w_start + step, hi)
                    yield (
                        f"{ep_uid}:{w_start}:{w_end}",
                        src_name,
                        ep.task,
                        make_slice(start=w_start, end=w_end),
                        summary,
                        ep_meta,
                        outcome,
                        list(shared),
                    )
            else:
                yield (
                    ep_uid,
                    src_name,
                    ep.task,
                    make_slice(start=lo, end=hi),
                    summary,
                    ep_meta,
                    outcome,
                    list(shared),
                )
        return

    outcome = (
        Outcome(
            status="error",
            cause="data.no_summary",
            detail="MCAP file has no complete summary",
        )
        if summary is None
        else Outcome(status="incomplete")
    )
    lo = summary.start if summary is not None else 0
    hi = min(summary.end + 1, _MAX_INT64) if summary is not None else 0
    if step is None:
        yield (
            uid_prefix,
            src_name,
            None,
            make_slice(start=lo, end=hi),
            summary,
            None,
            outcome,
            list(base_issues),
        )
    elif summary is not None and _has_selected_topics(None, summary, topic_list):
        for w_start in range(summary.start, summary.end + 1, step):
            w_end = min(w_start + step, _MAX_INT64)
            yield (
                f"{uid_prefix}:{w_start}:{w_end}",
                src_name,
                None,
                make_slice(start=w_start, end=w_end),
                summary,
                None,
                outcome,
                list(base_issues),
            )
    elif summary is None or base_issues:
        yield (
            uid_prefix,
            src_name,
            None,
            make_slice(start=0, end=0),
            summary,
            None,
            outcome,
            list(base_issues),
        )


def _canonical_sources(
    sources: Sequence[tuple[str, tuple[str, ...]]],
) -> list[tuple[str, list[str]]]:
    canonical: set[tuple[str, tuple[str, ...]]] = set()
    for base, patterns in sources:
        norm_base = base if base == "file:///" else base.rstrip("/")
        norm_patterns = tuple(sorted(set(patterns)))
        canonical.add((norm_base, norm_patterns))
    return [(b, list(p)) for b, p in sorted(canonical)]


def _sidecar_listing_uris(
    sources: Sequence[tuple[str, tuple[str, ...]]],
) -> tuple[list[str], bool]:
    """Return enclosing URIs for sidecar discovery and whether input matches them."""
    uris: list[str] = []
    seen: set[str] = set()
    same_as_input = True
    for base, patterns in sources:
        src, rel = Client.parse_url(base)
        rel_clean = rel.strip("/")
        if rel_clean.endswith(".mcap"):
            same_as_input = False
            parent = rel_clean.rsplit("/", 1)[0] if "/" in rel_clean else ""
            if parent:
                uri = f"{src.rstrip('/')}/{parent}/"
            else:
                uri = src if src.endswith("/") else f"{src}/"
        else:
            if patterns:
                same_as_input = False
            uri = base
        if uri not in seen:
            seen.add(uri)
            uris.append(uri)
    return uris, same_as_input


def _prepare_input_chain(
    storage_uri: str | os.PathLike[str] | list[str],
    sources: Sequence[tuple[str, tuple[str, ...]]],
    *,
    meta: str | None,
    anchored: bool,
    topic_list: list[str] | None,
    step: int | None,
    allow_full_scan: bool,
    session: Session | None,
    settings: dict | None,
    delta: bool,
    update: bool,
    listing_kwargs: dict[str, Any],
    delta_kwargs: dict[str, Any],
) -> "DataChain":
    """Build deduplicated MCAP (and optional sidecar) input chain and delta manifest."""
    from .datachain import C
    from .datasets import read_dataset
    from .storage import read_storage

    selected_files = read_storage(
        storage_uri,
        session=session,
        settings=settings,
        delta=False,
        update=update,
        **listing_kwargs,
    )
    mcaps = selected_files.filter(C("file.path").glob("*.mcap")).distinct(
        "file.source", "file.path"
    )

    if meta is not None:

        def _map_sidecar_path(
            p: str,
            _pattern: str = meta,
            _anchored: bool = anchored,
        ) -> str:
            return _resolve_sidecar_path(p, _pattern, anchored=_anchored)

        mcaps_with_sc = mcaps.map(
            _sidecar_path=_map_sidecar_path,
            params="file.path",
            output=str,
        )
        sidecar_uris, same_as_input = _sidecar_listing_uris(sources)
        sidecar_pool = (
            selected_files
            if same_as_input
            else read_storage(
                sidecar_uris,
                session=selected_files.session,
                settings=settings,
                delta=False,
                update=update,
                **listing_kwargs,
            )
        )
        sidecars = (
            sidecar_pool.distinct("file.source", "file.path")
            .mutate(sidecar=C("file"))
            .select("sidecar")
        )
        manifest = mcaps_with_sc.merge(
            sidecars,
            on=("file.source", "_sidecar_path"),
            right_on=("sidecar.source", "sidecar.path"),
            inner=False,
        ).select("file", "sidecar")
    else:
        manifest = mcaps

    if not delta:
        return manifest

    active_session = manifest.session
    catalog = active_session.catalog
    metastore = catalog.metastore
    key_material = json.dumps(
        {
            "sources": _canonical_sources(sources),
            "recursive": bool(listing_kwargs.get("recursive", True)),
            "topics": sorted(topic_list) if topic_list is not None else None,
            "duration": step,
            "meta": meta,
            "allow_full_scan": bool(allow_full_scan),
        },
        sort_keys=True,
    )
    index_name = f"_mcap_index_{hashlib.sha256(key_material.encode()).hexdigest()[:16]}"
    ns = metastore.system_namespace_name
    project = metastore.listing_project_name
    full_name = f"{ns}.{project}.{index_name}"

    fp_cols: tuple[str, ...] = (
        (
            "file.source",
            "file.path",
            "file.etag",
            "file.size",
            "file.version",
            "sidecar.source",
            "sidecar.path",
            "sidecar.etag",
            "sidecar.size",
            "sidecar.version",
        )
        if meta is not None
        else (
            "file.source",
            "file.path",
            "file.etag",
            "file.size",
            "file.version",
        )
    )
    fp_rows = sorted(
        manifest.to_iter(*fp_cols),
        key=lambda r: (r[0] or "", r[1] or ""),
    )
    fingerprint = hashlib.sha256(
        json.dumps(fp_rows, separators=(",", ":")).encode()
    ).hexdigest()

    try:
        ds = catalog.get_dataset(
            index_name, ns, project, versions=None, include_incomplete=False
        )
        latest = ds.get_version(ds.latest_version)
    except DatasetNotFoundError:
        latest = None

    if latest and (latest.content_hash or "").partition(":")[0] == fingerprint:
        version: str | None = latest.version
    else:
        # A return to earlier input content still starts a new delta transition.
        revision = latest.uuid if latest else ""
        version = manifest.save(
            full_name, content_hash=f"{fingerprint}:{revision}"
        ).version

    return read_dataset(
        full_name,
        version=version,
        session=active_session,
        settings=settings,
        delta=True,
        **delta_kwargs,
    )


def read_mcap(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    topics: str | Sequence[str] | None = None,
    duration: float | None = None,
    session: Session | None = None,
    settings: dict | None = None,
    *,
    meta: str | None = None,
    allow_full_scan: bool = False,
    delta: bool = False,
    update: bool = True,
    **kwargs: Any,
) -> "DataChain":
    """Index MCAP robotics logs (`*.mcap`) into files, windows, or episodes.

    Reads footer summaries and native Metadata without scanning payloads.
    One file can emit multiple episodes; native Metadata overrides sidecars.
    All timestamps (`start`, `end`, `*_log_time_ns`) are `log_time` in nanoseconds.

    Missing summaries emit `summary=None` and `Issue(kind="no_summary")`.
    `safety_events` are preserved independently on `meta.safety_events` without
    overwriting `Outcome(status="success")`.

    Args:
        path: Storage path(s) or URI(s). Supports globs.
        topics: Topic(s) to count in `summary` and read in `messages()`.
        duration: Window length in seconds.
        meta: Sidecar JSON pattern, e.g. `"{stem}.json"` (`eval_sidecar_v1`).
        allow_full_scan: Scan messages when a file has no footer summary.
        delta: Enable incremental updates via `read_storage`.
        update: Refresh storage listing before reading.
        session: DataChain session.
        settings: DataChain settings.
        **kwargs: Extra arguments passed to `read_storage`.

    Returns:
        DataChain with `uid`, `source_name`, `task`, `mcap` (`McapSlice`),
        `summary`, `meta`, `outcome`, and `issues`.
    """
    from datachain.lib.mcap import (
        McapEpisodeMeta,
        McapFile,
        McapSlice,
        McapSummary,
        _topic_list,
    )

    step = _validate_duration(duration)
    anchored = _validate_meta_pattern(meta) if meta is not None else False
    topic_list = _topic_list(topics)

    storage_uri: str | os.PathLike[str] | list[str]
    if isinstance(path, (str, os.PathLike)):
        storage_uri = path
        root_strs = [os.fspath(path)]
    else:
        root_strs = [os.fspath(p) for p in path]
        storage_uri = root_strs
    root_entries = _root_name_entries(root_strs)

    listing_kwargs = {k: v for k, v in kwargs.items() if k not in _DELTA_KEYS}
    delta_kwargs = {k: v for k, v in kwargs.items() if k in _DELTA_KEYS}
    sources = storage_sources(
        root_strs, recursive=listing_kwargs.get("recursive", True)
    )
    if delta:
        delta_kwargs.setdefault("delta_on", ("file.source", "file.path"))
        delta_kwargs.setdefault(
            "delta_result_on", ("mcap.mcap.source", "mcap.mcap.path")
        )
        delta_kwargs.setdefault(
            "delta_compare",
            (
                "file.etag",
                "file.size",
                "file.version",
                "sidecar.path",
                "sidecar.etag",
                "sidecar.size",
                "sidecar.version",
            )
            if meta is not None
            else ("file.etag", "file.size", "file.version"),
        )

    chain = _prepare_input_chain(
        storage_uri,
        sources,
        meta=meta,
        anchored=anchored,
        topic_list=topic_list,
        step=step,
        allow_full_scan=allow_full_scan,
        session=session,
        settings=settings,
        delta=delta,
        update=update,
        listing_kwargs=listing_kwargs,
        delta_kwargs=delta_kwargs,
    )

    def _process(file: File, sidecar: File | None = None) -> Iterator[Any]:
        mcap = McapFile(**file.model_dump())
        mcap._set_stream(file._catalog, caching_enabled=file._caching_enabled)

        base_issues: list[Issue] = []
        summary, native_records, meta_error = mcap._read_summary_and_metadata(
            topic_list, allow_full_scan=allow_full_scan
        )
        if summary is None:
            base_issues.append(
                Issue(
                    kind="no_summary",
                    detail="MCAP file has no complete summary",
                    file=file,
                )
            )
        if meta_error is not None:
            base_issues.append(
                Issue(
                    kind="invalid_metadata",
                    detail=meta_error,
                    file=file,
                )
            )

        episodes, meta_issues = _extract_native_episodes(native_records, file)
        base_issues.extend(meta_issues)

        if not episodes and meta is not None:
            sc_eps, sc_issues = _read_sidecar_episodes(
                file, sidecar, meta, anchored=anchored
            )
            episodes.extend(sc_eps)
            base_issues.extend(sc_issues)

        yield from _emit_rows(
            mcap,
            episodes,
            summary,
            base_issues,
            file,
            uid_prefix=_file_uri(file),
            src_name=_resolve_source_name(file, root_entries),
            topic_list=topic_list,
            step=step,
            allow_full_scan=allow_full_scan,
        )

    output: dict[str, Any] = {
        "uid": str,
        "source_name": str,
        "task": str | None,
        "mcap": McapSlice,
        "summary": McapSummary | None,
        "meta": McapEpisodeMeta | None,
        "outcome": Outcome,
        "issues": list[Issue],
    }
    return chain.gen(
        _SummaryOnly(
            _process,
            options=(topic_list, step, meta, allow_full_scan, tuple(root_entries)),
        ),
        params=("file", "sidecar") if meta is not None else ("file",),
        output=output,
    )


class _SummaryOnly(Generator):
    """Reads only footer summaries/metadata, with `prefetch=0` (no full downloads)."""

    prefetch_max_size = 0

    def _configure_prefetch(self, settings) -> None:
        self._prefetch = 0
        self._prefetch_bytes = None
        self._prefetch_min_rows = 1

    def __init__(self, rows, options: tuple):
        super().__init__()
        self.process = rows  # type: ignore[method-assign]
        self.options = repr(options)

    def hash(self, include_body: bool = True) -> str:
        # `rows` closes over the options, which UDF hashing doesn't see
        base = super().hash(include_body)
        return hashlib.sha256((base + self.options).encode()).hexdigest()
