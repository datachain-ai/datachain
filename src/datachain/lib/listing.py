import asyncio
import atexit
import functools
import glob
import itertools
import logging
import os
import pickle
import re
import sys
import time
from collections.abc import AsyncGenerator, Iterable, Iterator, Sequence
from contextlib import ExitStack, aclosing, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from hashlib import blake2b
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from fsspec.asyn import get_loop, sync
from sqlalchemy import and_, bindparam, case, false, literal, or_, select, true
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.functions import FunctionElement

import datachain.fs.utils as fsutils
from datachain.asyn import iter_over_async
from datachain.client import Client
from datachain.client.fsspec import _SCAN_STATE, ScanState
from datachain.client.ranges import LIST_WORKERS, NoKeysError
from datachain.error import (
    ClientError,
    ConcurrentDatasetModificationError,
    DatasetNotFoundError,
    DatasetVersionNotFoundError,
    TableMissingError,
)
from datachain.lib.convert.flatten import flatten
from datachain.lib.file import File, FileRow
from datachain.query.schema import Column
from datachain.sql.functions import path as pathfunc
from datachain.sql.types import Boolean
from datachain.utils import TIME_ZERO, parent_path, safe_closing, uses_glob

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy import BindParameter, ColumnElement

    from datachain.catalog import Catalog
    from datachain.data_storage.codec import RowCodec
    from datachain.dataset import DatasetRecord, DatasetVersion
    from datachain.lib.dc import DataChain
    from datachain.lib.listing_filter import RowFilter
    from datachain.project import Project
    from datachain.query.dataset import DatasetQuery
    from datachain.query.session import Session

LISTING_TTL = 4 * 60 * 60  # cached listing lasts 4 hours
LISTING_PREFIX = "lst__"  # listing datasets start with this name
LISTING_BATCH_SIZE = 50_000  # rows per insert: listing rows are small
RESERVATION_TOUCH_INTERVAL = 300
# a listing version's content_hash: this prefix, its row count and rows_digest sum
LISTING_DIGEST = "listing-v2"
NAIVE_TIME_ZERO = TIME_ZERO.replace(tzinfo=None)
VERSIONS_COMPLETE = ":versions-complete"
# listing of current objects only, read_storage(versions=False)
CURRENT_LISTING_PREFIX = f"{LISTING_PREFIX}current__"
# Full listings end in "/" and escape "_x"; filtered names end in "/_x_filter_<hash>".
FILTER_MARK = "_x_filter_"
_FILTERED = re.compile(rf"(?<=/){FILTER_MARK}[0-9a-f]{{32}}$")

Versions = bool | Literal["all"]

_PageT = TypeVar("_PageT")
MAX_CONCURRENT_SCANS = 2 * LIST_WORKERS

D = TypeVar("D", bound="DataChain")

# Disable warnings for remote errors in clients
logging.getLogger("aiobotocore.credentials").setLevel(logging.CRITICAL)
logging.getLogger("gcsfs").setLevel(logging.CRITICAL)


def listing_dataset_expired(lst_ds) -> bool:
    """Function that checks if listing dataset is expired or not"""
    lst_version = lst_ds.versions[-1]
    if not lst_version.finished_at:
        return False

    expires = lst_version.finished_at + timedelta(seconds=LISTING_TTL)
    return datetime.now(UTC) > expires


def list_pages(
    uri: str,
    cache,
    client_config=None,
    encode: "PageEncoder | None" = None,
    *,
    scope: "ListScope | None" = None,
    client: "Client | None" = None,
    scan_state: "ScanState | None" = None,
) -> Iterator:
    """Pages of ``FileRow`` rows of every object under the ``uri`` prefix, or
    with ``encode``, ``StoredPage``s: listing children encode the pages they
    parse, and this process the rest. An ``encode`` that keeps only some rows
    lists only the part of the prefix that can hold them, where a client can."""
    from datachain.client.local import FileClient

    if client is None:
        client = Client.get_client(uri, cache, **(client_config or {}))  # type: ignore[arg-type]
    if isinstance(client, FileClient) and client.uses_sync_scandir():
        _, path = Client.parse_url(uri)
        with safe_closing(
            client._iter_scandir_entries(path.removesuffix("/"), as_rows=True)
        ) as pages:
            for page in pages:
                yield listing_page(page, encode)
        return
    with safe_closing(
        iter_over_async(
            scan_pages(client, uri, scope, encode, scan_state=scan_state), get_loop()
        )
    ) as pages:
        for page in pages:
            yield listing_page(page, encode)


def listing_page(page, encode=None):
    if isinstance(page, StoredPage):
        return page
    if isinstance(page, list) and page and isinstance(page[0], File):
        page = [*map(file_row, page)]
    return encode(page) if encode else page


def _base_encoder(encode: "PageEncoder | None") -> "PageEncoder | None":
    return replace(encode, keep=None) if encode is not None and encode.keep else encode


def scan_pages(
    client: Client,
    uri: str,
    scope: "ListScope | None" = None,
    encode: "PageEncoder | None" = None,
    *,
    scan_state: "ScanState | None" = None,
    **kwargs,
) -> AsyncGenerator:
    """Pages of the keys of ``uri`` that ``scope`` holds, all of them if None.
    With ``encode``, listing children encode pages and store only the rows
    ``encode.keep`` passes, narrowing ``scope`` when the caller gave none."""
    from datachain.client.fsspec import RangeListedClient

    base = _base_encoder(encode)
    if client.encode_page != base:
        client.encode_page = base
    if not isinstance(client, RangeListedClient):
        _, path = Client.parse_url(uri)
        pages = client.scandir(path.removesuffix("/"), **kwargs)
    else:
        if encode is not None and encode.keep:
            kwargs["keep"] = encode.keep
            if scope is None:
                _, path = Client.parse_url(uri)
                narrowed = ListScope.of(
                    path, encode.keep.path_conditions(), client.match_glob
                )
                scope = None if narrowed == ListScope.of(path) else narrowed
        if scope is None:
            _, path = Client.parse_url(uri)
            pages = client.scandir(path.removesuffix("/"), **kwargs)
        else:
            method = "level" if scope.one_level and client.LISTS_LEVELS else "prefix"
            if scope.glob:
                kwargs["glob"] = scope.glob

            async def scoped():
                try:
                    async with aclosing(
                        client.scandir(scope.prefix, method=method, **kwargs)
                    ) as inner:
                        async for page in inner:
                            yield page
                except NoKeysError:
                    # An empty scoped scan is valid if its containing folder exists.
                    if scope.folder and not await client.has_keys(scope.folder):
                        raise FileNotFoundError(
                            f"Unable to resolve remote path: {scope.folder}"
                        ) from None

            pages = scoped()

    if scan_state is None:
        return pages

    async def tracked():
        async with aclosing(pages) as inner:
            ait = inner.__aiter__()
            while True:
                token = _SCAN_STATE.set(scan_state)
                try:
                    page = await ait.__anext__()
                except StopAsyncIteration:
                    return
                finally:
                    _SCAN_STATE.reset(token)
                yield page

    return tracked()


class ListingClients:
    def __init__(self):
        self._clients: dict[str, list[tuple[dict, PageEncoder | None, Client]]] = {}

    def get(
        self,
        uri: str,
        cache,
        config: dict,
        encode: "PageEncoder | None" = None,
    ) -> Client:
        base = _base_encoder(encode)
        storage, _ = Client.parse_url(uri)
        group = self._clients.setdefault(storage, [])
        for existing, existing_encode, client in group:
            if existing == config and client.cache is cache and existing_encode == base:
                return client
        client = Client.get_client(uri, cache, **config)  # type: ignore[arg-type]
        if base is not None:
            client.encode_page = base
        group.append((config, base, client))
        return client


def _stop_scans(loop, stop):
    if sys.is_finalizing() or not loop.is_running():
        return
    stopped = asyncio.run_coroutine_threadsafe(stop(), loop)
    try:
        on_loop = asyncio.get_running_loop() is loop
    except RuntimeError:
        on_loop = False
    if not on_loop:
        stopped.result()


async def _produce_scan(
    index: int,
    stream: AsyncGenerator[_PageT, None],
    queue: asyncio.Queue,
    tasks: dict[int, asyncio.Task],
    end: object,
) -> None:
    try:
        async with aclosing(stream):
            async for page in stream:
                await queue.put((index, page))
    except GeneratorExit:
        raise
    except BaseException as exc:
        task = asyncio.current_task()
        if isinstance(exc, asyncio.CancelledError) and task and task.cancelling():
            raise
        await queue.put((index, exc))
    else:
        await queue.put((index, end))
    finally:
        tasks.pop(index, None)


def list_many_pages(
    streams: Iterable[AsyncGenerator[_PageT, None]],
    *,
    emit_end: bool = False,
) -> Iterator[tuple[int, _PageT | None]]:
    """Merge bounded prefix scans, opening each stream on the caller's thread."""
    pending = enumerate(streams)
    first = list(itertools.islice(pending, MAX_CONCURRENT_SCANS))
    if not first:
        return
    queue: asyncio.Queue = asyncio.Queue(len(first))
    # Owned exclusively by ``loop`` (iothread[0]).
    tasks: dict[int, asyncio.Task] = {}
    closed = False
    active = len(first)
    end = object()
    loop = get_loop()

    async def start(entries):
        if closed:
            for _, stream in entries:
                await stream.aclose()
            return
        for index, stream in entries:
            tasks[index] = asyncio.create_task(
                _produce_scan(index, stream, queue, tasks, end)
            )

    async def stop():
        nonlocal closed
        closed = True
        running = list(tasks.values())
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)

    close = functools.partial(_stop_scans, loop, stop)
    atexit.register(close)
    try:
        sync(loop, start, first)
        while active:
            fetch = asyncio.run_coroutine_threadsafe(queue.get(), loop)
            try:
                index, page = fetch.result()
            finally:
                fetch.cancel()
            if isinstance(page, BaseException):
                raise page
            if page is end:
                active -= 1
                if emit_end:
                    yield index, None
                if entry := next(pending, None):
                    active += 1
                    sync(loop, start, [entry])
            else:
                yield index, page
    finally:
        atexit.unregister(close)
        close()


@dataclass(frozen=True)
class ListScope:
    """What a URI's listing must read of its ``folder``: the keys that start
    with ``prefix``, only those with no delimiter past it if ``one_level``. Keys
    that the server-side ``glob`` does not match may be left out."""

    folder: str
    prefix: str
    one_level: bool
    glob: str | None = None

    @classmethod
    def of(cls, path: str, conditions=(), match_glob=lambda _: None) -> "ListScope":
        """The part of the folder ``path`` that holds the paths that pass all of
        ``conditions``: ``eq``, ``parent`` or ``glob``. Its prefix ends a folder."""
        folder = list_folder(path)
        prefix = folder = f"{folder}/" if folder else ""
        level, globs = None, [""]
        for op, value in conditions:
            if op == "parent":
                level = f"{value}/" if value else ""
            elif op == "glob":
                globs.append(match_glob(value) or "")
            head = re.split(r"[*?[]", value, maxsplit=1)[0] if op == "glob" else value
            head = head[: head.rfind("/") + 1]
            if head.startswith(prefix):
                prefix = head
        # One level only of keys inside "<folder>/": a backend that ends a
        # folder at "\\" as well reads some keys outside it as the folder's.
        one_level = level is not None and prefix.startswith(level)
        # one server-side glob: the longest, which keeps the fewest keys
        return cls(folder, prefix, one_level, max(globs, key=len) or None)


def file_row(file: File) -> FileRow:
    return FileRow(*flatten(file))


def ls(
    dc: D,
    path: str,
    recursive: bool | None = True,
) -> D:
    """
    Return files by some path from DataChain instance which contains bucket listing.
    Path can have globs.
    If recursive is set to False, only first level children will be returned by
    specified path
    """
    return select_paths(dc, PathFilter.ls(path, recursive))


def select_paths(dc: D, paths: "PathFilter", latest: bool = True) -> D:
    """Select paths from a listing, optionally keeping only current files."""
    if latest:
        dc = dc.filter(Column("file.is_latest") == true())
    for condition in paths.sql(Column("file.path")):
        dc = dc.filter(condition)
    return dc


def list_folder(path: str) -> str:
    return path.lstrip("/").removesuffix("/")


@dataclass(frozen=True)
class PathFilter:
    """The paths of a listing that a URI selects: those that pass one of
    ``any_of`` and, if there are ``alternatives``, all conditions of one of
    them. A condition is an ``(op, value)``: op ``eq`` is a path, ``parent``
    its folder, ``glob`` SQLite's GLOB, whose ``*`` crosses ``/``, and
    ``pattern`` a glob matched folder by folder, whose ``**`` is any folders.
    ``read_storage`` applies it in SQL, ``dc.list_storage`` in Python."""

    any_of: tuple[tuple[str, str], ...] = ()
    alternatives: tuple[tuple[tuple[str, str], ...], ...] = ()

    @classmethod
    def ls(cls, path: str, recursive: bool | None) -> "PathFilter":
        if not recursive:
            return cls(any_of=(("parent", list_folder(path)),))
        if not path or path == "/":
            return cls()
        if uses_glob(path):
            return cls(any_of=(("glob", path),))
        return cls(any_of=(("eq", path), ("glob", path.removesuffix("/") + "/*")))

    def sql(self, path: Column) -> "list[ColumnElement]":
        """One condition per filter step: ``any_of`` joined, then those of the
        one alternative, or one for all of them. The steps feed chain hashes,
        so their split is kept."""

        def cond(op: str, value: str) -> "ColumnElement":
            if op == "eq":
                return path == value
            if op == "glob":
                return path.glob(_inline(value))
            if op == "pattern":
                regex = _pattern_regex(value, atomic=False)
                if regex is None:
                    return false()
                return _PatternMatch(path, f"^{regex}$")
            return pathfunc.parent(path) == value

        steps = [or_(*(cond(*c) for c in self.any_of))] if self.any_of else []
        if len(self.alternatives) == 1:
            return steps + [cond(*c) for c in self.alternatives[0]]
        if self.alternatives:
            # A CASE stays flat: SQLite parses a chain of ORs into a tree as
            # deep as it is long, and refuses one deeper than 1000.
            whens = [(and_(*(cond(*c) for c in a)), true()) for a in self.alternatives]
            steps.append(case(*whens, else_=false()))
        return steps

    def matcher(self) -> "Callable[[str], bool]":
        """The filter as a function of a path, built once for many rows."""

        def check(op: str, value: str) -> "Callable[[str], object]":
            if op == "eq":
                return value.__eq__
            if op == "glob":
                return _glob_regex(value).fullmatch
            if op == "pattern":
                return _pattern_matcher(value).fullmatch
            return lambda path: parent_path(path) == value

        any_of = [check(*c) for c in self.any_of]
        alternatives = [[check(*c) for c in a] for a in self.alternatives]
        return lambda path: (
            (not any_of or any(c(path) for c in any_of))
            and (not alternatives or any(all(c(path) for c in a) for a in alternatives))
        )


_NOTHING = "(?!)"  # a regex that matches nothing


@functools.lru_cache(maxsize=256)
def _glob_parts(pattern: str, one_folder: bool = False) -> "list[str] | None":
    """SQLite's GLOB split at ``*`` into regexes; None matches nothing. With
    ``one_folder``, ``?`` and ``[...]`` never match ``/``."""
    parts: list[list[str]] = []
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        i += 1
        if c == "*":
            parts.append(out)
            out = []
        elif c == "?":
            out.append("[^/]" if one_folder else ".")
        elif c == "[":
            negate = i < n and pattern[i] == "^"
            j = i + negate
            members, prior = [], None
            if j < n and pattern[j] == "]":
                members.append("\\]")
                j += 1
            while j < n and pattern[j] != "]":
                c = pattern[j]
                if c == "-" and prior and j + 1 < n and pattern[j + 1] != "]":
                    ranges = [(prior, pattern[j + 1])]
                    if one_folder and not negate and prior <= "/" <= pattern[j + 1]:
                        ranges = [(prior, "."), ("0", pattern[j + 1])]
                    members += [
                        f"{re.escape(a)}-{re.escape(b)}" for a, b in ranges if a <= b
                    ]
                    prior = None
                    j += 2
                else:
                    members.append(re.escape(c))
                    prior = c
                    j += 1
            if j >= n:
                return None
            if one_folder and negate:
                members.append("/")
            out.append(f"[{'^' if negate else ''}{''.join(members)}]")
            i = j + 1
        else:
            out.append(re.escape(c))
    parts.append(out)
    return ["".join(p) for p in parts]


def _atomic_join(parts: list[str], star: str) -> str:
    """``parts`` joined by ``star``, each part between stars kept at its
    leftmost match by ``(?>...)``, so that matching stays linear."""
    head, *rest = parts
    if not rest:
        return head
    *middle, tail = rest
    return head + "".join(f"(?>{star}?{m})" for m in middle) + f"{star}{tail}"


@functools.lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern:
    """SQLite's GLOB as a regex."""
    parts = _glob_parts(pattern)
    return re.compile(
        _NOTHING if parts is None else _atomic_join(parts, ".*"), re.DOTALL
    )


@functools.lru_cache(maxsize=256)
def _pattern_regex(pattern: str, atomic: bool) -> "str | None":
    """A glob ``pattern`` matched folder by folder, as a regex; None matches
    nothing. ``*``, ``?`` and ``[...]`` stay in one folder and ``**`` is any
    folders. The plain form is RE2's too. The ``atomic`` one, for Python's
    ``re``, keeps each part between stars, and each run of folders between
    two ``**``, at its leftmost match, so that matching stays linear."""
    runs: list[list[str]] = [[]]
    for segment in pattern.split("/"):
        if segment == "**":
            runs.append([])
            continue
        parts = _glob_parts(segment, one_folder=True)
        if parts is None:
            return None
        runs[-1].append(_atomic_join(parts, "[^/]*") if atomic else "[^/]*".join(parts))
    head, *rest = runs
    if not rest:
        return "/".join(head)
    *middle, tail = rest
    regex = "".join(f"{s}/" for s in head)
    for run in middle:
        folders = "".join(f"{s}/" for s in run)
        regex += f"(?>(?:[^/]*/)*?{folders})" if atomic else f"(?:[^/]*/)*{folders}"
    return f"{regex}(?:[^/]*/)*" + ("/".join(tail) if tail else "[^/]*")


@functools.lru_cache(maxsize=256)
def _pattern_matcher(pattern: str) -> re.Pattern:
    regex = _pattern_regex(pattern, atomic=True)
    return re.compile(_NOTHING if regex is None else regex)


def _inline(value: str) -> "BindParameter":
    """``value`` written into SQLite's SQL rather than bound: a URI can expand
    to more patterns than old SQLite binds (999). ClickHouse binds GLOBs anew,
    and gets only the RE2 regex, which stays bound."""
    return bindparam(None, value, literal_execute=True)


class _PatternMatch(FunctionElement):
    """Whether a path matches an RE2-compatible regular expression."""

    name = "pattern_match"
    type = Boolean()
    inherit_cache = True


@compiles(_PatternMatch)
def _compile_pattern_match_default(element, compiler, **kwargs):
    dialect_name = getattr(compiler.dialect, "name", "unknown")
    if dialect_name == "default":
        path, regex = element.clauses.clauses
        return (
            f"pattern_match({compiler.process(path, **kwargs)}, "
            f"{compiler.process(regex, **kwargs)})"
        )
    raise NotImplementedError(
        f"Compiler not implemented for {element.name} with dialect {dialect_name!r}"
    )


@compiles(_PatternMatch, "clickhouse")
def _compile_pattern_match_clickhouse(element, compiler, **kwargs):
    path, regex = element.clauses.clauses
    return compiler.process(path.op("REGEXP", is_comparison=True)(regex), **kwargs)


@compiles(_PatternMatch, "duckdb")
def _compile_pattern_match_duckdb(element, compiler, **kwargs):
    path, regex = element.clauses.clauses
    kw = {**kwargs, "within_columns_clause": False}
    return (
        f"regexp_matches({compiler.process(path, **kw)}, "
        f"{compiler.process(regex, **kw)})"
    )


def glob_match(path: str, pattern: str) -> bool:
    """SQLite's GLOB."""
    return _glob_regex(pattern).fullmatch(path) is not None


_DS_ENCODE_RE = re.compile(r"[^a-zA-Z0-9_/:\-]")


def _sanitize_ds_name(raw: str) -> str:
    """Make *raw* safe for use as a SQL table-name component.

    The encoding is injective (collision-free) and handles the full Unicode
    range via a variable-length hex scheme:

    1. Pre-escape literals ``_x``, ``_y``, ``_z`` that appear in the raw string
       (``_x`` → ``_x_x``, ``_y`` → ``_y_y``, ``_z`` → ``_z_z``).  All three
       replacements must run in this order *before* the regex step, because the
       regex introduces new ``_x``/``_y``/``_z`` tokens that must never be
       re-escaped.  Order also matters within the three: e.g. ``"_x_y"`` must
       become ``"_x_x_y_y"``, not ``"_x_x_y"`` (which the decoder can't
       round-trip).
    2. Encode every char outside ``[a-zA-Z0-9_/:-]``:
       - U+0000-U+00FF  →  ``_xHH``     (2 hex digits, e.g. ``.`` → ``_x2e``)
       - U+0100-U+FFFF  →  ``_yHHHH``   (4 hex digits, e.g. ``é`` → ``_y00e9``)
       - U+10000-U+10FFFF → ``_zHHHHHH`` (6 hex digits, e.g. 🎵 → ``_z01f3b5``)

    ``_`` is not a hex digit, so ``_y_y`` / ``_z_z`` escape tokens are
    unambiguous with ``_yHHHH`` / ``_zHHHHHH`` encoding tokens.
    """
    raw = raw.replace("_x", "_x_x")
    raw = raw.replace("_y", "_y_y")
    raw = raw.replace("_z", "_z_z")

    def _encode_char(m: re.Match) -> str:
        o = ord(m.group())
        if o <= 0xFF:
            return f"_x{o:02x}"
        if o <= 0xFFFF:
            return f"_y{o:04x}"
        return f"_z{o:06x}"

    return _DS_ENCODE_RE.sub(_encode_char, raw)


# _y(4 hex | _y) →  BMP char or literal _y
# _z(6 hex | _z) →  supplementary char or literal _z
# _x(_x | 2 hex) →  literal _x or low-ISO char
_DS_DECODE_RE = re.compile(r"_y([0-9a-f]{4}|_y)|_z([0-9a-f]{6}|_z)|_x(_x|[0-9a-f]{2})")


def _desanitize_ds_name(encoded: str) -> str:
    """Reverse :func:`_sanitize_ds_name`.

    ``_xHH`` → char, ``_yHHHH`` → BMP char,
    ``_zHHHHHH`` → supplementary char,
    ``_x_x`` → ``_x``, ``_y_y`` → ``_y``, ``_z_z`` → ``_z``.
    """

    def _repl(m: re.Match) -> str:
        g1, g2, g3 = m.group(1), m.group(2), m.group(3)
        if g1 is not None:
            return "_y" if g1 == "_y" else chr(int(g1, 16))
        if g2 is not None:
            return "_z" if g2 == "_z" else chr(int(g2, 16))
        return "_x" if g3 == "_x" else chr(int(g3, 16))

    return _DS_DECODE_RE.sub(_repl, encoded)


def parse_listing_uri(uri: str, versions: bool = True) -> tuple[str, str, str]:
    """
    Parsing uri and returns listing dataset name, listing uri and listing path.
    A listing of current objects only (``versions=False``) gets its own name.
    """
    storage_uri, path = Client.parse_url(uri)
    if uses_glob(path):
        # up to the last "/": "d//*.txt" is listed under "d//"
        lst_uri_path = path[: path.rfind("/") + 1]
    else:
        if path:
            storage_uri, path = Client.parse_url(
                uri if uri.endswith("/") else f"{uri}/"
            )
        lst_uri_path = path

    lst_uri = f"{storage_uri}/{lst_uri_path.lstrip('/')}"
    ds_name = _sanitize_ds_name(f"{LISTING_PREFIX}{lst_uri}")
    if not versions:
        ds_name = CURRENT_LISTING_PREFIX + ds_name.removeprefix(LISTING_PREFIX)

    return ds_name, lst_uri, path


def listing_name_prefixes(prefix: str) -> list[str]:
    """Listing-name prefixes that match a storage URI prefix, one per mode."""
    if prefix.startswith(LISTING_PREFIX):
        return [prefix]
    encoded = _sanitize_ds_name(prefix)
    return [LISTING_PREFIX + encoded, CURRENT_LISTING_PREFIX + encoded]


def is_listing_dataset(name: str) -> bool:
    """Returns True if it's special listing dataset"""
    return name.startswith(LISTING_PREFIX)


def filtered_listing_name(name: str, keep: "RowFilter") -> str:
    """The name of the listing ``name`` that holds only the rows ``keep`` passes."""
    conditions = repr(keep.conditions).encode(errors="surrogatepass")
    return f"{name}{FILTER_MARK}{blake2b(conditions, digest_size=16).hexdigest()}"


def is_filtered_listing(name: str) -> bool:
    return _FILTERED.search(name) is not None


def listing_uri_from_name(dataset_name: str) -> str:
    """Returns clean storage URI from listing dataset name.

    Strips the ``lst__`` prefix and the suffix of a filtered listing, and
    reverses the ``_xHH`` encoding applied by :func:`_sanitize_ds_name`.
    """
    if not is_listing_dataset(dataset_name):
        raise ValueError(f"Dataset {dataset_name} is not a listing")
    name = _FILTERED.sub("", dataset_name).removeprefix(CURRENT_LISTING_PREFIX)
    return _desanitize_ds_name(name.removeprefix(LISTING_PREFIX))


@contextmanager
def _reraise_as_client_error() -> Iterator[None]:
    try:
        yield
    except Exception as e:
        raise ClientError(message=str(e), error_code=getattr(e, "code", None)) from e


def names_object(client: Client, uri: str) -> bool:
    """True if ``uri`` names a single object rather than a prefix or a glob."""
    isfile = _reraise_as_client_error()(fsutils.isfile)
    return not glob.has_magic(uri) and not uri.endswith("/") and isfile(client.fs, uri)


def describe_listing(
    client: Client, uri: str, versions: bool = True
) -> tuple[str, str, str] | None:
    """The listing dataset name, listing URI and listing path of ``uri``, or
    None when it names a single object."""
    if names_object(client, uri):
        return None
    # local, HF and HTTP storages have no versions: one kind of listing
    versions = versions or not hasattr(client.fs, "version_aware")
    return parse_listing_uri(uri, versions=versions)


def _warm_parent_listing_confirms_prefix(
    catalog: "Catalog", parent_ls: Any, path: str
) -> bool:
    """Return True if a warm parent listing has entries under ``path/`` and no
    exact single-object entry at ``path``."""
    try:
        ds = catalog.get_dataset(
            parent_ls.name,
            namespace_name=catalog.metastore.system_namespace_name,
            project_name=catalog.metastore.listing_project_name,
            versions=[parent_ls.version],
        )
        table = catalog.warehouse.dataset_rows(ds, parent_ls.version).get_table()
        path_col = table.c["file__path"]
        q_exact = select(literal(1)).where(path_col == path).limit(1)
        with safe_closing(catalog.warehouse.dataset_rows_select(q_exact)) as rows:
            if next(rows, None) is not None:
                return False
        prefix = f"{path}/"
        q_child = (
            select(literal(1)).where(path_col >= prefix, path_col < f"{path}0").limit(1)
        )
        with safe_closing(catalog.warehouse.dataset_rows_select(q_child)) as rows:
            return next(rows, None) is not None
    except (
        DatasetNotFoundError,
        DatasetVersionNotFoundError,
        TableMissingError,
        FileNotFoundError,
    ):
        return False


def get_listing(
    uri: str | os.PathLike[str],
    session: "Session",
    update: bool = False,
    versions: bool = True,
) -> tuple[str | None, str, str, bool]:
    """Returns correct listing dataset name that must be used for saving listing
    operation. It takes into account existing listings and reusability of those.
    It also returns boolean saying if returned dataset name is reused / already
    exists or not (on update it always returns False - just because there was no
    reason to complicate it so far). And it returns correct listing path that should
    be used to find rows based on uri. With ``versions=False`` on a storage
    that keeps object versions, the listing holds current objects only and
    neither reuses nor is reused by a listing of all versions.
    """
    from datachain.client.local import FileClient
    from datachain.telemetry import telemetry

    catalog = session.catalog
    cache = catalog.cache
    client_config = catalog.client_config

    client = Client.get_client(uri, cache, **client_config)
    telemetry.log_param("client", client.PREFIX)
    if not isinstance(uri, str):
        uri = os.fspath(uri)

    described: tuple[str, str, str] | None = None
    all_listings = None
    if (
        not update
        and not isinstance(client, FileClient)
        and not glob.has_magic(uri)
        and not uri.endswith("/")
    ):
        _, url_path = Client.parse_url(uri)
        eff_versions = versions or not hasattr(client.fs, "version_aware")
        cand = parse_listing_uri(uri, versions=eff_versions)
        all_listings = list(catalog.listings())
        warm = [
            ls
            for ls in all_listings
            if not ls.is_expired
            and ls.finished_at is not None
            and (ls.num_objects or 0) > 0
        ]
        if url_path == "":
            if any(ls.name == cand[0] for ls in warm):
                described = cand
        else:
            parents = [ls for ls in warm if ls.name != cand[0] and ls.contains(cand[0])]
            if parents:
                newest_parent = max(
                    parents, key=lambda ls: ls.finished_at or ls.created_at
                )
                if _warm_parent_listing_confirms_prefix(
                    catalog, newest_parent, url_path
                ):
                    described = cand

    if described is None:
        # we don't want to use cached dataset (e.g. for a single file listing)
        described = describe_listing(client, uri, versions)
        if described is None:
            _, path = Client.parse_url(uri)
            return None, uri, path, False

    ds_name, list_uri, list_path = described
    listing = None
    listings = [
        ls
        for ls in (all_listings if all_listings is not None else catalog.listings())
        if not ls.is_expired and ls.contains(ds_name)
    ]

    # if no need to update - choosing the most recent one;
    # otherwise, we'll using the exact original `ds_name`` in this case:
    # - if a "bigger" listing exists, we don't want to update it, it's better
    #   to create a new "smaller" one on "update=True"
    # - if an exact listing exists it will have the same name as `ds_name`
    #   anyway below
    if listings and not update:
        listing = max(listings, key=lambda ls: ls.finished_at or ls.created_at)

    # `list_path` filters the listing's rows, so it has to be written the way
    # those rows store their paths - and that differs by backend. Cloud rows
    # keep the full bucket-relative key even when the listing covers only a
    # prefix (a listing of "droid/" stores "droid/a.txt"), and `list_path` is
    # bucket-relative too, so the two line up whichever listing is reused.
    # Local rows drop the listed directory instead (a listing of "/a/b/" stores
    # "c.txt") and `list_path` comes back empty, so reusing a listing rooted
    # higher up would filter by nothing and match everything in it. Rebuild the
    # missing prefix from the two names, which both spell out the full URI:
    #   lst__file:///a/b/c/  minus  lst__file:///a/  ->  b/c/
    if isinstance(client, FileClient) and listing and listing.name != ds_name:
        # names are sanitized (`.` -> `_x2e` etc), so decode back into a path
        relpath = _desanitize_ds_name(ds_name.removeprefix(listing.name)).strip("/")
        list_path = f"{relpath}/{list_path}"

    ds_name = listing.name if listing else ds_name
    return ds_name, list_uri, list_path, bool(listing)


def select_listing(
    uri: str | os.PathLike[str],
    session: "Session",
    client_config: dict,
    prepared: dict[str, str],
    *,
    update: bool = False,
    versions: bool = True,
    delta: bool = False,
) -> tuple[str | None, str, str, bool]:
    """Return the dataset that lists ``uri``, its listing URI and listing path, as
    `get_listing` does, and whether that dataset lives only in this session.

    In Studio a local directory is listed here into a session temp dataset, since
    the job's files exist only in its own worker. ``prepared`` maps a listing URI
    to the dataset that lists it in this operation, so the directory is listed once.
    A ``delta`` read needs a saved listing and raises for such a directory.
    """
    from datachain.client.local import FileClient
    from datachain.lib.dc.utils import is_studio

    if not is_studio() or not issubclass(Client.get_implementation(uri), FileClient):
        name, list_uri, list_path, _ = get_listing(
            uri, session, update=update, versions=versions
        )
        return name, list_uri, list_path, False

    uri = os.fspath(uri)
    client = Client.get_client(uri, session.catalog.cache, **client_config)
    described = describe_listing(client, uri, versions)
    if described is None:
        return None, uri, Client.parse_url(uri)[1], False

    if delta:
        raise ValueError(
            "delta needs a saved listing, and Studio keeps none for local paths"
        )

    _, list_uri, list_path = described
    if list_uri not in prepared:
        name = session.generate_temp_dataset_name()
        write_listing(list_uri, name, session, client_config)
        prepared[list_uri] = name
    return prepared[list_uri], list_uri, list_path, True


def ensure_listing(
    name: str,
    catalog: "Catalog",
    write: "ListingWrite | Callable | None",
    *,
    update: bool = False,
) -> "DatasetRecord":
    """Create or refresh the selected snapshot only when needed."""
    if dataset := cached_listing(name, catalog, update=update):
        return dataset
    assert write is not None
    return write() or catalog.get_dataset(name, versions=None, include_incomplete=False)


def cached_listing(
    name: str, catalog: "Catalog", *, update: bool
) -> "DatasetRecord | None":
    if not update:
        try:
            dataset = catalog.get_dataset(name, versions=None, include_incomplete=False)
        except DatasetNotFoundError:
            return None
        if not listing_dataset_expired(dataset):
            return dataset
    return None


def rows_digest(rows: Iterable[tuple], with_etag: bool) -> int:
    """The order-independent sum of a 128-bit hash per ``FileRow`` row: its
    source, path, version id (or, without one, its etag and ``last_modified``
    in microseconds), size, whether it is the latest version, MD5 when
    available, and its etag when ``with_etag``."""
    total = 0
    for source, path, size, version, etag, is_latest, modified, _, md5, deleted in rows:
        if not version:
            zero = NAIVE_TIME_ZERO if modified.tzinfo is None else TIME_ZERO
            version = f"{etag}\0{(modified - zero) // timedelta.resolution}"
        elif version == "null":
            identity = str(modified) if deleted else etag
            version = f"null\0{identity}"
        key = f"{source}\0{path}\0{version}\0{size}\0{is_latest:d}"
        if deleted:
            key += "\0d"
        if md5:
            key += f"\0{md5}"
        if with_etag:
            key += f"\0{etag}"
        digest = blake2b(key.encode(errors="surrogatepass"), digest_size=16)
        total += int.from_bytes(digest.digest())
    return total


class StoredPage:
    """A page of listing rows in the warehouse's stored form, and their
    ``rows_digest``: made where the page was parsed, inserted as it is."""

    def __init__(self, rows: list[tuple], digest: int) -> None:
        self._rows: list[tuple] | bytes = rows
        self.digest = digest
        self.size = len(rows)

    @property
    def rows(self) -> list[tuple]:
        if isinstance(rows := self._rows, bytes):
            self._rows = rows = pickle.loads(rows)  # noqa: S301
        return rows

    def __len__(self) -> int:
        return self.size

    def __getstate__(self) -> tuple[bytes, int, int]:
        return pickle.dumps(self.rows, protocol=5), self.digest, self.size

    def __setstate__(self, state: tuple[bytes, int, int]) -> None:
        self._rows, self.digest, self.size = state


@dataclass(frozen=True)
class PageEncoder:
    """``FileRow`` rows to a ``StoredPage``; listing children run it."""

    codec: "RowCodec"
    with_etag: bool
    keep: "RowFilter | None" = None  # the rows to store; all of them if None

    def __call__(self, rows: Sequence[tuple]) -> StoredPage:
        if self.keep is not None:
            rows = [*filter(self.keep.matcher(), rows)]
        stored = list(map(self.codec.encode, rows))
        return StoredPage(stored, rows_digest(rows, self.with_etag))


@dataclass(frozen=True)
class ListingWrite:
    """A listing to store: of the prefix ``uri`` as ``name``, all of its rows or
    those that ``keep`` passes, of a filtered listing."""

    uri: str
    name: str
    session: "Session"
    config: dict
    keep: "RowFilter | None" = None

    def __call__(self) -> "DatasetRecord | None":
        return write_listing(self.uri, self.name, self.session, self.config, self.keep)


def write_listing(
    uri: str,
    ds_name: str,
    session: "Session",
    client_config: dict,
    keep: "RowFilter | None" = None,
) -> "DatasetRecord | None":
    """Store the prefix as a snapshot, renewing the TTL if its content is unchanged."""
    client = Client.get_client(uri, session.catalog.cache, **client_config)
    scan_state = ScanState()
    with _listing_writer(
        uri, ds_name, session, keep, client=client, scan_state=scan_state
    ) as (encode, insert, result):
        with safe_closing(
            list_pages(
                uri,
                session.catalog.cache,
                client_config,
                encode,
                client=client,
                scan_state=scan_state,
            )
        ) as pages:
            insert(pages)
    return result()


def write_listings(
    writes: Sequence[ListingWrite],
) -> Iterator[tuple[ListingWrite, "DatasetRecord | None"]]:
    if len(writes) < 2:
        for write in writes:
            yield write, write()
        return

    clients = ListingClients()
    encoders: dict[tuple[int, bool], PageEncoder] = {}
    writers = min(len(writes), MAX_CONCURRENT_SCANS)
    sinks = {}
    with ExitStack() as stack:

        def streams():
            for index, write in enumerate(writes):
                warehouse = write.session.catalog.warehouse
                with_etag = not Client.get_implementation(
                    write.uri
                ).PINNED_VERSION_IS_IMMUTABLE
                enc_key = (id(warehouse), with_etag)
                if (encode := encoders.get(enc_key)) is None:
                    columns = warehouse.dataset_row_cls.listing_columns()
                    encode = encoders[enc_key] = PageEncoder(
                        warehouse.row_codec(columns), with_etag
                    )
                client = clients.get(
                    write.uri, write.session.catalog.cache, write.config, encode=encode
                )
                scan_state = ScanState()
                reservation = stack.enter_context(ExitStack())
                encode, insert, result = reservation.enter_context(
                    _listing_writer(
                        write.uri,
                        write.name,
                        write.session,
                        write.keep,
                        writers,
                        client=client,
                        encode=encode,
                        scan_state=scan_state,
                    )
                )
                sinks[index] = reservation, encode, insert, result
                yield scan_pages(
                    client,
                    write.uri,
                    encode=encode,
                    queue_size=2,
                    scan_state=scan_state,
                )

        with safe_closing(list_many_pages(streams(), emit_end=True)) as pages:
            for index, page in pages:
                reservation, encode, insert, result = sinks[index]
                if page is not None:
                    insert((listing_page(page, encode),))
                    continue
                reservation.close()
                del sinks[index]
                yield writes[index], result()


def _listing_to_read(
    node: "DatasetQuery", keep: "RowFilter | None"
) -> "tuple[str, RowFilter | None] | None":
    """The listing to move to: the whole one, or the one that holds the
    rows ``keep`` passes when no whole one is there to reuse. None to stay."""
    name, step = node.list_ds_name, node.starting_step
    if not name or (step and step.dataset.name == name):
        return None
    pinned = node.listing_keep
    if step and keep and pinned and {*pinned.conditions} <= {*keep.conditions}:
        # stays on its filtered listing: a save hashes and reads one listing
        return None
    if (
        keep
        and isinstance(node.listing_fn, ListingWrite)
        and name not in node.listing_ds
        and not cached_listing(name, node.catalog, update=node.update)
    ):
        filtered = filtered_listing_name(name, keep)
        if node.catalog.warehouse.fits_dataset_name(filtered):
            return filtered, keep
    return name, None


def resolve_listings(
    leaves: Iterable[tuple["DatasetQuery", "RowFilter | None"]],
) -> None:
    """Resolve query leaves once per snapshot before compiling their SQL."""
    waiting: dict[tuple[int, str], list[DatasetQuery]] = {}
    writes: list[ListingWrite] = []
    write_index: dict[tuple[int, str], int] = {}
    for node, keep in leaves:
        if (listing := _listing_to_read(node, keep)) is None:
            node._check_complete_listing()
            continue
        name, keep = listing
        key = (id(node.catalog.metastore), name)
        known, write = node.listing_ds.get(name), node.listing_fn
        if not known and key in waiting and isinstance(write, ListingWrite):
            waiting[key].append(node)
            if node.require_complete_listing:
                writes[write_index[key]] = replace(write, name=name, keep=keep)
            continue
        if known or not isinstance(write, ListingWrite):
            node._read_listing(
                known or ensure_listing(name, node.catalog, write, update=node.update),
                keep,
            )
        elif cached := cached_listing(name, node.catalog, update=node.update):
            node._read_listing(cached, keep)
        else:
            waiting[key] = [node]
            write_index[key] = len(writes)
            writes.append(replace(write, name=name, keep=keep))

    with safe_closing(write_listings(writes)) as results:
        for write, result in results:
            catalog = write.session.catalog
            dataset = result or catalog.get_dataset(
                write.name, versions=None, include_incomplete=False
            )
            for node in waiting[id(catalog.metastore), write.name]:
                node._read_listing(dataset, write.keep)


@contextmanager
def _listing_batches(warehouse, table, columns, writers):
    names = [c.name for c in columns]
    store = functools.partial(warehouse.insert_stored_rows, table, names)
    if not writers:
        yield lambda rows: store(rows, LISTING_BATCH_SIZE)
        return

    size = min(LISTING_BATCH_SIZE, max(10_000, LISTING_BATCH_SIZE // writers))
    names.append("sys__id")
    block: list[tuple] = []
    next_id = itertools.count(1)

    def insert(rows):
        for row in rows:
            block.append((*row, next(next_id)))
            if len(block) == size:
                store(block, size)
                block.clear()

    yield insert
    if block:
        store(block, size)


def _listing_encoder(
    uri: str, warehouse, columns, keep: "RowFilter | None" = None
) -> PageEncoder:
    with_etag = not Client.get_implementation(uri).PINNED_VERSION_IS_IMMUTABLE
    return PageEncoder(warehouse.row_codec(columns), with_etag, keep)


def _scan_versions_complete(
    client: "Client | None", scan_state: "ScanState | None"
) -> bool:
    if scan_state is not None and scan_state.versions_complete is not None:
        return scan_state.versions_complete
    return bool(getattr(client, "_versions_complete", False))


@contextmanager
def _listing_writer(
    uri: str,
    ds_name: str,
    session: "Session",
    keep: "RowFilter | None" = None,
    writers: int = 0,
    *,
    client: "Client | None" = None,
    encode: "PageEncoder | None" = None,
    scan_state: "ScanState | None" = None,
):
    from datachain import semver
    from datachain.data_storage.metastore import LISTING_GC_MIN_AGE_SECONDS
    from datachain.dataset import DEFAULT_DATASET_VERSION, DatasetStatus
    from datachain.lib.signal_schema import SignalSchema

    catalog = session.catalog
    metastore, warehouse = catalog.metastore, catalog.warehouse
    project = metastore.get_project(
        metastore.listing_project_name, metastore.system_namespace_name, create=True
    )
    columns = warehouse.dataset_row_cls.listing_columns()
    encode = (
        replace(encode, keep=keep)
        if encode is not None
        else _listing_encoder(uri, warehouse, columns, keep)
    )
    job = session.get_job()
    job_id = job.id if job else None
    touched = time.monotonic()
    dataset = catalog.create_dataset(
        ds_name,
        project,
        columns=columns,
        feature_schema=SignalSchema({"file": File}).serialize(),
        listing=True,
        update_version="major",
        description=keep.describe() if keep else None,
        job_id=job_id,
        query_script=job.query if job else "",
    )
    version = dataset.versions[0].version
    count = total = 0

    def rows(pages: Iterable[StoredPage]) -> Iterator[tuple]:
        nonlocal count, total, touched
        for page in pages:
            count += len(page)
            total += page.digest
            yield from page.rows
            if time.monotonic() - touched > RESERVATION_TOUCH_INTERVAL:
                if (
                    metastore.update_dataset_version(
                        dataset,
                        version,
                        expected_status=DatasetStatus.CREATED,
                        expected_job_id=job_id,
                        created_at=datetime.now(UTC),
                    )
                    is None
                ):
                    raise ConcurrentDatasetModificationError(
                        f"Listing {dataset.name}@{version} was removed while running"
                    )
                touched = time.monotonic()

    table = None
    try:
        table_name = warehouse.dataset_table_name(dataset, version)
        table = warehouse.create_dataset_rows_table(
            f"{table_name}__{dataset.versions[0].uuid[:8]}", columns=columns
        )
        result = None
        try:
            with _listing_batches(warehouse, table, columns, writers) as insert:
                yield encode, lambda pages: insert(rows(pages)), lambda: result
        except Exception as e:
            if not warehouse.has_table(table.name):
                raise ConcurrentDatasetModificationError(
                    f"Listing {dataset.name}@{version} was removed while running"
                ) from e
            raise
        content_hash = _listing_content_hash(
            count, total, _scan_versions_complete(client, scan_state)
        )
        latest = _latest_version(catalog, ds_name, project)
        if latest:
            prev_ds, prev_ver = latest
            ver_val = dataset.versions[0].version_value
            fence = (
                max(prev_ver.version_value, semver.value(prev_ver.sources))
                if prev_ver.sources
                else prev_ver.version_value
            )
            older_publishing = any(
                prev_ver.version_value < v.version_value < ver_val
                and v.status == DatasetStatus.CREATED
                and v.content_hash is not None
                for v in prev_ds.all_versions
            )
            same_rows = (prev_ver.content_hash or "").removesuffix(
                VERSIONS_COMPLETE
            ) == content_hash.removesuffix(VERSIONS_COMPLETE)
            can_renew = not is_filtered_listing(ds_name) or (
                prev_ver.finished_at is not None
                and prev_ver.finished_at
                > datetime.now(UTC) - timedelta(seconds=LISTING_GC_MIN_AGE_SECONDS / 2)
            )
            if (
                fence > ver_val
                or (
                    same_rows
                    and not older_publishing
                    and can_renew
                    and metastore.update_dataset_version(
                        prev_ds,
                        prev_ver.version,
                        expected_status=DatasetStatus.COMPLETE,
                        finished_at=datetime.now(UTC),
                        sources=version,
                        content_hash=content_hash,
                    )
                    is not None
                )
            ) and catalog.release_reservation(dataset, version, job_id):
                return
        if (
            metastore.update_dataset_version(
                dataset,
                version,
                expected_status=DatasetStatus.CREATED,
                expected_job_id=job_id,
                content_hash=content_hash,
            )
            is None
        ):
            raise ConcurrentDatasetModificationError(
                f"Could not save {dataset.name}@{version}: "
                "the version was removed or modified before save completed."
            )
        warehouse.rename_table(table, table_name)
        completed = catalog.complete_dataset_version(
            dataset, version, expected_job_id=job_id
        )
        if version == DEFAULT_DATASET_VERSION:
            result = completed
    except BaseException:
        with suppress(Exception):
            catalog.release_reservation(dataset, version, job_id)
        raise
    finally:
        if table is not None:
            warehouse.drop_table(table, if_exists=True)


def _listing_content_hash(count: int, total: int, versions_complete: bool) -> str:
    digest = f"{LISTING_DIGEST}:{count}:{total % (1 << 128):032x}"
    if versions_complete:
        return f"{digest}{VERSIONS_COMPLETE}"
    return digest


def _latest_version(
    catalog: "Catalog", name: str, project: "Project"
) -> "tuple[DatasetRecord, DatasetVersion] | None":
    """The listing ``name`` and its latest complete version, if it has one."""
    try:
        dataset = catalog.get_dataset(
            name,
            namespace_name=project.namespace.name,
            project_name=project.name,
            versions=None,
        )
    except DatasetNotFoundError:
        return None
    version = dataset.latest_complete_version
    return (dataset, dataset.get_version(version)) if version else None
