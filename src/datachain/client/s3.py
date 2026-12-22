import asyncio
import contextlib
import heapq
import logging
import os
import re
import threading
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from urllib.parse import unquote_plus
from xml.etree.ElementTree import Element, ParseError, fromstring

from aiobotocore.parsers import AioResponseParserFactory, AioRestXMLParser
from aiobotocore.session import AioSession
from botocore import handlers
from botocore.configprovider import ConstantProvider
from botocore.exceptions import ClientError, NoCredentialsError, ProfileNotFound
from botocore.model import Shape
from botocore.session import Session
from botocore.utils import parse_timestamp
from fsspec.asyn import mirror_sync_methods, sync_wrapper
from fsspec.config import apply_config
from fsspec.spec import _Cached
from fsspec.utils import tokenize
from s3fs import S3FileSystem
from s3fs.core import _coalesce_version_id, _error_wrapper, version_id_kw

from datachain.lib.file import File, FileRow, as_file_row

from .fsspec import (
    _SCAN_UNVERSIONED,
    BucketStatus,
    RangeListedClient,
    _parse_bool_option,
)
from .ranges import PROCESS_LIST_WORKERS, Keep, Page

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from datachain.client.writeconfig import WriteConfig

logger = logging.getLogger("datachain")

_CREDENTIAL_CHECKS: dict[tuple, tuple[float, bool]] = {}
_BUCKET_VERSIONING_UNSET = object()


_PROFILE_CREDENTIAL_KEYS = frozenset(
    {
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "role_arn",
        "source_profile",
        "web_identity_token_file",
        "credential_process",
        "credential_source",
        "sso_session",
        "sso_start_url",
        "sso_account_id",
        "sso_role_name",
        "login_session",
    }
)


def _profile_has_credentials(profile: str) -> bool:
    try:
        scoped = Session(profile=profile).get_scoped_config()
    except ProfileNotFound:
        return True
    return any(
        scoped.get(key) not in (None, "") for key in _PROFILE_CREDENTIAL_KEYS
    ) or any(k.startswith("sso_") and v not in (None, "") for k, v in scoped.items())


def _has_explicit_credentials(kwargs: dict[str, Any]) -> bool:
    client_kwargs = kwargs.get("client_kwargs") or {}
    return any(
        kwargs.get(key) is not None for key in ClientS3.CREDENTIAL_KEYS - {"profile"}
    ) or any(
        client_kwargs.get(key) is not None
        for key in (
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
        )
    )


def _credential_key(kwargs: dict[str, Any]) -> tuple:
    env = frozenset(
        (k, v)
        for k, v in os.environ.items()
        if k.startswith("AWS_") or k == "BOTO_CONFIG"
    )
    files = []
    for path in (
        os.environ.get("AWS_CONFIG_FILE", "~/.aws/config"),
        os.environ.get("AWS_SHARED_CREDENTIALS_FILE", "~/.aws/credentials"),
        os.environ.get("BOTO_CONFIG", "~/.boto"),
    ):
        path = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
        try:
            stat = os.stat(path)
        except OSError:
            stamp = None
        else:
            stamp = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        files.append((path, stamp))
    return kwargs.get("profile"), env, tuple(files)


def _has_credentials(kwargs: dict[str, Any]) -> bool:
    return _has_explicit_credentials(kwargs) or _finds_credentials(
        *_credential_key(kwargs)
    )


def _finds_credentials(profile: str | None, env: frozenset, files: tuple) -> bool:
    key = profile, env, files
    if key in _CREDENTIAL_CHECKS:
        checked, found = _CREDENTIAL_CHECKS[key]
        if found or monotonic() - checked < 60:
            return found
    found = Session(profile=profile).get_credentials() is not None
    if len(_CREDENTIAL_CHECKS) >= 16:
        _CREDENTIAL_CHECKS.pop(next(iter(_CREDENTIAL_CHECKS), ()), None)
    _CREDENTIAL_CHECKS[key] = monotonic(), found
    return found


def _head_bucket(fs: S3FileSystem, name: str) -> tuple[int, str | None]:
    try:
        meta = fs.call_s3("head_bucket", Bucket=name)["ResponseMetadata"]
    except OSError as e:
        if not isinstance(e.__cause__, ClientError):
            raise
        meta = e.__cause__.response["ResponseMetadata"]
        status = meta["HTTPStatusCode"]
        # R2 refuses anonymous requests with 400; other service errors must
        # keep their original exception, including authenticated 400 and 429.
        if status == 301:
            raise e.__cause__ from None
        if status not in (401, 403, 404) and not (status == 400 and fs.anon):
            raise
    headers = meta.get("HTTPHeaders", {})
    return meta["HTTPStatusCode"], headers.get("x-amz-bucket-region")


def _denied_or_unsupported(e: ClientError) -> bool:
    return e.response.get("Error", {}).get("Code") in ("AccessDenied", "NotImplemented")


def _parse_timestamp(value: Any) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):  # header dates and epoch seconds
        return parse_timestamp(value)


_LISTINGS = ("ListObjectsV2Output", "ListObjectVersionsOutput")
_SCALARS: dict[str, Callable[[str], Any]] = {
    "integer": int,
    "long": int,
    "boolean": lambda text: text == "true",
    "timestamp": _parse_timestamp,
}
Fields = dict[str, tuple[str, Callable[[Element], Any], bool]]
_FIELDS: dict[tuple[str, str], Fields] = {}  # every client builds its own shapes


def _fields(shape: Shape, ns: str) -> Fields:
    """Readers of a structure's child elements by tag, in namespace ``ns``."""
    if (shape.name, ns) not in _FIELDS:
        _FIELDS[shape.name, ns] = {
            ns + member.serialization.get("name", name): (
                name,
                _reader(member.member if member.type_name == "list" else member, ns),
                member.type_name == "list",
            )
            for name, member in shape.members.items()
        }
    return _FIELDS[shape.name, ns]


def _reader(shape: Shape, ns: str) -> Callable[[Element], Any]:
    if shape.type_name == "structure":
        return lambda node: _read(node, _fields(shape, ns))
    convert = _SCALARS.get(shape.type_name, str)
    return lambda node: convert(node.text or "")


def _read(node: Iterable[Element], fields: Fields) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for child in node:
        if field := fields.get(child.tag):
            key, read, repeated = field
            if repeated:
                out.setdefault(key, []).append(read(child))
            else:
                out[key] = read(child)
    return out


# Patterns read a page as S3 writes it (#2196); ElementTree reads any other page.
# Botocore asks for URL-encoded keys, so a page holds no control characters.
_DECLARATION = b'<?xml version="1.0" encoding="UTF-8"?>'
_ROOT = re.compile(r"\s*<List(?:Bucket|Versions)Result[\s>]")
_ODD = ((b"!", b"<!"), (b"?", b"<?"), (b"]", b"]]>"))  # comment, instruction, CDATA
_ENTITY = re.compile(rb"&(?!(?:amp|lt|gt|quot|apos|#34|#39);)")  # any other
_INVALID_XML_TEXT = re.compile(r"[\x00-\x08\x0b-\x1f\ufffe\uffff]")
# "&amp;" last: "&amp;lt;" is "&lt;"
_ENTITIES = {
    "&lt;": "<",
    "&gt;": ">",
    "&#34;": '"',
    "&apos;": "'",
    "&#39;": "'",
    "&amp;": "&",
}
_TEXT = "([^<]*)"


def _tag(name: str, content: str = "[^<&]*") -> str:
    return rf"(?:<{name}>{content}</{name}>|<{name}[ \t\r\n]*/>)"


_CHECKSUMS = rf"{_tag('ChecksumAlgorithm')}|{_tag('ChecksumType')}"
_SUMS = rf"(?:{_CHECKSUMS})*+"
_OWNER = _tag("Owner", rf"(?:{_tag('ID')}|{_tag('DisplayName')})*+")
_REST = rf"(?:{_tag('StorageClass')}|{_CHECKSUMS}|{_OWNER})*+"
_OBJECT = (
    rf"<LastModified>{_TEXT}</LastModified><ETag>{_TEXT}</ETag>{_SUMS}"
    rf"<Size>(\d+)</Size>{_REST}"
)
_FOLDER = rf"<CommonPrefixes><Prefix>{_TEXT}</Prefix></CommonPrefixes>"
# groups: key, version, latest, modified, etag, size | marker: key, ver, date | folder
_CONTENTS = rf"<Contents><Key>{_TEXT}</Key>()(){_OBJECT}</Contents>()()()|{_FOLDER}"
_VERSIONS = (
    rf"<Version><Key>{_TEXT}</Key><VersionId>{_TEXT}</VersionId>"
    rf"<IsLatest>(true|false)</IsLatest>{_OBJECT}</Version>"
    rf"|<DeleteMarker><Key>{_TEXT}</Key>{_tag('VersionId', _TEXT)}"
    rf"<IsLatest>(?:true|false)</IsLatest><LastModified>{_TEXT}</LastModified>"
    rf"{_REST}</DeleteMarker>|{_FOLDER}"
)
_ENTRIES = {False: re.compile(_CONTENTS), True: re.compile(_VERSIONS)}
_FIRST = re.compile(r"<(?:Contents|Version|DeleteMarker|CommonPrefixes)[\s/>]")
_ENTRY_TAGS = frozenset({"Contents", "Version", "DeleteMarker", "CommonPrefixes"})
_MARK = "<_entries/>"  # where the entries were, to check they are the root's


def _unescape(text: str) -> str:
    if "&" in text:
        text = text.replace("&quot;", '"')  # in every ETag
        if "&" in text:
            for entity, char in _ENTITIES.items():
                text = text.replace(entity, char)
    return text


def _plain_text(body: bytes) -> str | None:
    """The page as text, when it holds nothing the patterns do not read."""
    if body.startswith(b"<?xml"):
        if body[: len(_DECLARATION)] not in (
            _DECLARATION,
            _DECLARATION.replace(b"UTF-8", b"utf-8"),
        ):
            return None
        body = body[len(_DECLARATION) :].removeprefix(b"\n")
    if any(b in body and odd in body for b, odd in _ODD) or _ENTITY.search(body):
        return None
    try:
        text = body.decode()
    except UnicodeDecodeError:
        return None
    if not text.isprintable() and _INVALID_XML_TEXT.search(text):
        return None
    return text if _ROOT.match(text) else None


def _split_page(body: bytes, versions: bool) -> tuple[list[Element], str, list] | None:
    """The root's children but entries, its namespace, and the fields of every
    entry, of a page as S3 writes it: all entries one after another, each with
    its fields in S3's order. ``None`` for any other page."""
    if (text := _plain_text(body)) is None:
        return None
    entries = []
    if first := _FIRST.search(text):
        pos, match = first.start(), _ENTRIES[versions].match
        while entry := match(text, pos):  # one after another, from the first
            entries.append(entry.groups())
            pos = entry.end()
        if _FIRST.search(text, pos):
            return None  # an entry the patterns don't read
        text = text[: first.start()] + _MARK + text[pos:]
    try:
        root = fromstring(text)  # noqa: S314
    except ParseError:
        return None
    ns = root.tag[: root.tag.find("}") + 1]
    others = [c for c in root if c.tag != f"{ns}_entries"]
    if (first and len(others) == len(root)) or any(
        c.tag[len(ns) :] in _ENTRY_TAGS for c in others
    ):
        return None  # entries inside another element, or ones not read
    return others, ns, entries


# While ClientS3._list_page waits for a page, the source its rows are listed from
_ROWS_OF: ContextVar[str | None] = ContextVar("_ROWS_OF", default=None)
# The object whose GetObject asks for no checksum of its response while it is set:
# botocore can't parse an error response that carries the checksum headers it
# was asked for
_NO_CHECKSUM: ContextVar[dict[str, str] | None] = ContextVar(
    "_NO_CHECKSUM", default=None
)


def _decode_url(text: str) -> str:
    return unquote_plus(text) if ("%" in text or "+" in text) else text


def _rows_page(body: bytes, shape: Shape, source: str) -> dict[str, Any] | None:
    """A page read by the patterns, its objects as ``FileRows``; None when
    ElementTree must read it, also when a field does not convert."""
    versions = shape.name == "ListObjectVersionsOutput"
    if (split := _split_page(body, versions)) is None:
        return None
    others, ns, entries = split
    page = _read(others, _fields(shape, ns))
    # botocore decodes CommonPrefixes; we decode FileRows here
    decode = _decode_url if page.get("EncodingType") == "url" else str
    rows, folders = [], []
    try:
        for entry in entries:
            key, version, latest, modified, etag, size, *marker, folder = entry
            if size:
                is_latest = latest != "false"
                version = _unescape(version)
                if is_latest:
                    version = ClientS3.clean_s3_version(version)
                when = _parse_timestamp(_unescape(modified))
                etag = _unescape(etag).strip('"')
                row = source, decode(_unescape(key)), int(size), version, etag
                rows.append(as_file_row((*row, is_latest, when, None, "", False)))
            elif folder is None:
                m_key, m_version, m_modified = marker
                when = _parse_timestamp(_unescape(m_modified))
                m_key = decode(_unescape(m_key))
                m_version = _unescape(m_version or "")
                rows.append(
                    as_file_row(
                        (source, m_key, 0, m_version, "", False, when, None, "", True)
                    )
                )
            else:
                folders.append({"Prefix": _unescape(folder)})
    except ValueError:
        return None
    return page | {
        "FileRows": rows,
        "CommonPrefixes": folders,
    }


class _ListingParser(AioRestXMLParser):
    """Reads listing pages straight from the XML, without botocore's model walk,
    with the patterns when it can (``_rows_page``). A page that does not parse,
    or holds an error, is a 500 that botocore retries."""

    def _do_parse(self, response, shape):
        if getattr(shape, "name", "") not in _LISTINGS or not response["body"]:
            return super()._do_parse(response, shape)
        source = _ROWS_OF.get()
        page = _rows_page(response["body"], shape, source) if source else None
        if page is None:
            try:
                root = fromstring(response["body"])  # noqa: S314
                ns = root.tag[: root.tag.find("}") + 1]  # the page's namespace, or ""
            except ParseError:
                root, ns = None, ""
            if root is None or root.tag == f"{ns}Error":
                response["status_code"] = 500
                return self._do_error_parse(response, shape)
            page = _read(root, _fields(shape, ns))
        parsed = {"ResponseMetadata": self._populate_response_metadata(response)}
        self._parse_non_payload_attrs(response, shape, shape.members, parsed)
        return parsed | page


class _ParserFactory(AioResponseParserFactory):
    def create_parser(self, protocol_name):
        if protocol_name == "rest-xml":
            return _ListingParser(**self._defaults)
        return super().create_parser(protocol_name)


def _handle_200_error(operation_model, response_dict, **kwargs) -> None:
    """botocore's 200-error check; a listing page is checked by its parser."""
    if getattr(operation_model.output_shape, "name", "") not in _LISTINGS:
        handlers._handle_200_error(operation_model, response_dict, **kwargs)


def _no_checksum_mode(params, model, **kwargs) -> None:
    checked = _NO_CHECKSUM.get()
    if checked and model.name == "GetObject" and checked.items() <= params.items():
        params.pop("ChecksumMode", None)


class _ListingSession(AioSession):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        factory = _ParserFactory()
        factory.set_parser_defaults(timestamp_parser=_parse_timestamp)
        self.register_component("response_parser_factory", factory)
        self.unregister("before-parse.s3.*", handlers._handle_200_error)
        self.register("before-parse.s3.*", _handle_200_error)
        # after the builtin handler of this event that sets ``ChecksumMode``
        self.register("before-parameter-build", _no_checksum_mode)


_TOP_CREDENTIAL_KEYS = ("key", "secret", "token", "username", "password")
_CLIENT_CREDENTIAL_KEYS = (
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
)


def _copy_nested_dicts(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy_nested_dicts(v) for k, v in value.items()}
    return value


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = _copy_nested_dicts(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = _copy_nested_dicts(v)
    return merged


def _strip_static_credentials(
    merged: dict[str, Any],
    *,
    keep_top: Iterable[str] = (),
    keep_client: Iterable[str] = (),
) -> None:
    keep_top_set = set(keep_top)
    keep_client_set = set(keep_client)
    for cred_key in _TOP_CREDENTIAL_KEYS:
        if cred_key not in keep_top_set:
            merged.pop(cred_key, None)
    merged_client = merged.get("client_kwargs")
    if isinstance(merged_client, dict):
        for cred_key in _CLIENT_CREDENTIAL_KEYS:
            if cred_key not in keep_client_set:
                merged_client.pop(cred_key, None)


def _reconcile_s3_credentials(merged: dict[str, Any], explicit: dict[str, Any]) -> None:
    if merged.get("anon") is True:
        _strip_static_credentials(merged)
        return

    explicit_client = explicit.get("client_kwargs")
    if not isinstance(explicit_client, dict):
        explicit_client = {}
    if _has_explicit_credentials(explicit):
        _strip_static_credentials(
            merged, keep_top=explicit, keep_client=explicit_client
        )
        return

    if explicit.get("profile") is not None:
        _strip_static_credentials(merged)
        return

    merged_client = merged.get("client_kwargs")
    for first, second in (("key", "username"), ("secret", "password")):
        if first in explicit and second not in explicit:
            merged.pop(second, None)
        elif second in explicit and first not in explicit:
            merged.pop(first, None)
    if isinstance(merged_client, dict):
        for top_keys, client_key in (
            (("key", "username"), "aws_access_key_id"),
            (("secret", "password"), "aws_secret_access_key"),
            (("token",), "aws_session_token"),
        ):
            if (
                any(k in explicit for k in top_keys)
                and client_key not in explicit_client
            ):
                merged_client.pop(client_key, None)
            elif (
                client_key in explicit_client
                and explicit_client[client_key] is None
                and not any(k in explicit for k in top_keys)
            ):
                for top_key in top_keys:
                    merged.pop(top_key, None)


def _dedupe_client_kwargs_credentials(kwargs: dict[str, Any]) -> None:
    if not isinstance(kwargs.get("client_kwargs"), dict):
        return
    client_kwargs = dict(kwargs["client_kwargs"])
    changed = False
    for top_keys, client_key in (
        (("key", "username"), "aws_access_key_id"),
        (("secret", "password"), "aws_secret_access_key"),
        (("token",), "aws_session_token"),
    ):
        if client_key not in client_kwargs:
            continue
        top_val = next((kwargs[k] for k in top_keys if kwargs.get(k) is not None), None)
        if top_val is not None:
            client_kwargs.pop(client_key)
            changed = True
    if changed:
        kwargs["client_kwargs"] = client_kwargs


def _merge_s3_config_kwargs(
    default_nested: dict[str, Any], explicit_nested: dict[str, Any]
) -> dict[str, Any]:
    default_retries = default_nested.get("retries")
    explicit_retries = explicit_nested.get("retries")
    if isinstance(default_retries, dict) and isinstance(explicit_retries, dict):
        default_nested = _copy_nested_dicts(default_nested)
        retries_base = default_nested["retries"]
        if (
            "max_attempts" in explicit_retries
            and "total_max_attempts" not in explicit_retries
        ):
            retries_base.pop("total_max_attempts", None)
        elif (
            "total_max_attempts" in explicit_retries
            and "max_attempts" not in explicit_retries
        ):
            retries_base.pop("max_attempts", None)
    return _deep_merge_dicts(default_nested, explicit_nested)


def _reconcile_s3_connection(merged: dict[str, Any], explicit: dict[str, Any]) -> None:
    explicit_client = explicit.get("client_kwargs")
    if not isinstance(explicit_client, dict):
        explicit_client = {}
    explicit_config = explicit.get("config_kwargs")
    if not isinstance(explicit_config, dict):
        explicit_config = {}
    merged_client = merged.get("client_kwargs")
    merged_config = merged.get("config_kwargs")

    if (
        explicit.get("endpoint_url") is not None
        and "endpoint_url" not in explicit_client
        and isinstance(merged_client, dict)
    ):
        merged_client.pop("endpoint_url", None)
    elif (
        explicit_client.get("endpoint_url") is not None
        and explicit.get("endpoint_url") is None
    ):
        merged.pop("endpoint_url", None)

    if (
        explicit_config.get("region_name") is not None
        and explicit_client.get("region_name") is None
        and isinstance(merged_client, dict)
    ):
        merged_client.pop("region_name", None)
    elif (
        explicit_client.get("region_name") is not None
        and explicit_config.get("region_name") is None
        and isinstance(merged_config, dict)
    ):
        merged_config.pop("region_name", None)

    if (
        explicit.get("use_ssl") is not None
        and "use_ssl" not in explicit_client
        and isinstance(merged_client, dict)
    ):
        merged_client.pop("use_ssl", None)
    elif "use_ssl" in explicit_client and explicit.get("use_ssl") is None:
        merged.pop("use_ssl", None)


class _S3Cached(_Cached):
    """Apply and normalize fsspec S3 config once before caching and storing options."""

    def _lookup_cached(self, token: Any) -> Any:
        check = getattr(self, "_check_instance_cache", None)
        if check is not None:
            return check(token)
        inst = self._cache.get(token)
        if inst is not None:
            self._latest = token
        return inst

    def __call__(self, *args, **kwargs):
        kwargs = ClientS3._apply_s3_config(kwargs)
        extra_tokens = tuple(
            getattr(self, attr, None)
            for attr in getattr(self, "_extra_tokenize_attributes", ())
        )
        strip_tokenize_options = {
            k: kwargs.pop(k)
            for k in getattr(self, "_strip_tokenize_options", ())
            if k in kwargs
        }
        pid = os.getpid()

        if getattr(self, "async_impl", False) and not kwargs.get("asynchronous", False):
            token = tokenize(self, pid, *args, *extra_tokens, **kwargs)
        else:
            token = tokenize(
                self, pid, threading.get_ident(), *args, *extra_tokens, **kwargs
            )
        skip = kwargs.pop("skip_instance_cache", False)
        lock = getattr(self, "_instantiation_lock", contextlib.nullcontext())

        if pid != getattr(self, "_pid", pid):
            with lock:
                if pid != getattr(self, "_pid", pid):
                    self._cache.clear()
                    self._pid = pid

        if not skip and self.cachable:
            inst = self._lookup_cached(token)
            if inst is not None:
                return inst

            with lock:
                inst = self._lookup_cached(token)
                if inst is not None:
                    return inst

        init_kwargs = _copy_nested_dicts(kwargs)
        obj = type.__call__(self, *args, **init_kwargs, **strip_tokenize_options)
        obj._fs_token_ = token
        obj.storage_args = args
        obj.storage_options = kwargs
        if obj.async_impl and obj.mirror_sync_methods:
            mirror_sync_methods(obj)

        if self.cachable and not skip:
            with lock:
                inst = self._lookup_cached(token)
                if inst is not None:
                    return inst

                self._latest = token
                self._cache[token] = obj
        return obj


class _ProbeS3FileSystem(S3FileSystem, metaclass=_S3Cached):
    """S3FileSystem with normalized config and default retry settings for probes."""


class _S3FileSystem(S3FileSystem, metaclass=_S3Cached):
    """Every session it makes parses listings with ``_ListingParser``."""

    def __init__(self, *args, credential_token=None, **kwargs):
        # The token partitions fsspec's instance cache when provider inputs change.
        self._credential_retry_at = 0.0
        super().__init__(*args, **kwargs)

    async def set_session(self, refresh=False, kwargs={}):  # noqa: B006
        mine = isinstance(self.session, _ListingSession)
        auto_anon = self.storage_options.get("anon") is None
        retry_credentials = False
        if (
            auto_anon
            and self._s3 is not None
            and self.anon
            and mine
            and monotonic() >= self._credential_retry_at
        ):
            checked, found = _CREDENTIAL_CHECKS.get(
                _credential_key(self.storage_options), (0.0, False)
            )
            self._credential_retry_at = checked + 60
            retry_credentials = found or monotonic() >= self._credential_retry_at
        if (self._s3 is None or refresh or retry_credentials) and auto_anon:
            was_anonymous = self.anon
            if self.session is None or mine:
                if refresh:
                    _CREDENTIAL_CHECKS.pop(_credential_key(self.storage_options), None)
                self.anon = not await asyncio.to_thread(
                    _has_credentials, self.storage_options
                )
                if self.anon:
                    checked, _ = _CREDENTIAL_CHECKS.get(
                        _credential_key(self.storage_options), (monotonic(), False)
                    )
                    self._credential_retry_at = checked + 60
            elif not _has_explicit_credentials(self.storage_options):
                self.anon = await self.session.get_credentials() is None
            refresh = refresh or (self._s3 is not None and was_anonymous != self.anon)
        if self.session is None or (refresh and mine):
            self.session = _ListingSession(**self.kwargs)
        store = self.session.get_component("config_store")
        for name, val in (("retry_mode", "adaptive"), ("max_attempts", 11)):
            store.get_config_provider(name).set_default_provider(ConstantProvider(val))
        self._session_is_owned = False  # s3fs keeps the session, even on refresh
        return await super().set_session(refresh, kwargs)

    _connect = set_session
    connect = sync_wrapper(set_session)


_CONDITIONS = {
    "ChecksumMode",
    "IfMatch",
    "IfNoneMatch",
    "IfModifiedSince",
    "IfUnmodifiedSince",
    "PartNumber",
    "Range",
    "VersionId",
}


class ClientS3(RangeListedClient):
    FS_CLASS = _S3FileSystem
    PREFIX = "s3://"
    LISTS_LEVELS = True
    NAMES_FOLDERS = True
    protocol = "s3"
    CREDENTIAL_KEYS = frozenset(
        {
            "key",
            "secret",
            "token",
            "aws_key",
            "aws_secret",
            "aws_token",
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
            "username",
            "password",
        }
    )
    _KEY_ALIASES = (
        ("aws_key", "key"),
        ("aws_secret", "secret"),
        ("aws_token", "token"),
        ("aws_access_key_id", "key"),
        ("aws_secret_access_key", "secret"),
        ("aws_session_token", "token"),
    )
    # A version id always names the same bytes, except "null". S3 gives that id to
    # objects written while versioning is off or suspended, and another write in
    # that state replaces them, so those files are checked by etag.
    PINNED_VERSION_IS_IMMUTABLE = True
    READS_CHECKED = True
    _declined_pages = 0  # pages in a row the patterns declined before reading one

    @classmethod
    def _apply_config(cls, client_config: dict[str, Any]) -> dict[str, Any]:
        return cls._apply_s3_config(client_config)

    @classmethod
    def has_explicit_credentials(cls, client_config: dict | None) -> bool:
        if client_config is None:
            return False
        if _has_explicit_credentials(client_config):
            return True
        if client_config.get("profile") is not None:
            return _profile_has_credentials(client_config["profile"])
        return False

    @staticmethod
    def _normalize_s3_kwargs(kwargs: dict) -> dict:
        for bool_key in ("anon", "use_ssl", "asynchronous"):
            if bool_key in kwargs:
                kwargs[bool_key] = _parse_bool_option(kwargs[bool_key], name=bool_key)
        if isinstance(kwargs.get("client_kwargs"), dict) and (
            "use_ssl" in kwargs["client_kwargs"]
        ):
            client_kwargs = dict(kwargs["client_kwargs"])
            client_kwargs["use_ssl"] = _parse_bool_option(
                client_kwargs["use_ssl"], name="use_ssl"
            )
            kwargs["client_kwargs"] = client_kwargs
        if "aws_endpoint_url" in kwargs:
            endpoint_url = kwargs.pop("aws_endpoint_url")
            if endpoint_url is not None and kwargs.get("endpoint_url") is None:
                client_kwargs = dict(kwargs.get("client_kwargs") or {})
                if client_kwargs.get("endpoint_url") is None:
                    client_kwargs["endpoint_url"] = endpoint_url
                    kwargs["client_kwargs"] = client_kwargs
        if kwargs.get("endpoint_url") is not None and isinstance(
            kwargs.get("client_kwargs"), dict
        ):
            client_kwargs = dict(kwargs["client_kwargs"])
            client_kwargs.pop("endpoint_url", None)
            kwargs["client_kwargs"] = client_kwargs
        for alias, name in ClientS3._KEY_ALIASES:
            if alias in kwargs:
                value = kwargs.pop(alias)
                if value is not None and kwargs.get(name) is None:
                    kwargs[name] = value
        _dedupe_client_kwargs_credentials(kwargs)
        if "region_name" in kwargs:
            region_name = kwargs.pop("region_name")
            if region_name is not None:
                config_kwargs = dict(kwargs.get("config_kwargs") or {})
                if config_kwargs.get("region_name") is None:
                    config_kwargs["region_name"] = region_name
                    kwargs["config_kwargs"] = config_kwargs
        return kwargs

    @classmethod
    def _apply_s3_config(cls, kwargs: dict) -> dict:
        defaults = cls._normalize_s3_kwargs(
            _copy_nested_dicts(apply_config(cls.FS_CLASS, {}))
        )
        explicit = cls._normalize_s3_kwargs(_copy_nested_dicts(dict(kwargs)))
        if "anon" not in explicit and (
            _has_explicit_credentials(explicit)
            or (
                explicit.get("profile") is not None
                and _profile_has_credentials(explicit["profile"])
            )
        ):
            defaults.pop("anon", None)
        merged = _copy_nested_dicts(defaults)
        for k, v in explicit.items():
            if k not in ("client_kwargs", "config_kwargs"):
                merged[k] = v

        for nested in ("client_kwargs", "config_kwargs"):
            default_nested = defaults.get(nested)
            explicit_nested = explicit.get(nested)
            if isinstance(default_nested, dict) and isinstance(explicit_nested, dict):
                merged[nested] = (
                    _merge_s3_config_kwargs(default_nested, explicit_nested)
                    if nested == "config_kwargs"
                    else _deep_merge_dicts(default_nested, explicit_nested)
                )
            elif isinstance(default_nested, dict) and explicit_nested is None:
                merged[nested] = _copy_nested_dicts(default_nested)
            elif isinstance(explicit_nested, dict):
                merged[nested] = _copy_nested_dicts(explicit_nested)
            elif nested in explicit:
                merged[nested] = explicit_nested

        _reconcile_s3_credentials(merged, explicit)
        _reconcile_s3_connection(merged, explicit)
        return merged

    @classmethod
    def create_fs(cls, **kwargs) -> S3FileSystem:
        kwargs = cls._apply_s3_config(kwargs)

        # We want to use newer v4 signature version since regions added after
        # 2014 are not going to support v2 which is the older one.
        # All regions support v4.
        kwargs["config_kwargs"] = {"signature_version": "s3v4"} | (
            kwargs.get("config_kwargs") or {}
        )
        kwargs["config_kwargs"].setdefault("max_pool_connections", PROCESS_LIST_WORKERS)

        # remove this `if` when https://github.com/fsspec/s3fs/pull/929 lands
        if not os.environ.get("AWS_REGION") and not os.environ.get("AWS_ENDPOINT_URL"):
            # caching bucket regions to use the right one in signed urls, otherwise
            # it tries to randomly guess and creates wrong signature
            kwargs.setdefault("cache_regions", True)

        if kwargs.get("anon") is None and not _has_explicit_credentials(kwargs):
            kwargs["credential_token"] = tokenize(_credential_key(kwargs))

        return cast("S3FileSystem", super().create_fs(**kwargs))

    @classmethod
    def bucket_status(cls, name: str, **kwargs) -> BucketStatus:
        raw_kwargs = {k: v for k, v in kwargs.items() if k != "anon"}
        not_found = BucketStatus(
            exists=False, access="denied", error=f"S3 bucket '{name}' not found"
        )
        # HeadBucket returns the region; do not discover it with another probe.
        probe_defaults = {
            "cache_regions": False,
            "skip_instance_cache": True,
            "asynchronous": False,
            "loop": None,
        }
        anon_kwargs = cls._apply_s3_config(raw_kwargs | {"anon": True}) | probe_defaults
        status, region = _head_bucket(_ProbeS3FileSystem(**anon_kwargs), name)
        if status == 200:
            return BucketStatus(exists=True, access="anonymous")
        if status == 404:
            return not_found

        auth_kwargs = (
            cls._apply_s3_config(raw_kwargs | {"anon": False}) | probe_defaults
        )
        if region:
            auth_kwargs["config_kwargs"] = {"region_name": region} | (
                auth_kwargs.get("config_kwargs") or {}
            )
        try:
            status, _ = _head_bucket(_ProbeS3FileSystem(**auth_kwargs), name)
        except NoCredentialsError:
            status = 403
        if status == 200:
            return BucketStatus(exists=True, access="authenticated")
        if status == 404:
            return not_found
        return BucketStatus(
            exists=True,
            access="denied",
            error=f"Access denied to S3 bucket '{name}'"
            " — check AWS credentials/permissions",
        )

    @staticmethod
    def _write_kwargs(cfg: "WriteConfig", *, streaming: bool) -> dict[str, Any]:
        # Both pipe_file and fs.open forward extra kwargs into
        # s3_additional_kwargs, which become boto3 put_object / multipart args.
        kw: dict[str, Any] = {}
        if cfg.content_type:
            kw["ContentType"] = cfg.content_type
        if cfg.content_disposition:
            kw["ContentDisposition"] = cfg.content_disposition
        if cfg.cache_control:
            kw["CacheControl"] = cfg.cache_control
        if cfg.content_encoding:
            kw["ContentEncoding"] = cfg.content_encoding
        if cfg.metadata:
            kw["Metadata"] = dict(cfg.metadata)
        kw.update(cfg.write_options or {})
        return kw

    def url(
        self,
        path: str,
        expires: int = 3600,
        version_id: str | None = None,
        **kwargs,
    ) -> str:
        """
        Generate a signed URL for the given path.
        """
        content_disposition = kwargs.pop("content_disposition", None)
        if content_disposition:
            kwargs["ResponseContentDisposition"] = content_disposition

        if version_id:
            # botocore expects VersionId for GetObject presign
            kwargs["VersionId"] = version_id

        return self.fs.sign(self.get_uri(path), expiration=expires, **kwargs)

    def _open_remote(self, file: File, block_size: int | None = None) -> BinaryIO:
        kwargs = self._block_size_kwargs(block_size)
        kwargs.setdefault("cache_type", self.fs.default_cache_type)
        return self._checked_file(file, **kwargs) or super()._open_remote(
            file, block_size
        )

    async def _checked_fetch(self, file: File, sized: bool):
        fs = self.fs
        pinned = self._is_pinned(file)
        # the listed etag is sent as ``IfMatch``: not one that is missing or weak
        if not pinned and not self._strong_etag(file):
            return None
        # a condition, range or checksum mode of the caller's is for s3fs requests
        conditions = _CONDITIONS & {*fs.s3_additional_kwargs, *fs.req_kw}
        if conditions or fs.local_expiry_check:
            return None
        if file.version and not fs.version_aware:
            return None
        if not isinstance(fs.session, _ListingSession | None):  # one of the caller's
            return None
        bucket, key, version = fs.split_path(file.get_fs_path())
        version = _coalesce_version_id(file.version or None, version)
        # the listed etag checks the responses for a file not pinned when opened
        if_match = {} if pinned else {"IfMatch": f'"{file.etag}"'}

        def request(found: str | None = None) -> dict[str, Any]:
            asked = version_id_kw(found or file.version or version)
            return {**fs.req_kw, **asked, **if_match}  # requester_pays

        async def fetch(start: int, end: int | None) -> bytes | None:
            span = {} if end is None else {"Range": f"bytes={start}-{end - 1}"}

            async def get() -> bytes | None:
                if start == end:  # no bytes to read, so no GET that can send them all
                    found = await self._head_unchanged(
                        file, sized, bucket, key, request()
                    )
                    self._read_on_from(file, sized, found)
                    return b""
                # every attempt of this call, and no request after it
                checked = {"Bucket": bucket, "Key": key}
                no_checksum = _NO_CHECKSUM.set(checked)
                try:
                    resp = await fs._call_s3(
                        "get_object", Bucket=bucket, Key=key, **request(), **span
                    )
                finally:
                    checked.clear()  # also for the tasks the call started
                    _NO_CHECKSUM.reset(no_checksum)
                read: Callable[[], Awaitable[bytes]] = resp["Body"].read
                found = resp.get("VersionId")
                try:
                    raw = resp.get("ETag", "")
                    strong = bool(raw.strip('"')) and not raw.startswith("W/")
                    etag = raw.strip('"') if strong else ""
                    # a HEAD checks a response of no strong etag, but not for a
                    # pinned file: a HEAD of its version can't tell where it's from
                    if not self._is_pinned(file) and not strong:

                        async def read_then_head() -> bytes:
                            # the HEAD needs the connection the body holds until
                            # it is read
                            body = await resp["Body"].read()
                            kwargs = request(found)
                            await self._head_unchanged(file, sized, bucket, key, kwargs)
                            return body

                        read, etag = read_then_head, file.etag
                    data = await self._checked_body(
                        file,
                        sized,
                        start,
                        end,
                        read,
                        resp["ResponseMetadata"]["HTTPStatusCode"],
                        resp.get("ContentRange"),
                        resp.get("ContentLength"),
                        etag,
                        found,
                    )
                finally:
                    resp["Body"].close()
                if data:
                    self._read_on_from(file, sized, found)
                return data

            try:
                return await _error_wrapper(get, retries=fs.retries)
            except OSError as e:
                response = getattr(e.__cause__, "response", None) or {}
                status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if status == 412 and if_match:
                    etag = self.format_etag(file.etag)
                    raise self._changed(file, f"etag was {etag}, now another") from e
                if status == 416:
                    raise self._past_the_end(file, start) from e
                raise

        return fetch

    def _read_on_from(self, file: File, sized: bool, found: str | None) -> None:
        # a stream reads on from the version its first response found; a "null"
        # version is still read by its id after an overwrite
        if sized and found and self.fs.version_aware and not file.version:
            file.version = found

    async def _head_unchanged(
        self, file: File, sized: bool, bucket: str, key: str, request: dict
    ) -> str | None:
        """The version a HEAD finds the file at, as listed."""
        # s3fs would answer out of the listings it keeps
        info = await self.fs._call_s3("head_object", Bucket=bucket, Key=key, **request)
        found, asked = info.get("VersionId"), request.get("VersionId")
        if found and asked and found != asked:
            raise OSError(
                f"{file.source}/{file.path}: unexpected response to a HEAD "
                f"(version {found!r})"
            )
        if "IfMatch" in request or (asked and not found):
            etag = info.get("ETag", "")
            self._check_etag(file, "" if etag.startswith("W/") else etag.strip('"'))
        if sized and (size := info.get("ContentLength")) != file.size:
            raise self._changed(file, f"size was {file.size}, now {size}")
        return found

    def _lists_in_key_order(self) -> bool:
        # directory buckets and R2 don't list keys in code point order
        s3 = self._fs and self._fs._s3  # a listing has made it
        endpoint = s3.meta.endpoint_url if s3 else ""
        return not (self.name.endswith("--x-s3") or "r2.cloudflarestorage" in endpoint)

    _bucket_versioning: bool | object | None = _BUCKET_VERSIONING_UNSET
    _bucket_versioning_task: asyncio.Task[bool | None] | None = None

    def _reset_scan_cache(self) -> None:
        self._bucket_versioning = _BUCKET_VERSIONING_UNSET
        if (task := self._bucket_versioning_task) is not None:
            self._bucket_versioning_task = None
            if not task.done():
                task.cancel()

    async def _check_bucket_versioning(self) -> bool | None:
        """Check bucket-level versioning once across concurrent scans.

        Returns True when the bucket has no versions (or is R2/directory bucket),
        False when bucket versioning is enabled/suspended, or None when
        GetBucketVersioning is denied/unsupported and the caller must probe
        ListObjectVersions for its prefix.
        """
        if self._bucket_versioning is not _BUCKET_VERSIONING_UNSET:
            return self._bucket_versioning  # type: ignore[return-value]
        task = self._bucket_versioning_task
        if (
            task is None
            or task.done()
            or task.get_loop() is not asyncio.get_running_loop()
        ):

            async def fetch() -> bool | None:
                await self.fs.set_session()
                s3 = await self.fs.get_s3(self.name)
                # R2 and directory buckets keep no versions
                if not self._lists_in_key_order():
                    return True
                try:
                    return "Status" not in await s3.get_bucket_versioning(
                        Bucket=self.name
                    )
                except ClientError as e:
                    if not _denied_or_unsupported(e):  # a failing store tells nothing
                        raise
                    return None

            def _done(t: asyncio.Task[bool | None]) -> None:
                if self._bucket_versioning_task is t:
                    self._bucket_versioning_task = None
                if not t.cancelled():
                    t.exception()

            task = asyncio.create_task(fetch())
            task.add_done_callback(_done)
            self._bucket_versioning_task = task
        try:
            result = await asyncio.shield(task)
        finally:
            if self._bucket_versioning_task is task and task.done():
                self._bucket_versioning_task = None
        if self._active_scans > 0:
            self._bucket_versioning = result
        return result

    async def _settle_versions(self, prefix: str) -> tuple[bool, bool]:
        # a bucket that never had versioning on holds no old versions, and
        # ListObjectsV2 lists the same rows as ListObjectVersions, for less
        if not self._is_version_aware():
            if self.fs_kwargs.get(self._REQUIRE_VERSIONS):
                raise ValueError("versions='all' requires version_aware=True")
            return True, False
        unversioned = await self._check_bucket_versioning()
        if unversioned is not None:
            return unversioned, True
        await self.fs.set_session()
        s3 = await self.fs.get_s3(self.name)
        try:  # a version listing tells
            await s3.list_object_versions(
                Bucket=self.name, Prefix=prefix, MaxKeys=1, **self.fs.req_kw
            )
            return False, True
        except ClientError as err:
            if not _denied_or_unsupported(err):
                raise
            if self.fs_kwargs.get(self._REQUIRE_VERSIONS):
                raise
            # stores without version support hold only current objects; a
            # caller denied listing versions can list only those
            return True, False

    async def _resolve_unversioned(self, prefix: str) -> bool:
        if (unversioned := _SCAN_UNVERSIONED.get()) is not None:
            return unversioned
        if self._unversioned is None:  # outside a listing, such as has_keys
            (
                self._unversioned,
                self._versions_complete,
            ) = await self._settle_versions(prefix)
        return self._unversioned

    async def _list_page(
        self,
        prefix: str,
        start_after: str,
        token: Any,
        hi: str | None = None,
        page_size: int | None = None,
        delimiter: str = "",
    ) -> Page:
        unversioned = await self._resolve_unversioned(prefix)
        versions = self._is_version_aware() and not unversioned
        kwargs: dict[str, Any] = {"Delimiter": delimiter} if delimiter else {}
        if versions:
            if token is not None:
                kwargs["KeyMarker"], version_marker = token
                if version_marker:
                    kwargs["VersionIdMarker"] = version_marker
            elif start_after:
                kwargs["KeyMarker"] = start_after
        elif token is not None:
            kwargs["ContinuationToken"] = token
        elif start_after:
            kwargs["StartAfter"] = start_after
        await self.fs.set_session()
        s3 = await self.fs.get_s3(self.name)
        list_page = s3.list_object_versions if versions else s3.list_objects_v2
        rows_of = _ROWS_OF.set(self.uri if self._declined_pages < 3 else None)
        try:
            page = await list_page(
                Bucket=self.name,
                Prefix=prefix,
                MaxKeys=page_size or self.LIST_PAGE_SIZE,
                **kwargs,
                **self.fs.req_kw,  # requester_pays
            )
        finally:
            _ROWS_OF.reset(rows_of)
        keep = Keep(self, start_after, hi)
        if (rows := page.get("FileRows")) is not None:
            self._declined_pages = -1
        else:  # ElementTree read the page
            if 0 <= self._declined_pages < 3:
                self._declined_pages += 1
                if self._declined_pages == 3:
                    logger.debug("Listing %s: reading pages with ElementTree", self.uri)
            entries = [
                (d, False) for d in page.get("Versions" if versions else "Contents", [])
            ]
            markers = [(d, True) for d in page.get("DeleteMarkers", [])]
            rows = [
                self._deleted_row(d["Key"], d.get("VersionId", ""), d["LastModified"])
                if deleted
                else self._file_row(d, versions)
                for d, deleted in heapq.merge(
                    entries, markers, key=lambda e: e[0]["Key"]
                )
            ]
        keys = [r[1] for r in rows]
        rows = [r for r in rows if keep(r[1])]
        # folders past a delimiter: listed past, though they make no rows
        folders = [p["Prefix"] for p in page.get("CommonPrefixes", [])]
        if not page.get("IsTruncated"):
            token = None
        elif versions:
            token = page["NextKeyMarker"], page.get("NextVersionIdMarker")
        else:
            token = page["NextContinuationToken"]
        return Page(
            rows,
            keys[0] if keys else None,
            max(keys + folders, default=None),
            token,
            keep.past_lo,
            keep.past_hi,
            keep.in_order,
            tuple(folders),
        )

    def _file_row(self, v, versions: bool) -> tuple:
        version = v.get("VersionId", "") if versions else ""
        latest = v.get("IsLatest", True)
        # a noncurrent "null" version reads only by its id
        return FileRow(
            self.uri,
            v["Key"],
            v["Size"],
            ClientS3.clean_s3_version(version) if latest else version,
            v.get("ETag", "").strip('"'),
            latest,
            v["LastModified"],
        )

    @staticmethod
    def clean_s3_version(ver: str | None) -> str:
        return ver if (ver is not None and ver != "null") else ""

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        return File(
            source=self.uri,
            path=path,
            size=v["size"],
            version=(
                ClientS3.clean_s3_version(v.get("VersionId", ""))
                if self._is_version_aware()
                else ""
            ),
            etag=v.get("ETag", "").strip('"'),
            is_latest=v.get("IsLatest", True),
            last_modified=v.get("LastModified", ""),
        )
