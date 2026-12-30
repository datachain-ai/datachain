"""Tests for unified HTTPS URL + Bearer header Parquet transport."""

import http.server
import io
import socketserver
import threading
from types import SimpleNamespace
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa

from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
from datachain.data_storage.warehouse.duckdb_parquet import ensure_httpfs
from datachain.lib.arrow_native import FileScanColumn, FileScanPlan
from datachain.lib.parquet_urls import redact_url_secrets, resolve_http_access
from datachain.query.parquet import FileScanBatch, FileScanFile
from datachain.sql import types as dc_types


def _parquet_bytes(rows: list[int]) -> bytes:
    buf = io.BytesIO()
    pq.write_table(
        pa.table(
            {"id": pa.array(rows, type=pa.int64()), "tag": [f"v{r}" for r in rows]}
        ),
        buf,
    )
    return buf.getvalue()


def _fake_file(client, *, source: str, path: str = "a.parquet", version: str = ""):
    return SimpleNamespace(
        source=source,
        path=path,
        version=version,
        _catalog=SimpleNamespace(get_client=lambda _s: client),
    )


def test_redact_url_secrets():
    msg = (
        "HTTP Error on https://b.s3.amazonaws.com/a.parquet"
        "?X-Amz-Signature=deadbeef&X-Amz-Security-Token=SECRETTOK "
        "with Authorization: Bearer gcp_oauth_tok_123"
    )
    redacted = redact_url_secrets(msg)
    for secret in ("deadbeef", "SECRETTOK", "gcp_oauth_tok_123"):
        assert secret not in redacted
    assert "<REDACTED>" in redacted

    userinfo = redact_url_secrets("https://alice:s3cr3t@example.com/data/a.parquet")
    assert "alice" not in userinfo
    assert "s3cr3t" not in userinfo
    assert "example.com" in userinfo


@pytest.mark.parametrize(
    ("client", "source", "path", "version", "expected_url", "expected_hdrs"),
    [
        (
            SimpleNamespace(
                PREFIX="gs://",
                name="my-gcs-bkt",
                fs=SimpleNamespace(
                    credentials=SimpleNamespace(
                        credentials=SimpleNamespace(
                            token="ya29.test_gcs_token",  # noqa: S106
                            expired=False,
                        )
                    )
                ),
                url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no key")),
            ),
            "gs://my-gcs-bkt",
            "dir/a.parquet",
            "42",
            "https://storage.googleapis.com/my-gcs-bkt/dir/a.parquet?generation=42",
            (("Authorization", "Bearer ya29.test_gcs_token"),),
        ),
        (
            SimpleNamespace(
                PREFIX="az://",
                name="my-container",
                fs=SimpleNamespace(
                    account_name="myacct",
                    credential=SimpleNamespace(
                        get_token=lambda _s: SimpleNamespace(token="eyJ_az_tok")  # noqa: S106
                    ),
                ),
                url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no key")),
            ),
            "az://my-container",
            "dir/b.parquet",
            "",
            "https://myacct.blob.core.windows.net/my-container/dir/b.parquet",
            (
                ("Authorization", "Bearer eyJ_az_tok"),
                ("x-ms-version", "2020-10-02"),
            ),
        ),
        (
            SimpleNamespace(
                PREFIX="az://",
                name="ctr",
                fs=SimpleNamespace(
                    account_name="govacct",
                    service_client=SimpleNamespace(
                        url="https://govacct.blob.core.usgovcloudapi.net"
                    ),
                    credential=SimpleNamespace(
                        get_token=lambda _s: SimpleNamespace(token="gov_tok")  # noqa: S106
                    ),
                ),
                url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no key")),
            ),
            "az://ctr",
            "dir/c.parquet",
            "",
            "https://govacct.blob.core.usgovcloudapi.net/ctr/dir/c.parquet",
            (
                ("Authorization", "Bearer gov_tok"),
                ("x-ms-version", "2020-10-02"),
            ),
        ),
    ],
)
def test_resolve_http_access_bearer_clouds(
    client, source, path, version, expected_url, expected_hdrs
):
    acc, err = resolve_http_access(
        _fake_file(client, source=source, path=path, version=version)  # type: ignore[arg-type]
    )
    assert err is None and acc is not None
    assert acc.url == expected_url
    assert acc.headers == expected_hdrs
    assert expected_hdrs[0][1].split()[-1] not in repr(acc)


@pytest.mark.parametrize(
    ("client", "source"),
    [
        (
            SimpleNamespace(
                PREFIX="https://",
                name="example.com",
                fs=SimpleNamespace(kwargs={}),
                url=lambda *a, **kw: "https://user:pass@example.com/a.parquet",
            ),
            "https://example.com",
        ),
        (
            SimpleNamespace(
                PREFIX="https://",
                name="example.com",
                fs=SimpleNamespace(kwargs={}),
                url=lambda *a, **kw: "https://example.com/a*.parquet",
            ),
            "https://example.com",
        ),
        (
            SimpleNamespace(
                PREFIX="https://",
                name="example.com",
                fs=SimpleNamespace(client_kwargs={"headers": {"X-Api-Key": "k"}}),
                url=lambda *a, **kw: "https://example.com/a.parquet",
            ),
            "https://example.com",
        ),
        (
            SimpleNamespace(
                PREFIX="gs://",
                name="rp-bkt",
                fs=SimpleNamespace(requester_pays=True),
                url=lambda *a, **kw: "https://storage.googleapis.com/rp-bkt/a.parquet",
            ),
            "gs://rp-bkt",
        ),
    ],
)
def test_resolve_http_access_rejects_unsafe_configs(client, source):
    acc, err = resolve_http_access(_fake_file(client, source=source))  # type: ignore[arg-type]
    assert acc is None and err is not None


def test_duckdb_insert_native_files_remote_http_head403_and_bearer(monkeypatch):
    from datachain.data_storage.warehouse import duckdb_parquet

    monkeypatch.setattr(
        duckdb_parquet, "_HTTPFS_STATE", {"warned": False, "install_failed": False}
    )
    wh = DuckDBWarehouse(in_memory=True)
    try:
        monkeypatch.setenv("DATACHAIN_DUCKDB_HTTPFS", "off")
        assert ensure_httpfs(wh) is False
        monkeypatch.delenv("DATACHAIN_DUCKDB_HTTPFS", raising=False)
        if not ensure_httpfs(wh):
            pytest.skip("DuckDB httpfs extension not installed in this environment")

        blob1, blob2 = _parquet_bytes([1, 2]), _parquet_bytes([3, 4])

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args) -> None:
                pass

            def _denied(self, p: str) -> bool:
                return p.startswith("/bearer/") and (
                    self.headers.get("Authorization") != "Bearer tok_xyz"
                    or self.headers.get("x-ms-version") != "2020-10-02"
                )

            def do_HEAD(self) -> None:
                p = urlsplit(self.path).path
                if p.startswith("/getonly/") or self._denied(p):
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                blob = blob1 if p.endswith("1.parquet") else blob2
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self) -> None:
                p = urlsplit(self.path).path
                if self._denied(p):
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                blob = blob1 if p.endswith("1.parquet") else blob2
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        srv = _Srv(("127.0.0.1", 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        origin = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            plan = FileScanPlan(
                columns=(
                    FileScanColumn("id", "id", dc_types.Int64()),
                    FileScanColumn("tag", "tag", dc_types.String()),
                ),
                hive=(),
            )
            tbl = wh.create_udf_table(
                [sa.Column("id", dc_types.Int64()), sa.Column("tag", dc_types.String())]
            )
            b1 = FileScanBatch(
                files=(
                    FileScanFile(
                        uri=f"{origin}/getonly/1.parquet?X-Amz-Signature=sig1",
                        is_remote=True,
                    ),
                ),
                origin=origin,
                is_remote=True,
            )
            b2 = FileScanBatch(
                files=(FileScanFile(uri=f"{origin}/bearer/2.parquet", is_remote=True),),
                headers=(
                    ("Authorization", "Bearer tok_xyz"),
                    ("x-ms-version", "2020-10-02"),
                ),
                origin=origin,
                is_remote=True,
            )
            assert wh.insert_native_files(tbl, plan, b1, first_id=1) == 2
            assert wh.insert_native_files(tbl, plan, b2, first_id=3) == 2
            rows = sorted(wh.db.execute(sa.select(tbl.c.sys__id, tbl.c.id, tbl.c.tag)))
            assert rows == [(1, 1, "v1"), (2, 2, "v2"), (3, 3, "v3"), (4, 4, "v4")]
            secrets = list(wh.db.execute_str("SELECT name FROM duckdb_secrets()"))
            assert not any(r[0] == "__dc_http_hdr" for r in secrets)
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        wh.close_on_exit()


def test_make_access_refuses_auth_headers_over_plain_http():
    """Auth headers must never be attached to non-HTTPS non-loopback endpoints."""
    from datachain.lib.parquet_urls import _make_access

    acc, err = _make_access(
        "http://storage.example.com/bucket/a.parquet",
        headers=(("Authorization", "Bearer secret-tok"),),
    )
    assert acc is None
    assert err is not None and "non-HTTPS" in err

    # Loopback HTTP (e.g. local test server / emulator) is allowed.
    ok_acc, ok_err = _make_access(
        "http://127.0.0.1:9000/bucket/a.parquet",
        headers=(("Authorization", "Bearer local-tok"),),
    )
    assert ok_err is None and ok_acc is not None


def test_try_signed_or_cached_token_respects_expiry(monkeypatch):
    """Cached bearer token must expire according to ``expires_at`` and monotonic TTL."""
    from datachain.lib.parquet_urls import _try_signed_or_cached_token

    wall = [1000.0]
    mono = [500.0]
    monkeypatch.setattr("datachain.lib.parquet_urls.time.time", lambda: wall[0])
    monkeypatch.setattr("datachain.lib.parquet_urls.time.monotonic", lambda: mono[0])

    calls: list[int] = []

    def _token_fn(_client):
        calls.append(1)
        # Expires 200s from now -> cache TTL = 200 - 120 = 80s
        return f"tok_{len(calls)}", wall[0] + 200.0

    client = SimpleNamespace(
        url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no sign"))
    )
    f = SimpleNamespace(source="gs://bkt", path="a.parquet", version="")
    cache: dict[str, object] = {}

    _, tok1 = _try_signed_or_cached_token(
        client,
        f,  # type: ignore[arg-type]
        ver=None,
        expires=3600,
        allow_sign=False,
        prefix="gcs",
        token_fn=_token_fn,
        cache=cache,
    )
    assert tok1 == "tok_1" and len(calls) == 1

    # 50s later (< 80s TTL) -> cache hit
    wall[0] += 50.0
    mono[0] += 50.0
    _, tok2 = _try_signed_or_cached_token(
        client,
        f,  # type: ignore[arg-type]
        ver=None,
        expires=3600,
        allow_sign=False,
        prefix="gcs",
        token_fn=_token_fn,
        cache=cache,
    )
    assert tok2 == "tok_1" and len(calls) == 1

    # Advance past 80s TTL -> must refresh!
    wall[0] += 40.0
    mono[0] += 40.0
    _, tok3 = _try_signed_or_cached_token(
        client,
        f,  # type: ignore[arg-type]
        ver=None,
        expires=3600,
        allow_sign=False,
        prefix="gcs",
        token_fn=_token_fn,
        cache=cache,
    )
    assert tok3 == "tok_2" and len(calls) == 2

    # Already-nearly-expired token (ttl <= 0) must not be cached at all.
    calls_short: list[int] = []
    cache_short: dict[str, object] = {}

    def _short_token_fn(_client):
        calls_short.append(1)
        return f"short_{len(calls_short)}", wall[0] + 60.0

    for expected in ("short_1", "short_2"):
        _, tok = _try_signed_or_cached_token(
            client,
            f,  # type: ignore[arg-type]
            ver=None,
            expires=3600,
            allow_sign=False,
            prefix="gcs",
            token_fn=_short_token_fn,
            cache=cache_short,
        )
        assert tok == expected
    assert len(calls_short) == 2


def test_resolve_http_access_declines_s3_requester_pays():
    """S3 buckets with requester_pays=True must decline native HTTP scan."""
    client = SimpleNamespace(
        PREFIX="s3://",
        name="rp-s3-bucket",
        fs=SimpleNamespace(requester_pays=True),
        url=lambda *a, **kw: "https://rp-s3-bucket.s3.amazonaws.com/a.parquet",
    )
    acc, err = resolve_http_access(
        _fake_file(client, source="s3://rp-s3-bucket")  # type: ignore[arg-type]
    )
    assert acc is None
    assert err is not None and "requester_pays" in err


def test_remote_unavailable_includes_duckdb_httpfs_hint_and_format_message(monkeypatch):
    """Decline messages include actionable DuckDB httpfs hint and plan.format."""
    from datachain.lib.arrow_native import FileScanPlan
    from datachain.query.parquet import (
        FileScanFile,
        NativeScanDeclined,
        _iter_batches,
        _narrow_plan,
    )

    wh = DuckDBWarehouse(in_memory=True)
    try:
        monkeypatch.setenv("DATACHAIN_DUCKDB_HTTPFS", "off")
        pf = FileScanFile(uri="https://example.com/a.parquet", is_remote=True)
        with pytest.raises(NativeScanDeclined, match="DATACHAIN_DUCKDB_HTTPFS=install"):
            list(_iter_batches(iter([pf]), warehouse=wh))
    finally:
        wh.close()

    csv_plan = FileScanPlan(
        columns=(),
        hive=(),
        format="csv",
        source_col_name="source",
    )
    with pytest.raises(NativeScanDeclined, match="for native csv scan"):
        _narrow_plan(
            csv_plan,
            {"source__index"},
            {"source__index"},
            supports_file_row_number=False,
        )
    with pytest.raises(NativeScanDeclined, match="for native csv scan"):
        _narrow_plan(
            csv_plan,
            {"source__unknown"},
            {"source__unknown"},
            supports_file_row_number=True,
        )


def test_ensure_httpfs_auto_no_download_and_warns_once(monkeypatch, caplog):
    """``auto`` loads httpfs only if already installed (no silent download) and
    warns once when unavailable; ``install`` explicitly downloads and caches
    failure; ``require`` and ``off`` stay silent."""
    import logging
    import threading

    from datachain.data_storage.warehouse import duckdb_parquet
    from datachain.query.parquet import _suppress_remote_scan_warning

    monkeypatch.setattr(
        duckdb_parquet, "_HTTPFS_STATE", {"warned": False, "install_failed": False}
    )

    class InterruptException(Exception):  # noqa: N818
        pass

    def _make_fake_wh(
        *,
        row: tuple[bool, bool] = (False, False),
        fail_install: Exception | None = None,
    ):
        executed: list[str] = []

        class _Res:
            def __init__(self, value):
                self._value = value

            def fetchone(self):
                return self._value

        class _Conn:
            def execute(self, sql: str):
                executed.append(sql)
                if "duckdb_extensions()" in sql:
                    return _Res(row)
                if fail_install is not None and "INSTALL httpfs" in sql:
                    raise fail_install
                return _Res(None)

        wh = SimpleNamespace(
            db=SimpleNamespace(
                _root=SimpleNamespace(lock=threading.Lock(), conn=_Conn()),
                _ensure_open=lambda: None,
            )
        )
        return wh, executed

    with caplog.at_level(logging.WARNING, logger="datachain"):
        # 1. off mode: silent opt-out, never touches DuckDB.
        wh_off, exec_off = _make_fake_wh(fail_install=RuntimeError("offline"))
        monkeypatch.setenv("DATACHAIN_DUCKDB_HTTPFS", "off")
        assert ensure_httpfs(wh_off) is False  # type: ignore[arg-type]
        assert exec_off == []
        assert not caplog.records

        # 2. auto (default) when NOT installed: never runs INSTALL, warns once.
        wh_auto, exec_auto = _make_fake_wh(row=(False, False))
        monkeypatch.delenv("DATACHAIN_DUCKDB_HTTPFS", raising=False)
        with _suppress_remote_scan_warning():
            assert ensure_httpfs(wh_auto) is False  # type: ignore[arg-type]
        assert not caplog.records
        assert ensure_httpfs(wh_auto) is False  # type: ignore[arg-type]
        assert ensure_httpfs(wh_auto) is False  # type: ignore[arg-type]
        assert not any("INSTALL httpfs" in q for q in exec_auto)
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert warnings == [
            "DuckDB remote reader unavailable; using slower fallback reader."
        ]

        # 3. auto loads when already installed without running INSTALL.
        wh_installed, exec_installed = _make_fake_wh(row=(True, False))
        assert ensure_httpfs(wh_installed) is True  # type: ignore[arg-type]
        assert any("LOAD httpfs" in q for q in exec_installed)
        assert not any("INSTALL httpfs" in q for q in exec_installed)

        wh_loaded, _ = _make_fake_wh(row=(True, True))
        assert ensure_httpfs(wh_loaded) is True  # type: ignore[arg-type]

        # 4. install explicitly runs INSTALL httpfs; LOAD httpfs.
        wh_inst, exec_inst = _make_fake_wh()
        monkeypatch.setenv("DATACHAIN_DUCKDB_HTTPFS", "install")
        assert ensure_httpfs(wh_inst) is True  # type: ignore[arg-type]
        assert any("INSTALL httpfs; LOAD httpfs" in q for q in exec_inst)

        # 5. DuckDB InterruptException raises KeyboardInterrupt cleanly.
        monkeypatch.setattr(
            duckdb_parquet, "_HTTPFS_STATE", {"warned": False, "install_failed": False}
        )
        wh_int, _ = _make_fake_wh(fail_install=InterruptException("interrupted"))
        with pytest.raises(KeyboardInterrupt):
            ensure_httpfs(wh_int)  # type: ignore[arg-type]
        assert duckdb_parquet._HTTPFS_STATE == {
            "warned": False,
            "install_failed": False,
        }

        # 6. Suppressed (require mode) install failure caches install_failed
        # without warning; subsequent install call warns once without retrying.
        caplog.clear()
        wh_fail, exec_fail = _make_fake_wh(fail_install=RuntimeError("offline"))
        with _suppress_remote_scan_warning():
            assert ensure_httpfs(wh_fail) is False  # type: ignore[arg-type]
        assert not caplog.records
        assert ensure_httpfs(wh_fail) is False  # type: ignore[arg-type]
        assert ensure_httpfs(wh_fail) is False  # type: ignore[arg-type]

        install_calls = [q for q in exec_fail if "INSTALL httpfs" in q]
        assert len(install_calls) == 1
        assert [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ] == ["DuckDB remote reader unavailable; using slower fallback reader."]

        # 7. off stays silent after failure.
        monkeypatch.setenv("DATACHAIN_DUCKDB_HTTPFS", "off")
        assert ensure_httpfs(wh_fail) is False  # type: ignore[arg-type]
        assert len(caplog.records) == 1
